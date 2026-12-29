"""Nachtlauf der Endtabelle: Befehle, Freigabe und Verhalten bei Ausfällen. Rechnet nichts und liest keine Daten."""
import json

import pytest

from model_comparison import endtabelle_testlauf as night


def test_only_the_released_run_reads_the_test_split():
    for group in night.GROUPS:
        assert "test" not in night.group_command(group, "x", test=False)
        command = night.group_command(group, "x", test=True)
        assert command[command.index("--split") + 1] == "test" and "--bestaetige-einmaligen-test" in command
        assert not {"--stride", "--max-szenen", "--modelle"} & set(command)  # endtabelle_run lehnt das auf test ab


def test_commands_are_accepted_by_the_run():
    from model_comparison.endtabelle_run import parse_args

    for test in (False, True):
        for group in night.GROUPS:
            command = night.group_command(group, night.TEST, test)
            args = parse_args(command[command.index("model_comparison.endtabelle_run") + 1:])
            assert args.gruppe == group and args.split == ("test" if test else "val")


def test_groups_cover_every_frozen_model():
    from model_comparison import endtabelle_run as run
    from model_comparison.thinning_run import GROUPS

    listed = set(json.loads((night.ROOT / night.MANIFEST).read_text(encoding="utf-8"))["checkpoints"])
    models = {name for group in night.GROUPS for name in run.EGO_GROUPS.get(group, GROUPS.get(group, ()))}
    assert models - {"echt", "cvm"} == listed and len(set(night.GROUPS)) == 8


def test_unsaved_code_ignores_results_and_notes():
    status = ' M model_comparison/a.py\n?? ego_moflow/decide.py\n?? outputs/x/b.py\n M docs/notiz.md\n?? output/c.py\n'
    assert night.unsaved_code(status) == ["model_comparison/a.py", "ego_moflow/decide.py"]


def test_heavy_runs_are_python_processes_only():
    listing = ("  101 /opt/py/Python.app/Contents/MacOS/Python -u -m model_comparison.endtabelle_run --gruppe spdiff\n"
               "  102 /bin/zsh -c cat > t.py; python -m pytest model_comparison/tests\n"
               '"""Nachtlauf mit python und model_comparison im Text\n'
               "  103 .venv/bin/python -m http.server\n"
               f"  {night.os.getpid()} .venv/bin/python -m model_comparison.endtabelle_testlauf\n"
               "  105 .venv/bin/python -u -m model_comparison.endtabelle_testlauf\n")
    assert [line.split()[0] for line in night.heavy_runs(listing)] == ["101", "105"]  # auch ein zweiter Nachtlauf zählt


def test_a_failing_group_does_not_stop_the_others_and_gets_a_second_try(tmp_path, monkeypatch):
    calls, broken = [], {"spdiff": 1, "vergleich": 2}  # spdiff fällt einmal aus, vergleich immer

    def fake(command, log):
        group = command[command.index("--gruppe") + 1]
        calls.append(group)
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("Fehler\n", encoding="utf-8")
        broken[group] = broken.get(group, 0) - 1
        return broken[group] < 0

    monkeypatch.setattr(night, "execute", fake)
    assert night.run_groups(tmp_path, test=False) == ["vergleich"]
    assert calls == [*night.GROUPS, "spdiff", "vergleich"]


def _prepare(monkeypatch, tmp_path, unsaved=()):
    """Ablauf ohne echten Rechner und ohne echte Läufe; zurück kommt die Liste der Aufrufe."""
    calls = []
    monkeypatch.setattr(night, "ROOT", tmp_path)
    monkeypatch.setattr(night, "machine_problems", lambda folder: [])
    monkeypatch.setattr(night, "unsaved_code", lambda status: list(unsaved))
    monkeypatch.setattr(night, "output_of", lambda *command: "")

    class Done:
        returncode, stdout, stderr = 0, "geprüft", ""

    monkeypatch.setattr(night.subprocess, "run", lambda command, **_: calls.append(command) or Done())
    monkeypatch.setattr(night.subprocess, "Popen", lambda command, **_: None)
    return calls


def test_without_release_nothing_touches_the_test_split(tmp_path, monkeypatch):
    calls = _prepare(monkeypatch, tmp_path)
    monkeypatch.setattr(night, "execute", lambda command, log: calls.append(command) or True)
    night.main([])
    assert calls and not any("test" in command or night.TEST in " ".join(command) for command in calls)
    calls.clear()
    with pytest.raises(SystemExit):
        night.main(["--trocken"])
    assert [command[-3] for command in calls] == ["modelle"]  # nur die Vorprüfung, kein Lauf


def test_released_run_stops_on_unsaved_code_and_gives_no_report_when_a_group_is_missing(tmp_path, monkeypatch):
    calls = _prepare(monkeypatch, tmp_path, unsaved=["ego_moflow/decide.py"])
    monkeypatch.setattr(night, "execute", lambda command, log: calls.append(command) or True)
    with pytest.raises(SystemExit, match="nichts gerechnet"):
        night.main(["--einmaliger-testlauf-freigegeben"])
    assert not any("--gruppe" in command for command in calls)

    calls = _prepare(monkeypatch, tmp_path)
    monkeypatch.setattr(night, "execute", lambda command, log: calls.append(command) or True)
    monkeypatch.setattr(night, "run_groups", lambda folder, test: ["spdiff"])
    with pytest.raises(SystemExit, match="Offen: spdiff. Kein Bericht"):
        night.main(["--einmaliger-testlauf-freigegeben"])
    assert not any("model_comparison.endtabelle_report" in command for command in calls)
