"""Auswertung der Baselines: gleiche Schrittwahl wie Ego-MoFlow, feste Vergleiche, Sperre für den Testsatz.

Die Vorhersagewege prüft ``moflow_baseline.check_predict`` in einem eigenen Prozess, weil der Autorencode dieselben
Paketnamen hat wie ``moflow_official``."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from moflow_baseline import evaluate, shared
from model_comparison import endtabelle_report as report

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/interim/moflow_bi2009/original/bi2009/bi2009_val.pkl"


@pytest.mark.skipif(not DATA.exists(), reason="Daten fehlen")
def test_check_predict():
    done = subprocess.run([sys.executable, "-m", "moflow_baseline.check_predict"], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr[-3000:]


def test_choice_is_that_of_ego_moflow():
    from ego_moflow.decide import fixed_z, medoid_index
    from ego_moflow.finetune import rank_order
    from model_comparison import ego_moflow_welten as worlds

    candidates = torch.randn((1, 20, 7, 2), generator=torch.Generator().manual_seed(1))
    points = candidates[0].transpose(0, 1)
    assert torch.equal(shared.rank_order(points), rank_order(points))
    assert torch.equal(shared.rank_order(points)[:, 0], medoid_index(candidates)[0])
    assert torch.equal(shared.fixed_noise(), fixed_z(shared.NOISE_SEED))
    assert (shared.WORLDS, shared.CENTRAL) == (worlds.WORLDS, worlds.RULES["top15"])
    assert shared.world_seed(5, 3) == worlds.world_seed(shared.MODEL_SEED + 5, 3)
    # dieselbe Zahl je Person wie beim Ziehen in Ego-MoFlow
    chooser = object.__new__(worlds.SampledChooser)
    chooser.top = shared.CENTRAL
    chooser.reseed(shared.world_seed(5, 3))
    place = torch.randint(0, shared.CENTRAL, (7, 1), generator=torch.Generator().manual_seed(shared.world_seed(5, 3)))
    assert torch.equal(chooser.choose(candidates, None)[0], shared.rank_order(points).gather(1, place)[:, 0])


def test_stored_noise_is_the_same():
    path = ROOT / "outputs/ego_moflow/ego_moflow_20261205/student_seed42/checkpoints/last.pt"
    if not path.exists():
        pytest.skip("Checkpoint fehlt")
    from ego_moflow.train_student import load_student

    # auf dem Server gezogen, dort rundet torch in der letzten Stelle anders (gemessen höchstens 6e-7)
    assert torch.allclose(load_student(path)[2].float(), shared.fixed_noise(), rtol=0, atol=1e-5)


def test_comparisons_are_the_fixed_list():
    count = {role: sum(len(measures) for found, _, _, _, measures in evaluate.COMPARISONS if found == role)
             for role in (report.MAIN, report.EXTRA)}
    assert count == {report.MAIN: 17, report.EXTRA: 15}
    known = {key for key, _, _ in report.TABLE_FAMILIES} | set(shared.LINES)
    assert {key for _, _, first, second, _ in evaluate.COMPARISONS for key in (first, second)} <= known
    assert not set(shared.LINES) & {key for key, _, _ in report.TABLE_FAMILIES}
    before = report.COMPARISONS
    assert evaluate.compare(None, {})[0] == [] and report.COMPARISONS is before


def test_reading():
    def entry(low, high, measure="es_k1"):
        return {"bereich": [low, high], "ohne_null": low > 0 or high < 0, "mass": measure}

    assert evaluate.reading(entry(-3, -2)) == "A kleiner"
    assert evaluate.reading(entry(2, 3)) == "B kleiner"
    assert evaluate.reading(entry(-3, 2)) == "Null im Bereich"
    assert evaluate.reading(entry(-0.9, -0.1)) == "A kleiner, praktisch gleichwertig"
    assert evaluate.reading(entry(-0.9, 0.5, "kontakt")) == "Null im Bereich"


def data(persons, value):
    size = len(persons)
    return {"stamps": {"g": {"model_seed": 42, "kontakt_m": 0.2, "passage_m": 0.1, "daten_sha256": {"train": "a"}, "h6_seed": 1,
                             "stride": 1, "split": "val", "szenen": "s", "indizes": [0]}},
            "wand_m": 4.0, "recordings": ["x"], "models": [f"m{value}"], "pair": {"art": np.zeros(0)},
            "record": {"szene": np.zeros(size, int), "person": np.array(persons)}, "values": {f"m{value}": {"ade_m": np.full((1, size), value)}}}


def test_merge_needs_the_same_persons():
    own = data([1, 2], 7)
    own["stamps"] = {evaluate.GROUP: own["stamps"]["g"]}
    assert set(evaluate.merge(data([1, 2], 3), own)["values"]) == {"m3", "m7"}
    with pytest.raises(SystemExit, match="nicht dieselben Personen"):
        evaluate.merge(data([1, 5], 3), own)
    own["stamps"][evaluate.GROUP] = {**own["stamps"][evaluate.GROUP], "kontakt_m": 0.3}
    with pytest.raises(SystemExit, match="kontakt_m"):
        evaluate.merge(data([1, 2], 3), own)


def test_test_set_needs_confirmation_and_a_finished_validation_run(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        evaluate.main(["--split", "test"])
    with pytest.raises(SystemExit):
        evaluate.main(["--split", "test", "--bestaetige-einmaligen-test", "--max-szenen", "3"])
    checkpoints = {"scene_teacher": {"epochen": 150.0, "wie_trainiert": True}, "solo_student": {"epochen": 50.0, "wie_trainiert": True}}
    stamp = {"checkpoints": checkpoints, "code_sha256": {"a": "1"}}
    validation, output = tmp_path / "val", tmp_path / "test"
    validation.mkdir(), output.mkdir()
    with pytest.raises(SystemExit, match="Validierungsdaten"):
        evaluate.before_test(output, stamp, checkpoints, validation)
    (validation / "baselines.json").write_text(json.dumps({"vorlaeufig": None}))
    (validation / "lauf_baselines.json").write_text(json.dumps(stamp))
    monkeypatch.setattr(evaluate, "git_clean", lambda: True)
    evaluate.before_test(output, stamp, checkpoints, validation)
    with pytest.raises(SystemExit, match="code_sha256"):
        evaluate.before_test(output, {**stamp, "code_sha256": {"a": "2"}}, checkpoints, validation)
    with pytest.raises(SystemExit, match="Training unvollständig"):
        evaluate.before_test(output, stamp, {**checkpoints, "solo_student": {"epochen": 49.0, "wie_trainiert": True}}, validation)
    (output / evaluate.LOCK_FILE).write_text(json.dumps({"abgeschlossen": True}))
    with pytest.raises(SystemExit, match="abgeschlossen"):
        evaluate.before_test(output, stamp, checkpoints, validation)
    monkeypatch.setattr(evaluate, "git_clean", lambda: False)
    with pytest.raises(SystemExit, match="Git"):
        evaluate.before_test(tmp_path, stamp, checkpoints, validation)
