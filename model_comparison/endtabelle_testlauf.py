"""Endtabelle über Nacht: alle acht Gruppen nacheinander, danach der Bericht (25.12.2026).

    .venv/bin/python -u -m model_comparison.endtabelle_testlauf             Generalprobe auf val, etwa 10 min
    .venv/bin/python -u -m model_comparison.endtabelle_testlauf --trocken   Vorprüfungen und Befehle, rechnet nichts

    nohup .venv/bin/python -u -m model_comparison.endtabelle_testlauf --einmaliger-testlauf-freigegeben \\
        > outputs/abschluss_20261115/testlauf.log 2>&1 &                    der einmalige Lauf auf test, grob 10 h

Der letzte Aufruf liest test und darf nur nach ausdrücklichem Ja des Verfassers laufen. Er ersetzt
``endtabelle_nacht.sh`` (Stand 30.11., nur val und drei Gruppen).

Ablauf
------
1. Vorprüfung: Netzteil, Speicherplatz, kein anderer schwerer Lauf, Code in Git, dann je Gruppe dieselbe Prüfung wie im
   Lauf selbst (19 eingefrorene Checkpoints, Code von Ego-MoFlow, Sperre offen). Daten werden dabei nicht geladen.
2. Die Gruppen laufen einzeln, je ein eigener Prozess; zuerst alle Endmodelle, dann die Vergleichszeilen. Fällt eine
   aus, rechnen die übrigen weiter, am Ende gibt es einen zweiten Versuch. Fertige Szenen werden übersprungen, nach
   einem Abbruch startet man also einfach neu.
3. Bericht nur, wenn alle Gruppen fertig sind. Sonst bleibt der Lauf offen, und niemand sieht Testzahlen, bevor alles
   gerechnet ist. Der vollständige Bericht schließt die Einmal-Sperre.
4. Nur Generalprobe: Abgleich je Person mit den gespeicherten val-Werten, dazu Manifest, Referenzstempel und Sperre so,
   wie sie auf test geprüft werden (die Sperre in einem eigenen Ordner, nicht in dem von test).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE = "model_comparison.endtabelle_testlauf"
MANIFEST = "docs/Endstand_Liste_Testlauf_2026-12-23.json"
MAIN = "outputs/abschluss_20261115/endtabelle"  # der fertige val-Lauf, Vergleich für die Generalprobe
TEST = "outputs/abschluss_20261115/endtabelle_test"
GROUPS = ("schnell", "spdiff", "ego_voraus", "ego_voraus_welten",  # Endmodelle
          "vergleich", "ego_medoid", "ego_medoid_alt", "ego_welten")  # Vergleichszeilen
REHEARSAL_STRIDE = 90  # val-Szenen 0 (niemand auszuwerten), 90, 180, 270 (79 Personen), 360; beide Aufnahmen
FREE_GB = 2.0  # der Lauf selbst braucht gut 0,1 GB, der Rest ist Luft für den ausgelagerten Arbeitsspeicher
SAME = 1e-5  # Meter bzw. Verhältnis, wie MATCH_M im Bericht
HEAVY = re.compile(r"^\s*(\d+)\s+(\S*python\S*\s.*(?:model_comparison|spdiff_baseline|moflow_objectives|simple_social_step|"
                   r"agent_based_pedestrians|ego_moflow|agent_flow|interactive_worldbuilder).*)$", re.IGNORECASE)
NOT_CODE = ("outputs/", "output/", "docs/", "downloads/")


def say(text: str) -> None:
    print(f"[{datetime.now():%d.%m. %H:%M}] {text}", flush=True)


def group_command(group: str, folder: str, test: bool) -> list[str]:
    choice = (["--split", "test", "--bestaetige-einmaligen-test", "--endstand-manifest", MANIFEST] if test
              else ["--stride", str(REHEARSAL_STRIDE)])
    return [sys.executable, "-u", "-m", "model_comparison.endtabelle_run", "--gruppe", group, "--output-dir", folder, *choice]


def report_command(folder: str) -> list[str]:
    return [sys.executable, "-m", "model_comparison.endtabelle_report", "--output-dir", folder]


def step_command(step: str, folder: str) -> list[str]:
    return [sys.executable, "-m", MODULE, "--schritt", step, "--ordner", folder]


def execute(command: list[str], log: Path) -> bool:
    """Ein Befehl als eigener Prozess, Ausgabe ans Protokoll angehängt; True, wenn er fehlerfrei endet."""
    log.parent.mkdir(parents=True, exist_ok=True)
    path = "/Library/TeX/texbin:" + os.environ.get("PATH", "")
    with open(log, "a", encoding="utf-8") as handle:
        return subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                              env={**os.environ, "PATH": path}).returncode == 0


def last_lines(log: Path, count: int = 8) -> str:
    return "\n".join("    " + line for line in log.read_text(encoding="utf-8", errors="replace").splitlines()[-count:])


# Vorprüfung --------------------------------------------------------------------------------------------------------

def output_of(*command: str) -> str:
    try:
        return subprocess.run(command, cwd=ROOT, capture_output=True, text=True).stdout
    except OSError:
        return ""


def unsaved_code(status: str) -> list[str]:
    """Python-Dateien des Projekts, die laut ``git status --porcelain`` noch nicht im Commit stehen."""
    names = [line[3:].strip('"') for line in status.splitlines()]
    return [name for name in names if name.endswith(".py") and not name.startswith(NOT_CODE)]


def heavy_runs(listing: str) -> list[str]:
    """Andere Python-Läufe des Projekts aus ``ps -axo pid=,command=``. Das Programm selbst muss Python sein: Eine Shell,
    in deren Befehl dieselben Wörter stehen, zählt nicht, und Fortsetzungszeilen mehrzeiliger Befehle auch nicht."""
    found = [match.groups() for match in map(HEAVY.match, listing.splitlines()) if match]
    return [f"{number} {command[:110]}" for number, command in found if int(number) != os.getpid()]


def machine_problems(folder: Path) -> list[str]:
    found = []
    if "AC Power" not in output_of("pmset", "-g", "batt"):
        found.append("Der Mac hängt nicht am Strom")
    free = shutil.disk_usage(ROOT).free / 1e9
    if free < FREE_GB:
        found.append(f"Nur {free:.1f} GB Speicherplatz frei, mindestens {FREE_GB:.0f} GB")
    others = heavy_runs(output_of("ps", "-axo", "pid=,command="))
    if others:
        found.append("Es rechnet schon etwas (8 GB, schwere Läufe nacheinander): " + "; ".join(others))
    lock = folder / "TEST_GESPERRT.json"
    if lock.exists() and json.loads(lock.read_text(encoding="utf-8")).get("abgeschlossen"):
        found.append(f"{lock}: Der test-Lauf ist schon abgeschlossen")
    return found


def check_models() -> None:
    """Je Gruppe dieselbe Prüfung wie zu Beginn des test-Laufs; liest Checkpoints und Code, aber keine Daten."""
    from argparse import Namespace

    from model_comparison import endtabelle_run as run
    from model_comparison.thinning_run import GROUPS as MODELS

    listed = set(json.loads((ROOT / MANIFEST).read_text(encoding="utf-8"))["checkpoints"])
    run.verify_ego_code()
    covered: set[str] = set()
    for group in GROUPS:
        run.precheck_test(Namespace(gruppe=group, endstand_manifest=MANIFEST), ROOT / TEST)
        covered |= set(MODELS[group]) - {"echt", "cvm"}
    if covered != listed:
        raise SystemExit(f"Gruppen und Endstand-Liste passen nicht zusammen: {sorted(covered ^ listed)}")
    print(f"{len(covered)} eingefrorene Modelle in {len(GROUPS)} Gruppen, Dateien und Code von Ego-MoFlow unverändert")


# Generalprobe ------------------------------------------------------------------------------------------------------

def check_rehearsal(folder: Path) -> None:
    import numpy as np

    from model_comparison import endtabelle_report as report
    from model_comparison import endtabelle_run as run

    manifest = json.loads((ROOT / MANIFEST).read_text(encoding="utf-8"))
    main, problems, largest = ROOT / MAIN, [], {}
    stamps = {group: json.loads((folder / f"lauf_{group}.json").read_text(encoding="utf-8")) for group in GROUPS}
    truth = {}
    for group, stamp in stamps.items():
        # wie auf test: Endstand-Liste und Referenzstempel, dort zählen nur die train-Daten
        run.verify_manifest(stamp, manifest)
        source, name = run.REFERENCES[group]
        reference = json.loads((run.resolve(source) / f"lauf_{name}.json").read_text(encoding="utf-8"))
        data = {"train": stamp["daten_sha256"]["train"], "test": "nicht gelesen"}
        run.verify_reference({**stamp, "split": "test", "daten_sha256": data}, reference, "test")
        for index in stamp["indizes"]:
            file = f"teile/{group}/szene_{index:04d}.npz"
            new, old = np.load(folder / file), np.load(main / file)
            wall_file = main / "wand_400" / group / f"szene_{index:04d}.npz"
            wall = np.load(wall_file) if wall_file.exists() else {}
            pairs = {key: (new[f"{key}_425" if key.endswith("|wand") else key], old[key]) for key in old.files
                     if key != "meta" and not key.endswith("|sekunden")}
            pairs.update({f"{key} bis 4,00 m": (new[key], wall[key]) for key in getattr(wall, "files", ())
                          if key.endswith("|wand")})
            for key, (mine, stored) in pairs.items():
                if mine.shape != stored.shape:
                    problems.append(f"{file} {key}: Form {mine.shape} statt {stored.shape}")
                    continue
                gap = np.abs(mine.astype(np.float64) - stored.astype(np.float64))
                if (np.isnan(mine.astype(np.float64)) != np.isnan(stored.astype(np.float64))).any():
                    problems.append(f"{file} {key}: Lücken an anderen Stellen")
                worst = float(np.nanmax(gap)) if np.isfinite(gap).any() else 0.0
                largest[group] = max(largest.get(group, 0.0), worst)
                if worst > SAME:
                    problems.append(f"{file} {key}: Abweichung {worst:.2g}")
            if "echt|bahn" in new.files:
                truth[index] = new["echt|bahn"].astype(np.float64)
            for key in (key for key in new.files if key.endswith("|bahn") and index in truth):  # Bahnen zum Nachzählen
                error = np.linalg.norm(new[key].astype(np.float64) - truth[index], axis=-1).mean(-1)
                if error.size and np.abs(error - new[key.replace("|bahn", "|ade_m")]).max() > SAME:
                    problems.append(f"{file} {key}: gespeicherte Bahn passt nicht zum ADE")
    data = report.load(folder)
    with tempfile.TemporaryDirectory() as temporary:  # Sperre mit den echten Stempeln, aber nicht im Ordner von test
        for group, stamp in stamps.items():
            run.claim_test(Path(temporary), group, stamp["stamp_id"], stamp, sorted(manifest["checkpoints"]))
        missing = report.missing_models(Path(temporary), data)
        if missing:
            problems.append(f"Im Bericht fehlen Modelle: {missing}")
        else:
            report.close_test(Path(temporary), data)
    result = json.loads((folder / "endtabelle.json").read_text(encoding="utf-8"))
    if result["vergleiche_fehlen"] or result["vorlaeufig"]:
        problems.append(f"Bericht unvollständig: {result['vergleiche_fehlen']} {result['vorlaeufig']}")
    print("Größte Abweichung zu den gespeicherten val-Werten je Gruppe: "
          + ", ".join(f"{group} {value:.1g}" for group, value in largest.items()))
    print(f"{len(result['vergleiche'])} Modellvergleiche im Bericht, {len(result['szenen'])} Szenen mit Personen")
    if problems:
        raise SystemExit("Generalprobe nicht bestanden:\n  " + "\n  ".join(problems[:20]))


# Ablauf ------------------------------------------------------------------------------------------------------------

def run_groups(folder: Path, test: bool, groups=GROUPS) -> list[str]:
    """Alle Gruppen nacheinander, Ausfälle am Ende noch einmal; zurück kommen die Gruppen, die offen bleiben."""
    name = folder.relative_to(ROOT).as_posix() if folder.is_relative_to(ROOT) else str(folder)
    left = list(groups)
    for attempt in (1, 2):
        failed = []
        for group in left:
            began, log = time.time(), folder / "logs" / f"{group}.log"
            done = execute(group_command(group, name, test), log)
            say(f"{group}: {'fertig' if done else 'AUSGEFALLEN'} nach {(time.time() - began) / 60:.1f} min"
                + ("" if done else f" (Versuch {attempt}), siehe {log}\n{last_lines(log)}"))
            if not done:
                failed.append(group)
        left = failed
        if not left:
            break
    return left


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Endtabelle über Nacht: alle Gruppen nacheinander, dann der Bericht.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--einmaliger-testlauf-freigegeben", action="store_true",
                      help="der einmalige Lauf auf test; nur nach ausdrücklichem Ja des Verfassers")
    mode.add_argument("--trocken", action="store_true", help="nur Vorprüfungen und die Befehle des test-Laufs zeigen")
    mode.add_argument("--schritt", choices=("modelle", "probe"), help=argparse.SUPPRESS)  # eigener Prozess, spart Speicher
    parser.add_argument("--ordner", help=argparse.SUPPRESS)
    parser.add_argument("--code-ohne-git", action="store_true", help="test auch mit nicht gesichertem Code (wird vermerkt)")
    args = parser.parse_args(argv)
    if args.schritt:
        return check_models() if args.schritt == "modelle" else check_rehearsal(Path(args.ordner))
    test = args.einmaliger_testlauf_freigegeben
    folder = ROOT / TEST if test or args.trocken else ROOT / f"{MAIN}_generalprobe_{datetime.now():%Y%m%d_%H%M}"

    say("Vorprüfung")
    problems = machine_problems(folder)
    unsaved = unsaved_code(output_of("git", "status", "--porcelain", "--untracked-files=all"))
    say(f"Git: Stand {output_of('git', 'rev-parse', '--short', 'HEAD').strip() or 'unbekannt'}, "
        f"{len(unsaved)} Python-Dateien nicht gesichert")
    if unsaved and (test or args.trocken) and not args.code_ohne_git:
        problems.append(f"{len(unsaved)} Python-Dateien stehen nicht in Git, z. B. {', '.join(unsaved[:4])}")
    if re.search(r"^1", output_of("defaults", "read", "/Library/Preferences/com.apple.SoftwareUpdate",
                                  "AutomaticallyInstallMacOSUpdates")):
        say("Hinweis: macOS installiert Updates automatisch, das kann den Mac nachts neu starten")
    checked = subprocess.run(step_command("modelle", ""), cwd=ROOT, capture_output=True, text=True)
    if checked.returncode:
        problems.append("Endmodelle: " + (checked.stderr.strip().splitlines() or ["unbekannter Fehler"])[-1])
    else:
        say(checked.stdout.strip().splitlines()[-1])
    for problem in problems:
        say(f"PROBLEM: {problem}")
    if args.trocken:
        say("Befehle des test-Laufs, hier nur gezeigt:")
        for command in [*(group_command(group, TEST, True) for group in GROUPS), report_command(TEST)]:
            print("    " + " ".join(["python", *command[1:]]), flush=True)
        raise SystemExit(1 if problems else 0)
    if problems:
        raise SystemExit("Abgebrochen, nichts gerechnet")

    subprocess.Popen(["caffeinate", "-ims", "-w", str(os.getpid())])  # hält den aufgeklappten Mac wach
    say(f"{'Einmaliger Lauf auf test' if test else 'Generalprobe auf val'} nach {folder}")
    began = time.time()
    left = run_groups(folder, test)
    if left:
        raise SystemExit(f"Offen: {', '.join(left)}. Kein Bericht; nach der Ursache einfach noch einmal starten")
    log = folder / "logs" / "bericht.log"
    if not execute(report_command(str(folder)), log):
        raise SystemExit(f"Bericht mit Fehler, siehe {log}\n{last_lines(log, 15)}")
    if not test:
        checked = subprocess.run(step_command("probe", str(folder)), cwd=ROOT, capture_output=True, text=True)
        print(checked.stdout.strip(), flush=True)
        if checked.returncode:
            raise SystemExit(checked.stderr.strip()[-3000:])
        say("Generalprobe bestanden")
    say(f"fertig nach {(time.time() - began) / 60:.0f} min: {folder / 'ERGEBNIS.md'}")


if __name__ == "__main__":
    main()
