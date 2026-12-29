"""Misst MoFlow-Original und Solo-MoFlow wie alle Modelle der Endtabelle und rechnet die festgelegten Vergleiche.

  python -m moflow_baseline.evaluate                                             # Validierungsdaten, technische Prüfung
  python -m moflow_baseline.evaluate --split test --bestaetige-einmaligen-test   # genau einmal, danach gesperrt

Drei Schritte: Bahnen vorhersagen (``predict.py`` in eigenem Prozess), je Szene messen, Bericht schreiben. Ein
abgebrochener Lauf setzt beim nächsten Aufruf fort. Gemessen wird mit ``endtabelle_run.Table`` selbst: dieselbe Gruppe
von Personen, dieselben Maße, dieselben Grenzen aus den Trainingsdaten. Die Werte unserer eigenen Modelle kommen aus der
fertigen Endtabelle; Zeitblöcke und Ziehungen sind dieselben wie dort. Regeln und Vergleiche stehen in
``docs/Solo_MoFlow_Festlegung_2026-12-26.md``.

Testsatz: nur nach einem vollständigen Lauf auf den Validierungsdaten mit denselben Gewichten und demselben Code, und nur
wenn der Code in Git gesichert ist. Gesperrt wird, bevor die erste Vorhersage entsteht.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .shared import LINES, LOCK_FILE, MODEL_SEED, ROOT, RUNS, best, protocol, resolve, run_dir, sha256, shown

from model_comparison import endtabelle_report as report  # noqa: E402
from model_comparison import thinning_run  # noqa: E402
from model_comparison.endtabelle_run import FORMAT, H6_SEED, WALL_LIMIT_M, Table, claim_test  # noqa: E402
from model_comparison.worldbuilder.metrics import BOOTSTRAP_DRAWS  # noqa: E402

GROUP = "baselines"
MAIN_TABLE = {"val": "outputs/abschluss_20261115/endtabelle", "test": "outputs/abschluss_20261115/endtabelle_test"}
OUTPUT = "outputs/moflow_baseline/auswertung_{split}"
EPOCHS = {"teacher": 150, "student": 50}
TRAINING_CODE = ("run.py", "data.py", "network.py", "juelich_encoder.py")  # die Autorendateien prüft jeder Lauf selbst
CODE = [*(f"moflow_baseline/{name}" for name in ("shared.py", "predict.py", "evaluate.py", "data.py", "network.py", "run.py",
                                                 "juelich_encoder.py", "original.sha256")),
        *(f"model_comparison/{name}.py" for name in ("endtabelle_run", "endtabelle_report", "thinning_run", "thinning_report")),
        *(f"moflow_objectives/{name}.py" for name in ("behavior", "losses", "walls")), "agent_based_pedestrians/scenes.py"]
MAIN, EXTRA = report.MAIN, report.EXTRA
_ALL, _LOOP = ("es_k1", "ade_k1", "ade_k20", "kontakt", "wand"), ("es_k1", "ade_k1", "kontakt", "wand")
COMPARISONS = (  # Abschnitt 6 der Festlegung: Rolle, Titel, A, B, Maße
    (MAIN, "MoFlow gegen MoFlow-Original", "teacher", "original_teacher", _ALL),
    (MAIN, "MoFlow gegen MoFlow-Original", "student", "original_student", _ALL),
    (MAIN, "Ego-MoFlow gegen Solo-MoFlow", "ego_voraus_k20", "solo_welten", _LOOP),
    (MAIN, "Ego-MoFlow gegen Solo-MoFlow", "ego_voraus_k1", "solo_welt", _LOOP[1:]),
    (EXTRA, "Stufe 1: Ego-MoFlow vor CAT-K gegen Solo-MoFlow", "ego_alt_k20", "solo_welten", _LOOP),
    (EXTRA, "Stufe 3: mit gegen ohne Vorausschau, beide nach CAT-K", "ego_voraus_k20", "ego_a_k20", _LOOP),
    (EXTRA, "Open-Loop: ganze Szene gegen einzelne Person", "original_student", "solo_student_offen", _LOOP),
    (EXTRA, "Agenten-Policy gegen Solo-MoFlow", "agent", "solo_welt", _LOOP[1:]),
)
UNITS = {**report.COMPARISON_UNITS, "ade_k20": (100.0, 1, "cm", "minADE")}
BLOCKS = (("Zwölf Schritte im Open-Loop, je 20 Zukünfte", ("original_teacher", "teacher", "original_student", "student",
                                                           "solo_teacher_offen", "solo_student_offen")),
          ("Closed-Loop, 20 Welten", ("solo_welten", "ego_alt_k20", "ego_a_k20", "ego_voraus_k20")),
          ("Closed-Loop, eine Welt", ("solo_welt", "ego_alt_k1", "ego_a_k1", "ego_voraus_k1", "agent")),
          ("Zum Vergleich", ("echt",)))
COLUMNS = ("es_k1", "ade_k1", "ade_k20", "streuung", "kontakt", "wand", "tempo_direkt")
PAIR_KEYS = ("ausgang", *report.SIDE_KEYS)


# Trainingsläufe und Stempel -------------------------------------------------------------------------------------------

def training(runs: Path) -> dict[str, dict]:
    """Je Netz der ausgewertete Stand: Datei, Prüfsumme, Epoche und der minADE, den der Trainer dafür notiert hat."""
    found = {}
    for view in ("scene", "solo"):
        for phase in EPOCHS:
            path, record = best(runs, view, phase), protocol(runs, view)[phase]
            batch = int(re.search(r"--batch_size (\d+)", record["befehl"]).group(1))
            per_epoch = math.ceil(record["eintraege"]["train"] / batch)
            steps = {name: int(torch.load(path.with_name(f"checkpoint_{name}.pt"), map_location="cpu",
                                          weights_only=True)["step"]) for name in ("best", "last")
                     if path.with_name(f"checkpoint_{name}.pt").exists()}  # „last“ und das Protokoll sind nicht veröffentlicht
            log = path.parent.parent / "log" / "log.txt"
            log = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
            noted = re.findall(r"Current best ADE_MIN: ([\d.]+)", log)
            files = {name: sha256(ROOT / "moflow_baseline" / name) for name in TRAINING_CODE}
            data = {name: sha256(ROOT / "data/interim/moflow_bi2009/original/bi2009" / name) for name in record["daten_sha256"]}
            found[f"{view}_{phase}"] = {
                "pfad": shown(path), "sha256": sha256(path), "epoche": (steps["best"] + 1) / per_epoch,
                "epochen": steps["last"] / per_epoch if "last" in steps else None, "minade_trainer_m": float(noted[-1]) if noted else None,
                "wie_trainiert": data == record["daten_sha256"] and all(record["code_sha256"].get(n) == v for n, v in files.items())}
    return found


def git_clean() -> bool:
    status = subprocess.run(["git", "status", "--porcelain", "--", *CODE], cwd=ROOT, capture_output=True, text=True)
    return status.returncode == 0 and not status.stdout.strip()


class StoredRunner(thinning_run.Runner):
    """Runner der Ausdünnung ohne eigene Modelle; die Vorhersage kommt aus den gespeicherten Bahnen."""

    def __init__(self, args, folder: Path):
        thinning_run.GROUPS[GROUP] = tuple(LINES)  # nur zur Laufzeit, die Datei bleibt, wie sie ist
        super().__init__(args)
        self.folder = folder

    def predict(self, name, batches, seed, keep, memory):
        index = int(seed) - MODEL_SEED
        if "bahnen" not in memory:
            with np.load(self.folder / f"szene_{index:04d}.npz") as handle:
                memory["bahnen"] = {key: handle[key] for key in handle.files}
            meta, item = json.loads(str(memory["bahnen"]["meta"])), self.wrapped[index]
            rows = memory["bahnen"]["zeile"]
            number = self.indices.index(index)
            if (meta["stempel"], meta["index"], meta["aufnahme"]) != (self.wanted, index, str(item["recording_name"])) \
                    or not np.array_equal(rows, self.layout.rows[number]) \
                    or not np.array_equal(memory["bahnen"]["person"], item["agent_ids"].numpy()[rows]):
                raise RuntimeError(f"Szene {index}: Bahnen aus einem anderen Lauf oder von anderen Personen")
        tracks = memory["bahnen"][name]
        everyone = np.full((len(tracks), len(self.wrapped[index]["agent_ids"]), *tracks.shape[2:]), np.nan)
        everyone[:, memory["bahnen"]["zeile"]] = tracks
        return everyone


class BaselineTable(Table):
    """Messung der Endtabelle (``scene``, ``measure``) mit eigenem Stempel."""

    def __init__(self, args, output: Path, checkpoints: dict):
        self.args = args
        self.runner = runner = StoredRunner(SimpleNamespace(
            gruppe=GROUP, modelle=None, stride=1, stufen=[0.0], ziehungen=[1], max_szenen=args.max_szenen, nur_stempel=False,
            device="cpu", split=args.split), output / "bahnen")
        self.names = runner.names
        self.stamp = {
            "format": FORMAT, "gruppe": GROUP, "modelle": self.names, "stride": 1, "split": args.split,
            "model_seed": runner.stamp["model_seed"], "kontakt_m": runner.contact_m, "passage_m": runner.pass_margin_m,
            "szenen": runner.layout.fingerprint(), "indizes": runner.indices, "h6_seed": H6_SEED, "checkpoints": checkpoints,
            "daten_sha256": runner.stamp["daten_sha256"], "spdiff": None, "wand_m": WALL_LIMIT_M,
            "code_sha256": {name: sha256(ROOT / name) for name in CODE}}
        self.stamp_id = runner.wanted = hashlib.sha256(json.dumps(self.stamp, sort_keys=True).encode()).hexdigest()[:16]


def before_test(output: Path, table_stamp: dict, checkpoints: dict, validation: Path) -> None:
    """Alles, was vor dem einen Lauf auf dem Testsatz stimmen muss."""
    problems = []
    if not (validation / "baselines.json").exists():
        raise SystemExit("Zuerst der vollständige Lauf auf den Validierungsdaten")
    known = json.loads((validation / f"lauf_{GROUP}.json").read_text(encoding="utf-8"))
    if json.loads((validation / "baselines.json").read_text(encoding="utf-8"))["vorlaeufig"]:
        problems.append("Lauf auf den Validierungsdaten ist nicht vollständig")
    for key in ("checkpoints", "code_sha256"):
        if known[key] != table_stamp[key]:
            problems.append(f"{key}: anders als beim Lauf auf den Validierungsdaten")
    for name, entry in checkpoints.items():
        if entry["epochen"] != EPOCHS[name.split("_")[1]] or not entry["wie_trainiert"]:
            problems.append(f"{name}: Training unvollständig oder mit anderem Code oder anderen Daten")
    if not git_clean():
        problems.append("Auswertungscode ist nicht vollständig in Git gesichert")
    lock = output / LOCK_FILE
    if lock.exists() and json.loads(lock.read_text(encoding="utf-8")).get("abgeschlossen"):
        problems.append("Der Lauf auf dem Testsatz ist abgeschlossen und wird nicht wiederholt")
    if problems:
        raise SystemExit("Kein Lauf auf dem Testsatz:\n  " + "\n  ".join(problems))


# Zusammenführen und Bericht -------------------------------------------------------------------------------------------

def restrict(data: dict, indices: list[int]) -> dict:
    """Nur für Probeläufe: die Endtabelle auf wenige Szenen beschränken."""
    persons, pairs = np.isin(data["record"]["szene"], indices), np.isin(data["pair"]["szene"], indices)
    present = set(data["record"]["aufnahme"][persons])
    return {**data, "recordings": [name for number, name in enumerate(data["recordings"]) if number in present], "record": {key: value[persons] for key, value in data["record"].items()},
            "pair": {key: value[pairs] for key, value in data["pair"].items()},
            "values": {model: {key: value[..., pairs if key in PAIR_KEYS else persons] for key, value in entry.items()}
                       for model, entry in data["values"].items()}}


def merge(table: dict, own: dict) -> dict:
    """Endtabelle und Baselines nebeneinander; jede Zeile muss dieselbe Person im selben Fenster sein."""
    first, second = next(iter(table["stamps"].values())), own["stamps"][GROUP]
    for key in ("model_seed", "kontakt_m", "passage_m", "daten_sha256", "h6_seed", "stride", "split"):
        if first.get(key, "val") != second[key]:
            raise SystemExit(f"{key} weicht von der Endtabelle ab")
    if table["wand_m"] != own["wand_m"] or table["recordings"] != own["recordings"]:
        raise SystemExit("Wandbereich oder Aufnahmen weichen von der Endtabelle ab")
    for part in ("record", "pair"):
        for key, value in own[part].items():
            if not np.array_equal(value, table[part][key]):
                raise SystemExit(f"{part}/{key}: nicht dieselben Personen oder Paare wie in der Endtabelle")
    return {**table, "values": {**table["values"], **own["values"]}, "models": [*table["models"], *own["models"]]}


def same_as_table(folder: Path, masses: dict) -> float | None:
    """Größte Abweichung unserer Modelle (Wert und Bereich) vom Bericht der Endtabelle; sollte 0 sein."""
    file = folder / "endtabelle.json"
    if not file.exists():
        return None
    known, worst = json.loads(file.read_text(encoding="utf-8"))["masse"], 0.0
    for key, entry in masses.items():
        for measure, value in entry.items():
            old = known.get(key, {}).get(measure)
            if value is not None and old is not None:
                worst = max(worst, *(abs(a - b) for a, b in zip([value["wert"], *value["bereich"]], [old["wert"], *old["bereich"]])))
    return worst


def compare(summary, present: dict) -> tuple[list[dict], list[str]]:
    """``compare_models`` der Endtabelle mit den Vergleichen dieser Festlegung."""
    before = report.COMPARISONS, report.COMPARISON_UNITS
    report.COMPARISONS, report.COMPARISON_UNITS = COMPARISONS, UNITS
    try:
        return report.compare_models(summary, present)
    finally:
        report.COMPARISONS, report.COMPARISON_UNITS = before


def reading(entry: dict) -> str:
    """Lesart nach Abschnitt 7 der Festlegung. Kleiner ist bei allen Maßen besser."""
    low, high = entry["bereich"]
    text = "Null im Bereich" if not entry["ohne_null"] else ("A kleiner" if high < 0 else "B kleiner")
    if entry["mass"] == "es_k1" and max(abs(low), abs(high)) <= report.ES_EQUAL_CM:
        text += ", praktisch gleichwertig"
    return text


def write_report(output: Path, main_folder: Path, args, checkpoints: dict) -> bool:
    """Tabelle, Vergleiche und Kontrollen; Rückgabe: vollständig."""
    own, table = report.load(output), report.load(main_folder)
    complete = args.max_szenen is None and len(own["indices"]) == own["planned"] and len(table["indices"]) == table["planned"]
    if args.max_szenen is not None:
        table = restrict(table, own["indices"])
    data = merge(table, own)
    summary = report.Summary(data, report.Blocks(data, 20, BOOTSTRAP_DRAWS, 42))
    families = {key: (label, members) for key, label, members in report.TABLE_FAMILIES if all(m in data["values"] for m in members)}
    families |= {key: (LINES[key][0], [key]) for key in LINES}
    wanted = [key for _, keys in BLOCKS for key in keys]
    masses = {key: summary.table(families[key][1], COLUMNS) for key in wanted if key in families}
    found, missing = compare(summary, families)
    missing += [f"Zeile {key}" for key in wanted if key not in families]
    size = {"szenen": len(np.unique(data["record"]["szene"])), "personen": len(data["record"]["person"]),
            "bloecke": summary.blocks.count}
    difference = same_as_table(main_folder, {key: value for key, value in masses.items() if key not in LINES}) if complete else None
    preliminary = [] if complete else ["nicht alle Szenen"]
    preliminary += [f"es fehlen: {', '.join(missing)}"] if missing else []

    name = {"val": "Validierungsdaten", "test": "Testsatz"}[args.split]
    lines = [f"# MoFlow-Original und Solo-MoFlow, {name}", ""]
    lines += [f"**Vorläufig: {'; '.join(preliminary)}.**", ""] if preliminary else []
    lines += [f"{size['szenen']} Szenen, {size['personen']} Personenfenster, {size['bloecke']} Zeitblöcke, {BOOTSTRAP_DRAWS} "
              "Ziehungen. In Klammern der 95-%-Bereich. Regeln: `docs/Solo_MoFlow_Festlegung_2026-12-26.md`."
              + (" Dieser Lauf dient nur der technischen Prüfung, an den Baselines wird nichts eingestellt."
                 if args.split == "val" else ""), "", "## Werte", "",
              "| Modell | " + " | ".join(report.MEASURES[measure][3] for measure in COLUMNS) + " |", "|---|" + "---|" * len(COLUMNS)]
    for title, keys in BLOCKS:
        lines.append(f"| **{title}** |" + " |" * len(COLUMNS))
        for key in keys:
            if key in masses:
                cells = [report.cell(masses[key][measure], report.MEASURES[measure][2]) for measure in COLUMNS]
                if key in report.RULE_FAMILIES:
                    cells[COLUMNS.index("kontakt")] += " †"
                lines.append(f"| {families[key][0]} | " + " | ".join(cells) + " |")
    lines += ["", "† Der Kontakt ist das Ziel der Vorausschau und dort kein unabhängiges Prüfmaß."]
    for role, title in ((MAIN, "Vergleiche für den Haupttext"), (EXTRA, "Vergleiche für den Anhang")):
        chosen = [entry for entry in found if entry["rolle"] == role]
        lines += ["", f"## {title} ({len(chosen)} Bereiche)", "",
                  f"Unterschied A − B, je Aufnahme in der Reihenfolge {' / '.join(data['recordings'])}.", "",
                  "| Vergleich A − B | Maß | Unterschied | je Aufnahme | Lesart |", "|---|---|---|---|---|"]
        for entry in chosen:
            digits, rule = UNITS[entry["mass"]][1], entry["mass"] == "kontakt" and entry["a"] in report.RULE_FAMILIES
            single = " / ".join(report.signed(None if value is None else {"wert": value}, digits) for value in entry["aufnahmen"])
            lines.append(f"| {entry['name']} | {UNITS[entry['mass']][3]} [{entry['einheit']}]{' †' if rule else ''} | "
                         f"{report.signed(entry, digits)} | {single} | {reading(entry)} |")
    lines += ["", "## Kontrollen", ""]
    for key, entry in checkpoints.items():
        view, phase = key.split("_")
        line = {"scene": "original_", "solo": "solo_"}[view] + phase + ("_offen" if view == "solo" else "")
        value = masses[line]["ade_k20"]["wert"]
        note = (f", minADE im Trainer {report.de(entry['minade_trainer_m'], 3)} m, hier {report.de(value, 3)} m"
                if args.split == "val" and entry["minade_trainer_m"] is not None else "")
        lines.append(f"- {LINES[line][0]}: Stand aus Epoche {entry['epoche']:g} von {entry['epochen']:g}{note}; Code und Daten "
                     + ("wie beim Training." if entry["wie_trainiert"] else "**anders als beim Training.**"))
    lines.append("- Unsere Modelle gegen den Bericht der Endtabelle: "
                 + ("nicht verglichen." if difference is None else f"größte Abweichung {difference:.1e}."))
    (output / "ERGEBNIS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (output / "baselines.json").write_text(json.dumps({
        "vorlaeufig": preliminary or None, "split": args.split, "umfang": size, "aufnahmen": data["recordings"], "masse": masses,
        "vergleiche": found, "fehlen": missing, "checkpoints": checkpoints, "abweichung_endtabelle": difference,
        "laeufe": {**{key: stamp["stamp_id"] for key, stamp in table["stamps"].items()}, GROUP: own["stamps"][GROUP]["stamp_id"]},
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    if difference is not None and difference > 1e-9:
        raise SystemExit(f"Unsere Modelle weichen um {difference:.1e} vom Bericht der Endtabelle ab")
    if args.split == "test" and not preliminary:
        report.close_test(output, own)
    print(f"{shown(output / 'ERGEBNIS.md')}" + (f": VORLÄUFIG ({'; '.join(preliminary)})" if preliminary else ": vollständig"))
    return not preliminary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="MoFlow-Original und Solo-MoFlow auswerten.")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--bestaetige-einmaligen-test", action="store_true")
    parser.add_argument("--runs", default=RUNS, help="Ordner mit scene_seed42 und solo_seed42")
    parser.add_argument("--output-dir", help="Standard: outputs/moflow_baseline/auswertung_<split>")
    parser.add_argument("--max-szenen", type=int, help="nur Probelauf auf den Validierungsdaten")
    parser.add_argument("--prozesse", type=int, default=3, help="Vorhersagen nebeneinander, je ein Kern und etwa 0,5 GB")
    args = parser.parse_args(argv)
    if (args.split == "test") != args.bestaetige_einmaligen_test:
        parser.error("--split test und --bestaetige-einmaligen-test gehören zusammen")
    if args.split == "test" and (args.max_szenen or args.output_dir):
        parser.error("Auf dem Testsatz nur der volle Lauf im festen Ordner")
    torch.set_num_threads(2)
    runs, output = resolve(args.runs), resolve(args.output_dir or OUTPUT.format(split=args.split))
    began = time.time()
    checkpoints = training(runs)
    table = BaselineTable(args, output, checkpoints)
    if args.split == "test":
        before_test(output, table.stamp, checkpoints, resolve(OUTPUT.format(split="val")))
        claim_test(output, GROUP, table.stamp_id, table.stamp, list(LINES))
    folder, stamp_file = output / "teile" / GROUP, output / f"lauf_{GROUP}.json"
    folder.mkdir(parents=True, exist_ok=True)
    if stamp_file.exists() and json.loads(stamp_file.read_text(encoding="utf-8"))["stamp_id"] != table.stamp_id:
        raise SystemExit(f"{stamp_file} gehört zu einem Lauf mit anderen Gewichten oder anderem Code; anderen Ordner nehmen")
    stamp_file.write_text(json.dumps({"stamp_id": table.stamp_id, **table.stamp}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Vorhersagen ({args.split}) ...", flush=True)
    command = [sys.executable, "-m", "moflow_baseline.predict", "--split", args.split, "--runs", str(runs), "--output-dir",
               str(output), "--stempel", table.stamp_id, *(["--max-szenen", str(args.max_szenen)] if args.max_szenen else [])]
    parts = [subprocess.Popen([*command, "--teil", str(part), str(args.prozesse)], cwd=ROOT) for part in range(args.prozesse)]
    if any([part.wait() for part in parts]):
        raise SystemExit("Vorhersage abgebrochen; derselbe Aufruf setzt fort")
    for number, index in enumerate(table.runner.indices):
        target = folder / f"szene_{index:04d}.npz"
        if not target.exists():
            temporary = target.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, **table.scene(number))
            temporary.replace(target)
    print(f"Gemessen: {len(table.runner.indices)} Szenen, {(time.time() - began) / 60:.1f} min", flush=True)
    write_report(output, resolve(MAIN_TABLE[args.split]), args, checkpoints)


if __name__ == "__main__":
    main()
