"""Neue Teacher-Läufe auswerten und mit dem alten Teacher und den echten Bahnen vergleichen.

    .venv/bin/python -m moflow_objectives.evaluate --runs outputs/moflow_objectives/bi2009_20261103
    .venv/bin/python -m moflow_objectives.evaluate --runs … --encounters      # auch Doppelspalt-Grundfall
    .venv/bin/python -m moflow_objectives.evaluate --runs … --encounters --guidance zwischen --guidance ende

Je Lauf ``teacher_<Variante>/<Ordner>`` und Checkpoint ``--checkpoint`` (Standard
``checkpoint_best_avg``: kleinster JADE_avg der Validierung):

1. Validierung im Training (``objective_validation.json``): JADE/ADE/FDE bei 4,8 s aus der
   Auswertung, aus der der Checkpoint stammt.
2. Messung A auf val (``model_comparison.real_distances``): Anteil der Personen, die in einer
   Zukunft jemandem näher als die harte Grenze kommen; alle, dünn, mittel, dicht, gegenläufig.
3. Schwanken auf jeder 6. val-Szene: Beschleunigung RMS und Abweichung von der
   Ausgleichsgeraden, wie in der Messung vom 03.11.
4. Mit ``--encounters``: Doppelspalt-Grundfall (``model_comparison.encounter_run``), frontal
   und stehend.
5. Genauigkeit auf allen val-Szenen, für alle Zeilen gleich gemessen (``MetricAccumulator`` mit
   den MoFlow-Funktionen, 4,8 s, Seed 42 + Szene). So bekommen auch Zeilen ohne eigenes
   Training (Guidance) JADE/ADE/FDE.
6. Bewertung der Zukünfte (``scores.py``, seit 13.11.): Kontakt, Szenenfehler und Netto-Weg nicht nur
   über alle 20 Zukünfte gleich gezählt, sondern auch nach der Wahrscheinlichkeit gewichtet, die das
   Modell selbst jeder Zukunft gibt, und nur für die bestbewertete. Mit ``--encounters`` dazu die
   Frontalbegegnung zweier Personen allein in denselben drei Lesarten.

Mit ``--guidance zwischen --guidance ende`` kommt Schritt 1 dazu: der alte Teacher, der beim
Sampeln Kollisions-Guidance nutzt (``moflow_objectives.guidance``), ohne neues Training.
Schritt 2 sind die Feinabstimmungen F*, Schritt 3 die neu trainierten Varianten V*.

Bezug in der ersten Modellzeile ist der alte Teacher mit ``checkpoint_best`` wie in allen
bisherigen Vergleichen. Eine fertige Einzelmessung wird wiederverwendet, wenn ihr Stempel
denselben Checkpoint (SHA-256) und dieselben Einstellungen nennt; so lässt sich eine
abgebrochene Auswertung fortsetzen. Vorhandenes anderer Herkunft wird nie überschrieben.
Ergebnis im Ausgabeordner: ``BERICHT.md``, ``summary.csv``, ``summary.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import ROOT

import numpy as np  # noqa: E402
import torch  # noqa: E402

from .guidance import MODES, GuidanceSettings  # noqa: E402
from .variants import VARIANTS  # noqa: E402

SWAY_EVERY = 6  # von Hand gesetzt (wie in der Messung vom 03.11.): jede 6. val-Szene genügt für Mediane
CHECKPOINT_RULES = {"checkpoint_best_avg": "JADE_avg", "checkpoint_best": "JADE_min", "checkpoint_last": None}
CONTACT_GROUPS = ("alle", "dünn", "mittel", "dicht", "gegenläufig")
MODEL_KEY = "moflow_teacher"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", required=True, nargs="+",
                        help="ein oder mehrere Ordner mit teacher_<Variante>/…; jede Variante höchstens einmal")
    parser.add_argument("--without-old-teacher", action="store_true",
                        help="keine Bezugszeile mit dem alten Teacher der Kalibrierung (z. B. Vergleich V0/D0/D1)")
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), help="Standard: alle vorhandenen")
    parser.add_argument("--checkpoint", default="checkpoint_best_avg", choices=sorted(CHECKPOINT_RULES))
    parser.add_argument("--calibration", default="moflow_objectives/configs/calibration_bi2009.json")
    parser.add_argument("--output-dir", help="Standard: <runs>/auswertung_<checkpoint>")
    parser.add_argument("--encounters", action="store_true", help="auch den Doppelspalt-Grundfall rechnen")
    parser.add_argument("--repetitions", type=int, default=100, help="Wiederholungen im Grundfall")
    parser.add_argument("--guidance", action="append", default=[], choices=list(MODES),
                        help="Schritt 1: alter Teacher zusätzlich mit dieser Guidance beim Sampeln; mehrfach möglich")
    parser.add_argument("--max-scenes", type=int, help="nur für Probeläufe: die ersten N val-Szenen")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-threads", type=int, default=4)
    return parser.parse_args(argv)


def project_path(value) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def shown_path(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def discover(root: Path, checkpoint: str, wanted: list[str] | None) -> list[dict]:
    """Läufe in Variantenreihenfolge; je Variante genau ein Laufordner."""
    runs = []
    for name in VARIANTS:
        if wanted and name not in wanted:
            continue
        folders = sorted(path for path in (root / f"teacher_{name}").glob("*") if (path / "models").is_dir())
        if not folders:
            if wanted:
                raise SystemExit(f"Kein Lauf für {name} unter {root}")
            continue
        if len(folders) != 1:
            raise SystemExit(f"Mehrere Laufordner für {name}: {[str(path) for path in folders]}")
        path = folders[0] / "models" / f"{checkpoint}.pt"
        if not path.is_file():
            raise SystemExit(f"Checkpoint fehlt: {path}")
        info = folders[0] / "objective_run.json"
        finished = info.is_file() and "finished" in json.loads(info.read_text(encoding="utf-8"))
        runs.append({"label": name, "slug": name, "beschreibung": VARIANTS[name].description,
                     "run_dir": folders[0], "checkpoint": path, "fertig": finished,
                     "schritt": 2 if VARIANTS[name].finetune else 3})
    if not runs:
        raise SystemExit(f"Keine Läufe unter {root}")
    return runs


def validation_entry(run_dir: Path, checkpoint: str) -> dict:
    """Auswertung, aus der der Checkpoint stammt (gleiche Wahlregel wie der Trainer)."""
    history_file = run_dir / "objective_validation.json"
    if not history_file.is_file():
        return {}
    history = [entry for entry in json.loads(history_file.read_text(encoding="utf-8")) if entry["split"] == "val"]
    if not history:
        return {}
    rule = CHECKPOINT_RULES[checkpoint]
    return history[-1] if rule is None else min(history, key=lambda entry: entry[rule])


def reference_entry(checkpoint: Path) -> dict:
    """Werte des alten Teachers aus seinem Manifest (Epoche des Checkpoints)."""
    manifest = checkpoint.parent.parent / "moflow_manifest.json"
    if not manifest.is_file():
        return {}
    data = json.loads(manifest.read_text(encoding="utf-8"))
    epochs = [item["epoch"] for item in data.get("checkpoints", []) if item["name"] == checkpoint.name]
    history = {entry["epoch"]: entry for entry in data.get("validation_history", [])}
    return history[epochs[0]] if epochs and epochs[0] in history else {}


def reuse(target: Path, stamp: dict) -> bool:
    """True für eine fertige Messung mit gleichem Stempel; alles andere Vorhandene bricht ab."""
    marker = target.with_name(target.name + ".stempel.json")
    if not target.exists() and not marker.exists():
        return False
    if target.exists() and marker.is_file() and json.loads(marker.read_text(encoding="utf-8")) == stamp:
        return True
    raise SystemExit(f"{target} gibt es schon, aber unvollständig, von einem anderen Checkpoint oder mit anderen "
                     "Einstellungen. Bitte umbenennen oder einen neuen --output-dir wählen.")


def source_stamp(source: dict, **settings) -> dict:
    """Stempel einer Messung; Guidance nur, wenn gesetzt (ältere Stempel bleiben gültig)."""
    stamp = {"sha256": source["sha256"], **settings}
    if source.get("guidance"):
        stamp["guidance"] = GuidanceSettings.from_calibration(source["guidance"]).stamp()
    return stamp


def guidance_arguments(source: dict) -> list[str]:
    return ["--moflow-teacher-guidance", source["guidance"]] if source.get("guidance") else []


def write_stamp(target: Path, stamp: dict) -> None:
    target.with_name(target.name + ".stempel.json").write_text(json.dumps(stamp, indent=2), encoding="utf-8")


def run_module(module: str, arguments: list[str], log: Path) -> None:
    command = [sys.executable, "-m", module, *arguments]
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w", encoding="utf-8") as handle:
        handle.write(" ".join(command) + "\n")
        handle.flush()
        result = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode:
        raise SystemExit(f"{module} ist fehlgeschlagen, siehe {log}")


def messung_a(source: dict, output: Path, args) -> dict:
    folder = output / "messung_a" / source["slug"]
    stamp = source_stamp(source, max_scenes=args.max_scenes)
    if not reuse(folder, stamp):
        arguments = ["--moflow-teacher-checkpoint", str(source["checkpoint"]), *guidance_arguments(source),
                     "--no-cvm", "--device", args.device, "--num-threads", str(args.num_threads),
                     "--output-dir", str(folder)]
        if args.max_scenes:
            arguments += ["--max-scenes", str(args.max_scenes)]
        run_module("model_comparison.real_distances", arguments, folder.with_name(folder.name + ".log"))
        write_stamp(folder, stamp)
    return json.loads((folder / "summary.json").read_text(encoding="utf-8"))


def contact_rows(summary: dict, threshold: float) -> dict:
    """Anteile unter der harten Grenze aus Messung A: {Quelle: {Gruppe: {anteil, bereich}}}."""
    key = f"unter_{threshold:.3f}"
    out: dict[str, dict] = {}
    for row in summary["zeilen"]:
        if key not in row:
            raise SystemExit(f"Messung A hat keine Spalte {key}; vorhanden: {[k for k in row if k.startswith('unter_')]}")
        group = row["dichte"] if row["paare"] == "alle" else (row["paare"] if row["dichte"] == "alle" else None)
        if group in CONTACT_GROUPS:
            out.setdefault(row["quelle"], {})[group] = {"anteil": row[key], "bereich": row[f"{key}_bereich"]}
    return out


def sway(source: dict, output: Path, args) -> dict:
    """Beschleunigung RMS und Abweichung von der Ausgleichsgeraden (Mediane über Personen und Zukünfte)."""
    target = output / "schwanken" / f"{source['slug']}.json"
    stamp = source_stamp(source, max_scenes=args.max_scenes)
    if reuse(target, stamp):
        return json.loads(target.read_text(encoding="utf-8"))
    from model_comparison.real_distances import iterate_batches, scene_cohort
    from model_comparison.worldbuilder.suite import ModelSuite
    from simple_social_step.data import DataSettings

    torch.set_num_threads(args.num_threads)
    settings = DataSettings(directory="data/interim/moflow_bi2009", subset="bi2009")
    suite = ModelSuite(settings, torch.device(args.device), moflow_teacher=source["checkpoint"],
                       teacher_guidance=source.get("guidance"))
    values = {"echt": ([], []), "modell": ([], [])}
    scenes = 0
    for index, (batch, batches) in enumerate(iterate_batches(suite, settings, "val", [MODEL_KEY], args.max_scenes)):
        if index % SWAY_EVERY:
            continue
        cohort, anchor, step, _ = scene_cohort(batch)
        rows = np.flatnonzero(cohort)
        if len(rows) < 2:
            continue
        scenes += 1
        futures = {"echt": batch.targets.future_position[0].double().numpy()[rows][None],
                   "modell": suite._predict(MODEL_KEY, batches, 42 + index)[:, rows]}
        for name, future in futures.items():
            start = np.broadcast_to(anchor[rows][None, :, None], (future.shape[0], len(rows), 1, 2))
            path = np.concatenate([start, future], axis=2)  # Anker + 12 Punkte
            before = np.broadcast_to((anchor[rows] - step[rows])[None, :, None], start.shape)
            acceleration = np.linalg.norm(np.diff(np.concatenate([before, path], axis=2), 2, axis=2), axis=-1)
            values[name][0].append(np.sqrt(((acceleration / settings.dt ** 2) ** 2).mean(-1)).ravel())
            time = np.arange(path.shape[2], dtype=float)
            design = np.stack([np.ones_like(time), time], axis=1)
            flat = path.transpose(2, 0, 1, 3).reshape(path.shape[2], -1)
            residual = (flat - design @ np.linalg.lstsq(design, flat, rcond=None)[0]).reshape(path.shape[2], -1, 2)
            values[name][1].append(np.sqrt((residual ** 2).sum(-1).mean(0)))
    if not scenes:
        raise SystemExit("Schwanken: keine Szene mit mindestens zwei Personen der Kohorte")
    result = {name: {"beschleunigung_rms_median": float(np.median(np.concatenate(acc))),
                     "abweichung_gerade_cm_median": float(100 * np.median(np.concatenate(lateral)))}
              for name, (acc, lateral) in values.items()}
    result["szenen"] = scenes
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_stamp(target, stamp)
    return result


def accuracy(source: dict, output: Path, args) -> dict:
    """JADE/ADE/FDE bei 4,8 s auf allen val-Szenen, für jede Zeile gleich (auch für Guidance)."""
    target = output / "genauigkeit" / f"{source['slug']}.json"
    stamp = source_stamp(source, max_scenes=args.max_scenes)
    if reuse(target, stamp):
        return json.loads(target.read_text(encoding="utf-8"))
    from model_comparison.real_distances import iterate_batches
    from model_comparison.worldbuilder.suite import ModelSuite
    from simple_social_step.data import DataSettings
    from simple_social_step.metrics import MetricAccumulator

    torch.set_num_threads(args.num_threads)
    settings = DataSettings(directory="data/interim/moflow_bi2009", subset="bi2009")
    suite = ModelSuite(settings, torch.device(args.device), moflow_teacher=source["checkpoint"],
                       teacher_guidance=source.get("guidance"))
    metrics = MetricAccumulator(settings.future_frames, settings.dt)
    for index, (batch, batches) in enumerate(iterate_batches(suite, settings, "val", [MODEL_KEY], args.max_scenes)):
        predicted = torch.from_numpy(np.asarray(suite._predict(MODEL_KEY, batches, 42 + index)))[None].double()
        targets = batch.targets
        metrics.add(MetricAccumulator.distances(predicted, targets.future_position.double()),
                    targets.target_mask, targets.future_valid, targets.prediction_mask)
    summary = metrics.summary(MODEL_KEY)
    result = {name: float(summary[name][-1]) for name in ("JADE_avg", "JADE_min", "ADE_avg", "FDE_avg")}
    result.update(horizont_s=summary["horizons_s"][-1], szenen=summary["num_target_scenes"],
                  personen=summary["num_target_slots"])
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_stamp(target, stamp)
    return result


def encounters(source: dict, output: Path, args, threshold: float) -> dict:
    """Doppelspalt-Grundfall: Zusammenstoß, Ausweichen nach rechts, Weg der stehenden Person."""
    folder = output / "begegnung" / source["slug"]
    stamp = source_stamp(source, repetitions=args.repetitions)
    if not reuse(folder, stamp):
        run_module("model_comparison.encounter_run",
                   ["--phase", "grundfall", "--moflow-teacher-checkpoint", str(source["checkpoint"]),
                    *guidance_arguments(source), "--repetitions", str(args.repetitions), "--device", args.device,
                    "--num-threads", str(args.num_threads), "--output-dir", str(folder)],
                   folder.with_name(folder.name + ".log"))
        write_stamp(folder, stamp)
    columns = {"zusammenstoss": f"kollision_{threshold:.3f}", "rechts": "rechts_anteil", "weg_b_m": "weg_b_median"}
    result = {}
    with open(folder / "summary.csv", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["modell"] == MODEL_KEY and row["szenario"] in ("frontal", "stehend") and row["ensemble"] in ("E", "M"):
                result[f"{row['szenario']}_{row['ensemble']}"] = {
                    name: float(row[column]) if row.get(column) else None for name, column in columns.items()}
    return result


def frontal_scored(suite, runtime, threshold: float, repetitions: int, seed: int = 42) -> dict:
    """Frontalbegegnung zweier Personen allein (Vorlage ``frontal``) je Lesart der Bewertung.

    Wie Ensemble E des Grundfalls: Eingangsrauschen wie in den Daten gemessen, ``default_rng([seed, r])``
    je Wiederholung, Modell-Seed fest. Ausgänge wie im Weltbaukasten (``metrics.outcome``); Tempo von A
    ist der Netto-Weg geteilt durch den Weg bei konstanter Geschwindigkeit.
    """
    from model_comparison.worldbuilder import metrics
    from model_comparison.worldbuilder.scene import PRESETS

    from .scores import READINGS, predict_teacher_scored, readings, uniform_scores

    settings, context = suite.settings, suite.context
    scene = PRESETS["frontal"].make(context)
    count = len(scene.persons)
    reach = scene.persons[scene.target].speed * settings.future_frames * settings.dt
    names = ("zusammenstoss", "rechts", "links", "nicht_vorbei", "tempo_a")
    sums = {reading: dict.fromkeys(names, 0.0) for reading in READINGS}
    top_probability, uniform = 0.0, None
    for repetition in range(repetitions):
        noise = np.random.default_rng([seed, repetition]).normal(
            0.0, context.track_noise_sigma, size=(count, settings.past_frames, 2))
        raw = suite._batches(scene, list(range(count)), noise, {MODEL_KEY})[MODEL_KEY][1]
        predicted, probability = predict_teacher_scored(runtime, raw, seed)
        futures = predicted[0].cpu().double().numpy()  # [K,A,H,2]
        anchor = raw["past_traj_original_scale"][0, :, -1, :2].double().numpy()
        anchors = np.broadcast_to(anchor[None], (len(futures), count, 2))
        code = metrics.outcome(metrics.evaluate(futures, anchors, scene, settings.dt, None), threshold)
        path = np.linalg.norm(futures[:, scene.target, -1] - anchor[scene.target], axis=-1)
        values = {"zusammenstoss": code == 0, "rechts": code == 1, "links": code == -1,
                  "nicht_vorbei": code == metrics.NOT_PASSED, "tempo_a": path / reach}
        weight = probability.cpu().double()
        kind = bool(uniform_scores(weight)[0])
        if uniform is not None and uniform != kind:
            raise ValueError("Bewertungen gemischt: teils gleiche, teils verschiedene Gewichte")
        uniform = kind
        for name, value in values.items():
            for reading, entry in readings(torch.as_tensor(np.asarray(value, dtype=np.float64))[None], weight).items():
                if not (uniform and reading == "top"):
                    sums[reading][name] += float(entry)
        top_probability += float(weight.max())
    result = {"wiederholungen": repetitions, "sigma_m": context.track_noise_sigma,
              "score_kind": "equal_draws" if uniform else "selection_weights",
              "top_probability": None if uniform else top_probability / repetitions}
    for reading, entry in sums.items():
        result[reading] = (None if uniform and reading == "top"
                           else {name: total / repetitions for name, total in entry.items()})
    return result


def scored(source: dict, output: Path, args, threshold: float) -> dict:
    """Bewertung der Zukünfte auf allen val-Szenen: Kontakt, Szenenfehler, Netto-Weg in drei Lesarten.

    Guidance-Zeilen bleiben leer: Die Korrektur verschiebt die Bahnen, die Bewertung weiß davon nichts.
    """
    if source.get("guidance"):
        return {}
    target = output / "bewertung" / f"{source['slug']}.json"
    stamp = source_stamp(source, max_scenes=args.max_scenes, grenze_m=threshold,
                         wiederholungen=args.repetitions if args.encounters else 0)
    if reuse(target, stamp):
        return json.loads(target.read_text(encoding="utf-8"))
    from model_comparison.real_distances import iterate_batches
    from model_comparison.worldbuilder.suite import ModelSuite
    from simple_social_step.data import DataSettings

    from .scores import ScoreProbe, predict_teacher_scored

    torch.set_num_threads(args.num_threads)
    settings = DataSettings(directory="data/interim/moflow_bi2009", subset="bi2009")
    suite = ModelSuite(settings, torch.device(args.device), moflow_teacher=source["checkpoint"])
    runtime = suite.models[MODEL_KEY].handle
    probe = ScoreProbe(threshold)
    for index, (_, batches) in enumerate(iterate_batches(suite, settings, "val", [MODEL_KEY], args.max_scenes)):
        raw = batches[MODEL_KEY][1]
        predicted, probability = predict_teacher_scored(runtime, raw, 42 + index)
        anchor = raw["past_traj_original_scale"][:, :, -1, :2]
        probe.update(predicted.cpu() - anchor[:, None, :, None], probability, raw)
    result = probe.summary()
    result["modes"] = int(runtime.cfg.denoising_head_preds)
    if args.encounters:
        result["frontal"] = frontal_scored(suite, runtime, threshold, args.repetitions)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_stamp(target, stamp)
    return result


def not_applicable(text: str, row: dict) -> str:
    """„n. a.“ statt eines Strichs, wo es die Größe bei gleich gewichteten Ziehungen nicht gibt."""
    return "n. a." if text == "–" and row.get("score_kind") == "equal_draws" else text


def percent(value) -> str:
    return "–" if value is None else f"{100 * value:.1f} %"


def with_interval(entry: dict | None) -> str:
    if not entry or entry.get("anteil") is None:
        return "–"
    bounds = entry.get("bereich")
    if not bounds or any(bound is None for bound in bounds):
        return percent(entry["anteil"])
    return f"{percent(entry['anteil'])} ({100 * bounds[0]:.1f}–{100 * bounds[1]:.1f})"


def number(value, digits=3) -> str:
    return "–" if value is None else f"{value:.{digits}f}"


def write_report(output: Path, rows: list[dict], meta: dict) -> None:
    real, classes = meta["kontakt_echt"], meta["dichteklassen"]
    lines = [
        "# MoFlow-Teacher mit neuem Trainingsziel: Auswertung",
        "",
        f"Erstellt {meta['erstellt']}. Neue Läufe mit `{meta['checkpoint']}`"
        + (", alter Teacher mit `checkpoint_best` wie in allen bisherigen Vergleichen" if meta.get("alter_teacher", True)
           else "; ohne die Bezugszeile des alten Teachers") + ". Daten: bi2009, val."
        " Alle Zeilen: Rohgewichte des Checkpoints (kein EMA), 20 Zukünfte je Szene, Sampler wie im Lauf gespeichert,"
        " Modell-Seed 42 + Szenenindex."
        + (f" **Probelauf: nur die ersten {meta['max_szenen']} Szenen.**" if meta["max_szenen"] else ""),
        f"Harte Grenze {meta['grenze_m']:.3f} m (1-%-Quantil des nächsten Nachbarn in den Trainingsdaten).",
        "",
        "## Kontakte und Genauigkeit",
        "",
        "Schritt: 1 = Guidance beim Sampeln des alten Teachers (kein Training), 2 = Feinabstimmung des alten"
        " Teachers mit dem neuen Ziel, 3 = mit dem neuen Ziel neu trainiert.",
        "",
        "Kontakt: Anteil der Personen, die in einer Zukunft jemandem näher als die harte Grenze kommen"
        " (Messung A, Mittel über die 20 Zukünfte; bei „alle“ in Klammern der 95-%-Bereich über Aufnahmen)."
        " Dichteklassen: " + ", ".join(classes.values()) + ". JADE/ADE/FDE in Metern bei 4,8 s, für alle Zeilen"
        " gleich gemessen auf allen val-Szenen (Seed 42 + Szene; Vergleich mit der Validierung im Training unten).",
        "",
        "| Lauf | Schritt | Kontakt alle | dünn | mittel | dicht | gegenläufig | JADE_avg | JADE_min | ADE_avg"
        " | FDE_avg |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
        "| echte Bahnen | – | " + " | ".join(percent(real.get(group)) for group in CONTACT_GROUPS)
        + " | – | – | – | – |",
    ]
    for row in rows:
        contacts, own = row["kontakt"], row.get("genauigkeit", {})
        lines.append(f"| {row['label']} | {row['schritt'] or 'Bezug'} | {with_interval(contacts.get('alle'))} | "
                     + " | ".join(percent((contacts.get(group) or {}).get("anteil")) for group in CONTACT_GROUPS[1:])
                     + f" | {number(own.get('JADE_avg'))} | {number(own.get('JADE_min'))}"
                     f" | {number(own.get('ADE_avg'))} | {number(own.get('FDE_avg'))} |")
    lines += ["", "Gegenprobe der Genauigkeit: eigene Messung und Validierung im Training (gleiche Daten, andere"
              " Zufallszahlen; Guidance hat keine Validierung im Training).", "",
              "| Lauf | JADE_avg eigen | JADE_avg Training | JADE_min eigen | JADE_min Training |", "|---|---|---|---|---|"]
    for row in rows:
        own = row.get("genauigkeit", {})
        lines.append(f"| {row['label']} | {number(own.get('JADE_avg'))} | {number(row.get('JADE_avg'))}"
                     f" | {number(own.get('JADE_min'))} | {number(row.get('JADE_min'))} |")
    lines += ["", "## Schwanken", "",
              f"Jede {SWAY_EVERY}. val-Szene; Mediane über Personen und Zukünfte. Die echte Beschleunigung enthält"
              " auch Messrauschen.", "",
              "| Lauf | Beschleunigung RMS [m/s²] | Abweichung von der Geraden [cm] |", "|---|---|---|",
              f"| echte Bahnen | {number(meta['schwanken_echt'].get('beschleunigung_rms_median'), 2)}"
              f" | {number(meta['schwanken_echt'].get('abweichung_gerade_cm_median'), 1)} |"]
    for row in rows:
        lines.append(f"| {row['label']} | {number(row.get('beschleunigung_rms'), 2)}"
                     f" | {number(row.get('abweichung_gerade_cm'), 1)} |")
    if any("begegnung" in row for row in rows):
        lines += ["", "## Begegnungen im Weltbaukasten (Doppelspalt-Grundfall)", "",
                  f"{meta['wiederholungen']} Wiederholungen. E: Eingangsrauschen wie in den Daten gemessen; M: reines"
                  " Modell. Zusammenstoß: näher als die harte Grenze. Rechts: Anteil Ausweichen nach rechts."
                  " Weg B: wie weit das Modell die stehende Person bis 4,8 s verschiebt (Soll: fast 0).", "",
                  "| Lauf | frontal Zusammenstoß E | M | frontal rechts E | stehend Zusammenstoß E | M"
                  " | Weg B stehend E [m] |", "|---|---|---|---|---|---|---|"]
        for row in rows:
            meet = row.get("begegnung", {})
            pick = lambda key, name: (meet.get(key) or {}).get(name)  # noqa: E731
            lines.append(f"| {row['label']} | {percent(pick('frontal_E', 'zusammenstoss'))}"
                         f" | {percent(pick('frontal_M', 'zusammenstoss'))} | {percent(pick('frontal_E', 'rechts'))}"
                         f" | {percent(pick('stehend_E', 'zusammenstoss'))}"
                         f" | {percent(pick('stehend_M', 'zusammenstoss'))} | {number(pick('stehend_E', 'weg_b_m'), 2)} |")
    scored_rows = [row for row in rows if row.get("bewertung")]
    if scored_rows:
        from .scores import READING_LABELS, READINGS, SCORE_KIND_LABELS

        real = meta.get("bewertung_echt", {})
        lines += ["", "## Bewertung der Zukünfte", "",
                  "Modelle mit festen Köpfen (V0, D0, V1 …) geben jeder ihrer Zukünfte ein **gelerntes Auswahlgewicht**"
                  " (Bewertungskopf, `scores.py`). Es ist keine nachgewiesen kalibrierte Eintrittswahrscheinlichkeit."
                  " „Beste“ ist die Zukunft mit dem höchsten Gewicht; „wirksam“ ist die Zahl der Zukünfte, auf die sich"
                  " das Gewicht verteilt (1 = eine trägt alles). „Derselbe Kopf“ sagt, wie oft derselbe Index die beste"
                  " Zukunft ist, „trifft“, wie oft die beste auch die genaueste ist.",
                  "", "Modelle mit unabhängigen Rauschziehungen (D1) haben keine Auswahl: Alle Ziehungen zählen gleich."
                  " „Beste“, „derselbe Kopf“ und „wirksam“ gibt es dort nicht (n. a.); gewichtet ist dann dasselbe wie"
                  " gleich. Wie verschieden die Ziehungen sind, zeigt nur die Streuung der Bahnen selbst.",
                  "", "Lesarten: alle Zukünfte gleich gezählt (wie in den Tabellen oben), nach Auswahlgewicht gewichtet,"
                  " nur die beste. JADE_min ist der beste Treffer im Nachhinein (Orakel) und keine Vorhersage. Kontakt und"
                  " Weg in der Kohorte von Messung A, Szenenfehler wie JADE bei 4,8 s. Weg: Netto-Weg in 4,8 s.", "",
                  "| Lauf | Art | Gewicht beste | wirksam | derselbe Kopf | trifft | Kontakt gleich | gewichtet | beste"
                  " | JADE gleich | gewichtet | beste | JADE_min (Orakel) | Weg gleich [m] | gewichtet | beste |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
                  f"| echte Bahnen | – | – | – | – | – | {percent(real.get('kontakt'))} | – | – | – | – | – | – |"
                  f" {number(real.get('weg_m'), 2)} | – | – |"]
        for row in scored_rows:
            own = row["bewertung"]
            cell = lambda text: not_applicable(text, own)  # noqa: E731
            head = (f"{percent(own['dominant_mode_share'])} (Nr. {own['dominant_mode']})"
                    if own.get("dominant_mode") is not None else "n. a.")
            lines.append(
                f"| {row['label']} | {SCORE_KIND_LABELS[own.get('score_kind', 'selection_weights')]}"
                f" | {cell(percent(own['top_probability']))} | "
                + (f"{number(own['effective_modes'], 1)} von {own['modes']}" if own["effective_modes"] is not None else "n. a.")
                + f" | {head} | {cell(percent(own['top_is_closest_share']))} | "
                + " | ".join(cell(percent(own[f"contact_share_{name}"])) for name in READINGS) + " | "
                + " | ".join(cell(number(own[f"JADE_{name}"])) for name in READINGS) + f" | {number(own['JADE_min_scored'])} | "
                + " | ".join(cell(number(own[f"net_path_m_{name}"], 2)) for name in READINGS) + " |")
        lines += ["", f"Nenner: {scored_rows[0]['bewertung'].get('score_target_scenes', '–')} Szenen mit strikten Zielpersonen"
                  f" (Szenenfehler), {scored_rows[0]['bewertung'].get('score_persons', '–')} Personen der Kohorte (Kontakt, Weg)."]
        frontal_rows = [row for row in scored_rows if "frontal" in row["bewertung"]]
        if frontal_rows:
            first = frontal_rows[0]["bewertung"]["frontal"]
            lines += ["", f"Frontalbegegnung zweier Personen allein, {first['wiederholungen']} Wiederholungen mit"
                      f" Eingangsrauschen wie in den Daten ({100 * first['sigma_m']:.1f} cm). Ausgänge wie im"
                      " Weltbaukasten; Tempo A: Netto-Weg von A geteilt durch den Weg bei konstanter Geschwindigkeit.", "",
                      "| Lauf | Lesart | Zusammenstoß | rechts vorbei | links vorbei | nicht vorbei | Tempo A |",
                      "|---|---|---|---|---|---|---|"]
            for row in frontal_rows:
                meet = row["bewertung"]["frontal"]
                for name in READINGS:
                    entry = meet[name]
                    if entry is None:  # gleich gewichtete Ziehungen: keine „beste“ Zukunft
                        lines.append(f"| {row['label']} | {READING_LABELS[name]} | n. a. | n. a. | n. a. | n. a. | n. a. |")
                        continue
                    label = READING_LABELS[name] + (f" (Gewicht im Mittel {percent(meet['top_probability'])})"
                                                    if name == "top" else "")
                    lines.append(f"| {row['label']} | {label} | {percent(entry['zusammenstoss'])} | {percent(entry['rechts'])}"
                                 f" | {percent(entry['links'])} | {percent(entry['nicht_vorbei'])}"
                                 f" | {number(entry['tempo_a'], 2)} |")
    lines += ["", "## Läufe", ""]
    for row in rows:
        state = "" if row["fertig"] else " **Training nicht beendet.**"
        epoch = f", Epoche {row['epoche']:g}" if row.get("epoche") is not None else ""
        lines.append(f"- **{row['label']}**: {row['beschreibung']}. `{row['checkpoint']}`{epoch}.{state}")
    (output / "BERICHT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def flat_row(row: dict) -> dict:
    flat = {key: value for key, value in row.items() if key not in ("kontakt", "begegnung", "genauigkeit", "bewertung")}
    for name, value in row.get("bewertung", {}).items():
        if name != "frontal":
            flat[f"bewertung_{name}"] = value
            continue
        for reading, entry in value.items():
            if isinstance(entry, dict):
                flat.update({f"bewertung_frontal_{reading}_{key}": item for key, item in entry.items()})
            else:
                flat[f"bewertung_frontal_{reading}"] = entry
    flat.update({f"eigen_{name}": value for name, value in row.get("genauigkeit", {}).items()})
    for group, entry in row["kontakt"].items():
        flat[f"kontakt_{group}"] = entry["anteil"]
    for key, values in row.get("begegnung", {}).items():
        flat.update({f"{key}_{name}": value for name, value in values.items()})
    return flat


def main(argv=None) -> None:
    args = parse_args(argv)
    from simple_social_step.common import file_sha256

    roots = [project_path(value) for value in args.runs]
    if len(roots) > 1 and not args.output_dir:
        raise SystemExit("Mit mehreren --runs bitte --output-dir angeben")
    if args.without_old_teacher and args.guidance:
        raise SystemExit("--guidance braucht die Bezugszeile des alten Teachers")
    suffix = f"_probe{args.max_scenes}" if args.max_scenes else ""
    output = project_path(args.output_dir) if args.output_dir else roots[0] / f"auswertung_{args.checkpoint}{suffix}"
    output.mkdir(parents=True, exist_ok=True)
    calibration = json.loads(project_path(args.calibration).read_text(encoding="utf-8"))
    threshold = float(calibration["contact_radius_m"])
    reference = {"label": "alter Teacher", "slug": "alter_Teacher", "beschreibung": "bisheriger Teacher, altes Ziel",
                 "run_dir": None, "checkpoint": project_path(calibration["checkpoint"]["path"]), "fertig": True,
                 "schritt": 0}
    guided = [{**reference, "label": f"alter Teacher + {MODES[mode]}", "slug": f"alter_Teacher_{mode}",
               "beschreibung": f"alter Teacher, beim Sampeln {MODES[mode]} (moflow_objectives.guidance), kein Training",
               "guidance": mode, "schritt": 1} for mode in dict.fromkeys(args.guidance)]
    found = [run for root in roots for run in discover(root, args.checkpoint, None)
             if not args.variants or run["label"] in args.variants]
    names = [run["label"] for run in found]
    if len(set(names)) != len(names) or set(args.variants or []) - set(names):
        raise SystemExit(f"Jede gewünschte Variante muss genau einmal vorkommen; gefunden: {names}")
    found.sort(key=lambda run: list(VARIANTS).index(run["label"]))
    # Reihenfolge nach Schritt: Bezug, 1 Guidance, 2 Feinabstimmung, 3 neu trainiert
    sources = sorted([*([] if args.without_old_teacher else [reference, *guided]), *found],
                     key=lambda source: source["schritt"])
    for source in sources:
        source["sha256"] = file_sha256(source["checkpoint"])
    if not args.without_old_teacher and reference["sha256"] != calibration["checkpoint"]["sha256"]:
        raise SystemExit(f"Alter Teacher weicht von der Kalibrierung ab: {reference['checkpoint']}")

    rows, meta = [], {}
    for source in sources:
        clock = f"{datetime.now():%H:%M:%S}"
        print(f"[{clock}] {source['label']}: Messung A, Schwanken, Genauigkeit, Bewertung"
              + (", Begegnungen" if args.encounters else "") + f" ({shown_path(source['checkpoint'])})", flush=True)
        if source.get("guidance"):
            entry = {}  # keine Validierung im Training: Guidance gibt es nur beim Sampeln
        elif source["run_dir"] is None:
            entry = reference_entry(source["checkpoint"])
        else:
            entry = validation_entry(source["run_dir"], args.checkpoint)
        summary = messung_a(source, output, args)
        contacts = contact_rows(summary, threshold)
        motion = sway(source, output, args)
        meta.setdefault("kontakt_echt", {group: value["anteil"] for group, value in contacts["echt"].items()})
        meta.setdefault("dichteklassen", summary["dichteklassen"])
        meta.setdefault("schwanken_echt", motion["echt"])
        row = {"label": source["label"], "schritt": source["schritt"], "guidance": source.get("guidance"),
               "beschreibung": source["beschreibung"],
               "checkpoint": shown_path(source["checkpoint"]), "sha256": source["sha256"],
               "fertig": source["fertig"], "epoche": entry.get("epoch"),
               **{name: entry.get(name) for name in ("JADE_avg", "JADE_min", "ADE_avg", "FDE_avg")},
               "kontakt": contacts[MODEL_KEY], "kontakt_validierung_training": entry.get("contact_share_model"),
               "beschleunigung_rms": motion["modell"]["beschleunigung_rms_median"],
               "abweichung_gerade_cm": motion["modell"]["abweichung_gerade_cm_median"],
               "genauigkeit": accuracy(source, output, args)}
        if args.encounters:
            row["begegnung"] = encounters(source, output, args, threshold)
        row["bewertung"] = scored(source, output, args, threshold)
        if row["bewertung"]:
            meta.setdefault("bewertung_echt", {"kontakt": row["bewertung"]["contact_share_real_scored"],
                                               "weg_m": row["bewertung"]["net_path_m_real"]})
        rows.append(row)

    meta.update(alter_teacher=not args.without_old_teacher, laeufe=[shown_path(root) for root in roots])
    meta.update(erstellt=datetime.now(timezone.utc).isoformat(timespec="seconds"), checkpoint=args.checkpoint,
                grenze_m=threshold, max_szenen=args.max_scenes, wiederholungen=args.repetitions)
    write_report(output, rows, meta)
    (output / "summary.json").write_text(json.dumps({"meta": meta, "zeilen": rows}, indent=2, ensure_ascii=False),
                                         encoding="utf-8")
    flats = [flat_row(row) for row in rows]
    columns = list(dict.fromkeys(key for flat in flats for key in flat))
    with open(output / "summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(flats)
    print(f"Geschrieben: {output / 'BERICHT.md'}")


if __name__ == "__main__":
    main()
