"""Befund-Katalog auf der Kommandozeile: alle Vorlagen mit vielen Wiederholungen, Ergebnis als Markdown und JSON.

    .venv/bin/python -m model_comparison.worldbuilder.findings_run \\
        --moflow-teacher-checkpoint 'test_outputs/.../cor_fm_bi2009/*/models/checkpoint_best.pt' \\
        --moflow-teacher-extra 'V3=outputs/moflow_objectives/bi2009_20261103/teacher_V3/*/models/checkpoint_best_avg.pt' \\
        --repetitions 100 --output-dir outputs/model_comparison/befunde

Drei Blöcke (``--blocks``):

- ``vorlagen``: Jede Vorlage des Weltbaukastens wird mit ihren Standardwerten gerechnet, über dieselbe Logik
  wie die Oberfläche (``WorldbuilderApp.predict``). Die Tabellen zeigen je Fehlerbild den Anteil der Zukünfte
  (Zielperson) und daneben den Wert echter Bahnen.
- ``symmetrie``: Dieselbe Frontalbegegnung (b = 0) an verschiedenen Orten im Korridor und mit umgekehrter
  Laufrichtung. In einem gleichmäßigen Korridor sollte der Ort kaum zählen, und die Händigkeit (rechts vorbei,
  gesehen in Laufrichtung) sollte nicht von der Laufrichtung abhängen. Echte Begegnungen stehen daneben.
- ``entscheidung``: Die Entscheidungskurve (Seitenwahl über den Versatz b, ``decision``). Zusätzlich liegt
  ``entscheidungskurve.json`` im Ausgabeordner; die Oberfläche zeigt sie über „Ergebnis laden“.

Ein vorhandener Ausgabeordner wird nie überschrieben.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .server import WorldbuilderApp, build_parser, load_suite
from .texts import de, percent

ROOT = Path(__file__).resolve().parents[2]
PRESETS = ("frontal", "stehend", "wand", "einzeln", "ueberholen")
LOCATION_STEPS_M = (-3.0, -1.5, 0.0, 1.5, 3.0)  # von Hand gesetzt: Begegnungsorte relativ zur Korridormitte
LOCATION_EDGES_M = (-4.5, -3.0, -1.5, 0.0, 1.5, 3.0, 4.5)  # von Hand gesetzt: Klassen echter Begegnungsorte
MIN_REAL_CASES = 10  # von Hand gesetzt: weniger echte Begegnungen je Ortsklasse werden nicht gezeigt
MARK = {"ok": "", "warn": " (~)", "fail": " (!)", "info": ""}


def collect(app: WorldbuilderApp, keys: list[str], presets: tuple[str, ...] | list[str], repetitions: int,
            seed: int, progress: Any = None) -> dict[str, Any]:
    """Je Vorlage ``predict`` mit Standardwerten; nur Zusammenfassungen und Befunde bleiben."""
    noise = round(app.context.track_noise_sigma, 3)
    scenes = {}
    for index, name in enumerate(presets):
        if progress:
            progress(index, len(presets), name)
        scene = app.preset({"name": name})["scene"]
        response = app.predict({"scene": scene, "models": keys, "seed": seed, "repetitions": repetitions,
                                "noise_sigma": noise, "null_measurement": False, "display_repetitions": 1})
        scenes[name] = {
            "szene": response["scene"], "schwelle_m": response["settings"]["threshold"],
            "modelle": [{"key": result["key"], "label": result["label"], "zusammenfassung": result["summary"],
                         "befunde": result["befunde"]} for result in response["results"]],
        }
    baseline = None if app.baseline is None else app.baseline.to_dict()
    return {"einstellungen": {"wiederholungen": repetitions, "seed": seed, "eingangsrauschen_m": noise,
                              "modelle": keys, "modell_namen": {key: app.suite.models[key].label for key in keys}},
            "echte_bahnen": baseline, "szenen": scenes}


def side_row(response: dict[str, Any]) -> dict[str, Any]:
    """Je Modell: Anteil rechts unter allen, die vorbeikommen, und Zusammenstoß."""
    row = {}
    for result in response["results"]:
        outcome = result["summary"]["ausgang"]
        passes = outcome["rechts"]["anteil"] + outcome["links"]["anteil"]
        row[result["key"]] = {"rechts": outcome["rechts"]["anteil"] / passes if passes else None,
                              "zusammenstoss": outcome["zusammenstoss"]["anteil"]}
    return row


def real_side_by_location(settings: Any, edges: tuple[float, ...] = LOCATION_EDGES_M) -> list[dict[str, Any]]:
    """Echte, fast frontale Begegnungen (|b| < 0,1 m, vorbei): Rechts-Anteil je Ort im Korridor.

    Der Ort ist der Mittelpunkt der beiden Anker, bei gleichem Tempo der Begegnungsort der Vorlage.
    """
    from model_comparison.encounter_reference import HEAD_ON_M, describe_encounter, find_encounters
    from simple_social_step.data import build_split, loader_config

    train = build_split(settings, "train", loader_config(settings))
    rows = []
    for item in find_encounters(train.scenes, settings.dt, settings.past_frames, settings.future_frames, "fit"):
        scene = train.scenes[item["scene_index"]]
        record = describe_encounter(scene, item["rows"], settings.dt, settings.past_frames, "fit", False)
        if abs(record["b_m"]) < HEAD_ON_M and record["vorbei"] and record["seite"] != 0:
            anchors = scene["past_traj_original_scale"][list(item["rows"])][:, -1, :2]
            rows.append((float(anchors[:, 0].mean()), record["seite"] > 0))
    classes = []
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        flags = np.array([right for x, right in rows if low <= x < high], dtype=bool)
        if len(flags) >= MIN_REAL_CASES:
            p = float(flags.mean())
            classes.append({"von_m": low, "bis_m": high, "n": int(len(flags)), "rechts": p,
                            "halbbreite": float(1.96 * np.sqrt(p * (1 - p) / len(flags)))})
    return classes


def mirrored(scene: dict[str, Any], x_c: float) -> dict[str, Any]:
    """Szene an x = ``x_c`` gespiegelt: Orte und Laufrichtungen kehren sich um, A bleibt die Zielperson."""
    flipped = json.loads(json.dumps(scene))
    for person in flipped["persons"]:
        person["x"] = 2 * x_c - person["x"]
        person["vx"] = -person["vx"]
    flipped["name"] = f"{scene['name']} (gespiegelt)"
    return flipped


def collect_symmetry(app: WorldbuilderApp, keys: list[str], repetitions: int, seed: int,
                     progress: Any = None) -> dict[str, Any]:
    """Frontalbegegnung (b = 0) an mehreren Orten und in beiden Laufrichtungen."""
    noise = round(app.context.track_noise_sigma, 3)
    center = app.context.center[0]

    def run(scene: dict[str, Any]) -> dict[str, Any]:
        return side_row(app.predict({"scene": scene, "models": keys, "seed": seed, "repetitions": repetitions,
                                     "noise_sigma": noise, "null_measurement": False, "display_repetitions": 1}))

    places = {}
    for index, step in enumerate(LOCATION_STEPS_M):
        if progress:
            progress(index, len(LOCATION_STEPS_M) + 2, f"Ort {center + step:+.1f} m")
        scene = app.preset({"name": "frontal", "values": {"x_c": round(center + step, 2)}})["scene"]
        places[round(center + step, 2)] = run(scene)
    base = app.preset({"name": "frontal"})["scene"]
    if progress:
        progress(len(LOCATION_STEPS_M), len(LOCATION_STEPS_M) + 2, "Richtung")
    directions = {"A läuft in +x": run(base), "A läuft in −x": run(mirrored(base, center))}
    return {"ort": places, "richtung": directions}


def cell(row: dict[str, Any] | None) -> str:
    if row is None:
        return ""
    value = row.get("anteil") if row.get("anteil") is not None else row.get("irgendwer")
    if value is None:
        return "–"
    text = f"{de(value)} m" if row.get("einheit") == "m" else percent(value, 1)
    return text + MARK[row["status"]]


def real_cell(row: dict[str, Any]) -> str:
    value = row.get("echt")
    if value is None:
        return "–"
    return f"{de(value)} m" if row.get("einheit") == "m" else percent(value, 2)


def percent_cell(row: dict[str, Any] | None) -> str:
    if row is None or row["rechts"] is None:
        return "–"
    return f"{100 * row['rechts']:.0f} % rechts / {100 * row['zusammenstoss']:.0f} % Zusammenstoß".replace(".", ",")


def write_symmetry(data: dict[str, Any], labels: dict[str, str]) -> list[str]:
    symmetry = data["symmetrie"]
    keys = list(labels)
    lines = ["", "## Ort im Korridor", "",
             "Dieselbe Frontalbegegnung (b = 0) mit dem Begegnungsort x an verschiedenen Stellen. Zelle: Anteil rechts "
             "vorbei unter allen, die vorbeikommen / Zusammenstoß. In einem gleichmäßigen Korridor sollte der Ort "
             "kaum zählen.", "", "| Begegnungsort x | " + " | ".join(labels[key] for key in keys) + " |",
             "|---|" + "---|" * len(keys)]
    for x, row in symmetry["ort"].items():
        lines.append(f"| {float(x):+.1f} m | " + " | ".join(percent_cell(row.get(key)) for key in keys) + " |")
    real = symmetry.get("echt_ort")
    if real:
        lines += ["", "Echte, fast frontale Begegnungen (|b| < 0,1 m, vorbei) im Trainingssplit, Rechts-Anteil je Ort "
                      "(95-%-Bereich ohne Berücksichtigung der Aufnahmen):", "",
                  "| Ort x | Begegnungen | rechts |", "|---|---|---|"]
        lines += [f"| {item['von_m']:+.1f} … {item['bis_m']:+.1f} m | {item['n']} | "
                  f"{100 * item['rechts']:.0f} % (± {100 * item['halbbreite']:.0f}) |".replace(".", ",") for item in real]
    lines += ["", "## Laufrichtung", "",
              "Dieselbe Begegnung, einmal mit A in +x, einmal in −x (Szene an der Begegnungsstelle gespiegelt). "
              "Rechts ist immer in Laufrichtung von A gesehen: Eine Händigkeit (Rechtsverkehr) bliebe gleich, eine feste "
              "Seite im Korridor würde kippen.", "", "| Laufrichtung | " + " | ".join(labels[key] for key in keys) + " |",
              "|---|" + "---|" * len(keys)]
    for name, row in symmetry["richtung"].items():
        lines.append(f"| {name} | " + " | ".join(percent_cell(row.get(key)) for key in keys) + " |")
    return lines


def write_decision(data: dict[str, Any]) -> list[str]:
    decision = data["entscheidung"]
    offsets = decision["versatz_m"]
    centre = offsets.index(0.0) if 0.0 in offsets else len(offsets) // 2

    lines = ["", "## Entscheidungskurve", "",
             f"Frontalbegegnung bei {len(offsets)} Versätzen b von {de(offsets[0])} bis {de(offsets[-1])} m, "
             f"{decision['einstellungen']['wiederholungen']} Wiederholungen je Versatz. P(rechts) = 1 / (1 + exp(−(b − b0) / w)): "
             "b0 ist der Versatz, bei dem es 50 : 50 steht (b0 < 0: Vorliebe für rechts), w die Entscheidungsbreite. Die Seite "
             "zählt nur, wenn A am Gegenüber vorbei ist, bei Modellen und echten Begegnungen gleich.", "",
             "| Modell | b0 | w | rechts bei b = 0 | höchster Zusammenstoß (bei b) | Deutung |", "|---|---|---|---|---|---|"]
    real = decision.get("echt")
    if real:
        curve = real["kurve"]
        value = real["rechts"][centre]
        lines.append(f"| echte Begegnungen | {'–' if curve is None else de(curve['b0_m'])} m | "
                     f"{'–' if curve is None else de(curve['w_m'])} m | {percent(value)} | – | {real['deutung']} |")
    for model in decision["modelle"]:
        curve = model["kurve"]
        peak = max(range(len(offsets)), key=lambda index: model["zusammenstoss"][index])
        lines.append(f"| {model['label']} | {'–' if curve is None else de(curve['b0_m'])} m | "
                     f"{'–' if curve is None else de(curve['w_m'])} m | {percent(model['rechts'][centre])} | "
                     f"{percent(model['zusammenstoss'][peak])} (b = {de(offsets[peak])} m) | {model['deutung']} |")
    return lines


def write_markdown(data: dict[str, Any], path: Path) -> None:
    settings, baseline = data["einstellungen"], data["echte_bahnen"]
    lines = [
        "# Befund-Katalog: Fehlerbilder der Modelle in den Vorlagen des Weltbaukastens",
        "",
        f"Erstellt {datetime.now(timezone.utc).isoformat(timespec='seconds')}. {settings['wiederholungen']} Wiederholungen "
        f"je Vorlage und Modell (Standardwerte der Vorlage), Eingangsrauschen σ = {de(settings['eingangsrauschen_m'], 3)} m "
        f"wie in den Trainingsdaten, Seed {settings['seed']}.",
        "",
        "Jede Zelle ist der Anteil der Zukünfte, in denen die Zielperson das Fehlerbild zeigt "
        "(bei „Stehende läuft los“: irgendeine Stehende). `(~)` auffällig, `(!)` Fehlerbild; die Grenzen sind eine "
        "Lesehilfe (1 % / 10 %), maßgeblich sind die Zahlen. „echt“ ist der Wert echter Bahnen im Trainingssplit.",
    ]
    if baseline:
        span = baseline["wall_span"]
        wall = (f"Die Wand hält nur zwischen x = {de(span[0])} und {de(span[1])} m (dort liegt kein echter Punkt "
                f"dahinter)" if span else "keine messbare Wand")
        lines += ["", f"Maßstab aus {baseline['persons']} echten Bahnen: {wall}; Umkehr "
                      f"{percent(baseline['reversal_rate'], 3)}, Stehenbleiben {percent(baseline['stop_rate'], 3)}; "
                      f"Ruckeln = Beschleunigung RMS über {de(baseline['accel_limit'])} m/s²; "
                      f"nur {baseline['standing']} Stehende in den Daten."]
    for name, scene in data.get("szenen", {}).items():
        models = scene["modelle"]
        lines += ["", f"## {scene['szene']['name']}  (`{name}`)", "",
                  "| Fehlerbild | echt | " + " | ".join(model["label"] for model in models) + " |",
                  "|---|---|" + "---|" * len(models)]
        ids: dict[str, dict[str, Any]] = {}
        for model in models:
            for row in model["befunde"]:
                ids.setdefault(row["id"], row)
        for identifier, first in ids.items():
            cells = [cell(next((row for row in model["befunde"] if row["id"] == identifier), None)) for model in models]
            lines.append(f"| {first['name']} | {real_cell(first)} | " + " | ".join(cells) + " |")
    if "symmetrie" in data:
        lines += write_symmetry(data, settings["modell_namen"])
    if "entscheidung" in data:
        lines += write_decision(data)
    lines += ["", "## Was die Fehlerbilder bedeuten", ""]
    seen: dict[str, str] = {}
    for scene in data.get("szenen", {}).values():
        for model in scene["modelle"]:
            for row in model["befunde"]:
                seen.setdefault(row["name"], row["erklaerung"])
    lines += [f"- **{name}**: {text}" for name, text in seen.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = build_parser(prog="python -m model_comparison.worldbuilder.findings_run", server=False,
                          description="Befund-Katalog: alle Vorlagen des Weltbaukastens mit vielen Wiederholungen.")
    parser.add_argument("--models", nargs="+", help="Schlüssel der Modelle (Standard: alle geladenen)")
    parser.add_argument("--presets", nargs="+", default=list(PRESETS), help="Vorlagen (Standard: alle)")
    parser.add_argument("--blocks", nargs="+", choices=("vorlagen", "symmetrie", "entscheidung"),
                        default=["vorlagen", "symmetrie", "entscheidung"], help="Standard: alle Blöcke")
    parser.add_argument("--decision-repetitions", type=int, default=20,
                        help="Wiederholungen je Versatz in der Entscheidungskurve")
    parser.add_argument("--repetitions", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("Mindestens eine Wiederholung")
    output = Path(args.output_dir)
    output = output if output.is_absolute() else ROOT / output
    if output.exists():
        parser.error(f"{output} gibt es schon; bitte einen neuen Ordner angeben.")
    suite = load_suite(args, parser)
    keys = args.models or list(suite.models)
    unknown = [key for key in keys if key not in suite.models]
    if unknown:
        parser.error(f"Unbekannte Modelle {unknown}; geladen sind {list(suite.models)}")
    app = WorldbuilderApp(suite)
    def progress(index: int, total: int, name: str) -> None:
        print(f"  {index + 1}/{total}: {name}", flush=True)

    data: dict[str, Any] = {"erstellt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            **collect(app, keys, args.presets if "vorlagen" in args.blocks else [], args.repetitions,
                                      args.seed, progress=progress)}
    if "symmetrie" in args.blocks:
        data["symmetrie"] = collect_symmetry(app, keys, args.repetitions, args.seed, progress=progress)
        data["symmetrie"]["echt_ort"] = real_side_by_location(suite.settings)
    if "entscheidung" in args.blocks:
        data["entscheidung"] = app.decision({"models": keys, "repetitions": args.decision_repetitions,
                                             "seed": args.seed, "noise_sigma": data["einstellungen"]["eingangsrauschen_m"]})
    output.mkdir(parents=True)
    if "entscheidung" in data:
        (output / "entscheidungskurve.json").write_text(json.dumps(data["entscheidung"], ensure_ascii=False, indent=1),
                                                        encoding="utf-8")
    (output / "befunde.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    write_markdown(data, output / "BEFUNDE.md")
    print(f"Geschrieben: {output}", flush=True)


if __name__ == "__main__":
    main()
