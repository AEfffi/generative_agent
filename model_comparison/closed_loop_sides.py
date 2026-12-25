"""Seitenwahl in echten Gegenbegegnungen: MoFlow offen gegen im geschlossenen Kreis (Auftrag 4, Abschnitt 4.4).

    .venv/bin/python -m model_comparison.closed_loop_sides
    .venv/bin/python -m model_comparison.closed_loop_sides --ordner outputs/abschluss_20261115/kreis_probe/lauf_verteilt

Wie ``seiten_agent.py`` (Vorlage in ``outputs/agent_based_pedestrians/schritt_20261114/skripte/``):

* Begegnungen: ``find_encounters`` auf ganz val (Annäherung, 0 < TTC <= 4,8 s, projizierter Abstand <= 0,6 m,
  entgegen, beide voll beobachtet; je Paar ein Fenster, das mit der TTC am nächsten an 2 s). Davon bleiben die,
  deren Szene alle gewählten Läufe des Ordners gerechnet haben (Hauptsatz und Bezug, dieselben 125 Szenen).
* Seite, vorbei, kleinster Abstand: Weltbaukasten-``evaluate`` mit A und B als einzigen Personen, wie
  ``describe_encounter`` es für die echten Bahnen macht.
* Bahnen aus ``<quelle>|bahnen`` der Szenendateien; A und B über ihre IDs (``r_person``) gefunden. Geprüft wird,
  dass Aufnahme und Startbild der Datei zur Begegnung passen und ``echt|bahnen`` die echte Zukunft trifft.
* Bei J Welten ist jede Welt ein möglicher Ausgang: Anteile je Welt, dazu das Mittel über die Welten.
  ``gleiche_seite_wie_offen`` (nur Kreis): Anteil der Begegnungen, in denen der Kreis dieselbe Seite wählt wie
  offen in derselben Welt, unter denen, wo beide vorbei sind.

Ausgabe: ``<ordner>/seiten/seiten_kreis.json``; die Tabelle steht zusätzlich im Log.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import simple_social_step  # noqa: F401  richtet den Importpfad auf moflow_official ein
from simple_social_step import ROOT

HEAD_ON_M = 0.1  # wie seiten_agent.py: fast frontal heißt |b| < 0,1 m
SETS = ("haupt", "bezug")  # Hauptsatz (offen, kreis1) und Bezug liegen auf denselben Szenen
TRUTH_TOLERANCE_M = 1e-3  # echt|bahnen ist float32


def scene_files(folder: Path, chosen: list[str] | None) -> dict[tuple[str, str], dict[int, Path]]:
    """(Modell, Satz) -> {Datensatzindex: Szenendatei} der fertigen Szenen."""
    runs: dict[tuple[str, str], dict[int, Path]] = {}
    for directory in sorted(path for path in (folder / "teile").glob("*/*") if path.is_dir()):
        model, kind = directory.parent.name, directory.name
        if kind not in SETS or (chosen and model not in chosen):
            continue
        files = {int(path.name.removeprefix("szene_").removesuffix(".npz")): path
                 for path in directory.glob("szene_*.npz") if not path.name.endswith(".tmp.npz")}
        if files:
            runs[(model, kind)] = files
    return runs


def ratio(count, total) -> float:
    """Anteil; NaN statt 0, wenn es nichts zu zählen gibt (``seiten_agent.py`` schrieb dort 0)."""
    return float(count / total) if total else float("nan")


def shares(side: np.ndarray, passed: np.ndarray, d_min: np.ndarray, real_side: np.ndarray,
           real_passed: np.ndarray, head_on: np.ndarray, contact_m: float) -> dict[str, float]:
    """Anteile für die Ausgänge [E] einer Welt, wie ``seiten_agent.py``."""
    usable = real_passed & (real_side != 0) & passed
    frontal = passed & head_on
    return {"rechts_von_vorbei": ratio(((side > 0) & passed).sum(), passed.sum()),
            "rechts_von_vorbei_frontal": ratio(((side > 0) & frontal).sum(), frontal.sum()),
            "gleiche_seite_wie_echt": float((side[usable] == real_side[usable]).mean()) if usable.any() else float("nan"),
            "zusammenstoss": float((d_min < contact_m).mean()), "vorbei": float(passed.mean()),
            "vorbei_n": int(passed.sum()), "frontal_vorbei_n": int(frontal.sum())}


def mean_of(rows: list[dict[str, float]]) -> dict[str, float]:
    values = {key: np.array([row[key] for row in rows], dtype=np.float64) for key in rows[0]}
    return {key: float(np.nanmean(value)) if np.isfinite(value).any() else float("nan")
            for key, value in values.items()}


def percent(value: float | None) -> str:
    return "–" if value is None or not np.isfinite(value) else f"{100 * value:.1f}".replace(".", ",")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Seitenwahl in echten Gegenbegegnungen, offen gegen Kreis.")
    parser.add_argument("--ordner", default="outputs/abschluss_20261115/kreis")
    parser.add_argument("--modelle", nargs="+", default=None, help="nur diese Läufe; 'bezug' für die Bezugsmodelle")
    args = parser.parse_args(argv)
    from model_comparison.encounter_reference import anchor_velocity, describe_encounter, find_encounters, scene_positions
    from model_comparison.worldbuilder.metrics import evaluate
    from model_comparison.worldbuilder.scene import Person, Scene
    from simple_social_step.data import DataSettings, build_split, loader_config

    folder = Path(args.ordner)
    folder = folder if folder.is_absolute() else ROOT / folder
    runs = scene_files(folder, args.modelle)
    if not runs:
        raise SystemExit(f"Keine Szenendateien unter {folder / 'teile'}")
    stamps = {key: json.loads((folder / f"lauf_{key[0]}_{key[1]}.json").read_text(encoding="utf-8")) for key in runs}
    contact = {round(float(stamp["kontakt_m"]), 9) for stamp in stamps.values()}
    if len(contact) != 1:
        raise SystemExit(f"Die Läufe haben verschiedene Kontaktgrenzen: {sorted(contact)}")
    contact_m = float(next(iter(stamps.values()))["kontakt_m"])
    common = set.intersection(*(set(files) for files in runs.values()))
    for (model, kind), files in runs.items():
        print(f"{model} {kind}: {len(files)} Szenen", flush=True)

    settings = DataSettings()
    val = build_split(settings, "val", loader_config(settings))
    dt, past_frames, future_frames = settings.dt, settings.past_frames, settings.future_frames
    found = find_encounters(val.scenes, dt, past_frames, future_frames)
    encounters = [e for e in found if e["scene_index"] in common]
    print(f"{len(found)} Begegnungen auf val, davon {len(encounters)} in den {len(common)} gemeinsamen Szenen",
          flush=True)
    if not encounters:
        raise SystemExit("Keine Begegnung in den gemeinsamen Szenen")

    items = []
    for e in encounters:
        scene = val.scenes[e["scene_index"]]
        record = describe_encounter(scene, e["rows"], dt, past_frames, extras=False)
        positions, _, ids = scene_positions(scene)
        pair = list(e["rows"])
        past = positions[pair, :past_frames]
        velocity = anchor_velocity(past, dt, "fit")
        anchors = past[:, -1]
        world = Scene(persons=(Person("A", *anchors[0], *velocity[0]), Person("B", *anchors[1], *velocity[1])),
                      target=0, partner=1)
        items.append({"index": int(e["scene_index"]), "record": record, "anchors": anchors, "world": world,
                      "truth": positions[pair, past_frames:], "ids": [int(ids[row]) for row in pair]})
    offset = np.array([item["record"]["b_m"] for item in items])
    real_side = np.array([item["record"]["seite"] for item in items])
    real_passed = np.array([item["record"]["vorbei"] for item in items])
    head_on = np.abs(offset) < HEAD_ON_M

    outcomes: dict[str, dict[str, list[np.ndarray]]] = {}  # Quelle -> side/passed/d_min, je Begegnung [J]
    for (model, kind), files in runs.items():
        for item in items:
            with np.load(files[item["index"]], allow_pickle=False) as data:
                meta = json.loads(str(data["meta"]))
                if meta["aufnahme"] != item["record"]["aufnahme"] or meta["start_frame"] != item["record"]["start_frame"]:
                    raise ValueError(f"{files[item['index']]} gehört nicht zur Begegnung in Szene {item['index']}")
                persons = data["r_person"]
                rows = []
                for person in item["ids"]:
                    hit = np.flatnonzero(persons == person)
                    if len(hit) != 1:
                        raise ValueError(f"Szene {item['index']}: Person {person} nicht genau einmal in der Kohorte")
                    rows.append(int(hit[0]))
                for source in meta["quellen"]:
                    if f"{source}|bahnen" not in data.files:
                        continue  # offen20 speichert keine Bahnen
                    name = source if kind == "bezug" else f"{model} {source}"
                    future = data[f"{source}|bahnen"][:, rows].astype(np.float64)  # [J,2,H,2]
                    if source == "echt" and np.abs(future[0] - item["truth"]).max() > TRUTH_TOLERANCE_M:
                        raise ValueError(f"Szene {item['index']}: echt|bahnen trifft die echte Zukunft nicht")
                    if np.linalg.norm(future[:, :, 0] - item["anchors"][None], axis=-1).max() > 2.0:
                        raise ValueError(f"{name}, Szene {item['index']}: erster Schritt weit weg vom Anker")
                    worlds = future.shape[0]
                    result = evaluate(future, np.broadcast_to(item["anchors"][None], (worlds, 2, 2)).copy(),
                                      item["world"], dt, screen_distance=None)
                    store = outcomes.setdefault(name, {"side": [], "passed": [], "d_min": []})
                    store["side"].append(np.asarray(result["side"], dtype=np.float64))
                    store["passed"].append(np.asarray(result["passed"], dtype=bool))
                    store["d_min"].append(np.asarray(result["d_min"], dtype=np.float64))

    results = {
        "meta": {"ordner": str(folder.relative_to(ROOT)) if folder.is_relative_to(ROOT) else str(folder),
                 "laeufe": [f"{model} {kind}" for model, kind in runs], "szenen": len(common),
                 "begegnungen_val": len(found), "begegnungen": len(items), "frontal_unter_0_1": int(head_on.sum()),
                 "kontakt_m": contact_m, "frontal_m": HEAD_ON_M},
        "echt": {"rechts_von_vorbei": ratio(((real_side > 0) & real_passed).sum(), real_passed.sum()),
                 "rechts_von_vorbei_frontal": ratio(((real_side > 0) & real_passed & head_on).sum(),
                                                    (real_passed & head_on).sum()),
                 "vorbei": float(real_passed.mean()), "vorbei_n": int(real_passed.sum()),
                 "frontal_vorbei_n": int((real_passed & head_on).sum())},
        "quellen": {},
    }
    arrays = {name: {key: np.stack(values) for key, values in store.items()} for name, store in outcomes.items()}
    if "echt" in arrays and not np.array_equal(arrays["echt"]["side"][:, 0], real_side):
        raise ValueError("echt|bahnen gibt eine andere Seite als describe_encounter")
    for name, values in arrays.items():
        worlds = values["side"].shape[1]
        rows = [shares(values["side"][:, j], values["passed"][:, j], values["d_min"][:, j], real_side, real_passed,
                       head_on, contact_m) for j in range(worlds)]
        entry = {"welten": worlds, "je_welt": rows, "mittel": mean_of(rows)}
        model, _, source = name.rpartition(" ")
        if source.startswith("kreis") and f"{model} offen" in arrays:
            reference = arrays[f"{model} offen"]
            both = values["passed"] & reference["passed"]
            same = [float((values["side"][:, j] == reference["side"][:, j])[both[:, j]].mean()) if both[:, j].any()
                    else float("nan") for j in range(worlds)]
            entry["gleiche_seite_wie_offen"] = {"je_welt": same, "mittel": float(np.nanmean(same))}
        results["quellen"][name] = entry

    output = folder / "seiten"
    output.mkdir(parents=True, exist_ok=True)
    (output / "seiten_kreis.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    echt = results["echt"]
    print(f"{len(items)} Begegnungen, davon {int(head_on.sum())} fast frontal (|b| < 0,1 m); echt rechts vorbei "
          f"{percent(echt['rechts_von_vorbei'])} %, frontal {percent(echt['rechts_von_vorbei_frontal'])} %")
    print("| Quelle | Welten | rechts vorbei [%] | rechts, fast frontal [%] | gleiche Seite wie echt [%] | "
          "Zusammenstoß im Paar [%] | gleiche Seite wie offen [%] |")
    print("|---|---|---|---|---|---|---|")
    for name, entry in results["quellen"].items():
        mean = entry["mittel"]
        same = entry.get("gleiche_seite_wie_offen", {}).get("mittel")
        print(f"| {name} | {entry['welten']} | {percent(mean['rechts_von_vorbei'])} | "
              f"{percent(mean['rechts_von_vorbei_frontal'])} | {percent(mean['gleiche_seite_wie_echt'])} | "
              f"{percent(mean['zusammenstoss'])} | {percent(same)} |")


if __name__ == "__main__":
    main()
