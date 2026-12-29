"""Werte für die Tabellen in 4.2.1, 4.2.2 und im Anhang, die in den Ergebnisdateien noch fehlen (26.12.2026).

    PYTHONPATH=. .venv/bin/python output/overleaf/kapitel4_21_22_2026-12-26/berechnen.py

1. Vorausschau (mit minus ohne): der Wert je Aufnahme. In endtabelle.json steht dort nur der gemeinsame Wert.
2. MoFlow im Open- und Closed-Loop: Wandanteil bis 4,00 m und direkter Tempovergleich mit gepaartem 95-%-Bereich.

Gerechnet wird nur aus gespeicherten Daten, mit den Funktionen und Ziehungen der Berichte. Ergebnis: berechnet.json."""
import json
from pathlib import Path

import numpy as np

from model_comparison import endtabelle_report as report
from model_comparison.thinning_report import Blocks

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
BASE = ROOT / "outputs/abschluss_20261115"
FOLDERS = {"test": BASE / "endtabelle_test", "val": BASE / "endtabelle"}
FRAMES, DRAWS, SEED = 20, 2000, 42  # wie in beiden Berichten, unten gegen deren Dateien geprüft
LOOP = {"teacher_d1_s42": "MoFlow-Teacher, Startwert 42", "teacher_d1_s43": "MoFlow-Teacher, Startwert 43",
        "student": "MoFlow-Student"}
WALL_M = 4.0
WIDTH_M = {"bot-300-065-065": 3.0, "bot-360-120-120": 3.6}


def lookahead(split: str) -> list[dict]:
    """Je Maß der gepaarte Unterschied mit minus ohne Vorausschau, dazu der Wert je Aufnahme."""
    known = json.loads((FOLDERS[split] / "endtabelle.json").read_text(encoding="utf-8"))
    data = report.load(FOLDERS[split])
    assert (known["block_bilder"], known["bootstrap_ziehungen"]) == (FRAMES, DRAWS)
    summary = report.Summary(data, report.Blocks(data, FRAMES, DRAWS, SEED))
    members = {key: names for key, _, names in report.TABLE_FAMILIES}
    rows = []
    for pair in known["gepaart"]:
        for measure, factor, _, _ in report.PAIRED:
            old = pair["masse"][measure]
            if old is None:
                continue
            entry = summary.difference(members[pair["a"]], members[pair["b"]], measure, factor)
            gap = max(abs(a - b) for a, b in zip([entry["wert"], *entry["bereich"]], [old["wert"], *old["bereich"]]))
            assert gap < 1e-9, (split, pair["a"], measure, gap)
            single = [summary.difference(members[pair["a"]], members[pair["b"]], measure, factor, recording=number)
                      for number in range(len(data["recordings"]))]
            rows.append({"a": pair["a"], "b": pair["b"], "mass": measure, **entry,
                         "aufnahmen": [value["wert"] for value in single]})
    print(f"{split}: {len(rows)} Unterschiede mit gegen ohne Vorausschau, gleich wie im Bericht; Aufnahmen {data['recordings']}")
    return rows


def behind_wall(tracks: np.ndarray, anchor: np.ndarray, width: float) -> np.ndarray:
    """Gleichung zum Wandanteil: am Anker nicht hinter der Wand, danach mindestens einmal."""
    def outside(place):
        return (np.abs(place[..., 0]) <= WALL_M) & ((place[..., 1] < 0.0) | (place[..., 1] > np.float32(width)))
    return outside(tracks).any(-1) & ~outside(anchor)[None]


def closed_loop() -> dict:
    """MoFlow auf jeder dritten Validierungsszene: Open-Loop, Closed-Loop und gepaarter Unterschied."""
    folder, result, blocks = BASE / "kreis/teile", {}, None
    known = json.loads((BASE / "kreis/kreis.json").read_text(encoding="utf-8"))
    walls = json.loads((BASE / "wandbereich_400/kreis_400.json").read_text(encoding="utf-8"))
    assert known["bootstrap"] == {"block_bilder": FRAMES, "ziehungen": DRAWS, "seed": SEED}
    for model, name in LOOP.items():
        parts, record, recordings = {}, {"aufnahme": [], "start": []}, []
        for path in sorted((folder / model / "haupt").glob("szene_*.npz")):
            with np.load(path) as data, np.load(folder / "bezug/bezug" / path.name) as other:
                meta = json.loads(str(data["meta"]))
                if meta["leer"]:
                    continue
                assert np.array_equal(data["r_person"], other["r_person"])
                with np.load(BASE / "wandbereich_400/bahnen/spdiff" / path.name) as stored:  # Ort am Anker
                    place = {int(person): stored["tracks"][0, row, 0] for row, person in enumerate(stored["ids"])}
                anchor = np.array([place[int(person)] for person in data["r_person"]])
                if meta["aufnahme"] not in recordings:
                    recordings.append(meta["aufnahme"])
                count = len(data["r_person"])
                record["aufnahme"].append(np.full(count, recordings.index(meta["aufnahme"])))
                record["start"].append(np.full(count, meta["start_frame"]))
                actual = other["echt|k_tempo_rel"][0].astype(np.float64)
                for way, key in (("offen", "offen"), ("closed", "kreis1")):
                    tracks = data[f"{key}|bahnen"].astype(np.float32)
                    found = {"ade_k1": data[f"{key}|ade_m"], "kontakt": 100.0 * data[f"{key}|kontakt"],
                             "wand": 100.0 * behind_wall(tracks, anchor, WIDTH_M[meta["aufnahme"]]),
                             "tempo_direkt": np.minimum(data[f"{key}|k_tempo_rel"].astype(np.float64)
                                                        / np.where(actual > 0, actual, np.nan), report.DIRECT_TEMPO_CAP)}
                    for measure, value in found.items():
                        parts.setdefault((way, measure), []).append(np.asarray(value, dtype=np.float64))
        record = {key: np.concatenate(value) for key, value in record.items()}
        blocks = Blocks({"record": record}, FRAMES, DRAWS, SEED)
        owner, entry = blocks.of(record["aufnahme"], record["start"]), {}
        for measure in ("ade_k1", "kontakt", "wand", "tempo_direkt"):
            sides = {}
            for way in ("offen", "closed"):
                values = np.concatenate(parts[way, measure], axis=-1)
                compute = blocks.median if measure == "tempo_direkt" else lambda v, b: blocks.mean(v.mean(0), b)
                point, draws = compute(values, owner)
                single = [compute(values[:, record["aufnahme"] == number], owner[record["aufnahme"] == number])[0]
                          for number in range(len(recordings))]
                sides[way] = (point, draws, single)
            gap = sides["closed"][1] - sides["offen"][1]
            entry[measure] = {
                **{way: {"wert": sides[way][0], "bereich": np.nanquantile(sides[way][1], [0.025, 0.975]).tolist()}
                   for way in sides},
                "unterschied": {"wert": sides["closed"][0] - sides["offen"][0],
                                "bereich": np.nanquantile(gap, [0.025, 0.975]).tolist(),
                                "aufnahmen": [a - b for a, b in zip(sides["closed"][2], sides["offen"][2])]}}
        for measure, old in (("ade_k1", "ade_m"), ("kontakt", "kontakt")):  # bekannt aus dem Bericht vom 16.11.
            before, now = known["unterschied"][model][old], entry[measure]["unterschied"]
            gap = max(abs(a - b) for a, b in zip([before["wert"], *before["bereich"]], [now["wert"], *now["bereich"]]))
            assert gap < 1e-6, (model, measure, gap)
        for way, key in (("offen", "offen"), ("closed", "kreis1")):
            assert abs(walls[f"{model} {key}"][1] - entry["wand"][way]["wert"]) < 1e-9
        result[model] = {"name": name, "welten": len(parts["offen", "ade_k1"][0]), "personen": len(owner), "bloecke": blocks.count,
                         "aufnahmen": recordings, "masse": entry}
        print(f"{name}: {len(owner)} Personenfenster, ADE, Kontakt und Wandanteil gleich wie in den gespeicherten Berichten")
    return result


if __name__ == "__main__":
    output = {"vorausschau": {split: lookahead(split) for split in ("test", "val")}, "closed_loop": closed_loop()}
    (HERE / "berechnet.json").write_text(json.dumps(output, indent=1, ensure_ascii=False), encoding="utf-8")
