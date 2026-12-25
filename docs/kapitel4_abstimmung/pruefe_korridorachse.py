"""Sektoren von 3.4.3 fest entlang des Korridors statt um die Gehrichtung (23.12.2026, Claude). Keine Inferenz.

Entscheidung vom 23.12.: Achse = Längsachse des Korridors (x, die Wände liegen bei y = 0 und y = b).
Vorne ist die Seite, in die die Zielperson geht (Vorzeichen der x-Strecke vom ersten zum letzten beobachteten Ort).
Dazu der Einflussanteil innerhalb von 1, 2 und 3 m für alle sieben Varianten. Gleiche Fälle, Anteile und Zeitblöcke
wie pruefe_winkel.py und pruefe_spdiff.py; deren Dateien bleiben unverändert.

    .venv/bin/python -B docs/kapitel4_abstimmung/pruefe_korridorachse.py > docs/kapitel4_abstimmung/korridorachse.json
"""
import importlib.util
import json

import numpy as np

import pruefe_nachbarn as pn
from pruefe_spdiff import FOLDER, SHA
from pruefe_winkel import evaluate, geometry, sectors
from model_comparison.thinning_report import Blocks


def spdiff_table(stamp):
    spec = importlib.util.spec_from_file_location("orakel_auswertung", pn.ROSES / "auswertung.py")
    source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source)
    an = source.base
    shifts, directions = tuple(stamp["verschiebungen_m"]), np.array(stamp["richtungen"])
    args = (an.eb.wall_bands(), directions, shifts, shifts.index(0.1))
    files = [str(FOLDER / f"teile/spdiff/szene_{i:04d}.npz") for i in stamp["indizes"]]
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            pn.require(meta["leer"] or meta["checkpoint"]["sha256"] == SHA, path)
    rows = [row for path in files for row in an.af.targets(path, *args)]
    return {key: (ids, row) for (key, (ids, _)), row in zip(an.shares(files, *args).items(), rows, strict=True)}


def corridor(common, reference):
    """Sektormasken um die Korridorachse, Winkel zwischen Gehrichtung und Achse in Grad."""
    masks, angle = {}, {}
    folder = FOLDER / "teile/agent_s42"
    for idx in sorted({i for i, _ in common}):
        with np.load(folder / f"szene_{idx:04d}.npz", allow_pickle=False) as data:
            obs, valid = data["beobachtet"].astype(np.float64), data["gueltig"].astype(bool)
            sender = dict(zip(data["sender_id"].tolist(), data["sender"].tolist(), strict=True))
            for person_id, person in zip(data["ziel_id"], data["ziel"], strict=True):
                key = (idx, int(person_id))
                if key not in common:
                    continue
                points = np.flatnonzero(valid[person])
                course = obs[person, points[-1]] - obs[person, points[0]]
                pn.require(course[0] != 0, key)
                axis = np.array([np.sign(course[0]), 0.0])
                relative = obs[[sender[i] for i in reference[key][0]], -1] - obs[person, -1]
                masks[key] = sectors(axis, relative)
                angle[key] = np.degrees(np.arctan2(abs(course[1]), abs(course[0])))
    pn.require(set(masks) == set(common), "Unvollständig")
    return masks, np.array([angle[k] for k in common])


def main():
    matched, common, _, stamp, _ = pn.gemeinsame_daten()
    matched["spdiff"] = spdiff_table(stamp)
    pn.require(set(common) <= set(matched["spdiff"]), "SPDiff deckt nicht alle Fälle ab")
    reference = matched["agent_s42"]
    old = geometry(common, reference)
    new, angle = corridor(common, reference)
    names, recordings = np.unique([old[k][1] for k in common], return_inverse=True)
    starts = np.asarray([old[k][2] for k in common])
    blocks = Blocks({"record": {"aufnahme": recordings, "start": starts}}, frames=20, draws=2000, seed=42)
    indices = blocks.of(recordings, starts)
    result = {"art": "10 cm, letzter Ort, t+1; Sektorachse = Korridorlängsachse in Gehrichtung der Zielperson",
              "ziele": len(common), "paare": sum(len(reference[k][0]) for k in common), "bloecke": blocks.count,
              "winkel_gehrichtung_zu_achse_grad": {str(q): float(np.percentile(angle, q)) for q in (50, 90, 95, 100)},
              "geaenderte_zuordnung_prozent": {
                  str(a): 100 * float(np.mean(np.concatenate([new[k][a] != old[k][0][a] for k in common])))
                  for a in (180, 90)},
              "modelle": {}}
    for model, tab in matched.items():
        rows = [tab[k][1] for k in common]
        for key in common:
            np.testing.assert_array_equal(tab[key][0], reference[key][0])
        entry = {"sektoren": {}, "abstand": {}}
        for a in (180, 90):
            labels = [("eingriff", "echt"), ("gradient", "Gradient")]
            if model != "spdiff":
                labels.append(("gewicht", "Attention"))
            entry["sektoren"][str(a)] = {label: evaluate(rows, [new[k][a] for k in common], name, blocks, indices)
                                         for label, name in labels}
            check = evaluate(rows, [old[k][0][a] for k in common], "echt", blocks, indices)
            entry["sektoren"][str(a)]["eingriff_um_gehrichtung"] = {
                n: check[n] for n in ("rang_eins_prozent", "nachbarn_mittel_prozent", "anteil_median_prozent")}
        for radius in (1.0, 2.0, 3.0):
            near = [row["abstand"] <= radius for row in rows]
            share = np.array([row["echt"][m].sum() for row, m in zip(rows, near, strict=True)])
            grad = np.array([row["Gradient"][m].sum() for row, m in zip(rows, near, strict=True)])
            even = np.array([m.mean() for m in near])
            diff, reps = blocks.mean(100 * (share - even), indices)
            entry["abstand"][str(int(radius))] = {
                "eingriff_mittel_prozent": 100 * share.mean(), "gradient_mittel_prozent": 100 * grad.mean(),
                "nachbarn_mittel_prozent": 100 * even.mean(), "differenz_prozentpunkte": float(diff),
                "differenz_blockbootstrap_95": np.quantile(reps, [.025, .975]).tolist()}
        result["modelle"][model] = entry
    print(json.dumps(result, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
