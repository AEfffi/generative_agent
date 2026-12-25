"""Explorative Prüfung für 4.2.5. Lokale 10-cm-Rosen, keine neue Inferenz.

Erste Wahl auf der gesamten zugelassenen Sendermenge. Erst danach wird die
Lage der Person am unveränderten Anker bestimmt. Eine Zeile je Ziel und Fenster.
"""
import json

import numpy as np

from pruefe_nachbarn import ROOT, HERE, read, require, gemeinsame_daten
from model_comparison.thinning_report import Blocks


def sectors(course, relative):
    # Kein Kosinus von pi/2. Die offene Halbebene stimmt exakt mit 3.4.3 überein.
    forward = relative @ course
    side = relative[:, 0] * course[1] - relative[:, 1] * course[0]
    return {180: forward > 0, 90: forward > np.abs(side)}


def geometry(common, reference):
    output = {}
    folder = ROOT / "outputs/abschluss_20261115/nachbarrose_t1_punkt/teile/agent_s42"
    for idx in sorted({i for i, _ in common}):
        with np.load(folder / f"szene_{idx:04d}.npz", allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            obs = data["beobachtet"].astype(np.float64)
            valid = data["gueltig"].astype(bool)
            sender = dict(zip(data["sender_id"].tolist(), data["sender"].tolist(), strict=True))
            for person_id, person in zip(data["ziel_id"], data["ziel"], strict=True):
                key = (idx, int(person_id))
                if key not in reference or key not in common:
                    continue
                ids, row = reference[key]
                points = np.flatnonzero(valid[person])
                course = obs[person, points[-1]] - obs[person, points[0]]
                require(len(points) >= 2 and np.linalg.norm(course) >= .12 * (points[-1]-points[0]), key)
                relative = obs[[sender[i] for i in ids], -1] - obs[person, -1]
                np.testing.assert_allclose(np.linalg.norm(relative, axis=1), row["abstand"], atol=2e-6)
                angular = sectors(course, relative)
                np.testing.assert_array_equal(angular[180], row["vorn"])
                require(np.all(~angular[90] | angular[180]), key)
                output[key] = (angular, meta["aufnahme"], int(meta["start_frame"]))
    require(set(output) == set(common), "Unvollständige Geometrie")
    return output


def evaluate(rows, masks, name, blocks, indices):
    indicator, mass, chance, ties = [], [], [], 0
    for row, mask in zip(rows, masks, strict=True):
        weights = row[name]
        require(np.isfinite(weights).all() and np.isclose(weights.sum(), 1), name)
        ties += int(np.sum(weights == weights.max()) > 1)
        indicator.append(mask[int(np.argmax(weights))])  # erster Sender bei exaktem Gleichstand
        chance.append(np.mean(mask))
        mass.append(weights[mask].sum())
    indicator = np.asarray(indicator, dtype=float)
    chance = np.asarray(chance)
    mass_diff, mass_reps = blocks.mean(100 * (np.asarray(mass) - chance), indices)
    require(np.isfinite(mass_reps).all(), "Leere Ziehung")
    diff, reps = blocks.mean(100 * (indicator - chance), indices)
    np.testing.assert_allclose(diff, 100*(indicator.mean()-chance.mean()), atol=1e-10)
    require(np.isfinite(reps).all(), "Leere Ziehung")
    return {
        "n": len(indicator), "rang_eins_im_sektor": int(indicator.sum()),
        "gleichstand": ties, "rang_eins_prozent": 100*indicator.mean(),
        "nachbarn_mittel_prozent": 100*chance.mean(),
        "differenz_prozentpunkte": diff,
        "differenz_blockbootstrap_95": np.quantile(reps, [.025, .975]).tolist(),
        "anteil_minus_nachbarn_mittel_prozentpunkte": mass_diff,
        "anteil_minus_nachbarn_blockbootstrap_95": np.quantile(mass_reps, [.025, .975]).tolist(),
        "anteil_median_prozent": 100*np.median(mass),
        "nachbarn_median_prozent": 100*np.median(chance),
    }


def main():
    demo = sectors(np.array([1., 0.]), np.array([[1., 0.], [1., 1.], [0., 1.], [-1., 0.]]))
    np.testing.assert_array_equal(demo[180], [True, True, False, False])
    np.testing.assert_array_equal(demo[90], [True, False, False, False])
    matched, common, report, stamp, _ = gemeinsame_daten()
    previous = read(HERE / "nachbarn.json")
    require(report == previous["modelle"] and len(common) == previous["gemeinsame_ziele"],
            "Vergleichsbestand hat sich geändert")
    geo = geometry(common, matched["agent_s42"])
    names, recordings = np.unique([geo[k][1] for k in common], return_inverse=True)
    starts = np.asarray([geo[k][2] for k in common])
    blocks = Blocks({"record": {"aufnahme": recordings, "start": starts}}, frames=20, draws=2000, seed=42)
    indices = blocks.of(recordings, starts)
    result = {
        "art": "Explorative Ergänzung zu 3.4.3, 10 cm, nur der letzte beobachtete Ort des Nachbarn verändert.",
        "laufstempel": stamp["stamp_id"], "ziele": len(common),
        "fenster": len({k[0] for k in common}), "bloecke": blocks.count,
        "verfahren": "Anteil nach a_ij. Gewicht bei Policy und GRU = Paargewicht. Offene Sektoren. "
                     "Zeitblöcke ab erstem auswertbaren Fenster je Aufnahme, 8 s, 2000 Ziehungen, Seed 42.",
        "aufnahmen": {str(n): {"ziele": int(sum(recordings == r)), "bloecke": len(blocks.per_recording[r])}
                      for r, n in enumerate(names)},
        "sektoren": {},
    }
    for angle in [180, 90]:
        cells = {}
        masks = [geo[k][0][angle] for k in common]
        for model, tab in matched.items():
            rows = [tab[k][1] for k in common]
            cells[model] = {label: evaluate(rows, masks, name, blocks, indices) for label, name in
                            [("eingriff", "echt"), ("gradient", "Gradient"), ("gewicht", "Attention")]}
            if angle == 180:
                for label, name in [("eingriff", "echt"), ("gradient", "Gradient"), ("gewicht", "Attention")]:
                    old = report[model]["gemeinsam"]
                    np.testing.assert_allclose(cells[model][label]["anteil_median_prozent"],
                                               100*old[name]["von_vorn_median"], atol=1e-9)
                    np.testing.assert_allclose(cells[model][label]["nachbarn_median_prozent"],
                                               100*old["Zufall"]["von_vorn_median"], atol=1e-9)
        result["sektoren"][str(angle)] = cells
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
