"""Rechnet die Werte aus ../ergebnis.json noch einmal, direkt nach den Formeln aus 3.4, ohne die Auswertungsfunktionen des Projekts.

    .venv/bin/python -B outputs/moflow_baseline/nachbarrose_t1_punkt/pruefung/nachrechnen.py

Gültige Richtungen nach eq:gueltige_richtung (Kontaktgrenze 0,2751 m, Wandgrenze 0,1773 m, Gang bis |x| = 4,25 m), Reaktion nach eq:reaktion,
Anteile, Bereiche und Deckung nach 3.4.2 und 3.4.3, Zeitblöcke von 20 Bildern mit eigener Ziehung. Etwa 20 s.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FOLDER = HERE.parent
ROOT = FOLDER.parents[2]
MAIN = ROOT / "outputs/abschluss_20261115/nachbarrose_t1_punkt/teile"
PLACES = {"original_teacher": FOLDER / "teile", "original_student": FOLDER / "teile", "teacher_d1_s42": MAIN, "student": MAIN, "gru": MAIN, "agent_s42": MAIN,
          "egomf_student": ROOT / "outputs/ego_moflow/ego_moflow_w6b_20261205/nachbarrose_t1_punkt/teile",
          "egomf_w6b_a": ROOT / "outputs/ego_moflow/ego_moflow_w6b_20261205/nachbarrose_t1_punkt/teile",
          "egomf_w6b_a_orakel": ROOT / "outputs/ego_moflow/ego_moflow_orakel_20261211/nachbarrose_t1_punkt/teile"}
D_KON, D_WAND, EPS = 0.2750649154186249, 0.1773190501332283, 0.1  # ungerundet, sonst kippen einzelne Richtungen
ANGLES = np.arange(24) * np.pi / 12
E = np.stack([np.cos(ANGLES), np.sin(ANGLES)], axis=1)


def valid_directions(place, width):
    """[Person, Richtung]: Nachbar j steht nach der Verschiebung niemandem und keiner Wand zu nahe."""
    moved = place[:, None] + EPS * E[None]  # [j, Richtung, 2]
    before = np.linalg.norm(place[:, None] - place[None], axis=-1)
    after = np.linalg.norm(moved[:, :, None] - place[None, None], axis=-1)
    free = after >= np.minimum(D_KON, before)[:, None] - 1e-9
    free[np.arange(len(place)), :, np.arange(len(place))] = True
    wall_before = np.minimum(place[:, 1], width - place[:, 1])
    wall_after = np.minimum(moved[..., 1], width - moved[..., 1])
    wall = (wall_after >= np.minimum(D_WAND, wall_before)[:, None] - 1e-9) | (np.abs(moved[..., 0]) > 4.25) | (np.abs(place[:, 0]) > 4.25)[:, None]  # außerhalb gibt es keinen Wandabstand davor
    return free.all(-1) & wall


def scene(path):
    with np.load(path) as z:
        meta = json.loads(str(z["meta"]))
        if meta["leer"]:
            return
        place = z["beobachtet"][:, -1].astype(float)
        ok = valid_directions(place, 3.0 if "-300-" in meta["aufnahme"] else 3.6)[z["sender"]]
        push = np.sqrt((z["schub"][:, :, :, 0, 0].astype(float) ** 2).sum(-1))  # [Ziel, Nachbar, Richtung], 10 cm, erster Schritt
        gone = np.sqrt((z["weg"][:, :, 0].astype(float) ** 2).sum(-1))
        J = z["jacobi"][:, :, :, -1].astype(float)  # [Ziel, Δ, Nachbar, xy] am letzten Ort
        seen, first = z["gueltig"].astype(bool), z["gueltig"].argmax(1)
        for t, i in enumerate(z["ziel"]):
            use = np.array([n for n, j in enumerate(z["sender"]) if j != i and ok[n].any()])
            D = np.array([push[t, n][ok[n]].mean() for n in use])
            peak = np.array([push[t, n][ok[n]].max() for n in use])
            G = np.array([np.linalg.norm(EPS * E @ J[t, :, n].T, axis=1)[ok[n]].mean() for n in use])
            way = z["beobachtet"][i, -1, 0] - z["beobachtet"][i, first[i], 0]
            delta = place[z["sender"][use]] - place[i]
            along = delta[:, 0] * np.sign(way)
            yield (meta["index"], int(z["ziel_id"][t])), {
                "D": D, "G": G, "E": gone[t, use], "A": np.nan_to_num(z["gewicht"][t, use, 0].astype(float)), "zaehlt": (peak >= 1e-5).sum() >= 3,
                "2m": np.linalg.norm(delta, axis=1) <= 2, "180": along > 0, "90": along > np.abs(delta[:, 1]), "zeit": (meta["aufnahme"], meta["start_frame"])}


def main():
    told = json.loads((FOLDER / "ergebnis.json").read_text(encoding="utf-8"))
    cases = {name: dict(row for path in sorted((PLACES[name] / name).glob("szene_*.npz")) for row in scene(path)) for name in PLACES if name in told["modelle"]}
    fixed = [name for name in ("gru", "agent_s42", "teacher_d1_s42", "student", "egomf_w6b_a", "egomf_w6b_a_orakel")]
    common = sorted(set.intersection(*({k for k, c in cases[name].items() if c["zaehlt"]} for name in fixed)))
    assert len(common) == told["zielpersonen"], len(common)
    start = {}
    for key in common:
        record, frame = cases["gru"][key]["zeit"]
        start[record] = min(start.get(record, frame), frame)
    block = [(cases["gru"][k]["zeit"][0], (cases["gru"][k]["zeit"][1] - start[cases["gru"][k]["zeit"][0]]) // 20) for k in common]
    names = sorted(set(block))
    member = np.array([names.index(b) for b in block])
    rng, drawn = np.random.default_rng(7), []
    for record in sorted(start):
        own = [n for n, b in enumerate(names) if b[0] == record]
        drawn.append(rng.choice(own, size=(4000, len(own))))
    weight = np.stack([np.bincount(row, minlength=len(names)) for row in np.concatenate(drawn, axis=1)])

    def mean(values):
        total, count = np.bincount(member, values, len(names)), np.bincount(member, minlength=len(names))
        return values.mean(), np.quantile((weight @ total) / (weight @ count), [.025, .975])

    def cells(c):
        share = {n: c[n] / c[n].sum() for n in "DGAE"}
        out = {"staerkster_mm": 1000 * c["D"].max(), "nah_mm": 1000 * c["D"][c["2m"]].sum(), "fern_mm": 1000 * c["D"][~c["2m"]].sum(), "groesster_anteil": 100 * share["D"].max()}
        for n, s in share.items():
            out |= {f"B_{n}_{a}": 100 * s[c[a]].sum() for a in ("180", "90", "2m")}
            for scale in "DE":
                if n != scale and not (scale == "D" and n == "D"):
                    out |= {f"gleich_{scale}_{n}": 100.0 * (s.argmax() == share[scale].argmax()), f"deckung_{scale}_{n}": 100 * (1 - 0.5 * np.abs(s - share[scale]).sum())}
        return out

    worst, edge, count, table = 0.0, 0.0, 0, {}
    for name, own in cases.items():
        rows = [cells(own[k]) for k in common]
        table[name] = {m: np.array([r[m] for r in rows]) for m in rows[0]}
        for measure, values in table[name].items():
            if measure not in told["modelle"][name]:
                continue
            value, interval = mean(values)
            old = told["modelle"][name][measure]
            worst, count = max(worst, abs(value - old["wert"]) / max(abs(old["wert"]), 1e-9)), count + 1
            edge = max(edge, *(abs(a - b) / max(old["bereich"][1] - old["bereich"][0], 1e-9) for a, b in zip(interval, old["bereich"])))
    signs = 0
    for title, cell in told["vergleiche"].items():
        a, b = title.split(" - ")
        for measure, old in cell.items():
            if measure in table[a] and measure in table[b]:
                value, (low, high) = mean(table[a][measure] - table[b][measure])
                assert abs(value - old["differenz"]) < 1e-3 * max(1.0, abs(old["differenz"])), (title, measure, value, old)
                clear = lambda lo, hi, d: lo * hi > 0 and min(abs(lo), abs(hi)) > 0.1 * abs(d)  # noqa: E731  Randfälle dürfen bei anderer Ziehung kippen
                assert not (clear(*old["bereich"], value) and low * high < 0), (title, measure)
                signs += 1
    print(f"{len(cases)} Modelle, {len(common)} Zielpersonen, {len(names)} Zeitblöcke: {count} Mittelwerte, größte relative Abweichung {worst:.1e}; "
          f"Bereichsgrenzen höchstens {100 * edge:.0f} % der Bereichsbreite verschoben (andere Ziehung); {signs} Vergleiche bestätigt")
    assert worst < 1e-5, worst


if __name__ == "__main__":
    main()
