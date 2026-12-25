"""SPDiff in den 10-cm-Vergleich von 4.2.4/4.2.5 aufnehmen (22.12.2026, Claude). Keine Inferenz.

Rechnet mit den Funktionen aus pruefe_nachbarn.py und pruefe_winkel.py. gemeinsame_daten() bestätigt dabei zuerst die
sechs bisherigen Varianten gegen ergebnis.json. Danach gilt für alle sieben die neue gemeinsame Zielmenge.
SPDiff hat kein gelerntes Gewicht; seine Spalte "Attention" (fester Abstandskern) wird deshalb nicht berichtet.

    .venv/bin/python -B docs/kapitel4_abstimmung/pruefe_spdiff.py > docs/kapitel4_abstimmung/spdiff.json
"""
import json

import numpy as np

import pruefe_nachbarn as pn
from pruefe_winkel import evaluate, geometry
from model_comparison.thinning_report import Blocks

FOLDER = pn.ROOT / "outputs/abschluss_20261115/nachbarrose_t1_punkt"
SHA = "13b4a3ddf599c90708075289165c702f70cf91209c8f92f7e1abb29d23d8ff1e"  # SPDiff v1, E1


def number(value):
    return None if isinstance(value, float) and not np.isfinite(value) else value


def main():
    matched, old_common, report, stamp, _ = pn.gemeinsame_daten()
    import importlib.util
    spec = importlib.util.spec_from_file_location("orakel_auswertung", pn.ROSES / "auswertung.py")
    source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source)
    an = source.base
    pn.require(pn.read(FOLDER / "lauf.json")["stamp_id"] == stamp["stamp_id"], "Anderer Stempel")
    shifts, directions = tuple(stamp["verschiebungen_m"]), np.array(stamp["richtungen"])
    bands = an.eb.wall_bands()
    args = (bands, directions, shifts, shifts.index(0.1))
    files = [str(FOLDER / f"teile/spdiff/szene_{i:04d}.npz") for i in stamp["indizes"]]
    base = null = 0.0
    for path, index in zip(files, stamp["indizes"], strict=True):
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            pn.require((meta["stamp"], meta["modell"], meta["index"]) == (stamp["stamp_id"], "spdiff", index), path)
            if not meta["leer"]:
                pn.require(meta["checkpoint"]["sha256"] == SHA, path)
                base = max(base, float(data["grundlauf_abweichung_m"]))
                null = max(null, float(data["null_m"]))
    shares = an.shares(files, *args)
    rows = [row for path in files for row in an.af.targets(path, *args)]
    table = {}
    for (key, (ids, values)), row in zip(shares.items(), rows, strict=True):
        np.testing.assert_allclose(values, row["echt"], rtol=1e-12, atol=1e-14)
        table[key] = (ids, row)
    matched["spdiff"] = table
    common = sorted(set(old_common) & set(table))
    reference = matched["agent_s42"]
    for key in common:
        np.testing.assert_array_equal(table[key][0], reference[key][0])
        np.testing.assert_array_equal(table[key][1]["vorn"], reference[key][1]["vorn"])
        np.testing.assert_allclose(table[key][1]["abstand"], reference[key][1]["abstand"], atol=1e-6)
    geo = geometry(common, reference)
    names, recordings = np.unique([geo[k][1] for k in common], return_inverse=True)
    starts = np.asarray([geo[k][2] for k in common])
    blocks = Blocks({"record": {"aufnahme": recordings, "start": starts}}, frames=20, draws=2000, seed=42)
    indices = blocks.of(recordings, starts)
    out = {}
    for model, tab in matched.items():
        chosen = [tab[k][1] for k in common]
        stats = an.af.measures(chosen)
        learned = model != "spdiff"
        out[model] = {
            "ziele_vorher": len(tab), "messgrenze_ueber_median": stats["echt"]["ueber_messgrenze_median"],
            "rang_eins": {n: stats[n]["wichtigster_gleich"] for n in ("Gradient", "Attention", "Nähe", "Zufall")
                          if learned or n != "Attention"},
            "deckung": {n: stats[n]["deckung_median"] for n in ("Gradient", "Attention", "Nähe", "Zufall")
                        if learned or n != "Attention"},
            "konzentration": an.concentration(chosen), "nah_fern": an.near_far(chosen),
            "sektoren": {str(a): {label: evaluate(chosen, [geo[k][0][a] for k in common], name, blocks, indices)
                                  for label, name in (("eingriff", "echt"), ("gradient", "Gradient"))}
                         for a in (180, 90)}}
    print(json.dumps({"laufstempel": stamp["stamp_id"], "ziele_bisher": len(old_common), "ziele": len(common),
                      "fenster": len({k[0] for k in common}), "bloecke": blocks.count,
                      "paare": sum(len(reference[k][0]) for k in common),
                      "spdiff_pruefung": {"grundlauf_m": base, "null_m": null},
                      "spdiff_richtung": an.r1(files, bands, directions, shifts), "modelle": out},
                     ensure_ascii=False, indent=1, default=number))


if __name__ == "__main__":
    main()
