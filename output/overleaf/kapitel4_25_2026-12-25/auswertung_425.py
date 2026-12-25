"""Sichtfeld gegen 90°-Sektor für 3.4.3 und 4.2.5 (25.12.2026, Claude). Nur gespeicherte Rosen auf val, 10 cm, kein Modelllauf, etwa 1 min.

    .venv/bin/python -B -W ignore output/overleaf/kapitel4_25_2026-12-25/auswertung_425.py

Je Zielperson aus F_ziel (609) der Einflussanteil je Bereich, dann das Mittel. Bereiche wie in eq:sichtfeld, dazu
"seitlich vorn" = Sichtfeld ohne 90°-Sektor. Da seitlich vorn nur nahe Nachbarn liegen können (höchstens eine Korridorbreite
voraus), dieselbe Rechnung noch einmal nur mit Nachbarn bis 2 m und in Abstandsstufen. 95-%-Bereiche: Zeitblöcke wie in 4.2.4.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
KORR = ROOT / "docs/kapitel4_abstimmung"
sys.path[:0] = [str(KORR), str(ROOT), str(ROOT / "src")]
import pruefe_nachbarn as pn  # noqa: E402
from pruefe_korridorachse import corridor, spdiff_table  # noqa: E402
from pruefe_winkel import geometry  # noqa: E402
from model_comparison.thinning_report import Blocks  # noqa: E402

matched, common, _, stamp, _ = pn.gemeinsame_daten()
matched["spdiff"] = spdiff_table(stamp)
reference = matched["agent_s42"]
old, (masks, _) = geometry(common, reference), corridor(common, reference)
_, recording = np.unique([old[k][1] for k in common], return_inverse=True)
start = np.asarray([old[k][2] for k in common])
blocks = Blocks({"record": {"aufnahme": recording, "start": start}}, frames=20, draws=2000, seed=42)
draws = blocks.of(recording, start)

far = {k: np.asarray(reference[k][1]["abstand"], float) for k in common}
area = {k: {"180": masks[k][180], "90": masks[k][90], "seitlich_vorn": masks[k][180] & ~masks[k][90],
            "hinten": ~masks[k][180], "2m": far[k] <= 2} for k in common}
for k in common:
    a = area[k]
    assert not (a["90"] & ~a["180"]).any()  # der Sektor liegt ganz im Sichtfeld
    for name in ("90", "seitlich_vorn", "hinten"):
        a[name + "_bis2m"] = a[name] & a["2m"]
    for low, high in ((0, 1), (1, 2), (2, 3)):
        band = (far[k] > low) & (far[k] <= high)
        for name in ("90", "seitlich_vorn", "hinten"):
            a[f"{name}_{low}bis{high}m"] = a[name] & band
names = list(area[common[0]])
even = {n: np.array([area[k][n].mean() for k in common]) for n in names}


def interval(values):
    return np.quantile(values, [.025, .975]).tolist()


def ratio(top, bottom):
    """Verhältnis der Mittel mit 95-%-Bereich aus denselben Zeitblöcken."""
    (a, ra), (b, rb) = blocks.mean(top, draws), blocks.mean(bottom, draws)
    return dict(wert=float(a / b), bereich=interval(ra / rb))


side = np.concatenate([far[k][area[k]["seitlich_vorn"]] for k in common])
ahead = np.concatenate([far[k][area[k]["90"]] for k in common])
result = {"zielpersonen": len(common), "szenen": len({k[0] for k in common}), "bloecke": blocks.count, "nachbarn": {
    n: dict(mittel_prozent=100 * float(v.mean()), paare=int(sum(area[k][n].sum() for k in common))) for n, v in even.items()},
    "abstand_median_m": {"seitlich_vorn": float(np.median(side)), "seitlich_vorn_max": float(side.max()), "90": float(np.median(ahead)), "90_max": float(ahead.max())},
    "sektor_am_sichtfeld_nachbarn": ratio(even["90"], even["180"]), "modelle": {}}
for model, table in matched.items():
    for k in common:
        np.testing.assert_array_equal(table[k][0], reference[k][0])
    entry = result["modelle"][model] = {}
    for label, field in (("D", "echt"), ("G", "Gradient"), ("Gew", "Attention")):
        if model == "spdiff" and label == "Gew":
            continue
        share = {k: np.asarray(table[k][1][field], float) for k in common}
        B = {n: np.array([share[k][area[k][n]].sum() for k in common]) for n in names}
        first = {n: np.array([area[k][n][int(np.argmax(share[k]))] for k in common], float) for n in names}
        out = entry[label] = {"bereiche": {}, "sektor_am_sichtfeld": ratio(B["90"], B["180"])}
        for n in names:
            diff, reps = blocks.mean(100 * (B[n] - even[n]), draws)
            fdiff, freps = blocks.mean(100 * (first[n] - even[n]), draws)
            out["bereiche"][n] = dict(mittel_prozent=100 * float(B[n].mean()), minus_nachbarn=float(diff), bereich=interval(reps),
                                      vielfaches=ratio(B[n], even[n]), erster_prozent=100 * float(first[n].mean()), erster_minus=float(fdiff), erster_bereich=interval(freps))
        for near in ("", "_bis2m", "_0bis1m", "_1bis2m", "_2bis3m"):  # Einfluss je Nachbar: direkt voraus geteilt durch seitlich vorn
            (a, ra), (b, rb) = blocks.mean(B["90" + near], draws), blocks.mean(even["90" + near], draws)
            (c, rc), (e, re) = blocks.mean(B["seitlich_vorn" + near], draws), blocks.mean(even["seitlich_vorn" + near], draws)
            out["je_nachbar_90_zu_seitlich" + near] = dict(wert=float((a / b) / (c / e)), bereich=interval((ra / rb) / (rc / re)))

check = json.loads((KORR / "korridorachse.json").read_text())["modelle"]  # Gegenprobe gegen die Rechnung vom 23.12.
for model, entry in result["modelle"].items():
    for label, field in (("D", "eingriff"), ("G", "gradient"), ("Gew", "gewicht")):
        for a in ("180", "90"):
            if label in entry:
                c, own = check[model]["sektoren"][a][field], entry[label]["bereiche"][a]
                assert abs(own["minus_nachbarn"] - c["anteil_minus_nachbarn_mittel_prozentpunkte"]) < 1e-6
                assert np.allclose(own["bereich"], c["anteil_minus_nachbarn_blockbootstrap_95"], atol=1e-6) and abs(own["erster_prozent"] - c["rang_eins_prozent"]) < 1e-6
(HERE / "werte_425.json").write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float) + "\n")

f = lambda v: f"{v['wert']:5.2f} [{v['bereich'][0]:.2f}; {v['bereich'][1]:.2f}]"  # noqa: E731
print(result["zielpersonen"], "Zielpersonen,", result["szenen"], "Szenen,", result["bloecke"], "Blöcke; Abstand:", result["abstand_median_m"])
print("Nachbarn, Mittel in %:", {n: round(v["mittel_prozent"], 1) for n, v in result["nachbarn"].items()})
print("Paare:", {n: v["paare"] for n, v in result["nachbarn"].items()}, "\nSektor am Sichtfeld, Nachbarn:", f(result["sektor_am_sichtfeld_nachbarn"]))
for model, entry in result["modelle"].items():
    for label, out in entry.items():
        b = out["bereiche"]
        print(f"{model:22s}{label:4s}", *(f"{n[:9]} {b[n]['mittel_prozent']:5.1f} ({b[n]['minus_nachbarn']:+5.1f} [{b[n]['bereich'][0]:+.1f};{b[n]['bereich'][1]:+.1f}])" for n in ("180", "90", "seitlich_vorn", "hinten", "2m")))
        print(" " * 26, "erster:", *(f"{n[:9]} {b[n]['erster_prozent']:5.1f}" for n in ("180", "90", "seitlich_vorn", "2m")), "| Sektor/Sichtfeld", f(out["sektor_am_sichtfeld"]))
        print(" " * 26, "Vielfaches bis 2 m: voraus", f(b["90_bis2m"]["vielfaches"]), "seitlich", f(b["seitlich_vorn_bis2m"]["vielfaches"]), "hinten", f(b["hinten_bis2m"]["vielfaches"]))
        print(" " * 26, "je Nachbar voraus/seitlich: alle", f(out["je_nachbar_90_zu_seitlich"]), "bis 2 m", f(out["je_nachbar_90_zu_seitlich_bis2m"]), "0-1", f(out["je_nachbar_90_zu_seitlich_0bis1m"]), "1-2", f(out["je_nachbar_90_zu_seitlich_1bis2m"]), "2-3", f(out["je_nachbar_90_zu_seitlich_2bis3m"]))
