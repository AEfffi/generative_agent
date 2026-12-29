"""Rein lesend: Unterscheiden sich die Modelle untereinander im Sichtfeld? Gepaart über dieselben 609 Zielpersonen, 95-%-Bereich wie in 4.2.5.

    .venv/bin/python -B -W ignore outputs/abschluss_20261115/nachbaranalyse_ergaenzung_20261225/sichtfeld_modelle.py
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path.cwd(); KORR = ROOT / "docs/kapitel4_abstimmung"; sys.path[:0] = [str(KORR), str(ROOT), str(ROOT / "src")]
import pruefe_nachbarn as pn
from pruefe_korridorachse import corridor, spdiff_table
from pruefe_winkel import geometry
from model_comparison.thinning_report import Blocks
matched, common, _, stamp, _ = pn.gemeinsame_daten(); matched["spdiff"] = spdiff_table(stamp); reference = matched["agent_s42"]
old, (masks, _) = geometry(common, reference), corridor(common, reference)
_, recording = np.unique([old[k][1] for k in common], return_inverse=True); start = np.asarray([old[k][2] for k in common])
blocks = Blocks({"record": {"aufnahme": recording, "start": start}}, frames=20, draws=2000, seed=42); draws = blocks.of(recording, start)
area = {k: {"Sichtfeld": masks[k][180], "90-Grad-Sektor": masks[k][90], "Umkreis 2 m": np.asarray(reference[k][1]["abstand"], float) <= 2} for k in common}
names = {"gru": "Social-GRU", "agent_s42": "Policy", "spdiff": "SPDiff", "teacher_d1_s42": "Teacher", "student": "Student", "egomf_w6b_a_orakel": "Ego-MoFlow"}
B = {m: {a: np.array([np.asarray(matched[m][k][1]["echt"], float)[area[k][a]].sum() for k in common]) * 100 for a in area[common[0]]} for m in names}
np.save(Path(__file__).resolve().parent / "gemeinsam.npy", np.array([dict(key=[tuple(map(int, k)) for k in common], aufnahme=recording, start=start)], dtype=object), allow_pickle=True)
stored = json.loads((ROOT / "output/overleaf/kapitel4_25_2026-12-25/werte_425.json").read_text())["modelle"]
for a, short in (("Sichtfeld", "180"), ("90-Grad-Sektor", "90"), ("Umkreis 2 m", "2m")):
    for m in names: assert abs(B[m][a].mean() - stored[m]["D"]["bereiche"][short]["mittel_prozent"]) < 1e-9
print("Schlüssel", common[0], "| Werte wie im Entwurf 4.2.5 bestätigt")
for a in area[common[0]]:
    print("==", a, {names[m]: round(float(B[m][a].mean()), 1) for m in names})
    keys = list(names)
    for i, x in enumerate(keys):
        for y in keys[i + 1:]:
            d, reps = blocks.mean(B[x][a] - B[y][a], draws); lo, hi = np.quantile(reps, [.025, .975])
            print(f"   {names[x]:11s} - {names[y]:11s} {d:+6.1f} ({lo:+.1f} bis {hi:+.1f}) {'gesichert' if lo > 0 or hi < 0 else 'OFFEN'}")
