"""Modelle untereinander bei 10 cm: Reagieren sie bei derselben Zielperson auf dieselben Nachbarn? (25.12.2026)

Offener Punkt aus docs/Parkplatz_2026-11-30.md (Nr. 5), bisher nur bei 30 cm gerechnet. Nur gespeicherte Rosen, kein Modelllauf:
dieselben 609 Zielpersonen und dieselben Nachbarn für alle sechs Modelle wie in 4.2.4 (val, letzter beobachteter Ort, erster Schritt).
Je Maß (Punktverschiebung, Gradient, Entfernen) und Modellpaar: gleicher einflussreichster Nachbar und mittlere Deckung der Einflussanteile,
95-%-Bereiche mit denselben 17 Zeitblöcken und Ziehungen wie in attention_gegen_verschiebung_20261224/auswertung.py.

    PYTHONPATH=.:src:docs/kapitel4_abstimmung .venv/bin/python -B -W ignore \
        outputs/abschluss_20261115/modelle_untereinander_20261225/auswertung.py
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np

import pruefe_nachbarn as pn
from pruefe_korridorachse import spdiff_table
from pruefe_winkel import geometry
from model_comparison.thinning_report import Blocks

HERE = Path(__file__).resolve().parent
NAMES = {"gru": "Social-GRU", "agent_s42": "Agenten-Policy", "spdiff": "SPDiff", "teacher_d1_s42": "MoFlow-Teacher", "student": "MoFlow-Student",
         "egomf_w6b_a_orakel": "Ego-MoFlow"}
MEASURES = {"Punktverschiebung": "echt", "Gradient": "Gradient", "Entfernen": "Weglassen"}

matched, common, _, stamp, _ = pn.gemeinsame_daten()
matched["spdiff"] = spdiff_table(stamp)
place = geometry(common, matched["agent_s42"])
_, recordings = np.unique([place[k][1] for k in common], return_inverse=True)
starts = np.asarray([place[k][2] for k in common])
blocks = Blocks({"record": {"aufnahme": recordings, "start": starts}}, frames=20, draws=2000, seed=42)
owner = blocks.of(recordings, starts)
weight = np.asarray(blocks.multiplicity, float)                                   # Ziehungen x Blöcke
count = np.bincount(owner, minlength=blocks.count).astype(float)


def interval(values):
    """Mittel und 95-%-Bereich in Prozent, ganze Zeitblöcke gezogen."""
    values = 100 * np.asarray(values, float)
    draws = weight @ np.bincount(owner, values, minlength=blocks.count) / (weight @ count)
    return [float(values.mean()), *map(float, np.quantile(draws, [.025, .975]))]


share = {}                                                                        # Anteile, für alle Modelle in derselben Reihenfolge der Nachbarn
for k in common:
    base = np.sort(np.asarray(matched["student"][k][0], int))
    for m in NAMES:
        ids, row = matched[m][k]
        order = np.argsort(np.asarray(ids, int))
        assert (np.asarray(ids, int)[order] == base).all()
        share[m, k] = {name: np.asarray(row[key], float)[order] for name, key in MEASURES.items()} | {"Abstand": np.asarray(row["abstand"], float)[order], "ids": base}

first = lambda m, k, name: int(np.argmax(share[m, k][name]))  # noqa: E731
result = {"faelle": len(common), "fenster": len({c[0] for c in common}), "bloecke": blocks.count, "zufall_gleicher_nachbar": 100 * float(np.mean([1 / len(share["student", k]["ids"]) for k in common])), "paare": {}}
print(len(common), "Zielpersonen,", blocks.count, "Zeitblöcke | zufällig gleicher Nachbar", round(result["zufall_gleicher_nachbar"], 1), "%")
for name in MEASURES:
    print("\n==", name)
    for a, b in combinations(NAMES, 2):
        same = [first(a, k, name) == first(b, k, name) for k in common]
        cover = [np.minimum(share[a, k][name], share[b, k][name]).sum() for k in common]
        cell = result["paare"].setdefault(name, {})[f"{NAMES[a]} | {NAMES[b]}"] = {"gleicher_nachbar": interval(same), "deckung": interval(cover)}
        s, c = cell["gleicher_nachbar"], cell["deckung"]
        print(f"{NAMES[a]:15s} {NAMES[b]:15s} gleicher Nachbar {s[0]:5.1f} [{s[1]:.1f}; {s[2]:.1f}]   Deckung {c[0]:5.1f} [{c[1]:.1f}; {c[2]:.1f}]")

name = "Punktverschiebung"
near = {NAMES[m]: interval([first(m, k, name) == int(np.argmin(share[m, k]["Abstand"])) for k in common]) for m in NAMES}
differ = np.array([len({first(m, k, name) for m in NAMES}) for k in common])
result["einflussreichster_ist_der_naechste"], result["verschiedene_nachbarn_je_person"] = near, {int(n): 100 * float(np.mean(differ == n)) for n in range(1, 7)}
print("\neinflussreichster Nachbar ist zugleich der nächste, %:", {k: round(v[0], 1) for k, v in near.items()})
print("so viele verschiedene einflussreichste Nachbarn nennen die sechs Modelle, % der Zielpersonen:", {k: round(v, 1) for k, v in result["verschiedene_nachbarn_je_person"].items()})

case = next(k for k in common if tuple(k) == (252, 130))                          # Beispiel aus 4.2.4
table = {}
for m in NAMES:
    row = share[m, case]
    table[NAMES[m]] = {n: [int(row["ids"][first(m, case, n)]), 100 * float(row[n].max()), float(row["Abstand"][first(m, case, n)])] for n in MEASURES}
    ids, plain = matched[m][case]
    weights = np.asarray(plain["Attention"], float)                               # Paargewicht oder Attention, SPDiff hat keine
    s = int(np.argmax(weights)) if np.isfinite(weights).all() else None
    table[NAMES[m]]["Gewicht"] = None if s is None else [int(ids[s]), 100 * float(weights[s]), float(plain["abstand"][s])]
result["person_130"] = table
print("\nZielperson 130 (Szene 252), einflussreichster Nachbar, Anteil in %, Abstand in m:")
for m, row in table.items():
    print(f"  {m:15s}", " | ".join(f"{n} {v[0]} {v[1]:.2f} % {v[2]:.1f} m" if v else f"{n} --" for n, v in row.items()))
(HERE / "ergebnis.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
