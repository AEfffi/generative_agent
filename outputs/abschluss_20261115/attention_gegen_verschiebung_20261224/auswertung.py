"""Attention und Eingabegradient gegen die Punktverschiebung, alle Modelle auf denselben 609 Fällen (24.12.2026).

Nur gespeicherte Rosen (63 val-Fenster, 10 cm, nur der letzte beobachtete Ort, Antwort bei t+1), kein Modelllauf.
Anteile je Nachbar kommen unverändert aus attention_flaeche.targets, die Fälle aus pruefe_nachbarn.gemeinsame_daten.
Neu sind: 95-%-Bereiche (Bootstrap über 8-s-Blöcke wie in korridorachse.json), Anteile nach Abstand und die Gegenprobe
"Weglassen": Wie gut nennt jedes Maß die Nachbarn, deren Fehlen den nächsten Ort der Zielperson am stärksten ändert?

    PYTHONPATH=.:src:docs/kapitel4_abstimmung .venv/bin/python -B -W ignore \
        outputs/abschluss_20261115/attention_gegen_verschiebung_20261224/auswertung.py
"""
import json
from pathlib import Path

import numpy as np

import pruefe_nachbarn as pn
from pruefe_korridorachse import spdiff_table
from pruefe_winkel import geometry
from model_comparison.thinning_report import Blocks

HERE = Path(__file__).resolve().parent
NAMES = {"gru": "Social-GRU", "agent_s42": "Agenten-Policy", "spdiff": "SPDiff", "teacher_d1_s42": "MoFlow Teacher",
         "student": "MoFlow Student", "egomf_w6b_a": "CAT-K A, Medoid", "egomf_w6b_a_orakel": "Ego-MoFlow"}
READINGS = {"Verschiebung": "echt", "Gradient": "Gradient", "Attention": "Attention", "Nähe": "Nähe", "gleich verteilt": None}
EDGES = (0.0, 1.0, 2.0, 4.0, np.inf)

matched, common, _, stamp, _ = pn.gemeinsame_daten()
matched["spdiff"] = spdiff_table(stamp)
place = geometry(common, matched["agent_s42"])
_, recordings = np.unique([place[k][1] for k in common], return_inverse=True)
starts = np.asarray([place[k][2] for k in common])
blocks = Blocks({"record": {"aufnahme": recordings, "start": starts}}, frames=20, draws=2000, seed=42)
owner = blocks.of(recordings, starts)
members = [np.flatnonzero(owner == b) for b in range(blocks.count)]


def ranks(values):
    order = np.argsort(values, kind="stable")
    out = np.empty(len(values))
    out[order] = np.arange(len(values))
    for value in np.unique(values):
        same = values == value
        out[same] = out[same].mean()
    return out


def spearman(a, b):
    a, b = ranks(a), ranks(b)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else np.nan


def top(values, k):
    return set(np.argsort(-values, kind="stable")[:k].tolist())


def compare(target, reading):
    """Je Fall: Rang eins gleich, gemeinsame unter den ersten drei, Deckung, Rangkorrelation über alle Nachbarn."""
    return [float(top(target, 1) == top(reading, 1)), len(top(target, 3) & top(reading, 3)) / 3,
            float(np.minimum(target, reading).sum()), spearman(target, reading)]


def interval(values, statistic):
    """Kennzahl und 95-%-Bereich, ganze Zeitblöcke gezogen (dieselben Ziehungen für alle Modelle und Maße)."""
    draws = []
    for weight in blocks.multiplicity:
        rows = np.concatenate([np.repeat(members[b], int(n)) for b, n in enumerate(weight) if n])
        draws.append(statistic(values[rows]))
    return [float(statistic(values)), *map(float, np.quantile(draws, [.025, .975]))]


def share(row, name):
    return np.full(len(row["echt"]), 1 / len(row["echt"])) if name is None else np.asarray(row[name], dtype=float)


result = {"faelle": len(common), "fenster": len({i for i, _ in common}), "bloecke": blocks.count, "stempel": stamp["stamp_id"],
          "modelle": {}}
raw = {}
for model, label in NAMES.items():
    rows = [matched[model][k][1] for k in common]
    entry = {"name": label, "gegen_verschiebung": {}, "gegen_weglassen": {}, "abstand": {}}
    has = {name: all(np.isfinite(share(r, key)).all() for r in rows) for name, key in READINGS.items()}
    for goal, target in (("gegen_verschiebung", "echt"), ("gegen_weglassen", "Weglassen")):
        if not all(np.isfinite(r[target]).all() for r in rows):
            entry[goal] = None
            continue
        for name, key in READINGS.items():
            if not has[name] or key == target:
                continue
            table = np.array([compare(r[target], share(r, key)) for r in rows])
            if name == "gleich verteilt":                       # Rang eins und Top 3 bei zufälliger Wahl
                table[:, 0] = [1 / len(r["echt"]) for r in rows]
                table[:, 1] = [min(3, len(r["echt"])) / len(r["echt"]) for r in rows]
                table[:, 3] = 0
            raw[model, goal, name] = table
            entry[goal][name] = {"rang_eins": interval(table[:, 0], np.mean), "top3": interval(table[:, 1], np.mean),
                                 "deckung_mittel": interval(table[:, 2], np.mean), "deckung_median": interval(table[:, 2], np.median),
                                 "rangkorrelation": interval(table[:, 3], np.nanmedian)}
    for low, high in zip(EDGES[:-1], EDGES[1:]):
        cell = {name: float(np.mean([share(r, key)[(r["abstand"] >= low) & (r["abstand"] < high)].sum() for r in rows]))
                for name, key in READINGS.items() if has[name]}
        entry["abstand"][f"{low:g}-{high:g}"] = cell
    entry["nachbarn_median"] = float(np.median([len(r["echt"]) for r in rows]))
    entry["eigengewicht_median"] = float(np.median([r["eigen"] for r in rows]))
    # gepaarte Unterschiede in der Deckung, in Prozentpunkten
    for goal, one, two in (("gegen_verschiebung", "Gradient", "Attention"), ("gegen_verschiebung", "Attention", "gleich verteilt"),
                           ("gegen_weglassen", "Verschiebung", "Attention"), ("gegen_weglassen", "Verschiebung", "Gradient"),
                           ("gegen_weglassen", "Attention", "gleich verteilt")):
        if (model, goal, one) in raw and (model, goal, two) in raw:
            gap = raw[model, goal, one][:, 2] - raw[model, goal, two][:, 2]
            entry.setdefault("unterschied_deckung", {})[f"{goal}: {one} minus {two}"] = [100 * v for v in interval(gap, np.mean)]
    result["modelle"][model] = entry

known = json.loads((pn.HERE / "nachbarn.json").read_text())["modelle"]
for model, old in known.items():                                 # Abgleich mit den schon geprüften Zahlen
    for name in ("Gradient", "Attention"):
        new, was = result["modelle"][model]["gegen_verschiebung"][name], old["gemeinsam"][name]
        assert abs(new["rang_eins"][0] - was["wichtigster_gleich"]) < 1e-12 and abs(new["deckung_median"][0] - was["deckung_median"]) < 1e-12
result["abgleich"] = "Rang eins und Deckung (Median) von Gradient und Attention stimmen für sechs Modelle mit nachbarn.json überein"
(HERE / "ergebnis.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")

show = lambda v, f=100, d=0: f"{f * v[0]:.{d}f} [{f * v[1]:.{d}f}; {f * v[2]:.{d}f}]"
print(result["abgleich"], "|", len(common), "Fälle,", result["fenster"], "Fenster,", blocks.count, "Blöcke")
for goal in ("gegen_verschiebung", "gegen_weglassen"):
    print("\n==", goal)
    for model, entry in result["modelle"].items():
        for name, cell in (entry[goal] or {}).items():
            print(f"{entry['name']:16s} {name:16s} Rang1 {show(cell['rang_eins']):16s} Top3 {show(cell['top3']):16s} "
                  f"Deckung Mittel {show(cell['deckung_mittel']):16s} Median {show(cell['deckung_median']):16s} Spearman {show(cell['rangkorrelation'], 1, 2)}")
print("\n== Unterschiede der Deckung in Prozentpunkten")
for entry in result["modelle"].values():
    for name, v in entry.get("unterschied_deckung", {}).items():
        print(f"{entry['name']:16s} {name:52s} {v[0]:+.1f} [{v[1]:+.1f}; {v[2]:+.1f}]")
print("\n== Anteile nach Abstand in % (0-1, 1-2, 2-4, über 4 m)")
for entry in result["modelle"].values():
    for name in READINGS:
        if name in entry["abstand"]["0-1"]:
            print(f"{entry['name']:16s} {name:16s}", " ".join(f"{100 * cell[name]:5.1f}" for cell in entry["abstand"].values()))
