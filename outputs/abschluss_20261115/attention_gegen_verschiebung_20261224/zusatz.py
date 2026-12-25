"""Zwei Zusatzfragen zu auswertung.py (24.12.2026), nur gespeicherte Rosen, kein Modelllauf:

1. Liegt die Abweichung der MoFlow-Attention nur am 4-m-Radius? Dafür werden nur die Nachbarn bis 4 m betrachtet und alle
   Anteile innerhalb von 4 m neu auf 1 gebracht (Fälle mit mindestens 3 solchen Nachbarn).
2. Gilt das Bild auch bei 30 cm statt 10 cm?

    PYTHONPATH=.:src:docs/kapitel4_abstimmung .venv/bin/python -B -W ignore \
        outputs/abschluss_20261115/attention_gegen_verschiebung_20261224/zusatz.py
"""
import importlib.util
import json
from pathlib import Path

import numpy as np

import pruefe_nachbarn as pn
from pruefe_winkel import geometry
from model_comparison.thinning_report import Blocks

HERE = Path(__file__).resolve().parent
NAMES = {"gru": "Social-GRU", "agent_s42": "Agenten-Policy", "teacher_d1_s42": "MoFlow Teacher", "student": "MoFlow Student"}
READ = ("echt", "Gradient", "Attention", "Nähe", "gleich")

matched, common, _, stamp, _ = pn.gemeinsame_daten()
place = geometry(common, matched["agent_s42"])
_, recordings = np.unique([place[k][1] for k in common], return_inverse=True)
starts = np.asarray([place[k][2] for k in common])
blocks = Blocks({"record": {"aufnahme": recordings, "start": starts}}, frames=20, draws=2000, seed=42)
owner = blocks.of(recordings, starts)

spec = importlib.util.spec_from_file_location("orakel_auswertung", pn.ROSES / "auswertung.py")
source = importlib.util.module_from_spec(spec)
spec.loader.exec_module(source)
an, shifts = source.base, tuple(stamp["verschiebungen_m"])
wide = (an.eb.wall_bands(), np.array(stamp["richtungen"]), shifts, shifts.index(0.3))


def cell(values, block):
    mean, draws = blocks.mean(100 * np.asarray(values, dtype=float), block)
    return [mean, *map(float, np.quantile(draws, [.025, .975]))]


def score(rows, block, target):
    out = {}
    for name in READ:
        if name == target:
            continue
        pick = lambda r: np.full(len(r[target]), 1 / len(r[target])) if name == "gleich" else r[name]
        first = [1 / len(r[target]) if name == "gleich" else float(np.argmax(r[target]) == np.argmax(r[name])) for r in rows]
        out[name] = {"rang_eins": cell(first, block), "deckung": cell([np.minimum(r[target], pick(r)).sum() for r in rows], block)}
    return out


result = {}
for model, label in NAMES.items():
    near, block = [], []
    for key, number in zip(common, owner):
        row = matched[model][key][1]
        mask = row["abstand"] <= 4.0
        if mask.sum() < 3:
            continue
        part = {name: row[name][mask] / row[name][mask].sum() for name in ("echt", "Gradient", "Attention", "Nähe", "Weglassen")
                if row[name][mask].sum() > 0}
        if len(part) == 5:
            near.append(part), block.append(number)
    block = np.array(block)
    entry = {"name": label, "bis_4m": {"faelle": len(near), "gegen_verschiebung": score(near, block, "echt"),
                                       "gegen_weglassen": score(near, block, "Weglassen")}}
    folder, _ = an.MODELS[model]
    files = an.paths(model)
    keys = [k for k in an.shares(files, *wide)]
    rows = [r for f in files for r in an.af.targets(f, *wide)]
    table = dict(zip(keys, rows, strict=True))
    both = [(table[k], n) for k, n in zip(common, owner) if k in table]
    entry["30_cm"] = {"faelle": len(both), "gegen_verschiebung": score([r for r, _ in both], np.array([n for _, n in both]), "echt")}
    result[model] = entry
(HERE / "zusatz.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
show = lambda v: f"{v[0]:.0f} [{v[1]:.0f}; {v[2]:.0f}]"
for entry in result.values():
    for title, part in (("bis 4 m, gegen Verschiebung", entry["bis_4m"]["gegen_verschiebung"]), ("bis 4 m, gegen Weglassen", entry["bis_4m"]["gegen_weglassen"]),
                        ("30 cm, gegen Verschiebung", entry["30_cm"]["gegen_verschiebung"])):
        print(f"{entry['name']:15s} {title:28s}", " | ".join(f"{n} Rang1 {show(c['rang_eins'])} Deckung {show(c['deckung'])}" for n, c in part.items()))
    print("   Fälle bis 4 m:", entry["bis_4m"]["faelle"], "| bei 30 cm:", entry["30_cm"]["faelle"])
