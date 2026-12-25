"""Closed-Loop: Wandanteil bis 4,00 m neben 4,25 m aus den gespeicherten Bahnen (125 val-Szenen, kein Modellaufruf).

    .venv/bin/python outputs/abschluss_20261115/wandbereich_400/kreis_400.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WIDTH = {"bot-300-065-065": 3.0, "bot-360-120-120": 3.6}


def count(tracks, anchor, width, limit):
    behind = lambda p: (np.abs(p[..., 0]) <= limit) & ((p[..., 1] < 0.0) | (p[..., 1] > np.float32(width)))
    return behind(tracks).any(-1) & ~behind(anchor)[None]


result = {}
for group, keys in (("student/haupt", ("offen", "kreis1")), ("teacher_d1_s42/haupt", ("offen", "kreis1")),
                    ("teacher_d1_s43/haupt", ("offen", "kreis1")), ("bezug/bezug", ("echt", "cvm", "gru", *(f"agent_s{s}" for s in range(42, 47))))):
    values, wrong, persons = {key: [] for key in keys}, 0, 0
    for path in sorted((HERE.parent / "kreis/teile" / group).glob("szene_*.npz")):
        with np.load(path) as data:
            if "r_person" not in data.files or not len(data["r_person"]):
                continue
            meta = json.loads(str(data["meta"]))
            with np.load(HERE / "bahnen/spdiff" / path.name) as reference:  # Anker der Personen
                place = {int(p): reference["tracks"][0, i, 0] for i, p in enumerate(reference["ids"])}
            anchor = np.array([place[int(p)] for p in data["r_person"]])
            persons += len(anchor)
            for key in keys:
                wide, slim = (count(data[f"{key}|bahnen"].astype(np.float32), anchor, WIDTH[meta["aufnahme"]], limit) for limit in (4.25, 4.0))
                wrong += int((wide != data[f"{key}|wand"].astype(bool)).sum())
                values[key].append((wide.mean(0).sum(), slim.mean(0).sum()))
    for key in keys:
        result[f"{group.split('/')[0]} {key}"] = (100 * np.sum(values[key], 0) / persons).tolist()
    print(f"{group}: {persons} Personenfenster, abweichend von den gespeicherten Treffern bei 4,25 m: {wrong}")
for name, (wide, slim) in result.items():
    print(f"{name:28s} 4,25 m {wide:5.2f} %  4,00 m {slim:5.2f} %")
(HERE / "kreis_400.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
