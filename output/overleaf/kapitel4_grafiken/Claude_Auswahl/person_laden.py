"""Eine Zielperson aus dem großen Rosenlauf (nachbarrose_t1_punkt): Orte, Rosen und Einflussanteile nach allen drei Maßen.

Beispiel ist Zielperson 130 in val-Szene 252 wie im Text zu 4.2.4, sie geht von links nach rechts. Dieselbe Szene und dieselben 42 Nachbarn für beide Modelle.
Gültige Richtungen, Mittelwerte und Anteile nach den Regeln des Originals (attention_flaeche.py), Verschiebung 10 cm, erster vorhergesagter Schritt. Kein Modelllauf.
"""
import json

import numpy as np

from original_laden import ROOT, SOURCE, original

SCENE, TARGET, SHIFT = 252, 130, 0.1
MODELS = {"agent_s42": ("Agenten-Policy", "Paargewicht"), "student": ("MoFlow-Student", "Attention")}
FOLDER = {"egomf_w6b_a_orakel": ROOT / "outputs/ego_moflow/ego_moflow_orakel_20261211/nachbarrose_t1_punkt/teile/egomf_w6b_a_orakel"}   # übrige im großen Rosenlauf
KINDS = {"D": "Punktverschiebung", "G": "Eingabegradient", "A": "Gewicht"}
af = original("nachbarrose_t1_punkt/attention_flaeche.py")
STAMP = json.loads((SOURCE / "nachbarrose_t1_punkt/lauf.json").read_text())
UNIT, STEPS = np.asarray(STAMP["richtungen"], float), tuple(STAMP["verschiebungen_m"])


def person(model, scene=SCENE, target=TARGET, shift=SHIFT):
    """Anteile in Prozent, Rosen in mm. ``dreh`` ist der Winkel jeder Richtung zur Linie vom Nachbarn zur Zielperson (0 = auf sie zu)."""
    data = np.load(FOLDER.get(model, SOURCE / f"nachbarrose_t1_punkt/teile/{model}") / f"szene_{scene:04d}.npz")
    z, level = data["ziel_id"].tolist().index(target), [round(100 * s) for s in STEPS].index(round(100 * shift))
    past, seen, me = data["beobachtet"].astype(float), data["gueltig"].astype(bool), int(data["ziel"][z])
    band = af.eb.wall_bands()["3.0" if "-300-" in json.loads(str(data["meta"]))["aufnahme"] else "3.6"]
    gate = af.vg.validity(past, seen, band, UNIT, STEPS, np.r_[np.zeros(7), 1.0])[..., level]
    pick = [k for k in np.flatnonzero(np.isfinite(data["abstand_m"][z])) if gate[data["sender"][k]].any()]
    rows, home = data["sender"][pick].astype(int), past[me, -1]
    push = 1000 * np.linalg.norm(data["schub"][z, pick, :, level, 0].astype(float), axis=-1)
    slope = 1000 * shift * np.linalg.norm(np.einsum("xsk,dk->sdx", data["jacobi"][z][:, pick, -1].astype(float), UNIT), axis=-1)
    valid = gate[rows]
    mean = {"D": np.array([p[v].mean() for p, v in zip(push, valid)]), "G": np.array([p[v].mean() for p, v in zip(slope, valid)]),
            "A": np.nan_to_num(data["gewicht"][z, pick, 0].astype(float))}
    line = home - past[rows, -1]
    turn = np.arctan2(UNIT[:, 1], UNIT[:, 0])[None] - np.arctan2(line[:, 1], line[:, 0])[:, None]
    return dict(ids=data["sender_id"][pick].astype(int), zeile=rows, ort=past[rows, -1], abstand=data["abstand_m"][z][pick].astype(float), rose={"D": push, "G": slope}, gueltig=valid, mittel=mean,
                anteil={k: 100 * v / v.sum() if v.sum() > 0 else 0 * v for k, v in mean.items()}, dreh=(turn + np.pi) % (2 * np.pi) - np.pi, bahnen=past, gesehen=seen, ich=me, heim=home, voraus=data["bahn"][z, 0].astype(float))


def order(share):
    """Nachbarn vom größten zum kleinsten Anteil."""
    return np.argsort(-share, kind="stable")


def cover(one, two):
    """Deckung zweier Anteilslisten in Prozent."""
    return float(np.minimum(one, two).sum())
