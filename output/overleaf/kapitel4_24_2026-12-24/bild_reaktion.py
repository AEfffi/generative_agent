"""Bild 3 für 4.2.4 (25.12.2026): Reaktion von Zielperson 52 gegen die Verschiebung von Nachbar 54, dazu der Gradient (MoFlow-Student, val-Szene 66).

Bisher Teil (c) von k3_nachbarrose_vergleich in 3.4.2, auf Wunsch des Verfassers hierher verschoben. Werte aus kapitel3_34_2026-12-24/pruefung/ursache_52_54.json, kein Modelllauf.
Richtungen 0 und 180 Grad im Koordinatensystem des Gangs, 3,9 Grad neben der Verbindungslinie.

    .venv/bin/python -B -W ignore output/overleaf/kapitel4_24_2026-12-24/bild_reaktion.py
"""
import json

import numpy as np

from bild_stil import BLUE, GRID, HERE, INK, NOTE, ORANGE, Page

ME, YOU = 52, 54
curve = json.loads((HERE.parent / f"kapitel3_34_2026-12-24/pruefung/ursache_{ME}_{YOU}.json").read_text())
assert (curve["ziel"], curve["nachbar"], curve["szene"]) == (ME, YOU, 66)
width = np.r_[0, curve["weiten_mm"]] / 10
toward, away = (np.r_[0, curve["reaktion_mm"][k]] for k in ("180", "0"))
steep, limit = curve["gradient_mm_je_10cm"][0], curve["schwelle_mm"] / 10
LEFT, WIDTH, TOP, HIGH = 24.0, 98.0, 2.0, 40.0
page = Page(TOP + HIGH + 10.0)
ax = page.field(LEFT, TOP, WIDTH, HIGH)
ax.set(xlim=(0, 10.15), ylim=(0, 10))
ax.set_xticks(range(0, 11), [f"${v}$" for v in range(0, 11)])
ax.set_yticks(range(0, 11, 2), [f"${v}$" for v in range(0, 11, 2)])
ax.tick_params(labelsize=9, colors=INK, pad=2)
ax.grid(color=GRID, lw=0.4)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.plot([limit, limit], [0, 10], color=NOTE, lw=0.7, ls=(0, (1, 2)), zorder=2)
ax.text(limit + 0.12, 9.1, "Schwelle", fontsize=9, color=INK, va="baseline", bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"), zorder=6)
ax.plot([0, 10], [0, steep], color=ORANGE, lw=1.4, zorder=3)
ax.plot(width, toward, color=BLUE, lw=1.3, zorder=5)
ax.plot(width, away, color=BLUE, lw=1.1, ls=(0, (3, 2)), zorder=4)
ax.set_xlabel(r"Verschiebung $\varepsilon$ in cm", color=INK)
ax.set_ylabel("Reaktion in mm", color=INK)
ax.xaxis.set_label_coords(0.5, -6.2 / HIGH)
ax.yaxis.set_label_coords(-6.6 / WIDTH, 0.5)
for value, shift, words, color in ((toward[-1], 1.0, f"auf {ME} zu", BLUE), (steep, -1.0, "Eingabegradient", ORANGE), (away[-1], 3.2, f"von {ME} weg", BLUE)):
    page.text(LEFT + WIDTH + 1.0, TOP + HIGH * (1 - value / 10) + shift, words, color=color)
page.save("k4_reaktion_weite")
