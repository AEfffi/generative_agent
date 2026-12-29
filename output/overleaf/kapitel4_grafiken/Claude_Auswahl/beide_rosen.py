"""Gradient gegen Eingriff, Fassung für den Text zu 4.2.4: Nachbarrosen von drei Nachbarn der Zielperson 130, oben Agenten-Policy, unten MoFlow-Student.

Weiterentwickelt aus eingriff_gradient.py (Person 192), dessen Vorlage outputs/abschluss_20261115/rosen_szene_257/pruefung_extrem/rosetten.py ist. Geändert am 25.12.:
Person 130 wie im Text, die drei Nachbarn stehen auch in k4_beide_anteile. Kurven und Scheibe wie in Abb. 3.3b, Überschrift und Richtungen nur einmal.
Zahlen sind die Mittelwerte aus Kapitel 3 (I^D und eps I^G) statt der stärksten Reaktion. „Treffer“ und Winkel entfallen, Kapitel 3 definiert sie nicht.
Mit --pfeile zusätzlich wie im Original je Hälfte ein Pfeil in die Richtung der stärksten Reaktion, eine Strichart, nur gültige Richtungen.

    .venv/bin/python -B -W ignore output/overleaf/kapitel4_grafiken/Claude_Auswahl/beide_rosen.py [--pfeile]
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon, Rectangle, Wedge

from original_laden import BLUE, GRID, HERE, INK, LATEX, NEAR, NOTE, ORANGE, german, writer
from person_laden import MODELS, TARGET, person

parser = argparse.ArgumentParser()
parser.add_argument("--pfeile", action="store_true")
parser.add_argument("--name", default=None)
args = parser.parse_args()
WHO = {123: "links dahinter, {}", 178: "kommt entgegen, {}", 114: "geht voraus, {}"}
RIM = {("agent_s42", 123): (4, 1), ("agent_s42", 178): (12, 3), ("agent_s42", 114): (20, 5), ("student", 123): (6, 2), ("student", 178): (1.5, 0.5), ("student", 114): (3, 1)}   # Rand und Ringabstand in mm Reaktion
WIDE, LEFT, R = 157.5, 31.5, 15.6                                                 # mm: Breite, Spalte der Modelle, Radius
CELL = (WIDE - LEFT) / len(WHO)
HEAD, TOP, GAP, FOOT, LEGEND = 5.0, 4.2, 3.6, 4.4, 6.2                            # Nachbarn, Richtung oben, Abstand, Richtung unten, Legende
HEIGHT = HEAD + TOP + 4 * R + GAP + FOOT + LEGEND

plt.rcParams.update(LATEX)
fig = plt.figure(figsize=(WIDE / 25.4, HEIGHT / 25.4))
paper = fig.add_axes([0, 0, 1, 1])
paper.set(xlim=(0, WIDE), ylim=(HEIGHT, 0))
paper.axis("off")
text = writer(paper)


def spot(centre, angle, radius):
    """Punkt auf dem Papier: 0 Grad nach oben, gegen den Uhrzeigersinn."""
    return np.stack([centre[0] - radius * np.sin(angle), centre[1] - radius * np.cos(angle)], -1)


def arrow(centre, angle, length, color, width):
    head = min(1.15 * width + 0.75, 0.6 * length)
    tip, neck = spot(centre, angle, length), spot(centre, angle, length - head)
    side = 0.36 * head * np.array([np.cos(angle), -np.sin(angle)])
    paper.plot(*np.stack([centre, neck]).T, color=color, lw=width, solid_capstyle="butt", zorder=5)
    paper.add_patch(Polygon([tip, neck + side, neck - side], facecolor=color, lw=0, zorder=5))


for row, (model, (name, _)) in enumerate(MODELS.items()):
    p, middle = person(model), HEAD + TOP + R + row * (2 * R + GAP)
    text(0, middle, rf"\textbf{{({'ab'[row]})}} {name}", fontsize=10)
    for column, (who, words) in enumerate(WHO.items()):
        s = int(np.flatnonzero(p["ids"] == who)[0])
        real, grad, ok, phi = p["rose"]["D"][s], p["rose"]["G"][s], p["gueltig"][s], p["dreh"][s]
        centre, (rim, step) = np.array([LEFT + (column + 0.5) * CELL, middle]), RIM[model, who]
        mm = R / rim                                                              # mm auf dem Papier je mm Reaktion, je Rose eigen
        assert max(real.max(), grad.max()) < rim
        if row:
            text(centre[0], middle + R + 2.4, rf"von {TARGET} weg ($180^\circ$)", ha="center", color=NOTE, fontsize=8)
        else:
            text(centre[0], 1.8, rf"\textbf{{{who}}} " + words.format(german(float(p["abstand"][s]), 1) + r"$\,\mathrm m$"), ha="center")
            text(centre[0], middle - R - 2.1, rf"auf {TARGET} zu ($0^\circ$)", ha="center", color=NOTE, fontsize=8)
        paper.add_patch(Wedge(centre, R, 180, 360, facecolor=NEAR, lw=0, zorder=1))
        for ring in np.arange(step, rim - 1e-9, step):
            paper.add_patch(Circle(centre, ring * mm, facecolor="none", edgecolor=GRID, lw=0.5, zorder=2))
        paper.plot([centre[0] - R, centre[0] + R], [centre[1]] * 2, color=GRID, lw=0.6, zorder=2)
        paper.plot([centre[0]] * 2, [centre[1] - R, centre[1] + R], color=GRID, lw=0.6, zorder=2)
        paper.add_patch(Circle(centre, R, facecolor="none", edgecolor=INK, lw=0.7, zorder=2.2))
        turn = np.argsort(phi)
        for values, color in ((grad, ORANGE), (real, BLUE)):
            points = spot(centre, phi[turn], values[turn] * mm)
            paper.plot(*np.r_[points, points[:1]].T, color=color, lw=1.0, solid_joinstyle="round", zorder=3)
            paper.plot(*points[ok[turn]].T, "o", ms=2.3, color=color, mew=0, zorder=4)
            paper.plot(*points[~ok[turn]].T, "o", ms=2.3, color="white", mec=NOTE, mew=0.5, zorder=4)
        paper.plot(*centre, "o", ms=2.4, mew=0, color=INK, zorder=6)
        if args.pfeile:
            for half in (np.abs(phi) < np.pi / 2, np.abs(phi) >= np.pi / 2):
                for values, color, width in ((real, BLUE, 1.9), (grad, ORANGE, 1.3)):
                    best = np.flatnonzero(half & ok)[np.argmax(values[half & ok])]
                    arrow(centre, phi[best], values[best] * mm, color, width)
        text(centre[0] - 9.6, middle - R + 1.0, r"Rand $" + german(rim, 1 if rim == 1.5 else 0).strip("$") + r"\,\mathrm{mm}$", ha="right", color=NOTE, fontsize=8)
        for y, x, color, kind in ((middle + R - 4.4, 13.0, BLUE, "D"), (middle + R - 0.6, 10.2, ORANGE, "G")):   # Mittelwerte rechts unten neben der Scheibe
            paper.add_patch(Rectangle((centre[0] + 13.0 - 1.4, y - 1.05), 2.1, 2.1, facecolor=color, lw=0))
            text(centre[0] + 13.0 + 1.4, y, german(float(p["mittel"][kind][s]), 1), fontsize=8)
        print(f"{name} {who}: Mittel {p['mittel']['D'][s]:.2f} / {p['mittel']['G'][s]:.2f} mm, stärkste {real[ok].max():.1f} / {grad[ok].max():.1f} mm, {int((~ok).sum())} ungültig, Rand {rim} mm")
y = HEIGHT - 1.8
for x, color, words in ((LEFT, BLUE, "Punktverschiebung"), (LEFT + 41.0, ORANGE, "Eingabegradient")):
    paper.plot([x, x + 5.6], [y, y], color=color, lw=1.0)
    paper.plot([x + 1, x + 4.6], [y, y], "o", ms=2.3, color=color, mew=0)
    text(x + 7.0, y, words)
text(WIDE, y, "Zahlen: Mittel in mm", ha="right")
print("Größe", WIDE, "x", round(HEIGHT, 1), "mm")
fig.savefig(HERE / f"{args.name or 'k4_beide_rosen' + ('_pfeile' if args.pfeile else '')}.pdf", backend="pgf")
