"""Bild für 3.4.2 (24.12.2026): Szene mit Nachbarrosen, daneben die Rose eines Nachbarn. Zeigt nur, wie die Nachbarrose aufgebaut ist.

MoFlow-Student, Zielperson 52, val-Szene 66, sie geht von links nach rechts (Wunsch des Verfassers). Unter ihren 28 Nachbarn hat Nachbar 54 den größten mittleren Rest aus Gl. 3.30.
(a) Szene in Metern mit den Rosen der zehn einflussreichsten Nachbarn (blau gemessen, orange nach dem Gradienten), beschriftet mit Nummer und Einflussanteil pi^D, (b) Rose von 54 als Polardiagramm ohne Skala.
Die Reaktionskurve (früher Teil c) steht auf Wunsch des Verfassers nicht mehr hier, alte Fassung: fruehere_fassung/bild_nachbarrose_mit_reaktionskurve.py.
Aussehen wie nachbarrose_beispiel.py und gradient_weite.py in kapitel3_nachbarrose_2026-12-24 (dort unverändert), Farben aus rose_scene_draw.STIL.

    .venv/bin/python -B -W ignore output/overleaf/kapitel3_34_2026-12-24/bild_nachbarrose.py [agent_s42]

Mit agent_s42 dieselbe Szene, Zielperson, Ausschnitt und Vergrößerung für die Agenten-Policy (25.12., Wunsch des Verfassers), Ausgabe Graphics/k3_nachbarrose_vergleich_agent.pdf.
Daten: gespeicherter Lauf nachbarrose_t1_punkt. Kein Modelllauf. Ausgabe Graphics/k3_nachbarrose_vergleich.pdf.
Alle Maße auf dem Papier in mm.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUNS = ROOT / "outputs/abschluss_20261115"
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
SCENE, ME, YOU, SHIFT = 66, 52, 54, 0.1
MODEL = sys.argv[1] if len(sys.argv) > 1 else "student"
assert MODEL in ("student", "agent_s42")

# Daten -------------------------------------------------------------------------------------------------------------
spec = importlib.util.spec_from_file_location("attention_flaeche", RUNS / "nachbarrose_t1_punkt/attention_flaeche.py")
af = importlib.util.module_from_spec(spec)
spec.loader.exec_module(af)
stamp = json.loads((RUNS / "nachbarrose_t1_punkt/lauf.json").read_text())
UNIT, shifts, bands = np.asarray(stamp["richtungen"], float), tuple(stamp["verschiebungen_m"]), af.eb.wall_bands()
level = [round(100 * s) for s in shifts].index(round(100 * SHIFT))
file = RUNS / f"nachbarrose_t1_punkt/teile/{MODEL}/szene_{SCENE:04d}.npz"
data = np.load(file)
z = data["ziel_id"].tolist().index(ME)
past, seen = data["beobachtet"].astype(float), data["gueltig"].astype(bool)
gate = af.vg.validity(past, seen, bands["3.0"], UNIT, shifts, np.r_[np.zeros(7), 1.0])[..., level]
me, ahead = int(data["ziel"][z]), data["bahn"][z, 0].astype(float)
home, people = past[me, -1], {}
for k in np.flatnonzero(np.isfinite(data["abstand_m"][z])):
    a = int(data["sender"][k])
    if not gate[a].any():
        continue
    J = data["jacobi"][z][:, k, -1].astype(float)
    push = data["schub"][z, k, :, level, 0].astype(float)
    p = dict(zeile=a, ort=past[a, -1], gueltig=gate[a], rose=1000 * np.linalg.norm(push, axis=-1), gerade=1000 * SHIFT * np.linalg.norm(UNIT @ J.T, axis=1),
             rest=1000 * np.linalg.norm(push - SHIFT * UNIT @ J.T, axis=1)[gate[a]].mean())
    people[int(data["sender_id"][k])] = p
total = sum(p["rose"][p["gueltig"]].mean() for p in people.values())
ranked = sorted(people, key=lambda i: -people[i]["rose"][people[i]["gueltig"]].mean())
assert MODEL != "student" or ranked[0] == YOU == max(people, key=lambda i: people[i]["rest"]), "der gezeigte Nachbar muss der einflussreichste sein und den größten Rest haben"

# Zeichnen ----------------------------------------------------------------------------------------------------------
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Polygon, Rectangle, Wedge  # noqa: E402
from model_comparison.rose_scene_draw import STIL  # noqa: E402

BLUE, ORANGE, INK, NOTE, GRID, TRACK, WALL, OUTSIDE, NEAR = STIL.blau, STIL.orange, STIL.tinte, STIL.gedaempft, STIL.gitter, STIL.andere, STIL.wand, STIL.aussen, "#e9f1fa"
WIDE, HEAD, FOOT, SIDE, BOX, KEYS = 157.5, 6.2, 9.4, 9.6, 80.0, 5.4           # Breite, Titel, x-Achse, y-Achse, Breite der Szene, Legende
X0, X1, Y0, Y1, WIDTH, END, LUPE, SHOW = -1.75, 3.15, -0.45, 3.45, 3.0, 4.0, 0.05, 10  # Ausschnitt in m, Gangbreite, Wandende, m im Bild je mm Reaktion, Zahl der Rosen
METRE = BOX / (X1 - X0)
HEIGHT = HEAD + (Y1 - Y0) * METRE + FOOT + KEYS
RIGHT = SIDE + BOX + 5.5
MID, RADIUS, EDGE = (RIGHT + WIDE) / 2, 18.5, 10.0                              # Polardiagramm: Mitte, Radius, Rand in mm Reaktion
CENTRE, SIZE = np.array([MID, HEIGHT - HEAD - 5.4 - RADIUS]), RADIUS / EDGE

plt.rcParams.update({
    "pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "text.usetex": True, "font.family": "serif", "font.size": 9,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.6, "ytick.major.size": 2.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}\usepackage{lmodern,amsmath,bm}"})
fig = plt.figure(figsize=(WIDE / 25.4, HEIGHT / 25.4))
page = fig.add_axes([0, 0, 1, 1])
page.set(xlim=(0, WIDE), ylim=(0, HEIGHT))
page.axis("off")
HALO = dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.85)


def german(value, digits=1):
    return f"{value:.{digits}f}".replace(".", "{,}")


def note(x, y, words, on=page, **kw):
    return on.text(x, y, words, **{"va": "baseline", "ha": "left", "color": INK, "zorder": 12, "fontsize": 9, **kw})


# (a) Szene
note(0, HEIGHT - 3.6, r"\textbf{(a)} Rosen der einflussreichsten Nachbarn (Nummer, $\pi_{ij}^{\mathrm D}$)", fontsize=10)
ax = fig.add_axes([SIDE / WIDE, (KEYS + FOOT) / HEIGHT, BOX / WIDE, (Y1 - Y0) * METRE / HEIGHT])
ax.set(xlim=(X0, X1), ylim=(Y0, Y1), xlabel=r"$x$ in m", ylabel=r"$y$ in m")
ax.xaxis.set_label_coords(0.5, -5.6 / ((Y1 - Y0) * METRE))
ax.yaxis.set_label_coords(-5.4 / BOX, 0.5)
ax.set_xticks(range(-1, 4), [f"${v}$" for v in range(-1, 4)])
ax.set_yticks(range(4), [f"${v}$" for v in range(4)])
ax.set_xticks(np.arange(-1.5, X1 + 0.01, 0.5), minor=True)
ax.set_yticks(np.arange(0, 3.1, 0.5), minor=True)
ax.tick_params(labelsize=9, colors=INK, pad=2)
ax.set_facecolor(OUTSIDE)
ax.add_patch(Rectangle((X0, 0), min(X1, END) - X0, WIDTH, facecolor="white", lw=0, zorder=0))
for y in (0, WIDTH):
    ax.plot([X0, min(X1, END)], [y, y], color=WALL, lw=2.0, solid_capstyle="butt", zorder=1)
shown = [i for i in ranked[:SHOW] if X0 <= people[i]["ort"][0] <= X1]          # wer außerhalb steht, fehlt im Bild
strong = {people[i]["zeile"] for i in shown}
for row in range(len(past)):
    if row == me or not seen[row, -1]:
        continue
    track = past[row][seen[row]]
    ax.plot(*track.T, color=NOTE if row in strong else TRACK, lw=0.6, alpha=0.6, solid_joinstyle="round", zorder=2)
    ax.plot(*track[-1], "o", ms=2.6 if row in strong else 2.2, mew=0, color=INK if row in strong else TRACK, zorder=7)
for i in shown:
    p = people[i]
    points = p["ort"] + LUPE * p["rose"][:, None] * UNIT
    ax.plot(*np.stack([p["ort"], home]).T, color=NOTE, lw=0.5, ls=(0, (1, 2.5)), zorder=2)
    ax.add_patch(Polygon(points, closed=True, facecolor=BLUE, alpha=0.14, lw=0, zorder=4))
    ax.plot(*np.r_[points, points[:1]].T, color=BLUE, lw=0.9, solid_joinstyle="round", zorder=5)
    ax.plot(*points[p["gueltig"]].T, "o", ms=1.5, mew=0, color=BLUE, zorder=5.5)
    ax.plot(*points[~p["gueltig"]].T, "o", ms=1.8, mfc="white", mec=NOTE, mew=0.4, zorder=5.6)
    line = p["ort"] + LUPE * p["gerade"][:, None] * UNIT                        # lineare Näherung in allen 24 Richtungen
    ax.plot(*np.r_[line, line[:1]].T, color=ORANGE, lw=0.9, solid_joinstyle="round", zorder=5.2)
LABELS = {54: (2.0, 4.2, "center"), 73: (4.2, 3.0, "left"), 56: (0.0, 3.8, "center"), 51: (-2.4, 2.6, "right"), 147: (0.0, 3.0, "center"), 49: (0.0, 3.4, "center"), 59: (2.0, 2.4, "left")}
if MODEL == "agent_s42":
    LABELS = {76: (15.6, -9.2, "right"), 54: (0.0, -9.4, "center"), 73: (-3.2, 7.4, "center"), 80: (2.2, 5.8, "right"), 77: (1.0, 3.0, "right"), 74: (1.6, 2.6, "center"), 79: (0.0, 2.4, "center"), 64: (-3.6, 2.6, "left"), 147: (0.0, 2.0, "center")}
assert sorted(LABELS) == sorted(shown)
for i, (dx, dy, side) in LABELS.items():
    p = people[i]
    note(p["ort"][0] + dx / METRE, p["ort"][1] + dy / METRE, rf"\textbf{{{i}}}\,$\cdot$\,{german(100 * p['rose'][p['gueltig']].mean() / total)}\,\%", on=ax, ha=side, bbox=HALO if p["ort"][1] + dy / METRE > 0 else None)
ax.plot(*past[me][seen[me]].T, color=INK, lw=1.3, solid_joinstyle="round", zorder=8)
ax.plot(*np.stack([home, ahead]).T, color=INK, lw=0.9, ls=(0, (1.6, 1.4)), zorder=8)
ax.plot(*ahead, "o", ms=3.8, mfc="white", mec=INK, mew=0.9, zorder=9)
ax.plot(*home, "o", ms=5.2, mfc=INK, mec="white", mew=0.7, zorder=10)
note(home[0] - 2.6 / METRE, home[1] + 2.2 / METRE, rf"\textbf{{{ME}}}", on=ax, bbox=HALO)

# (b) Rose des Nachbarn, so gedreht, dass die Zielperson oben liegt
best = people[YOU]
turn = np.radians(15 * np.arange(24)) - np.arctan2(*(home - best["ort"])[::-1])
ROUND = np.stack([-np.sin(turn), np.cos(turn)], 1)
note(RIGHT, HEIGHT - 3.6, rf"\textbf{{(b)}} Rose von Nachbar {YOU}", fontsize=10)
page.add_patch(Wedge(CENTRE, RADIUS, 0, 180, facecolor=NEAR, lw=0, zorder=0))
for r in (2, 4, 6, 8):
    page.add_patch(Circle(CENTRE, r * SIZE, fill=False, ec=GRID, lw=0.5, zorder=1))
for deg in (0, 90):
    v = RADIUS * np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
    page.plot(*np.stack([CENTRE - v, CENTRE + v]).T, color=GRID, lw=0.6, zorder=1)
page.add_patch(Circle(CENTRE, RADIUS, fill=False, ec=INK, lw=0.7, zorder=1.5))
for values, color in ((best["gerade"], ORANGE), (best["rose"], BLUE)):
    points = CENTRE + SIZE * values[:, None] * ROUND
    page.plot(*np.r_[points, points[:1]].T, color=color, lw=1.0, solid_joinstyle="round", zorder=4)
    page.plot(*points[best["gueltig"]].T, "o", ms=2.4, mew=0, color=color, zorder=4.5)
    page.plot(*points[~best["gueltig"]].T, "o", ms=2.4, mfc="white", mec=NOTE, mew=0.5, zorder=4.6)
print("ungültige Richtungen von", YOU, [15 * int(n) for n in np.flatnonzero(~best["gueltig"])], "Grad; 0 und 180 Grad gültig:", bool(best["gueltig"][0]), bool(best["gueltig"][12]))
page.plot(*CENTRE, "o", ms=2.6, mew=0, color=INK, zorder=8)
note(MID, CENTRE[1] + RADIUS + 1.5, rf"auf {ME} zu ($0^\circ$)", ha="center")
note(MID, CENTRE[1] - RADIUS - 4.0, rf"von {ME} weg ($180^\circ$)", ha="center")
note(MID - RADIUS - 1.0, CENTRE[1] - 1.1, r"$90^\circ$", ha="right")
note(MID + RADIUS + 1.0, CENTRE[1] - 1.1, r"$90^\circ$", ha="left")

# Legende: Personen und Bahnen in einer Zeile unter (a), die Kurven der Rose unter (b)
def key(x, y, words, draw, gap=8.0):
    draw(x, y + 1.05)
    note(x + gap, y, words)


def curve(color):
    return lambda x, y: (page.plot([x, x + 6], [y, y], color=color, lw=1.0), page.plot([x + 1, x + 3, x + 5], [y] * 3, "o", ms=2.4, mew=0, color=color))


key(SIDE, 1.6, "Zielperson", lambda x, y: (page.plot([x, x + 5], [y, y], color=INK, lw=1.3), page.plot([x + 5], [y], "o", ms=4.8, mew=0, color=INK)))
key(SIDE + 26.5, 1.6, r"Vorhersage $\hat{\mathbf p}_{i,k+1}$", lambda x, y: (page.plot([x, x + 4.2], [y, y], color=INK, lw=0.9, ls=(0, (1.6, 1.4))), page.plot([x + 5], [y], "o", ms=4.0, mfc="white", mec=INK, mew=0.9)))
key(SIDE + 64.0, 1.6, "bisherige Bahnen", lambda x, y: (page.plot([x, x + 6], [y, y], color=TRACK, lw=0.8), page.plot([x + 6], [y], "o", ms=2.2, mew=0, color=TRACK)))
low, left = CENTRE[1] - RADIUS - 12.0, MID - 18.0
key(left, low, "Punktverschiebung", curve(BLUE))
key(left, low - 4.4, "Eingabegradient", curve(ORANGE))
key(left, low - 8.8, "ungültige Richtung", lambda x, y: page.plot([x + 3], [y], "o", ms=2.6, mfc="white", mec=NOTE, mew=0.5))

fig.savefig(HERE / f"Graphics/k3_nachbarrose_vergleich{'' if MODEL == 'student' else '_agent'}.pdf", backend="pgf")
print(f"Bild {WIDE} x {HEIGHT:.1f} mm, gezeigt {shown}, außerhalb {[i for i in ranked[:SHOW] if i not in shown]}, {len(people)} Nachbarn, Summe {total:.2f} mm")
print("pi^D =", {i: f"{people[i]['rose'][people[i]['gueltig']].mean():.2f} / {total:.2f} mm = {100 * people[i]['rose'][people[i]['gueltig']].mean() / total:.1f} %" for i in shown})
