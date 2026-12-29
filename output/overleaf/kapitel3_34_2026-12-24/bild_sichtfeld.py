"""Bild für 3.4.3 (24.12.2026): die drei Bereiche des Sichtfelds an einer echten Szene, ersetzt Teil (b) der alten Skizze k3_nachbarrose.

MoFlow-Student, Zielperson 52, val-Szene 66 (dieselbe wie in bild_nachbarrose.py). Punktgröße = Einflussanteil nach der Punktverschiebung (10 cm, erster Schritt) in vier Stufen.
Mit agent_s42 dieselbe Szene für die Agenten-Policy (25.12., Wunsch des Verfassers), Ausgabe Graphics/k3_sichtfeld_agent.pdf.
Aussehen wie bild_nachbarrose.py, Farben aus rose_scene_draw.STIL. Gespeicherter Lauf nachbarrose_t1_punkt, kein Modelllauf.

    .venv/bin/python -B -W ignore output/overleaf/kapitel3_34_2026-12-24/bild_sichtfeld.py [agent_s42]

Ausgabe Graphics/k3_sichtfeld.pdf. Alle Maße auf dem Papier in mm.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN = ROOT / "outputs/abschluss_20261115/nachbarrose_t1_punkt"
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
SCENE, ME, SHIFT, RADIUS = 66, 52, 0.1, 2.0
MODEL = sys.argv[1] if len(sys.argv) > 1 else "student"
assert MODEL in ("student", "agent_s42")
STEPS, DIAMETERS = (0.02, 0.05, 0.10), (1.5, 2.7, 4.0, 5.6)                     # Stufen des Einflussanteils und Durchmesser in mm


def neighbours():
    """Ort der Zielperson, bisherige Bahn, dazu je ausgewertetem Nachbarn (Kennung, Ort, Einflussanteil, bisherige Bahn)."""
    spec = importlib.util.spec_from_file_location("attention_flaeche", RUN / "attention_flaeche.py")
    af = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(af)
    stamp = json.loads((RUN / "lauf.json").read_text())
    unit, shifts = np.asarray(stamp["richtungen"], float), tuple(stamp["verschiebungen_m"])
    level = [round(100 * s) for s in shifts].index(round(100 * SHIFT))
    data = np.load(RUN / f"teile/{MODEL}/szene_{SCENE:04d}.npz")
    z = data["ziel_id"].tolist().index(ME)
    past, seen = data["beobachtet"].astype(float), data["gueltig"].astype(bool)
    gate = af.vg.validity(past, seen, af.eb.wall_bands()["3.0"], unit, shifts, np.r_[np.zeros(7), 1.0])[..., level]
    me, found = int(data["ziel"][z]), []
    for k in np.flatnonzero(np.isfinite(data["abstand_m"][z])):
        a = int(data["sender"][k])
        if gate[a].any():
            reaction = np.linalg.norm(data["schub"][z, k, :, level, 0].astype(float), axis=-1)[gate[a]].mean()
            found.append((int(data["sender_id"][k]), past[a, -1], reaction, past[a][seen[a]]))
    total = sum(f[2] for f in found)
    return past[me, -1], past[me][seen[me]], [(i, at, r / total, track) for i, at, r, track in found]


def areas(home, track, people):
    """Die drei Bereiche nach Gl. 3.34, längs positiv zur Seite, zu der die Zielperson geht."""
    side = np.sign(track[-1, 0] - track[0, 0])
    r = np.array([at for _, at, _, _ in people]) - home
    along, across = side * r[:, 0], r[:, 1]
    return {"180": along > 0, "90": along > np.abs(across), "2m": np.hypot(along, across) <= RADIUS}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon, Rectangle
    from model_comparison.rose_scene_draw import STIL

    blue, ink, note, track_grey, wall, outside = STIL.blau, STIL.tinte, STIL.gedaempft, STIL.andere, STIL.wand, STIL.aussen
    half, sector = "#f8eac0", "#efd07a"
    home, mine, people = neighbours()
    inside = areas(home, mine, people)
    share = np.array([p[2] for p in people])
    wide, side, foot, keys, top = 157.5, 9.6, 9.4, 10.4, 0.8
    x0, x1, y0, y1, width, end = -5.95, 7.0, -1.0, 4.1, 3.0, 4.0                 # Ausschnitt in m, Gangbreite, Wandende
    box = wide - side - 0.8
    metre = box / (x1 - x0)
    high = (y1 - y0) * metre
    height = top + high + foot + keys
    size = lambda s: DIAMETERS[int(np.searchsorted(STEPS, s, side="right"))]  # noqa: E731

    plt.rcParams.update({
        "pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "text.usetex": True, "font.family": "serif", "font.size": 9,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.6, "ytick.major.size": 2.6,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}\usepackage{lmodern,amsmath,bm}"})
    fig = plt.figure(figsize=(wide / 25.4, height / 25.4))
    page = fig.add_axes([0, 0, 1, 1])
    page.set(xlim=(0, wide), ylim=(0, height))
    page.axis("off")
    ax = fig.add_axes([side / wide, (keys + foot) / height, box / wide, high / height])
    ax.set(xlim=(x0, x1), ylim=(y0, y1), xlabel=r"$x$ in m", ylabel=r"$y$ in m")
    ax.xaxis.set_label_coords(0.5, -5.6 / high)
    ax.yaxis.set_label_coords(-5.4 / box, 0.5)
    ax.set_xticks(range(-5, 8), [f"${v}$" for v in range(-5, 8)])
    ax.set_yticks(range(-1, 5), [f"${v}$" for v in range(-1, 5)])
    ax.tick_params(labelsize=9, colors=ink, pad=2)
    ax.set_facecolor(outside)
    ax.add_patch(Rectangle((-end, 0), 2 * end, width, facecolor="white", lw=0, zorder=0))
    halo = dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.85)

    def words(x, y, text, on=page, **kw):
        return on.text(x, y, text, **{"va": "baseline", "ha": "left", "color": ink, "zorder": 12, "fontsize": 9, **kw})

    # Bereiche
    far = x1 - home[0]
    ax.add_patch(Rectangle((home[0], y0), far, y1 - y0, facecolor=half, alpha=0.75, lw=0, zorder=0.4))
    ax.add_patch(Polygon([home, home + far, home + [far, -far]], closed=True, facecolor=sector, alpha=0.6, lw=0, zorder=0.6))
    ax.plot([home[0]] * 2, [y0, y1], color=note, lw=0.7, zorder=1.2)
    for sign in (1, -1):
        ax.plot([home[0], home[0] + far], [home[1], home[1] + sign * far], color=note, lw=0.7, zorder=1.2)
    ax.add_patch(Circle(home, RADIUS, fill=False, ec=ink, lw=0.8, ls=(0, (4, 2.5)), zorder=1.3))
    for y in (0, width):
        ax.plot([-end, end], [y, y], color=wall, lw=2.0, solid_capstyle="butt", zorder=1.1)

    # Personen
    for (who, at, part, track) in people:
        ax.plot(*track.T, color=track_grey, lw=0.6, alpha=0.8, solid_joinstyle="round", zorder=2)
        ax.add_patch(Circle(at, size(part) / 2 / metre, facecolor=blue, ec="white", lw=0.4, zorder=6))
    ax.plot(*mine.T, color=ink, lw=1.3, solid_joinstyle="round", zorder=8)
    ax.plot(*home, "o", ms=5.0, mfc=ink, mec="white", mew=0.7, zorder=10)
    words(home[0] - 1.6 / metre, home[1] - 4.4 / metre, rf"\textbf{{{ME}}}", on=ax, ha="right", bbox=halo)
    for who, (dx, dy, ha) in ({54: (3.4, -1.2, "left"), 73: (-0.4, 3.4, "center")} | ({76: (3.4, -1.6, "left")} if MODEL == "agent_s42" else {})).items():
        at = next(p[1] for p in people if p[0] == who)
        words(at[0] + dx / metre, at[1] + dy / metre, str(who), on=ax, ha=ha)
    words(home[0] + 1.0 / metre, y1 - 4.0 / metre, r"$F_i^{180^\circ}$", on=ax)
    words(x1 - 1.2 / metre, 1.75, r"$F_i^{90^\circ}$", on=ax, ha="right")
    turn = np.radians(205)
    words(*(home + RADIUS * np.array([np.cos(turn), np.sin(turn)]) + [-0.8 / metre, -3.2 / metre]), r"$F_i^{2\,\mathrm m}$", on=ax, ha="right")

    # Legende: oben Personen und Einflussanteil, unten die Bereiche
    n, row = len(people), keys - 4.4
    page.plot([side, side + 5], [row + 1.05] * 2, color=ink, lw=1.3)
    page.plot([side + 5], [row + 1.05], "o", ms=4.8, mew=0, color=ink)
    words(side + 7.4, row, "Zielperson")
    page.plot([side + 25.6, side + 31.0], [row + 1.05] * 2, color=track_grey, lw=0.8)
    words(side + 32.6, row, "bisherige Bahnen")
    x = side + 59.4
    words(x, row, r"Einflussanteil $\pi_{ij}^{\mathrm D}$:")
    x += 26.6
    for d, text, step in zip(DIAMETERS, ("<2", "<5", "<10", r"\ge10"), (9.7, 9.7, 10.9, 0)):
        page.add_patch(Circle((x + d / 2, row + 1.05), d / 2, facecolor=blue, ec="white", lw=0.4))
        words(x + d + 1.1, row, rf"${text}\,\%$")
        x += d + 1.1 + step
    for x, text, colour in ((side, "Sichtfeld vor Zielperson", half), (side + 51.5, r"$90^\circ$-Sektor vor Zielperson", sector), (side + 105.0, r"Umkreis mit $2\,\mathrm m$ Radius", None)):
        if colour:
            page.add_patch(Rectangle((x, 0.5), 6, 3.0, facecolor=colour, ec=note, lw=0.5))
        else:
            page.add_patch(Circle((x + 3, 2.0), 1.6, fill=False, ec=ink, lw=0.8, ls=(0, (3, 2))))
        words(x + 7.4, 1.0, text)
    fig.savefig(HERE / f"Graphics/k3_sichtfeld{'' if MODEL == 'student' else '_agent'}.pdf", backend="pgf")
    print(f"Bild {wide} x {height:.1f} mm, {n} Nachbarn")
    for key, mask in inside.items():
        print(f"  {key}: {int(mask.sum())} von {n} = {100 * mask.mean():.1f} %, Einfluss nach der Punktverschiebung {100 * share[mask].sum():.1f} %")


if __name__ == "__main__":
    main()
