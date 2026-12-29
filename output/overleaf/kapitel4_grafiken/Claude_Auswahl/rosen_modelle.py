"""Nachbarrosen aller sechs Modelle für Zielperson 52, je Modell eine Zeile: links die Szene mit den Rosen der einflussreichsten Nachbarn, rechts die Rose des einflussreichsten.

    k4_rosen_modelle_1   Social-GRU, Agenten-Policy, SPDiff
    k4_rosen_modelle_2   MoFlow-Teacher, MoFlow-Student, Ego-MoFlow

Vorlage ist das Bild aus 3.4.2: ../../kapitel3_34_2026-12-24/bild_nachbarrose.py (dort unverändert), mit derselben Zielperson, Szene (val 66), Prüfung der Richtungen und denselben Farben.
Geändert: alle Modelle, rechts immer der einflussreichste Nachbar, eigene Vergrößerung je Modell, Rand und Mittelwerte an der Rose, Nachbarn außerhalb des Ausschnitts als Pfeil am Rand.
Daten: gespeicherter Lauf nachbarrose_t1_punkt, 10 cm, erster vorhergesagter Schritt. Kein Modelllauf. Alle Maße auf dem Papier in mm.

    .venv/bin/python -B -W ignore output/overleaf/kapitel4_grafiken/Claude_Auswahl/rosen_modelle.py [Name eines Bildes]
"""
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon, Rectangle, Wedge

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
RUNS = ROOT / "outputs/abschluss_20261115"
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from model_comparison.rose_scene_draw import STIL  # noqa: E402

SCENE, ME, SHIFT = 66, 52, 0.1
FOLDER = {"egomf_w6b_a_orakel": ROOT / "outputs/ego_moflow/ego_moflow_orakel_20261211/nachbarrose_t1_punkt/teile/egomf_w6b_a_orakel"}
MODELS = {"gru": ("Social-GRU", 20, 40, 10), "agent_s42": ("Agenten-Policy", 50, 10, 2), "spdiff": ("SPDiff", 50, 10, 2), "teacher_d1_s42": ("MoFlow-Teacher", 50, 10, 2),
          "student": ("MoFlow-Student", 50, 10, 2), "egomf_w6b_a_orakel": ("Ego-MoFlow", 10, 80, 20)}   # Name, Vergrößerung im Bild, Rand der Rose und Abstand der Ringe in mm Reaktion
PICTURES = {"k4_rosen_modelle_1": ("gru", "agent_s42", "spdiff"), "k4_rosen_modelle_2": ("teacher_d1_s42", "student", "egomf_w6b_a_orakel")}
FIXED = {("agent_s42", 79): (1.50, 1.73), ("agent_s42", 77): (1.76, 1.27), ("agent_s42", 80): (3.10, 1.13), ("gru", 147): (-0.95, 0.53), ("teacher_d1_s42", 54): (1.66, -0.15), ("teacher_d1_s42", 147): (-0.95, -0.15), ("teacher_d1_s42", 71): (-1.66, 2.42), ("egomf_w6b_a_orakel", 80): (3.02, 1.23),
         ("egomf_w6b_a_orakel", 83): (3.22, 0.16), ("egomf_w6b_a_orakel", 77): (1.78, 1.24)}   # Mitte der Beschriftung in m, wo die Suche unten keinen guten Platz findet
SHOW, LEAST = 10, 0.5                                                             # gezeigte Nachbarn, kleinster Anteil in %

BLUE, ORANGE, INK, NOTE, GRID, TRACK, WALL, OUTSIDE, NEAR = STIL.blau, STIL.orange, STIL.tinte, STIL.gedaempft, STIL.gitter, STIL.andere, STIL.wand, STIL.aussen, "#e9f1fa"
WIDE, SIDE, BOX, TITLE, GAP, AXIS, KEYS = 157.5, 9.6, 83.0, 5.6, 1.8, 9.0, 9.6     # Breite, y-Achse, Breite der Szene, Titel, Abstand der Zeilen, x-Achse, Legende
X0, X1, Y0, Y1, WIDTH, END = -2.2, 4.0, -0.42, 3.22, 3.0, 4.0                      # Ausschnitt in m, Gangbreite, Wandende
METRE = BOX / (X1 - X0)
TALL, RADIUS = (Y1 - Y0) * METRE, 17.0
RIGHT = SIDE + BOX + 6.0
MID = (RIGHT + WIDE) / 2
HALO = dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.85)
plt.rcParams.update({
    "pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "text.usetex": True, "font.family": "serif", "font.size": 9,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.6, "ytick.major.size": 2.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}\usepackage{lmodern,amsmath,bm}"})

# Daten -------------------------------------------------------------------------------------------------------------
spec = importlib.util.spec_from_file_location("attention_flaeche", RUNS / "nachbarrose_t1_punkt/attention_flaeche.py")
af = importlib.util.module_from_spec(spec)
spec.loader.exec_module(af)
stamp = json.loads((RUNS / "nachbarrose_t1_punkt/lauf.json").read_text())
UNIT, shifts, bands = np.asarray(stamp["richtungen"], float), tuple(stamp["verschiebungen_m"]), af.eb.wall_bands()
level = [round(100 * s) for s in shifts].index(round(100 * SHIFT))


def load(model):
    """Wie in der Vorlage: je Nachbar Ort, gültige Richtungen, Reaktion und lineare Näherung in mm, dazu der Einflussanteil in %."""
    data = np.load(FOLDER.get(model, RUNS / f"nachbarrose_t1_punkt/teile/{model}") / f"szene_{SCENE:04d}.npz")
    z = data["ziel_id"].tolist().index(ME)
    past, seen = data["beobachtet"].astype(float), data["gueltig"].astype(bool)
    gate = af.vg.validity(past, seen, bands["3.0"], UNIT, shifts, np.r_[np.zeros(7), 1.0])[..., level]
    people = {}
    for k in np.flatnonzero(np.isfinite(data["abstand_m"][z])):
        a = int(data["sender"][k])
        if gate[a].any():
            J = data["jacobi"][z][:, k, -1].astype(float)
            people[int(data["sender_id"][k])] = dict(zeile=a, ort=past[a, -1], gueltig=gate[a], rose=1000 * np.linalg.norm(data["schub"][z, k, :, level, 0].astype(float), axis=-1),
                                                     gerade=1000 * SHIFT * np.linalg.norm(UNIT @ J.T, axis=1))
    total = sum(p["rose"][p["gueltig"]].mean() for p in people.values())
    for p in people.values():
        p["anteil"] = 100 * p["rose"][p["gueltig"]].mean() / total
    return dict(leute=people, rang=sorted(people, key=lambda i: -people[i]["anteil"]), past=past, seen=seen, ich=int(data["ziel"][z]), heim=past[int(data["ziel"][z]), -1], voraus=data["bahn"][z, 0].astype(float), summe=total)


# Zeichnen ----------------------------------------------------------------------------------------------------------
def german(value, digits=1):
    return f"{value:.{digits}f}".replace(".", "{,}")


on_map = lambda spot: (np.asarray(spot, float) - (X0, Y0)) * METRE               # noqa: E731  m -> mm in der Szene


def place(scene, shown, zoom, model):
    """Lage der Beschriftungen suchen: nah am eigenen Punkt, ohne Rosen, andere Beschriftungen und die Bahn der Zielperson zu verdecken. Gibt je Nachbar die Mitte in mm zurück."""
    home, names = on_map(scene["heim"]), {}
    thread = lambda a, b, step=0.3: a + np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / step)))[:, None] * (b - a)   # noqa: E731
    shapes, lines = {}, []
    for i in shown:
        p = scene["leute"][i]
        rays = [thread(np.zeros(2), zoom / 1000 * METRE * r * u) for values in (p["rose"], p["gerade"]) for r, u in zip(values, UNIT)]
        shapes[i] = on_map(p["ort"]) + np.concatenate(rays)
        lines.append(thread(home, on_map(p["ort"])))
    own = on_map(scene["past"][scene["ich"]][scene["seen"][scene["ich"]]])
    own = np.concatenate([thread(a, b) for a, b in zip(own[:-1], own[1:])] + [thread(home, on_map(scene["voraus"]))])
    grey = [on_map(scene["past"][r][scene["seen"][r]]) for r in range(len(scene["past"])) if r != scene["ich"] and scene["seen"][r, -1]]
    grey = np.concatenate([thread(a, b) for t in grey for a, b in zip(t[:-1], t[1:])])
    dots = [on_map(scene["past"][r, -1]) for r in range(len(scene["past"])) if scene["seen"][r, -1]]
    for i in shown:
        p, spot = scene["leute"][i], on_map(scene["leute"][i]["ort"])
        inside = X0 <= p["ort"][0] <= X1 and Y0 <= p["ort"][1] <= Y1
        size = np.array([1.66 * len(str(i)) + 1.75 + 1.5 * len(f"{p['anteil']:.1f}") - 0.7 + 3.1 + (0 if inside else 3.6), 2.5])
        found = []
        if inside:
            reach = max(np.linalg.norm(shapes[i] - spot, axis=1).max(), 0.8)
            for angle in np.radians(np.arange(0, 360, 15)):
                way = np.array([np.cos(angle), np.sin(angle)])
                along = (shapes[i] - spot) @ way
                edge = max(along[np.abs((shapes[i] - spot) @ (-way[1], way[0])) < 2.0].max(initial=0.4), 0.8)
                found += [(spot + way * (edge + extra) + np.sign(np.round(way, 6)) * size / 2 * np.minimum(1, 2 * np.abs(way)), 0.55 * extra + 0.25 * edge / reach) for extra in (0.5, 1.2, 2.2, 3.5, 5.0, 7.0)]
        else:                                                                     # außerhalb: am Rand, wo die gepunktete Linie den Ausschnitt verlässt
            way, right = spot - home, spot[0] > BOX
            y = home[1] + way[1] * ((BOX if right else 0) - home[0]) / way[0]
            found += [(np.array([BOX - 0.7 - size[0] / 2 if right else 0.7 + size[0] / 2, y + step]), 0.3 * abs(step)) for step in np.arange(-9, 9.1, 0.75)]
        costs = []
        for middle, cost in found:
            hit = lambda q, more=0.2: (np.abs(q - middle) < size / 2 + more).all(-1).sum()   # noqa: B023, E731
            cost += 300 * ((middle - size / 2 < 0.4).any() or (middle + size / 2 > (BOX - 0.4, TALL - 0.4)).any())
            cost += 2.0 * sum(hit(shapes[j], 0.2 if j == i else 0.9) for j in shown) + 3.0 * hit(own, 0.5) + 0.12 * sum(hit(t, 0) for t in lines) + 0.05 * hit(grey, 0)
            cost += 30 * hit(home[None] + (-1.6, 3.2), 1.7) + 25 * hit(on_map(scene["voraus"])[None], 1.2)
            cost += 6 * any(abs(middle[1] - on_map((0, w))[1]) < size[1] / 2 + 0.4 for w in (0, WIDTH))   # nicht auf die Wand
            away = lambda q: np.linalg.norm(np.maximum(np.abs(q - middle) - size / 2, 0))   # noqa: B023, E731  Abstand der Beschriftung zu einem Punkt
            near = min((away(q) for q in dots if np.linalg.norm(q - spot) > 0.1), default=99)
            cost += 60 * (near < (away(spot) + 1.0 if inside else 1.6))             # kein fremder Punkt darf näher sein als der eigene
            costs.append((cost, tuple(middle), tuple(size)))
        names[i] = [(0, tuple(on_map(FIXED[model, i])), tuple(size))] if (model, i) in FIXED else costs
    clash = lambda a, b: (np.abs(np.subtract(a[1], b[1])) < np.add(a[2], b[2]) / 2 + 0.3).all()   # noqa: E731
    best = {i: min(names[i]) for i in shown}
    for _ in range(8):
        for i in shown:
            best[i] = min(names[i], key=lambda c: c[0] + 80 * sum(clash(c, best[j]) for j in shown if j != i))   # noqa: B023
    return {i: np.array(best[i][1]) for i in shown}


def draw(name):
    models = PICTURES[name]
    height = len(models) * (TITLE + TALL) + (len(models) - 1) * GAP + AXIS + KEYS
    fig = plt.figure(figsize=(WIDE / 25.4, height / 25.4))
    page = fig.add_axes([0, 0, 1, 1])
    page.set(xlim=(0, WIDE), ylim=(0, height)); page.axis("off")

    def note(x, y, words, on=page, **kw):
        return on.text(x, y, words, **{"va": "baseline", "ha": "left", "color": INK, "zorder": 12, "fontsize": 9, **kw})

    for n, model in enumerate(models):
        scene, (title, zoom, rim, ring) = load(model), MODELS[model]
        people, home, me, past, seen = scene["leute"], scene["heim"], scene["ich"], scene["past"], scene["seen"]
        top = height - n * (TITLE + TALL + GAP)
        low, last = top - TITLE - TALL, n == len(models) - 1
        shown = [i for i in scene["rang"][:SHOW] if people[i]["anteil"] >= LEAST]
        first = shown[0]

        # Szene
        note(0, top - 3.7, rf"\textbf{{({'abc'[n]})}} {title}", fontsize=10)
        note(SIDE + BOX, top - 3.7, f"Kurven {zoom}-fach vergrößert", ha="right", color=NOTE)
        ax = fig.add_axes([SIDE / WIDE, low / height, BOX / WIDE, TALL / height])
        ax.set(xlim=(X0, X1), ylim=(Y0, Y1), ylabel=r"$y$ in m")
        ax.yaxis.set_label_coords(-5.4 / BOX, 0.5)
        ax.set_xticks(range(-2, 5), [f"${v}$" for v in range(-2, 5)] if last else [])
        ax.set_yticks(range(4), [f"${v}$" for v in range(4)])
        ax.set_xticks(np.arange(-1.5, X1, 1.0), minor=True); ax.set_yticks(np.arange(0.5, 3.0, 1.0), minor=True)
        if last:
            ax.set_xlabel(r"$x$ in m"); ax.xaxis.set_label_coords(0.5, -5.6 / TALL)
        ax.tick_params(labelsize=9, colors=INK, pad=2)
        ax.set_facecolor(OUTSIDE)
        ax.add_patch(Rectangle((X0, 0), min(X1, END) - X0, WIDTH, facecolor="white", lw=0, zorder=0))
        for y in (0, WIDTH):
            ax.plot([X0, min(X1, END)], [y, y], color=WALL, lw=2.0, solid_capstyle="butt", zorder=1)
        strong = {people[i]["zeile"] for i in shown}
        for row in range(len(past)):
            if row == me or not seen[row, -1]:
                continue
            track = past[row][seen[row]]
            ax.plot(*track.T, color=NOTE if row in strong else TRACK, lw=0.6, alpha=0.6, solid_joinstyle="round", zorder=2)
            ax.plot(*track[-1], "o", ms=2.6 if row in strong else 2.2, mew=0, color=INK if row in strong else TRACK, zorder=7)
        for i in shown:
            p = people[i]
            ax.plot(*np.stack([p["ort"], home]).T, color=NOTE, lw=0.5, ls=(0, (1, 2.5)), zorder=2)
            points, line = (p["ort"] + zoom / 1000 * values[:, None] * UNIT for values in (p["rose"], p["gerade"]))
            ax.add_patch(Polygon(points, closed=True, facecolor=BLUE, alpha=0.14, lw=0, zorder=4))
            ax.plot(*np.r_[points, points[:1]].T, color=BLUE, lw=0.9, solid_joinstyle="round", zorder=5)
            ax.plot(*points[p["gueltig"]].T, "o", ms=1.5, mew=0, color=BLUE, zorder=5.5)
            ax.plot(*points[~p["gueltig"]].T, "o", ms=1.8, mfc="white", mec=NOTE, mew=0.4, zorder=5.6)
            ax.plot(*np.r_[line, line[:1]].T, color=ORANGE, lw=0.9, solid_joinstyle="round", zorder=5.2)
        for i, middle in place(scene, shown, zoom, model).items():
            share, spot = german(people[i]["anteil"]) + r"\,\%", people[i]["ort"]
            words = rf"\textbf{{{i}\,$\cdot$\,{share}}}" if i == first else rf"\textbf{{{i}}}\,$\cdot$\,{share}"
            if not X0 <= spot[0] <= X1:
                words = words + r"\,$\rightarrow$" if spot[0] > X1 else r"$\leftarrow$\," + words
            ax.text(*(middle / METRE + (X0, Y0)), words, ha="center", va="center", fontsize=8, color=INK, zorder=12, bbox=HALO)
        ax.plot(*past[me][seen[me]].T, color=INK, lw=1.3, solid_joinstyle="round", zorder=8)
        ax.plot(*np.stack([home, scene["voraus"]]).T, color=INK, lw=0.9, ls=(0, (1.6, 1.4)), zorder=8)
        ax.plot(*scene["voraus"], "o", ms=3.8, mfc="white", mec=INK, mew=0.9, zorder=9)
        ax.plot(*home, "o", ms=5.2, mfc=INK, mec="white", mew=0.7, zorder=10)
        shift = (0.6, -3.9) if model == "spdiff" else (-1.6, 2.1)                # bei SPDiff darunter, darüber läge die 52 auf der Rose von 74
        note(home[0] + shift[0] / METRE, home[1] + shift[1] / METRE, rf"\textbf{{{ME}}}", on=ax, ha="center", bbox=HALO)

        # Rose des einflussreichsten Nachbarn, so gedreht, dass die Zielperson oben liegt
        best, centre, size = people[first], np.array([MID, low + TALL / 2]), RADIUS / rim
        turn = np.radians(15 * np.arange(24)) - np.arctan2(*(home - best["ort"])[::-1])
        ROUND = np.stack([-np.sin(turn), np.cos(turn)], 1)
        note(RIGHT, top - 3.7, f"Rose von Nachbar {first}", fontsize=10)
        page.add_patch(Wedge(centre, RADIUS, 0, 180, facecolor=NEAR, lw=0, zorder=0))
        for r in range(ring, rim, ring):
            page.add_patch(Circle(centre, r * size, fill=False, ec=GRID, lw=0.5, zorder=1))
        for v in ((RADIUS, 0), (0, RADIUS)):
            page.plot(*np.stack([centre - v, centre + v]).T, color=GRID, lw=0.6, zorder=1)
        page.add_patch(Circle(centre, RADIUS, fill=False, ec=INK, lw=0.7, zorder=1.5))
        for values, color in ((best["gerade"], ORANGE), (best["rose"], BLUE)):
            points = centre + size * values[:, None] * ROUND
            page.plot(*np.r_[points, points[:1]].T, color=color, lw=1.0, solid_joinstyle="round", zorder=4)
            page.plot(*points[best["gueltig"]].T, "o", ms=2.4, mew=0, color=color, zorder=4.5)
            page.plot(*points[~best["gueltig"]].T, "o", ms=2.4, mfc="white", mec=NOTE, mew=0.5, zorder=4.6)
        page.plot(*centre, "o", ms=2.6, mew=0, color=INK, zorder=8)
        note(MID, centre[1] + RADIUS + 1.5, rf"auf {ME} zu ($0^\circ$)", ha="center")
        note(MID, centre[1] - RADIUS - 4.0, rf"von {ME} weg ($180^\circ$)", ha="center")
        note(MID - RADIUS - 1.0, centre[1] - 1.1, r"$90^\circ$", ha="right"); note(MID + RADIUS + 1.0, centre[1] - 1.1, r"$90^\circ$")
        note(MID - 11.5, centre[1] + RADIUS - 2.4, rf"Rand ${rim}\,\mathrm{{mm}}$", ha="right", fontsize=8, color=NOTE)
        for m, (values, color) in enumerate(((best["rose"], BLUE), (best["gerade"], ORANGE))):
            y = centre[1] - RADIUS + 4.0 - 3.6 * m
            page.add_patch(Rectangle((MID + 14.6, y), 2.0, 2.0, facecolor=color, lw=0))
            note(MID + 17.4, y + 0.1, rf"${german(values[best['gueltig']].mean())}\,\mathrm{{mm}}$", fontsize=8)
        print(f"{title}: gezeigt", [(i, round(people[i]["anteil"], 1)) for i in shown], "| Summe", round(scene["summe"], 1), "mm |", f"Rose {first}: Mittel {best['rose'][best['gueltig']].mean():.2f} und {best['gerade'][best['gueltig']].mean():.2f} mm, gültig {int(best['gueltig'].sum())}")

    # Legende: oben die Szene, darunter die Kurven
    def key(x, y, words, mark, gap=8.0):
        mark(x, y + 1.05)
        note(x + gap, y, words)

    curve = lambda color: lambda x, y: (page.plot([x, x + 6], [y, y], color=color, lw=1.0), page.plot([x + 1, x + 3, x + 5], [y] * 3, "o", ms=2.4, mew=0, color=color))   # noqa: E731
    left = (SIDE, SIDE + 47.0, SIDE + 94.0)
    key(left[0], 5.6, "Zielperson", lambda x, y: (page.plot([x, x + 5], [y, y], color=INK, lw=1.3), page.plot([x + 5], [y], "o", ms=4.8, mew=0, color=INK)))
    key(left[1], 5.6, r"Vorhersage $\hat{\mathbf p}_{i,k+1}$", lambda x, y: (page.plot([x, x + 4.2], [y, y], color=INK, lw=0.9, ls=(0, (1.6, 1.4))), page.plot([x + 5], [y], "o", ms=4.0, mfc="white", mec=INK, mew=0.9)))
    key(left[2], 5.6, "bisherige Bahnen", lambda x, y: (page.plot([x, x + 6], [y, y], color=TRACK, lw=0.8), page.plot([x + 6], [y], "o", ms=2.2, mew=0, color=TRACK)))
    key(left[0], 0.9, "Punktverschiebung", curve(BLUE)); key(left[1], 0.9, "Eingabegradient", curve(ORANGE))
    key(left[2], 0.9, "ungültige Richtung", lambda x, y: page.plot([x + 3], [y], "o", ms=2.6, mfc="white", mec=NOTE, mew=0.5))
    fig.savefig(HERE / f"{name}.pdf", backend="pgf")
    plt.close(fig)
    print(f"{name}: {WIDE} x {height:.1f} mm, {METRE:.2f} mm je m")


for chosen in sys.argv[1:] or PICTURES:
    draw(chosen)
