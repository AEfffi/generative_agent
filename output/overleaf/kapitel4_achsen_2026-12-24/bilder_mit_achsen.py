"""Kapitel 4: Szenenbild (4.2.2) und Bahnen der Modelle (4.2.1) mit Koordinatenachsen, Aussehen wie k3_nachbarrose_* und k4_eingriff_*.

Wunsch des Verfassers vom 24.12.2026 („4 Kapitel auch definitiv in dem Stil umbauen“). Vorlagen: das alte Bewegungsbild mit allen Bahnen (Bild 7),
das alte Pfeilfeld (Bild 2) und Graphics/k4_bahnen_einzeln.pdf. val-Szene 257, Zielperson 192. Nur gespeicherte Bahnen, kein Modelllauf:
  Beobachtung und gemessene Zukunft  outputs/abschluss_20261115/rosen_szene_257_punkt/teile/agent_s42/bild_0257.npz
  alle 78 Personen, MoFlow-Student   ../kapitel4_grafiken/Claude_Szene/student_alle_257.npz (Zukunft nach fester Regel gewählt)
  alle 78 Personen, Ego-MoFlow       ../kapitel4_grafiken/Claude_Ego/k4_ego_schritt_szene.npz (Feld "vorausschau")
  Zielperson 192, acht Modelle       ../kapitel4_grafiken/Daten/<modell>.npz

    .venv/bin/python -W ignore output/overleaf/kapitel4_achsen_2026-12-24/bilder_mit_achsen.py szene_student|szene_ego|bahnen

Ausgabe: Graphics/k4_szene_student.pdf, k4_szene_ego.pdf, k4_bahnen_modelle.pdf (157,5 mm breit).
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT, STORE = HERE.parents[2], HERE.parent / "kapitel4_grafiken"
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from model_comparison.rose_scene_draw import STIL  # noqa: E402

BLUE, GREEN, INK, NOTE, GRID, TRACK, WALL, OUTSIDE = STIL.blau, STIL.gruen, STIL.tinte, STIL.gedaempft, STIL.gitter, STIL.andere, STIL.wand, STIL.aussen
RED = "#d2413a"                                                              # geht nach links, wie im alten Bewegungsbild
PERSON, DT, WIDTH, WIDE = 192, 0.4, 3.6, 157.5
plt.rcParams.update({
    "pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "text.usetex": True, "font.family": "serif", "font.size": 9,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.4, "ytick.major.size": 2.4,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.minor.size": 1.4, "ytick.minor.size": 1.4,
    "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}\usepackage{lmodern,amsmath}"})
HALO = dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.85)


def german(value, digits=1):
    return f"{value:.{digits}f}".replace(".", "{,}")


class Sheet:
    """Blatt in mm mit Achsenfeldern in m, alle Längen gleich für x und y."""

    def __init__(self, height):
        self.height, self.fig = height, plt.figure(figsize=(WIDE / 25.4, height / 25.4))

    def words(self, x, y, text, **kw):                                       # y vom oberen Rand
        return self.fig.text(x / WIDE, 1 - y / self.height, text, **{"va": "baseline", "ha": "left", "color": INK, "fontsize": 9, **kw})

    def field(self, left, top, wide, xlim, ylim, major=1, xlabel=True, ylabel=True):
        high = wide * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])
        ax = self.fig.add_axes([left / WIDE, 1 - (top + high) / self.height, wide / WIDE, high / self.height])
        ax.set(xlim=xlim, ylim=ylim)
        ticks, rows = np.arange(np.ceil(xlim[0] / major) * major, xlim[1] + 1e-6, major), np.arange(np.ceil(ylim[0]), ylim[1] + 1e-6, 1)
        ax.set_xticks(ticks, [f"${int(round(v))}$" if xlabel else "" for v in ticks])
        ax.set_yticks(rows, [f"${int(round(v))}$" if ylabel else "" for v in rows])
        ax.tick_params(labelsize=9, colors=INK, pad=2)
        ax.set_facecolor(OUTSIDE)                                            # außerhalb des Korridors grau, der Korridor selbst weiß
        ax.add_patch(Rectangle((-4, 0), 8, WIDTH, facecolor="white", lw=0, zorder=0))
        for y in (0, WIDTH):
            ax.plot([-4, 4], [y, y], color=WALL, lw=2.0 if wide > 60 else 1.2, solid_capstyle="butt", zorder=1)
        ax.metre, ax.high = wide / (xlim[1] - xlim[0]), high                 # mm je m, Höhe in mm
        if xlabel:
            ax.set_xlabel(r"$x$ in m")
            ax.xaxis.set_label_coords(0.5, -5.8 / high)
        if ylabel:
            ax.set_ylabel(r"$y$ in m")
            ax.yaxis.set_label_coords(-5.6 / wide, 0.5)
        return ax

    def save(self, name):
        (HERE / "Graphics").mkdir(exist_ok=True)
        self.fig.savefig(HERE / f"Graphics/{name}.pdf", backend="pgf")
        print(name, f"{WIDE} x {self.height} mm")


def arrow(ax, start, vector, color, lw, head, zorder=4, alpha=1.0):
    """Pfeil mit der Spitze am Ende des Vektors, head in mm."""
    length = np.hypot(*vector)
    if length < 1e-9:
        return
    along, head = vector / length, min(head / ax.metre, 0.75 * length)
    side, tip = np.array([-along[1], along[0]]), start + vector
    ax.plot(*np.stack([start, tip - 0.8 * head * along]).T, color=color, lw=lw, solid_capstyle="butt", zorder=zorder, alpha=alpha)
    ax.add_patch(Polygon([tip, tip - head * along + 0.36 * head * side, tip - head * along - 0.36 * head * side], closed=True, facecolor=color, lw=0, zorder=zorder, alpha=alpha))


def scene(model):
    """(a) alle Personen am Anker mit beobachteter und vorhergesagter Bahn, (b) drei Zeitpunkte mit einem Pfeil je Person."""
    base = np.load(ROOT / "outputs/abschluss_20261115/rosen_szene_257_punkt/teile/agent_s42/bild_0257.npz", allow_pickle=True)
    if model == "ego":
        found = np.load(STORE / "Claude_Ego/k4_ego_schritt_szene.npz")
        future = found["vorausschau"].astype(float)
    else:
        found = np.load(STORE / "Claude_Szene/student_alle_257.npz", allow_pickle=True)
        future = found["zukunft"][int(found["welt"])].astype(float)
    ids = base["ids"]
    assert (ids == found["ids"]).all()
    past = np.where(base["gueltig"][..., None], base["beobachtet"], np.nan).astype(float)
    real = np.where(base["zukunft_gueltig"][..., None], base["zukunft_echt"], np.nan).astype(float)
    path = np.concatenate([past[:, -1:], future], axis=1)                    # [78, 13, 2] mit dem Anker vorn
    first = np.array([p[np.isfinite(p[:, 0])][0] for p in past])
    way = past[:, -1, 0] - first[:, 0]
    way = np.where(way == 0, path[:, 1, 0] - path[:, 0, 0], way)             # nur ein Ort beobachtet
    color, me = np.where(way > 0, BLUE, RED), int(np.flatnonzero(ids == PERSON)[0])

    left, wide, everyone, xlim, ylim = 9.6, 147.4, ((-7.1, 7.1), (-0.8, 4.5)), (-6.3, 6.3), (-0.6, 4.2)      # Ausschnitt (a) mit allen Personen, (b) enger
    high = wide * (everyone[1][1] - everyone[1][0]) / (everyone[0][1] - everyone[0][0])
    top, gap = 6.2, 3.4
    small = (wide - 2 * gap) / 3
    low = small * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])
    under = top + high + 23.6
    sheet = Sheet(round(under + low + 9.6, 1))
    name = "Ego-MoFlow" if model == "ego" else "MoFlow-Student"
    sheet.words(0, 3.6, rf"\textbf{{(a)}} Alle ${len(ids)}$ Personen: beobachtete Bahn und Vorhersage ({name})", fontsize=10)
    ax = sheet.field(left, top, wide, *everyone)
    ax.set_xticks(np.arange(-7, 7.1, 0.5), minor=True)
    ax.set_yticks(np.arange(-0.5, 4.1, 0.5), minor=True)
    for n, c in enumerate(color):
        mine = n == me
        shade = INK if mine else c
        ax.plot(*past[n].T, color=shade, lw=1.3 if mine else 0.7, alpha=1 if mine else 0.6, marker="o", ms=2.0 if mine else 1.4, mew=0, zorder=6 if mine else 3)
        ax.plot(*path[n].T, color=shade, lw=1.0 if mine else 0.5, alpha=1 if mine else 0.45, ls=(0, (3, 1.8)), zorder=5.5 if mine else 2)
        ax.plot(*past[n, -1], "o", ms=5.2 if mine else 3.6, mfc=shade, mec="white", mew=0.7 if mine else 0.4, zorder=8 if mine else 4)
    ax.text(past[me, -1, 0] - 3.7 / ax.metre, past[me, -1, 1] - 3.3 / ax.metre, rf"\textbf{{{PERSON}}}", ha="center", va="baseline", zorder=12, bbox=HALO)   # frei von anderen Personen

    # Legende zwischen (a) und (b)
    key, y = sheet.fig.add_axes([0, 0, 1, 1], zorder=-1), top + high + 11.4
    key.set(xlim=(0, WIDE), ylim=(sheet.height, 0))
    key.axis("off")
    entries = [(9.6, "geht nach rechts", lambda x: (key.plot([x, x + 5], [y] * 2, color=BLUE, lw=0.8, marker="o", ms=1.6, mew=0), key.plot([x + 5], [y], "o", ms=3.8, mew=0, color=BLUE))),
               (43.4, "geht nach links", lambda x: (key.plot([x, x + 5], [y] * 2, color=RED, lw=0.8, marker="o", ms=1.6, mew=0), key.plot([x + 5], [y], "o", ms=3.8, mew=0, color=RED))),
               (75.0, "vorhergesagte Bahn", lambda x: key.plot([x, x + 6], [y] * 2, color=NOTE, lw=0.7, ls=(0, (3, 1.8)))),
               (112.6, "gemessener Ort in (b)", lambda x: key.plot([x + 3], [y], "o", ms=2.8, mfc="none", mec=NOTE, mew=0.5))]
    for x, words, draw in entries:
        draw(x)
        sheet.words(x + 7.6, y + 1.05, words)

    sheet.words(0, under - 6.0, r"\textbf{(b)} Vorhergesagte Bewegung zu drei Zeitpunkten", fontsize=10)
    for column, step in enumerate((4, 8, 12)):
        ax = sheet.field(left + column * (small + gap), under, small, xlim, ylim, major=2, ylabel=column == 0)
        ax.plot(*real[:, step - 1].T, "o", ms=1.9, mfc="none", mec=TRACK, mew=0.4, zorder=2)
        for n, c in enumerate(color):
            speed = (path[n, step] - path[n, step - 1]) / DT                 # Pfeillänge = Weg in 1 s bei diesem Tempo
            arrow(ax, path[n, step], speed * 1.0, INK if n == me else c, 1.1 if n == me else 0.7, 1.5, zorder=6 if n == me else 4)
            if n == me:
                ax.plot(*path[n, step], "o", ms=2.8, mfc=INK, mec="white", mew=0.4, zorder=7)
        sheet.words(left + column * (small + gap) + small / 2, under - 1.2, f"nach ${german(step * DT)}" + r"\,\mathrm{s}$", ha="center")
    sheet.save(f"k4_szene_{model}")
    shown = [(np.abs(path[:, s, 0]) <= r[0][1]) & (path[:, s, 1] >= r[1][0]) & (path[:, s, 1] <= r[1][1]) for s, r in ((0, everyone), (4, (xlim, ylim)), (8, (xlim, ylim)), (12, (xlim, ylim)))]
    print("Personen im Ausschnitt am Anker und nach 1,6 / 3,2 / 4,8 s:", [int(v.sum()) for v in shown], "| nach rechts", int((color == BLUE).sum()), "nach links", int((color == RED).sum()))


MODELS = [("cvm", "Konstante Geschwindigkeit"), ("gru", "Social-GRU"), ("agent_s42", "Agenten-Policy"), ("spdiff", "SPDiff"), ("teacher_d1_s42", "MoFlow-Teacher"),
          ("student", "MoFlow-Student"), ("egomf_w6b_a", "Ego-MoFlow ohne Vorausschau"), ("egomf_w6b_a_o2s_top15", "Ego-MoFlow")]


def paths():
    """Zielperson 192 in acht Feldern: beobachtete Bahn, gemessene Zukunft und Vorhersage, weitere Zukünfte blass."""
    def person(model):
        d = np.load(STORE / f"Daten/{model}.npz", allow_pickle=True)
        row = d["ids"].tolist().index(PERSON)
        return d["past"][row].astype(float), d["tracks"][:, row].astype(float), int(d["k"])
    past, real, _ = person("echt")
    real = real[0]
    left, gap, xlim, ylim = 9.6, 3.0, (-0.6, 5.4), (-0.2, 2.3)
    wide = (WIDE - 0.5 - left - 2 * gap) / 3
    high = wide * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])
    pitch, top = high + 5.8, 4.4
    sheet = Sheet(round(top + 3 * pitch - 5.8 + 9.4, 1))
    for n, (model, title) in enumerate(MODELS):
        row, column = divmod(n, 3)
        x, y = left + column * (wide + gap), top + row * pitch
        ax = sheet.field(x, y, wide, xlim, ylim, xlabel=n in (5, 6, 7), ylabel=column == 0)
        _, tracks, k = person(model)
        fault = np.linalg.norm(tracks[k, 1:] - real[1:], axis=1).mean()
        for w, track in enumerate(tracks):
            if w != k:
                ax.plot(*track.T, color=BLUE, lw=0.45, alpha=0.3, zorder=3)
        ax.plot(*past.T, color=INK, lw=1.2, marker="o", ms=1.9, mew=0, zorder=6)
        ax.plot(*real.T, color=GREEN, lw=0.9, marker="o", ms=2.2, mfc="white", mec=GREEN, mew=0.6, zorder=4)
        ax.plot(*tracks[k].T, color=BLUE, lw=1.1, marker="o", ms=2.2, mew=0, zorder=5)
        ax.plot(*past[-1], "o", ms=4.4, mfc=INK, mec="white", mew=0.6, zorder=7)
        sheet.words(x, y - 1.2, title)
        sheet.words(x + wide - 1.2, y + 4.0, rf"ADE ${german(fault, 2)}\,\mathrm{{m}}$", ha="right")
        print(f"{title:30s} ADE {fault:.3f} m, {len(tracks)} Zukünfte, gezeigt Nr. {k + 1}")
    key = sheet.fig.add_axes([0, 0, 1, 1], zorder=-1)
    key.set(xlim=(0, WIDE), ylim=(sheet.height, 0))
    key.axis("off")
    x, y = left + 2 * (wide + gap) + 4.0, top + 2 * pitch + 9.6                # unter der Achsenbeschriftung des Felds darüber
    for words, style in (("beobachtete Bahn", dict(color=INK, lw=1.2, marker="o", ms=1.9, mew=0)), ("gemessene Zukunft", dict(color=GREEN, lw=0.9, marker="o", ms=2.2, mfc="white", mec=GREEN, mew=0.6)),
                         ("Vorhersage", dict(color=BLUE, lw=1.1, marker="o", ms=2.2, mew=0)), ("weitere Zukünfte", dict(color=BLUE, lw=0.45, alpha=0.5))):
        key.plot([x, x + 6], [y, y], **style)
        sheet.words(x + 7.8, y + 1.05, words)
        y += 4.6
    sheet.save("k4_bahnen_modelle")


if __name__ == "__main__":
    {"szene_student": lambda: scene("student"), "szene_ego": lambda: scene("ego"), "bahnen": paths}[sys.argv[1]]()
