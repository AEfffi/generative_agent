"""Einflussanteile für Zielperson 130 nach allen drei Maßen, je Bild zwei Modelle nebeneinander: drei Karten untereinander, darunter Balken.

    k4_beide_anteile        Agenten-Policy, MoFlow-Student     (4.2.3)
    k4_anteile_gru_spdiff   Social-GRU, SPDiff                 (Anhang)
    k4_anteile_teacher_ego  MoFlow-Teacher, Ego-MoFlow         (Anhang)

Alle Bilder haben denselben Ausschnitt, dieselbe Linienbreite je Prozent und dieselbe Balkenhöhe je Prozent, die sechs Modelle sind also direkt vergleichbar.
Vorlage: outputs/abschluss_20261115/rosen_szene_257_punkt/attention_anteile.py. Geändert am 26.12.: eigene Karte für den Eingabegradienten (vorher nur in den Balken), übrige Modelle,
Balken für die ersten drei Nachbarn je Modell nach der Punktverschiebung und den ersten nach Gradient und Gewicht. Vorige Fassung: beide_anteile_zwei_karten.py.

    .venv/bin/python -B -W ignore output/overleaf/kapitel4_grafiken/Claude_Auswahl/beide_anteile.py [Name eines Bildes]
"""
import sys
from itertools import combinations, product

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

from original_laden import BLUE, GREEN, GRID, HERE, INK, LATEX, NOTE, ORANGE, OUTSIDE, TRACK, WALL, german, writer
from person_laden import TARGET, cover, order, person

NAMES = {"agent_s42": ("Agenten-Policy", "Paargewicht"), "student": ("MoFlow-Student", "Attention"), "gru": ("Social-GRU", "Paargewicht"), "spdiff": ("SPDiff", None),
         "teacher_d1_s42": ("MoFlow-Teacher", "Attention"), "egomf_w6b_a_orakel": ("Ego-MoFlow", "Attention")}
PICTURES = {"k4_beide_anteile": (("agent_s42", "student"), 40, "right"), "k4_anteile_gru_spdiff": (("gru", "spdiff"), 50, "left"),
            "k4_anteile_teacher_ego": (("teacher_d1_s42", "egomf_w6b_a_orakel"), 40, "right")}   # Modelle, Ende der Balkenachse in %, Seite der Deckung
REACH = {"student": 4.0, "teacher_d1_s42": 4.0}                                   # Reichweite der abgelesenen Attention in m
LINES, NAMED = 10, 5                                                              # Linien je Karte, davon beschriftet
WIDE, SIDE, GAP, HEAD, LINE, AXIS = 157.5, 9.0, 4.0, 5.4, 5.2, 8.0                # mm: Breite, y-Achse, Abstand, Titel, Zeile, x-Achse
HALF = (WIDE - SIDE - GAP) / 2
(X0, X1), (Y0, Y1), END = (-1.75, 4.3), (-0.1, 2.06), 4.0                         # Ausschnitt und Wandende in m
SCALE = HALF / (X1 - X0)
TALL = (Y1 - Y0) * SCALE
BARS, PER, LOW = HEAD + 3 * TALL + 2 * LINE + AXIS + 2.4, 0.5, 8.4                # Oberkante der Balken, mm je Prozent, Platz für Nummer und Abstand
PLACE = {114: (0.4, 2.8), 178: (4.1, 0.6), 182: (3.6, 0.6), 170: (3.6, -0.6), 123: (-3.8, 0.5), 159: (-3.5, -0.5), 135: (-1.2, -2.6), 165: (-3.6, 0.0), 95: (-0.6, -2.8),
         109: (3.8, 0.5), 126: (3.5, -1.2), 173: (-3.4, -2.2), 180: (3.3, -2.0), 157: (3.8, 0.0), 177: (4.0, 0.0), 187: (-3.0, -1.9)}   # Versatz der Nummer zum Punkt in mm, in allen Karten gleich
HOME = np.array([-0.2, -3.0])                                                     # Nummer der Zielperson: Versatz in mm
HALO = dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.85)
plt.rcParams.update(LATEX)

on_paper = lambda spot: (np.asarray(spot, float) - (X0, Y0)) * SCALE              # noqa: E731  Karte in mm, y nach oben
thick = lambda part: 0.5 + 17.0 * part / 100                                      # noqa: E731  Linienbreite in pt
dot = lambda part: 8 + 90 * part / 100                                            # noqa: E731  Punktfläche in pt²


def settle(bars, marks, bar):
    """Zahlen über den Balken: möglichst mittig und tief, ohne andere Balken oder Zahlen zu berühren. Gibt je Zahl die linke untere Ecke zurück (mm)."""
    choice = []
    for left, top, words in marks:
        wide = 1.5 * sum(c.isdigit() for c in words) + 0.85
        choice.append([(x, top + 0.6 + up, wide, 1.2 * up + 0.5 * abs(x + wide / 2 - left - bar / 2)) for x in (left + bar - wide, left + (bar - wide) / 2, left, left + bar - wide - 0.4, left + 0.4) for up in (0, 0.7, 1.4, 2.1, 2.8)])
    def cost(setting):
        total = sum(c[3] + 50 * (c[0] < 0.3) for c in setting)                    # nicht auf die Achse
        total += sum(50 for x, y, wide, _ in setting for left, top in bars if left < x + wide + 0.2 and x < left + bar + 0.2 and y < top + 0.45)
        return total + sum(50 for a, b in combinations(setting, 2) if a[0] < b[0] + b[2] + 0.7 and b[0] < a[0] + a[2] + 0.7 and abs(a[1] - b[1]) < 2.3)
    return [(x, y) for x, y, _, _ in min(product(*choice), key=cost)]


def draw(name):
    models, limit, side = PICTURES[name]
    high = PER * limit
    height = BARS + high + LOW
    fig = plt.figure(figsize=(WIDE / 25.4, height / 25.4))
    paper = fig.add_axes([0, 0, 1, 1], zorder=5)
    paper.set(xlim=(0, WIDE), ylim=(height, 0)); paper.axis("off")
    text = writer(paper)
    field = lambda x, y, wide, tall: fig.add_axes([x / WIDE, 1 - (y + tall) / height, wide / WIDE, tall / height])   # noqa: E731

    def number(ax, middle, words):
        ax.text(*(np.asarray(middle) / SCALE + (X0, Y0)), words, ha="center", va="center", fontsize=8, color=INK, zorder=11, bbox=HALO)

    def chart(ax, p, model, kind, color):
        """Gang, Bahnen, Zielperson mit Vorhersage für den nächsten Schritt und Linien wie im Original: Breite und Punktgröße wachsen mit dem Anteil."""
        share = p["anteil"][kind]
        ax.set_facecolor(OUTSIDE)
        ax.add_patch(Rectangle((X0, 0), END - X0, Y1, facecolor="white", lw=0, zorder=0))
        ax.plot([X0, END], [0, 0], color=WALL, lw=2.0, solid_capstyle="butt", zorder=1)
        for row in np.flatnonzero(p["gesehen"][:, -1]):
            track = p["bahnen"][row][p["gesehen"][row]]
            if row != p["ich"]:
                ax.plot(*track.T, color=TRACK, lw=0.6, alpha=0.6, solid_joinstyle="round", zorder=2)
                ax.plot(*track[-1], "o", ms=2.3, mew=0, color=TRACK, zorder=6)
        ranked = [int(s) for s in order(share)[:LINES] if share[s] > 0]
        for s in ranked[::-1]:                                                    # der einflussreichste zuletzt, also obenauf
            ax.plot(*np.stack([p["ort"][s], p["heim"]]).T, color=color, lw=thick(share[s]), alpha=0.42, solid_capstyle="round", zorder=3)
            ax.scatter(*p["ort"][s], s=dot(share[s]), color=color, edgecolor="white", linewidth=0.5, zorder=7.5)
        named = [s for s in ranked[:NAMED] if X0 <= p["ort"][s][0] <= X1 and Y0 <= p["ort"][s][1] <= Y1]   # Nachbarn außerhalb des Ausschnitts bekommen keine Nummer
        places = {s: on_paper(p["ort"][s]) + PLACE[int(p["ids"][s])] for s in named}
        for s, middle in places.items():
            number(ax, middle, rf"\textbf{{{p['ids'][s]}}}" if s == ranked[0] else f"{p['ids'][s]}")
        ax.plot(*p["bahnen"][p["ich"]][p["gesehen"][p["ich"]]].T, color=INK, lw=1.3, solid_joinstyle="round", zorder=8)
        ax.plot(*np.stack([p["heim"], p["voraus"]]).T, color=INK, lw=0.9, ls=(0, (1.2, 1.0)), zorder=8)
        ax.plot(*p["voraus"], "o", ms=3.4, mfc="white", mec=INK, mew=0.8, zorder=9)
        ax.plot(*p["heim"], "o", ms=5.0, mfc=INK, mec="white", mew=0.6, zorder=10)
        number(ax, on_paper(p["heim"]) + HOME, rf"\textbf{{{TARGET}}}")
        if kind == "A" and model in REACH:
            ax.add_patch(Circle(p["heim"], REACH[model], fill=False, ec=NOTE, lw=0.7, ls=(0, (3, 2)), zorder=1.5))
            at = p["heim"][0] + np.sqrt(REACH[model] ** 2 - (0.42 - p["heim"][1]) ** 2)
            ax.annotate(r"$4\,\mathrm m$", (at, 0.42), ha="center", va="center", fontsize=8, color=NOTE, zorder=4, bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none"))
        ax.set(xlim=(X0, X1), ylim=(Y0, Y1))
        return ranked

    people = {model: person(model) for model in models}
    ids, distance = people[models[0]]["ids"], people[models[0]]["abstand"]
    assert all((p["ids"] == ids).all() for p in people.values())
    has = {model: ("D", "G", "A") if NAMES[model][1] else ("D", "G") for model in models}
    first = {(model, kind): int(order(people[model]["anteil"][kind])[0]) for model in models for kind in has[model]}
    shown = sorted({int(s) for p in people.values() for s in order(p["anteil"]["D"])[:3]} | set(first.values()), key=lambda s: distance[s])
    pitch = HALF / len(shown)
    bar, slit = min(2.5, (pitch - 2.2) / 3), 0.3
    print(f"\n{name}: in den Balken", [(int(ids[s]), round(float(distance[s]), 1)) for s in shown])

    for column, model in enumerate(models):
        p, x0, (title, weight) = people[model], SIDE + column * (HALF + GAP), NAMES[model]
        text(x0 if column else 0, 1.9, rf"\textbf{{({'ab'[column]})}} {title}", fontsize=10)
        kinds = (("D", BLUE, "Punktverschiebung"), ("G", ORANGE, "Eingabegradient"), ("A", GREEN, weight))[:len(has[model])]
        for low, (kind, color, words) in enumerate(kinds):
            y, last = HEAD + low * (TALL + LINE), low == len(kinds) - 1
            ax = field(x0, y, HALF, TALL)
            ranked = chart(ax, p, model, kind, color)
            print("  ", title, words, [(int(ids[s]), round(float(p["anteil"][kind][s]), 1)) for s in ranked])
            ax.set_xticks(range(-1, 5), [f"${v}$" for v in range(-1, 5)] if last else [])
            ax.set_yticks((0, 1, 2), [] if column else ["$0$", "$1$", "$2$"])
            ax.set_xticks(np.arange(-1.5, 4.1, 0.5), minor=True); ax.set_yticks((0.5, 1.5), minor=True)
            ax.tick_params(labelsize=9, colors=INK, pad=2)
            if last:
                text(x0 + HALF / 2, y + TALL + 6.3, r"$x$ in m", ha="center")
            if not column:
                text(1.8, y + TALL / 2, r"$y$ in m", rotation=90, ha="center", va="center")
            text(x0 + HALF - 6.6, y - 2.9, words, ha="right")
            paper.plot([x0 + HALF - 5.4, x0 + HALF], [y - 2.9] * 2, color=color, lw=3.0, alpha=0.6, solid_capstyle="butt")
        if weight is None:
            for n, words in enumerate((f"Bei {title} lässt sich kein", "einzelnes Gewicht je Nachbar ablesen.")):
                text(x0 + HALF / 2, HEAD + 2 * (TALL + LINE) + TALL / 2 + 4.4 * n, words, ha="center", color=NOTE)

        # Balken: in beiden Modellen dieselben Nachbarn, nach Abstand sortiert, dieselbe Achse
        ax = field(x0, BARS, HALF, high)
        ax.set(xlim=(0, HALF), ylim=(0, high))
        ticks = range(0, limit, 10)
        ax.set_yticks([PER * v for v in ticks], [] if column else [f"${v}$" for v in ticks]); ax.set_xticks([])
        ax.tick_params(labelsize=9, colors=INK, pad=2)
        ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
        bars, marks = [], []
        for n, s in enumerate(shown):
            middle = (n + 0.5) * pitch
            value = {kind: float(p["anteil"][kind][s]) for kind in has[model]}
            left = {kind: middle + (m - 1.5) * (bar + slit) + slit / 2 for m, kind in enumerate("DGA")}
            for kind, color in zip("DGA", (BLUE, ORANGE, GREEN)):
                if kind in value:
                    ax.add_patch(Rectangle((left[kind], 0), bar, PER * value[kind], facecolor=color, lw=0, zorder=3))
                    bars.append((left[kind], PER * value[kind]))
                    if first[model, kind] == s:                                   # Zahl nur beim einflussreichsten Nachbarn je Maß
                        marks.append((left[kind], PER * value[kind], german(value[kind], 1)))
            text(x0 + middle, BARS + high + 2.4, f"{ids[s]}", ha="center")
            text(x0 + middle, BARS + high + 6.1, german(float(distance[s]), 1) + r"$\,\mathrm m$", ha="center", fontsize=8, color=NOTE)
        for (x, y), words in zip(settle(bars, marks, bar), [m[2] for m in marks]):
            ax.text(x, y, words, ha="left", va="baseline", fontsize=8, color=INK, zorder=4)
        edge = x0 + HALF if side == "right" else x0 + 26.6                        # rechte Kante der Angaben zur Deckung
        rows = [(kind, color) for kind, color in (("G", ORANGE), ("A", GREEN)) if kind in value]
        ax.add_patch(Rectangle((edge - x0 - 25.8, high - 0.4 - 4.3 * len(rows)), 25.8, 0.4 + 4.3 * len(rows), facecolor="white", lw=0, zorder=2))   # Gitterlinie hinter der Schrift
        for n, (kind, color) in enumerate(rows):
            y, same = BARS + 1.6 + 4.3 * n, cover(p["anteil"]["D"], p["anteil"][kind])
            text(edge - 0.4, y, rf"${same:.0f}\,\%$", ha="right")
            paper.add_patch(Rectangle((edge - 11.6, y - 1.2), 2.4, 2.4, facecolor=color, lw=0))
            text(edge - 12.6, y, "Deckung", ha="right")
            print("     Deckung", kind, round(same, 1))
    text(1.8, BARS + high / 2, r"Anteil in \%", rotation=90, ha="center", va="center")
    print("   Größe", WIDE, "x", round(height, 1), "mm | Karte", round(SCALE, 1), "mm je m,", round(TALL, 1), "mm hoch")
    fig.savefig(HERE / f"{name}.pdf", backend="pgf")
    plt.close(fig)


for chosen in sys.argv[1:] or PICTURES:
    draw(chosen)
