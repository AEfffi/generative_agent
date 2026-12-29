"""Bilder zu „Modelle gegeneinander“: je Paarung die Ausgangslage und die beiden gemischten Läufe, 12 Schritte.

    nice -n 19 .venv/bin/python -W ignore outputs/abschluss_20261115/ausblick_gegeneinander/bild.py

Liest nur bahnen_257.npz (kein Modell). Schreibt bild_<a>_<b>.pdf und .png, 157,5 mm breit wie die Szenenbilder in Kapitel 4.
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "output/overleaf/kapitel4_achsen_2026-12-24")]

import fitz  # noqa: E402
import numpy as np  # noqa: E402
from bilder_mit_achsen import BLUE, GREEN, HALO, INK, NOTE, RED, WIDE, Sheet  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from model_comparison.real_distances import closest_approach  # noqa: E402

LABEL = {"policy": "Agenten-Policy", "ego": "Ego-MoFlow", "gru": "Social-GRU"}
SHADE = {139: "#164a8f", 143: BLUE, 192: "#8f211b", 180: RED}  # je Richtung zwei Töne, damit man beide Personen verfolgen kann
PLACE = {139: (0.0, -1.0), 143: (0.0, 1.0), 192: (0.0, 1.0), 180: (0.0, -1.0)}  # Nummer über oder unter dem Ort jetzt in (a) und (b)
LEFT, FIELD = 9.6, 147.4  # mm
ALL = ((-7.1, 7.1), (-0.5, 4.1))  # Ausgangslage: alle 78 Personen
CLOSE = ((-3.95, 5.4), (-0.15, 2.05))  # Ausschnitt mit allen beobachteten Punkten der vier hervorgehobenen Personen
DASH = (0, (3.2, 1.8))
GRAY = "#7f7f7a"  # heller als der schwarze Eigenlauf
SEEN = dict(color=GRAY, lw=0.8, marker="o", ms=2.7, mfc="white", mec=GRAY, mew=0.8)  # beobachtet: grau mit offenen Kreisen, nie farbig


def high(view) -> float:
    return FIELD * (view[1][1] - view[1][0]) / (view[0][1] - view[0][0])


def draw(data, first: str, second: str) -> None:
    ids, right, past, real = data["ids"], data["rechts"], data["vergangenheit"], data["echt"]
    known, meta = data["gueltig"], json.loads(str(data["meta"]))
    shown, limit = meta["gezeigt"], meta["kontakt_m"]
    past = np.where(known[..., None], past, np.nan)
    color = np.where(right, BLUE, RED)
    main = [int(np.flatnonzero(ids == person)[0]) for person in shown]
    start = past[:, -1]

    top = [5.2, 0.0, 0.0]
    top[1] = top[0] + high(ALL) + 17.0
    top[2] = top[1] + high(CLOSE) + 11.0
    sheet = Sheet(round(top[2] + high(CLOSE) + 26.5, 1))
    key = sheet.fig.add_axes([0, 0, 1, 1], zorder=-1)
    key.set(xlim=(0, WIDE), ylim=(sheet.height, 0))
    key.axis("off")

    def number(ax, row: int, side: tuple[float, float]) -> None:
        """Nummer neben dem Start: seitlich 1,7 mm, darüber oder darunter 2,9 mm entfernt."""
        ax.text(start[row, 0] + (1.7 if side[1] == 0 else 2.9) * side[0] / ax.metre, start[row, 1] + 2.9 * side[1] / ax.metre,
                rf"\textbf{{{ids[row]}}}", ha={-1.0: "right", 0.0: "center"}.get(side[0], "left" if side[1] == 0 else "center"), va="center",
                zorder=12, color=INK, bbox=HALO)

    def touch(ax, tracks) -> None:
        """Kommen sich zwei hervorgehobene Personen näher als die Kontaktgrenze, wird die Stelle umringt und beschriftet."""
        for n, i in enumerate(main):
            for j in main[n + 1:]:
                near = closest_approach(tracks[[i, j]])[0, 1]
                if near >= limit:
                    continue
                fine = np.linspace(0, 12, 2401)
                both = [np.stack([np.interp(fine, np.arange(13), tracks[k, :, axis]) for axis in (0, 1)], 1) for k in (i, j)]
                spot = np.mean([one[np.linalg.norm(both[0] - both[1], axis=1).argmin()] for one in both], axis=0)
                ax.plot(*spot, "o", ms=11, mfc="none", mec=INK, mew=0.9, zorder=11)
                words = rf"${ids[i]}$ und ${ids[j]}$: ${near:.2f}".replace(".", "{,}") + r"\,\mathrm{m}$ Abstand"
                ax.annotate(words, spot, spot + np.array([0.55, 0.62]), ha="center", va="center", color=INK, zorder=12, bbox=HALO,
                            arrowprops=dict(arrowstyle="-", color=INK, lw=0.6, shrinkA=1, shrinkB=5.5))

    # Ausgangslage, in allen Läufen gleich
    sheet.words(0, 3.0, rf"Ausgangslage, in jedem Lauf gleich: ${len(ids)}$ Personen, beobachtete Bahn grau", fontsize=10)
    ax = sheet.field(LEFT, top[0], FIELD, *ALL)
    for row in range(len(ids)):
        big = row in main
        ax.plot(*past[row].T, **(SEEN if big else dict(color=NOTE, lw=0.6, alpha=0.45)), zorder=5 if big else 3)
        ax.plot(*start[row], "o", ms=5.0 if big else 3.2, mfc=color[row], mec="white", mew=0.6 if big else 0.4, alpha=1 if big else 0.75,
                zorder=8 if big else 4)
        if big:
            number(ax, row, (0.0, 1.0 if right[row] else -1.0))
    (x0, x1), (y0, y1) = CLOSE
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=INK, lw=0.7, zorder=9))
    ax.text(x1 - 0.06, y1 + 0.07, r"Ausschnitt für \textbf{(a)} und \textbf{(b)}", ha="right", va="bottom", color=INK, zorder=12, bbox=HALO)

    # die beiden gemischten Läufe
    for letter, place, a, b in (("a", top[1], first, second), ("b", top[2], second, first)):
        mixed = data[f"{a}|{b}"]
        line = place - 2.3
        sheet.words(0, line, rf"\textbf{{({letter})}}", fontsize=10)
        for x, shade, words in ((7.0, BLUE, f"nach rechts: {LABEL[a]}"), (75.0, RED, f"nach links: {LABEL[b]}")):
            key.plot([x, x + 3.2, x + 6.4], [line - 1.1] * 3, color=shade, lw=1.3, marker="o", ms=2.8, mew=0)
            sheet.words(x + 8.2, line, words, fontsize=10)
        ax = sheet.field(LEFT, place, FIELD, *CLOSE, xlabel=letter == "b")
        for row in range(len(ids)):
            if row not in main:
                ax.plot(*np.vstack([start[row], mixed[row]]).T, color=color[row], lw=0.7, alpha=0.22, zorder=2)
                ax.plot(*start[row], "o", ms=3.4, mfc=color[row], mec="none", alpha=0.3, zorder=2)
        for row in main:
            own = a if right[row] else b
            paths = {"real": np.vstack([start[row], real[row]]), "own": np.vstack([start[row], data[f"{own}|{own}"][row]]),
                     "mixed": np.vstack([start[row], mixed[row]])}
            ax.plot(*paths["real"].T, color=GREEN, lw=1.2, ls=DASH, zorder=5)
            ax.plot(*paths["own"].T, color=INK, lw=0.6, zorder=6)
            strong = SHADE[int(ids[row])]
            ax.plot(*past[row].T, **SEEN, zorder=4)
            ax.plot(*paths["mixed"].T, color=strong, lw=1.4, marker="o", ms=3.0, mew=0, zorder=7)
            for name, shade in (("real", GREEN), ("own", INK), ("mixed", strong)):
                ax.plot(*paths[name][-1], "o", ms=3.8, mfc="white", mec=shade, mew=0.8 if name != "mixed" else 1.2, zorder=8)
            ax.plot(*start[row], "o", ms=6.2, mfc=strong, mec="white", mew=0.8, zorder=9)
            number(ax, row, PLACE[int(ids[row])])
        touch(ax, np.concatenate([start[:, None], mixed], 1))

    # Legende
    y = sheet.height - 13.0
    key.plot([LEFT + 5.0 * n / 3 for n in range(7)], [y] * 7, **SEEN)
    key.plot([LEFT + 12.4], [y], "o", ms=6.2, mfc=BLUE, mec="white", mew=0.8)
    key.plot([LEFT + 15.4], [y], "o", ms=6.2, mfc=RED, mec="white", mew=0.8)
    sheet.words(LEFT + 19.4, y + 1.05, r"beobachtet: $7$ Punkte (grau) und der Ort jetzt (nach rechts blau, nach links rot)")
    y += 5.0
    for x, shades in ((LEFT, (SHADE[139], BLUE)), (LEFT + 16.0, (SHADE[192], RED))):
        for n, shade in enumerate(shades):
            key.plot([x + 7.6 * n, x + 7.6 * n + 2.8, x + 7.6 * n + 5.6], [y] * 3, color=shade, lw=1.4, marker="o", ms=3.0, mew=0)
    sheet.words(LEFT + 31.6, y + 1.05, r"vorhergesagt, gemischter Lauf ($12$ Punkte)")
    key.plot([106.0, 111.0], [y, y], color=BLUE, lw=0.7, alpha=0.4)
    key.plot([112.4, 117.4], [y, y], color=RED, lw=0.7, alpha=0.4)
    sheet.words(119.4, y + 1.05, "übrige Personen")
    y += 5.0
    for x, shade, style, width, words in ((LEFT, INK, "-", 0.6, "vorhergesagt, Eigenlauf"), (72.0, GREEN, DASH, 1.2, "echte Bahn")):
        key.plot([x, x + 10.0], [y, y], color=shade, lw=width, ls=style)
        sheet.words(x + 12.0, y + 1.05, words)
    key.plot([114.8], [y], "o", ms=3.8, mfc="white", mec=NOTE, mew=0.8)
    sheet.words(119.4, y + 1.05, r"Ort nach $4{,}8\,\mathrm{s}$")

    target = HERE / f"bild_{first}_{second}.pdf"
    sheet.fig.savefig(target, backend="pgf")
    with fitz.open(target) as document:
        document[0].get_pixmap(dpi=230).save(target.with_suffix(".png"))
    print(target.name, f"{WIDE} x {sheet.height} mm")


if __name__ == "__main__":
    stored = np.load(HERE / "bahnen_257.npz", allow_pickle=True)
    for pairing in json.loads(str(stored["meta"]))["paarungen"]:
        draw(stored, *pairing)
