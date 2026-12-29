"""Bild für 4.2.1: Vorhersagen aller Modelle für Zielperson 130 (val-Szene 252, Aufnahme bot-360-120-120), Bahnen aus rechnen.py.

Aussehen und Zeichenfunktionen aus ../../kapitel4_achsen_2026-12-24/bilder_mit_achsen.py. Gegenüber dem Bild dort: Person 130 statt 192, dieselbe wie in 4.2.3,
Ego-MoFlow mit einer und mit 20 Welten statt ohne Vorausschau (dieselben Zeilen wie tab:endtabelle). Kennzahlen über jedem Feld: mit einer Welt der ADE,
mit 20 Welten Energy Score und Streuung über alle Welten (eq:energy_score, eq:streuung). Rechts von x = 4 m ist der Korridor offen, deshalb nicht grau.

    .venv/bin/python -W ignore output/overleaf/kapitel4_2_2026-12-27/bild_bahnen/bild.py
"""
import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "kapitel4_achsen_2026-12-24"))
from bilder_mit_achsen import BLUE, GREEN, INK, NOTE, OUTSIDE, WIDE, Sheet, german  # noqa: E402

ROWS = [(r"\textbf{(a)} Eine Welt ($K=1$)", [("cvm", "konst. Geschwindigkeit"), ("gru", "Social-GRU"), ("agent_s42", "Agenten-Policy"), ("egomf_w6b_a_o2s_top15", "Ego-MoFlow ($K=1$)")]),
        (r"\textbf{(b)} $20$ Welten ($K=20$)", [("spdiff", "SPDiff"), ("teacher_d1_s42", "MoFlow-Teacher"), ("student", "MoFlow-Student"), ("egomf_w6b_a_o2z_top15", "Ego-MoFlow ($K=20$)")])]
XLIM, YLIM, LEFT, GAP = (-1.3, 4.8), (-0.18, 2.85), 9.6, 2.6


def load(model):
    d = np.load(HERE / f"Daten/{model}.npz", allow_pickle=True)
    start = d["anker"].astype(float)
    tracks = np.concatenate([np.broadcast_to(start, (len(d["bahnen"]), 1, 2)), d["bahnen"].astype(float)], axis=1)
    return tracks, np.where(d["gesehen"][:, None], d["bisher"], np.nan).astype(float), int(d["welt"])


def spread(tracks):
    """S_i aus eq:streuung: mittlerer Abstand zweier verschiedener Welten, über die zwölf Folgezeitpunkte gemittelt."""
    gap = np.linalg.norm(tracks[:, None, 1:] - tracks[None, :, 1:], axis=-1)
    return gap.sum((0, 1)).mean() / (len(tracks) * (len(tracks) - 1))


def main():
    (real,), past, _ = load("echt")
    past = past[-3:]                                                         # nur die letzten drei der acht beobachteten Orte
    wide = (WIDE - 0.5 - LEFT - 3 * GAP) / 4
    high = wide * (YLIM[1] - YLIM[0]) / (XLIM[1] - XLIM[0])
    tops = (13.8, 13.8 + high + 17.8)                                        # über jedem Feld: Reihentitel, Modellname, Kennzahlen
    sheet = Sheet(round(tops[1] + high + 9.4 + 5.0, 1))
    for row, (group, models) in enumerate(ROWS):
        sheet.words(0, tops[row] - 10.2, group, fontsize=10)
        for column, (model, title) in enumerate(models):
            x, y = LEFT + column * (wide + GAP), tops[row]
            ax = sheet.field(x, y, wide, XLIM, YLIM, xlabel=row == 1, ylabel=column == 0)
            ax.set_facecolor("white")
            ax.add_patch(Rectangle((-4, YLIM[0]), 8, -YLIM[0], facecolor=OUTSIDE, lw=0, zorder=0))
            ax.plot([4, 4], [0, YLIM[1]], color=NOTE, lw=0.4, ls=(0, (3, 2.5)), alpha=0.7, zorder=1)      # offenes Korridorende
            tracks, _, k = load(model)
            assert np.nanmin(tracks[..., 1]) > YLIM[0] and np.nanmax(tracks[..., 1]) < YLIM[1] and np.nanmax(tracks[..., 0]) < XLIM[1], model
            error = np.linalg.norm(tracks[:, 1:] - real[1:], axis=-1).mean(-1)
            for w, track in enumerate(tracks):
                if w != k:
                    ax.plot(*track.T, color=BLUE, lw=0.45, alpha=0.4, zorder=3)
            ax.plot(*past.T, color=INK, lw=1.2, marker="o", ms=1.8, mew=0, zorder=6)
            ax.plot(*real.T, color=GREEN, lw=0.9, marker="o", ms=2.0, mfc="white", mec=GREEN, mew=0.55, zorder=4)
            ax.plot(*tracks[k].T, color=BLUE, lw=1.0, marker="o", ms=2.0, mew=0, zorder=5)
            ax.plot(*past[-1], "o", ms=4.0, mfc=INK, mec="white", mew=0.6, zorder=7)
            ade, s = error.mean(), spread(tracks) if len(tracks) > 1 else 0.0
            es = ade - s / 2                                                 # eq:energy_score, ungerundet
            if len(tracks) > 1:
                words = rf"$\mathrm{{ES}}_i={german(es, 2)}$\quad$S_i={german(s, 2)}$"
            else:
                words = rf"$\overline{{\mathrm{{ADE}}}}_i={german(ade, 2)}$"
            sheet.words(x, y - 5.5, title)
            sheet.words(x, y - 1.4, words, fontsize=8)
            print(f"{model:24s} Welten {len(tracks):2d}, gezeigt Nr. {k + 1:2d}, ADE_i {ade:.6f}, S_i {s:.6f}, ES_i {es:.6f}")
    key = sheet.fig.add_axes([0, 0, 1, 1], zorder=-1)
    key.set(xlim=(0, WIDE), ylim=(sheet.height, 0))
    key.axis("off")
    x, y = LEFT, sheet.height - 2.0
    for step, words, style in ((36, "bisherige Bahn", dict(color=INK, lw=1.2, marker="o", ms=1.8, mew=0)), (44, "beobachtete Zukunft", dict(color=GREEN, lw=0.9, marker="o", ms=2.0, mfc="white", mec=GREEN, mew=0.55)),
                               (31, "Vorhersage", dict(color=BLUE, lw=1.0, marker="o", ms=2.0, mew=0)), (0, "übrige Welten", dict(color=BLUE, lw=0.45, alpha=0.7))):
        key.plot([x, x + 6], [y, y], **style)
        sheet.words(x + 7.8, y + 1.05, words)
        x += step
    (HERE.parent / "Graphics").mkdir(exist_ok=True)
    sheet.fig.savefig(HERE.parent / "Graphics/k4_bahnen_modelle_130.pdf", backend="pgf")
    print("k4_bahnen_modelle_130", WIDE, "x", sheet.height, "mm")


if __name__ == "__main__":
    main()
