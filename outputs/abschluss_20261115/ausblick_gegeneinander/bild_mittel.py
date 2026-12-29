"""Bild zum kurzen Test: Wie weit gehen die Personen anders als im Eigenlauf, wenn ein anderes Modell die Entgegenkommenden bewegt?

    nice -n 19 .venv/bin/python -W ignore outputs/abschluss_20261115/ausblick_gegeneinander/bild_mittel.py          # zwei Gegner je Modell
    … bild_mittel.py anhang   # für den Anhang der Arbeit: alle gerechneten Gegner, nach kapitel5_ego_moflow_2026-12-26/Graphics

Liest nur kurztest.npz, kurztest_moflow.npz und kurztest_spdiff.npz (kein Modell). Schreibt bild_mittel.pdf und .png, 157,5 mm breit.
"""
import sys

import bild  # setzt auch die Suchpfade
import fitz
import numpy as np
from bild import GRAY, HERE, INK, LABEL, WIDE, Sheet

RIVALS = {"gru": ("policy", "ego"), "policy": ("gru", "ego"), "ego_ohne": ("policy", "gru"), "moflow": ("policy", "gru"), "spdiff": ("policy", "gru"),
          "ego": ("policy", "gru")}  # Modell -> seine Gegner
FILES = ("kurztest.npz", "kurztest_moflow.npz", "kurztest_spdiff.npz")
NAMES = LABEL | {"ego_ohne": "Ego-MoFlow ohne Vorausschau", "ego": "Ego-MoFlow", "moflow": "MoFlow-Student", "spdiff": "SPDiff"}  # wie in Kapitel 4
NOISE, LEFT, TOP, HIGH = 5.0, 47.0, 4.0, 62.0  # cm; mm


def main(appendix: bool) -> None:
    data = [np.load(HERE / file) for file in FILES]
    first = data[0]
    if not all(np.array_equal(first[key], other[key]) for other in data for key in ("person", "szene")):
        raise ValueError("Die Dateien zählen verschiedene Personen")
    _, index = np.unique(first["szene"], return_inverse=True)
    delta = {tuple(key.split("|")[:2]): 100 * file[key] for file in data for key in file.files if key.endswith("|delta")}  # (Modell, Gegner)
    rivals = {name: [b for a, b in delta if a == name] for name in RIVALS} if appendix else RIVALS
    value = {name: np.mean([delta[name, other] for other in others], axis=0) for name, others in rivals.items()}
    value = dict(sorted(value.items(), key=lambda item: item[1].mean()))  # von wenig nach viel Änderung
    scene = {name: np.bincount(index, weights=v) / np.bincount(index) for name, v in value.items()}
    end = max(v.max() for v in scene.values()) + 1.5
    sheet = Sheet(TOP + HIGH + 18.0)
    ax = sheet.fig.add_axes([LEFT / WIDE, 1 - (TOP + HIGH) / sheet.height, (WIDE - LEFT - 1.0) / WIDE, HIGH / sheet.height])
    ax.set(xlim=(0, end), ylim=(len(value) - 0.45, -0.55))
    ax.set_yticks(range(len(value)), [NAMES[name] for name in value])
    ax.set_xticks(np.arange(0, end, 5), [f"${v:.0f}$" for v in np.arange(0, end, 5)])
    ax.tick_params(labelsize=9, colors=INK, pad=2)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.spines[["top", "right"]].set_visible(False)
    ax.axvline(NOISE, color=INK, lw=0.6, ls=(0, (3.2, 1.8)), zorder=1)
    for row, name in enumerate(value):
        ax.plot(scene[name], np.full(len(scene[name]), row), "o", ms=4.2, mfc=GRAY, mec="white", mew=0.5, alpha=0.75, zorder=3)
        mean = value[name].mean()
        ax.plot([mean, mean], [row - 0.24, row + 0.24], color=INK, lw=2.0, solid_capstyle="butt", zorder=4)
        ax.text(mean, row - 0.28, rf"${mean:.1f}$".replace(".", "{,}"), ha="center", va="bottom", color=INK, zorder=5,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8})
        print(f"{NAMES[name]:30s} Mittel {mean:.2f} cm, Szenen {scene[name].min():.2f} bis {scene[name].max():.2f} cm")
    ax.set_xlabel(r"mittlere Abweichung vom Eigenlauf in cm")
    ax.xaxis.set_label_coords(0.5, -5.8 / HIGH)
    y = sheet.height - 3.2
    key = sheet.fig.add_axes([0, 0, 1, 1], zorder=-1)
    key.set(xlim=(0, WIDE), ylim=(sheet.height, 0))
    key.axis("off")
    left = 22.0
    key.plot([left + 1.5], [y - 1.1], "o", ms=4.2, mfc=GRAY, mec="white", mew=0.5)
    sheet.words(left + 4.2, y, "eine Szene")
    key.plot([left + 27.0] * 2, [y - 2.6, y + 0.4], color=INK, lw=2.0, solid_capstyle="butt")
    sheet.words(left + 29.3, y, rf"Mittel über ${len(index)}$ Personenfenster")
    key.plot([left + 80.5] * 2, [y - 2.9, y + 0.7], color=INK, lw=0.6, ls=(0, (3.2, 1.8)))
    sheet.words(left + 82.7, y, r"vorab gewählte Grenze ($5\,\mathrm{cm}$)")
    target = HERE.parents[2] / "output/overleaf/kapitel5_ego_moflow_2026-12-26/Graphics/k5_zwei_modelle.pdf" if appendix else HERE / "bild_mittel.pdf"
    sheet.fig.savefig(target, backend="pgf")
    if not appendix:
        with fitz.open(target) as document:
            document[0].get_pixmap(dpi=230).save(target.with_suffix(".png"))
    print(target.name, f"{WIDE} x {sheet.height} mm")


if __name__ == "__main__":
    main(appendix=sys.argv[1:] == ["anhang"])
