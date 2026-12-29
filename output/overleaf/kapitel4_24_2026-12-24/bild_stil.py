"""Druckstil und Hilfen für die beiden Bilder in 4.2.4 (24.12.2026). Maße auf dem Papier in mm, Farben wie in den alten Auswertungsbildern."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUNS = ROOT / "outputs/abschluss_20261115"
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from model_comparison.rose_scene_draw import STIL  # noqa: E402

BLUE, ORANGE, GREEN, INK, NOTE, GRID = STIL.blau, STIL.orange, STIL.gruen, STIL.tinte, STIL.gedaempft, STIL.gitter
TRACK, WALL, OUTSIDE = STIL.andere, STIL.wand, STIL.aussen
WIDE = 157.5
plt.rcParams.update({
    "pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "text.usetex": True, "font.family": "serif", "font.size": 9,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.4, "ytick.major.size": 2.4,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.minor.size": 1.4, "ytick.minor.size": 1.4,
    "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}\usepackage{lmodern,amsmath,amssymb,bm}"})


def german(value, digits=1):
    return f"{value:.{digits}f}".replace(".", "{,}")


class Page:
    """Blatt mit Koordinaten in mm, Ursprung links oben."""

    def __init__(self, height):
        self.height = height
        self.fig = plt.figure(figsize=(WIDE / 25.4, height / 25.4))
        self.sheet = self.fig.add_axes([0, 0, 1, 1], zorder=5)
        self.sheet.set(xlim=(0, WIDE), ylim=(height, 0))
        self.sheet.axis("off")

    def field(self, x, y, wide, high):
        return self.fig.add_axes([x / WIDE, 1 - (y + high) / self.height, wide / WIDE, high / self.height])

    def text(self, x, y, words, **kw):
        """y ist die Grundlinie der Schrift."""
        return self.sheet.text(x, y, words, **{"va": "baseline", "ha": "left", "color": INK, "zorder": 9, "fontsize": 9, **kw})

    def save(self, name):
        self.fig.savefig(HERE / "Graphics" / f"{name}.pdf", backend="pgf")
        print(f"{name}: {WIDE} x {self.height:.1f} mm")
