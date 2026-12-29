"""Gemeinsames für die Vergleichsbilder in 4.2.4: Original-Module laden, Person 192 in deren Format bringen, Druckstil.

Die Bilder stammen aus outputs/abschluss_20261115/ (Chat „Gradient descent und Rosettenanalyse vergleichen“, 26.11. bis 10.12.):
  rosen_szene_257_punkt/attention_anteile.py       Karten mit Linien zum Nachbarn und Balken
  rosen_szene_257/pruefung_extrem/rosetten.py      drei Rosetten
Gerechnet wird mit den Funktionen der Originale. Neu sind nur Person, Szene, Modelle und die Druckfassung.
Zahlen aus dem großen Rosenlauf (nachbarrose_t1_punkt), kein Modelllauf. In Szene 258 sind dort 53 der 80 Personen verschoben,
für Zielperson 192 also 52 ihrer 79 Nachbarn.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SOURCE = ROOT / "outputs/abschluss_20261115"
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from model_comparison.rose_scene_draw import STIL, Frame  # noqa: E402

SCENE, TARGET, SHIFT = 258, 192, 0.1
MODELS = {"agent_s42": ("Agenten-Policy", "Paargewicht"), "student": ("MoFlow Student", "Attention")}
# Farben der alten Bilder, wie im Bild zu Kapitel 3 (k3_nachbarrose_*, Wunsch des Verfassers vom 24.12.: Achsen und Aussehen wie früher)
BLUE, ORANGE, GREEN, INK, NOTE, GRID = STIL.blau, STIL.orange, STIL.gruen, STIL.tinte, STIL.gedaempft, STIL.gitter
TRACK, WALL, OUTSIDE, NEAR = STIL.andere, STIL.wand, STIL.aussen, "#e9f1fa"
LATEX = {
    "pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "text.usetex": True, "font.family": "serif", "font.size": 9,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.4, "ytick.major.size": 2.4,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.minor.size": 1.4, "ytick.minor.size": 1.4,
    "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}\usepackage{lmodern,amsmath,amssymb}"}


def original(path):
    """Original-Skript als Modul, ohne es zu verändern."""
    spec = importlib.util.spec_from_file_location(Path(path).stem, SOURCE / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load(model):
    """Zielperson 192 aus dem großen Rosenlauf als ``Frame``, wie ihn die Original-Module erwarten."""
    run = np.load(SOURCE / f"nachbarrose_t1_punkt/teile/{model}/szene_{SCENE:04d}.npz")
    base = np.load(SOURCE / f"rosen_szene_257_punkt/teile/agent_s42/bild_{SCENE:04d}.npz")          # Nummern, Wände, Richtungen
    assert np.allclose(run["beobachtet"], base["beobachtet"], equal_nan=True) and (run["gueltig"] == base["gueltig"]).all()
    z = run["ziel_id"].tolist().index(TARGET)
    me, people = int(run["ziel"][z]), len(run["beobachtet"])
    keep = np.flatnonzero(run["sender"] != me)
    path = np.full((people, 12, 2), np.nan)
    path[me] = run["bahn"][z]
    return Frame(
        model=model, index=SCENE, meta={**json.loads(str(run["meta"])), "verschiebungsart": "punkt"}, ids=base["ids"], target=me,
        senders=run["sender"][keep], sender_ids=run["sender_id"][keep], distance=run["abstand_m"][z][keep], h6=np.ones(len(keep), bool),
        past=run["beobachtet"].astype(float), valid=run["gueltig"], prediction=path, truth=np.full((people, 12, 2), np.nan),
        truth_valid=np.zeros((people, 12), bool), push=run["schub"][z][keep].astype(float), removal=run["weg"][z][keep].astype(float),
        jacobian=run["jacobi"][z][:, keep, -1].astype(float)[None], weights=run["gewicht"][z][keep].T.astype(float),
        directions=base["richtungen"], shifts=base["verschiebungen_m"], walls=base["waende"], walls_valid=base["waende_gueltig"], kind="punkt")


def german(value, digits=0):
    return f"${value:.{digits}f}$".replace(".", "{,}")


def writer(ax):
    """Text in mm auf dem Papier. y ist die Mitte der Zeile, gesetzt wird auf die Grundlinie."""
    def text(x, y, words, **kw):
        kw = {"va": "baseline", "ha": "left", "color": INK, "zorder": 9, "fontsize": 9, **kw}
        return ax.text(x, y + 0.12 * kw["fontsize"], words, **kw)
    return text
