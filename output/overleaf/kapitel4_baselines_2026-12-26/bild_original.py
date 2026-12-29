"""Einflussanteile für Zielperson 130 bei MoFlow-Original neben unserem MoFlow, gezeichnet mit dem unveränderten Skript zu Abb. 4.1.

    .venv/bin/python -B -W ignore output/overleaf/kapitel4_baselines_2026-12-26/bild_original.py [student] [teacher]

Aus ../kapitel4_grafiken/Claude_Auswahl/beide_anteile.py läuft alles bis auf die Schleife am Ende. Neu sind nur die zwei Modelle, ihr Ordner und die Lage
einiger Nummern. Ausschnitt, Linienbreite und Höhe der Balken je Prozent bleiben gleich, die Bilder sind also mit denen in 4.2.3 und im Anhang vergleichbar.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "kapitel4_grafiken/Claude_Auswahl"
sys.path.insert(0, str(SOURCE))
import person_laden  # noqa: E402

ROSES = HERE.parents[2] / "outputs/moflow_baseline/nachbarrose_t1_punkt/teile"
person_laden.FOLDER.update({name: ROSES / name for name in ("original_teacher", "original_student")})
code = (SOURCE / "beide_anteile.py").read_text(encoding="utf-8")
end = "\nfor chosen in sys.argv[1:] or PICTURES:"
assert code.count(end) == 1
space = {"__name__": "beide_anteile", "__file__": str(SOURCE / "beide_anteile.py")}
exec(compile(code.split(end)[0], space["__file__"], "exec"), space)
space["NAMES"].update({"original_teacher": ("MoFlow-Original, Teacher", "Attention"), "original_student": ("MoFlow-Original, Student", "Attention")})
space["PICTURES"].update({"k4_anteile_original_student": (("original_student", "student"), 50, "left"),
                          "k4_anteile_original_teacher": (("original_teacher", "teacher_d1_s42"), 50, "left")})
space["PLACE"].update({115: (0.6, 2.8), 150: (0.4, 2.8), 168: (3.6, 1.4), 172: (3.6, 1.2), 194: (3.4, 1.6)})  # Versatz weiterer Nummern in mm
(HERE / "Graphics").mkdir(exist_ok=True)
space["HERE"] = HERE / "Graphics"
if __name__ == "__main__":
    for phase in sys.argv[1:] or ("student", "teacher"):
        space["draw"](f"k4_anteile_original_{phase}")
