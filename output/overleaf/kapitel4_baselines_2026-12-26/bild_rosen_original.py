"""Nachbarrosen von MoFlow-Original für Zielperson 52, gezeichnet mit dem unveränderten Skript zu den Anhangbildern der übrigen Modelle.

    .venv/bin/python -B -W ignore output/overleaf/kapitel4_baselines_2026-12-26/bild_rosen_original.py

Aus ../kapitel4_grafiken/Claude_Auswahl/rosen_modelle.py läuft alles bis auf die Schleife am Ende. Vergrößerung und Rand der Rose sind dieselben wie bei
unserem MoFlow (k4_rosen_modelle_2), die Kurven sind also direkt vergleichbar.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "kapitel4_grafiken/Claude_Auswahl/rosen_modelle.py"
ROSES = HERE.parents[2] / "outputs/moflow_baseline/nachbarrose_t1_punkt/teile"
code, end = SOURCE.read_text(encoding="utf-8"), "\nfor chosen in sys.argv[1:] or PICTURES:"
assert code.count(end) == 1
space = {"__name__": "rosen_modelle", "__file__": str(SOURCE)}
exec(compile(code.split(end)[0], str(SOURCE), "exec"), space)
same = space["MODELS"]["student"][1:]
assert same == space["MODELS"]["teacher_d1_s42"][1:]
for key, title in (("original_teacher", "MoFlow-Original, Teacher"), ("original_student", "MoFlow-Original, Student")):
    space["FOLDER"][key] = ROSES / key
    space["MODELS"][key] = (title, *same)
space["PICTURES"]["k4_rosen_original"] = ("original_teacher", "original_student")
space["FIXED"].update({})                                                         # Mitte der Beschriftung in m, wo die Suche keinen guten Platz findet
space["HERE"] = HERE / "Graphics"
if __name__ == "__main__":
    if "zahlen" in sys.argv:                                                      # nur die Zahlen für den Text, ohne Bild
        for key in ("original_teacher", "original_student", "teacher_d1_s42", "student"):
            scene = space["load"](key)
            print(key, [(i, round(scene["leute"][i]["anteil"], 1), round(float(scene["leute"][i]["rose"][scene["leute"][i]["gueltig"]].mean()), 2)) for i in scene["rang"][:5]], "| 54:",
                  round(scene["leute"][54]["anteil"], 1), "%", round(float(scene["leute"][54]["rose"][scene["leute"][54]["gueltig"]].mean()), 2), "mm, Rang", scene["rang"].index(54) + 1)
    else:
        space["draw"]("k4_rosen_original")
