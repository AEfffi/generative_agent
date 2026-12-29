"""Tabelle „MoFlow-Varianten und Baselines“ (Abschnitt 4.2.3) aus den gespeicherten Ergebnissen, ohne Gewichte und Daten.

    .venv/bin/python scripts/tabelle_varianten.py          # Testsatz, wie in der Arbeit
    .venv/bin/python scripts/tabelle_varianten.py val      # Validierungssatz

Quellen: outputs/abschluss_20261115/endtabelle[_test]/endtabelle.json und outputs/moflow_baseline/auswertung_<split>/baselines.json.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
split = sys.argv[1] if len(sys.argv) > 1 else "test"
load = lambda path: json.loads((ROOT / "outputs" / path).read_text(encoding="utf-8"))["masse"]  # noqa: E731
masses = {**load(f"abschluss_20261115/{ {'test': 'endtabelle_test', 'val': 'endtabelle'}[split] }/endtabelle.json"),
          **load(f"moflow_baseline/auswertung_{split}/baselines.json")}
GROUPS = (
    ("MoFlow und MoFlow-Original (Open-Loop, $20$ Welten)", (
        ("original_teacher", "MoFlow-Original, Teacher"), ("teacher", r"\textbf{MoFlow-Teacher}"),
        ("original_student", "MoFlow-Original, Student"), ("student", r"\textbf{MoFlow-Student}"))),
    ("Von Solo-MoFlow zu Ego-MoFlow, $20$ Welten", (
        ("solo_student_offen", "Solo-MoFlow im Open-Loop"), ("solo_welten", "Solo-MoFlow im Closed-Loop"), ("ego_alt_k20", "+ Nachbarn"),
        ("ego_a_k20", "+ Feinabstimmung"), ("ego_voraus_k20", r"\textbf{Ego-MoFlow ($K=20$)}"))),
    ("Von Solo-MoFlow zu Ego-MoFlow, eine Welt", (
        ("solo_welt", "Solo-MoFlow im Closed-Loop"), ("ego_alt_k1", "+ Nachbarn"), ("ego_a_k1", "+ Feinabstimmung"),
        ("ego_voraus_k1", r"\textbf{Ego-MoFlow ($K=1$)}"))))
MEASURES = (("ade_k1", 3), ("ade_k20", 3), ("streuung_ade", 2), ("es_k1", 3), ("kontakt", 1), ("wand", 1))


def cell(key: str, measure: str, digits: int) -> str:
    entry = masses[key].get(measure)
    if measure == "streuung_ade" and masses[key].get("streuung"):  # bei den Baselines nicht gespeichert, Q_S = Streuung / ADE
        entry = {"wert": masses[key]["streuung"]["wert"] / masses[key]["ade_k1"]["wert"]}
    if entry is None or entry["wert"] is None:
        return "--"
    dagger = r"\rlap{$^{\dagger}$}" if measure == "kontakt" and "voraus" in key else ""
    return f"${entry['wert']:.{digits}f}$".replace(".", "{,}") + dagger


for number, (title, rows) in enumerate(GROUPS):
    if number:
        print(r"    \addlinespace")
    print(rf"    \multicolumn{{7}}{{@{{}}l}}{{{title}}} \\")
    for key, name in rows:
        print(rf"    \enspace {name} & " + " & ".join(cell(key, m, d) for m, d in MEASURES) + r" \\")
