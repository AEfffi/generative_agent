"""Tabelle: Wen nennt jedes der sechs Modelle für Zielperson 130 als einflussreichsten Nachbarn? Aus modelle_untereinander_20261225/ergebnis.json.

    .venv/bin/python -B output/overleaf/kapitel4_grafiken/Claude_Auswahl/tabelle_person_130.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
data = json.loads((HERE.parents[3] / "outputs/abschluss_20261115/modelle_untereinander_20261225/ergebnis.json").read_text())["person_130"]
cell = lambda v: "--" if v is None else rf"\textbf{{{v[0]}}} & ${v[1]:.0f}\,\%$"  # noqa: E731
lines = [r"% Aus tabelle_person_130.py. Alle 42 Nachbarn, Verschiebung 10 cm, erster Schritt, val-Szene 252.",
         r"\begin{table}[htb]", r"  \centering",
         r"  \caption[Einflussreichster Nachbar je Modell]{Einflussreichster Nachbar von Zielperson 130 und sein Einflussanteil nach den drei Maßen.}",
         r"  \label{tab:person_130}", r"  \small", r"  \begin{tabular}{@{}l*{3}{r@{\quad}r}@{}}", r"    \toprule",
         r"    & \multicolumn{2}{c}{Eingabegradient} & \multicolumn{2}{c}{Paargewicht/Attention} & \multicolumn{2}{c@{}}{Punktverschiebung} \\", r"    \midrule"]
for name, row in data.items():
    parts = [cell(row[k]) if row[k] else r"\multicolumn{2}{c}{--}" for k in ("Gradient", "Gewicht", "Punktverschiebung")]
    lines.append(f"    {name} & " + " & ".join(parts) + r" \\")
lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
(HERE / "tab_person_130.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
print("verschiedene Nachbarn nach der Punktverschiebung:", sorted({r["Punktverschiebung"][0] for r in data.values()}))
