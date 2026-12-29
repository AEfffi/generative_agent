"""Tabelle „Modelle untereinander“ aus outputs/abschluss_20261115/modelle_untereinander_20261225/ergebnis.json (609 Zielpersonen, Punktverschiebung 10 cm).

    .venv/bin/python -B output/overleaf/kapitel4_grafiken/Claude_Auswahl/tabelle_untereinander.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
data = json.loads((HERE.parents[3] / "outputs/abschluss_20261115/modelle_untereinander_20261225/ergebnis.json").read_text())
MODELS = ("Social-GRU", "Agenten-Policy", "SPDiff", "MoFlow-Teacher", "MoFlow-Student", "Ego-MoFlow")
HEADS = (("Social-", "GRU"), ("Agenten-", "Policy"), ("", "SPDiff"), ("MoFlow-", "Teacher"), ("MoFlow-", "Student"), ("Ego-", "MoFlow"))
cells = data["paare"]["Punktverschiebung"]


def value(a, b, name):
    return f"${(cells.get(f'{a} | {b}') or cells[f'{b} | {a}'])[name][0]:.0f}$"


lines = [r"% Aus tabelle_untereinander.py, Zahlen und 95-%-Bereiche in outputs/abschluss_20261115/modelle_untereinander_20261225/ergebnis.json.",
         r"\begin{table}[htb]", r"  \centering",
         r"  \caption[Modelle untereinander]{Übereinstimmung der Modelle untereinander nach der Punktverschiebung in \%, dieselben $609$ Zielpersonen (Validierungssatz).",
         r"  Oberhalb der Diagonale: Anteil der Zielpersonen mit demselben einflussreichsten Nachbarn, bei zufälliger Wahl $" + f"{data['zufall_gleicher_nachbar']:.0f}" + r"\,\%$.",
         r"  Unterhalb: mittlere Deckung der Einflussanteile.}", r"  \label{tab:modelle_untereinander}", r"  \small", r"  \begin{tabular}{@{}l*{6}{r}@{}}", r"    \toprule",
         "    & " + " & ".join(h[0] for h in HEADS) + r" \\", "    & " + " & ".join(h[1] for h in HEADS) + r" \\", r"    \midrule"]
for i, a in enumerate(MODELS):
    row = ["--" if i == j else value(a, b, "gleicher_nachbar" if j > i else "deckung") for j, b in enumerate(MODELS)]
    lines.append(f"    {a} & " + " & ".join(row) + r" \\")
lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
(HERE / "tab_modelle_untereinander.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
