"""Tabelle für den Anhang: Wie stark und auf wen reagieren die Baselines und unsere MoFlow-Fassungen?

    .venv/bin/python -B output/overleaf/kapitel4_baselines_2026-12-26/nachbar_tabelle.py

Alle Zahlen aus outputs/moflow_baseline/nachbarrose_t1_punkt/ergebnis.json (Validierungssatz, 609 Zielpersonen, Verschiebung 10 cm).
Solange der Rosenlauf von MoFlow-Original fehlt, steht dort ein Hinweis, danach füllen sich die Zeilen von selbst.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
data = json.loads((HERE.parents[2] / "outputs/moflow_baseline/nachbarrose_t1_punkt/ergebnis.json").read_text(encoding="utf-8"))
num = lambda x, d: f"{x:.{d}f}".replace(".", "{,}")  # noqa: E731
REACTION = ("staerkster_mm", "nah_mm", "fern_mm")
AREAS = ("180", "90", "2m")
ROWS = (("Open-Loop, ganze Szene", (("MoFlow-Original, Teacher", "original_teacher"), ("MoFlow-Teacher", "teacher_d1_s42"),
                                    ("MoFlow-Original, Student", "original_student"), ("MoFlow-Student", "student"))),
        ("Closed-Loop, eine Welt", (("Solo-MoFlow", None), ("1.~Nachbarn", "egomf_student"), ("2.~Feinabstimmung", "egomf_w6b_a"), ("3.~Ego-MoFlow", "egomf_w6b_a_orakel"))))


def row(label: str, key: str | None) -> str:
    if key is None:  # das Netz bekommt keine Nachbarn, siehe moflow_baseline/check_explain.py solo
        return rf"    \quad {label} & $0$ & & $0$ & & $0$ & & -- & -- & -- \\"
    if key not in data["modelle"]:
        return rf"    \quad {label} & \multicolumn{{9}}{{l}}{{\emph{{folgt nach dem Rosenlauf}}}} \\"
    m = data["modelle"][key]
    cells = [rf"${num(m[k]['wert'], 1)}$ & {{\footnotesize$[{num(m[k]['bereich'][0], 1)};\,{num(m[k]['bereich'][1], 1)}]$}}" for k in REACTION]
    return rf"    \quad {label} & " + " & ".join(cells + [f"${num(m[f'B_D_{a}']['wert'], 1)}$" for a in AREAS]) + r" \\"


body = "\n    \\addlinespace\n".join(f"    \\multicolumn{{10}}{{@{{}}l}}{{{title}}} \\\\\n" + "\n".join(row(*r) for r in rows) for title, rows in ROWS)
share = " & ".join(f"${num(data['nachbaranteil'][a], 1)}$" for a in AREAS)
paired = f"{data['nachbarn_paare']:,}".replace(",", r"\,")
table = rf"""% Erzeugt mit nachbar_tabelle.py, nicht von Hand ändern.
\begin{{table}}[htb]
  \centering
  \caption[Reaktion auf die Nachbarn: Baselines und MoFlow-Modelle]{{Reaktion auf die Nachbarn bei den Baselines und unseren MoFlow-Modellen (Validierungssatz, ${data["zielpersonen"]}$ Zielpersonen, ${paired}$ Paare).
  Links steht, um wie viel sich der nächste Ort der Zielperson ändert, wenn ein Nachbar $10\,\mathrm{{cm}}$ woanders steht, einmal für den einflussreichsten Nachbarn und einmal summiert über alle Nachbarn bis und ab $2\,\mathrm m$ Abstand, mit $95$-\%-Bereich.
  Rechts steht der Einflussanteil je Bereich wie in \Cref{{tab:sichtfeld}}.
  Solo-MoFlow bekommt die Nachbarn nicht als Eingabe.}}
  \label{{tab:baseline_nachbarn}}
  \footnotesize
  \setlength{{\tabcolsep}}{{3pt}}
  \begin{{tabular}}{{@{{}}lr@{{\hspace{{3pt}}}}lr@{{\hspace{{3pt}}}}lr@{{\hspace{{3pt}}}}lrrr@{{}}}}
    \toprule
    & \multicolumn{{6}}{{c}}{{Änderung des nächsten Orts in mm}} & \multicolumn{{3}}{{c@{{}}}}{{Einflussanteil in \%}} \\
    \cmidrule(lr){{2-7}}\cmidrule(l){{8-10}}
    & \multicolumn{{2}}{{c}}{{einflussreichster}} & \multicolumn{{2}}{{c}}{{alle bis}} & \multicolumn{{2}}{{c}}{{alle ab}} & Sicht- & $90^\circ$- & Um- \\
    & \multicolumn{{2}}{{c}}{{Nachbar}} & \multicolumn{{2}}{{c}}{{$2\,\mathrm m$}} & \multicolumn{{2}}{{c}}{{$2\,\mathrm m$}} & feld & Sektor & kreis \\
    \midrule
{body}
    \midrule
    Nachbarn & & & & & & & {share} \\
    \bottomrule
  \end{{tabular}}
\end{{table}}
"""
(HERE / "nachbaranalyse_val.tex").write_text(table, encoding="utf-8")
missing = [key for _, rows in ROWS for _, key in rows if key and key not in data["modelle"]]
print("nachbaranalyse_val.tex geschrieben" + (f", es fehlen noch: {', '.join(missing)}" if missing else ", vollständig"))
