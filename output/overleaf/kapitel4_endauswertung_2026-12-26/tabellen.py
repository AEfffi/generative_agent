"""Tabellen zum Ende von Kapitel 3 (3.4.2 und 3.4.3) für 4.2.4, 4.2.5 und den Anhang (26.12.2026, Claude).

Setzt nur gespeicherte Werte, kein Modelllauf: werte_425.json (Bereiche) und ergebnis.json (Vergleich der Einflussmaße), beides Validierungssatz,
10 cm, erster vorhergesagter Schritt, 609 Zielpersonen. Geprüft wird jede Zelle mit pruefe_tabellen.py direkt aus den Rohdaten.

    .venv/bin/python -B output/overleaf/kapitel4_endauswertung_2026-12-26/tabellen.py
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
area = json.loads((ROOT / "output/overleaf/kapitel4_25_2026-12-25/werte_425.json").read_text())
match = json.loads((ROOT / "outputs/abschluss_20261115/attention_gegen_verschiebung_20261224/ergebnis.json").read_text())["modelle"]
MODELS = {"gru": "Social-GRU", "agent_s42": "Agenten-Policy", "spdiff": "SPDiff", "teacher_d1_s42": "MoFlow-Teacher", "student": "MoFlow-Student",
          "egomf_w6b_a_orakel": "Ego-MoFlow"}
AREAS = {"180": "Sichtfeld", "90": r"$90^\circ$-Sektor", "2m": "Umkreis"}
D, G, W = r"$\mathrm D$", r"$\mathrm G$", r"$\mathrm P/\mathrm A$"
num = lambda v, d=1: "$" + f"{v:.{d}f}".replace(".", "{,}") + "$"  # noqa: E731
row = lambda name, cells: f"    {name} & " + " & ".join(cells) + r" \\"  # noqa: E731

quotient = [row(label, [num(e[q]["bereiche"][a]["vielfaches"]["wert"], 2) if q in e else "--" for a in AREAS for q in ("D", "G", "Gew")])
            for label, e in ((label, area["modelle"][m]) for m, label in MODELS.items())]
share = [area["nachbarn"][a]["mittel_prozent"] for a in AREAS]
wide = lambda cells: " & ".join(rf"\multicolumn{{3}}{{c{'@{}' if n == 2 else ''}}}{{{c}}}" for n, c in enumerate(cells))  # noqa: E731
first = row(r"\quad Umkreis", [num(area["modelle"][m]["D"]["bereiche"]["2m"]["erster_prozent"]) for m in MODELS] + [num(share[2])])

compare = []
for title, key, names in (("Maßstab Punktverschiebung", "gegen_verschiebung", (None, "Gradient", "Attention")),
                          ("Maßstab Entfernen", "gegen_weglassen", ("Verschiebung", "Gradient", "Attention"))):
    compare.append((r"    \addlinespace" + "\n" if compare else "") + rf"    \multicolumn{{8}}{{@{{}}l}}{{{title}}} \\")
    for m, label in MODELS.items():
        e = match[m][key]
        cells = [num(100 * e[n][f][0]) if n in e else "--" for f in ("rang_eins", "deckung_mittel") for n in names]
        compare.append(row(r"\quad " + label, cells + [num(100 * e["gleich verteilt"]["deckung_mittel"][0])]))
chance = num(100 * match["gru"]["gegen_verschiebung"]["gleich verteilt"]["rang_eins"][0])
nl = "\n"
q = lambda m, name, a: num(area["modelle"][m][name]["bereiche"][a]["vielfaches"]["wert"], 2)  # noqa: E731
span = lambda m, name, a: "[{:.2f}; {:.2f}]".format(*area["modelle"][m][name]["bereiche"][a]["vielfaches"]["bereich"]).replace(".", ",")  # noqa: E731
gap = max(abs(area["modelle"][m][name]["bereiche"][a]["vielfaches"]["wert"] - area["modelle"][m]["D"]["bereiche"][a]["vielfaches"]["wert"])
          for a in AREAS for m, name in [(m, "G") for m in list(MODELS)[:5]] + [("gru", "Gew"), ("agent_s42", "Gew")])
GRU, POLICY, TEACHER, STUDENT, EGO = "gru", "agent_s42", "teacher_d1_s42", "student", "egomf_w6b_a_orakel"

text = rf"""% Tabellen zum Ende von Kapitel 3 (26.12.2026). Erzeugt mit tabellen.py, jede Zelle mit pruefe_tabellen.py aus den Rohdaten nachgerechnet.

% ---------- 1. Für 4.2.5: Vorschlag, der den letzten Absatz „Vergleich mit den übrigen Einflussmaßen“ ersetzt, mit dem Quotienten aus 3.4.3 für alle Maße
\paragraph{{Vergleich mit den übrigen Einflussmaßen.}}
\Cref{{tab:quotient_einflussmasse}} zeigt den Quotienten aus \Cref{{sec:sichtfeld}} für alle Einflussmaße.
Er ist im Sichtfeld auf {num(100 / share[0], 2)} begrenzt, da dort bereits {num(share[0], 0)[:-1]}\,\%$ der Nachbarn stehen, und Social-GRU und Agenten-Policy liegen mit {q(GRU, "D", "180")} und {q(POLICY, "D", "180")} nahe an dieser Grenze.
Gradient und Paargewichte ergeben für Social-GRU, Agenten-Policy, SPDiff und MoFlow fast dieselben Werte wie die Punktverschiebung.
Nach der Attention gewichtet MoFlow Nachbarn im Umkreis dagegen {q(TEACHER, "Gew", "2m")}-mal (Teacher) und {q(STUDENT, "Gew", "2m")}-mal (Student) so stark wie bei gleicher Verteilung, die Vorhersage reagiert aber nur {q(TEACHER, "D", "2m")}-mal so stark.
Im $90^\circ$-Sektor liegt der Quotient nach der Attention mit {q(TEACHER, "Gew", "90")} und {q(STUDENT, "Gew", "90")} sogar unter eins, nach der Punktverschiebung mit {q(TEACHER, "D", "90")} und {q(STUDENT, "D", "90")} darüber.
Bei Ego-MoFlow erfassen Gradient und Attention die Schrittwahl nicht (\Cref{{sec:vergleich_einflussmasse}}) und ergeben für den Umkreis nur {q(EGO, "G", "2m")} statt {q(EGO, "D", "2m")}.
% Beleg: 95-%-Bereiche: Attention Umkreis {span(TEACHER, "Gew", "2m")} und {span(STUDENT, "Gew", "2m")}, Punktverschiebung {span(TEACHER, "D", "2m")} und {span(STUDENT, "D", "2m")}.
% Beleg: 90°-Sektor Attention {span(TEACHER, "Gew", "90")} und {span(STUDENT, "Gew", "90")}, Punktverschiebung {span(TEACHER, "D", "90")} und {span(STUDENT, "D", "90")}. Ego-MoFlow Umkreis Gradient {span(EGO, "G", "2m")}, Punktverschiebung {span(EGO, "D", "2m")}.
% Beleg: größter Unterschied der Quotienten zwischen Punktverschiebung und Gradient oder Paargewicht über alle drei Bereiche (ohne Ego-MoFlow und Attention): {f"{gap:.2f}".replace(".", ",")}.

\begin{{table}}[htb]
  \centering
  \caption[Quotient je Einflussmaß]{{Quotient $\overline B{{}}^{{\bullet}}/\overline B{{}}^{{0}}$ je Bereich nach Punktverschiebung ($\mathrm D$), Eingabegradient ($\mathrm G$) und Paargewicht oder Attention ($\mathrm P/\mathrm A$) für die $609$ Zielpersonen (Validierungssatz).
  Bei $1$ entspricht der Einfluss dem Nachbaranteil $\overline B{{}}^{{0}}$, größer als $1/\overline B{{}}^{{0}}$ kann der Quotient nicht werden.}}
  \label{{tab:quotient_einflussmasse}}
  \small
  \setlength{{\tabcolsep}}{{5pt}}
  \begin{{tabular}}{{@{{}}lrrr@{{\hspace{{15pt}}}}rrr@{{\hspace{{15pt}}}}rrr@{{}}}}
    \toprule
    & {wide(AREAS.values())} \\
    \cmidrule(lr){{2-4}}\cmidrule(lr){{5-7}}\cmidrule(l){{8-10}}
    & {" & ".join([D, G, W] * 3)} \\
    \midrule
{nl.join(quotient)}
    \midrule
    Nachbaranteil $\overline B{{}}^{{0}}$ & {wide([num(v) + r"$\,\%$" for v in share])} \\
    Obergrenze $1/\overline B{{}}^{{0}}$ & {wide([num(100 / v, 2) for v in share])} \\
    \bottomrule
  \end{{tabular}}
\end{{table}}

% ---------- 2. Fehlende Zeile für die Tabelle in 4.2.5 (tab:sichtfeld), ganz unten hinter dem 90°-Sektor
%{first}

% ---------- 3. Für den Anhang: alle Einzelwerte zum Vergleich der Einflussmaße aus 3.4.2 (das Bild dazu steht in 4.2.4)
\begin{{table}}[htb]
  \centering
  \caption[Einzelwerte zum Vergleich der Einflussmaße]{{Übereinstimmung von Punktverschiebung ($\mathrm D$), Eingabegradient ($\mathrm G$) und Paargewicht oder Attention ($\mathrm P/\mathrm A$) mit den beiden Maßstäben in \% ($609$ Zielpersonen, Validierungssatz).
  Eine zufällige Wahl trifft den einflussreichsten Nachbarn für {chance}$\,\%$ der Zielpersonen.}}
  \label{{tab:einflussmasse_einzelwerte}}
  \small
  \begin{{tabular}}{{@{{}}l*{{3}}{{w{{r}}{{13mm}}}}@{{\hspace{{15pt}}}}*{{3}}{{w{{r}}{{9.5mm}}}}@{{\hspace{{17pt}}}}w{{r}}{{20mm}}@{{}}}}
    \toprule
    & \multicolumn{{3}}{{c}}{{gleicher einflussreichster Nachbar}} & \multicolumn{{4}}{{c@{{}}}}{{mittlere Deckung}} \\
    \cmidrule(lr){{2-4}}\cmidrule(l){{5-8}}
    & {" & ".join([D, G, W] * 2)} & gleich verteilt \\
    \midrule
{nl.join(compare)}
    \bottomrule
  \end{{tabular}}
\end{{table}}
"""
text = text.replace("$$", "")                       # „$69{,}1$$\,\%$“ zu „$69{,}1\,\%$“
(HERE / "tabellen.tex").write_text(text)
# Kopierfassung ohne Belege, die einzelne Zeile dort nicht auskommentiert (tabellen.tex bleibt so direkt übersetzbar)
parts = re.split(r"% -{10} ", text)[1:]
(HERE / "tabellen_zum_kopieren.txt").write_text("\n".join("% " + re.sub(r"\n% Beleg.*", "", p.strip()).replace("\n%    ", "\n    ") + "\n" for p in parts))
print(text)
