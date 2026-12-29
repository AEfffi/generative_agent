"""Tabellen für 4.2.1, 4.2.2 und den Anhang, direkt aus den Ergebnisdateien erzeugt (26.12.2026).

    .venv/bin/python output/overleaf/kapitel4_21_22_2026-12-26/tabellen.py

Quellen: endtabelle_test/endtabelle.json, endtabelle/endtabelle.json (beide unter outputs/abschluss_20261115) und
berechnet.json aus berechnen.py. Keine Zahl ist von Hand eingetragen. Nachgerechnet wird mit pruefe_tabellen.py."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2] / "outputs/abschluss_20261115"
DATA = {split: json.loads((BASE / folder / "endtabelle.json").read_text(encoding="utf-8"))
        for split, folder in (("test", "endtabelle_test"), ("val", "endtabelle"))}
EXTRA = json.loads((HERE / "berechnet.json").read_text(encoding="utf-8"))
SET = {"test": "Testsatz", "val": "Validierungssatz"}
ENTRY = {"bot-300-075-075": "0,75", "bot-360-120-120v2": "1,20", "bot-360-160-160": "1,60",
         "bot-300-065-065": "0,65", "bot-360-120-120": "1,20"}  # Eingangsbreite aus Tabelle tab:aufteilung

GROUPS = (("Eine Welt ($K=1$)", (("cvm", "konstante Geschwindigkeit"), ("gru", "Social-GRU"), ("agent", "Agenten-Policy"),
                                 ("ego_voraus_k1", "Ego-MoFlow"))),
          ("$20$ Welten ($K=20$)", (("spdiff", "SPDiff"), ("teacher", "MoFlow-Teacher"), ("d2a", "MoFlow-Teacher D2a"),
                                    ("student", "MoFlow-Student"), ("ego_voraus_k20", "Ego-MoFlow"))))
RULE = ("ego_voraus_k1", "ego_voraus_k20")  # die Schrittwahl vermeidet Kontakt gezielt
STAGES = (("Eine Welt ($K=1$)", "k1"), ("$20$ Welten ($K=20$)", "k20"))
ADE, ES, RHO, RHO_DIR = (r"$\overline{\mathrm{ADE}}$", "Energy Score", r"$\tilde\rho$", r"$\tilde\rho^{\,\mathrm{dir}}$")
DAGGER = r"$^{\dagger}$"
HANGING = r"\rlap{$^{\dagger}$}"  # hinter einer Zahl, damit die Kommas untereinander bleiben
NOTE = (r"$^{\dagger}$\,Die Schrittwahl vermeidet Kontakte gezielt (\Cref{eq:ego_vorausschau_wahl}), "
        "der Kontaktanteil ist hier kein unabhängiges Prüfmaß.")


# Zahlen setzen ----------------------------------------------------------------------------------------------------

def number(value: float, digits: int, sign: bool = False) -> str:
    text = f"{value:{'+' if sign else ''}.{digits}f}"
    if float(text) == 0:
        text = text.lstrip("+-")
    return text.replace(".", "{,}")


def cell(value: float | None, digits: int, sign: bool = False) -> str:
    return "--" if value is None else f"${number(value, digits, sign)}$"


def bounds(entry: dict | None, digits: int, sign: bool = False) -> str:
    """95-%-Bereich in kleiner Schrift."""
    if entry is None:
        return ""
    low, high = (number(value, digits, sign) for value in entry["bereich"])
    return rf"{{\footnotesize$[{low};\,{high}]$}}"


def both(entry: dict | None, digits: int, sign: bool = False, mark: str = "") -> str:
    """Wert und Bereich in zwei Spalten."""
    if entry is None:
        return "-- &"
    return f"{cell(entry['wert'], digits, sign)}{mark} & {bounds(entry, digits, sign)}"


def table(caption: str, short: str, label: str, columns: str, body: list[str], gap: str = "5pt", size: str = r"\small") -> str:
    return "\n".join([r"\begin{table}[htb]", r"  \centering", rf"  \caption[{short}]{{{caption}}}", rf"  \label{{{label}}}",
                      f"  {size}", rf"  \setlength{{\tabcolsep}}{{{gap}}}", rf"  \begin{{tabular}}{{{columns}}}", r"    \toprule",
                      *(f"    {line}" for line in body), r"    \bottomrule", r"  \end{tabular}", r"\end{table}"])


def grouped(width: int, row) -> list[str]:
    lines = []
    for title, models in GROUPS:
        lines += [r"\addlinespace"] if lines else []
        lines.append(rf"\multicolumn{{{width}}}{{@{{}}l}}{{{title}}} \\")
        lines += [rf"\enspace {name} & {row(key)} \\" for key, name in models]
    return lines


# Tabellen ---------------------------------------------------------------------------------------------------------

def windows(split: str, what: str = "personen") -> str:
    return f"{DATA[split]['umfang'][what]:,}".replace(",", r"\,")


def accuracy(split: str, label: str) -> str:
    masses = DATA[split]["masse"]

    def row(key):
        entry = masses[key]
        single = " & ".join(cell(entry[m] and entry[m]["wert"], d) for m, d in
                            (("ade_k1", 3), ("fde_k1", 3), ("ade_k20", 3), ("fde_k20", 3), ("streuung", 3), ("streuung_ade", 2)))
        return f"{single} & {both(entry['es_k1'], 3)}"

    head = ["& " + ADE + r" & $\overline{\mathrm{FDE}}$ & minADE & minFDE & $S$ & $Q_S$ & "
            r"\multicolumn{2}{c@{}}{Energy Score} \\", r"\midrule"]
    caption = (rf"Vorhersagegenauigkeit und Streuung auf dem {SET[split]} (${windows(split)}$ Personenfenster). "
               r"Alle Werte außer der relativen Streuung $Q_S$ stehen in Metern, in Klammern steht der $95$-\%-Bereich. "
               r"Bei $K=1$ ist der Energy Score gleich dem ADE.")
    return table(caption, f"Genauigkeit und Streuung ({SET[split]})", label,
                 r"@{}lrrrrrrr@{\hspace{3pt}}l@{}", head + grouped(9, row), gap="3.7pt")


def behavior(split: str, label: str) -> str:
    masses = DATA[split]["masse"]

    def row(key):
        entry = masses[key]
        return " & ".join((both(entry["kontakt"], 1, mark=HANGING if key in RULE else ""), both(entry["wand"], 2),
                           cell(entry["tempo_rel"]["wert"], 2), both(entry["tempo_direkt"], 2)))

    real = masses["echt"]
    assert real["wand"]["wert"] == 0 and real["tempo_direkt"] is None  # der direkte Vergleich mit sich selbst ist 1
    head = [r"& \multicolumn{2}{c}{Kontaktanteil} & \multicolumn{2}{c}{Wandanteil} & \multicolumn{3}{c@{}}{relatives Gehtempo} \\",
            r"& \multicolumn{2}{c}{in \%} & \multicolumn{2}{c}{in \%} & " + RHO + r" & \multicolumn{2}{c@{}}{" + RHO_DIR + r"} \\", r"\midrule",
            f"beobachtete Bahnen & {both(real['kontakt'], 1)} & $0$ & & {cell(real['tempo_rel']['wert'], 2)} & $1$ & \\\\", r"\addlinespace"]
    caption = (rf"Verhalten auf dem {SET[split]} (${windows(split)}$ Personenfenster, beim Gehtempo ${windows(split, 'mit_tempo')}$), "
               r"in Klammern steht der $95$-\%-Bereich. " + NOTE)
    return table(caption, f"Verhalten ({SET[split]})", label,
                 "@{}l" + r"r@{\hspace{5pt}}l" * 2 + r"rr@{\hspace{3pt}}l@{}", head + grouped(8, row), gap="6pt")


def loop(label: str) -> str:
    """Maße in den Zeilen, damit alle vier in die Breite passen."""
    models, body = EXTRA["closed_loop"], []
    for measure, digits, name in (("ade_k1", 3, ADE + " in m"), ("kontakt", 1, r"Kontaktanteil in \%"), ("wand", 2, r"Wandanteil in \%"),
                                  ("tempo_direkt", 2, RHO_DIR)):
        entries = [entry["masse"][measure] for entry in models.values()]
        body += [r"\addlinespace"] if body else []
        body.append(f"{name} & " + " & ".join(f"{cell(e['offen']['wert'], digits)} & {cell(e['closed']['wert'], digits)}" for e in entries) + r" \\")
        body.append(r"\quad Differenz & " + " & ".join(
            rf"\multicolumn{{2}}{{c}}{{{cell(e['unterschied']['wert'], digits, True)} {bounds(e['unterschied'], digits)}}}" for e in entries) + r" \\")
    sizes = {entry["personen"] for entry in models.values()}
    assert len(sizes) == 1 and list(models) == ["teacher_d1_s42", "teacher_d1_s43", "student"]
    head = [r"& \multicolumn{2}{c}{MoFlow-Teacher ($42$)} & \multicolumn{2}{c}{MoFlow-Teacher ($43$)} & \multicolumn{2}{c@{}}{MoFlow-Student} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}", "& Open & Closed" * 3 + r" \\", r"\midrule"]
    count = f"{sizes.pop():,}".replace(",", r"\,")
    caption = (rf"MoFlow im Open-Loop und im Closed-Loop auf jeder dritten Szene des Validierungssatzes (${count}$ Personenfenster). "
               r"Beim Teacher steht in Klammern der Startwert des Trainingslaufs, bei den Differenzen (Closed-Loop $-$ Open-Loop) der $95$-\%-Bereich.")
    return table(caption, "MoFlow im Open-Loop und im Closed-Loop", label, "@{}l*{6}{w{r}{16mm}}@{}", head + body)


def stages(split: str, label: str) -> str:
    masses, body = DATA[split]["masse"], []
    for title, worlds in STAGES:
        body += [r"\addlinespace"] if body else []
        body.append(rf"\multicolumn{{10}}{{@{{}}l}}{{{title}}} \\")
        for key, tuned, ahead in (("ego_alt", "ohne", "ohne"), ("ego_a", "mit", "ohne"), ("ego_voraus", "mit", "mit")):
            entry = masses[f"{key}_{worlds}"]
            body.append(rf"\quad {tuned} & {ahead} & " + " & ".join((
                both(entry["ade_k1"], 3), both(entry["es_k1"], 3),
                both(entry["kontakt"], 1, mark=HANGING if key == "ego_voraus" else ""), both(entry["wand"], 2))) + r" \\")
    head = [r"\multicolumn{2}{@{}l}{Ego-MoFlow} & \multicolumn{2}{c}{" + ADE + r"} & \multicolumn{2}{c}{Energy Score} & "
            r"\multicolumn{2}{c}{Kontaktanteil} & \multicolumn{2}{c@{}}{Wandanteil} \\",
            r"CAT-K & Vorausschau & \multicolumn{2}{c}{in m} & \multicolumn{2}{c}{in m} & \multicolumn{2}{c}{in \%} & "
            r"\multicolumn{2}{c@{}}{in \%} \\", r"\midrule"]
    caption = (rf"Ego-MoFlow mit und ohne Feinabstimmung nach CAT-K und Vorausschau auf dem {SET[split]}, in Klammern steht der "
               r"$95$-\%-Bereich. "
               rf"$^{{\dagger}}$\,Wie in \Cref{{{'tab:verhalten' if split == 'test' else 'tab:verhalten_val'}}}.")
    return table(caption, f"Bausteine von Ego-MoFlow ({SET[split]})", label, "@{}ll" + r"r@{\hspace{3pt}}l" * 2 + r"r@{\hspace{5pt}}lr@{\hspace{3pt}}l@{}",
                 head + body, gap="3.2pt")


# Festgelegte Modellvergleiche --------------------------------------------------------------------------------------

NAMES = {"gru": "Social-GRU", "agent": "Agenten-Policy", "spdiff": "SPDiff", "teacher": "MoFlow-Teacher", "student": "MoFlow-Student",
         "ego_voraus_k20": "Ego-MoFlow ($K=20$)", "ego_voraus_k1": "Ego-MoFlow ($K=1$)", "cvm": "konstante Geschwindigkeit"}
MEASURE = {"es_k1": (ES, 1), "ade_k1": (ADE, 1), "streuung": ("$S$", 1), "kontakt": ("Kontaktanteil", 1), "wand": ("Wandanteil", 2),
           "tempo_direkt": (RHO_DIR, 2)}
W20, W1 = " ($K=20$)", " ($K=1$)"
MAIN_BLOCKS = (  # Überschrift, (A, B, Maß, Beschriftung der Zeile)
    ("Energy Score, Differenz zu SPDiff",
     [(a, "spdiff", "es_k1", NAMES[a]) for a in ("gru", "agent", "teacher", "student", "ego_voraus_k20", "ego_voraus_k1")]),
    (ADE + ", Differenz zur Social-GRU", [(a, "gru", "ade_k1", NAMES[a]) for a in ("agent", "ego_voraus_k1")]),
    ("Kontaktanteil, Differenz zur Agenten-Policy",
     [(a, "agent", "kontakt", NAMES[a]) for a in ("gru", "spdiff", "teacher", "student")]),
    ("Wandanteil, Differenz zur Agenten-Policy",
     [(a, "agent", "wand", NAMES[a]) for a in ("gru", "spdiff", "teacher", "student", "ego_voraus_k20", "ego_voraus_k1")]),
    ("Ego-MoFlow mit $-$ ohne Feinabstimmung nach CAT-K, jeweils ohne Vorausschau",
     [("ego_a_k20", "ego_alt_k20", m, MEASURE[m][0] + W20) for m in ("es_k1", "ade_k1", "kontakt", "wand")]
     + [("ego_a_k1", "ego_alt_k1", m, MEASURE[m][0] + W1) for m in ("ade_k1", "kontakt", "wand")]),
    ("Ego-MoFlow mit $-$ ohne Vorausschau, jeweils nach der Feinabstimmung",
     [("ego_voraus_k20", "ego_a_k20", m, MEASURE[m][0] + W20) for m in ("es_k1", "ade_k1", "streuung", "kontakt", "wand", "tempo_direkt")]
     + [("ego_voraus_k1", "ego_a_k1", m, MEASURE[m][0] + W1) for m in ("ade_k1", "kontakt", "wand", "tempo_direkt")]))
EXTRA_BLOCKS = (
    ("Energy Score, Differenz zur Social-GRU", [(a, "gru", "es_k1", NAMES[a]) for a in ("teacher", "ego_voraus_k20")]),
    ("SPDiff $-$ MoFlow-Teacher", [("spdiff", "teacher", m, MEASURE[m][0]) for m in ("kontakt", "wand")]),
    ("MoFlow-Student $-$ MoFlow-Teacher",
     [("student", "teacher", m, MEASURE[m][0]) for m in ("es_k1", "ade_k1", "streuung", "kontakt", "wand")]),
    ("MoFlow-Teacher D1 $-$ D2a", [("teacher", "d2a", m, MEASURE[m][0]) for m in ("es_k1", "ade_k1", "kontakt", "wand")]),
    ("Ego-MoFlow mit $20$ Welten $-$ Ego-MoFlow mit einer Welt", [("ego_voraus_k20", "ego_voraus_k1", "wand", MEASURE["wand"][0])]),
    ("Kontaktanteil, Differenz zur Agenten-Policy",
     [(a, "agent", "kontakt", NAMES[a]) for a in ("ego_voraus_k20", "ego_voraus_k1")]),
    ("Kontaktanteil, Differenz zu den beobachteten Bahnen",
     [(a, "echt", "kontakt", NAMES[a]) for a in ("agent", "ego_voraus_k1")]),
    ("Konstante Geschwindigkeit, Differenz zum Bezugsmodell des Maßes",
     [("cvm", "spdiff", "es_k1", MEASURE["es_k1"][0]), ("cvm", "gru", "ade_k1", MEASURE["ade_k1"][0]),
      ("cvm", "agent", "kontakt", MEASURE["kontakt"][0]), ("cvm", "agent", "wand", MEASURE["wand"][0])]))


def comparisons(blocks, role: str, caption: str, short: str, label: str) -> str:
    found = {split: {(e["a"], e["b"], e["mass"]): e for e in DATA[split]["vergleiche"] if e["rolle"] == role} for split in DATA}
    if role == "haupt":
        for split in DATA:
            found[split] |= {(e["a"], e["b"], e["mass"]): e for e in EXTRA["vorausschau"][split]}
    used, body = set(), []
    for title, rows in blocks:
        body += [r"\addlinespace"] if body else []
        body.append(rf"\multicolumn{{10}}{{@{{}}l}}{{\emph{{{title}}}}} \\")
        for first, second, measure, name in rows:
            digits, cells = MEASURE[measure][1], []
            mark = DAGGER if measure == "kontakt" and first in RULE else ""
            for split in ("test", "val"):
                entry = found[split][first, second, measure]
                cells += [both(entry, digits), *(cell(value, digits) for value in entry["aufnahmen"])]
            used.add((first, second, measure))
            body.append(rf"\enspace {name}{mark} & " + " & ".join(cells) + r" \\")
    left = set(found["test"]) - used
    # Nicht gezeigt: Gegenbegegnungen (kein Maß aus Kapitel 3) und der Energy Score bei K = 1, der dort gleich dem ADE ist
    assert left == ({("ego_voraus_k20", "ego_a_k20", "paar_kontakt"), ("ego_voraus_k1", "ego_a_k1", "paar_kontakt"),
                     ("ego_voraus_k1", "ego_a_k1", "es_k1")} if role == "haupt" else set()), left
    names = {split: [ENTRY[key].replace(",", "{,}") for key in DATA[split]["aufnahmen"]] for split in DATA}
    head = [r"& \multicolumn{5}{c}{Testsatz} & \multicolumn{4}{c@{}}{Validierungssatz} \\", r"\cmidrule(lr){2-6}\cmidrule(l){7-10}",
            "& " + " & ".join(rf"\multicolumn{{2}}{{c}}{{Differenz}} & " + " & ".join(f"${name}$" for name in names[split])
                              for split in ("test", "val")) + r" \\", r"\midrule"]
    return table(caption, short, label, r"@{}lr@{\hspace{2.5pt}}lrrr@{\hspace{6pt}}r@{\hspace{2.5pt}}lrr@{}", head + body, gap="1.6pt",
                 size=r"\footnotesize")


# Dateien ----------------------------------------------------------------------------------------------------------

READING = (r"Energy Score, ADE und Streuung stehen in Zentimetern, die Anteile in Prozentpunkten. In Klammern steht der gepaarte "
           r"$95$-\%-Bereich, daneben die Differenz je Aufnahme, benannt nach der Eingangsbreite in Metern (\Cref{tab:aufteilung}).")
MAIN_TEXT = (
    ("4.2.1, Testsatz", accuracy("test", "tab:endtabelle")),
    ("4.2.2, Testsatz", behavior("test", "tab:verhalten")),
    ("4.2.2, Bausteine von Ego-MoFlow, Testsatz", stages("test", "tab:ego_bausteine")),
    ("4.2.2, MoFlow im Closed-Loop, nur Validierungssatz", loop("tab:closed_loop")))
APPENDIX = (
    ("Validierungswerte zu 4.2.1", accuracy("val", "tab:endtabelle_val")),
    ("Validierungswerte zu 4.2.2", behavior("val", "tab:verhalten_val")),
    ("Validierungswerte zu den Bausteinen von Ego-MoFlow", stages("val", "tab:ego_bausteine_val")))
FIXED = (
    ("Hauptvergleiche", comparisons(MAIN_BLOCKS, "haupt", "Hauptvergleiche. " + READING + " " + NOTE,
                                    "Hauptvergleiche der Modelle", "tab:hauptvergleiche")),
    ("Ergänzende Vergleiche", comparisons(EXTRA_BLOCKS, "ergaenzend", "Ergänzende Vergleiche, Aufbau und $^{\\dagger}$ wie in \\Cref{tab:hauptvergleiche}.",
                                          "Ergänzende Vergleiche der Modelle", "tab:ergaenzende_vergleiche")))


def write(name: str, title: str, parts: list[str]) -> None:
    head = f"% {title} (26.12.2026). Erzeugt mit tabellen.py aus den Ergebnisdateien, nachgerechnet mit pruefe_tabellen.py."
    (HERE / f"{name}.tex").write_text(head + "\n\n" + "\n\n".join(parts) + "\n", encoding="utf-8")
    plain = "\n".join(line for part in parts for line in [*part.splitlines(), ""] if not line.lstrip().startswith("%"))
    (HERE / f"{name}_zum_kopieren.txt").write_text(plain.strip() + "\n", encoding="utf-8")


def commented(tables) -> list[str]:
    return [f"% ---------- {title}\n{body}" for title, body in tables]


if __name__ == "__main__":
    parts = commented(MAIN_TEXT)
    write("tabellen_haupttext", "Überschriften und Tabellen für 4.2.1 und 4.2.2, der Text dazu fehlt noch", [
        "\\subsection{Vorhersagegenauigkeit und Streuung}\n\\label{sec:vergleich_genauigkeit}", parts[0],
        "\\subsection{Bewegungsverhalten und Plausibilität}\n\\label{sec:vergleich_verhalten}", *parts[1:]])
    write("tabellen_anhang", "Anhang zu 4.2.1 und 4.2.2", [
        "\\section{Ergänzungen zu Genauigkeit und Verhalten}\n\\label{sec:anhang_modellvergleich}",
        "\\subsection{Werte auf dem Validierungssatz}\n\\label{sec:anhang_validierungswerte}\n"
        "Die folgenden Tabellen zeigen für den Validierungssatz dieselben Maße wie \\Cref{tab:endtabelle,tab:verhalten,tab:ego_bausteine} für den Testsatz.",
        *commented(APPENDIX),
        "\\subsection{Festgelegte Modellvergleiche}\n\\label{sec:anhang_modellvergleiche}\n"
        "Welche Modelle wir vergleichen, stand vor dem Testlauf fest (\\Cref{sec:pruefprotokoll}).\n"
        "\\Cref{tab:hauptvergleiche} zeigt die Vergleiche, auf die sich die Aussagen in den Abschnitten~\\ref{sec:vergleich_genauigkeit} "
        "und~\\ref{sec:vergleich_verhalten} stützen, \\Cref{tab:ergaenzende_vergleiche} alle weiteren.",
        *commented(FIXED)])
    print("geschrieben:", *sorted(path.name for path in HERE.glob("tabellen_*")))
