"""Satz der Abschlussberichte: Bilder in LaTeX-Schrift und ``ERGEBNIS.md`` als LaTeX/PDF.

    from model_comparison.report_tex import figure_style, build
    figure_style()                      # vor dem Zeichnen: Latin Modern, schlichte Achsen, Satzspiegelbreite
    build(folder / "ERGEBNIS.md")       # schreibt ERGEBNIS.tex daneben und, wenn lualatex da ist, ERGEBNIS.pdf

Die Markdown-Datei bleibt die Quelle; die LaTeX-Fassung wird bei jedem Bericht neu aus ihr erzeugt. Verstanden wird
nur das, was die Berichte benutzen: Überschriften (#, ##, ###), Absätze, Listen (auch geschachtelt und nummeriert),
Tabellen mit ``|``, Bilder mit einer folgenden Zeile ``_Abbildung: …_`` als Unterschrift, **fett**, _kursiv_ und
`Code`. Zellen der Form ``91,2 (89,0–93,1)`` werden als Wert mit kleinem grauem Bereich gesetzt.
"""
from __future__ import annotations

import datetime
import re
import shutil
import subprocess
import tempfile
import textwrap
from pathlib import Path

INK, MUTED, GRID = "#1a1a1a", "#5a5a5a", "#d9d9d9"
TEXT_WIDTH_IN = 6.3  # Satzspiegel des Berichts: A4 mit 25 mm Rand, damit die Bildschrift im PDF ihre echte Größe hat
TEXT_WIDTH_PT = 453.0
FONTS = ("lmroman10-regular.otf", "lmroman10-bold.otf", "lmroman10-italic.otf")
HEADER = "Masterarbeit · Abschlussrechnungen"


# Bilder --------------------------------------------------------------------------------------

def figure_style() -> None:
    """Matplotlib auf den Satz des Berichts einstellen (Schrift wie im LaTeX-Text, dünne Linien)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    family = "serif"
    for name in FONTS:
        found = shutil.which("kpsewhich") and subprocess.run(["kpsewhich", name], capture_output=True, text=True).stdout.strip()
        if found:
            font_manager.fontManager.addfont(found)
            family = "Latin Modern Roman"
    plt.rcParams.update({
        "font.family": family, "font.size": 8.5, "mathtext.fontset": "cm", "axes.unicode_minus": True,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK, "axes.linewidth": 0.6,
        "axes.titlesize": 9, "axes.titleweight": "normal", "axes.titlelocation": "left", "axes.titlepad": 5,
        "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "xtick.color": INK, "ytick.color": INK,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.direction": "out", "ytick.direction": "out", "axes.spines.top": False, "axes.spines.right": False,
        "grid.color": GRID, "grid.linewidth": 0.5, "legend.fontsize": 8, "legend.frameon": False,
        "legend.handlelength": 2.4, "lines.solid_capstyle": "round", "savefig.dpi": 220, "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def comma_axis(axis, which: str = "y") -> None:
    """Zahlen an der Achse mit Dezimalkomma."""
    from matplotlib.ticker import FuncFormatter

    formatter = FuncFormatter(lambda value, _: f"{value:g}".replace(".", ",").replace("-", "−"))
    (axis.yaxis if which == "y" else axis.xaxis).set_major_formatter(formatter)


# Zeilen in LaTeX ------------------------------------------------------------------------------

SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
           "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
SYMBOLS = {"δ": r"$\delta$", "β": r"$\beta$", "→": r"$\rightarrow$", "≤": r"$\leq$", "≥": r"$\geq$", "≈": r"$\approx$",
           "−": r"\textminus{}", "×": r"$\times$", "·": r"$\cdot$"}
UNITS = r"(?:µm|mm|cm|m/s|m|s|°)"
INTERVAL = re.compile(r"^\s*([−-]?\d[\d.,]*) \(([−-]?\d[\d.,]*)–([−-]?\d[\d.,]*)\)\s*$")


def escape(text: str) -> str:
    return "".join(SPECIAL.get(char, char) for char in text)


def code(text: str) -> str:
    """Code und Pfade: Schreibmaschine, Umbruch nach / und _ erlaubt."""
    return r"\texttt{" + re.sub(r"(\\_|/|-)", r"\1\\allowbreak{}", escape(text)) + "}"


def inline(text: str) -> str:
    """Eine Zeile Markdown (fett, kursiv, Code) als LaTeX, mit schmalen Abständen vor Einheiten und Prozent."""
    spans: list[str] = []

    def keep(match: re.Match) -> str:
        spans.append(code(match.group(1)))
        return f"\x00{len(spans) - 1}\x00"

    text = re.sub(r"`([^`]+)`", keep, text)
    text = re.sub(r"\*\*(.+?)\*\*", "\x01\\1\x02", text)
    text = re.sub(r"(?<![\w\\])_(?=\S)(.+?)(?<=\S)_(?!\w)", "\x03\\1\x04", text)
    text = escape(text)
    text = re.sub(r"(?<![\d,])(\d{1,3}) (\d{3})(?![\d,])", r"\1\\,\2", text)  # 4 803 → 4\,803
    text = re.sub(r"(\d) \\%", r"\1\\,\\%", text)
    text = re.sub(rf"(\d) (?={UNITS}(?![\wäöüÄÖÜß]))", r"\1\\,", text)
    text = "".join(SYMBOLS.get(char, char) for char in text)
    text = text.replace("\x01", r"\textbf{").replace("\x02", "}").replace("\x03", r"\emph{").replace("\x04", "}")
    return re.sub("\x00(\\d+)\x00", lambda match: spans[int(match.group(1))], text)


# Blöcke ---------------------------------------------------------------------------------------

def blocks(markdown: str) -> tuple[str, list[tuple[str, object]]]:
    """Markdown in Blöcke zerlegen: (Art, Inhalt)."""
    lines, found, title, index = markdown.splitlines(), [], "", 0
    starts = re.compile(r"^(#{1,3} |\||!\[|\s*- |\d+\. )")
    while index < len(lines):
        line = lines[index]
        if not line.strip():
            index += 1
        elif line.startswith("# "):
            title, index = line[2:].strip(), index + 1
        elif line.startswith("## ") or line.startswith("### "):
            found.append(("section" if line.startswith("## ") else "subsection", line.split(" ", 1)[1].strip()))
            index += 1
        elif line.startswith("|"):
            rows = []
            while index < len(lines) and lines[index].startswith("|"):
                cells = [cell.strip() for cell in lines[index].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
                    rows.append(cells)
                index += 1
            found.append(("table", rows))
        elif match := re.match(r"^!\[(.*?)\]\((.*?)\)\s*$", line):
            index += 1
            while index < len(lines) and not lines[index].strip():
                index += 1
            caption = match.group(1)
            if index < len(lines) and lines[index].startswith("_Abbildung:"):
                caption = lines[index].strip().strip("_")[len("Abbildung:"):].strip()
                index += 1
            found.append(("figure", (match.group(2), caption)))
        elif re.match(r"^\s*- ", line):
            items = []  # (Tiefe, Text)
            while index < len(lines) and lines[index].strip() and (re.match(r"^\s*- ", lines[index]) or items):
                current = lines[index]
                if re.match(r"^\s*- ", current):
                    items.append([(len(current) - len(current.lstrip())) // 2, current.strip()[2:]])
                else:
                    items[-1][1] += " " + current.strip()
                index += 1
            found.append(("itemize", items))
        elif re.match(r"^\d+\. ", line):
            items = []
            while index < len(lines):
                current = lines[index]
                if re.match(r"^\d+\. ", current):
                    items.append(current.split(" ", 1)[1].strip())
                elif current.strip() and items and not starts.match(current):
                    items[-1] += " " + current.strip()
                elif not current.strip():
                    ahead = index
                    while ahead < len(lines) and not lines[ahead].strip():
                        ahead += 1
                    if ahead < len(lines) and re.match(r"^\d+\. ", lines[ahead]):
                        index = ahead
                        continue
                    break
                else:
                    break
                index += 1
            found.append(("enumerate", items))
        else:
            text = []
            while index < len(lines) and lines[index].strip() and not (text and starts.match(lines[index])):
                text.append(lines[index].strip())
                index += 1
            found.append(("paragraph", " ".join(text)))
    return title, found


def _numeric(cell: str) -> bool:
    return bool(re.match(r"^[−-]?\d", cell)) or cell in ("", "—", "–")


def table(rows: list[list[str]]) -> tuple[str, int]:
    """Tabelle mit booktabs; Breite grob geschätzt, damit sie in den Satzspiegel passt. Gibt (LaTeX, Zeilen) zurück."""
    header, body = rows[0], rows[1:]
    columns = len(header)
    body = [row + [""] * (columns - len(row)) for row in body]
    labels = next((index for index in range(1, columns)
                   if sum(_numeric(row[index]) for row in body) >= 0.8 * max(len(body), 1)), columns)
    if columns > 9 and labels == 1 and len(body) < columns - 1:  # sehr breit, wenige Zeilen: gedreht setzen
        return table([[""] + [row[0] for row in body]] + [[header[index]] + [row[index] for row in body]
                                                         for index in range(1, columns)])
    small = columns <= 5
    char_pt = 4.6 if small else 4.1
    numeric = [index > 0 and sum(_numeric(row[index]) for row in body) >= 0.8 * max(len(body), 1)
               for index in range(columns)]
    has_interval = any(INTERVAL.match(row[index]) for row in body for index in range(1, columns))

    def body_width(index: int, stacked: bool) -> int:
        widths = []
        for row in body:
            match = INTERVAL.match(row[index])
            if match and stacked:
                widths.append(max(len(match.group(1)), len(match.group(2)) + len(match.group(3)) + 1))
            else:
                widths.append(len(row[index]))
        return max(widths, default=0)

    def layout(stacked: bool, first: int | None, least: int = 12) -> tuple[list[int], list[list[str]], float]:
        widths, heads = [], []
        for index in range(columns):
            inner = body_width(index, stacked) if index or first is None else first
            target = max(inner, least if index else 6)
            text = re.sub(r"\[[^\]]*\]|\([^)]{1,16}\)", lambda match: match.group(0).replace(" ", "\u00a0"), header[index])
            text = re.sub(r"(\d) (?=[a-zµ%])", "\\1\u00a0", text).replace(" [", "\u00a0[")  # Einheit bleibt am Wort
            words = text.split(" ")
            wrapped = [line.replace("\u00a0", " ") for line in
                       textwrap.wrap(text, width=max(target, max((len(word) for word in words), default=1)))]
            widths.append(max(inner, max((len(line) for line in wrapped), default=0)))
            heads.append(wrapped or [""])
        return widths, heads, sum(widths) * char_pt + 9.0 * columns

    # der Reihe nach: Bereich neben dem Wert, Kopf enger umbrechen, Bereich unter dem Wert, erste Spalte umbrechen
    first = None
    for stacked, least in ((False, 12), (False, 9), (True, 12), (True, 9))[:4 if has_interval else 2]:
        widths, heads, total = layout(stacked, first, least)
        if total <= TEXT_WIDTH_PT:
            break
    if total > TEXT_WIDTH_PT and columns > 2:
        rest = total - widths[0] * char_pt
        first = max(int((TEXT_WIDTH_PT - rest) / char_pt), 20)
        widths, heads, total = layout(stacked, first, least)
    spec = (rf">{{\raggedright\arraybackslash}}p{{{first * char_pt:.0f}pt}}" if first else "l")
    spec += "".join("r" if numeric[index] else "l" for index in range(1, columns))

    def head(index: int) -> str:
        align = "r" if numeric[index] else "l"
        return r"\makecell[" + align + "b]{" + r"\\{}".join(inline(line) for line in heads[index]) + "}"

    def cell(text: str) -> str:
        match = INTERVAL.match(text)
        if not match:
            return inline(text)
        value, low, high = (inline(part) for part in match.groups())
        return rf"\cis{{{value}}}{{{low}}}{{{high}}}" if stacked else rf"{value}\,\ci{{{low}}}{{{high}}}"

    lines = [r"\toprule", " & ".join(head(index) for index in range(columns)) + r" \\", r"\midrule"]
    repeats = len({row[0] for row in body}) < len(body)
    previous = None
    for row in body:
        if repeats and previous is not None and row[0] != previous:
            lines.append(r"\addlinespace[3pt]")
        first_cell = "" if repeats and row[0] == previous else inline(row[0])
        lines.append(" & ".join([first_cell] + [cell(text) for text in row[1:]]) + (r" \\[1.5pt]" if stacked else r" \\"))
        previous = row[0]
    lines.append(r"\bottomrule")
    tabular = "\n".join([rf"\begin{{tabular}}{{{spec}}}", *lines, r"\end{tabular}"])
    if total > TEXT_WIDTH_PT * 0.8:  # Schätzung ist grob: breite Tabellen nur verkleinern, falls nötig
        tabular = r"\begin{adjustbox}{max width=\linewidth}" + "\n" + tabular + "\n" + r"\end{adjustbox}"
    size = r"\small" if small else r"\footnotesize"
    height = len(body) * (2 if stacked else 1) + max(len(lines) for lines in heads) + 3
    return "\n".join([r"\begin{center}" + size, tabular, r"\end{center}"]), height


def render(found: list[tuple[str, object]], folder: Path) -> str:
    out: list[str] = []
    for number, (kind, content) in enumerate(found):
        following = found[number + 1] if number + 1 < len(found) else (None, None)
        if kind in ("section", "subsection"):
            upcoming = next((block for block in found[number + 1:number + 4] if block[0] == "table"), None)
            extra = 10 if kind == "section" else 6  # Abschnitt: Platz auch für die folgende Unterüberschrift
            out.append(rf"\needspace{{{table(upcoming[1])[1] + extra if upcoming else 8}\baselineskip}}")
            out.append(rf"\{kind}{{{inline(content)}}}")
        elif kind == "paragraph":
            text = inline(content)
            if following[0] == "table":
                out.append(rf"\needspace{{{table(following[1])[1] + 3}\baselineskip}}")
            if content.startswith("**Kurz:**"):
                out.append(r"\begin{kurz}" + text + r"\end{kurz}")
            else:
                out.append(text + "\n")
        elif kind == "table":
            body, height = table(content)
            if not out or not out[-1].startswith(r"\needspace"):
                out.append(rf"\needspace{{{height}\baselineskip}}")
            out.append(body)
        elif kind == "figure":
            name, caption = content
            path = Path(name)
            if (folder / path.with_suffix(".pdf")).exists():
                path = path.with_suffix(".pdf")
            out.append("\n".join([r"\begin{figure}[htbp]", r"\centering",
                                  rf"\includegraphics[width=\linewidth]{{{path.as_posix()}}}",
                                  rf"\caption{{{inline(caption)}}}", r"\end{figure}"]))
        elif kind == "itemize":
            out.append(_itemize(content))
        elif kind == "enumerate":
            out.append("\n".join([r"\begin{enumerate}", *(r"\item " + inline(item) for item in content),
                                  r"\end{enumerate}"]))
    return "\n\n".join(out)


def _itemize(items: list[list]) -> str:
    ragged = any(len(span) > 40 for _, text in items for span in re.findall(r"`([^`]+)`", text))
    lines, depth = [r"\begin{itemize}" + (r"[before=\raggedright]" if ragged else "")], 0
    for level, text in items:
        while level > depth:
            lines.append(r"\begin{itemize}")
            depth += 1
        while level < depth:
            lines.append(r"\end{itemize}")
            depth -= 1
        lines.append(r"\item " + inline(text))
    lines += [r"\end{itemize}"] * (depth + 1)
    return "\n".join(lines)


PREAMBLE = r"""% Erzeugt von model_comparison/report_tex.py aus ERGEBNIS.md – nicht von Hand ändern.
% Übersetzen: lualatex ERGEBNIS.tex (zweimal, wegen Inhaltsverzeichnis und Seitenzahl)
\documentclass[10pt,a4paper]{article}
\usepackage[a4paper,margin=25mm,headsep=8mm,footskip=10mm]{geometry}
\usepackage{fontspec}
\usepackage[ngerman]{babel}
\usepackage{amsmath}
\usepackage{microtype}
\usepackage{xcolor}
\usepackage{graphicx}
\usepackage{booktabs,array,makecell}
\usepackage{adjustbox}
\usepackage{enumitem}
\usepackage{needspace}
\usepackage[font=small,labelfont=bf,margin=0pt]{caption}
\usepackage{fancyhdr,lastpage}
\usepackage{tcolorbox}
\usepackage[hidelinks]{hyperref}

\definecolor{grau}{gray}{0.40}
\setlength{\parindent}{0pt}
\setlength{\parskip}{4pt plus 1pt}
\setlength{\tabcolsep}{4.5pt}
\setlength{\emergencystretch}{2em}
\renewcommand{\arraystretch}{1.12}
\setlist{itemsep=2pt,topsep=3pt,parsep=0pt}
\setcounter{tocdepth}{1}
\renewcommand{\topfraction}{0.9}
\renewcommand{\floatpagefraction}{0.8}
\makeatletter\setlength{\@fptop}{0pt}\makeatother
\newcommand{\ci}[2]{{\scriptsize\color{grau}(#1–#2)}}
\newcommand{\cis}[3]{\makecell[r]{#1\\[-2.5pt]{\scriptsize\color{grau}#2–#3}}}
\newtcolorbox{kurz}{colback=black!3,colframe=black!35,boxrule=0.4pt,sharp corners,left=6pt,right=6pt,top=4pt,
  bottom=4pt,before skip=6pt,after skip=8pt}

\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\small\color{grau}<<header>>}
\fancyhead[R]{\small\color{grau}<<short>>}
\fancyfoot[C]{\small\color{grau}Seite \thepage{} von \pageref*{LastPage}}
\renewcommand{\headrulewidth}{0.4pt}

\begin{document}
\thispagestyle{plain}
\begin{center}
{\LARGE\bfseries <<title>>\par}
\vspace{5pt}
{\color{grau}<<header>>\,·\,Stand <<date>>\par}
\end{center}
\vspace{4pt}
"""


def to_latex(markdown: str, folder: Path, date: str | None = None) -> str:
    title, found = blocks(markdown)
    date = date or datetime.date.today().strftime("%d.%m.%Y")
    intro = []
    while found and found[0][0] == "paragraph":  # Herkunftszeile und Vorläufig-Hinweis stehen vor dem Inhalt
        intro.append(found.pop(0))
    text = PREAMBLE
    for key, value in {"title": inline(title), "header": inline(HEADER), "short": inline(title), "date": date}.items():
        text = text.replace(f"<<{key}>>", value)
    return (text + render(intro, folder) + "\n\n" + r"{\small\tableofcontents}" + "\n\n"
            + render(found, folder) + "\n\n\\end{document}\n")


def build(markdown_path: Path, date: str | None = None) -> Path | None:
    """``ERGEBNIS.md`` → ``ERGEBNIS.tex`` und mit lualatex ``ERGEBNIS.pdf`` im selben Ordner. Gibt das PDF zurück."""
    folder = markdown_path.parent
    tex = markdown_path.with_suffix(".tex")
    tex.write_text(to_latex(markdown_path.read_text(encoding="utf-8"), folder, date), encoding="utf-8")
    if not shutil.which("lualatex"):
        print(f"{tex}: geschrieben; lualatex fehlt, kein PDF")
        return None
    with tempfile.TemporaryDirectory() as build_dir:
        for _ in range(2):
            run = subprocess.run(["lualatex", "-interaction=nonstopmode", "-halt-on-error",
                                  f"-output-directory={build_dir}", tex.name], cwd=folder, capture_output=True, text=True)
            if run.returncode:
                log = Path(build_dir, tex.with_suffix(".log").name)
                tail = log.read_text(encoding="utf-8", errors="replace")[-3000:] if log.exists() else run.stdout[-3000:]
                print(f"{tex}: lualatex fehlgeschlagen, kein PDF\n{tail}")
                return None
        pdf = markdown_path.with_suffix(".pdf")
        shutil.copyfile(Path(build_dir, tex.with_suffix(".pdf").name), pdf)
        overfull = Path(build_dir, tex.with_suffix(".log").name).read_text(encoding="utf-8", errors="replace").count("Overfull \\hbox")
    print(f"{pdf}: gesetzt" + (f" ({overfull} zu breite Zeilen)" if overfull else ""))
    return pdf
