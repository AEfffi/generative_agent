"""Satz der Abschlussberichte: Markdown → LaTeX (``model_comparison/report_tex.py``)."""
from __future__ import annotations

import shutil

import pytest

from model_comparison.report_tex import blocks, build, inline, table


def test_inline_escapes_and_marks() -> None:
    text = inline("**Kurz:** _Notiz_ mit `a_b/c.pt`, teacher_d1_s42, 4 803 Fälle, 94 %, 0,75 m/s, δ → 1 cm, β = 1")
    assert r"\textbf{Kurz:}" in text and r"\emph{Notiz}" in text
    assert r"\texttt{a\_\allowbreak{}b/\allowbreak{}c.pt}" in text
    assert r"teacher\_d1\_s42" in text  # Unterstrich im Wort ist kein Kursiv
    assert r"4\,803" in text and r"94\,\%" in text and r"0,75\,m/s" in text and r"1\,cm" in text
    assert r"$\delta$" in text and r"$\rightarrow$" in text and r"$\beta$" in text  # Latin Modern hat kein β


def test_blocks_lists_figure_caption() -> None:
    title, found = blocks("# Titel\n\n1. **eins**\n\n2. zwei\nweiter\n\n- a\n  - b\n\n![Bild](x.png)\n\n"
                          "_Abbildung: Unterschrift._\n\nAbsatz\n")
    assert title == "Titel"
    kinds = [kind for kind, _ in found]
    assert kinds == ["enumerate", "itemize", "figure", "paragraph"]
    assert found[0][1] == ["**eins**", "zwei weiter"]
    assert found[1][1] == [[0, "a"], [1, "b"]]
    assert found[2][1] == ("x.png", "Unterschrift.")


def test_table_intervals_and_transpose() -> None:
    narrow, _ = table([["Modell", "1 cm"], ["Student", "96,7 (95,8–97,5)"]])
    assert r"96,7\,\ci{95,8}{97,5}" in narrow and r"\toprule" in narrow
    wide = [["Quelle"] + [f"{level} %" for level in range(11)],
            ["echte Bahnen"] + ["3,7 (2,2–5,2)"] * 11, ["Student"] + ["33,9 (29,7–38,0)"] * 11]
    body, _ = table(wide)
    head = body.splitlines()[3]
    assert "echte Bahnen" in head and "Student" in head  # gedreht: Quellen stehen im Kopf
    assert body.count(r"\\") >= 11


@pytest.mark.skipif(shutil.which("lualatex") is None, reason="lualatex fehlt")
def test_build_compiles(tmp_path) -> None:
    source = tmp_path / "ERGEBNIS.md"
    source.write_text("# Bericht (Test)\n\nErstellt mit `x_y.py`.\n\n## Teil\n\n**Kurz:** gut.\n\n"
                      "| Modell | 1 mm | Reichweite |\n|---|---|---|\n| A_1 | 99,1 (98,6–99,6) | mindestens 30 cm |\n",
                      encoding="utf-8")
    pdf = build(source, date="16.11.2026")
    assert pdf is not None and pdf.stat().st_size > 1000
    assert (tmp_path / "ERGEBNIS.tex").exists()
