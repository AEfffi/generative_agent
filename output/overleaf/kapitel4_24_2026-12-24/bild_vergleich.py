"""Bild 1 für 4.2.4: Wie gut stimmen die Einflussmaße mit zwei Maßstäben überein? Sechs Modelle, 609 gemeinsame Zielpersonen (val).

Links Maßstab Punktverschiebung (10 cm), rechts Maßstab Entfernen des Nachbarn. Je Maßstab der Anteil der Zielpersonen mit demselben einflussreichsten Nachbarn
und die mittlere Deckung. Zahlen mit 95-%-Bereichen aus outputs/abschluss_20261115/attention_gegen_verschiebung_20261224/ergebnis.json, kein Modelllauf.
Weiterentwickelt aus kapitel4_grafiken/Claude_Nachbarn/uebersicht.py.

    .venv/bin/python -B -W ignore output/overleaf/kapitel4_24_2026-12-24/bild_vergleich.py
"""
import json

from bild_stil import BLUE, GREEN, GRID, INK, NOTE, ORANGE, RUNS, Page

result = json.loads((RUNS / "attention_gegen_verschiebung_20261224/ergebnis.json").read_text())
assert result["faelle"] == 609
MODELS = {"gru": "Social-GRU", "agent_s42": "Agenten-Policy", "spdiff": "SPDiff", "teacher_d1_s42": "MoFlow-Teacher", "student": "MoFlow-Student",
          "egomf_w6b_a_orakel": "Ego-MoFlow"}
STYLE = {"Verschiebung": (BLUE, "s", 3.7), "Gradient": (ORANGE, "o", 4.5), "Attention": (GREEN, "D", 3.8)}
PANELS = (("gegen_verschiebung", "rang_eins", "a"), ("gegen_verschiebung", "deckung_mittel", "b"), ("gegen_weglassen", "rang_eins", "c"), ("gegen_weglassen", "deckung_mittel", "d"))
LEFT, P, INNER, OUTER, TOP, ROW = 26.6, 28.3, 3.7, 7.6, 12.4, 6.0               # Namen, Breite eines Felds, Abstände, Oberkante, Zeilenhöhe
HIGH = ROW * len(MODELS)
page = Page(TOP + HIGH + 16.4)
start = [LEFT, LEFT + P + INNER, LEFT + 2 * P + INNER + OUTER, LEFT + 3 * P + 2 * INNER + OUTER]

for first, words in ((0, "Maßstab: Punktverschiebung"), (2, "Maßstab: Entfernen des Nachbarn")):
    x0, x1 = start[first], start[first + 1] + P
    page.text((x0 + x1) / 2, 3.2, words, ha="center", fontsize=10)
    page.sheet.plot([x0, x1], [4.9, 4.9], color=NOTE, lw=0.5, solid_capstyle="butt")
for (scale, field, letter), x in zip(PANELS, start):
    page.text(x - 0.4, 9.7, rf"\textbf{{({letter})}} " + ("gleicher Nachbar" if field == "rang_eins" else "Deckung"))
    ax = page.field(x, TOP, P, HIGH)
    for row, model in enumerate(MODELS):
        cells = result["modelle"][model][scale]
        even = 100 * cells["gleich verteilt"][field][0]
        ax.plot([even, even], [row - 0.36, row + 0.36], color=NOTE, lw=1.3, solid_capstyle="butt", zorder=2)
        names = [n for n in STYLE if n in cells and cells[n][field][0] == cells[n][field][0]]
        for n, name in enumerate(names):
            color, marker, size = STYLE[name]
            y = row + (n - (len(names) - 1) / 2) * 0.27
            value, low, high = (100 * v for v in cells[name][field])
            ax.plot([low, high], [y, y], color=color, lw=1.2, solid_capstyle="butt", zorder=3, clip_on=False)
            ax.plot(value, y, marker, ms=size, color=color, mec="white", mew=0.5, zorder=4, clip_on=False)
    ax.set(xlim=(0, 100), ylim=(len(MODELS) - 0.5, -0.5), xticks=[0, 25, 50, 75, 100], yticks=range(len(MODELS)))
    for label, side in zip(ax.set_xticklabels(["$0$", "", "$50$", "", "$100$"], fontsize=9), ("left", "center", "center", "center", "right")):
        label.set_ha(side)                                                        # sonst stoßen 100 und 0 benachbarter Felder zusammen
    ax.set_yticklabels(list(MODELS.values()) if letter == "a" else [], fontsize=9)
    ax.tick_params(axis="y", length=0, colors=INK, pad=3)
    ax.tick_params(axis="x", length=0, colors=INK, pad=2.5)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for r in range(1, len(MODELS)):
        ax.axhline(r - 0.5, color=GRID, lw=0.3, zorder=0.5)
    for side in ax.spines.values():
        side.set_visible(False)
    page.text(x + P / 2, TOP + HIGH + 8.0, r"Zielpersonen in \%" if field == "rang_eins" else r"Deckung in \%", ha="center")

x, y = 5.0, TOP + HIGH + 14.4                                                     # Legende
for name, words, step in (("Verschiebung", "Punktverschiebung", 35.5), ("Gradient", "Eingabegradient", 32.0), ("Attention", "Paargewicht oder Attention", 47.5)):
    color, marker, size = STYLE[name]
    page.sheet.plot([x, x + 5], [y - 1.05] * 2, color=color, lw=1.2, solid_capstyle="butt")
    page.sheet.plot([x + 2.5], [y - 1.05], marker, ms=size, color=color, mec="white", mew=0.5)
    page.text(x + 6.4, y, words)
    x += step
page.sheet.plot([x + 1.2] * 2, [y - 2.9, y + 0.7], color=NOTE, lw=1.3, solid_capstyle="butt")
page.text(x + 3.0, y, "Vergleichswert")
page.save("k4_vergleich_einflussmasse")
