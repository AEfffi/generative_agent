"""Entwurf für ein Bild in 4.2.5: Welcher Anteil des Einflusses liegt bis zu einem Abstand und bis zu einem Blickwinkel? (27.12.2026)

Weiterentwickelt aus kapitel4_grafiken/Koordinatenplots (k4_06_umkreis, dort nur Agenten-Policy und Ego-MoFlow), jetzt alle sechs Modelle und
alle Einflussmaße im Stil von k4_vergleich_einflussmasse. Nur gespeicherte Rosen (val, 10 cm, 609 Zielpersonen), kein Modelllauf, etwa 1 min.
Die Punkte bei 2 m, 45° und 90° sind die Bereiche aus eq:sichtfeld und werden gegen werte_425.json geprüft, also gegen die Zahlen in tab:sichtfeld.

    .venv/bin/python -B -W ignore docs/Uebergabe_2026-12-27/8_Bilder_und_Anhang/entwurf_bild_4_2_5/bild.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
TEX = ROOT / "output/overleaf"
sys.path[:0] = [str(TEX / "kapitel4_24_2026-12-24"), str(ROOT / "docs/kapitel4_abstimmung"), str(ROOT), str(ROOT / "src")]
import numpy as np  # noqa: E402
import pruefe_nachbarn as pn  # noqa: E402
from bild_stil import BLUE, GRID, INK, NOTE, ORANGE, TRACK, Page  # noqa: E402
from model_comparison.thinning_report import Blocks  # noqa: E402
from pruefe_korridorachse import FOLDER, corridor, spdiff_table  # noqa: E402
from pruefe_winkel import geometry  # noqa: E402

MODELS = {"gru": "Social-GRU", "agent_s42": "Agenten-Policy", "spdiff": "SPDiff", "teacher_d1_s42": "MoFlow-Teacher", "student": "MoFlow-Student",
          "egomf_w6b_a_orakel": "Ego-MoFlow"}
GREEN = "#008146"
FIELDS = (("G", "Gradient", ORANGE), ("Gew", "Attention", GREEN), ("D", "echt", BLUE))
RADII, ANGLES = np.linspace(0, 8, 161), np.linspace(0, 180, 181)


def line_style(color, *, legend=False):
    # Matplotlib skaliert Strichlängen mit der Linienbreite. Bei deckungsgleichen
    # Kurven sollen die orangefarbenen Punkte in die grünen Lücken fallen.
    period, dash = 7.6, 3.4
    if color == GREEN:
        width = 1.65
        return dict(lw=width, ls=(0, (dash / width, (period - dash) / width)), zorder=5)
    if color == ORANGE:
        width = 1.9
        offset = 0 if legend else (period - dash) / 2
        return dict(lw=width, ls=(offset / width, (0.01, period / width - 0.01)), dash_capstyle="round", zorder=4)
    if color == NOTE:
        return dict(lw=1.0, ls=(0, (3, 1.6)), zorder=2)
    return dict(lw=1.2, ls="-", zorder=3)


matched, common, _, stamp, _ = pn.gemeinsame_daten()
matched["spdiff"] = spdiff_table(stamp)
reference = matched["agent_s42"]
old, (masks, _) = geometry(common, reference), corridor(common, reference)
_, recording = np.unique([old[k][1] for k in common], return_inverse=True)
start = np.asarray([old[k][2] for k in common])
blocks = Blocks({"record": {"aufnahme": recording, "start": start}}, frames=20, draws=2000, seed=42)
draws = blocks.of(recording, start)

far = {k: np.asarray(reference[k][1]["abstand"], float) for k in common}
turn = {}                                                                     # Winkel zur Gehrichtung entlang des Korridors in Grad
for idx in sorted({i for i, _ in common}):
    with np.load(FOLDER / f"teile/agent_s42/szene_{idx:04d}.npz", allow_pickle=False) as data:
        obs, valid = data["beobachtet"].astype(np.float64), data["gueltig"].astype(bool)
        sender = dict(zip(data["sender_id"].tolist(), data["sender"].tolist(), strict=True))
        for person_id, person in zip(data["ziel_id"], data["ziel"], strict=True):
            key = (idx, int(person_id))
            if key in masks:
                seen = np.flatnonzero(valid[person])
                side = np.sign(obs[person, seen[-1], 0] - obs[person, seen[0], 0])
                gap = obs[[sender[i] for i in reference[key][0]], -1] - obs[person, -1]
                turn[key] = np.degrees(np.arctan2(np.abs(gap[:, 1]), side * gap[:, 0]))
for k in common:                                                              # dieselben Bereiche wie in der Tabelle
    for limit, name in ((90, 180), (45, 90)):
        np.testing.assert_array_equal(turn[k] <= limit + 1e-9, masks[k][name])


def curve(share, position, grid):
    """Je Zielperson der Anteil bis zu jeder Grenze, Zeilen: Zielpersonen."""
    rows = []
    for k in common:
        order = np.argsort(position[k])
        total = np.concatenate([[0], np.cumsum(share[k][order])])
        rows.append(total[np.searchsorted(position[k][order], grid + 1e-9, side="right")])
    return 100 * np.array(rows)


stored = json.loads((TEX / "kapitel4_25_2026-12-25/werte_425.json").read_text(encoding="utf-8"))
even = {k: np.full(len(far[k]), 1 / len(far[k])) for k in common}
VIEWS = ((far, RADII, {2: "2m"}), (turn, ANGLES, {45: "90", 90: "180"}))

LEFT, P, GAP, TOP, HIGH, MID = 13.2, 21.6, 2.9, 8.8, 25.0, 13.4                # Rand links, Feldbreite, Abstand, Oberkante, Feldhöhe, Abstand der Reihen
page = Page(TOP + 2 * HIGH + MID + 12.4)
checked, half = 0, {}                                                         # half: Grenze, bis zu der die Hälfte des Einflusses liegt
for column, (model, title) in enumerate(MODELS.items()):
    x = LEFT + column * (P + GAP)
    page.text(x + P / 2, 3.6, title, ha="center")
    for row, (position, grid, marks) in enumerate(VIEWS):
        ax = page.field(x, TOP + row * (HIGH + MID) - 2.6, P, HIGH)
        for mark in marks:
            ax.axvline(mark, color=TRACK, lw=0.6, zorder=1)
        evenly = curve(even, position, grid).mean(0)
        half.setdefault("Nachbaranteil", {})[row] = float(np.interp(50, evenly, grid))
        ax.plot(grid, evenly, color=NOTE, **line_style(NOTE))
        for label, field, color in FIELDS:
            if model == "spdiff" and label == "Gew":
                continue
            share = {k: np.asarray(matched[model][k][1][field], float) for k in common}
            values = curve(share, position, grid)
            mean = values.mean(0)
            for mark, name in marks.items():
                at = int(np.argmin(np.abs(grid - mark)))
                assert abs(mean[at] - stored["modelle"][model][label]["bereiche"][name]["mittel_prozent"]) < 1e-6, (model, label, name)
                checked += 1
                if label == "D":
                    ax.plot(mark, mean[at], "s", ms=3.2, color=BLUE, mec="white", mew=0.4, zorder=6)
            if label == "D":
                band = np.array([np.quantile(blocks.mean(values[:, n], draws)[1], [.025, .975]) for n in range(len(grid))])
                ax.fill_between(grid, band[:, 0], band[:, 1], color=BLUE, alpha=0.18, lw=0, zorder=2.5)
            half.setdefault(f"{title}, {label}", {})[row] = float(np.interp(50, mean, grid))
            ax.plot(grid, mean, color=color, **line_style(color))
        ax.set(xlim=(grid[0], grid[-1]), ylim=(0, 100), yticks=[0, 50, 100])
        ticks = [0, 2, 4, 6, 8] if row == 0 else [0, 45, 90, 135, 180]
        shown = {0: "$0$", 2: "$2$", 4: "$4$", 8: "$8$"} if row == 0 else {0: r"$0^\circ$", 90: r"$90^\circ$", 180: r"$180^\circ$"}
        ax.set_xticks(ticks, [shown.get(t, "") for t in ticks], fontsize=9)
        ax.get_xticklabels()[0].set_ha("left")
        ax.get_xticklabels()[-1].set_ha("right")
        ax.set_yticks([0, 50, 100], ["$0$", "$50$", "$100$"] if column == 0 else [], fontsize=9)
        ax.tick_params(length=0, colors=INK, pad=2.2)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for name, side in ax.spines.items():
            side.set_visible(name in ("left", "bottom"))
            side.set(color=NOTE, linewidth=0.5)
centre = LEFT + (6 * P + 5 * GAP) / 2
for row, (letter, words) in enumerate((("a", "Abstand zur Zielperson in m"), ("b", "Winkel zur Gehrichtung entlang des Korridors"))):
    y = TOP + row * (HIGH + MID) - 2.6
    page.text(centre, y + HIGH + 7.6, words, ha="center")
    page.text(0.0, y - 2.2, rf"\textbf{{({letter})}}")
    page.sheet.text(2.6, y + HIGH / 2, r"Einfluss in \%", rotation=90, ha="center", va="center", color=INK, fontsize=9)
x, y = 6.0, page.height - 1.4                                                 # Legende
for color, words, step in ((BLUE, "Punktverschiebung", 36.0), (ORANGE, "Eingabegradient", 32.5), (GREEN, "Paargewicht oder Attention", 47.5), (NOTE, "Nachbaranteil", 0)):
    page.sheet.plot([x, x + (5.3 if color == GREEN else 5.4)], [y - 1.05] * 2, color=color, solid_capstyle="butt", **line_style(color, legend=True))
    page.text(x + 6.8, y, words)
    x += step
page.fig.savefig(HERE / "k4_sichtfeld_abstand.pdf", backend="pgf")
print(f"k4_sichtfeld_abstand: 157.5 x {page.height:.1f} mm, {checked} Punkte stimmen mit werte_425.json überein, {len(common)} Zielpersonen")
print("Hälfte des Einflusses bis (m, Grad):", {k: (round(v[0], 2), round(v[1], 1)) for k, v in half.items()})
(HERE / "haelfte.json").write_text(json.dumps(half, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
