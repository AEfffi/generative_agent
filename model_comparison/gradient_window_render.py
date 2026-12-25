"""Figures for the gradient weights in the moving eight-point window, variants A and B.

Everything is drawn from the stored bundle (``gradient_window.npz``); nothing is recomputed, so
any layout can be redrawn without inference. Variant B's window axis is placed on variant A's
time axis (``embed_window``), so both variants share every figure function.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from PIL import Image  # noqa: E402

from .gradient_window import (  # noqa: E402
    embed_window, fixed_path, gain, neighbour_rank_correlation, summarise, window_overlap,
)

PARTS = {"movement": "gesamte Bewegung", "correction": "gelernte Korrektur (Bewegung ohne feste Trägheit)"}
TITLES = {"a": "Variante A: echter Ablauf", "b": "Variante B: nach jedem Schritt neu verankert"}
VARIANT_COLORS = {"a": "#d96a21", "b": "#1f6fb4"}
CMAP = plt.get_cmap("magma_r").with_extremes(bad="white")
NEIGHBOUR_COLORS = ("#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22")
TARGET_COLOR = "#d96a21"
NOTE = "Lokale Empfindlichkeit des Students für kleine Verschiebungen, keine menschliche Kausalität."
README = """So liest man die Bilder

Für jeden der zwölf Schritte der Zielperson wird gefragt: Wie stark ändert sich ihre Bewegung
in diesem Schritt, wenn ein einzelner früherer Punkt einer Person um 1 cm verschoben wird?
Alle anderen Punkte bleiben dabei fest. Ein Punkt kann beobachtet oder schon vorhergesagt sein.

Zwei Varianten, je ein Ordner:
- variante_a/ (echter Ablauf): Der Student rechnet seine zwölf Schritte einmal. Das Fenster
  ist eine Ansicht; was er sich über Plan und Gedächtnis von weiter vorne merkt, steht in der
  Spalte "älter". Erklärt genau die Bahn aus dem Modellvergleich.
- variante_b/ (neu verankert): Nach jedem Schritt startet der Student neu und bekommt die
  letzten acht Punkte als Vergangenheit; nur sein erster Schritt zählt. Das Fenster ist hier die
  echte Eingabe, die Spalte "älter" bleibt leer. Die Bahn ist eine eigene, nicht die aus A.
- vergleich_a_b.png: Nachbaranteile beider Varianten, ob A und B dieselben Nachbarn (und
  dieselben Punkte) für wichtig halten, Abstand der beiden Zielbahnen und der Gedächtnisanteil in A.

In jedem Ordner:
- Farbe/Größe: cm Bewegungsänderung je cm Verschiebung (logarithmische Skala, gleich für A und B).
- Spalten "-7 .. 0": die acht Punkte vor dem Schritt, 0 = Startpunkt des Schritts.
  Links der senkrechten Linie beobachtet, rechts vom Student vorhergesagt.
- "gesamte Bewegung": wie vom Modell ausgegeben. Darin steckt die feste Trägheit
  (der Decoder setzt die vorige Bewegung fort), deshalb dominieren die letzten zwei Punkte
  der Zielperson.
- "gelernte Korrektur": dieselbe Bewegung ohne diese feste Trägheit, also nur das, was das
  Netz gelernt hat. Für Nachbarn sind beide Fassungen gleich.
- Anteile: Gewicht einer Person geteilt durch die Summe aller Gewichte in diesem Schritt.
- Mittelwert über alle Zukünfte des Students; die Karte zeigt die vorab festgelegte Zukunft.
- Gegenprobe (✓/⚠): Je Schritt wird der stärkste Nachbarpunkt wirklich um 1 cm verschoben.
  ✓ = die Reaktion liegt zwischen halbem und doppeltem Gradienten. ⚠ = der Gradient gilt dort
  nur für winzige Verschiebungen; meist sind das fast gleich schnelle Nachbarn, bei denen die
  Kollisionszeit-Merkmale (TTC) des Decoders sehr steil werden.

Zahlen: gewichte.csv (jeder Punkt) und personen_je_schritt.csv (je Person) in jedem Ordner,
Herkunft und Kontrollen: gradient_window_meta.json.
"""


@dataclass
class View:
    """One variant ready for drawing: summary on the common time axis plus its drawn future."""

    key: str
    summary: dict
    path: np.ndarray        # [A,T,2] position at every input time along the drawn future
    path_valid: np.ndarray  # [A,T]
    end: np.ndarray         # [A,F,2] end point of every step along the drawn future
    checks: list

    @property
    def title(self) -> str:
        return TITLES[self.key]


def build_views(arrays: dict, meta: dict) -> dict:
    """Views of the variants present in the bundle, keyed ``"a"``/``"b"``."""
    past, future = meta["past_frames"], meta["future_frames"]
    row = list(arrays["modes"]).index(meta["fixed_index"])
    valid = np.concatenate((arrays["past_valid"], np.repeat(arrays["context"][:, None], future - 1, axis=1)), axis=1)
    checks = meta.get("checks", {})
    views = {}
    for key in ("a", "b"):
        if f"{key}_jacobian_movement" not in arrays:
            continue
        movement, inertia = arrays[f"{key}_jacobian_movement"], arrays[f"{key}_jacobian_inertia"]
        if key == "a":
            end = arrays["a_predicted"][row]
        else:
            movement, inertia = embed_window(movement, future), embed_window(inertia, future)
            end = arrays["b_next_points"][:, row].transpose(1, 0, 2)
        start = np.concatenate((arrays["past"][:, -1:], end[:, :-1]), axis=1)
        views[key] = View(key, summarise(movement, inertia, past, row), fixed_path(arrays["past"], start), valid,
                          end, checks.get(f"{key}_shift_checks", []))
    return views


def top_neighbours(arrays, meta, views, count):
    """Neighbours with the largest window share of the learned correction in any step and variant."""
    share = np.max([view.summary["correction"]["window_share"].max(axis=0) for view in views], axis=0)
    share[meta["target_index"]] = -1.0
    share[~arrays["context"].astype(bool)] = -1.0
    return [int(agent) for agent in np.argsort(-share)[:count] if share[agent] > 0]


def window_matrix(summary, part, step, rows, others):
    """Weights ``[rows+1, 1+P]``: column 0 = older points, then the window from oldest to start point."""
    weights = summary[part]["weights"][step]
    older, window = summary["older"][step], np.flatnonzero(summary["window"][step])
    blocks = [weights[agent] for agent in rows] + [weights[others].sum(axis=0)]
    return np.array([np.concatenate(([block[older].sum()], block[window])) for block in blocks])


def _norm(views):
    largest = max(float(gain(view.summary[part]["weights"]).max()) for view in views for part in PARTS)
    largest = max(largest, 1e-9)
    return LogNorm(vmin=largest * 1e-4, vmax=largest)


def _row_setup(arrays, meta, views, top_k):
    target = meta["target_index"]
    neighbours = top_neighbours(arrays, meta, views, top_k)
    rows = [target, *neighbours]
    others = np.flatnonzero(arrays["context"].astype(bool) & ~np.isin(np.arange(len(arrays["context"])), rows))
    return rows, neighbours, others


def _draw_matrix(ax, matrix, step, past, norm, labels, *, annotate=None, fontsize=7):
    values = np.ma.masked_less_equal(gain(matrix), 0.0)
    image = ax.imshow(values, cmap=CMAP, norm=norm, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(past + 1), ["älter", *[str(lag) for lag in range(-past + 1, 1)]], fontsize=fontsize)
    ax.set_yticks(range(len(labels)), labels, fontsize=fontsize)
    observed = max(0, past - step)  # window points 0 .. observed-1 are observations
    if 0 < observed < past:
        ax.axvline(observed + 0.5, color="black", lw=1.2)
    ax.axvline(0.5, color="0.4", lw=0.8, ls=":")
    ax.set_xlabel("Punkt im Fenster (0 = Startpunkt des Schritts)", fontsize=fontsize)
    if annotate is not None:
        for row, text in enumerate(annotate):
            ax.text(past + 0.65, row, text, va="center", ha="left", fontsize=fontsize - 0.5, color="0.15",
                    clip_on=False)
    return image


def _labels(arrays, rows):
    ids = arrays["agent_ids"]
    return [f"Ziel {ids[rows[0]]}", *[f"ID {ids[agent]}" for agent in rows[1:]], "übrige"]


def _check_text(check):
    """Short verdict of the 1-cm plausibility check of one step (``None`` without a check)."""
    if check is None:
        return None, "0.4"
    confirmed = 0.5 <= check["ratio"] <= 2.0
    text = (f"{'✓' if confirmed else '⚠'} ID {check['person_id']}, Punkt {check['window_position']}: "
            f"Gradient {check['gradient_cm_per_cm']:.3f}, {100 * check['shift_m']:g} cm verschoben "
            f"{check['shifted_cm_per_cm']:.3f} cm/cm")
    return text, "tab:green" if confirmed else "tab:red"


def render_shares(path: Path, arrays, meta, view, neighbours, dpi):
    future, target, ids = meta["future_frames"], meta["target_index"], arrays["agent_ids"]
    steps = np.arange(1, future + 1)
    fig, axes = plt.subplots(2, 1, figsize=(13, 8.6), sharex=True)
    part = view.summary["movement"]
    own_window, own_older = part["window_share"][:, target], part["older_share"][:, target]
    bottom = np.zeros(future)
    for label, values, color in ((f"Ziel {ids[target]}: Fenster", own_window, TARGET_COLOR),
                                 (f"Ziel {ids[target]}: ältere Punkte", own_older, "#f3c29b"),
                                 ("alle Nachbarn", 1.0 - own_window - own_older, "#1f77b4")):
        axes[0].bar(steps, 100 * values, bottom=100 * bottom, color=color, edgecolor="white", linewidth=0.4,
                    label=label)
        bottom += values
    axes[0].set_ylim(0, 100)
    axes[0].set_title("gesamte Bewegung: die feste Trägheit (eigene letzte Bewegung) überwiegt", fontsize=10,
                      loc="left")
    part = view.summary["correction"]
    window, older = part["window_share"], part["older_share"]
    segments = [(f"ID {ids[agent]}", window[:, agent] + older[:, agent], color)
                for agent, color in zip(neighbours, NEIGHBOUR_COLORS)]
    total = window.sum(axis=1) + older.sum(axis=1) - window[:, target] - older[:, target]
    segments.append(("übrige Nachbarn", total - sum(values for _, values, _ in segments), "0.72"))
    bottom = np.zeros(future)
    for label, values, color in segments:
        axes[1].bar(steps, 100 * values, bottom=100 * bottom, color=color, edgecolor="white", linewidth=0.4,
                    label=label)
        bottom += values
    top = 100 * max(float(total.max()), 1e-6)
    by_step = {check["step"]: check for check in view.checks}
    for step in steps:
        verdict, color = _check_text(by_step.get(int(step)))
        if verdict is not None:
            axes[1].text(step, 100 * total[step - 1] + 0.04 * top, verdict[0], ha="center", fontsize=10, color=color)
    axes[1].set_ylim(0, 1.25 * top)
    axes[1].set_title("gelernte Korrektur, nur Nachbarn (Rest bis 100 % = Zielperson selbst) · "
                      "✓/⚠ = Gegenprobe mit 1 cm Verschiebung", fontsize=10, loc="left")
    for ax in axes:
        ax.set_ylabel("Anteil an diag(JᵀJ) [%]")
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    axes[-1].set_xticks(steps, [f"{s - 1}→{s}" for s in steps])
    axes[-1].set_xlabel("Schritt der Zielperson (Zeitpunkt → nächster Zeitpunkt, je 0,4 s)")
    fig.suptitle(f"{view.title} · Wer bestimmt den nächsten Schritt? (Mittel über alle Zukünfte)", fontsize=12)
    failed = [check["step"] for check in view.checks if not 0.5 <= check["ratio"] <= 2.0]
    footer = NOTE + ("  Nicht bestätigt: " + ", ".join(f"Schritt {step}" for step in failed) if failed else "")
    fig.text(0.5, 0.01, footer, ha="center", fontsize=8, color="0.3")
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def render_grid(path: Path, arrays, meta, view, part, rows, others, norm, dpi):
    future, past = meta["future_frames"], meta["past_frames"]
    labels = _labels(arrays, rows)
    fig, axes = plt.subplots(3, 4, figsize=(15, 9.6), sharey=True)
    image = None
    for step, ax in enumerate(axes.flat[:future]):
        image = _draw_matrix(ax, window_matrix(view.summary, part, step, rows, others), step, past, norm, labels,
                             fontsize=6.5)
        ax.set_title(f"Schritt {step}→{step + 1}", fontsize=9)
        if step < future - 4:
            ax.set_xlabel("")
    for ax in axes.flat[future:]:
        ax.axis("off")
    fig.colorbar(image, ax=axes, shrink=0.6, label="cm Bewegungsänderung je cm Verschiebung")
    fig.suptitle(f"{view.title} · Acht-Punkte-Fenster vor jedem Schritt: {PARTS[part]}", fontsize=12)
    fig.text(0.45, 0.015, "Senkrechte Linie: links beobachtet, rechts vom Student vorhergesagt. " + NOTE,
             ha="center", fontsize=8, color="0.3")
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def _bounds(views, rows):
    """Camera around the target and the named neighbours, the same for every frame and variant."""
    points = np.concatenate([view.path[agent][view.path_valid[agent]] for view in views for agent in rows]
                            + [view.end[rows[0]] for view in views], axis=0)
    low, high = points.min(axis=0) - 1.0, points.max(axis=0) + 1.0
    centre, span = (low + high) / 2, np.maximum(high - low, (6.0, 3.0))
    return centre - span / 2, centre + span / 2


def _draw_map(ax, arrays, meta, view, part, step, rows, norm, bounds):
    past, target, ids = meta["past_frames"], meta["target_index"], arrays["agent_ids"]
    paths, valid = view.path, view.path_valid
    now = step + past - 1
    window = np.flatnonzero(view.summary["window"][step])
    weights = view.summary[part]["weights"][step]
    for agent in np.flatnonzero(arrays["context"].astype(bool)):
        if agent in rows:
            continue
        seen = valid[agent, : now + 1]
        ax.plot(*paths[agent, : now + 1][seen].T, color="0.75", lw=0.6, alpha=0.35, zorder=1)
        ax.scatter(*paths[agent, now], s=9, color="0.6", zorder=2)
    for agent, color in zip(rows, [TARGET_COLOR, *NEIGHBOUR_COLORS]):
        seen = valid[agent, : now + 1]
        ax.plot(*paths[agent, : now + 1][seen].T, color=color, lw=0.9, alpha=0.45, zorder=3)
        points = window[valid[agent, window]]
        sizes = 6 + 170 * np.clip(norm(np.maximum(gain(weights[agent, points]), norm.vmin)), 0, 1)
        ax.scatter(*paths[agent, points].T, s=sizes, color=color, edgecolor="black", linewidth=0.4, alpha=0.85,
                   zorder=5)
        label = "Ziel" if agent == target else "ID"
        ax.annotate(f"{label} {ids[agent]}", paths[agent, now], xytext=(5, 5), textcoords="offset points",
                    fontsize=7, color=color, fontweight="bold", zorder=7)
    real = arrays["future"][target][arrays["future_valid"][target].astype(bool)]
    ax.plot(*np.concatenate((arrays["past"][target, -1:], real)).T, "--", color="tab:green", lw=1.0, alpha=0.7,
            zorder=2)
    ax.annotate("", xy=view.end[target, step], xytext=paths[target, now],
                arrowprops={"arrowstyle": "-|>", "color": "black", "lw": 1.6, "mutation_scale": 11}, zorder=8)
    ax.plot(*arrays["past"][target, -1], marker="*", color="gold", mec="black", ms=12, zorder=9)
    ax.set_xlim(bounds[0][0], bounds[1][0])
    ax.set_ylim(bounds[0][1], bounds[1][1])
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.2)
    ax.tick_params(labelsize=7)
    ax.set_xlabel("x [m]", fontsize=8)
    ax.set_ylabel("y [m]", fontsize=8)
    ax.legend(handles=[Patch(color="0.6", label="weitere Personen"),
                       plt.Line2D([], [], ls="--", color="tab:green", label="echte Zukunft (nur Anzeige)"),
                       plt.Line2D([], [], marker="*", ls="", color="gold", mec="black", label="Anker t = 0")],
              fontsize=6.5, loc="lower left", framealpha=0.85)


def render_frame(path: Path, arrays, meta, view, part, step, rows, others, norm, bounds, check, dpi):
    past, dt, target = meta["past_frames"], meta["dt"], meta["target_index"]
    fig = plt.figure(figsize=(14, 6.2), dpi=dpi)
    grid = fig.add_gridspec(1, 2, width_ratios=(1.25, 1.0), left=0.05, right=0.78, bottom=0.14, top=0.86, wspace=0.18)
    _draw_map(fig.add_subplot(grid[0]), arrays, meta, view, part, step, rows, norm, bounds)
    summary = view.summary[part]
    shares = [f"Fenster {100 * summary['window_share'][step, agent]:.1f} % · "
              f"älter {100 * summary['older_share'][step, agent]:.1f} %" for agent in rows]
    shares.append(f"Fenster {100 * summary['window_share'][step, others].sum():.1f} % · "
                  f"älter {100 * summary['older_share'][step, others].sum():.1f} %")
    ax = fig.add_subplot(grid[1])
    image = _draw_matrix(ax, window_matrix(view.summary, part, step, rows, others), step, past, norm,
                         _labels(arrays, rows), annotate=shares, fontsize=8)
    ax.set_title("Gewicht jedes Punkts im Fenster", fontsize=10)
    colorbar_axis = fig.add_axes((0.915, 0.2, 0.01, 0.58))
    fig.colorbar(image, cax=colorbar_axis, label="cm je cm Verschiebung")
    observed = "beobachtet" if step == 0 else ("beobachtet + vorhergesagt" if step < past else "vorhergesagt")
    fig.suptitle(f"{view.title} · Schritt {step}→{step + 1} der Zielperson {arrays['agent_ids'][target]} "
                 f"(t = {step * dt:.1f} → {(step + 1) * dt:.1f} s) · {PARTS[part]} · Fenster: {observed}",
                 fontsize=10.5)
    verdict, color = _check_text(check)
    if verdict is not None:
        fig.text(0.5, 0.055, "Gegenprobe: " + verdict, ha="center", fontsize=8.5, color=color)
    fig.text(0.5, 0.02, f"Punktgröße und Farbe: Gewicht (Mittel über {len(arrays['modes'])} Zukünfte); "
             f"Karte und Pfeil: Zukunft {meta['fixed_index']}. " + NOTE, ha="center", fontsize=7.5, color="0.3")
    fig.savefig(path, dpi=dpi)
    fig.canvas.draw()
    frame = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return frame


def render_variant(folder: Path, arrays, meta, view, rows, neighbours, others, norm, bounds, dpi, duration_ms):
    (folder / "schritte").mkdir(parents=True, exist_ok=True)
    by_step = {check["step"] - 1: check for check in view.checks}
    render_shares(folder / "anteile_je_schritt.png", arrays, meta, view, neighbours, dpi)
    for part in PARTS:
        render_grid(folder / f"fenster_{part}.png", arrays, meta, view, part, rows, others, norm, dpi)
        frames = [Image.fromarray(render_frame(folder / "schritte" / f"{part}_schritt_{step + 1:02d}.png", arrays,
                                               meta, view, part, step, rows, others, norm, bounds,
                                               by_step.get(step), dpi))
                  for step in range(meta["future_frames"])]
        frames[0].save(folder / f"fenster_{part}.gif", save_all=True, append_images=frames[1:], loop=0,
                       optimize=True, duration=[duration_ms] * (len(frames) - 1) + [2 * duration_ms])


def render_comparison(path: Path, arrays, meta, views, dpi):
    """Neighbour shares, agreement of the window weights, path distance and memory share of A."""
    first, second = views["a"], views["b"]
    future, target = meta["future_frames"], meta["target_index"]
    steps = np.arange(1, future + 1)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), sharex=True)
    marked = False
    for view in (first, second):
        part = view.summary["correction"]
        share = 100 * (1.0 - part["window_share"][:, target] - part["older_share"][:, target])
        axes[0, 0].plot(steps, share, "o-", color=VARIANT_COLORS[view.key], label=view.title)
        failed = np.asarray([check["step"] for check in view.checks if not 0.5 <= check["ratio"] <= 2.0], int)
        if len(failed):
            axes[0, 0].plot(failed, share[failed - 1], "x", color="tab:red", ms=11, mew=2,
                            label=None if marked else "Gegenprobe nicht bestätigt")
            marked = True
    axes[0, 0].set_title("Anteil aller Nachbarn an der gelernten Korrektur [%]", fontsize=10, loc="left")
    window, correction = first.summary["window"], (first.summary["correction"], second.summary["correction"])
    axes[0, 1].plot(steps, neighbour_rank_correlation(*correction, window, target), "o-", color="0.2",
                    label="dieselben Personen wichtig? (Rangkorrelation)")
    axes[0, 1].plot(steps, window_overlap(*correction, window, exclude=target), "o--", color="0.5",
                    label="dieselben Personen und Punkte? (Überlappung)")
    axes[0, 1].set_ylim(0, 1.05)
    axes[0, 1].set_title("Stimmen A und B bei den Nachbarn überein? (1 = gleich)", fontsize=10, loc="left")
    distance = 100 * np.linalg.norm(first.end[target] - second.end[target], axis=-1)
    axes[1, 0].bar(steps, distance, color="0.55")
    axes[1, 0].set_title("Abstand der Zielbahnen A und B nach jedem Schritt [cm]", fontsize=10, loc="left")
    for part, style in (("correction", "-"), ("movement", "--")):
        older = 100 * first.summary[part]["older_share"].sum(axis=1)
        axes[1, 1].plot(steps, older, style, marker="o", color=VARIANT_COLORS["a"], label=PARTS[part])
    axes[1, 1].set_title("Variante A: Anteil der Punkte vor dem Fenster (Gedächtnis) [%]", fontsize=10, loc="left")
    for ax in axes.flat:
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7.5, frameon=False)
    for ax in axes[1]:
        ax.set_xticks(steps, [f"{s - 1}→{s}" for s in steps], fontsize=8)
        ax.set_xlabel("Schritt der Zielperson")
    fig.suptitle(f"Variante A gegen Variante B · Zielperson {arrays['agent_ids'][target]} "
                 "(Mittel über alle Zukünfte, Bahnen der festgelegten Zukunft)", fontsize=12)
    fig.text(0.5, 0.01, NOTE, ha="center", fontsize=8, color="0.3")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def render_all(output: Path, arrays, meta, views: dict, *, top_k: int = 6, dpi: int = 110, duration_ms: int = 1100):
    rows, neighbours, others = _row_setup(arrays, meta, list(views.values()), top_k)
    norm = _norm(views.values())
    bounds = _bounds(views.values(), rows)
    for view in views.values():
        render_variant(output / f"variante_{view.key}", arrays, meta, view, rows, neighbours, others, norm, bounds,
                       dpi, duration_ms)
    if len(views) == 2:
        render_comparison(output / "vergleich_a_b.png", arrays, meta, views, dpi)
    (output / "LIESMICH.txt").write_text(README, encoding="utf-8")
