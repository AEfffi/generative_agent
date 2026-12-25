"""Figures for the all-neighbour step influence: scene map + bars per step, three models.

Input: ``scene`` (observations, real future, ids, target) and ``results`` (one dict per model
from ``step_influence.physical_analysis`` plus predictions and a label). Nothing is
recomputed here, so any layout can be re-rendered from a stored bundle.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as path_effects  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from .step_influence import MODEL_COLORS, MODEL_KEYS, MODEL_NAMES, X_LIMITS, Y_LIMITS, top_senders  # noqa: E402

CMAP = plt.get_cmap("magma")
STATUS_TEXT = {"relevant": "plausibel und relevant", "rejected": "physikalisch verworfen",
               "below_threshold": "plausibel, unter Schwelle"}


def _forecast_segment(anchor, trajectory, step):
    prefix = np.concatenate((anchor[None], trajectory[:step]), axis=0)
    start = anchor if step == 0 else trajectory[step - 1]
    return prefix, np.stack((start, trajectory[step]), axis=0)


def scale_for(results, override_cm=None) -> float:
    """Shared colour/bar scale in metres: the strongest plausible relevant effect of any model and step."""
    if override_cm:
        return float(override_cm) / 100.0
    values = [np.nanmax(np.where(r["masks"]["relevant"], r["effects_m"], np.nan))
              for r in results.values() if np.isfinite(np.where(r["masks"]["relevant"], r["effects_m"], np.nan)).any()]
    return max(max(values, default=0.0), 1e-3)


def scene_view_bounds(scene):
    """Use explicit world bounds [xmin,xmax,ymin,ymax]; retain legacy defaults."""
    configured = scene.get("view_bounds")
    if configured is None:
        return (*X_LIMITS, *Y_LIMITS)
    values = np.asarray(configured, dtype=float)
    if values.shape != (4,) or not np.isfinite(values).all() or values[0] >= values[1] or values[2] >= values[3]:
        raise ValueError("view_bounds must be finite [xmin,xmax,ymin,ymax] with positive spans")
    return tuple(values)


def _draw_map(ax, scene, res, step, scale_m, model_color):
    past, future, future_valid = scene["past"], scene["future"], scene["future_valid"]
    target, context = scene["target"], scene["context"]
    predictions, masks = res["predictions"], res["masks"]
    norm = Normalize(0.0, scale_m)
    influences = np.where(masks["relevant"][step], res["effects_m"][step], np.nan)
    flagged = set(np.flatnonzero(masks["rejected"][step] & masks["meaningful"][step]).tolist())
    active = np.flatnonzero(masks["relevant"][step] & np.isfinite(influences))
    order = active[np.argsort(influences[active])[::-1]] if len(active) else active
    rank = {int(agent): position for position, agent in enumerate(order[:5], start=1)}
    arrows, active_set = set(order[:15].tolist()), set(active.tolist())
    starts = past[:, -1] if step == 0 else predictions[:, step - 1]
    for agent in range(len(past)):
        if agent == target or not context[agent]:
            continue
        prefix, segment = _forecast_segment(past[agent, -1], predictions[agent], step)
        ax.plot(*past[agent].T, color="0.70", lw=0.6, alpha=0.12, zorder=1)
        if len(prefix) > 1:
            ax.plot(*prefix.T, "--", color="0.70", lw=0.65, alpha=0.13, zorder=1)
        ax.plot(*segment.T, color="0.58", lw=0.55, alpha=0.26, zorder=2)
        ax.scatter(*starts[agent], s=10, color="0.56", edgecolor="0.25", linewidth=0.25, alpha=0.68, zorder=4)
        if agent in flagged:
            ax.scatter(*starts[agent], marker="x", s=26, color="tab:red", linewidth=0.9, alpha=0.62, zorder=5)
        if agent not in active_set:
            continue
        value = float(influences[agent])
        colour = CMAP(norm(value))
        relative = float(np.sqrt(np.clip(value / scale_m, 0.0, 1.0)))
        ranked = agent in rank
        ax.plot(*segment.T, color=colour, lw=1.3 if ranked else 0.7 + 0.4 * relative,
                alpha=0.78 if ranked else 0.38 + 0.28 * relative, zorder=4)
        if ranked:
            ax.plot([starts[agent, 0], starts[target, 0]], [starts[agent, 1], starts[target, 1]], color=colour,
                    lw=0.5 + 1.0 * relative, alpha=0.16 + 0.48 * relative, zorder=2)
        ax.scatter(*starts[agent], s=40 if ranked else 14 + 16 * relative, color=colour, edgecolor="black",
                   linewidth=0.45 if ranked else 0.25, alpha=0.96 if ranked else 0.82, zorder=5)
        if agent in arrows:
            ax.annotate("", xy=segment[1], xytext=starts[agent],
                        arrowprops={"arrowstyle": "-|>", "color": colour, "lw": 1.5 if ranked else 0.85,
                                    "alpha": 0.92 if ranked else 0.6, "mutation_scale": 9 if ranked else 6,
                                    "shrinkA": 5 if ranked else 3, "shrinkB": 0}, zorder=6)
        if ranked:
            ax.annotate(str(rank[agent]), xy=starts[agent], ha="center", va="center", fontsize=6.5,
                        fontweight="bold", color="white",
                        path_effects=[path_effects.withStroke(linewidth=1.2, foreground="black")],
                        bbox={"boxstyle": "circle,pad=0.2", "facecolor": colour, "alpha": 0.95,
                              "edgecolor": "black", "linewidth": 0.5}, zorder=7)
    anchor = past[target, -1:]
    observed = future[target, : step + 1][future_valid[target, : step + 1]]
    ax.plot(*past[target].T, "o-", color="black", lw=2.0, ms=2.6, zorder=8)
    ax.plot(*np.concatenate((anchor, observed), axis=0).T, "o-", color="tab:green", lw=2.0, ms=2.6, zorder=8)
    ax.plot(*np.concatenate((anchor, predictions[target, : step + 1]), axis=0).T, "o-", color=model_color,
            lw=2.3, ms=3.0, zorder=9)
    ax.plot(*anchor[0], marker="*", color="gold", mec="black", ms=12, zorder=10)
    bounds = scene_view_bounds(scene)
    ax.set_xlim(*bounds[:2])
    ax.set_ylim(*bounds[2:])
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.2)
    ax.tick_params(labelsize=7)
    ax.set_xlabel("x [m]", fontsize=8)
    return rank


def _draw_bars(ax, res, scene, step, top_k, xmax_cm, floor_cm, scale_m):
    entries = top_senders(res, step, top_k)
    norm = Normalize(0.0, scale_m)
    ids, distance = scene["agent_ids"], res["geometry"]["distance_m"]
    log = floor_cm is not None
    for row, entry in enumerate(entries):
        cm = 100.0 * entry["effect_m"]
        style = {"relevant": {"facecolor": CMAP(norm(entry["effect_m"])), "edgecolor": "black", "hatch": None},
                 "rejected": {"facecolor": "#e9e9e9", "edgecolor": "tab:red", "hatch": "////"},
                 "below_threshold": {"facecolor": "#cfdcee", "edgecolor": "0.4", "hatch": None}}[entry["status"]]
        left = floor_cm if log else 0.0
        ax.barh(row, max(cm - left, 1e-9), left=left, height=0.72, linewidth=0.8, **style)
        ax.text(max(cm, left) * (1.08 if log else 1.0) + (0 if log else 0.01 * xmax_cm), row, f"{cm:.2f} cm",
                va="center", ha="left", fontsize=7.5, color="0.15")
    ax.set_yticks(range(len(entries)))
    ax.set_yticklabels([f"ID {int(ids[e['agent']])} · d {distance[step, e['agent']]:.1f} m" for e in entries], fontsize=7.5)
    ax.invert_yaxis()
    if log:
        ax.set_xscale("log")
        ax.set_xlim(floor_cm, xmax_cm * 3.0)
    else:
        ax.set_xlim(0.0, xmax_cm * 1.25)
    ax.set_ylim(top_k - 0.4, -0.7)
    ax.grid(axis="x", alpha=0.25)
    ax.tick_params(axis="x", labelsize=7)
    ax.set_xlabel("Effekt auf die Zielbewegung [cm]" + (" (logarithmisch)" if log else ""), fontsize=8)
    if not entries:
        ax.text(0.5, 0.5, "kein gemessener Sender", transform=ax.transAxes, ha="center", va="center", color="0.4")


def _info_text(res, scene, step):
    masks, geometry = res["masks"], res["geometry"]
    movement = float(geometry["target_step_distance_m"][step])
    collective = float(res["collective_m"][step]) if np.isfinite(res["collective_m"][step]) else np.nan
    rejected = masks["rejected"][step]
    flagged = int((rejected & masks["meaningful"][step]).sum())
    line = f"Zielbewegung {100 * movement:.1f} cm"
    if np.isfinite(collective):
        share = f" ({100 * collective / movement:.1f} %)" if movement > 1e-9 else ""
        line += f"  ·  alle Nachbarn aus: Δ {100 * collective:.2f} cm{share}"
    count = (f"plausibel relevant: {int(masks['relevant'][step].sum())}  ·  verworfen: {int(rejected.sum())} "
             f"(davon {flagged} über Schwelle)  ·  gemessene Sender: {int(res['direct'][step].sum())}")
    return line + "\n" + count


def _bar_scale(results, top_k, log_axis):
    top = [100.0 * entry["effect_m"] for res in results.values() for step in range(res["effects_m"].shape[0])
           for entry in top_senders(res, step, top_k)]
    positive = [value for value in top if value > 0]
    maximum = max(positive, default=1.0)
    floor = None
    if log_axis:
        floor = 10 ** np.floor(np.log10(max(min(positive, default=1e-3) * 0.5, 1e-6)))
    return maximum, floor


def render_step(path: Path, step: int, scene: dict, results: dict, *, scale_m: float, top_k: int = 8,
                log_axis: bool = False, banner: str = "", dpi: int = 100, bar_scale=None):
    keys = [key for key in MODEL_KEYS if key in results]
    xmax_cm, floor_cm = bar_scale or _bar_scale(results, top_k, log_axis)
    fig = plt.figure(figsize=(7.0 * len(keys) + 0.9, 9.8), dpi=dpi)
    grid = fig.add_gridspec(3, len(keys) + 1, width_ratios=[1.0] * len(keys) + [0.035],
                            height_ratios=[3.0, 2.3, 0.7], wspace=0.34, hspace=0.32)
    dt, target = scene["dt"], scene["target"]
    for column, key in enumerate(keys):
        res = results[key]
        ax_map = fig.add_subplot(grid[0, column])
        _draw_map(ax_map, scene, res, step, scale_m, MODEL_COLORS[key])
        ax_map.set_title(f"{MODEL_NAMES[key]}\n{res['label']}", fontsize=10, color=MODEL_COLORS[key], fontweight="bold")
        if column == 0:
            ax_map.set_ylabel("y [m]", fontsize=8)
        ax_bar = fig.add_subplot(grid[1, column])
        _draw_bars(ax_bar, res, scene, step, top_k, xmax_cm, floor_cm, scale_m)
        ax_text = fig.add_subplot(grid[2, column])
        ax_text.set_axis_off()
        ax_text.text(0.0, 0.95, _info_text(res, scene, step), va="top", ha="left", fontsize=8.2, color="0.15",
                     linespacing=1.5)
    colour_ax = fig.add_subplot(grid[0, len(keys)])
    scalar = plt.cm.ScalarMappable(norm=Normalize(0.0, scale_m), cmap=CMAP)
    scalar.set_array([])
    fig.colorbar(scalar, cax=colour_ax, label="Bewegungseffekt Δ [cm]",
                 format=FuncFormatter(lambda value, _: f"{100.0 * value:.2f}"))
    fig.suptitle(f"Welche Nachbarn verändern die nächste Bewegung? · {scene['title']} · Zielperson ID "
                 f"{int(scene['agent_ids'][target])} · Schritt {step + 1}/{scene['horizon']} "
                 f"({dt * step:.1f}–{dt * (step + 1):.1f} s)", fontsize=13, y=0.985)
    handles = [
        Line2D([0], [0], color="black", marker="o", ms=4, lw=2, label="Zielperson: Beobachtung"),
        Line2D([0], [0], color="tab:green", marker="o", ms=4, lw=2, label="Zielperson: echte Zukunft"),
        Line2D([0], [0], color="0.4", marker="o", ms=4, lw=2, label="Zielperson: Modellpfad (Modellfarbe)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=CMAP(0.7), markeredgecolor="black", ms=7,
               label="Karte: Top-5 plausibel relevant (Zahl = Rang)"),
        Line2D([0], [0], marker="x", color="tab:red", ms=6, linestyle="none", label="rotes ×: verworfene Rohkante"),
        Patch(facecolor="#e9e9e9", edgecolor="tab:red", hatch="////", label="Balken schraffiert: physikalisch verworfen"),
        Patch(facecolor="#cfdcee", edgecolor="0.4", label="Balken blass: plausibel, unter Schwelle"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.045))
    fig.text(0.5, 0.008, banner, ha="center", va="bottom", fontsize=8, color="#a33", wrap=True)
    fig.subplots_adjust(left=0.045, right=0.955, top=0.92, bottom=0.125)
    fig.savefig(path, dpi=dpi)
    fig.canvas.draw()
    frame = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return frame


def render_overview(path: Path, scene: dict, results: dict, *, scale_m: float, banner: str = "", senders_shown: int = 12):
    """All twelve steps at once: sender x step effect map per model and the strongest edge per step."""
    keys = [key for key in MODEL_KEYS if key in results]
    steps, dt = scene["horizon"], scene["dt"]
    fig, axes = plt.subplots(2, len(keys), figsize=(7.0 * len(keys), 10.2), gridspec_kw={"height_ratios": [2.6, 1.0]})
    axes = np.asarray(axes).reshape(2, len(keys))
    image = None
    for column, key in enumerate(keys):
        res = results[key]
        relevant = np.where(res["masks"]["relevant"], res["effects_m"], np.nan)
        strength = np.nanmax(np.where(np.isfinite(relevant), relevant, -1.0), axis=0)
        if not (strength > 0).any():
            strength = np.nanmax(np.where(np.isfinite(res["effects_m"]), res["effects_m"], -1.0), axis=0)
        senders = [int(a) for a in np.argsort(strength)[::-1][:senders_shown] if strength[a] > 0]
        matrix = np.full((max(len(senders), 1), steps), np.nan)
        for row, agent in enumerate(senders):
            matrix[row] = res["effects_m"][:, agent]
        top = axes[0, column]
        image = top.imshow(100 * matrix, aspect="auto", cmap=CMAP, interpolation="nearest",
                           norm=Normalize(0.0, 100 * scale_m), extent=(0.5, steps + 0.5, len(matrix) - 0.5, -0.5))
        for row, agent in enumerate(senders):
            for step in range(steps):
                if res["masks"]["relevant"][step, agent]:
                    top.text(step + 1, row, "•", ha="center", va="center", color="white", fontsize=9)
        top.set_yticks(range(len(senders)))
        top.set_yticklabels([f"ID {int(scene['agent_ids'][a])}" for a in senders], fontsize=8)
        top.set_xticks(range(1, steps + 1))
        top.set_title(f"{MODEL_NAMES[key]} · {res['label']}", fontsize=10, color=MODEL_COLORS[key], fontweight="bold",
                      loc="left")
        top.grid(False)
        bottom = axes[1, column]
        x = np.arange(1, steps + 1)
        strongest = np.array([np.nanmax(r) if np.isfinite(r).any() else 0.0 for r in relevant])
        bottom.plot(x, 100 * strongest, "o-", color=MODEL_COLORS[key], lw=2, label="stärkste plausible Einzelkante")
        if np.isfinite(res["collective_m"]).any():
            bottom.plot(x, 100 * res["collective_m"], "o--", color=MODEL_COLORS[key], lw=1.2, alpha=0.7,
                        label="alle Nachbarn aus")
        bottom.set_xticks(x)
        bottom.set_xticklabels([f"{dt * s:.1f}" for s in range(steps)], fontsize=7)
        bottom.set_xlabel("Schrittbeginn [s]", fontsize=8)
        bottom.set_ylabel("Δ [cm]", fontsize=8)
        bottom.set_ylim(bottom=0)
        bottom.grid(alpha=0.25)
        bottom.legend(fontsize=7.5, loc="upper left")
    fig.colorbar(image, ax=axes[0, :], label="Effekt auf die Zielbewegung [cm]", fraction=0.018, pad=0.01)
    fig.suptitle(f"Nachbareinfluss je Schritt · {scene['title']} · Zielperson ID {int(scene['agent_ids'][scene['target']])}"
                 "  (• = physikalisch plausibel und relevant · weiß = nicht gemessen)", fontsize=12, y=0.995)
    fig.text(0.5, 0.005, banner, ha="center", va="bottom", fontsize=8, color="#a33")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
