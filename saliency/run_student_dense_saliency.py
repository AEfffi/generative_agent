#!/usr/bin/env python
"""Student-Saliency fuer mehrere dichte Multi-Agent-Anker erzeugen."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
MOFLOW_OFFICIAL = ROOT / "moflow_official"
for import_root in (ROOT, MOFLOW_OFFICIAL):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from data.dataloader_juelich import seq_collate_juelich  # noqa: E402

from saliency.plotting import _plot_aggregate, _plot_sample  # noqa: E402
from saliency.predict import (  # noqa: E402
    _analyse_sample,
    _leave_one_agent_out_target_effects,
    _leave_one_target_edge_out_effects,
)
from saliency.runtime import _load_runtime, _to_device  # noqa: E402
from saliency.teacher_vector_field import (  # noqa: E402
    _model_scene_result,
    select_dense_close_encounters,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--run-config", default="auto")
    parser.add_argument("--data-dir", default="data/interim/moflow_bi")
    parser.add_argument("--subset", default="bi")
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "mps"), default="auto"
    )
    parser.add_argument(
        "--output", default="outputs/student_dense_saliency"
    )
    parser.add_argument("--anchor-count", type=int, default=3)
    parser.add_argument("--anchor-gap-steps", type=int, default=10)
    parser.add_argument("--min-scene-agents", type=int, default=10)
    parser.add_argument("--max-distance-m", type=float, default=0.6)
    parser.add_argument(
        "--selection", choices=("densest", "midpoint"), default="densest"
    )
    parser.add_argument("--time-fraction", type=float, default=0.5)
    parser.add_argument("--opposite-direction-cos", type=float, default=-0.3)
    parser.add_argument("--edge-margin-steps", type=int, default=2)
    parser.add_argument(
        "--physical-close-radius-m",
        type=float,
        default=1.0,
        help="Sehr nahe Agenten bleiben auch beim Auseinanderlaufen relevant.",
    )
    parser.add_argument(
        "--physical-min-closing-speed-mps", type=float, default=0.05
    )
    parser.add_argument(
        "--physical-closest-distance-m", type=float, default=1.0
    )
    parser.add_argument("--physical-ttc-horizon-s", type=float, default=4.8)
    parser.add_argument("--display-min-effect-cm", type=float, default=0.1)
    parser.add_argument(
        "--display-min-effect-fraction",
        type=float,
        default=0.005,
        help="Mindestanteil des Effekts an der aktuellen Ziel-Schrittweite.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dpi", type=int, default=160)
    return parser.parse_args()


def _plot_agent_ranking(
    rows: list[dict[str, object]], output: Path, dpi: int
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    target_row = next(row for row in rows if bool(row["is_target"]))
    selected = sorted(
        (row for row in rows if not bool(row["is_target"])),
        key=lambda row: float(row["saliency_rms"]),
        reverse=True,
    )[:15]
    selected.reverse()
    labels = [f"ID {int(row['agent_id'])}" for row in selected]
    values = [float(row["saliency_rms"]) for row in selected]
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    ax.barh(labels, values, color="tab:blue", alpha=0.85)
    ax.set_xlabel("RMS-Gradient der Zielvorhersage zum Nachbar-Input")
    ax.set_title(
        "Stärkste Nachbar-Sensitivitäten des Studenten\n"
        f"Eigenhistorie der Zielperson: {float(target_row['saliency_rms']):.4f}"
    )
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_step_influence_heatmap(
    values: np.ndarray,
    agent_ids: np.ndarray,
    selected_agents: list[int],
    output: Path,
    dpi: int,
    *,
    label: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not selected_agents:
        return
    shown = np.asarray(selected_agents[:15], dtype=np.int64)
    matrix = values[:, shown].T
    fig, ax = plt.subplots(figsize=(10.5, 6.5))
    image = ax.imshow(matrix, aspect="auto", cmap="magma", interpolation="nearest")
    ax.set_yticks(np.arange(len(shown)))
    ax.set_yticklabels([f"ID {int(agent_ids[index])}" for index in shown])
    ax.set_xticks(np.arange(values.shape[0]))
    ax.set_xticklabels([f"{0.4 * (step + 1):.1f}" for step in range(values.shape[0])])
    ax.set_xlabel("Vorhersagezeit [s]")
    ax.set_title(label)
    fig.colorbar(image, ax=ax, label="Einflussstaerke")
    fig.tight_layout()
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _direct_target_sender_mask(
    attention_by_step: np.ndarray,
    target_index: int,
    *,
    minimum_attention: float = 1e-8,
) -> np.ndarray:
    """Mark sender agents that the target directly attends to per step."""

    attention = np.asarray(attention_by_step, dtype=np.float64)
    if attention.ndim != 2:
        raise ValueError(
            "attention_by_step must have shape [future_step, sender], got "
            f"{attention.shape}"
        )
    if not 0 <= target_index < attention.shape[1]:
        raise ValueError("target_index is outside the sender dimension")
    direct = np.isfinite(attention) & (attention > minimum_attention)
    direct[:, target_index] = False
    return direct


def _forecast_step_geometry(
    anchor: np.ndarray,
    trajectory: np.ndarray,
    step: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Separate the shared rollout prefix from one current movement step."""

    anchor = np.asarray(anchor, dtype=np.float64)
    trajectory = np.asarray(trajectory, dtype=np.float64)
    if anchor.shape != (2,) or trajectory.ndim != 2 or trajectory.shape[1] != 2:
        raise ValueError("anchor and trajectory must have shapes [2] and [F,2]")
    if not 0 <= step < len(trajectory):
        raise ValueError("step is outside the forecast trajectory")
    prefix = np.concatenate((anchor[None], trajectory[:step]), axis=0)
    start = anchor if step == 0 else trajectory[step - 1]
    current_segment = np.stack((start, trajectory[step]), axis=0)
    return prefix, current_segment


def _target_pair_step_geometry(
    past: np.ndarray,
    trajectory: np.ndarray,
    target_index: int,
    *,
    dt_seconds: float = 0.4,
    ttc_horizon_s: float = 4.8,
) -> dict[str, np.ndarray]:
    """Return causal pair geometry at the beginning of every future step."""

    past = np.asarray(past, dtype=np.float64)
    trajectory = np.asarray(trajectory, dtype=np.float64)
    if past.ndim != 3 or past.shape[-1] != 2:
        raise ValueError("past must have shape [agent,past_step,2]")
    if trajectory.ndim != 3 or trajectory.shape[:1] != past.shape[:1] or trajectory.shape[-1] != 2:
        raise ValueError("trajectory must have shape [agent,future_step,2]")
    if past.shape[1] < 2:
        raise ValueError("at least two past positions are required")
    if not 0 <= target_index < len(past):
        raise ValueError("target_index is outside the agent dimension")
    if not np.isfinite(dt_seconds) or dt_seconds <= 0:
        raise ValueError("dt_seconds must be positive and finite")
    if not np.isfinite(ttc_horizon_s) or ttc_horizon_s <= 0:
        raise ValueError("ttc_horizon_s must be positive and finite")

    anchors = past[:, -1]
    rollout = np.concatenate((anchors[:, None], trajectory), axis=1)
    starts = rollout[:, :-1]
    ends = rollout[:, 1:]
    velocities = np.empty_like(starts)
    velocities[:, 0] = (past[:, -1] - past[:, -2]) / dt_seconds
    if trajectory.shape[1] > 1:
        velocities[:, 1:] = (
            rollout[:, 1:-1] - rollout[:, :-2]
        ) / dt_seconds

    starts_by_step = np.swapaxes(starts, 0, 1)
    velocities_by_step = np.swapaxes(velocities, 0, 1)
    relative_position = (
        starts_by_step - starts_by_step[:, target_index : target_index + 1]
    )
    relative_velocity = (
        velocities_by_step
        - velocities_by_step[:, target_index : target_index + 1]
    )
    distance = np.linalg.norm(relative_position, axis=-1)
    relative_speed_sq = np.sum(relative_velocity**2, axis=-1)
    dot = np.sum(relative_position * relative_velocity, axis=-1)
    closing_speed = -dot / np.maximum(distance, 1e-6)
    raw_ttc = -dot / np.maximum(relative_speed_sq, 1e-6)
    clipped_ttc = np.clip(raw_ttc, 0.0, ttc_horizon_s)
    closest_offset = (
        relative_position + clipped_ttc[..., None] * relative_velocity
    )
    closest_distance = np.linalg.norm(closest_offset, axis=-1)
    approaching_ttc = np.where(closing_speed > 0.0, clipped_ttc, np.nan)
    target_step_distance = np.linalg.norm(
        ends[target_index] - starts[target_index], axis=-1
    )
    return {
        "distance_m": distance,
        "closing_speed_mps": closing_speed,
        "ttc_s": approaching_ttc,
        "closest_distance_m": closest_distance,
        "target_step_distance_m": target_step_distance,
    }


def _physical_sender_masks(
    direct_mask: np.ndarray,
    target_step_effect_m: np.ndarray,
    pair_geometry: dict[str, np.ndarray],
    *,
    close_radius_m: float = 1.0,
    min_closing_speed_mps: float = 0.05,
    closest_distance_m: float = 1.0,
    ttc_horizon_s: float = 4.8,
    minimum_effect_m: float = 0.001,
    minimum_effect_fraction: float = 0.005,
) -> dict[str, np.ndarray]:
    """Split raw model edges into plausible, relevant and rejected edges."""

    direct = np.asarray(direct_mask, dtype=bool)
    effects = np.asarray(target_step_effect_m, dtype=np.float64)
    if direct.shape != effects.shape:
        raise ValueError("direct_mask and target_step_effect_m must match")
    for name in (
        "distance_m",
        "closing_speed_mps",
        "ttc_s",
        "closest_distance_m",
    ):
        if np.asarray(pair_geometry[name]).shape != direct.shape:
            raise ValueError(f"pair_geometry[{name!r}] must match direct_mask")
    target_step_distance = np.asarray(
        pair_geometry["target_step_distance_m"], dtype=np.float64
    )
    if target_step_distance.shape != (direct.shape[0],):
        raise ValueError("target_step_distance_m must have shape [future_step]")
    positive_values = (
        close_radius_m,
        min_closing_speed_mps,
        closest_distance_m,
        ttc_horizon_s,
        minimum_effect_m,
    )
    if not np.isfinite(positive_values).all() or any(
        value < 0 for value in positive_values
    ):
        raise ValueError("physical thresholds must be finite and non-negative")
    if not np.isfinite(minimum_effect_fraction) or minimum_effect_fraction < 0:
        raise ValueError("minimum_effect_fraction must be finite and non-negative")

    distance = np.asarray(pair_geometry["distance_m"], dtype=np.float64)
    closing = np.asarray(
        pair_geometry["closing_speed_mps"], dtype=np.float64
    )
    ttc = np.asarray(pair_geometry["ttc_s"], dtype=np.float64)
    closest = np.asarray(
        pair_geometry["closest_distance_m"], dtype=np.float64
    )
    very_close = distance <= close_radius_m
    approaching_encounter = (
        (closing >= min_closing_speed_mps)
        & np.isfinite(ttc)
        & (ttc <= ttc_horizon_s)
        & (closest <= closest_distance_m)
    )
    physically_plausible = direct & (very_close | approaching_encounter)
    threshold = np.maximum(
        minimum_effect_m,
        minimum_effect_fraction * target_step_distance,
    )[:, None]
    meaningful = np.isfinite(effects) & (effects >= threshold)
    relevant = physically_plausible & meaningful
    rejected = direct & np.isfinite(effects) & ~physically_plausible
    return {
        "physically_plausible": physically_plausible,
        "meaningful": meaningful,
        "relevant": relevant,
        "rejected": rejected,
        "very_close": direct & very_close,
        "approaching_encounter": direct & approaching_encounter,
        "effect_threshold_m": np.broadcast_to(threshold, direct.shape).copy(),
    }


def _plot_step_influence_gif(
    result: dict[str, object],
    agent_ids: np.ndarray,
    selected_mode: int,
    target_step_effect_m: np.ndarray,
    attention_by_step: np.ndarray,
    output: Path,
    *,
    pair_geometry: dict[str, np.ndarray] | None = None,
    sender_masks: dict[str, np.ndarray] | None = None,
    partner_agent_id: int | None = None,
    x_limits: tuple[float, float] | None = None,
    y_limits: tuple[float, float] | None = None,
    duration_ms: int = 700,
    dpi: int = 105,
    method_label: str | None = None,
) -> None:
    """Animate direct sender-to-target effects for one fixed target."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as path_effects
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter
    from PIL import Image

    past = np.asarray(result["past"], dtype=np.float64)
    future = np.asarray(result["future"], dtype=np.float64)
    predictions = np.asarray(result["predictions"], dtype=np.float64)
    target = int(result["agent_index"])
    steps = predictions.shape[2]
    direct_mask = _direct_target_sender_mask(attention_by_step, target)
    if target_step_effect_m.shape != direct_mask.shape:
        raise ValueError(
            "target_step_effect_m and attention_by_step must have identical "
            f"shape, got {target_step_effect_m.shape} and {direct_mask.shape}"
        )
    shown_values = np.where(direct_mask, target_step_effect_m, np.nan)
    if pair_geometry is None:
        pair_geometry = _target_pair_step_geometry(
            past,
            predictions[selected_mode],
            target,
        )
    if sender_masks is None:
        sender_masks = _physical_sender_masks(
            direct_mask,
            shown_values,
            pair_geometry,
        )
    relevant_mask = np.asarray(sender_masks["relevant"], dtype=bool)
    rejected_mask = np.asarray(sender_masks["rejected"], dtype=bool)
    meaningful_mask = np.asarray(sender_masks["meaningful"], dtype=bool)
    if any(
        mask.shape != direct_mask.shape
        for mask in (relevant_mask, rejected_mask, meaningful_mask)
    ):
        raise ValueError("sender masks must match attention_by_step")
    ranked_values = np.where(relevant_mask, shown_values, np.nan)
    flagged_mask = rejected_mask & meaningful_mask
    focus_agents = {target}
    for step in range(steps):
        active = np.flatnonzero(
            relevant_mask[step] & np.isfinite(ranked_values[step])
        )
        focus_agents.update(
            active[np.argsort(ranked_values[step, active])[::-1][:5]].tolist()
        )
        flagged = np.flatnonzero(flagged_mask[step])
        focus_agents.update(
            flagged[np.argsort(shown_values[step, flagged])[::-1][:5]].tolist()
        )
    focus = np.asarray(sorted(focus_agents), dtype=np.int64)
    finite_points = np.concatenate(
        (
            past[target].reshape(-1, 2),
            past[focus, -1:].reshape(-1, 2),
            future[target].reshape(-1, 2),
            predictions[selected_mode, focus].reshape(-1, 2),
        ),
        axis=0,
    )
    finite_points = finite_points[np.isfinite(finite_points).all(axis=-1)]
    minimum = finite_points.min(axis=0) - 0.7
    maximum = finite_points.max(axis=0) + 0.7
    if x_limits is not None:
        x_min, x_max = (float(value) for value in x_limits)
        if not np.isfinite((x_min, x_max)).all() or x_min >= x_max:
            raise ValueError("x_limits muss zwei steigende endliche Werte enthalten.")
        minimum[0] = x_min
        maximum[0] = x_max
    if y_limits is not None:
        y_min, y_max = (float(value) for value in y_limits)
        if not np.isfinite((y_min, y_max)).all() or y_min >= y_max:
            raise ValueError("y_limits muss zwei steigende endliche Werte enthalten.")
        minimum[1] = y_min
        maximum[1] = y_max
    scale_max = max(
        float(np.nanmax(ranked_values))
        if np.isfinite(ranked_values).any()
        else 0.0,
        1e-3,
    )
    norm = Normalize(0.0, scale_max)
    cmap = plt.get_cmap("magma")
    frames: list[Image.Image] = []
    for step in range(steps):
        fig = plt.figure(figsize=(14, 9), dpi=dpi)
        grid = fig.add_gridspec(
            2,
            2,
            width_ratios=(30, 1.15),
            height_ratios=(7.0, 1.15),
            wspace=0.08,
            hspace=0.10,
        )
        ax = fig.add_subplot(grid[0, 0])
        colour_ax = fig.add_subplot(grid[0, 1])
        info_ax = fig.add_subplot(grid[1, :])
        info_ax.set_axis_off()
        info_ax.set_xlim(0.0, 1.0)
        info_ax.set_ylim(0.0, 1.0)
        influences = ranked_values[step]
        raw_influences = shown_values[step]
        attention = attention_by_step[step]
        active = np.flatnonzero(relevant_mask[step] & np.isfinite(influences))
        rejected = np.flatnonzero(flagged_mask[step])
        top = (
            active[np.argsort(influences[active])[::-1][:5]]
            if len(active)
            else np.empty(0, dtype=np.int64)
        )
        motion_arrow_agents = set(
            active[np.argsort(influences[active])[::-1][:15]].tolist()
        )
        active_agents = set(active.tolist())
        rejected_agents = set(rejected.tolist())
        rank_by_agent = {
            int(agent_index): rank
            for rank, agent_index in enumerate(top, start=1)
        }
        start_positions = (
            past[:, -1]
            if step == 0
            else predictions[selected_mode, :, step - 1]
        )
        target_start = start_positions[target]
        # Every agent remains visible at its current rollout position.  The
        # shared prefix is neutral context; only movement and interaction in
        # this one physical step receive the measured effect colour.
        for agent_index in range(len(past)):
            if agent_index == target:
                continue
            previous_path, current_segment = _forecast_step_geometry(
                past[agent_index, -1],
                predictions[selected_mode, agent_index],
                step,
            )
            ax.plot(
                *past[agent_index].T,
                color="0.70",
                lw=0.6,
                alpha=0.12,
                zorder=1,
            )
            if len(previous_path) > 1:
                ax.plot(
                    *previous_path.T,
                    "--",
                    color="0.70",
                    lw=0.65,
                    alpha=0.13,
                    zorder=1,
                )
            if np.isfinite(current_segment).all():
                ax.plot(
                    *current_segment.T,
                    color="0.58",
                    lw=0.55,
                    alpha=0.26,
                    zorder=2,
                )
            agent_end = current_segment[1]
            if np.isfinite(start_positions[agent_index]).all():
                ax.scatter(
                    *start_positions[agent_index],
                    s=12,
                    color="0.56",
                    edgecolor="0.25",
                    linewidth=0.25,
                    alpha=0.68,
                    zorder=4,
                )
            if agent_index in rejected_agents:
                ax.scatter(
                    *start_positions[agent_index],
                    marker="x",
                    s=30,
                    color="tab:red",
                    linewidth=0.9,
                    alpha=0.62,
                    zorder=5,
                )
            if agent_index in active_agents:
                value = float(influences[agent_index])
                colour = cmap(norm(value))
                relative_effect = float(
                    np.sqrt(np.clip(value / scale_max, 0.0, 1.0))
                )
                is_ranked = agent_index in rank_by_agent
                ax.plot(
                    *current_segment.T,
                    color=colour,
                    lw=1.35 if is_ranked else 0.75 + 0.45 * relative_effect,
                    alpha=0.78 if is_ranked else 0.38 + 0.28 * relative_effect,
                    zorder=4,
                )
                if is_ranked:
                    ax.plot(
                        [start_positions[agent_index, 0], target_start[0]],
                        [start_positions[agent_index, 1], target_start[1]],
                        color=colour,
                        lw=0.55 + 1.05 * relative_effect,
                        alpha=0.16 + 0.48 * relative_effect,
                        zorder=2,
                    )
                ax.scatter(
                    *start_positions[agent_index],
                    s=46 if is_ranked else 17 + 18 * relative_effect,
                    color=colour,
                    edgecolor="black",
                    linewidth=0.45 if is_ranked else 0.25,
                    alpha=0.96 if is_ranked else 0.82,
                    zorder=5,
                )
                if (
                    agent_index in motion_arrow_agents
                    and np.isfinite(agent_end).all()
                ):
                    ax.annotate(
                        "",
                        xy=agent_end,
                        xytext=start_positions[agent_index],
                        arrowprops={
                            "arrowstyle": "-|>",
                            "color": colour,
                            "lw": 1.6 if is_ranked else 0.9,
                            "alpha": 0.92 if is_ranked else 0.62,
                            "mutation_scale": 10 if is_ranked else 7,
                            "shrinkA": 6 if is_ranked else 3,
                            "shrinkB": 0,
                        },
                        zorder=6,
                    )
                if is_ranked:
                    ax.annotate(
                        str(rank_by_agent[agent_index]),
                        xy=start_positions[agent_index],
                        xytext=(0, 0),
                        textcoords="offset points",
                        ha="center",
                        va="center",
                        fontsize=7.0,
                        fontweight="bold",
                        color="white",
                        path_effects=[
                            path_effects.withStroke(
                                linewidth=1.25, foreground="black"
                            )
                        ],
                        bbox={
                            "boxstyle": "circle,pad=0.22",
                            "facecolor": colour,
                            "alpha": 0.95,
                            "edgecolor": "black",
                            "linewidth": 0.55,
                        },
                        zorder=7,
                    )

        anchor = past[target, -1:]
        ax.plot(
            *past[target].T,
            "o-",
            color="black",
            lw=2.2,
            ms=3.0,
            label=f"Zielperson ID {int(agent_ids[target])}: Beobachtung",
            zorder=8,
        )
        ax.plot(
            *np.concatenate((anchor, future[target, : step + 1]), axis=0).T,
            "o-", color="tab:green", lw=2.2, ms=3.0,
            label="Zielperson: echte Zukunft", zorder=8,
        )
        ax.plot(
            *np.concatenate(
                (anchor, predictions[selected_mode, target, : step + 1]),
                axis=0,
            ).T,
            "o-", color="tab:orange", lw=2.4, ms=3.2,
            label=f"Zielperson: Szenenmodus {selected_mode}", zorder=9,
        )
        ax.plot(*anchor[0], marker="*", color="gold", mec="black", ms=13, zorder=10)
        ax.set_xlim(minimum[0], maximum[0])
        ax.set_ylim(minimum[1], maximum[1])
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.2)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        method_text = f" · {method_label}" if method_label else ""
        ax.set_title(
            f"Zielperson ID {int(agent_ids[target])}{method_text} · "
            f"direkte Agenteneinflüsse · "
            f"Schritt {0.4 * step:.1f}–{0.4 * (step + 1):.1f} s\n"
            "Farbe/Zahl: physikalisch plausible relevante Kante · "
            "rotes ×: verworfene Rohmodellkante",
            fontsize=11,
        )
        legend_handles, legend_labels = ax.get_legend_handles_labels()
        legend_handles.extend(
            (
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="none",
                    markerfacecolor="0.56",
                    markeredgecolor="0.25",
                    markersize=4,
                ),
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="none",
                    markerfacecolor="0.55",
                    markeredgecolor="black",
                    markersize=6,
                ),
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="none",
                    markerfacecolor="0.55",
                    markeredgecolor="black",
                    markersize=4,
                ),
                Line2D(
                    [0],
                    [0],
                    marker="x",
                    color="tab:red",
                    markersize=5,
                    linestyle="none",
                ),
            )
        )
        legend_labels.extend(
            (
                "Alle Agenten: aktuelle Position",
                "Top 5 plausible relevante Effekte",
                "Weitere plausible relevante Effekte",
                "Rohmodellkante physikalisch verworfen",
            )
        )
        ax.legend(legend_handles, legend_labels, loc="upper left", fontsize=7.5)
        scalar = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        scalar.set_array([])
        fig.colorbar(
            scalar,
            cax=colour_ax,
            label="Bewegungseffekt Δ [cm]",
            format=FuncFormatter(lambda value, _: f"{100.0 * value:.2f}"),
        )
        info_ax.text(
            0.01,
            0.88,
            "D1–D5 · plausible Kante nur in diesem Schritt entfernt: Effekt auf Bewegung t−1→t",
            fontsize=9.0,
            fontweight="bold",
            color="0.15",
            va="top",
        )
        if len(top):
            badge_positions = np.linspace(0.09, 0.91, len(top))
            for rank, (agent_index, x_position) in enumerate(
                zip(top, badge_positions), start=1
            ):
                value = float(influences[agent_index])
                edge_attention = float(attention[agent_index])
                colour = cmap(norm(value))
                target_step_distance = float(
                    pair_geometry["target_step_distance_m"][step]
                )
                effect_fraction = (
                    value / target_step_distance
                    if target_step_distance > 1e-9
                    else np.nan
                )
                pair_distance = float(
                    pair_geometry["distance_m"][step, agent_index]
                )
                encounter_label = (
                    "sehr nah"
                    if bool(sender_masks["very_close"][step, agent_index])
                    else f"TTC {pair_geometry['ttc_s'][step, agent_index]:.1f} s"
                )
                info_ax.text(
                    float(x_position),
                    0.38,
                    f"D{rank}  ·  ID {int(agent_ids[agent_index])}\n"
                    f"Δ {100.0 * value:.2f} cm ({100.0 * effect_fraction:.1f} %)"
                    f"  ·  d {pair_distance:.2f} m\n"
                    f"{encounter_label}  ·  Attention {edge_attention:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8.0,
                    color="0.12",
                    bbox={
                        "boxstyle": "round,pad=0.38",
                        "facecolor": "white",
                        "alpha": 0.96,
                        "edgecolor": colour,
                        "linewidth": 1.35,
                    },
                )
        else:
            info_ax.text(
                0.5,
                0.38,
                "Keine physikalisch plausible relevante Agent→Ziel-Kante "
                "in diesem Schritt",
                ha="center",
                va="center",
                fontsize=8.5,
                color="0.35",
            )
        rejected_all = np.asarray(sender_masks["rejected"][step], dtype=bool)
        rejected_attention = float(
            np.nansum(np.where(rejected_all, attention, 0.0))
        )
        strongest_rejected = (
            int(rejected[np.nanargmax(raw_influences[rejected])])
            if len(rejected)
            else None
        )
        rejection_text = (
            f"Rohmodell verworfen: {int(rejected_all.sum())} Kanten "
            f"(Attention-Masse {rejected_attention:.2f}); "
            f"davon {len(rejected)} über Effektschwelle"
        )
        if strongest_rejected is not None:
            rejection_text += (
                f" · stärkste: ID {int(agent_ids[strongest_rejected])}, "
                f"Δ {100.0 * raw_influences[strongest_rejected]:.2f} cm"
            )
        info_ax.text(
            0.5,
            0.04,
            rejection_text,
            ha="center",
            va="bottom",
            fontsize=7.2,
            color="tab:red" if len(rejected) else "0.42",
        )
        fig.subplots_adjust(left=0.065, right=0.95, top=0.92, bottom=0.045)
        fig.canvas.draw()
        frame = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        frames.append(Image.fromarray(frame.copy()))
        plt.close(fig)

    output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        output,
        save_all=True,
        append_images=frames[1:],
        duration=[duration_ms] * (len(frames) - 1) + [2 * duration_ms],
        loop=0,
        optimize=True,
        disposal=2,
    )


def main() -> None:
    args = parse_args()
    config = {
        "model": {
            "checkpoint": args.checkpoint,
            "run_config": args.run_config,
            "device": args.device,
        },
        "data": {
            "directory": args.data_dir,
            "subset": args.subset,
            "split": args.split,
        },
        "vector_field": {"enabled": False},
    }
    runtime = _load_runtime(config)
    selections = select_dense_close_encounters(
        runtime,
        dt_seconds=0.4,
        count=args.anchor_count,
        min_anchor_gap_steps=args.anchor_gap_steps,
        min_scene_agents=args.min_scene_agents,
        max_distance_m=args.max_distance_m,
        opposite_direction_cos=args.opposite_direction_cos,
        edge_margin_steps=args.edge_margin_steps,
        time_fraction=args.time_fraction if args.selection == "midpoint" else None,
    )
    output_dir = Path(args.output).expanduser()
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_rows: list[dict[str, object]] = []
    step_csv_rows: list[dict[str, object]] = []
    target_maps: list[np.ndarray] = []
    summaries: list[dict[str, object]] = []
    primary_gif: Path | None = None
    settings = {
        "mode": "index",
        "future_steps": "all",
        "coordinates": "both",
        "method": "gradient",
        "normalization": "per_sample",
        "random_seed": args.seed,
        "capture_interactions": True,
    }
    for ordinal, selection in enumerate(selections, start=1):
        settings["agent_index"] = selection.target_agent_index
        scene_result, _, _ = _model_scene_result(
            runtime,
            selection,
            args.seed + selection.scene_index,
            "student",
        )
        scene_mode = int(scene_result["mode_indices"][0])
        settings["mode_index"] = scene_mode
        print(
            f"Anker {ordinal}/{len(selections)}: Szene {selection.scene_index}, "
            f"Ziel-ID {selection.target_agent_id} ...",
            flush=True,
        )
        result = _analyse_sample(runtime, selection.scene_index, settings)
        stem = f"anchor_{ordinal:02d}_scene_{selection.scene_index:05d}"
        _plot_sample(result, output_dir / f"{stem}_saliency.png", 0.4, args.dpi)
        target_maps.append(
            result["saliency_normalized"][selection.target_agent_index]
        )

        scene = runtime.dataset.scenes[selection.scene_index]
        agent_ids = np.asarray(scene["agent_ids"].detach().cpu(), dtype=np.int64)
        anchors = np.asarray(result["past"][:, -1], dtype=np.float64)
        target_anchor = anchors[selection.target_agent_index]
        distances = np.linalg.norm(anchors - target_anchor, axis=-1)
        saliency_scores = np.sqrt(
            np.mean(np.square(result["saliency_raw"]), axis=(1, 2))
        )
        saliency_by_step = np.sqrt(
            np.mean(
                np.square(result["saliency_per_future_step_raw"]),
                axis=(2, 3),
            )
        )
        attention_by_step = np.full_like(saliency_by_step, np.nan)
        trace = result.get("interaction_trace")
        if isinstance(trace, dict) and "attention" in trace:
            attention = np.asarray(trace["attention"], dtype=np.float64)
            attention_by_step = attention[
                0, scene_mode, :, selection.target_agent_index, :
            ]
        anchor_rows: list[dict[str, object]] = []
        for agent_index, (agent_id, distance, score) in enumerate(
            zip(agent_ids, distances, saliency_scores)
        ):
            row: dict[str, object] = {
                "anchor_ordinal": ordinal,
                "scene_index": selection.scene_index,
                "start_frame": selection.start_frame,
                "target_agent_id": selection.target_agent_id,
                "input_agent_index": agent_index,
                "agent_id": int(agent_id),
                "distance_at_anchor_m": float(distance),
                "saliency_rms": float(score),
                "is_target": agent_index == selection.target_agent_index,
            }
            anchor_rows.append(row)
            csv_rows.append(row)
        _plot_agent_ranking(
            anchor_rows, output_dir / f"{stem}_agent_influence.png", args.dpi
        )
        ranked = sorted(
            anchor_rows,
            key=lambda row: float(row["saliency_rms"]),
            reverse=True,
        )
        direct_sender_mask = _direct_target_sender_mask(
            attention_by_step, selection.target_agent_index
        )
        influence_agents = np.flatnonzero(
            direct_sender_mask.any(axis=0)
        ).astype(np.int64).tolist()
        if not influence_agents:
            raise RuntimeError(
                "Keine direkte Agent→Ziel-Verbindung im Decoder-Trace gefunden. "
                "Die zielbezogene Einflussanimation benötigt einen "
                "JointAutoregressiveDecoder mit Interaktions-Trace."
            )
        batch = _to_device(
            seq_collate_juelich([runtime.dataset[selection.scene_index]]),
            runtime.device,
        )
        input_key = (
            "past_traj"
            if bool(runtime.cfg.get("normalize_context", False))
            and "past_traj" in batch
            else "past_traj_original_scale"
        )
        anchors_all = np.asarray(result["past"][:, -1], dtype=np.float64)
        baseline_relative = (
            np.asarray(result["predictions"], dtype=np.float64)
            - anchors_all[None, :, None]
        )
        baseline_tensor = torch.as_tensor(
            baseline_relative[None],
            device=runtime.device,
            dtype=batch[input_key].dtype,
        )
        target_edge_effects = _leave_one_target_edge_out_effects(
            runtime,
            batch,
            baseline_tensor,
            mode_index=scene_mode,
            target_agent_index=selection.target_agent_index,
            input_agent_indices=influence_agents,
            seed=args.seed + selection.scene_index,
            input_key=input_key,
            active_step_mask=direct_sender_mask,
        )
        whole_agent_effects = _leave_one_agent_out_target_effects(
            runtime,
            batch,
            baseline_tensor,
            mode_index=scene_mode,
            target_agent_index=selection.target_agent_index,
            input_agent_indices=influence_agents,
            seed=args.seed + selection.scene_index,
            input_key=input_key,
        )
        loo_by_step_agent = np.full_like(saliency_by_step, np.nan)
        target_edge_position_m = np.full_like(saliency_by_step, np.nan)
        target_step_effect_m = np.full_like(saliency_by_step, np.nan)
        if influence_agents:
            loo_by_step_agent[:, influence_agents] = whole_agent_effects[
                "position_m"
            ].T
            target_edge_position_m[:, influence_agents] = target_edge_effects[
                "position_m"
            ].T
            target_step_effect_m[:, influence_agents] = target_edge_effects[
                "step_displacement_m"
            ].T
        direct_target_step_effect_m = np.where(
            direct_sender_mask, target_step_effect_m, np.nan
        )
        pair_geometry = _target_pair_step_geometry(
            result["past"],
            result["predictions"][scene_mode],
            selection.target_agent_index,
            dt_seconds=0.4,
            ttc_horizon_s=args.physical_ttc_horizon_s,
        )
        if isinstance(trace, dict):
            trace_keys = {
                "closing_speed": "closing_speed_mps",
                "time_to_closest": "ttc_s",
                "closest_distance": "closest_distance_m",
            }
            for trace_key, geometry_key in trace_keys.items():
                if trace_key not in trace:
                    continue
                traced = np.asarray(trace[trace_key], dtype=np.float64)[
                    0,
                    scene_mode,
                    :,
                    selection.target_agent_index,
                    :,
                ]
                if trace_key == "time_to_closest":
                    traced = np.where(
                        pair_geometry["closing_speed_mps"] > 0.0,
                        traced,
                        np.nan,
                    )
                pair_geometry[geometry_key] = traced
        sender_masks = _physical_sender_masks(
            direct_sender_mask,
            direct_target_step_effect_m,
            pair_geometry,
            close_radius_m=args.physical_close_radius_m,
            min_closing_speed_mps=args.physical_min_closing_speed_mps,
            closest_distance_m=args.physical_closest_distance_m,
            ttc_horizon_s=args.physical_ttc_horizon_s,
            minimum_effect_m=args.display_min_effect_cm / 100.0,
            minimum_effect_fraction=args.display_min_effect_fraction,
        )
        physical_relevant_effect_m = np.where(
            sender_masks["relevant"],
            direct_target_step_effect_m,
            np.nan,
        )
        target_step_denominator = np.maximum(
            pair_geometry["target_step_distance_m"], 1e-12
        )[:, None]
        target_step_effect_fraction = (
            direct_target_step_effect_m / target_step_denominator
        )
        influence_agents = sorted(
            influence_agents,
            key=lambda index: float(
                np.nanmax(direct_target_step_effect_m[:, index])
            ),
            reverse=True,
        )
        for row in anchor_rows:
            agent_index = int(row["input_agent_index"])
            row["decoder_attention_mean"] = (
                float(np.nanmean(attention_by_step[:, agent_index]))
                if np.isfinite(attention_by_step[:, agent_index]).any()
                else None
            )
            row["leave_one_out_effect_mean_m"] = (
                float(np.nanmean(loo_by_step_agent[:, agent_index]))
                if np.isfinite(loo_by_step_agent[:, agent_index]).any()
                else None
            )
            row["direct_target_steps"] = int(
                direct_sender_mask[:, agent_index].sum()
            )
            row["physical_direct_target_steps"] = int(
                sender_masks["physically_plausible"][:, agent_index].sum()
            )
            row["relevant_direct_target_steps"] = int(
                sender_masks["relevant"][:, agent_index].sum()
            )
            row["rejected_direct_target_steps"] = int(
                sender_masks["rejected"][:, agent_index].sum()
            )
            row["target_step_effect_mean_m"] = (
                float(
                    np.nanmean(
                        direct_target_step_effect_m[:, agent_index]
                    )
                )
                if np.isfinite(
                    direct_target_step_effect_m[:, agent_index]
                ).any()
                else None
            )
        for future_step in range(saliency_by_step.shape[0]):
            for agent_index, agent_id in enumerate(agent_ids):
                step_csv_rows.append(
                    {
                        "anchor_ordinal": ordinal,
                        "scene_index": selection.scene_index,
                        "target_agent_id": selection.target_agent_id,
                        "future_step": future_step + 1,
                        "future_time_s": 0.4 * (future_step + 1),
                        "input_agent_index": agent_index,
                        "agent_id": int(agent_id),
                        "gradient_rms": float(
                            saliency_by_step[future_step, agent_index]
                        ),
                        "decoder_attention": (
                            float(attention_by_step[future_step, agent_index])
                            if np.isfinite(
                                attention_by_step[future_step, agent_index]
                            )
                            else None
                        ),
                        "direct_target_sender": bool(
                            direct_sender_mask[future_step, agent_index]
                        ),
                        "physical_direct_target_sender": bool(
                            sender_masks["physically_plausible"][
                                future_step, agent_index
                            ]
                        ),
                        "display_relevant_direct_sender": bool(
                            sender_masks["relevant"][future_step, agent_index]
                        ),
                        "rejected_direct_target_sender": bool(
                            sender_masks["rejected"][future_step, agent_index]
                        ),
                        "pair_distance_m": float(
                            pair_geometry["distance_m"][
                                future_step, agent_index
                            ]
                        ),
                        "pair_closing_speed_mps": float(
                            pair_geometry["closing_speed_mps"][
                                future_step, agent_index
                            ]
                        ),
                        "pair_ttc_s": (
                            float(
                                pair_geometry["ttc_s"][
                                    future_step, agent_index
                                ]
                            )
                            if np.isfinite(
                                pair_geometry["ttc_s"][
                                    future_step, agent_index
                                ]
                            )
                            else None
                        ),
                        "pair_closest_distance_m": float(
                            pair_geometry["closest_distance_m"][
                                future_step, agent_index
                            ]
                        ),
                        "target_step_distance_m": float(
                            pair_geometry["target_step_distance_m"][future_step]
                        ),
                        "effect_fraction_of_target_step": (
                            float(
                                target_step_effect_fraction[
                                    future_step, agent_index
                                ]
                            )
                            if np.isfinite(
                                target_step_effect_fraction[
                                    future_step, agent_index
                                ]
                            )
                            else None
                        ),
                        "effect_display_threshold_m": float(
                            sender_masks["effect_threshold_m"][
                                future_step, agent_index
                            ]
                        ),
                        "target_edge_position_effect_m": (
                            float(
                                target_edge_position_m[
                                    future_step, agent_index
                                ]
                            )
                            if np.isfinite(
                                target_edge_position_m[
                                    future_step, agent_index
                                ]
                            )
                            else None
                        ),
                        "target_step_effect_m": (
                            float(
                                direct_target_step_effect_m[
                                    future_step, agent_index
                                ]
                            )
                            if np.isfinite(
                                direct_target_step_effect_m[
                                    future_step, agent_index
                                ]
                            )
                            else None
                        ),
                        "leave_one_out_effect_m": (
                            float(loo_by_step_agent[future_step, agent_index])
                            if np.isfinite(
                                loo_by_step_agent[future_step, agent_index]
                            )
                            else None
                        ),
                    }
                )
        _plot_step_influence_heatmap(
            saliency_by_step,
            agent_ids,
            influence_agents,
            output_dir / f"{stem}_gradient_by_step.png",
            args.dpi,
            label="Gradienten-Sensitivitaet je Zukunftsschritt",
        )
        _plot_step_influence_heatmap(
            loo_by_step_agent,
            agent_ids,
            influence_agents,
            output_dir / f"{stem}_leave_one_out_by_step.png",
            args.dpi,
            label=(
                "Globaler Szeneneffekt nach vollständigem Entfernen "
                "des Agenten"
            ),
        )
        _plot_step_influence_heatmap(
            direct_target_step_effect_m,
            agent_ids,
            influence_agents,
            output_dir / f"{stem}_target_step_effect_by_step.png",
            args.dpi,
            label=(
                "Roher Modell-Effekt der direkten Agent→Ziel-Kante "
                "auf den jeweiligen Schritt"
            ),
        )
        physical_agents = np.flatnonzero(
            sender_masks["relevant"].any(axis=0)
        ).astype(np.int64).tolist()
        physical_agents = sorted(
            physical_agents,
            key=lambda index: float(
                np.nanmax(physical_relevant_effect_m[:, index])
            ),
            reverse=True,
        )
        _plot_step_influence_heatmap(
            physical_relevant_effect_m,
            agent_ids,
            physical_agents,
            output_dir / f"{stem}_physical_target_step_effect_by_step.png",
            args.dpi,
            label=(
                "Physikalisch plausible und relativ relevante "
                "Agent→Ziel-Effekte"
            ),
        )
        influence_gif = output_dir / f"{stem}_step_influence.gif"
        _plot_step_influence_gif(
            result,
            agent_ids,
            scene_mode,
            direct_target_step_effect_m,
            attention_by_step,
            influence_gif,
            pair_geometry=pair_geometry,
            sender_masks=sender_masks,
            partner_agent_id=selection.partner_agent_id,
            x_limits=(-5.0, 5.0),
            y_limits=(-0.5, 4.0),
            dpi=max(80, min(args.dpi, 120)),
        )
        if primary_gif is None:
            primary_gif = influence_gif
        np.savez_compressed(
            output_dir / f"{stem}.npz",
            saliency_raw=result["saliency_raw"],
            saliency_normalized=result["saliency_normalized"],
            saliency_per_future_step_raw=result[
                "saliency_per_future_step_raw"
            ],
            decoder_attention=attention_by_step,
            direct_target_sender=direct_sender_mask,
            physical_direct_target_sender=sender_masks[
                "physically_plausible"
            ],
            display_relevant_direct_sender=sender_masks["relevant"],
            rejected_direct_target_sender=sender_masks["rejected"],
            target_edge_position_effect_m=target_edge_position_m,
            target_step_effect_m=direct_target_step_effect_m,
            physical_target_step_effect_m=physical_relevant_effect_m,
            target_step_effect_fraction=target_step_effect_fraction,
            pair_distance_m=pair_geometry["distance_m"],
            pair_closing_speed_mps=pair_geometry["closing_speed_mps"],
            pair_ttc_s=pair_geometry["ttc_s"],
            pair_closest_distance_m=pair_geometry["closest_distance_m"],
            target_step_distance_m=pair_geometry["target_step_distance_m"],
            leave_one_out_effect_m=loo_by_step_agent,
            past=result["past"],
            future=result["future"],
            predictions=result["predictions"],
            selected_scene_mode=np.asarray(scene_mode),
            agent_ids=agent_ids,
        )
        target_best_mode = int(np.argmin(result["ade"]))
        rejected_attention_mass = np.nansum(
            np.where(sender_masks["rejected"], attention_by_step, 0.0),
            axis=1,
        )
        rejected_meaningful = (
            sender_masks["rejected"] & sender_masks["meaningful"]
        )
        rejected_entries = []
        for rejected_step, rejected_agent in np.argwhere(rejected_meaningful):
            rejected_entries.append(
                {
                    "future_step": int(rejected_step + 1),
                    "future_time_s": float(0.4 * (rejected_step + 1)),
                    "agent_id": int(agent_ids[rejected_agent]),
                    "effect_cm": float(
                        100.0
                        * direct_target_step_effect_m[
                            rejected_step, rejected_agent
                        ]
                    ),
                    "effect_percent_of_target_step": float(
                        100.0
                        * target_step_effect_fraction[
                            rejected_step, rejected_agent
                        ]
                    ),
                    "distance_m": float(
                        pair_geometry["distance_m"][
                            rejected_step, rejected_agent
                        ]
                    ),
                    "closing_speed_mps": float(
                        pair_geometry["closing_speed_mps"][
                            rejected_step, rejected_agent
                        ]
                    ),
                    "attention": float(
                        attention_by_step[rejected_step, rejected_agent]
                    ),
                }
            )
        rejected_entries.sort(
            key=lambda item: float(item["effect_cm"]), reverse=True
        )
        summaries.append(
            {
                "selection": selection.__dict__,
                "selected_scene_mode": scene_mode,
                "target_best_mode": target_best_mode,
                "target_mode_ade_m": float(
                    result["ade"][result["mode_indices"][0]]
                ),
                "target_best_ade_m": float(result["ade"][target_best_mode]),
                "mode_consistency": (
                    "Saliency, Decoder-Attention, gezielter Agent→Ziel-"
                    "Edge-Knockout, LOO und Vektorfeld verwenden denselben "
                    "gekoppelten Szenenmodus. Der Ziel-Bestmodus wird nur "
                    "als Vergleich berichtet."
                ),
                "top_input_agents": ranked[:15],
                "top_direct_target_agents": sorted(
                    (
                        row
                        for row in anchor_rows
                        if int(row["direct_target_steps"]) > 0
                    ),
                    key=lambda row: float(
                        row["target_step_effect_mean_m"] or 0.0
                    ),
                    reverse=True,
                )[:15],
                "physical_edge_diagnostics": {
                    "raw_direct_edges": int(direct_sender_mask.sum()),
                    "physically_plausible_edges": int(
                        sender_masks["physically_plausible"].sum()
                    ),
                    "display_relevant_edges": int(
                        sender_masks["relevant"].sum()
                    ),
                    "rejected_edges": int(sender_masks["rejected"].sum()),
                    "rejected_attention_mass_mean": float(
                        rejected_attention_mass.mean()
                    ),
                    "rejected_attention_mass_max": float(
                        rejected_attention_mass.max()
                    ),
                    "strongest_rejected_edges": rejected_entries[:15],
                },
            }
        )

    with (output_dir / "agent_influence.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)

    with (output_dir / "agent_influence_by_step.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(step_csv_rows[0]))
        writer.writeheader()
        writer.writerows(step_csv_rows)

    aggregate = np.mean(np.stack(target_maps, axis=0), axis=0)
    _plot_aggregate(
        aggregate[None],
        0,
        output_dir / "aggregate_target_saliency.png",
        0.4,
        args.dpi,
    )
    summary = {
        "checkpoint": str(runtime.checkpoint),
        "model_config": str(runtime.model_config),
        "anchor_count": len(selections),
        "anchor_gap_steps": args.anchor_gap_steps,
        "selection": args.selection,
        "requested_time_fraction": (
            args.time_fraction if args.selection == "midpoint" else None
        ),
        "dt_seconds": 0.4,
        "method": (
            "Primaer pro Zukunftsschritt: Aenderung der Zielverschiebung, "
            "wenn die direkte Decoder-Verbindung Agent→Ziel ausschliesslich "
            "in diesem einen physischen Schritt ausgeschaltet wird. Bis zum "
            "Schrittanfang bleiben Baseline und Gegenlauf identisch; globaler "
            "Szenenkontext und alle Agenten bleiben erhalten. "
            "Decoder-Attention markiert die in diesem Schritt aktive Verbindung. "
            "Die sichtbare Rangliste filtert diese rohe Modellkante zusaetzlich "
            "nach kausaler Schrittgeometrie: sehr nahe Agenten oder eine "
            "Annaeherung mit kleinem prognostiziertem Minimalabstand. Effekte "
            "unter der absoluten und relativen Anzeigeschwelle bleiben in CSV "
            "und NPZ erhalten, werden aber nicht als D1-D5 hervorgehoben. "
            "RMS-Jacobian und vollstaendiges Leave-one-neighbour-out bleiben "
            "separate Vergleichsdiagnosen, keine Kausalitaetsbeweise."
        ),
        "physical_edge_filter": {
            "close_radius_m": args.physical_close_radius_m,
            "minimum_closing_speed_mps": (
                args.physical_min_closing_speed_mps
            ),
            "maximum_closest_distance_m": (
                args.physical_closest_distance_m
            ),
            "ttc_horizon_s": args.physical_ttc_horizon_s,
            "minimum_display_effect_cm": args.display_min_effect_cm,
            "minimum_display_effect_fraction_of_target_step": (
                args.display_min_effect_fraction
            ),
        },
        "anchors": summaries,
    }
    if primary_gif is not None:
        final_gif = output_dir / "final_target_timeline.gif"
        shutil.copy2(primary_gif, final_gif)
        summary["final_target_timeline_gif"] = str(final_gif)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Student-Saliency geschrieben: {output_dir}")


if __name__ == "__main__":
    main()
