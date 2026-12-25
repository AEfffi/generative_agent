"""Zeitaufgeloester Vergleich: echtes Bewegungsfeld gegen vorhergesagtes Feld.

Das Kontextfeld in :mod:`saliency.vector_field` mittelt ueber das gesamte
Beobachtungsfenster und benutzt ausschliesslich Vergangenheit. Hier entsteht
stattdessen pro Zeitschritt ein eigenes Feld -- einmal aus der echten Zukunft
aller Personen und einmal aus der gemeinsamen Vorhersage eines Modus.

Damit laesst sich die entscheidende Frage trennen: Wenn eine Hypothese in die
falsche Richtung laeuft, dreht das Modell dann die *ganze* Szene um (dann ist
die Rekonstruktion der Ausgabe verdaechtig) oder nur die Zielperson (dann ist
es ein Modell-/Modusproblem)?
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .plotting import _scene_bounds
from .runtime import Runtime, TeacherRuntime, _project_path
from .teacher_vector_field import (
    DenseEncounter,
    _load_model_runtime,
    _model_scene_result,
    neighbor_density_percentile,
    select_dense_close_encounters,
    split_neighbor_density,
)
from .vector_field import (
    ContextVectorField,
    FieldFrame,
    build_field_sequence,
    field_agreement,
)

_EPS = float(np.finfo(np.float64).eps)


def _angle_between(first: np.ndarray, second: np.ndarray) -> float | None:
    first_norm = float(np.linalg.norm(first))
    second_norm = float(np.linalg.norm(second))
    if first_norm < 1e-10 or second_norm < 1e-10:
        return None
    cosine = float(np.dot(first, second) / (first_norm * second_norm))
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def _mean_of(values: list[float | None]) -> float | None:
    usable = [value for value in values if value is not None]
    return float(np.mean(usable)) if usable else None


def _mode_trajectories(
    past: np.ndarray, predictions: np.ndarray, mode_index: int
) -> np.ndarray:
    """Beobachtete Vergangenheit plus die Vorhersage eines Modus fuer alle Personen."""

    return np.concatenate((past, predictions[mode_index]), axis=1)


def _sequence_agreement(
    reference: list[FieldFrame], other: list[FieldFrame]
) -> list[dict[str, Any]]:
    if len(reference) != len(other):
        raise ValueError("Beide Feldsequenzen muessen gleich lang sein.")
    rows: list[dict[str, Any]] = []
    for reference_frame, other_frame in zip(reference, other):
        row = field_agreement(reference_frame.field, other_frame.field)
        row["time_seconds"] = reference_frame.time_seconds
        row["frame_start"] = reference_frame.frame_start
        rows.append(row)
    return rows


def diagnose_mode_fields(
    *,
    runtime: TeacherRuntime | Runtime,
    model_kind: str,
    selection: DenseEncounter,
    config: dict[str, Any],
    seed: int,
    density: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Feldsequenzen fuer alle Modi einer Szene bauen und mit der GT vergleichen."""

    dt_seconds = float(config.get("analysis", {}).get("dt_seconds", 0.4))
    vector_cfg = config.get("vector_field", {})
    grid = vector_cfg.get("grid_points", [25, 15])
    grid_points = (
        (int(grid), int(grid)) if isinstance(grid, int) else (int(grid[0]), int(grid[1]))
    )
    bandwidth_m = float(vector_cfg.get("bandwidth_m", 0.8))
    min_weight = float(vector_cfg.get("min_weight", 0.15))
    window_steps = int(vector_cfg.get("sequence_window_steps", 1))

    result, scene, counts = _model_scene_result(runtime, selection, seed, model_kind)
    past = np.asarray(result["past"], dtype=np.float64)
    future = np.asarray(result["future"], dtype=np.float64)
    predictions = np.asarray(result["predictions"], dtype=np.float64)
    target = int(result["agent_index"])
    past_frames = past.shape[1]
    future_frames = future.shape[1]
    num_modes = predictions.shape[0]

    bounds = _scene_bounds(
        scene, past_frames, float(vector_cfg.get("box_margin_m", 1.0))
    )
    x_limits = vector_cfg.get("x_limits")
    if x_limits is not None:
        if not isinstance(x_limits, (list, tuple)) or len(x_limits) != 2:
            raise ValueError("vector_field.x_limits muss [x_min, x_max] sein.")
        x_min, x_max = (float(value) for value in x_limits)
        if not np.isfinite((x_min, x_max)).all() or x_min >= x_max:
            raise ValueError(
                "vector_field.x_limits muss zwei steigende endliche Werte enthalten."
            )
        bounds = (x_min, x_max, bounds[2], bounds[3])
    # Das Zukunftsfenster startet beim letzten beobachteten Punkt, damit das
    # erste Feld genau den Schritt t0 -> t1 beschreibt.
    future_range = (past_frames - 1, past_frames + future_frames)
    sequence_kwargs: dict[str, Any] = {
        "dt_seconds": dt_seconds,
        "bounds": bounds,
        "window_steps": window_steps,
        "time_origin_frame": past_frames - 1,
        "exclude_index": target,
        "grid_points": grid_points,
        "bandwidth_m": bandwidth_m,
        "min_weight": min_weight,
    }

    neighbor_radius_m = float(vector_cfg.get("neighbor_radius_m", 3.0))
    target_neighbors = int(
        (
            np.linalg.norm(past[:, -1] - past[target, -1][None], axis=-1)
            <= neighbor_radius_m
        ).sum()
        - 1
    )
    density_context: dict[str, Any] = {
        "neighbor_radius_m": neighbor_radius_m,
        "target_neighbors": target_neighbors,
    }
    if density is not None:
        density_context.update(
            {
                "split_median": density["median"],
                "split_p95": density["p95"],
                "split_max": density["max"],
                "target_percentile": neighbor_density_percentile(
                    target_neighbors, density
                ),
            }
        )

    truth_trajectories = np.concatenate((past, future), axis=1)
    truth_sequence = build_field_sequence(
        truth_trajectories, frame_range=future_range, **sequence_kwargs
    )
    past_sequence = build_field_sequence(
        truth_trajectories, frame_range=(0, past_frames), **sequence_kwargs
    )

    target_truth_step = future[target, -1] - past[target, -1]

    modes: list[dict[str, Any]] = []
    mode_sequences: list[list[FieldFrame]] = []
    for mode_index in range(num_modes):
        mode_trajectories = _mode_trajectories(past, predictions, mode_index)
        mode_sequence = build_field_sequence(
            mode_trajectories, frame_range=future_range, **sequence_kwargs
        )
        mode_sequences.append(mode_sequence)
        steps = _sequence_agreement(truth_sequence, mode_sequence)

        # Kontrolle: das Vergangenheitsfenster ist in beiden Bahnen identisch,
        # der Winkel muss dort exakt null sein. Faellt er aus, stimmt der
        # Vergleich selbst nicht.
        control_sequence = build_field_sequence(
            mode_trajectories, frame_range=(0, past_frames), **sequence_kwargs
        )
        control = _sequence_agreement(past_sequence, control_sequence)

        target_prediction_step = predictions[mode_index, target, -1] - past[target, -1]
        target_valid = np.isfinite(future[target]).all(axis=-1)
        target_ade = (
            float(
                np.linalg.norm(
                    predictions[mode_index, target, target_valid]
                    - future[target, target_valid],
                    axis=-1,
                ).mean()
            )
            if target_valid.any()
            else None
        )
        modes.append(
            {
                "mode_index": mode_index,
                "crowd_mean_angle_deg": _mean_of(
                    [step["mean_angle_deg"] for step in steps]
                ),
                "crowd_weighted_angle_deg": _mean_of(
                    [step["weighted_mean_angle_deg"] for step in steps]
                ),
                "crowd_reversed_cell_fraction": _mean_of(
                    [step["reversed_cell_fraction"] for step in steps]
                ),
                "crowd_speed_ratio": _mean_of([step["speed_ratio"] for step in steps]),
                "target_angle_deg": _angle_between(
                    target_truth_step, target_prediction_step
                ),
                "target_ade_m": target_ade,
                "control_past_angle_deg": _mean_of(
                    [step["mean_angle_deg"] for step in control]
                ),
                "steps": steps,
            }
        )

    selected_mode = int(result["mode_indices"][0])
    reversed_modes = [
        mode["mode_index"]
        for mode in modes
        if mode["target_angle_deg"] is not None and mode["target_angle_deg"] > 90.0
    ]
    crowd_reversed_modes = [
        mode["mode_index"]
        for mode in modes
        if mode["crowd_reversed_cell_fraction"] is not None
        and mode["crowd_reversed_cell_fraction"] > 0.5
    ]
    if reversed_modes and not crowd_reversed_modes:
        verdict = (
            "Nur die Zielperson dreht sich um, das Umfeld nicht: "
            "Modus-/Modellproblem, kein Dekodierfehler."
        )
    elif reversed_modes and len(crowd_reversed_modes) >= len(reversed_modes):
        verdict = (
            "Ganze Szene dreht sich mit: Verdacht auf Rekonstruktions-/"
            "Frame-Fehler in der Modellausgabe."
        )
    elif not reversed_modes:
        verdict = "Keine Hypothese laeuft der echten Zielrichtung entgegen."
    else:
        verdict = (
            "Gemischtes Bild: einige Modi drehen das Umfeld mit, andere nur "
            "die Zielperson."
        )

    return {
        "model_kind": model_kind,
        "checkpoint": str(runtime.checkpoint),
        "selection": selection.__dict__,
        "context": counts,
        "density_context": density_context,
        "dt_seconds": dt_seconds,
        "past_frames": past_frames,
        "future_frames": future_frames,
        "num_modes": num_modes,
        "window_steps": window_steps,
        "selected_joint_mode": selected_mode,
        "target_agent_index": target,
        "reversed_target_modes": reversed_modes,
        "reversed_crowd_modes": crowd_reversed_modes,
        "verdict": verdict,
        "modes": modes,
        "_arrays": {
            "past": past,
            "future": future,
            "predictions": predictions,
            "agent_ids": np.asarray(
                result.get("agent_ids", np.arange(len(past))),
                dtype=np.int64,
            ),
            "partner": int(result.get("partner_agent_index", -1)),
            "truth_sequence": truth_sequence,
            "mode_sequences": mode_sequences,
            "bounds": bounds,
            "target": target,
        },
    }


def _quiver_panel(
    ax: Any,
    field: ContextVectorField,
    *,
    title: str,
    speed_max: float,
    arrow_duration_s: float | None = None,
    stride: int = 1,
    checkerboard: bool = False,
    min_display_weight: float | None = None,
    normalized_arrow_length_m: float | None = None,
    logarithmic_arrow_lengths: bool = False,
) -> Any:
    if stride <= 0:
        raise ValueError("stride muss positiv sein.")
    if speed_max <= 0:
        raise ValueError("speed_max muss positiv sein.")
    if arrow_duration_s is not None and arrow_duration_s <= 0:
        raise ValueError("arrow_duration_s muss positiv sein.")
    speed = np.hypot(field.u, field.v)
    display_mask = np.isfinite(speed)
    if min_display_weight is not None:
        display_mask &= field.weight >= min_display_weight
    shown_u = np.where(display_mask, field.u, np.nan)
    shown_v = np.where(display_mask, field.v, np.nan)
    shown_speed = np.where(display_mask, speed, np.nan)
    if normalized_arrow_length_m is not None and logarithmic_arrow_lengths:
        raise ValueError(
            "Normierte und logarithmische Pfeillaengen schliessen sich aus."
        )
    if normalized_arrow_length_m is not None:
        if normalized_arrow_length_m <= 0:
            raise ValueError("normalized_arrow_length_m muss positiv sein.")
        usable_speed = np.maximum(shown_speed, 1e-8)
        shown_u = shown_u / usable_speed * normalized_arrow_length_m
        shown_v = shown_v / usable_speed * normalized_arrow_length_m
    elif logarithmic_arrow_lengths:
        if arrow_duration_s is None:
            raise ValueError(
                "Logarithmische Pfeillaengen benoetigen arrow_duration_s."
            )
        # Preserve the physical direction, but compress the speed-dependent
        # length logarithmically. Values above the shared colour limit (the
        # 95th percentile in the timeline) receive the same maximum length.
        capped_speed = np.clip(shown_speed, 0.0, speed_max)
        speed_knee = max(speed_max / 3.0, 1e-8)
        log_fraction = np.log1p(capped_speed / speed_knee) / np.log1p(
            speed_max / speed_knee
        )
        arrow_length_m = arrow_duration_s * speed_max * log_fraction
        usable_speed = np.maximum(shown_speed, 1e-8)
        shown_u = shown_u / usable_speed * arrow_length_m
        shown_v = shown_v / usable_speed * arrow_length_m
    sample = (
        (np.indices(shown_speed.shape).sum(axis=0) % 2) == 0
        if checkerboard
        else np.s_[::stride, ::stride]
    )
    scale = (
        1.0
        if normalized_arrow_length_m is not None or logarithmic_arrow_lengths
        else (0.35 if arrow_duration_s is None else 1.0 / arrow_duration_s)
    )
    handle = ax.quiver(
        field.x[sample],
        field.y[sample],
        shown_u[sample],
        shown_v[sample],
        shown_speed[sample],
        angles="xy",
        scale_units="xy",
        scale=scale,
        cmap="viridis",
        clim=(0.0, speed_max),
        width=0.0038 if checkerboard or stride > 1 else 0.005,
    )
    ax.set_title(title, fontsize=9)
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(labelsize=7)
    return handle


def plot_mode_field_comparison(
    summary: dict[str, Any],
    output: Path,
    *,
    dpi: int = 160,
    columns: int = 3,
) -> Path:
    """GT-Feld und zwei Modus-Felder ueber mehrere Zukunftsschritte gegenueberstellen."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arrays = summary["_arrays"]
    truth_sequence: list[FieldFrame] = arrays["truth_sequence"]
    mode_sequences: list[list[FieldFrame]] = arrays["mode_sequences"]
    past = arrays["past"]
    future = arrays["future"]
    predictions = arrays["predictions"]
    target = arrays["target"]

    modes = summary["modes"]
    selected = summary["selected_joint_mode"]
    worst = max(
        modes,
        key=lambda mode: (
            mode["crowd_weighted_angle_deg"]
            if mode["crowd_weighted_angle_deg"] is not None
            else -1.0
        ),
    )["mode_index"]
    shown_modes = [selected] if worst == selected else [selected, worst]

    steps = len(truth_sequence)
    picks = sorted({0, steps // 2, steps - 1})[:columns]

    speed_max = 0.0
    for frame in truth_sequence:
        finite = np.hypot(frame.field.u, frame.field.v)
        finite = finite[np.isfinite(finite)]
        if finite.size:
            speed_max = max(speed_max, float(np.percentile(finite, 95)))
    for mode_index in shown_modes:
        for frame in mode_sequences[mode_index]:
            finite = np.hypot(frame.field.u, frame.field.v)
            finite = finite[np.isfinite(finite)]
            if finite.size:
                speed_max = max(speed_max, float(np.percentile(finite, 95)))
    speed_max = max(speed_max, 0.05)

    rows = 1 + len(shown_modes)
    figure, axes = plt.subplots(
        rows, len(picks), figsize=(4.6 * len(picks), 3.2 * rows), squeeze=False
    )

    row_specs: list[tuple[str, list[FieldFrame], np.ndarray | None]] = [
        ("echte Zukunft", truth_sequence, None)
    ]
    for mode_index in shown_modes:
        label = f"Modus {mode_index}"
        if mode_index == selected:
            label += " (gewaehlt)"
        row_specs.append((label, mode_sequences[mode_index], predictions[mode_index]))

    handle = None
    for row, (label, sequence, prediction) in enumerate(row_specs):
        for column, pick in enumerate(picks):
            ax = axes[row][column]
            frame = sequence[pick]
            handle = _quiver_panel(
                ax,
                frame.field,
                title=f"{label} · t = {frame.time_seconds:+.1f} s",
                speed_max=speed_max,
            )
            ax.plot(*past[target].T, "-", color="black", lw=1.4, zorder=4)
            ax.plot(*past[target][-1], marker="*", color="gold", ms=11, mec="black",
                    mew=0.6, zorder=6)
            reference = future[target] if prediction is None else prediction[target]
            colour = "tab:green" if prediction is None else "tab:orange"
            ax.plot(*reference.T, "o-", color=colour, ms=2.4, lw=1.6, zorder=5)

    figure.suptitle(
        f"Bewegungsfeld je Zeitschritt · {summary['model_kind'].title()} · "
        f"Szene {summary['selection']['scene_index']}\n"
        "oben die echte Zukunft aller Personen, darunter dieselbe Groesse aus der "
        "gemeinsamen Modellvorhersage",
        fontsize=11,
    )
    if handle is not None:
        figure.colorbar(
            handle,
            ax=axes,
            shrink=0.7,
            label="lokale Geschwindigkeit [m/s]",
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(figure)
    return output


def plot_mode_agreement(
    summary: dict[str, Any], output: Path, *, dpi: int = 160
) -> Path:
    """Pro Modus: Winkel des Umfeldes und Winkel der Zielperson zur echten Zukunft."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    modes = summary["modes"]
    indices = [mode["mode_index"] for mode in modes]
    crowd = [
        mode["crowd_weighted_angle_deg"]
        if mode["crowd_weighted_angle_deg"] is not None
        else np.nan
        for mode in modes
    ]
    target = [
        mode["target_angle_deg"] if mode["target_angle_deg"] is not None else np.nan
        for mode in modes
    ]
    selected = summary["selected_joint_mode"]

    figure, ax = plt.subplots(figsize=(max(8.0, 0.55 * len(indices) + 4.0), 4.6))
    width = 0.4
    positions = np.arange(len(indices), dtype=np.float64)
    ax.bar(positions - width / 2, crowd, width, label="Umfeld (Feldwinkel)",
           color="tab:blue")
    ax.bar(positions + width / 2, target, width, label="Zielperson (Richtungswinkel)",
           color="tab:orange")
    ax.axhline(90.0, color="0.4", ls="--", lw=1.0)
    ax.text(
        len(indices) - 0.5, 92.0, "90° = quer", fontsize=8, color="0.35", ha="right"
    )
    ax.set_xticks(positions)
    ax.set_xticklabels(
        [f"{index}\n(gewaehlt)" if index == selected else str(index) for index in indices],
        fontsize=8,
    )
    ax.set_xlabel("Modus")
    ax.set_ylabel("Winkel zur echten Zukunft [Grad]")
    ax.set_ylim(0, 180)
    ax.set_title(
        f"Abweichung je Hypothese · {summary['model_kind'].title()} · "
        f"Szene {summary['selection']['scene_index']}\n"
        "0° = wie die echte Zukunft, 90° = unkorreliert, 180° = genau entgegengesetzt",
        fontsize=10,
    )
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(figure)
    return output


def plot_temporal_scene_gif(
    summary: dict[str, Any],
    output: Path,
    *,
    duration_ms: int = 750,
    dpi: int = 110,
) -> Path:
    """Animate one fixed scene, target, and joint mode over all future steps.

    Unlike the multi-anchor overview, every frame here belongs to the same
    scene and advances exactly one physical prediction step. The background
    field is rebuilt from the selected mode's predicted neighbour motion for
    that step; it is not a sequence of unrelated analysis images.
    """

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    arrays = summary["_arrays"]
    past = np.asarray(arrays["past"], dtype=np.float64)
    future = np.asarray(arrays["future"], dtype=np.float64)
    predictions = np.asarray(arrays["predictions"], dtype=np.float64)
    target = int(arrays["target"])
    bounds = tuple(float(value) for value in arrays["bounds"])
    selected = int(summary["selected_joint_mode"])
    sequence: list[FieldFrame] = arrays["mode_sequences"][selected]
    future_steps = future.shape[1]
    if len(sequence) != future_steps:
        raise ValueError(
            "Feldsequenz und Zieltrajektorie muessen gleich viele "
            f"Zukunftsschritte haben, nicht {len(sequence)} und {future_steps}."
        )
    if duration_ms <= 0:
        raise ValueError("duration_ms muss positiv sein.")

    display_min_weight = 1.0
    speed_values: list[np.ndarray] = []
    for frame in sequence:
        values = np.hypot(frame.field.u, frame.field.v)
        finite = values[
            np.isfinite(values)
            & (frame.field.weight >= display_min_weight)
        ]
        if finite.size:
            speed_values.append(finite)
    speed_max = max(
        float(np.percentile(np.concatenate(speed_values), 95))
        if speed_values
        else 0.0,
        0.05,
    )

    target_anchor = past[target, -1]
    target_id = summary["selection"].get("target_agent_id", target)
    dt_seconds = float(summary["dt_seconds"])
    frames: list[Image.Image] = []
    for step, field_frame in enumerate(sequence):
        figure, ax = plt.subplots(figsize=(11.0, 7.0), dpi=dpi)
        handle = _quiver_panel(
            ax,
            field_frame.field,
            title="",
            speed_max=speed_max,
            arrow_duration_s=dt_seconds,
            stride=1,
            checkerboard=True,
            min_display_weight=display_min_weight,
            logarithmic_arrow_lengths=True,
        )

        # Full multi-agent context stays visible, but muted, while the same
        # target is emphasized in every frame. The full selected-mode future
        # gives every field arrow a visible trajectory source; the prefix up
        # to the current step is slightly stronger.
        actor_position_label_pending = True
        for agent_index in range(len(past)):
            if agent_index == target:
                continue
            ax.plot(
                *past[agent_index].T,
                color="0.45",
                lw=0.55,
                alpha=0.20,
                zorder=1,
            )
            full_neighbour_prediction = np.concatenate(
                (
                    past[agent_index, -1:],
                    predictions[selected, agent_index],
                ),
                axis=0,
            )
            ax.plot(
                *full_neighbour_prediction.T,
                color="tab:blue",
                lw=0.6,
                ls="--",
                alpha=0.16,
                zorder=2,
            )
            neighbour_prediction_prefix = np.concatenate(
                (
                    past[agent_index, -1:],
                    predictions[selected, agent_index, : step + 1],
                ),
                axis=0,
            )
            ax.plot(
                *neighbour_prediction_prefix.T,
                color="tab:blue",
                lw=0.85,
                ls="--",
                alpha=0.34,
                zorder=3,
            )
            ax.scatter(
                *predictions[selected, agent_index, step],
                s=24,
                facecolors="0.18",
                edgecolors="white",
                linewidth=0.55,
                alpha=0.90,
                zorder=5,
                label=(
                    "Übrige Akteure: aktuelle Prognoseposition"
                    if actor_position_label_pending
                    else None
                ),
            )
            actor_position_label_pending = False

        truth_path = np.concatenate(
            (target_anchor[None], future[target, : step + 1]), axis=0
        )
        selected_path = np.concatenate(
            (
                target_anchor[None],
                predictions[selected, target, : step + 1],
            ),
            axis=0,
        )
        ax.plot(
            *past[target].T,
            "o-",
            color="black",
            ms=2.8,
            lw=1.5,
            label="Zielperson: Beobachtung",
            zorder=6,
        )
        ax.plot(
            *truth_path.T,
            "o-",
            color="tab:green",
            ms=3.0,
            lw=2.0,
            label="Zielperson: echte Zukunft",
            zorder=7,
        )
        ax.plot(
            *selected_path.T,
            "o-",
            color="tab:orange",
            ms=3.0,
            lw=2.0,
            label=f"Zielperson: gemeinsamer Modus {selected}",
            zorder=8,
        )
        ax.scatter(
            *target_anchor,
            marker="*",
            s=150,
            color="gold",
            edgecolor="black",
            linewidth=0.8,
            zorder=9,
            label="t = 0",
        )

        endpoint_error = float(
            np.linalg.norm(
                predictions[selected, target, step] - future[target, step]
            )
        )
        time_seconds = (step + 1) * dt_seconds
        ax.set_title(
            f"Eine Szene, eine Zielperson · Szene {summary['selection']['scene_index']} "
            f"· Ziel-ID {target_id}\n"
            f"Zukunftsschritt {step + 1}/{future_steps} · Intervall "
            f"+{step * dt_seconds:.1f} bis +{time_seconds:.1f} s "
            f"· Punktfehler {endpoint_error:.2f} m",
            fontsize=12,
        )
        ax.text(
            0.01,
            0.015,
            "Pfeile: Richtung + log. Tempolänge (95%-Deckel) · Farbe: Tempo · "
            "nur lokal gestützt · "
            "● Akteur · -- Zukunft",
            transform=ax.transAxes,
            fontsize=8,
            color="0.25",
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "0.8"},
            zorder=10,
        )
        ax.set_xlim(bounds[0], bounds[1])
        ax.set_ylim(bounds[2], bounds[3])
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.grid(alpha=0.22)
        ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
        figure.colorbar(
            handle,
            ax=ax,
            fraction=0.035,
            pad=0.025,
            label="lokale Geschwindigkeit [m/s]",
        )
        figure.tight_layout()
        figure.canvas.draw()
        rgba = np.asarray(figure.canvas.buffer_rgba())
        frames.append(Image.fromarray(rgba).convert("RGB"))
        plt.close(figure)

    output.parent.mkdir(parents=True, exist_ok=True)
    durations = [duration_ms] * len(frames)
    durations[-1] = duration_ms * 3
    frames[0].save(
        output,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
        disposal=2,
    )
    return output


def run_mode_field_diagnosis(
    config: dict[str, Any],
    *,
    output: str | Path,
    model_kind: str = "student",
    scene_index: int | None = None,
    anchor_count: int = 1,
    anchor_gap_steps: int = 0,
    min_scene_agents: int = 10,
    max_distance_m: float = 0.6,
    time_fraction: float | None = None,
    seed: int = 42,
) -> list[Path]:
    """Diagnose fuer eine oder mehrere Szenen rechnen und schreiben."""

    runtime = _load_model_runtime(config, model_kind)
    dt_seconds = float(config.get("analysis", {}).get("dt_seconds", 0.4))
    selections = select_dense_close_encounters(
        runtime,
        dt_seconds=dt_seconds,
        count=anchor_count,
        min_anchor_gap_steps=anchor_gap_steps,
        min_scene_agents=min_scene_agents,
        max_distance_m=max_distance_m,
        time_fraction=time_fraction,
    )
    if scene_index is not None:
        selections = [
            selection for selection in selections if selection.scene_index == scene_index
        ] or selections[:1]

    output_path = _project_path(output)
    dpi = int(config.get("output", {}).get("dpi", 160))
    density = split_neighbor_density(
        runtime,
        neighbor_radius_m=float(
            config.get("vector_field", {}).get("neighbor_radius_m", 3.0)
        ),
    )
    written: list[Path] = []
    for selection in selections:
        summary = diagnose_mode_fields(
            runtime=runtime,
            model_kind=model_kind,
            selection=selection,
            config=config,
            seed=seed + selection.scene_index,
            density=density,
        )
        stem = f"{output_path.stem}_scene_{selection.scene_index:05d}"
        fields_path = output_path.with_name(f"{stem}_fields.png")
        agreement_path = output_path.with_name(f"{stem}_agreement.png")
        timeline_path = output_path.with_name(f"{stem}_timeline.gif")
        plot_mode_field_comparison(summary, fields_path, dpi=dpi)
        plot_mode_agreement(summary, agreement_path, dpi=dpi)
        plot_temporal_scene_gif(summary, timeline_path)

        serialisable = {key: value for key, value in summary.items() if key != "_arrays"}
        json_path = output_path.with_name(f"{stem}.json")
        with json_path.open("w", encoding="utf-8") as handle:
            json.dump(serialisable, handle, indent=2, ensure_ascii=False)
        written.extend([fields_path, agreement_path, timeline_path, json_path])
    return written
