"""Multi-Agent-Vektorfeldanalyse trainierter Teacher und Studenten.

Die Analyse waehlt direkt aus den Schema-v2-Szenen dichte, zeitlich getrennte
Gegenverkehrsszenen. Das gewaehlte Modell wird jeweils mit allen
Kontextpersonen gemeinsam ausgefuehrt; visualisiert wird eine Zielperson im
beobachteten Bewegungsfeld der uebrigen, voll beobachteten Personen.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from data.dataloader_juelich import seq_collate_juelich

from .collision_metrics import joint_collision_metrics
from .plotting import _scene_bounds
from .predict import _predict_relative, _predict_teacher_relative
from .runtime import (
    Runtime,
    TeacherRuntime,
    _load_runtime,
    _load_teacher_runtime,
    _project_path,
    _to_device,
)
from .vector_field import (
    SceneSample,
    build_context_vector_field,
    context_metrics,
    neighbor_counts_at,
    plot_context_vector_field,
)


@dataclass(frozen=True)
class DenseEncounter:
    scene_index: int
    recording_name: str
    start_frame: int
    target_agent_index: int
    partner_agent_index: int
    target_agent_id: int
    partner_agent_id: int
    strict_agents: int
    context_agents: int
    closest_distance_m: float
    closest_step: int
    recording_start_frame: int
    recording_end_frame: int
    recording_time_fraction: float


def _numpy(value: Any) -> np.ndarray:
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _absolute_scene_arrays(
    scene: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Past/Future in absoluten Metern plus die drei relevanten Masken."""

    past_features = _numpy(scene["past_traj_original_scale"])
    past = np.asarray(past_features[..., :2], dtype=np.float64)
    future_rel = np.asarray(
        _numpy(scene["fut_traj_original_scale"]), dtype=np.float64
    )
    past_valid = np.asarray(_numpy(scene["past_valid_mask"]), dtype=bool)
    future_valid = np.asarray(_numpy(scene["future_valid_mask"]), dtype=bool)
    prediction_mask = np.asarray(_numpy(scene["prediction_mask"]), dtype=bool)
    agent_ids = np.asarray(_numpy(scene["agent_ids"]), dtype=np.int64)
    anchors = past[:, -1]
    future = future_rel + anchors[:, None]
    future = future.copy()
    future[~future_valid] = np.nan
    return past, future, past_valid, future_valid, prediction_mask, agent_ids


def _dense_close_encounter_candidates(
    runtime: TeacherRuntime | Runtime,
    *,
    dt_seconds: float,
    min_scene_agents: int = 10,
    max_distance_m: float = 0.6,
    opposite_direction_cos: float = -0.3,
    edge_margin_steps: int = 2,
) -> list[tuple[tuple[float, ...], DenseEncounter]]:
    """Bewertete dichte Szenen mit zentraler Gegenbegegnung liefern."""

    if min_scene_agents < 2:
        raise ValueError("min_scene_agents muss mindestens 2 sein.")
    if max_distance_m <= 0:
        raise ValueError("max_distance_m muss groesser als null sein.")
    if dt_seconds <= 0:
        raise ValueError("dt_seconds muss groesser als null sein.")

    recording_bounds: dict[str, tuple[int, int]] = {}
    for scene in runtime.dataset.scenes:
        recording_name = str(scene.get("recording_name", "unknown"))
        start_frame = int(_numpy(scene["start_frame"]))
        previous = recording_bounds.get(recording_name)
        if previous is None:
            recording_bounds[recording_name] = (start_frame, start_frame)
        else:
            recording_bounds[recording_name] = (
                min(previous[0], start_frame),
                max(previous[1], start_frame),
            )

    candidates: list[tuple[tuple[float, ...], DenseEncounter]] = []
    for scene_index, scene in enumerate(runtime.dataset.scenes):
        (
            past,
            future,
            past_valid,
            future_valid,
            prediction_mask,
            agent_ids,
        ) = _absolute_scene_arrays(scene)
        strict = (
            prediction_mask
            & past_valid.all(axis=1)
            & future_valid.all(axis=1)
        )
        strict_indices = np.flatnonzero(strict)
        if len(strict_indices) < min_scene_agents:
            continue

        trajectories = np.concatenate(
            (past[strict_indices], future[strict_indices]), axis=1
        )
        observed = past[strict_indices]
        velocities = (observed[:, -1] - observed[:, 0]) / (
            max(1, observed.shape[1] - 1) * dt_seconds
        )
        speeds = np.linalg.norm(velocities, axis=1)
        points = observed.reshape(-1, 2)
        scene_center = 0.5 * (points.min(axis=0) + points.max(axis=0))
        scene_diagonal = max(
            float(np.linalg.norm(points.max(axis=0) - points.min(axis=0))),
            np.finfo(np.float64).eps,
        )
        last_step = trajectories.shape[1] - 1
        temporal_center = 0.5 * last_step

        best_pair: tuple[float, int, int, float, int] | None = None
        for first in range(len(strict_indices)):
            for second in range(first + 1, len(strict_indices)):
                denominator = speeds[first] * speeds[second]
                if denominator <= np.finfo(np.float64).eps:
                    continue
                cosine = float(
                    np.dot(velocities[first], velocities[second]) / denominator
                )
                if cosine > opposite_direction_cos:
                    continue
                distances = np.linalg.norm(
                    trajectories[first] - trajectories[second], axis=-1
                )
                closest_step = int(np.argmin(distances))
                closest_distance = float(distances[closest_step])
                if closest_distance > max_distance_m:
                    continue
                if not (
                    edge_margin_steps
                    <= closest_step
                    <= last_step - edge_margin_steps
                ):
                    continue
                encounter_position = 0.5 * (
                    trajectories[first, closest_step]
                    + trajectories[second, closest_step]
                )
                spatial_offset = (
                    float(np.linalg.norm(encounter_position - scene_center))
                    / scene_diagonal
                )
                temporal_offset = abs(closest_step - temporal_center) / max(
                    temporal_center, 1.0
                )
                pair_score = (
                    closest_distance
                    + 0.35 * spatial_offset
                    + 0.08 * temporal_offset
                )
                item = (
                    pair_score,
                    first,
                    second,
                    closest_distance,
                    closest_step,
                )
                if best_pair is None or item < best_pair:
                    best_pair = item

        if best_pair is None:
            continue
        pair_score, first, second, closest_distance, closest_step = best_pair
        target = int(strict_indices[first])
        partner = int(strict_indices[second])
        recording_name = str(scene.get("recording_name", "unknown"))
        start_frame = int(_numpy(scene["start_frame"]))
        recording_start, recording_end = recording_bounds[recording_name]
        recording_span = max(1, recording_end - recording_start)
        selection = DenseEncounter(
            scene_index=scene_index,
            recording_name=recording_name,
            start_frame=start_frame,
            target_agent_index=target,
            partner_agent_index=partner,
            target_agent_id=int(agent_ids[target]),
            partner_agent_id=int(agent_ids[partner]),
            strict_agents=int(len(strict_indices)),
            context_agents=int(prediction_mask.sum()),
            closest_distance_m=closest_distance,
            closest_step=closest_step,
            recording_start_frame=recording_start,
            recording_end_frame=recording_end,
            recording_time_fraction=(start_frame - recording_start)
            / recording_span,
        )
        # Erst Dichte maximieren, dann die zentralste/engste Begegnung waehlen.
        key = (-float(len(strict_indices)), pair_score, float(scene_index))
        candidates.append((key, selection))

    if not candidates:
        raise ValueError(
            "Keine ausreichend dichte zentrale Gegenbegegnung gefunden. "
            "min_scene_agents oder die Begegnungsschwellen lockern."
        )
    candidates.sort(key=lambda item: item[0])
    return candidates


def select_dense_close_encounters(
    runtime: TeacherRuntime | Runtime,
    *,
    dt_seconds: float,
    count: int = 1,
    min_anchor_gap_steps: int = 0,
    min_scene_agents: int = 10,
    max_distance_m: float = 0.6,
    opposite_direction_cos: float = -0.3,
    edge_margin_steps: int = 2,
    time_fraction: float | None = None,
) -> list[DenseEncounter]:
    """Mehrere zeitlich getrennte, dichte Gegenbegegnungen auswaehlen.

    ``min_anchor_gap_steps`` bezieht sich auf das vereinheitlichte Modellraster.
    Bei ``dt_seconds=0.4`` bedeuten zehn Schritte mindestens vier Sekunden
    Abstand zwischen zwei ausgegebenen Ankerzeitpunkten derselben Aufnahme.

    Wenn ``time_fraction`` gesetzt ist, wird zuerst die Begegnung gesucht, deren
    Ankerzeit relativ zur jeweiligen Aufnahme am naechsten an dieser Position
    liegt. ``0.5`` bedeutet beispielsweise die Mitte der Gesamtzeit. Erst bei
    gleichem Zeitabstand entscheiden Begegnungsqualitaet und Szenendichte.
    """

    if count < 1:
        raise ValueError("count muss mindestens 1 sein.")
    if min_anchor_gap_steps < 0:
        raise ValueError("min_anchor_gap_steps darf nicht negativ sein.")
    if time_fraction is not None and not 0.0 <= time_fraction <= 1.0:
        raise ValueError("time_fraction muss zwischen 0 und 1 liegen.")
    candidates = _dense_close_encounter_candidates(
        runtime,
        dt_seconds=dt_seconds,
        min_scene_agents=min_scene_agents,
        max_distance_m=max_distance_m,
        opposite_direction_cos=opposite_direction_cos,
        edge_margin_steps=edge_margin_steps,
    )
    if time_fraction is not None:
        candidates.sort(
            key=lambda item: (
                abs(item[1].recording_time_fraction - time_fraction),
                item[0][1],
                item[0][0],
                item[0][2],
            )
        )
    selected: list[DenseEncounter] = []
    for _, candidate in candidates:
        too_close = any(
            candidate.recording_name == previous.recording_name
            and abs(candidate.start_frame - previous.start_frame)
            < min_anchor_gap_steps
            for previous in selected
        )
        if too_close:
            continue
        selected.append(candidate)
        if len(selected) == count:
            break
    if len(selected) < count:
        raise ValueError(
            f"Nur {len(selected)} statt {count} geeignete, zeitlich getrennte "
            "Anker gefunden. anchor-count verringern, anchor-gap-steps "
            "verkleinern oder Begegnungsschwellen lockern."
        )
    return selected


def split_neighbor_density(
    runtime: TeacherRuntime | Runtime,
    *,
    neighbor_radius_m: float = 3.0,
    max_scenes: int | None = None,
) -> dict[str, Any]:
    """Verteilung der Nachbarzahl je Person ueber den ganzen Split.

    Ohne diesen Bezug ist eine Einzelszene nicht einzuordnen: die dichteste
    Ankerszene liegt naturgemaess am oberen Rand der Verteilung, und eine
    daraus abgeleitete Aussage gilt dann fuer Maximaldichte, nicht fuer den
    Datensatz.
    """

    scenes = runtime.dataset.scenes
    limit = len(scenes) if max_scenes is None else min(int(max_scenes), len(scenes))
    counts: list[np.ndarray] = []
    for scene_index in range(limit):
        past, _, past_valid, _, prediction_mask, _ = _absolute_scene_arrays(
            scenes[scene_index]
        )
        usable = prediction_mask & past_valid.all(axis=1)
        if usable.sum() < 2:
            continue
        counts.append(neighbor_counts_at(past[usable, -1], neighbor_radius_m))
    if not counts:
        raise ValueError("Kein Szenenfenster mit genug beobachteten Personen.")
    flat = np.concatenate(counts)
    percentiles = np.percentile(flat, [25, 50, 75, 95]).astype(float)
    return {
        "neighbor_radius_m": float(neighbor_radius_m),
        "scenes": len(counts),
        "people": int(flat.size),
        "min": int(flat.min()),
        "p25": float(percentiles[0]),
        "median": float(percentiles[1]),
        "p75": float(percentiles[2]),
        "p95": float(percentiles[3]),
        "max": int(flat.max()),
        "_samples": flat,
    }


def neighbor_density_percentile(count: int, distribution: dict[str, Any]) -> float:
    """Wo eine konkrete Nachbarzahl in der Split-Verteilung liegt (0..100)."""

    samples = np.asarray(distribution["_samples"])
    return float(100.0 * (samples <= int(count)).mean())


def select_dense_close_encounter(
    runtime: TeacherRuntime | Runtime,
    *,
    dt_seconds: float,
    min_scene_agents: int = 10,
    max_distance_m: float = 0.6,
    opposite_direction_cos: float = -0.3,
    edge_margin_steps: int = 2,
) -> DenseEncounter:
    """Dichteste Szene mit einer zentralen engen Gegenbegegnung waehlen."""

    return select_dense_close_encounters(
        runtime,
        dt_seconds=dt_seconds,
        count=1,
        min_scene_agents=min_scene_agents,
        max_distance_m=max_distance_m,
        opposite_direction_cos=opposite_direction_cos,
        edge_margin_steps=edge_margin_steps,
    )[0]


def _model_scene_result(
    runtime: TeacherRuntime | Runtime,
    selection: DenseEncounter,
    seed: int,
    model_kind: str,
) -> tuple[dict[str, Any], SceneSample, dict[str, int]]:
    """Teacher oder Student auf der vollen Szene ausfuehren."""

    scene = runtime.dataset.scenes[selection.scene_index]
    batch = _to_device(
        seq_collate_juelich([runtime.dataset[selection.scene_index]]),
        runtime.device,
    )
    if model_kind == "teacher":
        if not isinstance(runtime, TeacherRuntime):
            raise TypeError("Teacher-Auswertung benoetigt TeacherRuntime.")
        predictions_rel = _predict_teacher_relative(runtime, batch, seed)
    elif model_kind == "student":
        if not isinstance(runtime, Runtime):
            raise TypeError("Student-Auswertung benoetigt Runtime.")
        predictions_rel = _predict_relative(
            runtime,
            batch,
            batch["past_traj_original_scale"],
            seed,
        )
    else:
        raise ValueError("model_kind muss teacher oder student sein.")
    predictions_rel_np = predictions_rel.detach().cpu().numpy()[0]
    (
        past,
        future,
        past_valid,
        future_valid,
        prediction_mask,
        agent_ids,
    ) = _absolute_scene_arrays(scene)
    anchors = past[:, -1]
    predictions = predictions_rel_np + anchors[None, :, None]

    # Ein gemeinsamer Modus fuer die ganze Szene, genau wie in Training und
    # JADE/JFDE: kein nachtraeglich anderer Oracle-Modus je Person.
    valid = future_valid & prediction_mask[:, None]
    future_for_distance = np.nan_to_num(future, nan=0.0)
    distances = np.linalg.norm(
        predictions - future_for_distance[None], axis=-1
    )
    mode_ade = (distances * valid[None]).sum(axis=(1, 2)) / max(
        int(valid.sum()), 1
    )
    best_mode = int(np.argmin(mode_ade))

    model_indices = np.flatnonzero(prediction_mask)
    model_index_lookup = {
        int(original): int(local)
        for local, original in enumerate(model_indices)
    }
    if selection.target_agent_index not in model_index_lookup:
        raise RuntimeError("Die Zielperson fehlt im Modellkontext.")
    if selection.partner_agent_index not in model_index_lookup:
        raise RuntimeError("Der Begegnungspartner fehlt im Modellkontext.")
    collision_metrics = joint_collision_metrics(
        predictions=predictions[:, model_indices],
        anchors=anchors[model_indices],
        future=future[model_indices],
        future_valid=future_valid[model_indices],
        selected_mode=best_mode,
        target_agent_index=model_index_lookup[selection.target_agent_index],
        partner_agent_index=model_index_lookup[selection.partner_agent_index],
    )

    # Das Vektorfeld benoetigt ein zusammenhaengendes, echtes Past-Segment.
    # Der Teacher selbst wurde oben trotzdem mit allen Kontextpersonen
    # einschliesslich Kurz-Historien ausgefuehrt.
    field_indices = np.flatnonzero(prediction_mask & past_valid.all(axis=1))
    target_positions = np.flatnonzero(
        field_indices == selection.target_agent_index
    )
    if len(target_positions) != 1:
        raise RuntimeError("Die gewaehlte Zielperson fehlt im Feldkontext.")
    target_local = int(target_positions[0])
    partner_positions = np.flatnonzero(
        field_indices == selection.partner_agent_index
    )
    if len(partner_positions) != 1:
        raise RuntimeError("Der Begegnungspartner fehlt im Feldkontext.")
    partner_local = int(partner_positions[0])

    field_past = past[field_indices]
    field_future = future[field_indices]
    field_predictions = predictions[:, field_indices]
    trajectories = np.concatenate((field_past, field_future), axis=1)
    plot_scene = SceneSample(
        scene_index=selection.scene_index,
        frame_start=int(_numpy(scene["start_frame"])),
        global_start=0,
        global_end=len(field_indices),
        target_local_index=target_local,
        trajectories=trajectories,
    )
    result = {
        "sample_index": selection.scene_index,
        "agent_index": target_local,
        "mode_indices": [best_mode],
        "ade": mode_ade,
        "past": field_past,
        "future": field_future,
        "predictions": field_predictions,
        "agent_ids": agent_ids[field_indices],
        "partner_agent_index": partner_local,
        "collision_metrics": collision_metrics,
    }
    counts = {
        "model_context_agents": int(prediction_mask.sum()),
        "field_context_agents": int(len(field_indices)),
        "target_agent_id": int(agent_ids[selection.target_agent_index]),
    }
    return result, plot_scene, counts


def _teacher_scene_result(
    runtime: TeacherRuntime,
    selection: DenseEncounter,
    seed: int,
) -> tuple[dict[str, Any], SceneSample, dict[str, int]]:
    """Rueckwaertskompatibler Wrapper fuer bestehende Aufrufer."""

    return _model_scene_result(runtime, selection, seed, "teacher")


def trajectory_shape_metrics(points: np.ndarray) -> dict[str, float]:
    """Wie stark eine Trajektorie von einer geraden Verbindung abweicht."""

    points = np.asarray(points, dtype=np.float64)
    finite = np.isfinite(points).all(axis=-1)
    points = points[finite]
    if len(points) < 2:
        return {
            "path_length_m": 0.0,
            "displacement_m": 0.0,
            "path_to_displacement": 1.0,
            "straight_line_rms_m": 0.0,
            "mean_turn_deg": 0.0,
        }
    steps = np.diff(points, axis=0)
    step_lengths = np.linalg.norm(steps, axis=-1)
    path_length = float(step_lengths.sum())
    displacement = float(np.linalg.norm(points[-1] - points[0]))
    line = points[0] + np.linspace(0.0, 1.0, len(points))[:, None] * (
        points[-1] - points[0]
    )
    straight_line_rms = float(
        np.sqrt(np.mean(np.square(points - line).sum(axis=-1)))
    )
    mean_turn = 0.0
    if len(steps) > 1:
        denominator = np.linalg.norm(steps[:-1], axis=-1) * np.linalg.norm(
            steps[1:], axis=-1
        )
        cosine = np.divide(
            (steps[:-1] * steps[1:]).sum(axis=-1),
            denominator,
            out=np.ones_like(denominator),
            where=denominator > np.finfo(np.float64).eps,
        )
        mean_turn = float(
            np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))).mean()
        )
    return {
        "path_length_m": path_length,
        "displacement_m": displacement,
        "path_to_displacement": path_length
        / max(displacement, np.finfo(np.float64).eps),
        "straight_line_rms_m": straight_line_rms,
        "mean_turn_deg": mean_turn,
    }


def _load_model_runtime(
    config: dict[str, Any], model_kind: str
) -> TeacherRuntime | Runtime:
    if model_kind == "teacher":
        runtime = _load_teacher_runtime(config)
        if runtime is None:
            raise ValueError("teacher.enabled muss fuer Teacher true sein.")
        return runtime
    if model_kind == "student":
        return _load_runtime(config)
    raise ValueError("model_kind muss teacher oder student sein.")


def _numbered_output(
    output_path: Path,
    selection: DenseEncounter,
    ordinal: int,
    count: int,
) -> Path:
    if count == 1:
        return output_path
    return output_path.with_name(
        f"{output_path.stem}_anchor_{ordinal:02d}_"
        f"scene_{selection.scene_index:05d}{output_path.suffix}"
    )


def _write_model_vector_field(
    *,
    runtime: TeacherRuntime | Runtime,
    model_kind: str,
    config: dict[str, Any],
    selection: DenseEncounter,
    output_path: Path,
    seed: int,
) -> dict[str, Any]:
    dt_seconds = float(config.get("analysis", {}).get("dt_seconds", 0.4))
    vector_cfg = config.get("vector_field", {})
    result, scene, counts = _model_scene_result(
        runtime, selection, seed, model_kind
    )

    bounds = _scene_bounds(
        scene,
        int(runtime.cfg.past_frames),
        float(vector_cfg.get("box_margin_m", 1.0)),
    )
    grid = vector_cfg.get("grid_points", [25, 15])
    if isinstance(grid, int):
        grid_points = (grid, grid)
    else:
        grid_points = (int(grid[0]), int(grid[1]))
    field = build_context_vector_field(
        scene=scene,
        past_frames=int(runtime.cfg.past_frames),
        dt_seconds=dt_seconds,
        bounds=bounds,
        grid_points=grid_points,
        bandwidth_m=float(vector_cfg.get("bandwidth_m", 0.8)),
        min_weight=float(vector_cfg.get("min_weight", 0.15)),
        include_target=False,
    )
    metrics = context_metrics(
        scene,
        field,
        result,
        dt_seconds,
        neighbor_radius_m=float(vector_cfg.get("neighbor_radius_m", 3.0)),
        min_relevant_neighbors=int(
            vector_cfg.get("min_relevant_neighbors", 3)
        ),
        same_direction_cos=float(vector_cfg.get("same_direction_cos", 0.3)),
        opposite_direction_cos=float(
            vector_cfg.get("opposite_direction_cos", -0.3)
        ),
    )
    metrics.update(counts)
    metrics["collision_metrics"] = result["collision_metrics"]

    model_label = (
        "Teacher (Multi-Agent)"
        if model_kind == "teacher"
        else "Student (Multi-Agent)"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plot_context_vector_field(
        result=result,
        field=field,
        metrics=metrics,
        scene=scene,
        output=output_path,
        dt_seconds=dt_seconds,
        arrow_seconds=float(vector_cfg.get("arrow_seconds", 0.5)),
        show_all_predictions=bool(
            vector_cfg.get("show_all_predictions", True)
        ),
        show_neighbor_predictions=bool(
            vector_cfg.get("show_neighbor_predictions", True)
        ),
        dpi=int(config.get("output", {}).get("dpi", 160)),
        model_label=model_label,
        field_speed_threshold_mps=float(
            vector_cfg.get("field_speed_threshold_mps", 0.05)
        ),
        oncoming_warning_fraction=float(
            vector_cfg.get("oncoming_warning_fraction", 0.2)
        ),
        same_direction_cos=float(vector_cfg.get("same_direction_cos", 0.3)),
        opposite_direction_cos=float(
            vector_cfg.get("opposite_direction_cos", -0.3)
        ),
        neighbors_are_model_input=True,
    )

    target = int(result["agent_index"])
    selected_mode = int(result["mode_indices"][0])
    target_future = result["future"][target]
    target_predictions = result["predictions"][:, target]
    target_valid = np.isfinite(target_future).all(axis=-1)
    target_ade = np.linalg.norm(
        target_predictions[:, target_valid]
        - target_future[None, target_valid],
        axis=-1,
    ).mean(axis=-1)
    selected_prediction_shape = trajectory_shape_metrics(
        target_predictions[selected_mode]
    )
    all_prediction_shapes = [
        trajectory_shape_metrics(prediction)
        for prediction in target_predictions
    ]
    summary = {
        "model_kind": model_kind,
        "checkpoint": str(runtime.checkpoint),
        "model_config": str(runtime.model_config),
        "selection": selection.__dict__,
        "selected_joint_mode": selected_mode,
        "joint_mode_ade_m": float(result["ade"][selected_mode]),
        "target_mode_ade_m": float(target_ade[selected_mode]),
        "target_best_mode": int(np.argmin(target_ade)),
        "context_metrics": metrics,
        "collision_metrics": result["collision_metrics"],
        "trajectory_shape": {
            "observed_past": trajectory_shape_metrics(result["past"][target]),
            "true_future": trajectory_shape_metrics(target_future),
            "selected_prediction": selected_prediction_shape,
            "all_prediction_straight_line_rms_m": [
                shape["straight_line_rms_m"] for shape in all_prediction_shapes
            ],
            "interpretation": (
                "Kleine straight_line_rms_m und path_to_displacement nahe 1 "
                "bedeuten eine fast gerade Trajektorie."
            ),
        },
        "interpretation": (
            f"Multi-Agent-{model_kind.title()} mit gemeinsamem Szenenkontext; "
            "das Feld verwendet nur beobachtete Vergangenheit und ist eine "
            "diagnostische Zusammenfassung, kein Beweis fuer Kausalitaet."
        ),
    }
    summary_path = output_path.with_suffix(".json")
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    return summary


def run_model_vector_fields(
    config: dict[str, Any],
    *,
    output: str | Path,
    model_kind: str = "teacher",
    anchor_count: int = 1,
    anchor_gap_steps: int = 0,
    min_scene_agents: int = 10,
    max_distance_m: float = 0.6,
    opposite_direction_cos: float = -0.3,
    edge_margin_steps: int = 2,
    time_fraction: float | None = None,
    seed: int = 42,
) -> list[Path]:
    """Mehrere Multi-Agent-Vektorfelder eines Modells schreiben."""

    runtime = _load_model_runtime(config, model_kind)
    dt_seconds = float(config.get("analysis", {}).get("dt_seconds", 0.4))
    selections = select_dense_close_encounters(
        runtime,
        dt_seconds=dt_seconds,
        count=anchor_count,
        min_anchor_gap_steps=anchor_gap_steps,
        min_scene_agents=min_scene_agents,
        max_distance_m=max_distance_m,
        opposite_direction_cos=opposite_direction_cos,
        edge_margin_steps=edge_margin_steps,
        time_fraction=time_fraction,
    )
    output_path = _project_path(output)
    written: list[Path] = []
    summaries: list[dict[str, Any]] = []
    for ordinal, selection in enumerate(selections, start=1):
        current_output = _numbered_output(
            output_path, selection, ordinal, len(selections)
        )
        summary = _write_model_vector_field(
            runtime=runtime,
            model_kind=model_kind,
            config=config,
            selection=selection,
            output_path=current_output,
            seed=seed + selection.scene_index,
        )
        written.append(current_output)
        summaries.append(summary)

    if len(written) > 1:
        index_path = output_path.with_name(f"{output_path.stem}_index.json")
        with index_path.open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "model_kind": model_kind,
                    "checkpoint": str(runtime.checkpoint),
                    "anchor_count": len(written),
                    "anchor_gap_steps": anchor_gap_steps,
                    "dt_seconds": dt_seconds,
                    "outputs": [
                        {
                            "png": str(path),
                            "json": str(path.with_suffix(".json")),
                            "selection": summary["selection"],
                            "selected_joint_mode": summary[
                                "selected_joint_mode"
                            ],
                            "joint_mode_ade_m": summary["joint_mode_ade_m"],
                            "target_mode_ade_m": summary[
                                "target_mode_ade_m"
                            ],
                            "trajectory_shape": summary["trajectory_shape"],
                            "collision_metrics": summary[
                                "collision_metrics"
                            ],
                        }
                        for path, summary in zip(written, summaries)
                    ],
                },
                handle,
                indent=2,
                ensure_ascii=False,
            )
    return written


def run_teacher_vector_field(
    config: dict[str, Any],
    *,
    output: str | Path,
    min_scene_agents: int = 10,
    max_distance_m: float = 0.6,
    opposite_direction_cos: float = -0.3,
    edge_margin_steps: int = 2,
    seed: int = 42,
) -> Path:
    """Ein einzelnes Teacher-Vektorfeld schreiben."""

    return run_model_vector_fields(
        config,
        output=output,
        model_kind="teacher",
        anchor_count=1,
        min_scene_agents=min_scene_agents,
        max_distance_m=max_distance_m,
        opposite_direction_cos=opposite_direction_cos,
        edge_margin_steps=edge_margin_steps,
        seed=seed,
    )[0]
