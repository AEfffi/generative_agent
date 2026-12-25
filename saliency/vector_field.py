"""Raeumlicher Szenenkontext und beobachtungsbasiertes Bewegungsfeld."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SceneSample:
    """Alle Trajektorien eines Szenenfensters und die Zielperson darin."""

    scene_index: int
    frame_start: int
    global_start: int
    global_end: int
    target_local_index: int
    trajectories: np.ndarray  # [N, T, 2]


@dataclass(frozen=True)
class SceneStore:
    """Im Pickle erhaltene Zuordnung einzelner Samples zu gemeinsamen Szenen."""

    trajectories: np.ndarray
    scene_ranges: tuple[tuple[int, int], ...]
    frame_starts: np.ndarray

    @classmethod
    def from_pickle(cls, path: str | Path) -> "SceneStore":
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Szenen-Pickle nicht gefunden: {path}")
        with path.open("rb") as handle:
            data = pickle.load(handle)
        required = ("traj", "seq_start_end", "frame_list")
        missing = [key for key in required if key not in data]
        if missing:
            raise KeyError(f"Fehlende Szenen-Metadaten in {path}: {missing}")

        trajectories = np.asarray(data["traj"], dtype=np.float64)
        ranges = tuple((int(start), int(end)) for start, end in data["seq_start_end"])
        frame_starts = np.asarray(data["frame_list"], dtype=np.int64)
        if trajectories.ndim != 3 or trajectories.shape[-1] != 2:
            raise ValueError(f"Unerwartete Trajektorienform in {path}: {trajectories.shape}")
        if len(ranges) != len(frame_starts):
            raise ValueError("seq_start_end und frame_list haben verschiedene Laengen.")
        if not ranges or ranges[0][0] != 0 or ranges[-1][1] != len(trajectories):
            raise ValueError("Die Szenenbereiche decken die Trajektorien nicht vollstaendig ab.")
        for previous, current in zip(ranges, ranges[1:]):
            if previous[1] != current[0]:
                raise ValueError("Die Szenenbereiche sind nicht lueckenlos.")
        return cls(trajectories, ranges, frame_starts)

    def scene_for_sample(self, sample_index: int) -> SceneSample:
        if not 0 <= sample_index < len(self.trajectories):
            raise IndexError(
                f"Sample {sample_index} liegt ausserhalb von 0..{len(self.trajectories)-1}."
            )
        ends = np.fromiter((end for _, end in self.scene_ranges), dtype=np.int64)
        scene_index = int(np.searchsorted(ends, sample_index, side="right"))
        start, end = self.scene_ranges[scene_index]
        if not start <= sample_index < end:
            raise RuntimeError("Sample konnte keiner Szene zugeordnet werden.")
        return SceneSample(
            scene_index=scene_index,
            frame_start=int(self.frame_starts[scene_index]),
            global_start=start,
            global_end=end,
            target_local_index=sample_index - start,
            trajectories=self.trajectories[start:end],
        )


@dataclass(frozen=True)
class ContextVectorField:
    """Geglaettetes Geschwindigkeitsfeld der beobachteten Nachbarn."""

    x: np.ndarray
    y: np.ndarray
    u: np.ndarray
    v: np.ndarray
    weight: np.ndarray
    mask: np.ndarray
    source_positions: np.ndarray
    source_velocities: np.ndarray
    other_observations: np.ndarray
    bandwidth_m: float
    min_weight: float


def _resolve_frame_range(
    total_frames: int, frame_range: tuple[int, int] | None, past_frames: int | None
) -> tuple[int, int]:
    """Fensterwahl vereinheitlichen: ``frame_range`` schlaegt ``past_frames``.

    ``frame_range`` benutzt Slice-Semantik ``[start:end]`` und braucht
    mindestens zwei Stuetzstellen, weil ein Geschwindigkeitsfeld aus
    Schrittsegmenten gebaut wird.
    """
    if frame_range is None:
        if past_frames is None:
            raise ValueError("Entweder frame_range oder past_frames angeben.")
        frame_range = (0, int(past_frames))
    start, end = (int(frame_range[0]), int(frame_range[1]))
    if start < 0 or end > total_frames:
        raise ValueError(
            f"frame_range {(start, end)} liegt ausserhalb von 0..{total_frames}."
        )
    if end - start < 2:
        raise ValueError(
            f"frame_range {(start, end)} enthaelt weniger als zwei Zeitpunkte."
        )
    return start, end


def _segment_samples(
    observed: np.ndarray, dt_seconds: float
) -> tuple[np.ndarray, np.ndarray]:
    """Mittelpunkte und Geschwindigkeiten aller Schrittsegmente eines Fensters.

    Segmente mit fehlendem Anfangs- oder Endpunkt fallen heraus. Im
    Vergangenheitsteil einer gefilterten Szene passiert das nie, im
    Zukunftsteil dagegen regelmaessig: nicht jede Person hat eine
    vollstaendige Weiterbahn.
    """
    if dt_seconds <= 0:
        raise ValueError("dt_seconds muss groesser als null sein.")
    if not len(observed) or observed.shape[1] < 2:
        empty = np.empty((0, 2), dtype=np.float64)
        return empty, empty
    starts = observed[:, :-1]
    ends = observed[:, 1:]
    positions = 0.5 * (starts + ends)
    velocities = (ends - starts) / dt_seconds
    usable = np.isfinite(positions).all(axis=-1) & np.isfinite(velocities).all(
        axis=-1
    )
    return positions[usable], velocities[usable]


def _observed_neighbor_segments(
    scene: SceneSample,
    past_frames: int,
    dt_seconds: float,
    include_target: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    observed = scene.trajectories[:, :past_frames]
    if not include_target:
        observed = np.delete(observed, scene.target_local_index, axis=0)
    positions, velocities = _segment_samples(observed, dt_seconds)
    return positions, velocities, observed


def _gaussian_weights(
    flat_points: np.ndarray, source_positions: np.ndarray, bandwidth_m: float
) -> np.ndarray:
    delta = flat_points[:, None, :] - source_positions[None, :, :]
    squared_distance = np.square(delta).sum(axis=-1)
    return np.exp(-0.5 * squared_distance / bandwidth_m**2)


def kernel_velocity_at(
    points: np.ndarray,
    source_positions: np.ndarray,
    source_velocities: np.ndarray,
    bandwidth_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-gewichtete mittlere Geschwindigkeit (Vektor-Mittel) an Punkten.

    Bei Gegenverkehr in derselben Nachbarschaft koennen sich die Vektoren
    teilweise aufheben (ein Nachbar nach links, einer nach rechts mit
    aehnlichem Tempo -> kleiner Summenvektor). Siehe :func:`kernel_mean_speed_at`
    fuer den Vergleichswert, der das aufdeckt.
    """

    points = np.asarray(points, dtype=np.float64)
    if points.shape[-1] != 2:
        raise ValueError("points muss auf der letzten Achse x/y enthalten.")
    if bandwidth_m <= 0:
        raise ValueError("bandwidth_m muss groesser als null sein.")
    flat_points = points.reshape(-1, 2)
    if not len(source_positions):
        return (
            np.zeros_like(points, dtype=np.float64),
            np.zeros(points.shape[:-1], dtype=np.float64),
        )
    weights = _gaussian_weights(flat_points, source_positions, bandwidth_m)
    weight_sum = weights.sum(axis=-1)
    velocity = weights @ source_velocities
    velocity /= np.maximum(weight_sum[:, None], np.finfo(np.float64).eps)
    return velocity.reshape(points.shape), weight_sum.reshape(points.shape[:-1])


def kernel_mean_speed_at(
    points: np.ndarray,
    source_positions: np.ndarray,
    source_velocities: np.ndarray,
    bandwidth_m: float,
) -> np.ndarray:
    """Gauss-gewichteter mittlerer Geschwindigkeits-BETRAG (nicht Vektor-Mittel).

    Der Vergleich ``|kernel_velocity_at(...)| vs. kernel_mean_speed_at(...)``
    zeigt an, ob das Vektorfeld an einem Punkt durch Gegenverkehr ausgeloescht
    wurde: ein kleiner Summenvektor bei gleichzeitig hoher mittlerer
    Geschwindigkeit bedeutet, dass sich dort Bewegungen in unterschiedliche
    Richtungen gegenseitig aufheben, statt dass schlicht niemand da ist.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.shape[-1] != 2:
        raise ValueError("points muss auf der letzten Achse x/y enthalten.")
    if bandwidth_m <= 0:
        raise ValueError("bandwidth_m muss groesser als null sein.")
    flat_points = points.reshape(-1, 2)
    if not len(source_positions):
        return np.zeros(points.shape[:-1], dtype=np.float64)
    weights = _gaussian_weights(flat_points, source_positions, bandwidth_m)
    weight_sum = weights.sum(axis=-1)
    speeds = np.linalg.norm(source_velocities, axis=-1)
    mean_speed = weights @ speeds
    mean_speed /= np.maximum(weight_sum, np.finfo(np.float64).eps)
    return mean_speed.reshape(points.shape[:-1])


def classify_neighbor_direction(
    neighbor_velocity: np.ndarray,
    target_velocity: np.ndarray,
    same_direction_cos: float = 0.3,
    opposite_direction_cos: float = -0.3,
) -> str:
    """Nachbar-Bewegung relativ zur Zielperson einordnen.

    Kosinus-Aehnlichkeit der beiden Geschwindigkeitsvektoren:
    ``> same_direction_cos`` = "gleiche_richtung" (laeuft mit),
    ``< opposite_direction_cos`` = "entgegenkommend" (laeuft entgegen),
    dazwischen (oder eine der beiden Geschwindigkeiten ~0) = "querend".
    """
    target_speed = float(np.linalg.norm(target_velocity))
    neighbor_speed = float(np.linalg.norm(neighbor_velocity))
    if target_speed < 1e-6 or neighbor_speed < 1e-6:
        return "querend"
    cosine = float(np.dot(neighbor_velocity, target_velocity) / (target_speed * neighbor_speed))
    if cosine > same_direction_cos:
        return "gleiche_richtung"
    if cosine < opposite_direction_cos:
        return "entgegenkommend"
    return "querend"


def build_vector_field_from_trajectories(
    trajectories: np.ndarray,
    dt_seconds: float,
    bounds: tuple[float, float, float, float],
    *,
    frame_range: tuple[int, int] | None = None,
    past_frames: int | None = None,
    exclude_index: int | None = None,
    grid_points: tuple[int, int] = (25, 15),
    bandwidth_m: float = 0.8,
    min_weight: float = 0.15,
) -> ContextVectorField:
    """Vektorfeld aus einem beliebigen Zeitfenster beliebiger Bahnen.

    ``trajectories`` ist ein Array ``[N, T, 2]`` und darf sowohl beobachtete
    als auch vorhergesagte Bahnen enthalten -- die Funktion kennt den
    Unterschied nicht. Genau das macht den Vergleich "echtes Feld gegen
    vom Modell vorhergesagtes Feld" moeglich.
    """

    trajectories = np.asarray(trajectories, dtype=np.float64)
    if trajectories.ndim != 3 or trajectories.shape[-1] != 2:
        raise ValueError(
            f"trajectories muss die Form [N, T, 2] haben, nicht {trajectories.shape}."
        )
    nx, ny = (int(grid_points[0]), int(grid_points[1]))
    if nx < 2 or ny < 2:
        raise ValueError("grid_points muss in beiden Richtungen mindestens 2 sein.")
    if min_weight < 0:
        raise ValueError("min_weight darf nicht negativ sein.")
    xmin, xmax, ymin, ymax = (float(value) for value in bounds)
    if not xmin < xmax or not ymin < ymax:
        raise ValueError(f"Ungueltige Feldgrenzen: {bounds}")

    start, end = _resolve_frame_range(
        trajectories.shape[1], frame_range, past_frames
    )
    observed = trajectories[:, start:end]
    if exclude_index is not None:
        observed = np.delete(observed, exclude_index, axis=0)
    positions, velocities = _segment_samples(observed, dt_seconds)

    x_axis = np.linspace(xmin, xmax, nx)
    y_axis = np.linspace(ymin, ymax, ny)
    grid_x, grid_y = np.meshgrid(x_axis, y_axis)
    grid_points_xy = np.stack((grid_x, grid_y), axis=-1)
    field, weight = kernel_velocity_at(
        grid_points_xy, positions, velocities, bandwidth_m
    )
    mask = weight >= min_weight
    u = np.where(mask, field[..., 0], np.nan)
    v = np.where(mask, field[..., 1], np.nan)
    return ContextVectorField(
        x=grid_x,
        y=grid_y,
        u=u,
        v=v,
        weight=weight,
        mask=mask,
        source_positions=positions,
        source_velocities=velocities,
        other_observations=observed,
        bandwidth_m=bandwidth_m,
        min_weight=min_weight,
    )


def build_context_vector_field(
    scene: SceneSample,
    past_frames: int,
    dt_seconds: float,
    bounds: tuple[float, float, float, float],
    grid_points: tuple[int, int] = (25, 15),
    bandwidth_m: float = 0.8,
    min_weight: float = 0.15,
    include_target: bool = False,
    frame_range: tuple[int, int] | None = None,
) -> ContextVectorField:
    """Vektorfeld aus den Segmenten einer Szene bauen.

    Ohne ``frame_range`` bleibt es beim bisherigen Verhalten: das Fenster ist
    ``[0, past_frames)``, also ausschliesslich beobachtete Vergangenheit.
    Mit ``frame_range`` laesst sich jedes andere Fenster waehlen, auch eines
    im Zukunftsteil von ``scene.trajectories``.
    """

    return build_vector_field_from_trajectories(
        scene.trajectories,
        dt_seconds,
        bounds,
        frame_range=frame_range,
        past_frames=past_frames,
        exclude_index=None if include_target else scene.target_local_index,
        grid_points=grid_points,
        bandwidth_m=bandwidth_m,
        min_weight=min_weight,
    )


@dataclass(frozen=True)
class FieldFrame:
    """Ein Zeitschritt einer Feldsequenz."""

    index: int
    frame_start: int
    frame_end: int
    time_seconds: float
    field: ContextVectorField


def build_field_sequence(
    trajectories: np.ndarray,
    dt_seconds: float,
    bounds: tuple[float, float, float, float],
    *,
    frame_range: tuple[int, int] | None = None,
    window_steps: int = 1,
    stride: int = 1,
    time_origin_frame: int = 0,
    exclude_index: int | None = None,
    grid_points: tuple[int, int] = (25, 15),
    bandwidth_m: float = 0.8,
    min_weight: float = 0.15,
) -> list[FieldFrame]:
    """Zeitaufgeloeste Folge von Geschwindigkeitsfeldern.

    Im Gegensatz zum zeitlich plattgedrueckten Kontextfeld entsteht hier pro
    Schrittsegment ein eigenes Feld. ``window_steps`` poolt mehrere
    aufeinanderfolgende Segmente, falls ein einzelner Schritt zu duenn besetzt
    ist. ``time_origin_frame`` legt fest, welcher Frame als t = 0 gilt.
    """

    trajectories = np.asarray(trajectories, dtype=np.float64)
    if trajectories.ndim != 3 or trajectories.shape[-1] != 2:
        raise ValueError(
            f"trajectories muss die Form [N, T, 2] haben, nicht {trajectories.shape}."
        )
    if window_steps < 1:
        raise ValueError("window_steps muss mindestens 1 sein.")
    if stride < 1:
        raise ValueError("stride muss mindestens 1 sein.")

    start, end = _resolve_frame_range(
        trajectories.shape[1], frame_range, trajectories.shape[1]
    )
    if end - start < window_steps + 1:
        raise ValueError(
            f"frame_range {(start, end)} ist fuer window_steps={window_steps} zu kurz."
        )

    frames: list[FieldFrame] = []
    for ordinal, begin in enumerate(range(start, end - window_steps, stride)):
        stop = begin + window_steps + 1
        field = build_vector_field_from_trajectories(
            trajectories,
            dt_seconds,
            bounds,
            frame_range=(begin, stop),
            exclude_index=exclude_index,
            grid_points=grid_points,
            bandwidth_m=bandwidth_m,
            min_weight=min_weight,
        )
        centre = 0.5 * (begin + stop - 1)
        frames.append(
            FieldFrame(
                index=ordinal,
                frame_start=begin,
                frame_end=stop,
                time_seconds=float((centre - time_origin_frame) * dt_seconds),
                field=field,
            )
        )
    return frames


def field_agreement(
    reference: ContextVectorField, other: ContextVectorField
) -> dict[str, Any]:
    """Zwei Felder auf demselben Gitter vergleichen.

    Ausgewertet werden nur Zellen, die in beiden Feldern belegt sind. Der
    gewichtete Winkel benutzt die Belegung des Referenzfeldes, damit fast
    leere Randzellen das Ergebnis nicht dominieren.
    """

    if reference.x.shape != other.x.shape:
        raise ValueError("Beide Felder muessen auf demselben Gitter liegen.")
    mask = reference.mask & other.mask
    cells = int(mask.sum())
    if not cells:
        return {
            "cells": 0,
            "mean_angle_deg": None,
            "weighted_mean_angle_deg": None,
            "mean_cosine": None,
            "reversed_cell_fraction": None,
            "speed_ratio": None,
            "rms_velocity_error_mps": None,
        }

    first = np.stack((reference.u[mask], reference.v[mask]), axis=-1)
    second = np.stack((other.u[mask], other.v[mask]), axis=-1)
    first_norm = np.linalg.norm(first, axis=-1)
    second_norm = np.linalg.norm(second, axis=-1)
    scale = first_norm * second_norm
    usable = scale > np.finfo(np.float64).eps
    cosine = np.divide(
        (first * second).sum(axis=-1), scale, out=np.zeros_like(scale), where=usable
    )
    angles = np.degrees(np.arccos(np.clip(cosine[usable], -1.0, 1.0)))
    weights = reference.weight[mask][usable]
    weight_sum = float(weights.sum())
    return {
        "cells": cells,
        "mean_angle_deg": float(angles.mean()) if angles.size else None,
        "weighted_mean_angle_deg": (
            float((angles * weights).sum() / weight_sum) if weight_sum > 0 else None
        ),
        "mean_cosine": float(cosine[usable].mean()) if usable.any() else None,
        "reversed_cell_fraction": (
            float((angles > 90.0).mean()) if angles.size else None
        ),
        "speed_ratio": (
            float(second_norm.mean() / first_norm.mean())
            if first_norm.mean() > np.finfo(np.float64).eps
            else None
        ),
        "rms_velocity_error_mps": float(
            np.sqrt(np.mean(np.square(second - first).sum(axis=-1)))
        ),
    }


def _relevant_neighbor_mask(
    last_positions: np.ndarray,
    target_position: np.ndarray,
    radius_m: float,
    min_count: int,
) -> np.ndarray:
    """Welche Nachbarn (per letzter beobachteter Position) als "relevant" zaehlen.

    Alle innerhalb ``radius_m`` um die Zielperson; sind das weniger als
    ``min_count``, werden stattdessen die ``min_count`` naechsten genommen
    (Fallback fuer duenn besetzte Szenen). Verhindert, dass die Gesamtzahl
    aller im Sichtfeld beobachteten Personen (oft Dutzende, ueber den ganzen
    Korridor verteilt) als "sozialer Kontext" missverstanden wird, obwohl nur
    ein bis zwei davon tatsaechlich in der Naehe der Zielperson sind.
    """
    if not len(last_positions):
        return np.zeros(0, dtype=bool)
    distances = np.linalg.norm(last_positions - target_position[None], axis=-1)
    mask = distances <= radius_m
    fallback_count = min(min_count, len(distances))
    if mask.sum() < fallback_count:
        order = np.argsort(distances)[:fallback_count]
        mask = np.zeros(len(distances), dtype=bool)
        mask[order] = True
    return mask


def neighbor_counts_at(
    positions: np.ndarray, radius_m: float
) -> np.ndarray:
    """Wie viele andere Personen je Person innerhalb ``radius_m`` liegen.

    ``positions`` ist ein Array ``[N, 2]`` eines einzelnen Zeitpunkts. Genau
    diese Groesse steht als "Nachbarn im Radius" in den Feldabbildungen (siehe
    :func:`_relevant_neighbor_mask`); hier ohne den Mindestanzahl-Fallback,
    damit sie als Verteilungsgroesse ueber viele Szenen vergleichbar bleibt.
    """

    positions = np.asarray(positions, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[-1] != 2:
        raise ValueError(
            f"positions muss die Form [N, 2] haben, nicht {positions.shape}."
        )
    finite = np.isfinite(positions).all(axis=-1)
    positions = positions[finite]
    if len(positions) < 2:
        return np.zeros(len(positions), dtype=np.int64)
    distances = np.linalg.norm(
        positions[:, None, :] - positions[None, :, :], axis=-1
    )
    np.fill_diagonal(distances, np.inf)
    return (distances <= float(radius_m)).sum(axis=1).astype(np.int64)


def _angle_degrees(first: np.ndarray, second: np.ndarray) -> float | None:
    first_norm = float(np.linalg.norm(first))
    second_norm = float(np.linalg.norm(second))
    if first_norm < 1e-10 or second_norm < 1e-10:
        return None
    cosine = float(np.dot(first, second) / (first_norm * second_norm))
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


_DIRECTION_KEYS = ("gleiche_richtung", "entgegenkommend", "querend")


def context_metrics(
    scene: SceneSample,
    field: ContextVectorField,
    result: dict[str, Any],
    dt_seconds: float,
    neighbor_radius_m: float = 3.0,
    min_relevant_neighbors: int = 3,
    same_direction_cos: float = 0.3,
    opposite_direction_cos: float = -0.3,
) -> dict[str, Any]:
    """Leicht lesbare Abstands-, Richtungs- und Ausloeschungsgroessen berechnen.

    ``other_agents`` ist die Gesamtzahl aller beobachteten Personen im
    Sichtfeld der Szene (kann bei belebten Aufnahmen in die Hunderte gehen);
    ``relevant_neighbors`` ist die kleinere, tatsaechlich aussagekraeftige
    Zahl innerhalb von ``neighbor_radius_m`` um die Zielperson (siehe
    :func:`_relevant_neighbor_mask`). Davon wird zusaetzlich gezaehlt, wie
    viele der Zielperson entgegenkommen statt nur nah zu sein (siehe
    :func:`classify_neighbor_direction`) -- sonst geht Gegenverkehr in der
    reinen Nachbarzahl unter, obwohl er fuer die Interpretation entscheidend
    ist. ``field_cancellation_ratio`` warnt, wenn das gemittelte Vektorfeld
    durch gegenlaeufige Bewegungen kleingerechnet wurde (siehe
    :func:`kernel_mean_speed_at`).
    """

    agent = int(result["agent_index"])
    target_past = np.asarray(result["past"][agent])
    target_position = target_past[-1]
    local_velocity, local_weight = kernel_velocity_at(
        target_position[None],
        field.source_positions,
        field.source_velocities,
        field.bandwidth_m,
    )
    local_velocity = local_velocity[0]
    local_mean_speed = float(
        kernel_mean_speed_at(
            target_position[None], field.source_positions, field.source_velocities, field.bandwidth_m
        )[0]
    )
    cancellation_ratio = (
        float(np.linalg.norm(local_velocity) / local_mean_speed) if local_mean_speed > 1e-9 else None
    )
    selected = np.asarray(result["mode_indices"], dtype=np.int64)
    prediction_endpoint = result["predictions"][selected, agent, -1].mean(axis=0)
    prediction_displacement = prediction_endpoint - target_position
    observed_velocity = (target_past[-1] - target_past[-2]) / dt_seconds

    direction_counts = dict.fromkeys(_DIRECTION_KEYS, 0)
    if len(field.other_observations):
        last_positions = field.other_observations[:, -1]
        neighbor_velocities = (
            field.other_observations[:, -1] - field.other_observations[:, -2]
        ) / dt_seconds
        distances = np.linalg.norm(last_positions - target_position[None], axis=-1)
        nearest_distance = float(distances.min())
        nearest_direction = classify_neighbor_direction(
            neighbor_velocities[int(distances.argmin())],
            observed_velocity,
            same_direction_cos,
            opposite_direction_cos,
        )
        relevant_mask = _relevant_neighbor_mask(
            last_positions, target_position, neighbor_radius_m, min_relevant_neighbors
        )
        relevant_neighbors = int(relevant_mask.sum())
        for velocity in neighbor_velocities[relevant_mask]:
            direction_counts[
                classify_neighbor_direction(
                    velocity, observed_velocity, same_direction_cos, opposite_direction_cos
                )
            ] += 1
    else:
        nearest_distance = None
        nearest_direction = None
        relevant_neighbors = 0

    oncoming_fraction = (
        direction_counts["entgegenkommend"] / relevant_neighbors if relevant_neighbors else 0.0
    )

    return {
        "scene_index": scene.scene_index,
        "scene_frame_start": scene.frame_start,
        "scene_agents": int(len(scene.trajectories)),
        "other_agents": int(len(field.other_observations)),
        "relevant_neighbors": relevant_neighbors,
        "neighbor_radius_m": float(neighbor_radius_m),
        "relevant_direction_counts": direction_counts,
        "oncoming_fraction": float(oncoming_fraction),
        "nearest_neighbor_m": nearest_distance,
        "nearest_neighbor_direction": nearest_direction,
        "local_field_velocity_mps": [float(value) for value in local_velocity],
        "local_field_speed_mps": float(np.linalg.norm(local_velocity)),
        "local_field_mean_speed_mps": local_mean_speed,
        "field_cancellation_ratio": cancellation_ratio,
        "local_field_weight": float(local_weight[0]),
        "observed_velocity_mps": [float(value) for value in observed_velocity],
        "prediction_displacement_m": [float(value) for value in prediction_displacement],
        "prediction_vs_field_angle_deg": _angle_degrees(
            prediction_displacement, local_velocity
        ),
        "observed_vs_field_angle_deg": _angle_degrees(observed_velocity, local_velocity),
    }


_DIRECTION_COLORS = {"gleiche_richtung": "tab:blue", "entgegenkommend": "tab:red", "querend": "0.5"}
_DIRECTION_LABELS = {
    "gleiche_richtung": "Nachbar: gleiche Richtung",
    "entgegenkommend": "Nachbar: entgegenkommend",
    "querend": "Nachbar: querend",
}


def _selected_neighbor_prediction_paths(
    result: dict[str, Any], field: ContextVectorField
) -> tuple[int, list[tuple[np.ndarray, np.ndarray]]]:
    """Nachbar-Past und -Zukunft desselben gemeinsamen Modus zuordnen.

    ``field.other_observations`` behaelt beim Entfernen der Zielperson die
    Agentenreihenfolge bei. Dadurch kann jede beobachtete Nachbarbahn exakt
    mit der Vorhersage desselben Agenten verbunden werden. Die Funktion
    verlangt bewusst genau einen gemeinsamen Modus: mehrere Modi aller
    Nachbarn gleichzeitig wuerden die Abbildung unlesbar machen und die
    Zuordnung einer gemeinsamen Szenenhypothese verschleiern.
    """

    predictions = np.asarray(result["predictions"], dtype=np.float64)
    if predictions.ndim != 4 or predictions.shape[-1] != 2:
        raise ValueError(
            "result['predictions'] muss [M,A,T,2] enthalten, nicht "
            f"{predictions.shape}."
        )
    selected = np.asarray(result["mode_indices"], dtype=np.int64).reshape(-1)
    if len(selected) != 1:
        raise ValueError(
            "Nachbar-Zukuenfte brauchen genau einen gemeinsamen Modus."
        )
    mode_index = int(selected[0])
    if not 0 <= mode_index < predictions.shape[0]:
        raise IndexError("Der ausgewaehlte gemeinsame Modus ist ungueltig.")

    target_index = int(result["agent_index"])
    if not 0 <= target_index < predictions.shape[1]:
        raise IndexError("Der Zielagent ist fuer die Vorhersagen ungueltig.")
    neighbor_indices = np.delete(
        np.arange(predictions.shape[1], dtype=np.int64), target_index
    )
    observations = np.asarray(field.other_observations, dtype=np.float64)
    if len(observations) != len(neighbor_indices):
        raise ValueError(
            "Beobachtete Nachbarn und Modellvorhersagen haben verschiedene "
            f"Agentenzahlen ({len(observations)} vs. {len(neighbor_indices)})."
        )
    return mode_index, [
        (observation, predictions[mode_index, agent_index])
        for observation, agent_index in zip(observations, neighbor_indices)
    ]


def plot_context_vector_field(
    result: dict[str, Any],
    field: ContextVectorField,
    metrics: dict[str, Any],
    scene: SceneSample | None,
    output: str | Path,
    dt_seconds: float,
    arrow_seconds: float = 0.5,
    show_all_predictions: bool = True,
    dpi: int = 150,
    model_label: str = "Student",
    field_speed_threshold_mps: float = 0.05,
    oncoming_warning_fraction: float = 0.2,
    same_direction_cos: float = 0.3,
    opposite_direction_cos: float = -0.3,
    neighbors_are_model_input: bool = False,
    show_neighbor_predictions: bool = True,
) -> None:
    """Nachbarn, lokale Beobachtungsrichtung und Modellvorhersage darstellen.

    Das Feld ist eine diagnostische Zusammenfassung der beobachteten
    Vergangenheit (t <= 0, siehe :func:`_observed_neighbor_segments`).
    ``neighbors_are_model_input`` unterscheidet das historische
    Einzelpersonenmodell vom aktuellen Multi-Agent-Modell. Auch im zweiten
    Fall ist das geglaettete Feld selbst kein Modellinput und kein Beweis
    fuer einen kausalen Effekt. Nachbar-Trajektorien werden nach
    Laufrichtung relativ zur Zielperson eingefaerbt (siehe
    :func:`classify_neighbor_direction`), damit Gegenverkehr sichtbar wird,
    statt in der reinen Nachbarzahl unterzugehen. Der Winkelvergleich in der
    Infobox wird unterdrueckt, wenn das lokale Feld zu langsam ist oder ein
    grosser Anteil der Nachbarn entgegenkommt (dann gibt es keine einzelne
    aussagekraeftige Vergleichsrichtung).
    """

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if arrow_seconds <= 0:
        raise ValueError("arrow_seconds muss groesser als null sein.")
    agent = int(result["agent_index"])
    past = result["past"][agent]
    future = result["future"][agent]
    predictions = result["predictions"][:, agent]
    selected = result["mode_indices"]
    num_hypotheses = predictions.shape[0]
    target_velocity = np.asarray(metrics["observed_velocity_mps"])
    neighbor_prediction_mode: int | None = None
    neighbor_prediction_paths: list[tuple[np.ndarray, np.ndarray]] = []
    if show_neighbor_predictions and neighbors_are_model_input:
        (
            neighbor_prediction_mode,
            neighbor_prediction_paths,
        ) = _selected_neighbor_prediction_paths(result, field)
    encounter_trajectory = None
    encounter_distance = None
    encounter_step = None
    if scene is not None:
        target_full = scene.trajectories[scene.target_local_index]
        best_encounter: tuple[float, int, np.ndarray] | None = None
        for local_index, trajectory in enumerate(scene.trajectories):
            if local_index == scene.target_local_index:
                continue
            neighbor_velocity = (
                trajectory[past.shape[0] - 1] - trajectory[0]
            ) / (max(1, past.shape[0] - 1) * dt_seconds)
            if classify_neighbor_direction(
                neighbor_velocity,
                target_velocity,
                same_direction_cos,
                opposite_direction_cos,
            ) != "entgegenkommend":
                continue
            distances = np.linalg.norm(target_full - trajectory, axis=-1)
            finite = np.isfinite(distances)
            if not finite.any():
                continue
            comparable = np.where(finite, distances, np.inf)
            closest_step = int(np.argmin(comparable))
            candidate = (float(distances[closest_step]), closest_step, trajectory)
            if best_encounter is None or candidate[:2] < best_encounter[:2]:
                best_encounter = candidate
        if best_encounter is not None:
            encounter_distance, encounter_step, encounter_trajectory = best_encounter

    # Eigene Flaeche fuer die Infobox oberhalb der Karte: bei box_mode "scene"
    # kann die Zielperson ueberall in der sichtbaren Flaeche liegen (nicht
    # mehr zwingend in der Mitte) -- eine in die Kartenflaeche gezeichnete Box
    # wuerde sie dann verdecken.
    fig = plt.figure(figsize=(12.5, 10.5), layout="constrained")
    grid = fig.add_gridspec(3, 1, height_ratios=(1.9, 5, 0.9), hspace=0.04)
    ax_info = fig.add_subplot(grid[0])
    ax_info.axis("off")
    ax = fig.add_subplot(grid[1])
    ax_legend = fig.add_subplot(grid[2])
    ax_legend.axis("off")
    if field.mask.any():
        max_weight = float(field.weight.max())
        if max_weight > 0:
            density = field.weight / max_weight
            ax.contourf(
                field.x,
                field.y,
                density,
                levels=np.linspace(0, 1, 8),
                cmap="Blues",
                alpha=0.18,
                zorder=0,
            )
        speed = np.hypot(field.u, field.v)
        arrows = ax.quiver(
            field.x[field.mask],
            field.y[field.mask],
            field.u[field.mask],
            field.v[field.mask],
            speed[field.mask],
            cmap="viridis",
            angles="xy",
            scale_units="xy",
            scale=1.0 / arrow_seconds,
            width=0.0035,
            alpha=0.8,
            zorder=1,
            label="Beobachtungsrichtung (Feld, nur Vergangenheit)",
        )
        fig.colorbar(arrows, ax=ax, pad=0.02, label="lokale Geschwindigkeit [m/s]")

    seen_direction_labels: set[str] = set()
    for neighbor_ordinal, trajectory in enumerate(field.other_observations):
        velocity = (trajectory[-1] - trajectory[-2]) / dt_seconds
        direction = classify_neighbor_direction(
            velocity, target_velocity, same_direction_cos, opposite_direction_cos
        )
        color = _DIRECTION_COLORS[direction]
        label = _DIRECTION_LABELS[direction] if direction not in seen_direction_labels else None
        seen_direction_labels.add(direction)
        ax.plot(
            *trajectory.T,
            "o-",
            color=color,
            alpha=0.6,
            ms=2.5,
            lw=1.0,
            label=label,
            zorder=2,
        )
        if neighbor_prediction_paths:
            observed_path, predicted_future = neighbor_prediction_paths[
                neighbor_ordinal
            ]
            if not np.array_equal(observed_path, trajectory, equal_nan=True):
                raise RuntimeError(
                    "Die Zuordnung von Nachbar-Past und -Zukunft ist inkonsistent."
                )
            finite_future = np.isfinite(predicted_future).all(axis=-1)
            if finite_future.any():
                connected_future = np.concatenate(
                    (trajectory[-1:, :], predicted_future[finite_future]),
                    axis=0,
                )
                ax.plot(
                    *connected_future.T,
                    linestyle=(0, (3, 2)),
                    color=color,
                    alpha=0.38,
                    lw=0.9,
                    zorder=2.5,
                )
        ax.quiver(
            trajectory[-1, 0],
            trajectory[-1, 1],
            velocity[0],
            velocity[1],
            color=color,
            angles="xy",
            scale_units="xy",
            scale=1.0 / arrow_seconds,
            width=0.006,
            alpha=0.9,
            zorder=3,
        )

    if neighbor_prediction_paths:
        ax.plot(
            [],
            [],
            linestyle=(0, (3, 2)),
            color="0.25",
            alpha=0.7,
            lw=1.0,
            label=(
                "gestrichelt: vorhergesagte Nachbar-Zukunft "
                f"(gemeinsamer Modus {neighbor_prediction_mode})"
            ),
        )

    if encounter_trajectory is not None and encounter_step is not None:
        # Die Zukunft des Begegnungspartners dient nur dazu, die automatisch
        # gewaehlte enge Kreuzung sichtbar zu machen. Das Vektorfeld selbst
        # bleibt weiterhin strikt auf die Vergangenheit beschraenkt.
        ax.plot(
            *encounter_trajectory.T,
            "--",
            color="purple",
            lw=2.1,
            alpha=0.9,
            label="Begegnungspartner (echte Bahn, nur Visualisierung)",
            zorder=4,
        )
        target_full = scene.trajectories[scene.target_local_index]
        ax.plot(
            [target_full[encounter_step, 0], encounter_trajectory[encounter_step, 0]],
            [target_full[encounter_step, 1], encounter_trajectory[encounter_step, 1]],
            ":",
            color="purple",
            lw=2,
            label=f"engste Begegnung: {encounter_distance:.2f} m",
            zorder=7,
        )
        ax.scatter(
            [target_full[encounter_step, 0], encounter_trajectory[encounter_step, 0]],
            [target_full[encounter_step, 1], encounter_trajectory[encounter_step, 1]],
            s=58,
            facecolors="white",
            edgecolors="purple",
            linewidths=1.8,
            zorder=8,
        )

    if show_all_predictions:
        for prediction in predictions:
            ax.plot(*prediction.T, color="tab:blue", alpha=0.12, lw=0.9, zorder=2)
        ax.plot([], [], color="tab:blue", alpha=0.5, lw=0.9,
                label=f"alle {num_hypotheses} Hypothesen")
    for mode_index in selected:
        ax.plot(
            *predictions[mode_index].T,
            "o-",
            color="tab:orange",
            ms=3.2,
            lw=2.3,
            label=f"beste von {num_hypotheses} Hypothesen ({mode_index})",
            zorder=5,
        )
    ax.plot(
        *future.T,
        "o-",
        color="tab:green",
        ms=3.2,
        lw=2.3,
        label="echte Zukunft",
        zorder=5,
    )
    ax.plot(*past.T, "o-", color="black", ms=3.5, lw=2, label="Zielperson (Beobachtung)", zorder=6)
    ax.plot(
        *past[-1], marker="*", color="gold", ms=16, mec="black", mew=0.8,
        zorder=7, label="t = 0 (letzte Beobachtung)",
    )

    nearest = metrics["nearest_neighbor_m"]
    nearest_dir = metrics.get("nearest_neighbor_direction")
    nearest_dir_text = f", {nearest_dir.replace('_', ' ')}" if nearest_dir else ""
    nearest_text = (
        "–" if nearest is None else f"{nearest:.2f} m{nearest_dir_text} (< 0,5 m = enger Kontakt)"
    )
    obs_seconds = past.shape[0] * dt_seconds
    pred_seconds = future.shape[0] * dt_seconds
    field_speed = metrics["local_field_speed_mps"]
    angle = metrics["prediction_vs_field_angle_deg"]
    oncoming_fraction = metrics["oncoming_fraction"]
    if angle is None or field_speed < field_speed_threshold_mps:
        angle_line = (
            f"Beobachtungsrichtung zu langsam fuer Winkelvergleich "
            f"(< {field_speed_threshold_mps:g} m/s)"
        )
    elif oncoming_fraction > oncoming_warning_fraction:
        angle_line = (
            f"Bidirektionaler Verkehr erkannt ({oncoming_fraction:.0%} entgegenkommend) -- "
            "einzelne Vergleichsrichtung nicht aussagekraeftig"
        )
    else:
        angle_line = (
            f"Beste von {num_hypotheses} Hypothesen ↔ Beobachtungsrichtung: {angle:.1f}°"
        )
    counts = metrics["relevant_direction_counts"]
    cancellation = metrics.get("field_cancellation_ratio")
    cancel_line = ""
    if cancellation is not None and cancellation < 0.5:
        cancel_line = (
            "\n⚠ Feld teils durch Gegenverkehr ausgeloescht "
            f"(Summenvektor nur {cancellation:.0%} der mittleren Geschwindigkeit)"
        )
    encounter_line = ""
    if encounter_distance is not None and encounter_step is not None:
        encounter_line = (
            f"\nengste Gegenbegegnung im ganzen Fenster: "
            f"{encounter_distance:.2f} m bei Schritt {encounter_step}"
        )
    if neighbors_are_model_input:
        model_context_line = (
            f"✓ Das {model_label}-Modell verarbeitet die Personen gemeinsam "
            "als Szenenkontext.\n"
            "  Das geglaettete Feld ist eine Nach-hoc-Zusammenfassung, "
            "kein Beweis fuer Kausalitaet."
        )
    else:
        model_context_line = (
            f"⚠ Das {model_label}-Modell erhaelt diese Nachbarn nicht als Eingabe --\n"
            "  das Feld ist Diagnostik im Nachhinein, keine Modellursache."
        )
    context_count_line = ""
    if metrics.get("model_context_agents") is not None:
        context_label = model_label.split(" ", 1)[0]
        context_count_line = (
            f"\n{context_label}-Kontext: "
            f"{metrics['model_context_agents']} Personen; "
            f"Feld aus {metrics['field_context_agents']} voll beobachteten Personen"
        )
    collision_line = ""
    collision = metrics.get("collision_metrics")
    if isinstance(collision, dict):
        predicted = collision.get("selected_mode", {})
        ground_truth = collision.get("ground_truth", {})
        selected_pair = collision.get("selected_pair", {})
        pred_thresholds = predicted.get("thresholds_m", {})
        gt_thresholds = ground_truth.get("thresholds_m", {})

        def close_counts(source, key):
            values = source.get(key, {})
            return (
                int(values.get("unique_pairs", 0)),
                int(values.get("new_unique_pairs", 0)),
            )

        pred_02, pred_new_02 = close_counts(pred_thresholds, "0.2")
        pred_04, pred_new_04 = close_counts(pred_thresholds, "0.4")
        gt_02, gt_new_02 = close_counts(gt_thresholds, "0.2")
        gt_04, gt_new_04 = close_counts(gt_thresholds, "0.4")
        pred_min = predicted.get("minimum_distance_m")
        gt_min = ground_truth.get("minimum_distance_m")
        pair_pred = selected_pair.get("selected_mode_minimum_distance_m")
        pair_gt = selected_pair.get("ground_truth_minimum_distance_m")

        def distance_text(value):
            return "n/a" if value is None else f"{float(value):.2f} m"

        collision_line = (
            "\nNahkontakt-Proxys aller vorhergesagten Personen: "
            f"min {distance_text(pred_min)}; Paare <0,2 m {pred_02} "
            f"(neu {pred_new_02}), <0,4 m {pred_04} (neu {pred_new_04})\n"
            "Echte Zukunft: "
            f"min {distance_text(gt_min)}; Paare <0,2 m {gt_02} "
            f"(neu {gt_new_02}), <0,4 m {gt_04} (neu {gt_new_04})\n"
            "Ausgewaehltes Begegnungspaar: Modell "
            f"{distance_text(pair_pred)} / echt {distance_text(pair_gt)}\n"
            "Abstaende sind Punkt-Proxys, kein sicherer "
            "Koerperkollisionsnachweis."
        )
    info = (
        f"Nachbarn im Radius: {metrics['relevant_neighbors']} von "
        f"{metrics['other_agents']} im Sichtfeld\n"
        f"  davon entgegenkommend: {counts['entgegenkommend']}  "
        f"gleiche Richtung: {counts['gleiche_richtung']}  querend: {counts['querend']}\n"
        f"naechster Abstand: {nearest_text}\n"
        f"Beobachtung {obs_seconds:.1f} s / Vorhersage {pred_seconds:.1f} s\n"
        f"{angle_line}{encounter_line}{cancel_line}{context_count_line}"
        f"{collision_line}\n"
        f"{model_context_line}"
    )
    ax_info.text(
        0.0,
        1.0,
        info,
        transform=ax_info.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.95},
    )
    ax.set_xlim(float(field.x.min()), float(field.x.max()))
    ax.set_ylim(float(field.y.min()), float(field.y.max()))
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(
        f"{model_label} · Sample {result['sample_index']} · "
        "Bewegungsfeld der Nachbarn (Vergangenheit, t ≤ 0)",
        fontsize=12,
        pad=8,
    )
    ax.grid(alpha=0.2)
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax_legend.legend(
        unique.values(),
        unique.keys(),
        loc="center",
        ncol=3,
        fontsize=8.5,
        frameon=False,
    )
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
