"""Welche Samples analysiert werden: manuell oder automatisch per Richtung.

``mode: bidirectional`` durchsucht die Szenen-Metadaten nach Personen in
beiden Laufrichtungen -- praktisch fuer den bidirektionalen Datensatz, wo
eine zufaellig gewaehlte Szene oft nur einen einzelnen Strom zeigt.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .runtime import Runtime
from .vector_field import SceneSample, SceneStore


def _direction_split_count(
    scene: SceneSample,
    past_frames: int,
    dt_seconds: float,
    min_speed_mps: float = 0.05,
) -> tuple[int, int]:
    """Wie viele Personen einer Szene sich hauptsaechlich in +x bzw. -x bewegen.

    Grob, aber ausreichend fuer die Szenenauswahl: nutzt die mittlere
    x-Geschwindigkeit ueber die beobachteten Frames (der Juelich-Korridor
    verlaeuft entlang x, siehe Trajektorienplots). Zu langsame Spuren
    (unter ``min_speed_mps``) zaehlen zu keiner Richtung.
    """
    observed = scene.trajectories[:, :past_frames]
    if observed.shape[0] == 0 or observed.shape[1] < 2:
        return 0, 0
    mean_vx = (observed[:, -1, 0] - observed[:, 0, 0]) / ((observed.shape[1] - 1) * dt_seconds)
    moving = np.abs(mean_vx) >= min_speed_mps
    positive = int(np.count_nonzero(moving & (mean_vx > 0)))
    negative = int(np.count_nonzero(moving & (mean_vx < 0)))
    return positive, negative


def _select_bidirectional_samples(
    scene_store: SceneStore,
    past_frames: int,
    dt_seconds: float,
    count: int,
    min_per_direction: int,
) -> list[int]:
    """Sample-Indizes aus Szenen mit Personen in beiden Laufrichtungen waehlen.

    Der bidirektionale Juelich-Datensatz enthaelt viele Szenen, in denen
    zufaellig (fast) alle beobachteten Personen gerade in dieselbe Richtung
    laufen -- dann zeigt das Vektorfeld nur einen einzelnen Strom, obwohl der
    Korridor beide Richtungen fuehrt. Diese Funktion durchsucht alle Szenen
    des geladenen Splits und waehlt die mit dem ausgepraegtesten Gegenverkehr
    (die kleinere der beiden Richtungsgruppen ist maximal).
    """
    candidates: list[tuple[int, int]] = []  # (min(positiv, negativ), sample_index)
    for start, _ in scene_store.scene_ranges:
        scene = scene_store.scene_for_sample(start)
        positive, negative = _direction_split_count(scene, past_frames, dt_seconds)
        if positive >= min_per_direction and negative >= min_per_direction:
            candidates.append((min(positive, negative), start))
    if not candidates:
        raise ValueError(
            "Keine Szene mit Personen in beiden Laufrichtungen gefunden "
            f"(min_per_direction={min_per_direction}). sample_selection."
            "min_per_direction verringern oder einen anderen Split/Datensatz waehlen."
        )
    candidates.sort(key=lambda item: -item[0])
    return [sample_index for _, sample_index in candidates[:count]]


def _select_close_encounter_samples(
    scene_store: SceneStore,
    past_frames: int,
    dt_seconds: float,
    count: int,
    max_distance_m: float,
    opposite_direction_cos: float,
    edge_margin_steps: int,
) -> list[int]:
    """Zielpersonen aus zentralen, engen Begegnungen mit Gegenverkehr waehlen."""
    if count < 1:
        raise ValueError("sample_selection.count muss mindestens 1 sein.")
    if max_distance_m <= 0:
        raise ValueError("sample_selection.max_distance_m muss groesser als null sein.")
    if edge_margin_steps < 0:
        raise ValueError("sample_selection.edge_margin_steps darf nicht negativ sein.")

    candidates: list[tuple[float, int, int, float, int]] = []
    for scene_index, (start, _) in enumerate(scene_store.scene_ranges):
        scene = scene_store.scene_for_sample(start)
        trajectories = scene.trajectories
        if len(trajectories) < 2 or trajectories.shape[1] < 2:
            continue

        observed = trajectories[:, :past_frames]
        velocities = (observed[:, -1] - observed[:, 0]) / (
            max(1, observed.shape[1] - 1) * dt_seconds
        )
        speeds = np.linalg.norm(velocities, axis=1)
        observed_points = observed.reshape(-1, 2)
        scene_center = 0.5 * (
            observed_points.min(axis=0) + observed_points.max(axis=0)
        )
        scene_diagonal = max(
            float(np.linalg.norm(observed_points.max(axis=0) - observed_points.min(axis=0))),
            np.finfo(np.float64).eps,
        )
        last_step = trajectories.shape[1] - 1
        temporal_center = 0.5 * last_step

        best: tuple[float, int, float, int] | None = None
        for first in range(len(trajectories)):
            for second in range(first + 1, len(trajectories)):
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
                if not edge_margin_steps <= closest_step <= last_step - edge_margin_steps:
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
                score = closest_distance + 0.35 * spatial_offset + 0.08 * temporal_offset
                item = (score, first, closest_distance, closest_step)
                if best is None or item < best:
                    best = item

        if best is not None:
            score, target_local_index, distance, closest_step = best
            candidates.append(
                (score, scene_index, start + target_local_index, distance, closest_step)
            )

    if not candidates:
        raise ValueError(
            "Keine zentrale enge Begegnung mit Gegenverkehr gefunden "
            f"(max_distance_m={max_distance_m:g}). Grenzwert erhoehen oder "
            "einen anderen Split waehlen."
        )

    candidates.sort()
    selected = candidates[:count]
    for _, scene_index, sample_index, distance, closest_step in selected:
        print(
            "Enge Begegnung gewaehlt: "
            f"Sample {sample_index}, Szene {scene_index}, "
            f"minimaler Abstand {distance:.2f} m bei Schritt {closest_step}"
        )
    return [sample_index for _, _, sample_index, _, _ in selected]


def _resolve_sample_indices(settings: dict[str, Any], runtime: Runtime) -> list[int]:
    selection_settings = settings.get("sample_selection", {})
    mode = str(selection_settings.get("mode", "manual"))
    if mode == "manual":
        sample_indices = settings.get("sample_indices", [0])
        if not isinstance(sample_indices, list) or not sample_indices:
            raise ValueError("analysis.sample_indices muss eine nichtleere Liste sein.")
        return [int(value) for value in sample_indices]
    if mode == "bidirectional":
        if runtime.scene_store is None:
            raise ValueError(
                "sample_selection.mode: bidirectional benoetigt zusaetzlich "
                "vector_field.enabled: true (liefert die Szenen-Metadaten)."
            )
        sample_indices = _select_bidirectional_samples(
            runtime.scene_store,
            int(runtime.cfg.past_frames),
            float(settings.get("dt_seconds", 0.4)),
            int(selection_settings.get("count", 6)),
            int(selection_settings.get("min_per_direction", 2)),
        )
        print(f"Automatisch gewaehlte Samples mit Gegenverkehr: {sample_indices}")
        return sample_indices
    if mode == "close_encounter":
        if runtime.scene_store is None:
            raise ValueError(
                "sample_selection.mode: close_encounter benoetigt zusaetzlich "
                "vector_field.enabled: true (liefert die Szenen-Metadaten)."
            )
        return _select_close_encounter_samples(
            runtime.scene_store,
            int(runtime.cfg.past_frames),
            float(settings.get("dt_seconds", 0.4)),
            int(selection_settings.get("count", 1)),
            float(selection_settings.get("max_distance_m", 0.5)),
            float(selection_settings.get("opposite_direction_cos", -0.3)),
            int(selection_settings.get("edge_margin_steps", 2)),
        )
    raise ValueError(
        "analysis.sample_selection.mode muss manual, bidirectional "
        "oder close_encounter sein."
    )
