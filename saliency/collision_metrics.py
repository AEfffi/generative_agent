"""Kollisions- und Nahkontaktmetriken fuer gemeinsame Szenenvorhersagen.

Alle Groessen sind Abstands-Proxys zwischen getrackten Personenpunkten
(ein Punkt je Person und Zeitschritt). Sie sind ausdruecklich *kein*
Nachweis einer physischen Koerperkollision: Koerperausdehnung, Haltung und
Trackingfehler bleiben unmodelliert. ``collision_free`` bedeutet deshalb
immer nur "kein Punktabstand unter der Schwelle".
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


DEFAULT_THRESHOLDS_M = (0.2, 0.3, 0.4, 0.5)

DEFINITION = (
    "Abstands-Proxys zwischen getrackten Personenpunkten; keine gesicherte "
    "physische Koerperkollision. new_unique_pairs war bei t=0 noch nicht "
    "nachweislich unter derselben Schwelle; Paare ohne beobachteten Anker "
    "zaehlen dabei als neu und stehen zusaetzlich in "
    "new_unique_pairs_unknown_anchor. observed_pairs unterscheidet 'kein "
    "Nahkontakt' von 'nicht beobachtet'."
)


def _threshold_key(value: float) -> str:
    """Stabiler Schluessel je Schwelle.

    ``:g`` haelt die bisherigen Schluessel der Standardschwellen ("0.2" bis
    "0.5") unveraendert, kollabiert aber -- anders als ``:.1f`` -- nicht
    zwei verschiedene Schwellen wie 0,21 m und 0,24 m auf denselben Eintrag.
    """

    return f"{float(value):g}"


def _validated_thresholds(thresholds_m: Sequence[float]) -> list[float]:
    values = [float(value) for value in thresholds_m]
    if not values:
        raise ValueError("thresholds_m darf nicht leer sein.")
    for value in values:
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(
                f"Schwellen muessen endlich und groesser als null sein: {value}."
            )
    keys = [_threshold_key(value) for value in values]
    if len(set(keys)) != len(keys):
        raise ValueError(
            "Zwei Schwellen ergeben denselben Schluessel und wuerden sich "
            f"gegenseitig ueberschreiben: {values}."
        )
    return values


def _empty_threshold_result() -> dict[str, Any]:
    return {
        "unique_pairs": 0,
        "new_unique_pairs": 0,
        "new_unique_pairs_unknown_anchor": 0,
        "pair_steps": 0,
        "max_pairs_in_one_step": 0,
        "affected_agents": 0,
        "collision_free": True,
    }


def _single_trajectory_set_metrics(
    points: np.ndarray,
    valid: np.ndarray,
    anchors: np.ndarray,
    anchor_valid: np.ndarray,
    thresholds_m: Sequence[float],
) -> dict[str, Any]:
    """Abstaende eines gemeinsamen Trajektoriensatzes ``[N,T,2]`` messen."""

    points = np.asarray(points, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    anchors = np.asarray(anchors, dtype=np.float64)
    anchor_valid = np.asarray(anchor_valid, dtype=bool)
    thresholds = _validated_thresholds(thresholds_m)
    if points.ndim != 3 or points.shape[-1] != 2:
        raise ValueError(f"points muss [N,T,2] sein, nicht {points.shape}.")
    if valid.shape != points.shape[:2]:
        raise ValueError("valid muss [N,T] passend zu points sein.")
    if anchors.shape != (points.shape[0], 2):
        raise ValueError("anchors muss [N,2] passend zu points sein.")
    if anchor_valid.shape != (points.shape[0],):
        raise ValueError("anchor_valid muss [N] passend zu points sein.")
    if points.shape[1] < 1:
        raise ValueError("points braucht mindestens einen Zeitschritt.")

    # Nur endliche Punkte duerfen in die Abstaende eingehen; NaN/Inf einer
    # einzelnen Person darf nicht alle Paarabstaende vergiften.
    valid = valid & np.isfinite(points).all(axis=-1)
    anchor_valid = anchor_valid & np.isfinite(anchors).all(axis=-1)

    num_agents, num_steps = points.shape[:2]
    if num_agents < 2:
        # Ohne mindestens zwei Personen gibt es kein Paar. Das Schema bleibt
        # trotzdem vollstaendig, damit Aggregation und Report nicht auf
        # fehlende Schluessel laufen.
        return {
            "agents": int(num_agents),
            "steps": int(num_steps),
            "possible_pairs": 0,
            "observed_pairs": 0,
            "minimum_distance_m": None,
            "minimum_distance_step": None,
            "thresholds_m": {
                _threshold_key(threshold): _empty_threshold_result()
                for threshold in thresholds
            },
        }

    first, second = np.triu_indices(num_agents, 1)
    pair_valid = valid[first] & valid[second]
    finite_points = np.where(
        np.isfinite(points).all(axis=-1, keepdims=True), points, 0.0
    )
    pair_distances = np.linalg.norm(
        finite_points[first] - finite_points[second], axis=-1
    )
    pair_distances = np.where(pair_valid, pair_distances, np.inf)
    observed_pairs = int(pair_valid.any(axis=1).sum())
    flat_index = int(np.argmin(pair_distances))
    minimum = float(pair_distances.reshape(-1)[flat_index])
    minimum_step = flat_index % num_steps
    if not np.isfinite(minimum):
        minimum_value: float | None = None
        minimum_step_value: int | None = None
    else:
        minimum_value = minimum
        minimum_step_value = minimum_step + 1

    finite_anchors = np.where(
        np.isfinite(anchors).all(axis=-1, keepdims=True), anchors, 0.0
    )
    anchor_distances = np.linalg.norm(
        finite_anchors[first] - finite_anchors[second], axis=-1
    )
    anchor_pair_valid = anchor_valid[first] & anchor_valid[second]
    threshold_results: dict[str, Any] = {}
    for threshold in thresholds:
        below = pair_distances < threshold
        ever = below.any(axis=1)
        at_anchor = anchor_pair_valid & (anchor_distances < threshold)
        newly_close = ever & ~at_anchor
        # Ohne beobachteten Anker ist unbekannt, ob das Paar schon bei t=0
        # nah war. Die Zaehlung bleibt konservativ ("neu"), macht den
        # Unsicherheitsanteil aber sichtbar statt ihn zu verschweigen.
        unknown_anchor = newly_close & ~anchor_pair_valid
        affected_pairs = np.flatnonzero(ever)
        affected_agents = np.unique(
            np.concatenate(
                (first[affected_pairs], second[affected_pairs]), axis=0
            )
        ) if len(affected_pairs) else np.empty(0, dtype=np.int64)
        threshold_results[_threshold_key(threshold)] = {
            "unique_pairs": int(ever.sum()),
            "new_unique_pairs": int(newly_close.sum()),
            "new_unique_pairs_unknown_anchor": int(unknown_anchor.sum()),
            "pair_steps": int(below.sum()),
            "max_pairs_in_one_step": int(below.sum(axis=0).max()),
            "affected_agents": int(len(affected_agents)),
            "collision_free": bool(not ever.any()),
        }

    return {
        "agents": int(num_agents),
        "steps": int(num_steps),
        "possible_pairs": int(len(first)),
        "observed_pairs": observed_pairs,
        "minimum_distance_m": minimum_value,
        "minimum_distance_step": minimum_step_value,
        "thresholds_m": threshold_results,
    }


def _optional_float(value: float) -> float | None:
    """NaN/Inf zu ``None`` machen, damit das JSON streng gueltig bleibt."""

    number = float(value)
    return number if np.isfinite(number) else None


def joint_collision_metrics(
    *,
    predictions: np.ndarray,
    anchors: np.ndarray,
    future: np.ndarray,
    future_valid: np.ndarray,
    selected_mode: int,
    target_agent_index: int,
    partner_agent_index: int,
    thresholds_m: Sequence[float] = DEFAULT_THRESHOLDS_M,
) -> dict[str, Any]:
    """Modi, Ground Truth und ausgewaehltes Begegnungspaar vergleichen.

    Die Metriken sind Abstands-Proxys zwischen getrackten Personenpunkten.
    Sie beweisen keine physische Koerperkollision.
    """

    predictions = np.asarray(predictions, dtype=np.float64)
    anchors = np.asarray(anchors, dtype=np.float64)
    future = np.asarray(future, dtype=np.float64)
    future_valid = np.asarray(future_valid, dtype=bool)
    thresholds = _validated_thresholds(thresholds_m)
    if predictions.ndim != 4 or predictions.shape[-1] != 2:
        raise ValueError("predictions muss [M,N,T,2] sein.")
    if predictions.shape[0] < 1:
        raise ValueError("predictions braucht mindestens einen Modus.")
    if predictions.shape[2] < 1:
        raise ValueError("predictions braucht mindestens einen Zeitschritt.")
    if predictions.shape[1] < 2:
        # Ein Begegnungspaar und jede Paarstatistik brauchen zwei Personen.
        # Stillschweigend Nullen zu liefern wuerde eine leere Szene wie eine
        # nachweislich kontaktfreie Szene aussehen lassen.
        raise ValueError(
            "Fuer Paarmetriken werden mindestens zwei Personen im "
            f"Modellkontext benoetigt, vorhanden: {predictions.shape[1]}."
        )
    if future.shape != predictions.shape[1:]:
        raise ValueError("future muss [N,T,2] passend zu predictions sein.")
    if future_valid.shape != future.shape[:2]:
        raise ValueError("future_valid muss [N,T] passend zu future sein.")
    if anchors.shape != (predictions.shape[1], 2):
        raise ValueError("anchors muss [N,2] passend zu predictions sein.")
    if not 0 <= selected_mode < predictions.shape[0]:
        raise ValueError("selected_mode liegt ausserhalb der vorhandenen Modi.")
    if not 0 <= target_agent_index < predictions.shape[1]:
        raise ValueError("target_agent_index ist ungueltig.")
    if not 0 <= partner_agent_index < predictions.shape[1]:
        raise ValueError("partner_agent_index ist ungueltig.")
    if int(target_agent_index) == int(partner_agent_index):
        # Sonst waere der "Abstand" des Begegnungspaares konstant null und
        # saehe wie ein perfekter Treffer aus.
        raise ValueError(
            "target_agent_index und partner_agent_index muessen zwei "
            "verschiedene Personen bezeichnen."
        )

    prediction_valid = np.isfinite(predictions).all(axis=-1)
    anchor_valid = np.isfinite(anchors).all(axis=-1)
    modes = []
    for mode_index, mode_points in enumerate(predictions):
        mode_metrics = _single_trajectory_set_metrics(
            mode_points,
            prediction_valid[mode_index],
            anchors,
            anchor_valid,
            thresholds,
        )
        mode_metrics["mode_index"] = int(mode_index)
        modes.append(mode_metrics)

    ground_truth = _single_trajectory_set_metrics(
        future,
        future_valid & np.isfinite(future).all(axis=-1),
        anchors,
        anchor_valid,
        thresholds,
    )
    selected = modes[selected_mode]

    pair_prediction_valid = (
        prediction_valid[:, target_agent_index]
        & prediction_valid[:, partner_agent_index]
    )
    finite_predictions = np.where(
        np.isfinite(predictions).all(axis=-1, keepdims=True), predictions, 0.0
    )
    target_prediction_distances = np.linalg.norm(
        finite_predictions[:, target_agent_index]
        - finite_predictions[:, partner_agent_index],
        axis=-1,
    )
    target_prediction_distances = np.where(
        pair_prediction_valid, target_prediction_distances, np.inf
    )
    gt_pair_valid = (
        future_valid[target_agent_index]
        & future_valid[partner_agent_index]
        & np.isfinite(future[target_agent_index]).all(axis=-1)
        & np.isfinite(future[partner_agent_index]).all(axis=-1)
    )
    finite_future = np.where(
        np.isfinite(future).all(axis=-1, keepdims=True), future, 0.0
    )
    gt_pair_distances = np.linalg.norm(
        finite_future[target_agent_index] - finite_future[partner_agent_index],
        axis=-1,
    )
    comparable_gt = np.where(gt_pair_valid, gt_pair_distances, np.inf)
    gt_min = float(comparable_gt.min())
    selected_pair = target_prediction_distances[selected_mode]
    selected_pair_min = float(selected_pair.min())

    mode_aggregates: dict[str, Any] = {}
    for threshold in thresholds:
        key = _threshold_key(threshold)
        unique_counts = np.asarray(
            [mode["thresholds_m"][key]["unique_pairs"] for mode in modes],
            dtype=np.float64,
        )
        new_counts = np.asarray(
            [mode["thresholds_m"][key]["new_unique_pairs"] for mode in modes],
            dtype=np.float64,
        )
        mode_aggregates[key] = {
            "unique_pairs_min": int(unique_counts.min()),
            "unique_pairs_median": float(np.median(unique_counts)),
            "unique_pairs_max": int(unique_counts.max()),
            "new_unique_pairs_min": int(new_counts.min()),
            "new_unique_pairs_median": float(np.median(new_counts)),
            "new_unique_pairs_max": int(new_counts.max()),
            "collision_free_modes": int((unique_counts == 0).sum()),
            "modes": int(len(modes)),
        }

    return {
        "definition": DEFINITION,
        "thresholds_m": [float(value) for value in thresholds],
        "modes": int(predictions.shape[0]),
        "steps": int(predictions.shape[2]),
        "selected_mode_index": int(selected_mode),
        "selected_mode": selected,
        "all_modes": modes,
        "all_modes_aggregate": mode_aggregates,
        "ground_truth": ground_truth,
        "selected_pair": {
            "target_agent_index": int(target_agent_index),
            "partner_agent_index": int(partner_agent_index),
            "selected_mode_minimum_distance_m": _optional_float(
                selected_pair_min
            ),
            "selected_mode_minimum_distance_step": (
                int(selected_pair.argmin()) + 1
                if np.isfinite(selected_pair_min)
                else None
            ),
            "all_modes_minimum_distance_m": [
                _optional_float(value)
                for value in target_prediction_distances.min(axis=1)
            ],
            "ground_truth_minimum_distance_m": _optional_float(gt_min),
            "ground_truth_minimum_distance_step": (
                int(comparable_gt.argmin()) + 1 if np.isfinite(gt_min) else None
            ),
            "ground_truth_observed_steps": int(gt_pair_valid.sum()),
            "predicted_observed_steps": int(
                pair_prediction_valid[selected_mode].sum()
            ),
        },
    }
