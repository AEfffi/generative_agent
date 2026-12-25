from pathlib import Path

import numpy as np
import pytest

from saliency.vector_field import (
    SceneSample,
    SceneStore,
    _relevant_neighbor_mask,
    _selected_neighbor_prediction_paths,
    build_context_vector_field,
    classify_neighbor_direction,
    context_metrics,
    kernel_mean_speed_at,
    kernel_velocity_at,
)


def _scene(trajectories: np.ndarray, target: int = 0) -> SceneSample:
    return SceneSample(
        scene_index=0,
        frame_start=10,
        global_start=0,
        global_end=len(trajectories),
        target_local_index=target,
        trajectories=trajectories,
    )


def test_scene_store_maps_samples_at_scene_boundaries(tmp_path: Path):
    import pickle

    path = tmp_path / "scenes.pkl"
    data = {
        "traj": np.zeros((5, 4, 2)),
        "seq_start_end": [(0, 2), (2, 5)],
        "frame_list": np.asarray([10, 20]),
    }
    with path.open("wb") as handle:
        pickle.dump(data, handle)

    store = SceneStore.from_pickle(path)
    assert store.scene_for_sample(0).scene_index == 0
    assert store.scene_for_sample(1).target_local_index == 1
    assert store.scene_for_sample(2).scene_index == 1
    assert store.scene_for_sample(4).target_local_index == 2
    with pytest.raises(IndexError):
        store.scene_for_sample(5)


def test_neighbor_field_excludes_target_and_points_in_neighbor_direction():
    # Ziel bewegt sich nach oben; einziger Nachbar bewegt sich mit 1 m/s nach rechts.
    target = np.asarray([[0.0, 0.0], [0.0, 1.0], [0.0, 2.0]])
    neighbor = np.asarray([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    scene = _scene(np.stack((target, neighbor)))
    field = build_context_vector_field(
        scene,
        past_frames=3,
        dt_seconds=1.0,
        bounds=(-1.0, 4.0, -1.0, 3.0),
        grid_points=(5, 4),
        bandwidth_m=1.0,
        min_weight=0.0,
        include_target=False,
    )

    assert field.other_observations.shape[0] == 1
    assert np.allclose(field.source_velocities, [[1.0, 0.0], [1.0, 0.0]])
    assert np.allclose(field.u, 1.0)
    assert np.allclose(field.v, 0.0)


def test_field_uses_no_future_points():
    past_target = np.asarray([[0.0, 0.0], [0.0, 0.5], [0.0, 1.0]])
    past_neighbor = np.asarray([[1.0, 0.0], [1.5, 0.0], [2.0, 0.0]])
    first = np.stack(
        (
            np.vstack((past_target, [[100.0, 100.0]])),
            np.vstack((past_neighbor, [[200.0, 200.0]])),
        )
    )
    second = first.copy()
    second[:, 3] = -999.0
    kwargs = dict(
        past_frames=3,
        dt_seconds=1.0,
        bounds=(-1.0, 3.0, -1.0, 2.0),
        grid_points=(4, 3),
        bandwidth_m=0.7,
        min_weight=0.0,
        include_target=False,
    )
    field_a = build_context_vector_field(_scene(first), **kwargs)
    field_b = build_context_vector_field(_scene(second), **kwargs)
    np.testing.assert_allclose(field_a.u, field_b.u)
    np.testing.assert_allclose(field_a.v, field_b.v)
    np.testing.assert_allclose(field_a.weight, field_b.weight)


def test_kernel_velocity_returns_zero_without_sources():
    points = np.zeros((2, 3, 2))
    velocity, weight = kernel_velocity_at(
        points, np.empty((0, 2)), np.empty((0, 2)), bandwidth_m=1.0
    )
    np.testing.assert_array_equal(velocity, np.zeros_like(points))
    np.testing.assert_array_equal(weight, np.zeros((2, 3)))


def test_relevant_neighbor_mask_uses_radius_then_falls_back_to_k_nearest():
    target = np.array([0.0, 0.0])
    # Abstaende: 1, 2, 5, 10 -- nur die ersten zwei liegen im Radius 3.
    positions = np.array([[1.0, 0.0], [0.0, 2.0], [5.0, 0.0], [0.0, 10.0]])

    in_radius = _relevant_neighbor_mask(positions, target, radius_m=3.0, min_count=1)
    assert in_radius.tolist() == [True, True, False, False]

    # min_count=3 > 2 im Radius -> Fallback auf die 3 naechsten insgesamt.
    fallback = _relevant_neighbor_mask(positions, target, radius_m=3.0, min_count=3)
    assert fallback.tolist() == [True, True, True, False]

    # Keine Nachbarn -> leere, aber gueltige Maske.
    empty = _relevant_neighbor_mask(np.empty((0, 2)), target, radius_m=3.0, min_count=3)
    assert empty.shape == (0,)


def test_context_metrics_relevant_neighbors_is_smaller_than_total():
    # Zielperson steht still bei (0,0); ein naher Nachbar bei x=1, drei weit
    # entfernte bei x=50/51/52 (weit ausserhalb von neighbor_radius_m).
    target = np.asarray([[0.0, 0.0]] * 3)
    near = np.asarray([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    far = [np.asarray([[50.0 + i, 0.0]] * 3) for i in range(3)]
    scene = _scene(np.stack([target, near, *far]))

    field = build_context_vector_field(
        scene, past_frames=3, dt_seconds=1.0,
        bounds=(-2.0, 55.0, -2.0, 2.0), grid_points=(4, 3),
        bandwidth_m=1.0, min_weight=0.0, include_target=False,
    )
    result = {
        "agent_index": 0,
        "past": target[None],
        "mode_indices": [0],
        "predictions": np.zeros((1, 1, 1, 2)),
    }
    metrics = context_metrics(
        scene, field, result, dt_seconds=1.0,
        neighbor_radius_m=3.0, min_relevant_neighbors=1,
    )
    assert metrics["other_agents"] == 4  # alle Nachbarn im Sichtfeld
    assert metrics["relevant_neighbors"] == 1  # nur der eine nahe


def test_classify_neighbor_direction_same_opposite_and_crossing():
    target_velocity = np.array([1.0, 0.0])
    assert classify_neighbor_direction(np.array([1.0, 0.0]), target_velocity) == "gleiche_richtung"
    assert classify_neighbor_direction(np.array([-1.0, 0.0]), target_velocity) == "entgegenkommend"
    assert classify_neighbor_direction(np.array([0.0, 1.0]), target_velocity) == "querend"
    # Steht die Zielperson oder der Nachbar (fast) still, ist die Richtung
    # nicht bestimmbar -- default auf "querend" statt einer falschen Aussage.
    assert classify_neighbor_direction(np.array([0.0, 0.0]), target_velocity) == "querend"


def test_kernel_mean_speed_at_ignores_direction_unlike_kernel_velocity_at():
    # Zwei Quellen am selben Ort, entgegengesetzte Geschwindigkeit gleichen
    # Betrags: der Vektor-Mittelwert loescht sich aus, der Betrags-Mittelwert
    # nicht -- genau der Unterschied, der Gegenverkehr im Feld aufdeckt.
    point = np.array([[0.0, 0.0]])
    positions = np.array([[0.0, 0.0], [0.0, 0.0]])
    velocities = np.array([[1.0, 0.0], [-1.0, 0.0]])
    vector_field, _ = kernel_velocity_at(point, positions, velocities, bandwidth_m=1.0)
    mean_speed = kernel_mean_speed_at(point, positions, velocities, bandwidth_m=1.0)
    np.testing.assert_allclose(vector_field, [[0.0, 0.0]], atol=1e-9)
    np.testing.assert_allclose(mean_speed, [1.0])


def test_context_metrics_flags_field_cancellation_from_oncoming_traffic():
    # Zielperson laeuft von (0,0) nach (0,1) [Geschwindigkeit (0,1)].
    target = np.asarray([[0.0, 0.0], [0.0, 1.0]])
    # Nachbar A laeuft mit (gleiche Richtung), Nachbar B entgegen -- beide im
    # selben Abstand zur Zielperson, damit sich die Vektoren exakt aufheben.
    same_direction = np.asarray([[1.0, 0.0], [1.0, 1.0]])
    opposite_direction = np.asarray([[-1.0, 2.0], [-1.0, 1.0]])
    scene = _scene(np.stack([target, same_direction, opposite_direction]))

    field = build_context_vector_field(
        scene, past_frames=2, dt_seconds=1.0,
        bounds=(-2.0, 2.0, -2.0, 2.0), grid_points=(4, 3),
        bandwidth_m=1.0, min_weight=0.0, include_target=False,
    )
    result = {
        "agent_index": 0,
        "past": target[None],
        "mode_indices": [0],
        "predictions": np.zeros((1, 1, 1, 2)),
    }
    metrics = context_metrics(
        scene, field, result, dt_seconds=1.0,
        neighbor_radius_m=3.0, min_relevant_neighbors=1,
    )

    assert metrics["relevant_direction_counts"] == {
        "gleiche_richtung": 1, "entgegenkommend": 1, "querend": 0,
    }
    assert metrics["oncoming_fraction"] == pytest.approx(0.5)
    assert metrics["nearest_neighbor_direction"] == "gleiche_richtung"
    # Gleich starker Gegenverkehr am selben Ort hebt den Summenvektor fast
    # vollstaendig auf, obwohl tatsaechlich Bewegung stattfindet.
    assert metrics["local_field_speed_mps"] == pytest.approx(0.0, abs=1e-9)
    assert metrics["local_field_mean_speed_mps"] == pytest.approx(1.0)
    assert metrics["field_cancellation_ratio"] == pytest.approx(0.0, abs=1e-9)


def test_selected_neighbor_prediction_paths_keep_agent_identity_and_joint_mode():
    # Zielperson steht absichtlich in der Mitte der Agentenachse. Nach ihrem
    # Entfernen muss die Feldreihenfolge [Agent 0, Agent 2] erhalten bleiben.
    trajectories = np.asarray(
        [
            [[0.0, 0.0], [1.0, 0.0]],
            [[0.0, 1.0], [1.0, 1.0]],
            [[3.0, 0.0], [2.0, 0.0]],
        ]
    )
    field = build_context_vector_field(
        _scene(trajectories, target=1),
        past_frames=2,
        dt_seconds=1.0,
        bounds=(-1.0, 4.0, -1.0, 2.0),
        grid_points=(3, 3),
        bandwidth_m=1.0,
        min_weight=0.0,
        include_target=False,
    )
    predictions = np.zeros((2, 3, 2, 2), dtype=np.float64)
    predictions[1, 0] = [[1.5, 0.0], [2.0, 0.0]]
    predictions[1, 1] = [[1.5, 1.0], [2.0, 1.0]]
    predictions[1, 2] = [[1.5, 0.0], [1.0, 0.0]]
    result = {
        "agent_index": 1,
        "mode_indices": [1],
        "predictions": predictions,
    }

    mode, paths = _selected_neighbor_prediction_paths(result, field)

    assert mode == 1
    assert len(paths) == 2
    np.testing.assert_array_equal(paths[0][0], trajectories[0])
    np.testing.assert_array_equal(paths[0][1], predictions[1, 0])
    np.testing.assert_array_equal(paths[1][0], trajectories[2])
    np.testing.assert_array_equal(paths[1][1], predictions[1, 2])


def test_selected_neighbor_prediction_paths_reject_multiple_modes():
    trajectories = np.asarray(
        [
            [[0.0, 0.0], [1.0, 0.0]],
            [[0.0, 1.0], [1.0, 1.0]],
        ]
    )
    field = build_context_vector_field(
        _scene(trajectories),
        past_frames=2,
        dt_seconds=1.0,
        bounds=(-1.0, 2.0, -1.0, 2.0),
        grid_points=(3, 3),
        bandwidth_m=1.0,
        min_weight=0.0,
        include_target=False,
    )
    result = {
        "agent_index": 0,
        "mode_indices": [0, 1],
        "predictions": np.zeros((2, 2, 2, 2)),
    }
    with pytest.raises(ValueError, match="genau einen gemeinsamen Modus"):
        _selected_neighbor_prediction_paths(result, field)
