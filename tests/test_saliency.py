import json

import numpy as np
import pytest
import torch
from types import SimpleNamespace

from saliency.plotting import _fixed_radius_bounds, _scene_bounds
from saliency.collision_metrics import (
    DEFAULT_THRESHOLDS_M,
    _single_trajectory_set_metrics,
    joint_collision_metrics,
)
from saliency.predict import (
    _coordinate_indices,
    _indices_from_setting,
    _leave_one_target_edge_out_effects,
    _normalize_saliency,
    _rms_jacobian,
    _target_counterfactual_effects,
)
from saliency.runtime import _validate_model_io_shapes
from saliency.selection import _select_close_encounter_samples
from saliency.teacher_vector_field import select_dense_close_encounter
from saliency.teacher_vector_field import select_dense_close_encounters
from saliency.teacher_vector_field import trajectory_shape_metrics
from saliency.vector_field import SceneStore


def test_target_counterfactual_effect_separates_position_from_current_step():
    baseline = torch.tensor([[1.0, 0.0], [3.0, 0.0], [6.0, 0.0]])
    counterfactual = torch.tensor([[1.2, 0.0], [3.4, 0.0], [6.7, 0.0]])

    position, step = _target_counterfactual_effects(
        baseline, counterfactual
    )

    torch.testing.assert_close(position, torch.tensor([0.2, 0.4, 0.7]))
    # The current-step effect does not mistake accumulated offset for a new
    # influence: counterfactual displacements are 1.2, 2.2, and 3.3 m.
    torch.testing.assert_close(step, torch.tensor([0.2, 0.2, 0.3]))


def test_target_edge_effect_masks_each_active_step_in_a_separate_rollout(
    monkeypatch,
):
    baseline = torch.zeros(1, 1, 3, 3, 2)
    seen_masks = []

    def fake_predict_relative(
        _runtime, modified, _input_tensor, _seed, *, input_key
    ):
        edge_mask = modified["social_edge_mask"]
        seen_masks.append(edge_mask.clone())
        masked = torch.nonzero(~edge_mask, as_tuple=False)
        assert masked.shape == (1, 4)
        _, step, target, _sender = masked[0].tolist()
        prediction = baseline.clone()
        prediction[0, 0, target, step:, 0] = 0.25
        return prediction

    monkeypatch.setattr(
        "saliency.predict._predict_relative", fake_predict_relative
    )
    active = np.zeros((3, 3), dtype=bool)
    active[0, 1] = True
    active[2, 1] = True
    result = _leave_one_target_edge_out_effects(
        SimpleNamespace(),
        {"past_traj": torch.zeros(1)},
        baseline,
        mode_index=0,
        target_agent_index=0,
        input_agent_indices=[1],
        seed=42,
        input_key="past_traj",
        active_step_mask=active,
    )

    assert len(seen_masks) == 2
    assert torch.nonzero(~seen_masks[0], as_tuple=False).tolist() == [
        [0, 0, 0, 1]
    ]
    assert torch.nonzero(~seen_masks[1], as_tuple=False).tolist() == [
        [0, 2, 0, 1]
    ]
    np.testing.assert_allclose(
        result["step_displacement_m"], [[0.25, np.nan, 0.25]], equal_nan=True
    )


def test_joint_collision_metrics_counts_new_contacts_and_modes():
    anchors = np.asarray([[0.0, 0.0], [1.0, 0.0], [3.0, 0.0]])
    predictions = np.asarray(
        [
            [
                [[0.0, 0.0], [0.0, 0.0]],
                [[0.15, 0.0], [0.10, 0.0]],
                [[3.0, 0.0], [3.0, 0.0]],
            ],
            [
                [[0.0, 0.0], [0.0, 0.0]],
                [[1.0, 0.0], [1.0, 0.0]],
                [[3.0, 0.0], [3.0, 0.0]],
            ],
        ]
    )
    future = np.asarray(
        [
            [[0.0, 0.0], [0.0, 0.0]],
            [[0.35, 0.0], [0.30, 0.0]],
            [[3.0, 0.0], [3.0, 0.0]],
        ]
    )

    metrics = joint_collision_metrics(
        predictions=predictions,
        anchors=anchors,
        future=future,
        future_valid=np.ones((3, 2), dtype=bool),
        selected_mode=0,
        target_agent_index=0,
        partner_agent_index=1,
    )

    assert metrics["selected_mode"]["thresholds_m"]["0.2"]["unique_pairs"] == 1
    assert metrics["selected_mode"]["thresholds_m"]["0.2"]["new_unique_pairs"] == 1
    assert metrics["all_modes_aggregate"]["0.2"]["collision_free_modes"] == 1
    assert metrics["ground_truth"]["thresholds_m"]["0.4"]["unique_pairs"] == 1
    assert metrics["selected_pair"]["selected_mode_minimum_distance_m"] == pytest.approx(0.1)


def test_joint_collision_metrics_does_not_call_preexisting_contact_new():
    anchors = np.asarray([[0.0, 0.0], [0.1, 0.0]])
    predictions = np.asarray(
        [[[[0.0, 0.0]], [[0.05, 0.0]]]]
    )
    future = predictions[0]

    metrics = joint_collision_metrics(
        predictions=predictions,
        anchors=anchors,
        future=future,
        future_valid=np.ones((2, 1), dtype=bool),
        selected_mode=0,
        target_agent_index=0,
        partner_agent_index=1,
    )

    threshold = metrics["selected_mode"]["thresholds_m"]["0.2"]
    assert threshold["unique_pairs"] == 1
    assert threshold["new_unique_pairs"] == 0


def _pair_scene(agents: int = 2, steps: int = 2):
    """Minimalszene: alle Personen stehen mit 1 m Abstand nebeneinander."""

    anchors = np.stack(
        (np.arange(agents, dtype=np.float64), np.zeros(agents)), axis=-1
    )
    predictions = np.repeat(anchors[None, :, None, :], steps, axis=2)
    predictions = np.repeat(predictions, 2, axis=0).copy()
    future = predictions[0].copy()
    return anchors, predictions, future


def test_joint_collision_metrics_needs_two_distinct_persons():
    anchors, predictions, future = _pair_scene(agents=1)
    with pytest.raises(ValueError, match="mindestens zwei Personen"):
        joint_collision_metrics(
            predictions=predictions,
            anchors=anchors,
            future=future,
            future_valid=np.ones((1, 2), dtype=bool),
            selected_mode=0,
            target_agent_index=0,
            partner_agent_index=0,
        )

    anchors, predictions, future = _pair_scene(agents=3)
    # Dieselbe Person zweimal ergaebe konstant Abstand null und saehe wie ein
    # perfekter Treffer aus.
    with pytest.raises(ValueError, match="verschiedene Personen"):
        joint_collision_metrics(
            predictions=predictions,
            anchors=anchors,
            future=future,
            future_valid=np.ones((3, 2), dtype=bool),
            selected_mode=0,
            target_agent_index=1,
            partner_agent_index=1,
        )
    for target, partner in ((3, 0), (-1, 0), (0, 3)):
        with pytest.raises(ValueError, match="ungueltig"):
            joint_collision_metrics(
                predictions=predictions,
                anchors=anchors,
                future=future,
                future_valid=np.ones((3, 2), dtype=bool),
                selected_mode=0,
                target_agent_index=target,
                partner_agent_index=partner,
            )
    with pytest.raises(ValueError, match="selected_mode"):
        joint_collision_metrics(
            predictions=predictions,
            anchors=anchors,
            future=future,
            future_valid=np.ones((3, 2), dtype=bool),
            selected_mode=2,
            target_agent_index=0,
            partner_agent_index=1,
        )


def test_single_trajectory_set_metrics_keeps_the_schema_below_two_persons():
    # Weniger als zwei Personen: keine Paare, aber vollstaendiges Schema,
    # damit Aggregation und Report nicht auf fehlende Schluessel laufen.
    metrics = _single_trajectory_set_metrics(
        np.zeros((1, 3, 2)),
        np.ones((1, 3), dtype=bool),
        np.zeros((1, 2)),
        np.ones(1, dtype=bool),
        DEFAULT_THRESHOLDS_M,
    )
    assert metrics["agents"] == 1
    assert metrics["possible_pairs"] == 0
    assert metrics["observed_pairs"] == 0
    assert metrics["minimum_distance_m"] is None
    assert set(metrics["thresholds_m"]) == {"0.2", "0.3", "0.4", "0.5"}
    assert all(
        entry["unique_pairs"] == 0 and entry["new_unique_pairs"] == 0
        for entry in metrics["thresholds_m"].values()
    )


def test_joint_collision_metrics_rejects_colliding_or_absurd_thresholds():
    anchors, predictions, future = _pair_scene(agents=2)
    future_valid = np.ones((2, 2), dtype=bool)

    def run(thresholds):
        return joint_collision_metrics(
            predictions=predictions,
            anchors=anchors,
            future=future,
            future_valid=future_valid,
            selected_mode=0,
            target_agent_index=0,
            partner_agent_index=1,
            thresholds_m=thresholds,
        )

    # 0,21 m und 0,24 m ergaeben mit ".1f" beide den Schluessel "0.2"; eine
    # der beiden Schwellen waere still verschwunden.
    metrics = run((0.21, 0.24))
    assert set(metrics["selected_mode"]["thresholds_m"]) == {"0.21", "0.24"}

    with pytest.raises(ValueError, match="denselben Schluessel"):
        run((0.2, 0.2))
    with pytest.raises(ValueError, match="groesser als null"):
        run((0.2, 0.0))
    with pytest.raises(ValueError, match="groesser als null"):
        run((0.2, float("nan")))
    with pytest.raises(ValueError, match="darf nicht leer sein"):
        run(())


def test_joint_collision_metrics_survives_nan_and_inf_predictions():
    anchors = np.asarray([[0.0, 0.0], [1.0, 0.0], [5.0, 0.0]])
    predictions = np.repeat(anchors[None, :, None, :], 2, axis=2).copy()
    # Person 1 laeuft in Modus 0 dicht an Person 0 heran ...
    predictions[0, 1, 1] = [0.1, 0.0]
    # ... Person 2 hat kaputte Werte und darf keine Paare erzeugen.
    predictions[0, 2, 0] = [np.nan, np.nan]
    predictions[0, 2, 1] = [np.inf, 0.0]
    future = np.repeat(anchors[:, None, :], 2, axis=1).copy()
    future[1, 1] = [0.35, 0.0]
    future_valid = np.ones((3, 2), dtype=bool)

    metrics = joint_collision_metrics(
        predictions=predictions,
        anchors=anchors,
        future=future,
        future_valid=future_valid,
        selected_mode=0,
        target_agent_index=0,
        partner_agent_index=1,
    )

    selected = metrics["selected_mode"]
    assert selected["possible_pairs"] == 3
    # Nur das Paar (0,1) ist ueberhaupt beobachtet; die kaputte Person faellt
    # heraus, statt alle Abstaende zu vergiften.
    assert selected["observed_pairs"] == 1
    assert selected["minimum_distance_m"] == pytest.approx(0.1)
    assert selected["thresholds_m"]["0.2"]["unique_pairs"] == 1
    assert selected["thresholds_m"]["0.2"]["affected_agents"] == 2
    # Das Ergebnis muss streng gueltiges JSON sein: kein NaN, kein Infinity.
    assert json.dumps(metrics, allow_nan=False)


def test_joint_collision_metrics_reports_unusable_pairs_as_unknown():
    anchors = np.asarray([[0.0, 0.0], [1.0, 0.0]])
    predictions = np.full((1, 2, 2, 2), np.nan)
    future = np.repeat(anchors[:, None, :], 2, axis=1).copy()

    metrics = joint_collision_metrics(
        predictions=predictions,
        anchors=anchors,
        future=future,
        future_valid=np.ones((2, 2), dtype=bool),
        selected_mode=0,
        target_agent_index=0,
        partner_agent_index=1,
    )

    pair = metrics["selected_pair"]
    assert pair["selected_mode_minimum_distance_m"] is None
    assert pair["selected_mode_minimum_distance_step"] is None
    assert pair["all_modes_minimum_distance_m"] == [None]
    assert pair["predicted_observed_steps"] == 0
    assert metrics["selected_mode"]["minimum_distance_m"] is None
    assert json.dumps(metrics, allow_nan=False)


def test_joint_collision_metrics_separates_missing_from_distant_ground_truth():
    anchors = np.asarray([[0.0, 0.0], [1.0, 0.0]])
    predictions = np.repeat(anchors[None, :, None, :], 3, axis=2).copy()
    future = np.repeat(anchors[:, None, :], 3, axis=1).copy()
    future[1, 2] = [0.15, 0.0]

    # Ground Truth vollstaendig unbeobachtet: kein Abstand, aber auch nicht
    # "nachweislich kontaktfrei".
    unobserved = joint_collision_metrics(
        predictions=predictions,
        anchors=anchors,
        future=future,
        future_valid=np.zeros((2, 3), dtype=bool),
        selected_mode=0,
        target_agent_index=0,
        partner_agent_index=1,
    )
    truth = unobserved["ground_truth"]
    assert truth["possible_pairs"] == 1
    assert truth["observed_pairs"] == 0
    assert truth["minimum_distance_m"] is None
    assert truth["thresholds_m"]["0.2"]["unique_pairs"] == 0
    assert (
        unobserved["selected_pair"]["ground_truth_minimum_distance_m"] is None
    )
    assert unobserved["selected_pair"]["ground_truth_observed_steps"] == 0

    # Teilweise beobachtet: nur die gemeinsam gueltigen Schritte zaehlen.
    partial_valid = np.ones((2, 3), dtype=bool)
    partial_valid[1, 2] = False
    partial = joint_collision_metrics(
        predictions=predictions,
        anchors=anchors,
        future=future,
        future_valid=partial_valid,
        selected_mode=0,
        target_agent_index=0,
        partner_agent_index=1,
    )
    assert partial["ground_truth"]["observed_pairs"] == 1
    assert partial["ground_truth"]["minimum_distance_m"] == pytest.approx(1.0)
    assert partial["ground_truth"]["thresholds_m"]["0.2"]["unique_pairs"] == 0
    assert partial["selected_pair"]["ground_truth_observed_steps"] == 2


def test_joint_collision_metrics_marks_new_pairs_without_a_known_anchor():
    # Person 1 hat bei t=0 keine gueltige Position. Ob das Paar schon damals
    # nah war, ist unbekannt -- es zaehlt konservativ als neu, wird aber
    # zusaetzlich als unsicher ausgewiesen.
    anchors = np.asarray([[0.0, 0.0], [np.nan, np.nan]])
    predictions = np.zeros((1, 2, 2, 2))
    predictions[0, 1] = [[0.5, 0.0], [0.1, 0.0]]
    future = predictions[0].copy()

    metrics = joint_collision_metrics(
        predictions=predictions,
        anchors=anchors,
        future=future,
        future_valid=np.ones((2, 2), dtype=bool),
        selected_mode=0,
        target_agent_index=0,
        partner_agent_index=1,
    )

    threshold = metrics["selected_mode"]["thresholds_m"]["0.2"]
    assert threshold["unique_pairs"] == 1
    assert threshold["new_unique_pairs"] == 1
    assert threshold["new_unique_pairs_unknown_anchor"] == 1


def test_index_settings_support_all_final_lists_and_negative_indices():
    assert _indices_from_setting("all", 4, "steps") == [0, 1, 2, 3]
    assert _indices_from_setting("final", 4, "steps") == [3]
    assert _indices_from_setting([0, -1], 4, "steps") == [0, 3]
    with pytest.raises(IndexError):
        _indices_from_setting([4], 4, "steps")


def test_coordinate_selection():
    assert _coordinate_indices("both") == [0, 1]
    assert _coordinate_indices("x") == [0]
    assert _coordinate_indices("y") == [1]
    with pytest.raises(ValueError):
        _coordinate_indices("z")


def test_per_sample_normalization_handles_values_and_zeros():
    values = np.asarray([[0.0, 2.0], [1.0, 4.0]], dtype=np.float32)
    np.testing.assert_allclose(_normalize_saliency(values, "per_sample"), values / 4)
    np.testing.assert_array_equal(
        _normalize_saliency(np.zeros_like(values), "per_sample"),
        np.zeros_like(values),
    )


def test_rms_jacobian_keeps_output_contributions_from_cancelling():
    inputs = torch.arange(4, dtype=torch.float32).reshape(1, 1, 2, 2)
    inputs.requires_grad_(True)
    predictions = (inputs * 2).reshape(1, 1, 1, 2, 2)

    saliency = _rms_jacobian(
        predictions,
        inputs,
        mode_indices=[0],
        agent_index=0,
        future_indices=[0, 1],
        coordinate_indices=[0, 1],
    )

    # Jeder der vier Outputs hat fuer genau einen Input den Gradienten 2.
    # RMS ueber vier Outputs: sqrt(2^2 / 4) = 1.
    torch.testing.assert_close(saliency, torch.ones_like(inputs))


def test_fixed_radius_bounds_is_centered_on_target_and_independent_of_scale():
    target = np.asarray([2.0, -1.0])
    xmin, xmax, ymin, ymax = _fixed_radius_bounds(target, box_radius_m=3.0)
    assert (xmin, xmax, ymin, ymax) == (-1.0, 5.0, -4.0, 2.0)
    # Quadratisch: gleiche Breite wie Hoehe, unabhaengig von der Zielposition.
    assert xmax - xmin == ymax - ymin == 6.0

    with pytest.raises(ValueError):
        _fixed_radius_bounds(target, box_radius_m=0.0)


def test_scene_bounds_covers_all_neighbors_not_just_the_target():
    from saliency.vector_field import SceneSample

    # Zielperson steht bei (0,0); ein Nachbar ist weit entfernt bei (10,5).
    trajectories = np.asarray(
        [[[0.0, 0.0], [0.0, 0.0]], [[10.0, 5.0], [10.0, 5.0]]]
    )
    scene = SceneSample(
        scene_index=0, frame_start=0, global_start=0, global_end=2,
        target_local_index=0, trajectories=trajectories,
    )
    xmin, xmax, ymin, ymax = _scene_bounds(scene, past_frames=2, margin_m=1.0)
    # Die Box muss den entfernten Nachbarn mit einschliessen, nicht nur
    # einen engen Bereich um die Zielperson.
    assert xmax >= 10.0 and ymax >= 5.0
    assert xmin <= 0.0 and ymin <= 0.0

    with pytest.raises(ValueError):
        _scene_bounds(scene, past_frames=2, margin_m=-1.0)


def test_close_encounter_selection_prefers_central_oncoming_pair():
    # Szene 0: engste Begegnung nur am Fensterrand. Szene 1: zwei Personen
    # laufen in der Mitte des Fensters und der Karte dicht aneinander vorbei.
    edge = np.asarray(
        [
            [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]],
            [[0.1, 0.0], [2.0, 0.0], [1.0, 0.0], [0.0, 0.0]],
        ]
    )
    central = np.asarray(
        [
            [[-1.0, 0.0], [-0.1, 0.0], [0.1, 0.0], [1.0, 0.0]],
            [[1.0, 0.2], [0.1, 0.2], [-0.1, 0.2], [-1.0, 0.2]],
        ]
    )
    store = SceneStore(
        trajectories=np.concatenate((edge, central)),
        scene_ranges=((0, 2), (2, 4)),
        frame_starts=np.asarray([0, 10]),
    )

    selected = _select_close_encounter_samples(
        store,
        past_frames=2,
        dt_seconds=1.0,
        count=1,
        max_distance_m=0.5,
        opposite_direction_cos=-0.3,
        edge_margin_steps=1,
    )

    assert selected == [2]


def test_model_io_validation_uses_dataset_samples():
    class SampleDataset:
        def __len__(self):
            return 1

        def __getitem__(self, index):
            assert index == 0
            return {
                "past_traj_original_scale": torch.zeros(3, 8, 6),
                "fut_traj_original_scale": torch.zeros(3, 12, 2),
            }

    class ModelConfig:
        MODEL_OUT_DIM = 24
        REGRESSION_MLPS = [128, 24]
        NUM_PROPOSED_QUERY = 20

    class Config:
        past_frames = 8
        future_frames = 12
        denoising_head_preds = 20
        MODEL = ModelConfig()

    _validate_model_io_shapes(Config(), SampleDataset())


def test_teacher_vector_field_prefers_densest_valid_close_encounter():
    def make_scene(num_agents: int, start_frame: int = 0):
        past = np.zeros((num_agents, 2, 6), dtype=np.float32)
        future_abs = np.zeros((num_agents, 2, 2), dtype=np.float32)

        # Zentrale Gegenbegegnung: Abstand 0,2 m am ersten Zukunftsschritt.
        past[0, :, :2] = [[-1.0, 0.0], [-0.5, 0.0]]
        future_abs[0] = [[0.0, 0.0], [0.5, 0.0]]
        past[1, :, :2] = [[1.0, 0.2], [0.5, 0.2]]
        future_abs[1] = [[0.0, 0.2], [-0.5, 0.2]]

        # Weitere, raeumlich getrennte Personen machen die Szene dicht, ohne
        # eine noch engere Gegenbegegnung zu erzeugen.
        for index in range(2, num_agents):
            y = 1.0 + index
            past[index, :, :2] = [[-1.0, y], [-0.5, y]]
            future_abs[index] = [[0.0, y], [0.5, y]]

        anchors = past[:, -1, :2]
        future_rel = future_abs - anchors[:, None]
        return {
            "recording_name": "test_recording",
            "start_frame": torch.tensor(start_frame),
            "past_traj_original_scale": torch.from_numpy(past),
            "fut_traj_original_scale": torch.from_numpy(future_rel),
            "past_valid_mask": torch.ones(num_agents, 2, dtype=torch.bool),
            "future_valid_mask": torch.ones(num_agents, 2, dtype=torch.bool),
            "prediction_mask": torch.ones(num_agents, dtype=torch.bool),
            "agent_ids": torch.arange(100, 100 + num_agents),
        }

    runtime = SimpleNamespace(
        dataset=SimpleNamespace(scenes=[make_scene(6), make_scene(10)])
    )
    selected = select_dense_close_encounter(
        runtime,
        dt_seconds=1.0,
        min_scene_agents=2,
        max_distance_m=0.5,
        edge_margin_steps=1,
    )

    assert selected.scene_index == 1
    assert selected.context_agents == 10
    assert selected.strict_agents == 10
    assert {selected.target_agent_id, selected.partner_agent_id} == {100, 101}
    assert selected.closest_distance_m == pytest.approx(0.2)

    separated = SimpleNamespace(
        dataset=SimpleNamespace(
            scenes=[
                make_scene(12, start_frame=0),
                make_scene(11, start_frame=2),
                make_scene(10, start_frame=20),
            ]
        )
    )
    selections = select_dense_close_encounters(
        separated,
        dt_seconds=1.0,
        count=2,
        min_anchor_gap_steps=10,
        min_scene_agents=2,
        max_distance_m=0.5,
        edge_margin_steps=1,
    )
    assert [item.start_frame for item in selections] == [0, 20]

    midpoint = SimpleNamespace(
        dataset=SimpleNamespace(
            scenes=[
                make_scene(12, start_frame=0),
                make_scene(8, start_frame=10),
                make_scene(11, start_frame=20),
            ]
        )
    )
    midpoint_selection = select_dense_close_encounters(
        midpoint,
        dt_seconds=1.0,
        count=1,
        min_scene_agents=2,
        max_distance_m=0.5,
        edge_margin_steps=1,
        time_fraction=0.5,
    )[0]
    assert midpoint_selection.start_frame == 10
    assert midpoint_selection.recording_start_frame == 0
    assert midpoint_selection.recording_end_frame == 20
    assert midpoint_selection.recording_time_fraction == pytest.approx(0.5)

    with pytest.raises(ValueError, match="zwischen 0 und 1"):
        select_dense_close_encounters(
            midpoint,
            dt_seconds=1.0,
            min_scene_agents=2,
            max_distance_m=0.5,
            edge_margin_steps=1,
            time_fraction=1.1,
        )


def test_trajectory_shape_metrics_distinguish_straight_and_winding_paths():
    straight = np.asarray([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    winding = np.asarray([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]])

    straight_metrics = trajectory_shape_metrics(straight)
    winding_metrics = trajectory_shape_metrics(winding)

    assert straight_metrics["path_to_displacement"] == pytest.approx(1.0)
    assert straight_metrics["straight_line_rms_m"] == pytest.approx(0.0)
    assert winding_metrics["path_to_displacement"] > 1.0
    assert winding_metrics["straight_line_rms_m"] > 0.0


def _lane_trajectories(steps: int = 20, seed: int = 3) -> np.ndarray:
    """Zwei gegenlaeufige Spuren, wie im bidirektionalen Korridor."""

    rng = np.random.default_rng(seed)
    time = np.arange(steps, dtype=np.float64)
    right = np.empty((12, steps, 2))
    right[..., 0] = rng.uniform(-5.0, 0.0, 12)[:, None] + 0.18 * time[None, :]
    right[..., 1] = rng.uniform(0.2, 1.8, 12)[:, None]
    left = np.empty((12, steps, 2))
    left[..., 0] = rng.uniform(0.0, 5.0, 12)[:, None] - 0.18 * time[None, :]
    left[..., 1] = rng.uniform(2.2, 3.8, 12)[:, None]
    return np.concatenate((right, left), axis=0)


def test_frame_range_reproduces_the_past_frames_default():
    from saliency.vector_field import build_vector_field_from_trajectories

    trajectories = _lane_trajectories()
    bounds = (-7.0, 7.0, -1.0, 5.0)
    by_past = build_vector_field_from_trajectories(
        trajectories, 0.4, bounds, past_frames=8
    )
    by_range = build_vector_field_from_trajectories(
        trajectories, 0.4, bounds, frame_range=(0, 8)
    )
    np.testing.assert_allclose(by_past.u, by_range.u, equal_nan=True)
    np.testing.assert_allclose(by_past.v, by_range.v, equal_nan=True)

    # Ein Fenster mit nur einem Zeitpunkt ergibt kein Geschwindigkeitsfeld.
    with pytest.raises(ValueError):
        build_vector_field_from_trajectories(
            trajectories, 0.4, bounds, frame_range=(4, 5)
        )


def test_field_sequence_covers_every_step_and_labels_time_from_the_origin():
    from saliency.vector_field import build_field_sequence

    trajectories = _lane_trajectories()
    frames = build_field_sequence(
        trajectories,
        0.4,
        (-7.0, 7.0, -1.0, 5.0),
        frame_range=(7, 20),
        time_origin_frame=7,
    )
    # 13 Stuetzstellen ergeben 12 Schrittsegmente.
    assert len(frames) == 12
    assert [frame.frame_start for frame in frames] == list(range(7, 19))
    # Mittelpunktskonvention: das erste Segment 7->8 liegt bei +0,2 s.
    assert frames[0].time_seconds == pytest.approx(0.2)
    assert frames[-1].time_seconds == pytest.approx(4.6)


def test_field_agreement_separates_identical_from_reversed_flow():
    from saliency.vector_field import build_field_sequence, field_agreement

    trajectories = _lane_trajectories()
    bounds = (-7.0, 7.0, -1.0, 5.0)
    forward = build_field_sequence(trajectories, 0.4, bounds, frame_range=(7, 20))
    backward = build_field_sequence(
        trajectories[:, ::-1].copy(), 0.4, bounds, frame_range=(7, 20)
    )

    same = field_agreement(forward[0].field, forward[0].field)
    assert same["mean_angle_deg"] == pytest.approx(0.0, abs=1e-9)
    assert same["reversed_cell_fraction"] == pytest.approx(0.0)
    assert same["speed_ratio"] == pytest.approx(1.0)

    opposite = field_agreement(forward[0].field, backward[-1].field)
    assert opposite["mean_angle_deg"] > 170.0
    # Nicht exakt 1.0: an der Spurgrenze mischt der Kernel beide Richtungen.
    assert opposite["reversed_cell_fraction"] > 0.95


def test_field_sequence_drops_segments_with_missing_endpoints():
    from saliency.vector_field import build_field_sequence

    trajectories = _lane_trajectories()
    bounds = (-7.0, 7.0, -1.0, 5.0)
    complete = build_field_sequence(trajectories, 0.4, bounds, frame_range=(7, 20))

    # Die Haelfte der Personen hat keine Weiterbahn -- typisch im Zukunftsteil.
    with_holes = trajectories.copy()
    with_holes[::2, 12:] = np.nan
    partial = build_field_sequence(with_holes, 0.4, bounds, frame_range=(7, 20))

    assert len(partial) == len(complete)
    # Fruehe Schritte sind unberuehrt, spaete stuetzen sich auf weniger Personen.
    assert len(partial[0].field.source_positions) == len(
        complete[0].field.source_positions
    )
    assert len(partial[-1].field.source_positions) < len(
        complete[-1].field.source_positions
    )
    assert np.isfinite(partial[-1].field.source_velocities).all()


def test_neighbor_counts_use_a_plain_radius_without_the_minimum_fallback():
    from saliency.vector_field import neighbor_counts_at

    # Drei Personen in einer Reihe im Abstand 2 m, eine weit abseits.
    positions = np.asarray(
        [[0.0, 0.0], [2.0, 0.0], [4.0, 0.0], [50.0, 50.0]], dtype=np.float64
    )
    counts = neighbor_counts_at(positions, radius_m=3.0)
    np.testing.assert_array_equal(counts, [1, 2, 1, 0])

    # Nicht endliche Positionen fallen heraus, statt die Distanzen zu vergiften.
    with_hole = np.vstack((positions, [[np.nan, np.nan]]))
    np.testing.assert_array_equal(
        neighbor_counts_at(with_hole, radius_m=3.0), counts
    )

    with pytest.raises(ValueError):
        neighbor_counts_at(np.zeros((4, 3)), radius_m=3.0)
