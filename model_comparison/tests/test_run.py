"""Selection and replay do not silently change the comparison contract."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from model_comparison.run import (
    checkpoint_path, load_bundle, moflow_direct_effects, save_bundle, select_scene, sender_slots,
)


def selection_fixture():
    scenes = []
    for offset in (2.0, 0.0):
        past = np.zeros((3, 3, 6), dtype=np.float32)
        past[0, :, 0] = [-0.8, -0.4, 0.0]
        past[1, :, 0] = [3.0, 2.6, 2.2]
        past[1, :, 1] = offset
        past[2, :, :2] = [4.0, 3.0]
        scenes.append({"past_traj_original_scale": past,
                       "past_valid_mask": np.ones((3, 3), dtype=bool),
                       "context_mask": np.ones(3, dtype=bool),
                       "agent_ids": np.array([10, 20, 30]),
                       "target_mask": np.zeros(3, dtype=bool),
                       "fut_traj_original_scale": np.zeros((3, 12, 2))})
    return SimpleNamespace(scenes=scenes, __len__=lambda: 2)


def test_auto_scene_selection_ignores_future_coordinates_and_target_membership():
    dataset = selection_fixture()
    first = select_scene(dataset, 0.4)
    assert first[:2] == (1, 1) or first[:2] == (1, 0)
    poisoned = deepcopy(dataset)
    for scene in poisoned.scenes:
        scene["fut_traj_original_scale"][:] = np.nan
        scene["target_mask"][:] = True
    assert select_scene(poisoned, 0.4) == first


def test_sender_subset_is_nearest_at_observed_anchor_with_stable_id_ties():
    scene = {"past": np.array([[[0., 0.]], [[1., 0.]], [[-1., 0.]], [[3., 0.]]]),
             "agent_ids": np.array([100, 30, 20, 40]), "target_index": 0}
    assert sender_slots(scene, 2) == [2, 1]
    assert sender_slots(scene, sender_ids=[40, 30]) == [3, 1]
    with pytest.raises(ValueError, match="Invalid sender"):
        sender_slots(scene, sender_ids=[100])


def test_checkpoint_resolution_never_chooses_between_multiple_runs(tmp_path):
    (tmp_path / "a.pt").touch()
    (tmp_path / "b.pt").touch()
    with pytest.raises(ValueError, match="found 2"):
        checkpoint_path(str(tmp_path / "*.pt"))


def test_saved_bundle_retains_coordinates_masks_ids_and_sampling_rule(tmp_path):
    scene = {"past": np.ones((2, 3, 2)), "past_valid": np.ones((2, 3), dtype=bool),
             "future": np.ones((2, 2, 2)), "future_valid": np.ones((2, 2), dtype=bool),
             "target_mask": np.array([True, False]), "agent_ids": np.array([17, 43]),
             "target_index": 1, "dt": 0.4}
    predictions = {name: np.zeros((k, 2, 2, 2)) for name, k in (("moflow", 20), ("gru", 1), ("spdiff", 20))}
    metadata = {"fixed_index": 7, "scene_seed": 347, "selection_rule": "explicit"}
    save_bundle(tmp_path, scene, predictions, metadata)
    actual, samples, info = load_bundle(tmp_path / "predictions.npz")
    assert {key: info[key] for key in metadata} == metadata
    assert len(info["predictions_file_sha256"]) == 64
    for name in scene:
        np.testing.assert_array_equal(actual[name], scene[name])
    for name in predictions:
        np.testing.assert_array_equal(samples[name], predictions[name])
    with (tmp_path / "predictions.npz").open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        load_bundle(tmp_path / "predictions.npz")


def test_moflow_effect_vectors_describe_next_movement_with_paired_noise(monkeypatch):
    from saliency import predict

    runtime = SimpleNamespace(device=torch.device("cpu"))
    raw = {"past_traj_original_scale": torch.zeros(1, 2, 3, 6)}
    baseline = torch.zeros(1, 2, 2, 3, 2)
    calls = []

    def counterfactual(runtime, batch, input_tensor, seed):
        assert seed == 17
        assert "future_valid_mask" not in batch
        edge = batch["social_edge_mask"]
        removed = (~edge).nonzero()
        assert removed.shape == (1, 4)
        _, step, receiver, sender = removed[0].tolist()
        assert (receiver, sender) == (0, 1)
        calls.append(step)
        torch.rand(2)  # the helper must restore the caller's RNG after replay
        output = baseline.clone()
        # A local movement difference persists as a position offset thereafter.
        output[0, 1, 0, step:] = torch.tensor([.1, -.2]) * (step + 1)
        return output

    monkeypatch.setattr(predict, "_predict_relative", counterfactual)
    rng = torch.random.get_rng_state().clone()
    result = moflow_direct_effects(runtime, raw, baseline, target=0, senders=[1], mode=1, seed=17)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert calls == [0, 1, 2]
    expected = np.arange(1, 4)[:, None] * np.array([[.1, -.2]])
    np.testing.assert_allclose(result["effect_vector_m"][:, 1], expected)
    np.testing.assert_allclose(result["effect_m"][:, 1], np.linalg.norm(expected, axis=-1))
    assert not result["measured_mask"][:, 0].any()
