"""Gradient window, variants A and B: exact inputs, unchanged prediction, causal cut, finite differences."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import model_comparison  # noqa: F401  (puts moflow_official on the import path)
from data.dataloader_juelich import _prepare_scene
from model_comparison.gradient_window import (
    embed_window, gain, neighbour_rank_correlation, normalized_past, past_features, reanchored_jacobians, rollout,
    summarise, target_jacobians, time_masks, window_overlap,
)
from model_comparison.gradient_window_run import load_bundle, save_bundle, write_outputs
from models.backbone_juelich import JuelichIMLETransformer
from saliency.predict import _predict_relative

PAST, FUTURE, DT, MODES = 8, 4, 0.4, 3


class AttrDict(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


class NullLogger:
    def info(self, *_args, **_kwargs):
        pass


class Wrapper(torch.nn.Module):
    """Stands in for the IMLE wrapper of the real runtime (``runtime.model.model`` = backbone)."""

    def __init__(self, backbone):
        super().__init__()
        self.model = backbone

    def forward(self, x_data, num_to_gen=1):
        return self.model(x_data, num_to_gen)


def tiny_runtime(*, trained=True):
    torch.manual_seed(5)
    model_config = AttrDict(
        USE_AGENT_ORDER_EMBEDDING=False, NUM_PROPOSED_QUERY=MODES, MODEL_OUT_DIM=2 * FUTURE,
        REGRESSION_MLPS=[16, 2 * FUTURE], CLASSIFICATION_MLPS=[16, 1],
        CONTEXT_ENCODER=AttrDict(D_MODEL=16, AGENTS=1, PAST_FRAMES=PAST, NUM_ATTN_LAYERS=1, NUM_ATTN_HEAD=2,
                                 DROPOUT_OF_ATTN=0.0),
        MOTION_DECODER=AttrDict(NAME="JointAutoregressiveDecoder", D_MODEL=16, NUM_DECODER_BLOCKS=1,
                                NUM_PLAN_BLOCKS=1, NUM_ATTN_HEAD=2, DROPOUT_OF_ATTN=0.0,
                                MAX_ACCELERATION_MPS2=4.0, SOCIAL_RADIUS_M=4.0,
                                HIERARCHICAL_LOCAL_RESIDUAL=True, TTC_PAIR_FEATURES=True, TTC_HORIZON_S=4.8),
    )
    cfg = AttrDict(future_frames=FUTURE, target_dt=DT, data_norm="min_max", fut_traj_min=[-3.0, -3.0],
                   fut_traj_max=[3.0, 3.0], normalize_context=True, drop_method=None, objective="set",
                   denoising_head_preds=MODES, num_to_gen=1,
                   past_traj_min=[-5.0, -5.0, -3.0, -3.0, -2.0, -2.0], past_traj_max=[5.0, 5.0, 3.0, 3.0, 2.0, 2.0])
    backbone = JuelichIMLETransformer(model_config, NullLogger(), cfg)
    if trained:
        # Fresh output heads are zero: the decoder would only extrapolate the last velocity.
        decoder = backbone.motion_decoder
        for layer in (decoder.global_acceleration_head[-1], decoder.local_residual_head[-1], decoder.ttc_pair_bias,
                      decoder.pair_bias):
            torch.nn.init.normal_(layer.weight, std=0.5)
            torch.nn.init.normal_(layer.bias, std=0.2)
    model = Wrapper(backbone).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return SimpleNamespace(cfg=cfg, model=model, device=torch.device("cpu"))


def scene():
    """Target walking +x, oncoming neighbour, late-appearing follower and one padding slot."""
    torch.manual_seed(11)
    time = torch.arange(PAST, dtype=torch.get_default_dtype()) * DT
    position = torch.zeros(1, 4, PAST, 2)
    position[0, 0] = torch.stack((-2.0 + 1.2 * time, 1.0 + 0.02 * torch.sin(time)), dim=-1)
    position[0, 1] = torch.stack((1.5 - 1.0 * time, 1.4 + 0.0 * time), dim=-1)
    position[0, 2] = torch.stack((-3.0 + 1.1 * time, 0.6 + 0.0 * time), dim=-1)
    position += 0.01 * torch.randn_like(position)
    valid = torch.ones(1, 4, PAST, dtype=torch.bool)
    valid[0, 2, :2] = False
    valid[0, 3] = False
    position = position * valid[..., None]
    context = torch.tensor([[True, True, True, False]])
    return position, valid, context


def batch_for(runtime, position, valid, context):
    features = past_features(position, valid, DT)
    return {"past_traj_original_scale": features,
            "past_traj": normalized_past(features, valid, runtime.cfg.past_traj_min, runtime.cfg.past_traj_max),
            "past_valid_mask": valid, "context_mask": context, "prediction_mask": context,
            "agent_ids": torch.tensor([[10, 11, 12, -1]])}


def test_rebuilt_channels_equal_the_loader():
    position, valid, context = scene()
    observed = torch.where(valid[0, ..., None], position[0], torch.tensor(float("nan")))
    raw = {"obs_traj": observed.numpy(), "past_valid_mask": valid[0].numpy(),
           "prediction_mask": context[0].numpy(), "context_mask": context[0].numpy(),
           "target_mask": np.array([True, False, False, False]),
           "future_valid_mask": np.repeat(context[0].numpy()[:, None], FUTURE, axis=1),
           "fut_traj": np.zeros((4, FUTURE, 2), np.float32), "agent_ids": np.array([10, 11, 12, -1]),
           "scene_id": 0, "start_frame": 0}
    loader = _prepare_scene(raw, SimpleNamespace(target_dt=DT, rotate=False), 0)
    torch.testing.assert_close(past_features(position, valid, DT)[0], loader["past_traj_original_scale"])


def test_separate_points_keep_the_prediction_and_never_reach_back():
    runtime = tiny_runtime()
    position, valid, context = scene()
    batch = batch_for(runtime, position, valid, context)
    plain = _predict_relative(runtime, batch, batch["past_traj"], 7, input_key="past_traj")[0]
    leaf = position.clone().requires_grad_(True)
    result = rollout(runtime, batch, leaf, seed=7)
    anchor = position[0, :, -1]
    torch.testing.assert_close(result["absolute"] - anchor[None, :, None], plain, atol=1e-5, rtol=0)
    assert len(result["leaves"]) == FUTURE - 1
    later = torch.autograd.grad(result["movement"][0, 0, 1, 0], result["leaves"], retain_graph=True,
                                allow_unused=True)
    # The stacked output keeps later steps in the graph, but their gradient is exactly zero.
    assert torch.count_nonzero(later[0]) > 0
    assert all(grad is None or torch.count_nonzero(grad) == 0 for grad in later[1:])


def test_untrained_decoder_moves_by_inertia_alone():
    runtime = tiny_runtime(trained=False)
    position, valid, context = scene()
    batch = batch_for(runtime, position, valid, context)
    leaf = position.clone().requires_grad_(True)
    result = rollout(runtime, batch, leaf, seed=3)
    torch.testing.assert_close(result["movement"], result["inertia"], atol=1e-5, rtol=0)
    jacobians = target_jacobians(result, leaf, 0, list(range(MODES)))
    np.testing.assert_allclose(jacobians["movement"], jacobians["inertia"], atol=1e-6)
    expected = np.zeros_like(jacobians["inertia"])
    for step in range(FUTURE):
        expected[:, step, :, 0, PAST - 1 + step] = np.eye(2)
        expected[:, step, :, 0, PAST - 2 + step] = -np.eye(2)
    np.testing.assert_allclose(jacobians["inertia"], expected, atol=1e-6)


@pytest.mark.parametrize("agent, time_index, coordinate", [(1, 5, 0), (0, PAST - 1, 1), (1, PAST, 1), (2, PAST + 1, 0)])
def test_gradient_equals_central_difference_with_all_other_points_fixed(agent, time_index, coordinate):
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        runtime = tiny_runtime()
        runtime.model.double()
        position, valid, context = scene()
        batch = batch_for(runtime, position, valid, context)
        leaf = position.clone().requires_grad_(True)
        result = rollout(runtime, batch, leaf, seed=9)
        jacobian = target_jacobians(result, leaf, 0, list(range(MODES)))["movement"]
        epsilon, changes = 1e-6, []
        for sign in (1.0, -1.0):
            moved, shifts = position.clone(), {}
            if time_index < PAST:
                moved[0, agent, time_index, coordinate] += sign * epsilon
            else:
                shift = torch.zeros_like(result["leaves"][0])
                shift[0, :, agent, coordinate] = sign * epsilon
                shifts[time_index - PAST + 1] = shift
            other = rollout(runtime, batch_for(runtime, moved, valid, context), moved.requires_grad_(True), seed=9,
                            replay=result["states"], shifts=shifts)
            changes.append(other["movement"][:, 0].detach().numpy())
        finite = (changes[0] - changes[1]) / (2 * epsilon)  # [K,F,2]
        reached = np.arange(FUTURE) >= time_index - PAST + 1
        expected = np.where(reached[None, :, None], jacobian[:, :, :, agent, time_index, coordinate], 0.0)
        assert np.abs(expected).max() > 1e-4
        np.testing.assert_allclose(finite, expected, atol=1e-7, rtol=1e-5)
    finally:
        torch.set_default_dtype(previous)


def test_summary_masks_shares_gain_and_coherence():
    window, older = time_masks(PAST, 3)
    assert window.shape == (3, PAST + 2) and window.sum(axis=1).tolist() == [PAST] * 3
    assert older.sum(axis=1).tolist() == [0, 1, 2]
    jacobian = np.zeros((2, 3, 2, 2, PAST + 2, 2), np.float32)
    jacobian[:, :, :, 0, PAST - 1] = np.eye(2)          # target start point, identical in both futures
    jacobian[0, :, :, 1, 3] = 0.1 * np.eye(2)           # neighbour, opposite reaction in the two futures
    jacobian[1, :, :, 1, 3] = -0.1 * np.eye(2)
    summary = summarise(jacobian, np.zeros_like(jacobian), PAST, 0)
    np.testing.assert_allclose(summary["movement"]["share"].sum(axis=(1, 2)), 1.0)
    np.testing.assert_allclose(summary["movement"]["gain"][0, 0, PAST - 1], 1.0)
    np.testing.assert_allclose(summary["movement"]["gain"][0, 1, 3], 0.1, rtol=1e-6)
    np.testing.assert_allclose(summary["coherence"][0, 0, PAST - 1], 1.0)
    np.testing.assert_allclose(summary["coherence"][0, 1, 3], 0.0, atol=1e-12)
    assert summary["older"][2, 1] and not summary["window"][2, 1]
    np.testing.assert_allclose(gain(np.array([2.0])), [1.0])


def test_reanchoring_starts_like_variant_a_and_follows_the_fixed_future():
    runtime = tiny_runtime()
    position, valid, context = scene()
    batch = batch_for(runtime, position, valid, context)
    leaf = position.clone().requires_grad_(True)
    first = target_jacobians(rollout(runtime, batch, leaf, seed=6), leaf, 0, list(range(MODES)))
    result = rollout(runtime, batch, leaf, seed=6)
    b = reanchored_jacobians(runtime, batch, position, 0, list(range(MODES)), seed=6, fixed_index=1)
    np.testing.assert_allclose(b["movement"][:, 0], first["movement"][:, 0, :, :, :PAST], atol=1e-6)
    np.testing.assert_allclose(b["next_points"][0], result["absolute"][:, :, 0].detach().numpy(), atol=1e-6)
    shifted = np.concatenate((position[0, :, 1:].numpy(), b["next_points"][0, 1][:, None]), axis=1)
    shifted[3] = 0.0  # padding slot: never predicted
    np.testing.assert_allclose(b["windows"][1], shifted, atol=1e-6)
    expected_valid = np.concatenate((valid[0, :, 1:].numpy(), context[0, :, None].numpy()), axis=1)
    np.testing.assert_array_equal(b["window_valid"][1], expected_valid)
    embedded = embed_window(b["movement"], FUTURE)
    assert embedded.shape[-2] == PAST + FUTURE - 1
    np.testing.assert_array_equal(embedded[:, 2, :, :, 2:2 + PAST], b["movement"][:, 2])
    assert not embedded[:, 2, :, :, :2].any()


def test_untrained_reanchored_student_moves_by_inertia_alone():
    runtime = tiny_runtime(trained=False)
    position, valid, context = scene()
    b = reanchored_jacobians(runtime, batch_for(runtime, position, valid, context), position, 0,
                             list(range(MODES)), seed=2, fixed_index=0)
    np.testing.assert_allclose(b["movement"], b["inertia"], atol=1e-6)
    expected = np.zeros_like(b["inertia"])
    expected[:, :, :, 0, PAST - 1] = np.eye(2)
    expected[:, :, :, 0, PAST - 2] = -np.eye(2)
    np.testing.assert_allclose(b["inertia"], expected, atol=1e-6)


@pytest.mark.parametrize("step, agent, index, coordinate", [(2, 1, 3, 0), (2, 2, PAST - 1, 1), (3, 0, PAST - 2, 0)])
def test_reanchored_gradient_equals_central_difference(step, agent, index, coordinate):
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        runtime = tiny_runtime()
        runtime.model.double()
        position, valid, context = scene()
        batch = batch_for(runtime, position, valid, context)
        b = reanchored_jacobians(runtime, batch, position, 0, list(range(MODES)), seed=8, fixed_index=0)
        window = torch.as_tensor(b["windows"][step])[None]
        window_valid = torch.as_tensor(b["window_valid"][step])[None]
        epsilon, changes = 1e-6, []
        for sign in (1.0, -1.0):
            moved = window.clone()
            moved[0, agent, index, coordinate] += sign * epsilon
            other = rollout(runtime, {**batch, "past_valid_mask": window_valid}, moved, seed=8)
            changes.append(other["movement"][:, 0, 0].detach().numpy())
        finite = (changes[0] - changes[1]) / (2 * epsilon)  # [K,2]
        expected = b["movement"][:, step, :, agent, index, coordinate]
        assert np.abs(expected).max() > 1e-4
        np.testing.assert_allclose(finite, expected, atol=1e-7, rtol=1e-5)
    finally:
        torch.set_default_dtype(previous)


def test_window_overlap_is_one_for_equal_and_zero_for_disjoint_weights():
    window = np.array([[True, True, False]])
    first = {"weights": np.array([[[1.0, 0.0, 5.0], [0.0, 0.0, 0.0]]])}
    np.testing.assert_allclose(window_overlap(first, first, window), [1.0])
    second = {"weights": np.array([[[0.0, 2.0, 5.0], [0.0, 0.0, 0.0]]])}
    np.testing.assert_allclose(window_overlap(first, second, window), [0.0])
    target_and_two = {"weights": np.array([[[9.0, 9.0, 0.0], [1.0, 0.0, 0.0], [0.0, 3.0, 0.0]]])}
    other_target = {"weights": np.array([[[0.0, 1.0, 0.0], [2.0, 0.0, 0.0], [0.0, 6.0, 0.0]]])}
    np.testing.assert_allclose(window_overlap(target_and_two, other_target, window, exclude=0), [1.0])
    np.testing.assert_allclose(neighbour_rank_correlation(target_and_two, other_target, window, 0), [1.0])


def test_bundle_tables_and_figures_for_both_variants(tmp_path):
    runtime = tiny_runtime()
    position, valid, context = scene()
    batch = batch_for(runtime, position, valid, context)
    leaf = position.clone().requires_grad_(True)
    result = rollout(runtime, batch, leaf, seed=4)
    jacobians = target_jacobians(result, leaf, 0, list(range(MODES)))
    b = reanchored_jacobians(runtime, batch, position, 0, list(range(MODES)), seed=4, fixed_index=0)
    arrays = {"past": position[0].numpy(), "past_valid": valid[0].numpy(), "context": context[0].numpy(),
              "future": result["absolute"].detach().numpy()[0], "future_valid": np.ones((4, FUTURE), bool),
              "agent_ids": np.array([10, 11, 12, -1]), "modes": np.arange(MODES),
              "a_jacobian_movement": jacobians["movement"], "a_jacobian_inertia": jacobians["inertia"],
              "a_predicted": result["absolute"].detach().numpy(),
              "b_jacobian_movement": b["movement"], "b_jacobian_inertia": b["inertia"], "b_windows": b["windows"],
              "b_window_valid": b["window_valid"], "b_next_points": b["next_points"]}
    check = {"step": 1, "person_id": 11, "window_position": 0, "shift_m": 0.01, "gradient_cm_per_cm": 0.4,
             "shifted_cm_per_cm": 0.04, "ratio": 0.1}
    meta = {"target_index": 0, "fixed_index": 0, "past_frames": PAST, "future_frames": FUTURE, "dt": DT,
            "checks": {"a_shift_checks": [check], "b_shift_checks": [{**check, "shifted_cm_per_cm": 0.4, "ratio": 1.0}]}}
    save_bundle(tmp_path / "gradient_window.npz", arrays, meta)
    arrays, meta = load_bundle(tmp_path / "gradient_window.npz")
    write_outputs(tmp_path, arrays, meta, top_k=2, dpi=40, duration_ms=100)
    for key in ("a", "b"):
        folder = tmp_path / f"variante_{key}"
        rows = (folder / "gewichte.csv").read_text().splitlines()
        assert rows[0].startswith("step,") and len(rows) > 1
        for name in ("anteile_je_schritt.png", "fenster_movement.png", "fenster_correction.png",
                     "fenster_movement.gif", "fenster_correction.gif", "personen_je_schritt.csv"):
            assert (folder / name).is_file()
    assert (tmp_path / "vergleich_a_b.png").is_file() and (tmp_path / "LIESMICH.txt").is_file()
    assert "older" not in (tmp_path / "variante_b" / "gewichte.csv").read_text()
    from PIL import Image

    assert Image.open(tmp_path / "variante_b" / "fenster_correction.gif").n_frames == FUTURE
