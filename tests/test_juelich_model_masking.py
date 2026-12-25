"""Focused tests for dynamic-agent masking in the Juelich MoFlow model."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from torch import nn


OFFICIAL_ROOT = Path(__file__).resolve().parents[1] / "moflow_official"
if str(OFFICIAL_ROOT) not in sys.path:
    sys.path.insert(0, str(OFFICIAL_ROOT))

from models.backbone_juelich import (
    JuelichIMLETransformer,
    JuelichMotionTransformer,
)
from models.flow_matching import FlowMatcher
from models.motion_decoder.mtr_decoder import MTRDecoder


class AttrDict(dict):
    """Minimal EasyDict replacement for isolated model tests."""

    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


class NullLogger:
    def info(self, *args, **kwargs):
        pass


def _motion_config():
    model_cfg = AttrDict(
        NUM_PROPOSED_QUERY=3,
        MODEL_OUT_DIM=24,
        REGRESSION_MLPS=[16, 24],
        CLASSIFICATION_MLPS=[16, 1],
        CONTEXT_ENCODER=AttrDict(
            D_MODEL=16,
            AGENTS=2,
            NUM_ATTN_LAYERS=2,
            NUM_ATTN_HEAD=2,
            DROPOUT_OF_ATTN=0.0,
        ),
        MOTION_DECODER=AttrDict(
            D_MODEL=16,
            NUM_DECODER_BLOCKS=2,
            NUM_ATTN_HEAD=2,
            DROPOUT_OF_ATTN=0.0,
        ),
    )
    runtime_cfg = AttrDict(denoising_method="fm", drop_method=None)
    return model_cfg, runtime_cfg


def test_motion_model_uses_prediction_not_target_mask_and_is_permutation_equivariant():
    torch.manual_seed(7)
    model_cfg, runtime_cfg = _motion_config()
    model = JuelichMotionTransformer(
        model_cfg, NullLogger(), runtime_cfg
    ).eval()

    # A=5 intentionally exceeds legacy CONTEXT_ENCODER.AGENTS=2.
    B, K, A = 1, 3, 5
    past = torch.randn(B, A, 8, 6)
    noisy_future = torch.randn(B, K, A, 24)
    context_mask = torch.tensor([[True, True, True, False, False]])
    prediction_mask = torch.tensor([[True, True, True, False, False]])
    target_mask = torch.tensor([[True, False, True, False, False]])
    agent_ids = torch.tensor([[101, 205, 309, -1, -1]])
    batch = {
        "past_traj": past,
        "context_mask": context_mask,
        "prediction_mask": prediction_mask,
        "target_mask": target_mask,
        "agent_ids": agent_ids,
    }
    time = torch.tensor([0.4])

    with torch.no_grad():
        output, scores = model(noisy_future, time, batch)

    assert output.shape == (B, K, A, 24)
    assert scores.shape == (B, K, A)
    assert torch.isfinite(output).all()
    assert torch.count_nonzero(output[:, :, ~prediction_mask[0]]) == 0
    assert torch.count_nonzero(scores[:, :, ~prediction_mask[0]]) == 0
    # A context-only, non-strict-target agent still receives predictions.
    assert torch.count_nonzero(output[:, :, 1]) > 0

    # Padded context and non-prediction noisy-future slots are arbitrary;
    # neither may leak through an A-attention key into generated outputs.
    changed_past = past.clone()
    changed_past[:, ~context_mask[0]] = 10_000
    changed_noisy = noisy_future.clone()
    changed_noisy[:, :, ~prediction_mask[0]] = -10_000
    changed_batch = {**batch, "past_traj": changed_past}
    with torch.no_grad():
        changed_output, changed_scores = model(changed_noisy, time, changed_batch)
    torch.testing.assert_close(
        changed_output[:, :, prediction_mask[0]],
        output[:, :, prediction_mask[0]],
        atol=1e-5,
        rtol=1e-5,
    )
    torch.testing.assert_close(
        changed_scores[:, :, prediction_mask[0]],
        scores[:, :, prediction_mask[0]],
        atol=1e-5,
        rtol=1e-5,
    )

    # Strict targets and partial-future validity are supervision metadata.
    # Changing either must leave an identical forward graph/output.
    metadata_changed = {
        **batch,
        "target_mask": torch.tensor(
            [[False, True, False, False, False]]
        ),
        "future_valid_mask": torch.tensor(
            [[
                [False] * 12,
                [True] + [False] * 11,
                [True] * 7 + [False] * 5,
                [False] * 12,
                [False] * 12,
            ]]
        ),
    }
    with torch.no_grad():
        metadata_output, metadata_scores = model(
            noisy_future, time, metadata_changed
        )
    torch.testing.assert_close(metadata_output, output, atol=0, rtol=0)
    torch.testing.assert_close(metadata_scores, scores, atol=0, rtol=0)

    # Agent list order is not embedded by default, so permuting padded slots
    # only permutes the corresponding outputs.
    permutation = torch.tensor([2, 4, 0, 3, 1])
    inverse = torch.argsort(permutation)
    permuted_batch = {
        "past_traj": past[:, permutation],
        "context_mask": context_mask[:, permutation],
        "prediction_mask": prediction_mask[:, permutation],
        "target_mask": target_mask[:, permutation],
        "agent_ids": agent_ids[:, permutation],
    }
    with torch.no_grad():
        permuted_output, permuted_scores = model(
            noisy_future[:, :, permutation], time, permuted_batch
        )
    torch.testing.assert_close(
        permuted_output[:, :, inverse], output, atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        permuted_scores[:, :, inverse], scores, atol=1e-5, rtol=1e-5
    )

    # Legacy batches have neither masks nor the new normalized-only interface.
    legacy_past = torch.randn(1, 3, 8, 6)
    legacy_noisy = torch.randn(1, K, 3, 24)
    with torch.no_grad():
        legacy_output, legacy_scores = model(
            legacy_noisy,
            time,
            {"past_traj_original_scale": legacy_past},
        )
    assert legacy_output.shape == (1, K, 3, 24)
    assert legacy_scores.shape == (1, K, 3)
    assert torch.isfinite(legacy_output).all()


def test_past_valid_mask_encodes_missing_suffix_without_reading_invalid_values():
    torch.manual_seed(23)
    model_cfg, runtime_cfg = _motion_config()
    runtime_cfg.normalize_context = True
    model = JuelichMotionTransformer(
        model_cfg, NullLogger(), runtime_cfg
    ).eval()

    B, K, A = 1, 3, 2
    past = torch.randn(B, A, 8, 6)
    noisy_future = torch.randn(B, K, A, 24)
    context_mask = torch.tensor([[True, True]])
    target_mask = torch.tensor([[True, False]])
    past_valid_mask = torch.tensor(
        [[[True] * 8, [False] * 5 + [True] * 3]]
    )
    batch = {
        "past_traj": past,
        "context_mask": context_mask,
        "target_mask": target_mask,
        "past_valid_mask": past_valid_mask,
        "agent_ids": torch.tensor([[1, 2]]),
    }
    time = torch.tensor([0.3])

    with torch.no_grad():
        output, scores = model(noisy_future, time, batch)

    # Values in the invalid prefix are removed before flattening. Even NaNs
    # there cannot influence the real target.
    invalid_changed = past.clone()
    invalid_changed[:, 1, :5] = torch.nan
    with torch.no_grad():
        invalid_output, invalid_scores = model(
            noisy_future,
            time,
            {**batch, "past_traj": invalid_changed},
        )
    torch.testing.assert_close(invalid_output, output, atol=0, rtol=0)
    torch.testing.assert_close(invalid_scores, scores, atol=0, rtol=0)

    # A truly observed point remains usable social context.
    valid_changed = past.clone()
    valid_changed[:, 1, -1] += 3.0
    with torch.no_grad():
        valid_output, _ = model(
            noisy_future,
            time,
            {**batch, "past_traj": valid_changed},
        )
    assert not torch.allclose(
        valid_output[:, :, 0], output[:, :, 0], atol=1e-6, rtol=1e-6
    )

    # Changing the suffix length changes both the explicit missingness signal
    # and which trajectory values are visible.
    longer_suffix = past_valid_mask.clone()
    longer_suffix[:, 1, 4] = True
    with torch.no_grad():
        longer_output, _ = model(
            noisy_future,
            time,
            {**batch, "past_valid_mask": longer_suffix},
        )
    assert not torch.allclose(
        longer_output[:, :, 0], output[:, :, 0], atol=1e-6, rtol=1e-6
    )

    # No mask and an explicit all-true mask must be exactly legacy-equivalent.
    legacy_batch = {
        "past_traj": past,
        "context_mask": context_mask,
        "target_mask": target_mask,
        "agent_ids": batch["agent_ids"],
    }
    with torch.no_grad():
        legacy_output, legacy_scores = model(
            noisy_future, time, legacy_batch
        )
        all_true_output, all_true_scores = model(
            noisy_future,
            time,
            {
                **legacy_batch,
                "past_valid_mask": torch.ones_like(
                    past_valid_mask, dtype=torch.bool
                ),
            },
        )
    torch.testing.assert_close(all_true_output, legacy_output, atol=0, rtol=0)
    torch.testing.assert_close(all_true_scores, legacy_scores, atol=0, rtol=0)


def test_context_encoder_input_width_is_configured_and_checked():
    model_cfg, runtime_cfg = _motion_config()
    # The default remains checkpoint-compatible: 8 frames * 6 channels.
    default_model = JuelichMotionTransformer(
        model_cfg, NullLogger(), runtime_cfg
    )
    assert tuple(
        default_model.context_encoder.agent_social_encoder.encode_past.weight.shape
    ) == (256, 48)

    model_cfg.CONTEXT_ENCODER.PAST_FRAMES = 4
    model_cfg.CONTEXT_ENCODER.NUM_INPUT_CONTEXT = 6
    model = JuelichMotionTransformer(
        model_cfg, NullLogger(), runtime_cfg
    ).eval()
    batch = {
        "past_traj": torch.randn(1, 2, 4, 6),
        "context_mask": torch.ones(1, 2, dtype=torch.bool),
    }
    with torch.no_grad():
        output, _ = model(
            torch.randn(1, 3, 2, 24), torch.tensor([0.2]), batch
        )
    assert output.shape == (1, 3, 2, 24)

    with pytest.raises(ValueError, match="PAST_FRAMES"):
        model(
            torch.randn(1, 3, 2, 24),
            torch.tensor([0.2]),
            {**batch, "past_traj": torch.randn(1, 2, 8, 6)},
        )


class AddConstant(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, value, src_key_padding_mask=None):
        return value + self.value


def test_decoder_chains_blocks_instead_of_resetting_query():
    cfg = AttrDict(
        D_MODEL=4,
        NUM_DECODER_BLOCKS=2,
        NUM_ATTN_HEAD=2,
        DROPOUT_OF_ATTN=0.0,
    )
    decoder = MTRDecoder(cfg, use_pre_norm=False, use_adaln=False)
    decoder.self_attn_K = nn.ModuleList([AddConstant(1), AddConstant(1)])
    decoder.self_attn_A = nn.ModuleList([AddConstant(1), AddConstant(1)])

    query = torch.zeros(1, 2, 2, 4)
    result = decoder(
        query,
        prediction_mask=torch.tensor([[True, False]]),
    )

    # Each of two blocks contributes +1 in K-attention and +1 in A-attention.
    torch.testing.assert_close(result[:, :, 0], torch.full((1, 2, 4), 4.0))
    assert torch.count_nonzero(result[:, :, 1]) == 0


def test_imle_backbone_uses_dynamic_prediction_mask_without_agent_order():
    torch.manual_seed(11)
    model_cfg, _ = _motion_config()
    cfg = AttrDict(
        objective="set",
        denoising_head_preds=3,
        num_to_gen=2,
        normalize_context=True,
    )
    model = JuelichIMLETransformer(model_cfg, NullLogger(), cfg).eval()

    B, A = 1, 5
    past = torch.randn(B, A, 8, 6)
    context_mask = torch.tensor([[True, True, True, False, False]])
    prediction_mask = torch.tensor([[True, True, True, False, False]])
    target_mask = torch.tensor([[True, False, True, False, False]])
    agent_ids = torch.tensor([[8, 13, 21, -1, -1]])
    past_valid_mask = torch.tensor(
        [[
            [True] * 8,
            [False] * 5 + [True] * 3,
            [True] * 8,
            [False] * 8,
            [False] * 8,
        ]]
    )
    batch = {
        "past_traj": past,
        "context_mask": context_mask,
        "prediction_mask": prediction_mask,
        "target_mask": target_mask,
        "agent_ids": agent_ids,
        "past_valid_mask": past_valid_mask,
    }

    torch.manual_seed(19)
    with torch.no_grad():
        output = model(batch, num_to_gen=2)
    assert output.shape == (B, 2, 3, A, 24)
    assert torch.count_nonzero(
        output[:, :, :, ~prediction_mask[0]]
    ) == 0
    assert torch.count_nonzero(output[:, :, :, 1]) > 0

    metadata_changed = {
        **batch,
        "target_mask": torch.tensor(
            [[False, True, False, False, False]]
        ),
        "future_valid_mask": torch.tensor(
            [[
                [False] * 12,
                [True] * 2 + [False] * 10,
                [True] * 12,
                [False] * 12,
                [False] * 12,
            ]]
        ),
    }
    torch.manual_seed(19)
    with torch.no_grad():
        metadata_output = model(metadata_changed, num_to_gen=2)
    torch.testing.assert_close(metadata_output, output, atol=0, rtol=0)

    permutation = torch.tensor([2, 4, 0, 3, 1])
    inverse = torch.argsort(permutation)
    permuted_batch = {
        "past_traj": past[:, permutation],
        "context_mask": context_mask[:, permutation],
        "prediction_mask": prediction_mask[:, permutation],
        "target_mask": target_mask[:, permutation],
        "agent_ids": agent_ids[:, permutation],
        "past_valid_mask": past_valid_mask[:, permutation],
    }
    torch.manual_seed(19)
    with torch.no_grad():
        permuted = model(permuted_batch, num_to_gen=2)
    torch.testing.assert_close(
        permuted[:, :, :, inverse], output, atol=1e-5, rtol=1e-5
    )

    invalid_changed = past.clone()
    invalid_changed[:, 1, :5] = torch.nan
    torch.manual_seed(19)
    with torch.no_grad():
        invalid_output = model(
            {**batch, "past_traj": invalid_changed}, num_to_gen=2
        )
    torch.testing.assert_close(invalid_output, output, atol=0, rtol=0)


class ZeroFlowModel(nn.Module):
    def forward(self, noisy_future, time, x_data):
        scores = noisy_future.new_zeros(noisy_future.shape[:3])
        return torch.zeros_like(noisy_future), scores


class RecordingZeroFlowModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.inputs = []
        self.times = []
        self.conditioning_keys = []

    def forward(self, noisy_future, time, x_data):
        self.inputs.append(noisy_future.detach().clone())
        self.times.append(time.detach().clone())
        self.conditioning_keys.append(set(x_data))
        scores = noisy_future.new_zeros(noisy_future.shape[:3])
        return torch.zeros_like(noisy_future), scores


class OneFlowModel(nn.Module):
    def forward(self, noisy_future, time, x_data):
        scores = noisy_future.new_ones(noisy_future.shape[:3])
        return torch.ones_like(noisy_future), scores


def _flow_config(future_frames=1):
    return AttrDict(
        device=torch.device("cpu"),
        agents=1,
        MODEL=AttrDict(MODEL_OUT_DIM=2 * future_frames),
        objective="pred_data",
        sampling_steps=1,
        solver="euler",
        LOSS_VELOCITY=False,
        data_norm="original",
        fm_wrapper="direct",
        fm_rew_sqrt=False,
        t_schedule="uniform",
        tied_noise=False,
        denoising_head_preds=2,
        fm_in_scaling=False,
        future_frames=future_frames,
        LOSS_REG_SQUARED=False,
        LOSS_REG_REDUCTION="mean",
        LOSS_NN_MODE="scene",
        OPTIMIZATION=AttrDict(
            LOSS_WEIGHTS=AttrDict(reg=1.0, cls=0.0, vel=0.0)
        ),
    )


def test_flow_loss_uses_supervision_masks_but_sampling_uses_prediction_mask():
    cfg = _flow_config()
    matcher = FlowMatcher(cfg, ZeroFlowModel(), NullLogger())
    context_mask = torch.tensor([[True, True]])
    target_mask = torch.tensor([[True, False]])
    batch = {
        "past_traj": torch.randn(1, 2, 8, 6),
        "fut_traj": torch.tensor([[[[0.0, 0.0]], [[1_000.0, -1_000.0]]]]),
        "context_mask": context_mask,
        "target_mask": target_mask,
        "agent_ids": torch.tensor([[11, 12]]),
    }

    loss, loss_reg, _, _ = matcher.p_losses(batch, {"cur_epoch": 0})
    torch.testing.assert_close(loss_reg, torch.tensor(0.0))
    torch.testing.assert_close(loss, torch.tensor(0.0))

    # Without masks the same second trajectory is a real target and must
    # contribute, preserving the old all-agents-valid behavior.
    unmasked_batch = {
        "past_traj": batch["past_traj"],
        "fut_traj": batch["fut_traj"],
    }
    _, unmasked_reg, _, _ = matcher.p_losses(
        unmasked_batch, {"cur_epoch": 0}
    )
    assert unmasked_reg > 0

    dynamic_batch = {
        "past_traj": torch.randn(1, 4, 8, 6),
        "context_mask": torch.tensor([[True, True, True, False]]),
        "prediction_mask": torch.tensor([[True, True, True, False]]),
        "target_mask": torch.tensor([[True, False, True, False]]),
        "agent_ids": torch.tensor([[1, 2, 3, -1]]),
    }
    sampling_matcher = FlowMatcher(cfg, OneFlowModel(), NullLogger())
    torch.manual_seed(31)
    final_state, states, _, _, scores = sampling_matcher.sample(
        dynamic_batch, num_trajs=2
    )
    assert final_state.shape == (1, 2, 4, 2)
    assert states.shape == (1, 1, 2, 4, 2)
    assert scores.shape == (1, 2, 4)
    assert torch.count_nonzero(final_state[:, :, :3]) > 0
    assert torch.count_nonzero(final_state[:, :, 3]) == 0
    assert torch.count_nonzero(states[:, :, :, 3]) == 0
    assert torch.count_nonzero(scores[:, :, 3]) == 0

    # Neither strict targets nor future-valid points affect sampling.
    metadata_changed = {
        **dynamic_batch,
        "target_mask": torch.tensor([[False, True, False, False]]),
        "future_valid_mask": torch.tensor(
            [[[False], [True], [False], [False]]]
        ),
    }
    torch.manual_seed(31)
    changed_state, changed_states, _, _, changed_scores = (
        sampling_matcher.sample(metadata_changed, num_trajs=2)
    )
    torch.testing.assert_close(changed_state, final_state, atol=0, rtol=0)
    torch.testing.assert_close(changed_states, states, atol=0, rtol=0)
    torch.testing.assert_close(changed_scores, scores, atol=0, rtol=0)


def test_flow_future_valid_only_masks_loss_not_flow_forward():
    cfg = _flow_config(future_frames=3)
    recording_model = RecordingZeroFlowModel()
    matcher = FlowMatcher(cfg, recording_model, NullLogger())
    future_valid = torch.tensor(
        [[[True, True, True], [True, False, False]]]
    )
    # All timestamps are finite causal completions. Only the mask says which
    # points are observed ground truth.
    future = torch.tensor(
        [[
            [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
            [[9.0, 0.0], [4.0, 0.0], [6.0, 0.0]],
        ]]
    )
    batch = {
        "past_traj": torch.randn(1, 2, 8, 6),
        "fut_traj": future,
        "context_mask": torch.tensor([[True, True]]),
        "prediction_mask": torch.tensor([[True, True]]),
        # Strict targets are metric metadata once point validity is supplied.
        "target_mask": torch.tensor([[True, False]]),
        "future_valid_mask": future_valid,
    }
    torch.manual_seed(53)
    loss, loss_reg, _, _ = matcher.p_losses(batch, {"cur_epoch": 0})
    # (3 full-horizon errors * 1 + 1 partial error * 9) / 4 points.
    torch.testing.assert_close(loss_reg, torch.tensor(3.0))
    torch.testing.assert_close(loss, torch.tensor(3.0))
    first_input = recording_model.inputs[-1]
    first_time = recording_model.times[-1]
    assert "target_mask" not in recording_model.conditioning_keys[-1]
    assert "future_valid_mask" not in recording_model.conditioning_keys[-1]

    changed_supervision = {
        **batch,
        "future_valid_mask": torch.tensor(
            [[[True, False, False], [True, True, True]]]
        ),
    }
    torch.manual_seed(53)
    changed_loss, changed_reg, _, _ = matcher.p_losses(
        changed_supervision, {"cur_epoch": 0}
    )
    # Identical completed trajectories and RNG give the identical flow state
    # and time even though the loss mask (and therefore the loss) changes.
    torch.testing.assert_close(
        recording_model.inputs[-1], first_input, atol=0, rtol=0
    )
    torch.testing.assert_close(
        recording_model.times[-1], first_time, atol=0, rtol=0
    )
    assert "target_mask" not in recording_model.conditioning_keys[-1]
    assert "future_valid_mask" not in recording_model.conditioning_keys[-1]
    torch.testing.assert_close(changed_reg, torch.tensor(5.0))
    torch.testing.assert_close(changed_loss, torch.tensor(5.0))
