"""Contracts for the joint step-wise Juelich motion decoder."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch


OFFICIAL_ROOT = Path(__file__).resolve().parents[1] / "moflow_official"
if str(OFFICIAL_ROOT) not in sys.path:
    sys.path.insert(0, str(OFFICIAL_ROOT))

from models.backbone_juelich import (  # noqa: E402
    JuelichIMLETransformer,
    JuelichMotionTransformer,
)
from models.flow_matching import FlowMatcher  # noqa: E402
from models.imle import IMLE  # noqa: E402
from models.motion_decoder import build_decoder  # noqa: E402
from models.motion_decoder.joint_autoregressive_decoder import (  # noqa: E402
    JointAutoregressiveDecoder,
)
from models.motion_decoder.mtr_decoder import MTRDecoder  # noqa: E402
from models.trajectory_losses import (  # noqa: E402
    collision_avoidance_loss,
    joint_mode_diversity_loss,
)
from trainer.denoising_model_trainers import (  # noqa: E402
    compute_joint_scene_diagnostics,
)
from utils.normalization import unnormalize_min_max  # noqa: E402


class AttrDict(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


class NullLogger:
    def info(self, *_args, **_kwargs):
        pass


def _decoder_config(name="JointAutoregressiveDecoder", **overrides):
    config = AttrDict(
        NAME=name,
        D_MODEL=8,
        NUM_DECODER_BLOCKS=2,
        NUM_PLAN_BLOCKS=1,
        NUM_ATTN_HEAD=2,
        DROPOUT_OF_ATTN=0.0,
        MAX_ACCELERATION_MPS2=4.0,
        SOCIAL_RADIUS_M=10.0,
    )
    config.update(overrides)
    return config


def _decoder(*, data_norm="original", **config_overrides):
    kwargs = {}
    if data_norm == "min_max":
        kwargs.update(fut_traj_min=[-4.0, -2.0], fut_traj_max=[8.0, 6.0])
    return build_decoder(
        _decoder_config(**config_overrides),
        False,
        use_adaln=False,
        future_frames=3,
        target_dt=0.4,
        data_norm=data_norm,
        **kwargs,
    ).eval()


def test_builder_dispatch_keeps_legacy_default_and_rejects_unknown_name():
    legacy = _decoder_config()
    legacy.pop("NAME")
    assert isinstance(build_decoder(legacy, False), MTRDecoder)
    assert isinstance(_decoder(), JointAutoregressiveDecoder)

    with pytest.raises(ValueError, match="Unknown MOTION_DECODER.NAME"):
        build_decoder(_decoder_config("NoSuchDecoder"), False)


def test_zero_acceleration_is_exact_constant_velocity_from_anchor():
    decoder = _decoder()
    query = torch.randn(1, 2, 2, 8)
    anchor = torch.tensor([[[10.0, 20.0], [999.0, 999.0]]])
    velocity = torch.tensor([[[2.0, -1.0], [100.0, 100.0]]])
    prediction_mask = torch.tensor([[True, False]])

    trajectory, final_token, trace = decoder(
        query,
        prediction_mask=prediction_mask,
        anchor_abs=anchor,
        initial_velocity=velocity,
        return_interactions=True,
    )

    expected = torch.tensor(
        [[0.8, -0.4], [1.6, -0.8], [2.4, -1.2]]
    )
    assert trajectory.shape == (1, 2, 2, 3, 2)
    assert final_token.shape == (1, 2, 2, 8)
    assert trace["attention"].shape == (1, 2, 3, 2, 2)
    assert trace["acceleration"].shape == (1, 2, 3, 2, 2)
    torch.testing.assert_close(trajectory[0, 0, 0], expected)
    torch.testing.assert_close(trajectory[0, 1, 0], expected)
    assert torch.count_nonzero(trajectory[:, :, 1]) == 0
    assert torch.count_nonzero(final_token[:, :, 1]) == 0
    assert torch.isfinite(trajectory).all()


def test_hierarchical_decoder_starts_constant_velocity_and_traces_local_control():
    decoder = _decoder(
        HIERARCHICAL_LOCAL_RESIDUAL=True,
        TTC_PAIR_FEATURES=True,
        LOCAL_RESIDUAL_MAX_MPS2=2.0,
    )
    query = torch.randn(1, 2, 2, 8)
    mask = torch.ones(1, 2, dtype=torch.bool)
    trajectory, _, trace = decoder(
        query,
        prediction_mask=mask,
        anchor_abs=torch.tensor([[[0.0, 0.0], [1.0, 0.0]]]),
        initial_velocity=torch.tensor([[[1.0, 0.0], [-1.0, 0.0]]]),
        return_interactions=True,
    )
    expected_first = torch.tensor([[0.4, 0.0], [-0.4, 0.0]])
    torch.testing.assert_close(trajectory[0, 0, :, 0], expected_first)
    assert trace["global_acceleration"].shape == (1, 2, 3, 2, 2)
    assert trace["local_residual"].shape == (1, 2, 3, 2, 2)
    assert trace["closing_speed"].shape == (1, 2, 3, 2, 2)
    assert trace["time_to_closest"].shape == (1, 2, 3, 2, 2)
    assert trace["closest_distance"].shape == (1, 2, 3, 2, 2)
    assert torch.all(trace["time_to_closest"] >= 0)
    assert torch.all(trace["time_to_closest"] <= 1.2)


def test_hierarchical_local_residual_can_change_one_agent_without_mode_switch():
    torch.manual_seed(23)
    decoder = _decoder(
        HIERARCHICAL_LOCAL_RESIDUAL=True,
        TTC_PAIR_FEATURES=True,
    )
    with torch.no_grad():
        decoder.local_residual_head[-1].weight.fill_(0.04)

    query = torch.randn(1, 1, 3, 8)
    anchors = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [8.0, 0.0]]])
    velocities = torch.tensor([[[1.0, 0.0], [-1.0, 0.0], [0.1, 0.0]]])
    mask = torch.ones(1, 3, dtype=torch.bool)
    output, _, trace = decoder(
        query,
        prediction_mask=mask,
        anchor_abs=anchors,
        initial_velocity=velocities,
        return_interactions=True,
    )
    assert output.shape[1] == 1  # global K is unchanged
    assert not torch.allclose(
        trace["local_residual"][0, 0, :, 0],
        trace["local_residual"][0, 0, :, 2],
    )


def test_legacy_decoder_state_dict_has_no_hierarchical_parameters():
    decoder = _decoder()
    state_keys = set(decoder.state_dict())
    assert not any(key.startswith("global_acceleration_head") for key in state_keys)
    assert not any(key.startswith("local_residual_head") for key in state_keys)
    assert not any(key.startswith("ttc_pair_bias") for key in state_keys)


def test_metric_rollout_is_normalized_only_at_the_output_boundary():
    decoder = _decoder(data_norm="min_max")
    query = torch.randn(1, 1, 1, 8)
    trajectory, _ = decoder(
        query,
        prediction_mask=torch.tensor([[True]]),
        anchor_abs=torch.tensor([[[10.0, 20.0]]]),
        initial_velocity=torch.tensor([[[2.0, -1.0]]]),
    )
    metric = unnormalize_min_max(
        trajectory,
        [-4.0, -2.0],
        [8.0, 6.0],
        -1,
        1,
    )
    expected = torch.tensor(
        [[0.8, -0.4], [1.6, -0.8], [2.4, -1.2]]
    )
    torch.testing.assert_close(metric[0, 0, 0], expected, atol=1e-6, rtol=1e-6)


def test_rollout_is_deterministic_permutation_equivariant_and_social():
    torch.manual_seed(19)
    decoder = _decoder()
    # Make corrections depend on recurrent/social features instead of keeping
    # the deliberately zero-initialized constant-velocity baseline.
    with torch.no_grad():
        decoder.acceleration_head[-1].weight.fill_(0.025)

    query = torch.randn(1, 2, 3, 8)
    anchor = torch.tensor([[[0.0, 0.0], [1.0, 0.2], [3.0, -0.4]]])
    velocity = torch.tensor([[[1.0, 0.0], [-0.5, 0.1], [0.2, 0.0]]])
    mask = torch.ones(1, 3, dtype=torch.bool)

    first, _ = decoder(
        query,
        prediction_mask=mask,
        anchor_abs=anchor,
        initial_velocity=velocity,
    )
    second, _ = decoder(
        query,
        prediction_mask=mask,
        anchor_abs=anchor,
        initial_velocity=velocity,
    )
    torch.testing.assert_close(first, second, atol=0, rtol=0)

    permutation = torch.tensor([2, 0, 1])
    inverse = torch.argsort(permutation)
    permuted, _ = decoder(
        query[:, :, permutation],
        prediction_mask=mask[:, permutation],
        anchor_abs=anchor[:, permutation],
        initial_velocity=velocity[:, permutation],
    )
    torch.testing.assert_close(
        permuted[:, :, inverse], first, atol=2e-6, rtol=2e-6
    )

    # A target's later control has a differentiable path through another
    # agent's state.  This is the hook used by per-step neighbour attribution.
    differentiable_anchor = anchor.clone().requires_grad_(True)
    social_output, _ = decoder(
        query,
        prediction_mask=mask,
        anchor_abs=differentiable_anchor,
        initial_velocity=velocity,
    )
    social_output[0, 0, 0, -1].sum().backward()
    assert differentiable_anchor.grad[0, 1].abs().sum() > 0


def test_social_edge_mask_disables_only_the_requested_sender_to_target_link():
    torch.manual_seed(31)
    decoder = _decoder()
    query = torch.randn(1, 2, 3, 8)
    anchor = torch.tensor([[[0.0, 0.0], [1.0, 0.2], [2.0, -0.2]]])
    velocity = torch.tensor([[[1.0, 0.0], [-0.5, 0.1], [0.2, 0.0]]])
    prediction_mask = torch.ones(1, 3, dtype=torch.bool)

    baseline, _, baseline_trace = decoder(
        query,
        prediction_mask=prediction_mask,
        anchor_abs=anchor,
        initial_velocity=velocity,
        return_interactions=True,
    )
    edge_mask = torch.ones(1, 3, 3, dtype=torch.bool)
    edge_mask[0, 0, 1] = False  # sender 1 may no longer act on target 0
    masked, _, masked_trace = decoder(
        query,
        prediction_mask=prediction_mask,
        anchor_abs=anchor,
        initial_velocity=velocity,
        social_edge_mask=edge_mask,
        return_interactions=True,
    )

    assert torch.all(baseline_trace["attention"][..., 0, 1] > 0)
    assert torch.count_nonzero(masked_trace["attention"][..., 0, 1]) == 0
    # The freshly initialized physical head remains constant-velocity; the
    # test concerns the isolated information edge, not trained acceleration.
    torch.testing.assert_close(masked, baseline)

    with pytest.raises(ValueError, match="social_edge_mask must have shape"):
        decoder(
            query,
            prediction_mask=prediction_mask,
            anchor_abs=anchor,
            initial_velocity=velocity,
            social_edge_mask=torch.ones(1, 3, dtype=torch.bool),
        )


def test_step_specific_social_edge_mask_changes_only_the_requested_step():
    torch.manual_seed(41)
    decoder = _decoder()
    query = torch.randn(1, 1, 3, 8)
    anchor = torch.tensor([[[0.0, 0.0], [1.0, 0.2], [2.0, -0.2]]])
    velocity = torch.tensor([[[1.0, 0.0], [-0.5, 0.1], [0.2, 0.0]]])
    prediction_mask = torch.ones(1, 3, dtype=torch.bool)
    edge_mask = torch.ones(1, 3, 3, 3, dtype=torch.bool)
    edge_mask[0, 1, 0, 1] = False

    _, _, trace = decoder(
        query,
        prediction_mask=prediction_mask,
        anchor_abs=anchor,
        initial_velocity=velocity,
        social_edge_mask=edge_mask,
        return_interactions=True,
    )

    assert trace["attention"][0, 0, 0, 0, 1] > 0
    assert trace["attention"][0, 0, 1, 0, 1] == 0
    assert trace["attention"][0, 0, 2, 0, 1] > 0


def _model_config():
    return AttrDict(
        USE_AGENT_ORDER_EMBEDDING=False,
        NUM_PROPOSED_QUERY=2,
        MODEL_OUT_DIM=6,
        REGRESSION_MLPS=[16, 6],
        CLASSIFICATION_MLPS=[16, 1],
        CONTEXT_ENCODER=AttrDict(
            D_MODEL=16,
            AGENTS=1,
            PAST_FRAMES=8,
            NUM_ATTN_LAYERS=1,
            NUM_ATTN_HEAD=2,
            DROPOUT_OF_ATTN=0.0,
        ),
        MOTION_DECODER=AttrDict(
            NAME="JointAutoregressiveDecoder",
            D_MODEL=16,
            NUM_DECODER_BLOCKS=1,
            NUM_PLAN_BLOCKS=1,
            NUM_ATTN_HEAD=2,
            DROPOUT_OF_ATTN=0.0,
            MAX_ACCELERATION_MPS2=4.0,
            SOCIAL_RADIUS_M=4.0,
        ),
    )


def _batch():
    past = torch.randn(1, 3, 8, 6)
    past[:, :, -1, :2] = torch.tensor(
        [[[1.0, 2.0], [2.0, 2.0], [float("nan"), float("nan")]]]
    )
    past[:, :, -1, 4:6] = torch.tensor(
        [[[1.0, 0.0], [0.0, 1.0], [float("nan"), float("nan")]]]
    )
    prediction_mask = torch.tensor([[True, True, False]])
    return {
        "past_traj_original_scale": past,
        "past_traj": torch.nan_to_num(past),
        "context_mask": prediction_mask,
        "prediction_mask": prediction_mask,
        "target_mask": torch.tensor([[True, False, False]]),
        "past_valid_mask": prediction_mask[:, :, None].expand(1, 3, 8),
        "agent_ids": torch.tensor([[1, 2, -1]]),
    }


def _runtime_config(**values):
    config = AttrDict(
        future_frames=3,
        target_dt=0.4,
        data_norm="min_max",
        fut_traj_min=[-5.0, -5.0],
        fut_traj_max=[5.0, 5.0],
        normalize_context=True,
        drop_method=None,
    )
    config.update(values)
    return config


def test_teacher_and_student_keep_existing_flat_public_contracts():
    torch.manual_seed(29)
    model_config = _model_config()
    batch = _batch()
    teacher_cfg = _runtime_config(denoising_method="fm")
    teacher = JuelichMotionTransformer(
        model_config, NullLogger(), teacher_cfg
    ).eval()
    teacher.motion_decoder.capture_interactions = True
    teacher_output, scores = teacher(
        torch.randn(1, 2, 3, 6), torch.tensor([0.5]), batch
    )
    assert teacher_output.shape == (1, 2, 3, 6)
    assert scores.shape == (1, 2, 3)
    assert torch.count_nonzero(teacher_output[:, :, 2]) == 0
    assert teacher.motion_decoder.last_interaction_trace[
        "attention"
    ].shape == (1, 2, 3, 3, 3)

    student_cfg = _runtime_config(
        objective="set", denoising_head_preds=2, num_to_gen=2
    )
    student = JuelichIMLETransformer(
        model_config, NullLogger(), student_cfg
    ).eval()
    student_output = student(batch, num_to_gen=2)
    assert student_output.shape == (1, 2, 2, 3, 6)
    assert torch.count_nonzero(student_output[:, :, :, 2]) == 0


def test_student_backbone_forwards_target_edge_mask_to_ar_decoder():
    torch.manual_seed(37)
    model_config = _model_config()
    batch = _batch()
    student_cfg = _runtime_config(
        objective="set", denoising_head_preds=2, num_to_gen=1
    )
    student = JuelichIMLETransformer(
        model_config, NullLogger(), student_cfg
    ).eval()
    student.motion_decoder.capture_interactions = True

    torch.manual_seed(101)
    student(batch, num_to_gen=1)
    baseline_attention = student.motion_decoder.last_interaction_trace[
        "attention"
    ].clone()

    edge_mask = torch.ones(1, 3, 3, dtype=torch.bool)
    edge_mask[0, 0, 1] = False
    torch.manual_seed(101)
    student({**batch, "social_edge_mask": edge_mask}, num_to_gen=1)
    masked_attention = student.motion_decoder.last_interaction_trace[
        "attention"
    ]

    assert torch.all(baseline_attention[..., 0, 1] > 0)
    assert torch.count_nonzero(masked_attention[..., 0, 1]) == 0

    step_edge_mask = torch.ones(1, 3, 3, 3, dtype=torch.bool)
    step_edge_mask[0, 1, 0, 1] = False
    torch.manual_seed(101)
    student({**batch, "social_edge_mask": step_edge_mask}, num_to_gen=1)
    step_masked_attention = student.motion_decoder.last_interaction_trace[
        "attention"
    ]

    assert torch.all(step_masked_attention[..., 0, 0, 1] > 0)
    assert torch.count_nonzero(step_masked_attention[..., 1, 0, 1]) == 0
    assert torch.all(step_masked_attention[..., 2, 0, 1] > 0)


def test_collision_loss_uses_absolute_anchors_and_catches_segment_crossing():
    mask = torch.tensor([[True, True]])
    anchors = torch.tensor([[[-1.0, 0.0], [1.0, 0.0]]])

    # The agents swap sides within one time interval.  Endpoint-only checks
    # would miss this exact crossing.
    crossing_relative = torch.tensor(
        [[[[[2.0, 0.0]], [[-2.0, 0.0]]]]],
        requires_grad=True,
    )
    crossing_loss = collision_avoidance_loss(
        crossing_relative,
        anchors,
        mask,
        collision_radius_m=0.25,
    )
    assert crossing_loss > 0.9
    crossing_loss.backward()
    assert crossing_relative.grad.abs().sum() > 0

    # Identical relative futures are not a collision when their individual
    # absolute anchors remain far apart.
    far_anchors = torch.tensor([[[0.0, 0.0], [10.0, 0.0]]])
    same_relative = torch.zeros(1, 1, 2, 2, 2, requires_grad=True)
    far_loss = collision_avoidance_loss(
        same_relative,
        far_anchors,
        mask,
        collision_radius_m=0.25,
    )
    torch.testing.assert_close(far_loss, torch.tensor(0.0))
    far_loss.backward()
    assert torch.isfinite(same_relative.grad).all()


def test_joint_mode_diversity_is_scene_level_and_differentiable():
    mask = torch.tensor([[True, True]])
    collapsed = torch.zeros(1, 3, 2, 3, 2)
    collapsed[:, 1, 0, :, 0] = 0.01
    collapsed.requires_grad_()
    loss = joint_mode_diversity_loss(
        collapsed, mask, margin_m=0.35
    )
    assert loss > 0.9
    loss.backward()
    assert collapsed.grad.abs().sum() > 0

    diverse = torch.zeros(1, 3, 2, 3, 2)
    diverse[:, 1, :, :, 0] = 1.0
    diverse[:, 2, :, :, 1] = 1.0
    torch.testing.assert_close(
        joint_mode_diversity_loss(diverse, mask, margin_m=0.35),
        torch.tensor(0.0),
    )


def test_joint_scene_diagnostics_select_one_mode_and_count_new_collisions():
    anchors = torch.tensor([[[-1.0, 0.0], [1.0, 0.0]]])
    mask = torch.tensor([[True, True]])
    truth = torch.tensor(
        [[
            [[-0.2, 0.0], [-0.4, 0.0]],
            [[0.2, 0.0], [0.4, 0.0]],
        ]]
    )
    crossing = torch.tensor(
        [[
            [[1.0, 0.0], [2.0, 0.0]],
            [[-1.0, 0.0], [-2.0, 0.0]],
        ]]
    )
    predictions = torch.stack((crossing, truth), dim=1)
    diagnostics = compute_joint_scene_diagnostics(
        predictions,
        truth,
        mask,
        anchors,
        dt_seconds=0.4,
        collision_radius_m=0.4,
    )
    assert diagnostics["best_mode"].tolist() == [1]
    assert diagnostics["direction_error_deg_sum"] == pytest.approx(0.0)
    assert diagnostics["speed_error_mps_sum"] == pytest.approx(0.0)
    assert diagnostics["predicted_new_collision_pairs"] == 0

    collision_diagnostics = compute_joint_scene_diagnostics(
        crossing[:, None],
        truth,
        mask,
        anchors,
        dt_seconds=0.4,
        collision_radius_m=0.4,
    )
    assert collision_diagnostics["predicted_new_collision_pairs"] == 1
    assert collision_diagnostics["true_new_collision_pairs"] == 0


def test_ar_teacher_and_student_losses_backpropagate_end_to_end():
    torch.manual_seed(41)
    model_config = _model_config()
    batch = _batch()
    prediction_mask = batch["prediction_mask"]
    metric_future = torch.tensor(
        [[
            [[0.4, 0.0], [0.8, 0.0], [1.2, 0.0]],
            [[0.0, 0.4], [0.0, 0.8], [0.0, 1.2]],
            [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
        ]]
    )
    normalized_future = metric_future / 5.0
    training_batch = {
        **batch,
        "fut_traj": normalized_future,
        "fut_traj_original_scale": metric_future,
        "future_valid_mask": prediction_mask[:, :, None].expand(1, 3, 3),
    }

    teacher_cfg = _runtime_config(
        MODEL=model_config,
        device=torch.device("cpu"),
        agents=1,
        objective="pred_data",
        denoising_method="fm",
        sampling_steps=1,
        solver="euler",
        sigma_data=0.13,
        LOSS_VELOCITY=False,
        fm_wrapper="direct",
        fm_rew_sqrt=False,
        t_schedule="uniform",
        tied_noise=False,
        denoising_head_preds=2,
        fm_in_scaling=False,
        LOSS_REG_SQUARED=False,
        LOSS_REG_REDUCTION="mean",
        LOSS_NN_MODE="scene",
        collision_radius_m=0.25,
        OPTIMIZATION=AttrDict(
            LOSS_WEIGHTS=AttrDict(
                reg=1.0, cls=1.0, vel=0.0, collision=0.1
            )
        ),
    )
    teacher_backbone = JuelichMotionTransformer(
        model_config, NullLogger(), teacher_cfg
    )
    matcher = FlowMatcher(teacher_cfg, teacher_backbone, NullLogger())
    teacher_loss, *_ = matcher.p_losses(
        training_batch, {"cur_epoch": 0}
    )
    assert torch.isfinite(teacher_loss)
    assert torch.isfinite(matcher.last_collision_loss)
    teacher_loss.backward()
    assert teacher_backbone.motion_decoder.acceleration_head[-1].weight.grad is not None

    student_cfg = _runtime_config(
        MODEL=model_config,
        objective="set",
        denoising_head_preds=2,
        num_to_gen=2,
        loss_reg_chamfer_weight=1.0,
        loss_reg_gt_weight=1.0,
        loss_reg_reduction="mean",
        loss_reg_squared=False,
        loss_collision_weight=0.1,
        collision_radius_m=0.25,
    )
    student_backbone = JuelichIMLETransformer(
        model_config, NullLogger(), student_cfg
    )
    imle = IMLE(student_cfg, student_backbone, NullLogger())
    imle_batch = {
        **training_batch,
        "y_t": normalized_future[:, None].expand(1, 2, 3, 3, 2),
    }
    student_loss, chamfer_loss, gt_loss = imle(imle_batch)
    assert torch.isfinite(student_loss)
    assert torch.isfinite(chamfer_loss)
    assert torch.isfinite(gt_loss)
    assert torch.isfinite(imle.last_collision_loss)
    student_loss.backward()
    assert student_backbone.motion_decoder.acceleration_head[-1].weight.grad is not None
