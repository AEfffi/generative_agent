import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn


MOFLOW_ROOT = Path(__file__).resolve().parents[1] / "moflow_official"
sys.path.insert(0, str(MOFLOW_ROOT))

from models.imle import IMLE  # noqa: E402
from trainer.denoising_model_trainers import (  # noqa: E402
    Trainer,
    compute_masked_ade_fde,
    compute_masked_jade_jfde,
    resolve_agent_masks,
    resolve_scene_ids,
)
from trainer.imle_trainers import IMLETrainer  # noqa: E402


class AttrDict(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


class DummyLogger:
    def info(self, *_args, **_kwargs):
        pass


def test_masked_agent_and_joint_metrics_keep_scene_modes_coupled():
    # Shape [B=2,K=2,A=3,T=2]. Padded distances are intentionally huge.
    distances = torch.full((2, 2, 3, 2), 99.0)
    distances[0, 0, 0] = 1.0
    distances[0, 1, 0] = 2.0
    distances[0, 0, 1] = 3.0
    distances[0, 1, 1] = 2.0
    distances[1, 0, 0] = 4.0
    distances[1, 1, 0] = 1.0
    target_mask = torch.tensor(
        [[True, True, False], [True, False, False]]
    )

    ade, fde, ade_avg, fde_avg = compute_masked_ade_fde(
        distances, end_frame=2, target_mask=target_mask
    )
    assert (ade.item(), fde.item()) == pytest.approx((4.0, 4.0))
    assert (ade_avg.item(), fde_avg.item()) == pytest.approx((6.5, 6.5))

    # Scene 0 has joint mode error 2; scene 1 has joint mode error 1.
    jade, jfde, jade_avg, jfde_avg = compute_masked_jade_jfde(
        distances, end_frame=2, target_mask=target_mask
    )
    assert (jade.item(), jfde.item()) == pytest.approx((3.0, 3.0))
    assert (jade_avg.item(), jfde_avg.item()) == pytest.approx((4.5, 4.5))

    # An impossible per-agent mode permutation would score zero, while a shared
    # scene mode must score five.
    crossed_modes = torch.tensor([[[[0.0], [10.0]], [[10.0], [0.0]]]])
    crossed_mask = torch.tensor([[True, True]])
    agent_ade = compute_masked_ade_fde(crossed_modes, 1, crossed_mask)[0]
    joint_ade = compute_masked_jade_jfde(crossed_modes, 1, crossed_mask)[0]
    assert agent_ade.item() == pytest.approx(0.0)
    assert joint_ade.item() == pytest.approx(5.0)


def test_masks_and_scene_ids_are_validated_with_legacy_fallback():
    reference = torch.zeros(2, 3, 4, 2)
    context, target = resolve_agent_masks({}, reference)
    assert context.all() and target.all()

    batch = {
        "context_mask": torch.tensor(
            [[True, True, False], [True, False, False]]
        ),
        "target_mask": torch.tensor(
            [[True, False, False], [True, False, False]]
        ),
        "agent_ids": torch.tensor([[4, 8, -1], [9, -1, -1]]),
    }
    context, target = resolve_agent_masks(batch, reference)
    assert int(context.sum()) == 3
    assert int(target.sum()) == 2

    with pytest.raises(ValueError, match="subset"):
        resolve_agent_masks(
            {
                "context_mask": torch.tensor([[True, False]]),
                "target_mask": torch.tensor([[True, True]]),
            },
            torch.zeros(1, 2, 1, 2),
        )
    with pytest.raises(ValueError, match="unique"):
        resolve_scene_ids({"scene_id": torch.tensor([7, 7])}, 2)


class FixedIMLEGenerator(nn.Module):
    def __init__(self, generated):
        super().__init__()
        self.register_buffer("generated", generated)

    def forward(self, _x_data, _num_to_gen):
        return self.generated


def _imle_cfg(chamfer_weight, gt_weight):
    return AttrDict(
        objective="set",
        future_frames=1,
        # Per-coordinate statistics require the flattened generator output to
        # be restored to [...,T,D] before normalization is inverted.
        fut_traj_min=[-1.0, -1.0],
        fut_traj_max=[1.0, 1.0],
        loss_reg_chamfer_weight=chamfer_weight,
        loss_reg_gt_weight=gt_weight,
        loss_reg_reduction="mean",
        loss_reg_squared=False,
    )


def test_imle_gt_loss_selects_one_joint_mode_for_the_scene():
    # [B,M,K,A,T,D]. Each K mode gets a different agent right; no single K gets
    # the complete two-agent scene right. The padded third slot must be ignored.
    generated = torch.tensor(
        [[[[[[0.0, 0.0]], [[10.0, 0.0]], [[100.0, 0.0]]],
            [[[10.0, 0.0]], [[0.0, 0.0]], [[100.0, 0.0]]]]]]
    )
    generated[:, :, :, 2] = torch.nan
    model = IMLE(
        _imle_cfg(chamfer_weight=0.0, gt_weight=1.0),
        # Production generators return a flattened T*D axis.
        FixedIMLEGenerator(generated.flatten(-2)),
        DummyLogger(),
    )
    ground_truth = torch.zeros(1, 3, 1, 2)
    ground_truth[:, 2] = torch.nan
    x_data = {
        "y_t": torch.zeros(1, 2, 3, 1, 2),
        "fut_traj_original_scale": ground_truth,
        "context_mask": torch.tensor([[True, True, False]]),
        "target_mask": torch.tensor([[True, True, False]]),
    }
    loss, loss_chamfer, loss_gt = model(x_data)
    assert loss_chamfer.item() == pytest.approx(0.0)
    assert loss_gt.item() == pytest.approx(5.0)
    assert loss.item() == pytest.approx(5.0)


def test_imle_chamfer_compares_joint_scene_modes():
    generated = torch.tensor(
        [[[[[[0.0, 0.0]], [[10.0, 0.0]]],
            [[[10.0, 0.0]], [[0.0, 0.0]]]]]]
    )
    teacher_modes = torch.tensor(
        [[[[[0.0, 0.0]], [[0.0, 0.0]]],
          [[[10.0, 0.0]], [[10.0, 0.0]]]]]
    )
    model = IMLE(
        _imle_cfg(chamfer_weight=1.0, gt_weight=0.0),
        FixedIMLEGenerator(generated),
        DummyLogger(),
    )
    x_data = {
        "y_t": teacher_modes,
        "fut_traj_original_scale": torch.zeros(1, 2, 1, 2),
        "context_mask": torch.tensor([[True, True]]),
        "prediction_mask": torch.tensor([[True, True]]),
        # Chamfer distills the complete predicted scene, not just strict
        # evaluation targets or point-wise GT availability.
        "target_mask": torch.tensor([[True, False]]),
        "future_valid_mask": torch.tensor(
            [[[True], [False]]]
        ),
    }
    loss, loss_chamfer, loss_gt = model(x_data)
    assert loss_chamfer.item() == pytest.approx(10.0)
    assert loss_gt.item() == pytest.approx(0.0)
    assert loss.item() == pytest.approx(10.0)


def test_imle_gt_loss_is_future_valid_and_point_weighted():
    # One generated joint mode at zero. Agent 0 has three one-metre errors;
    # agent 1 has one nine-metre error and no later ground truth.
    generated = torch.zeros(1, 1, 1, 2, 3, 2)
    cfg = _imle_cfg(chamfer_weight=0.0, gt_weight=1.0)
    cfg.future_frames = 3
    model = IMLE(
        cfg,
        FixedIMLEGenerator(generated),
        DummyLogger(),
    )
    gt = torch.tensor(
        [[
            [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
            [[9.0, 0.0], [float("nan"), float("nan")],
             [float("nan"), float("nan")]],
        ]]
    )
    x_data = {
        "y_t": torch.zeros(1, 1, 2, 3, 2),
        "fut_traj_original_scale": gt,
        "context_mask": torch.tensor([[True, True]]),
        "prediction_mask": torch.tensor([[True, True]]),
        "target_mask": torch.tensor([[True, False]]),
        "future_valid_mask": torch.tensor(
            [[[True, True, True], [True, False, False]]]
        ),
    }
    loss, loss_chamfer, loss_gt = model(x_data)
    assert loss_chamfer.item() == pytest.approx(0.0)
    assert loss_gt.item() == pytest.approx(3.0)
    assert loss.item() == pytest.approx(3.0)

    # Target membership is strict-metric metadata and does not alter the
    # point-wise GT objective when future_valid_mask is available.
    x_data["target_mask"] = torch.tensor([[False, True]])
    changed_loss, _, changed_gt = model(x_data)
    assert changed_gt.item() == pytest.approx(3.0)
    assert changed_loss.item() == pytest.approx(3.0)


class FakeDenoiser:
    def sample(self, data, num_trajs, return_all_states):
        batch_size, num_agents = data["past_traj"].shape[:2]
        output_dim = 4
        pred = torch.zeros(batch_size, num_trajs, num_agents, output_dim)
        pred_at_t = torch.zeros(batch_size, 2, num_trajs, num_agents, output_dim)
        t_seq = torch.tensor([0.0, 1.0])
        y_t_seq = torch.empty(0)
        score = torch.zeros(batch_size, num_trajs, num_agents)
        return pred, pred_at_t, t_seq, y_t_seq, score


def test_denoising_sampler_preserves_scene_and_agent_axes():
    trainer = object.__new__(Trainer)
    trainer.denoiser = FakeDenoiser()
    trainer.cfg = AttrDict(
        denoising_head_preds=2,
        future_frames=2,
        data_norm="original",
    )
    trainer.save_samples = False
    data = {"past_traj": torch.zeros(3, 5, 8, 6)}
    pred, pred_at_t, *_ = trainer.sample_from_denoising_model(data)
    assert pred.shape == (3, 2, 5, 2, 2)
    assert pred_at_t.shape == (3, 2, 2, 5, 2, 2)


def test_imle_cache_preserves_padded_scene_metadata(tmp_path):
    trainer = object.__new__(IMLETrainer)
    trainer.logger = DummyLogger()
    trainer.cfg = AttrDict(
        dataset="juelich",
        sample_dir=str(tmp_path),
        yml_dict={"dataset": "juelich"},
    )
    batch_size, agents = 2, 3
    data = {
        "past_traj": torch.zeros(batch_size, agents, 8, 6),
        "fut_traj": torch.zeros(batch_size, agents, 12, 2),
        "past_traj_original_scale": torch.zeros(batch_size, agents, 8, 6),
        "fut_traj_original_scale": torch.zeros(batch_size, agents, 12, 2),
        "fut_traj_vel": torch.zeros(batch_size, agents, 12, 2),
        "context_mask": torch.tensor(
            [[True, True, False], [True, False, False]]
        ),
        "target_mask": torch.tensor(
            [[True, False, False], [True, False, False]]
        ),
        "agent_ids": torch.tensor([[1, 2, -1], [8, -1, -1]]),
        "scene_id": torch.tensor([101, 305]),
    }
    prediction = torch.zeros(batch_size, 2, agents, 12, 2)
    trainer.save_latent_states([prediction], [data], "masked_cache")

    with open(tmp_path / "masked_cache.pkl", "rb") as handle:
        cached = pickle.load(handle)
    assert cached["scene_id"].tolist() == [101, 305]
    assert cached["agent_ids"].shape == (2, 3)
    assert cached["context_mask"].dtype == np.bool_
    assert cached["target_mask"].tolist() == [
        [True, False, False],
        [True, False, False],
    ]
    assert cached["y_pred_data"].shape == (2, 2, 3, 12, 2)
    assert cached["meta_data"]["schema_version"] == 2
    assert cached["meta_data"]["scene_key"] == "scene_id"
