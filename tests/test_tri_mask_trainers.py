import ast
import inspect
import json
import pickle
import sys
import textwrap
from pathlib import Path

import pytest
import torch
from torch import nn


MOFLOW_ROOT = Path(__file__).resolve().parents[1] / "moflow_official"
sys.path.insert(0, str(MOFLOW_ROOT))

from trainer.denoising_model_trainers import (  # noqa: E402
    Trainer,
    compute_masked_avar_fvar,
    resolve_agent_masks,
    resolve_future_valid_mask,
    resolve_prediction_mask,
    strict_jade_checkpoint_value,
)
from trainer.imle_trainers import IMLETrainer  # noqa: E402


class AttrDict(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


class DummyLogger:
    def info(self, *_args, **_kwargs):
        pass


class FixedDenoiser(nn.Module):
    def __init__(self, value=0.0):
        super().__init__()
        self.value = value

    def sample(self, data, num_trajs, return_all_states):
        batch_size, num_agents = data["past_traj"].shape[:2]
        output_dim = data["fut_traj_original_scale"].shape[2] * 2
        pred = torch.full(
            (batch_size, num_trajs, num_agents, output_dim),
            self.value,
        )
        pred_at_t = torch.full(
            (batch_size, 2, num_trajs, num_agents, output_dim),
            self.value,
        )
        return (
            pred,
            pred_at_t,
            torch.tensor([0.0, 1.0]),
            torch.empty(0),
            torch.zeros(batch_size, num_trajs, num_agents),
        )


class FixedIMLESampler(nn.Module):
    def __init__(self, future_frames, value=1.0):
        super().__init__()
        self.future_frames = future_frames
        self.value = value

    def forward(self, data, num_to_gen):
        batch_size, num_agents = data["past_traj"].shape[:2]
        # [B,M=1,K=2,A,T*D]
        return torch.full(
            (batch_size, 1, 2, num_agents, self.future_frames * 2),
            self.value,
        )


class DummyEMA:
    def __init__(self, model):
        self.ema_model = model


class OneBatchLoader:
    def __init__(self, batch):
        self.batch = batch
        self.dataset = [object()]

    def __iter__(self):
        yield self.batch

    def __len__(self):
        return 1


def _tri_mask_batch(future_frames=4):
    future = torch.zeros(1, 3, future_frames, 2)
    future[:, 1, :2] = 1.0
    return {
        "past_traj": torch.zeros(1, 3, 8, 6),
        "fut_traj_original_scale": future,
        "context_mask": torch.tensor([[True, True, False]]),
        "prediction_mask": torch.tensor([[True, True, False]]),
        "target_mask": torch.tensor([[True, False, False]]),
        "past_valid_mask": torch.tensor(
            [[[True] * 8, [False] * 6 + [True] * 2, [False] * 8]]
        ),
        "future_valid_mask": torch.tensor(
            [[[True] * future_frames, [True, True, False, False], [False] * 4]]
        ),
        "agent_ids": torch.tensor([[10, 20, -1]]),
        "scene_id": torch.tensor([7]),
        "start_frame": torch.tensor([123]),
    }


def test_tri_masks_validate_and_legacy_future_falls_back_to_strict_targets():
    reference = torch.zeros(1, 3, 4, 2)
    batch = _tri_mask_batch()
    context, target = resolve_agent_masks(batch, reference)
    prediction = resolve_prediction_mask(
        batch, reference, context, target
    )
    future_valid = resolve_future_valid_mask(
        batch, reference, prediction, target
    )
    assert prediction.tolist() == [[True, True, False]]
    assert future_valid[0, 1].tolist() == [True, True, False, False]

    legacy = {
        "context_mask": context,
        "target_mask": target,
    }
    legacy_prediction = resolve_prediction_mask(
        legacy, reference, context, target
    )
    legacy_future = resolve_future_valid_mask(
        legacy, reference, legacy_prediction, target
    )
    assert legacy_prediction.equal(context)
    assert legacy_future[0, 0].all()
    assert not legacy_future[0, 1].any()

    with pytest.raises(ValueError, match="subset of prediction_mask"):
        resolve_prediction_mask(
            {
                "context_mask": torch.tensor([[True, True]]),
                "prediction_mask": torch.tensor([[True, False]]),
                "target_mask": torch.tensor([[False, True]]),
            },
            torch.zeros(1, 2, 4, 2),
        )


def test_sampling_retains_non_strict_predictions_and_zeros_only_padding():
    data = _tri_mask_batch()

    trainer = object.__new__(Trainer)
    trainer.denoiser = FixedDenoiser(value=1.0)
    trainer.cfg = AttrDict(
        denoising_head_preds=2,
        future_frames=4,
        data_norm="original",
    )
    trainer.save_samples = False
    denoised, denoised_at_t, *_ = trainer.sample_from_denoising_model(data)
    assert torch.all(denoised[:, :, 0] == 1)
    assert torch.all(denoised[:, :, 1] == 1)
    assert torch.all(denoised[:, :, 2] == 0)
    assert torch.all(denoised_at_t[:, :, :, 1] == 1)
    assert torch.all(denoised_at_t[:, :, :, 2] == 0)

    imle = object.__new__(IMLETrainer)
    imle.imle_model = FixedIMLESampler(future_frames=4, value=1.0)
    imle.cfg = AttrDict(future_frames=4, data_norm="original")
    generated = imle.sample_from_imle(data)
    assert torch.all(generated[:, :, 0] == 1)
    assert torch.all(generated[:, :, 1] == 1)
    assert torch.all(generated[:, :, 2] == 0)


def test_avar_fvar_measure_only_cross_mode_variance():
    # Agent 0 moves in space/time, but its two modes are identical.
    identical = torch.tensor(
        [[[[[0.0, 2.0], [4.0, 6.0]]],
          [[[0.0, 2.0], [4.0, 6.0]]]]]
    )
    a_var, f_var = compute_masked_avar_fvar(
        identical, end_frame=2, target_mask=torch.tensor([[True]])
    )
    assert a_var.item() == pytest.approx(0.0)
    assert f_var.item() == pytest.approx(0.0)

    # Modes x=0 and x=2 have population variance 1 in x and 0 in y.
    # Averaging x/y therefore yields 0.5 at every timestamp.
    multimodal = torch.tensor(
        [[[[[0.0, 0.0], [0.0, 0.0]]],
          [[[2.0, 0.0], [2.0, 0.0]]]]]
    )
    a_var, f_var = compute_masked_avar_fvar(
        multimodal, end_frame=2, target_mask=torch.tensor([[True]])
    )
    assert a_var.item() == pytest.approx(0.5)
    assert f_var.item() == pytest.approx(0.5)


def test_checkpoint_score_uses_last_available_horizon_for_f1_and_f12():
    f1_performance = {
        "JADE_min": [0.75],
        "num_target_scenes": 3,
    }
    assert strict_jade_checkpoint_value(
        f1_performance, horizon_index=-1
    ) == pytest.approx(0.25)

    f12_performance = {
        "JADE_min": [9.0, 8.0, 7.0, 6.0],
        "ADE_min": [0.0, 0.0, 0.0, 0.01],
        "num_target_scenes": 3,
    }
    assert strict_jade_checkpoint_value(
        f12_performance, horizon_index=-1
    ) == pytest.approx(2.0)


def test_teacher_and_student_checkpoint_calls_use_last_horizon():
    for trainer_class in (Trainer, IMLETrainer):
        tree = ast.parse(textwrap.dedent(inspect.getsource(trainer_class.train)))
        checkpoint_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "strict_jade_checkpoint_value"
        ]
        assert len(checkpoint_calls) == 1
        horizon_keywords = [
            keyword
            for keyword in checkpoint_calls[0].keywords
            if keyword.arg == "horizon_index"
        ]
        assert len(horizon_keywords) == 1
        assert ast.literal_eval(horizon_keywords[0].value) == -1


def test_checkpoint_score_rejects_missing_target_scenes():
    with pytest.raises(ValueError, match="target scenes"):
        strict_jade_checkpoint_value(
            {"JADE_min": [1.0], "num_target_scenes": 0}
        )


def test_eval_writes_horizon_censored_metrics_and_denominators(tmp_path):
    batch = _tri_mask_batch()
    trainer = object.__new__(Trainer)
    trainer.denoiser = FixedDenoiser(value=0.0)
    trainer.ema = DummyEMA(trainer.denoiser)
    trainer.logger = DummyLogger()
    trainer.tb_log = None
    trainer.save_samples = False
    trainer.step = 0
    trainer.train_num_steps = 1
    trainer.cfg = AttrDict(
        device="cpu",
        future_frames=4,
        denoising_head_preds=2,
        data_norm="original",
        target_dt=0.4,
        cfg_dir=str(tmp_path),
        OPTIMIZATION=AttrDict(NUM_EPOCHS=1),
    )
    loader = OneBatchLoader(batch)
    trainer.train_loader = loader
    trainer.val_loader = loader
    trainer.test_loader = loader

    _, performance, num_strict_targets = trainer.eval_dataloader()
    assert num_strict_targets == 1
    assert performance["num_target_scenes"] == 1
    assert performance["JADE_min"] == pytest.approx([0.0] * 4)

    metrics = json.loads((tmp_path / "metrics_val.json").read_text())
    assert metrics["num_context_slots"] == 2
    assert metrics["num_prediction_slots"] == 2
    assert metrics["num_strict_target_slots"] == 1
    assert metrics["num_partial_prediction_slots"] == 1
    assert metrics["num_partial_context_slots"] == 1
    assert metrics["num_partial_future_prediction_slots"] == 1
    assert metrics["num_observed_prediction_slots_by_horizon"] == [2, 2, 1, 1]
    assert metrics["num_observed_prediction_scenes_by_horizon"] == [1, 1, 1, 1]
    assert metrics["ADE_min"] == pytest.approx([0.0] * 4)
    assert metrics["ADE_min_observed_censored"][:2] == pytest.approx(
        [2**0.5 / 2, 2**0.5 / 2]
    )
    assert metrics["ADE_min_observed_censored"][2:] == pytest.approx(
        [0.0, 0.0]
    )


def test_imle_eval_uses_the_same_strict_and_censored_scopes(tmp_path):
    batch = _tri_mask_batch()
    trainer = object.__new__(IMLETrainer)
    trainer.imle_model = FixedIMLESampler(future_frames=4, value=0.0)
    trainer.ema = DummyEMA(trainer.imle_model)
    trainer.logger = DummyLogger()
    trainer.tb_log = None
    trainer.save_samples = False
    trainer.step = 0
    trainer.train_num_steps = 1
    trainer.cfg = AttrDict(
        device="cpu",
        future_frames=4,
        data_norm="original",
        target_dt=0.4,
        cfg_dir=str(tmp_path),
        OPTIMIZATION=AttrDict(NUM_EPOCHS=1),
    )
    loader = OneBatchLoader(batch)
    trainer.train_loader = loader
    trainer.val_loader = loader
    trainer.test_loader = loader

    _, performance, num_strict_targets = trainer.eval_dataloader()
    assert num_strict_targets == 1
    assert performance["num_target_scenes"] == 1
    metrics = json.loads((tmp_path / "metrics_val.json").read_text())
    assert metrics["num_prediction_slots"] == 2
    assert metrics["num_strict_target_slots"] == 1
    assert metrics["num_observed_prediction_slots_by_horizon"] == [2, 2, 1, 1]
    assert metrics["ADE_min_observed_censored"][:2] == pytest.approx(
        [2**0.5 / 2, 2**0.5 / 2]
    )


def test_imle_cache_records_tri_masks_and_normalization_metadata(tmp_path):
    trainer = object.__new__(IMLETrainer)
    trainer.logger = DummyLogger()
    trainer.cfg = AttrDict(
        dataset="juelich",
        sample_dir=str(tmp_path),
        yml_dict={"dataset": "juelich"},
        past_traj_min=[-1.0] * 6,
        past_traj_max=[1.0] * 6,
        fut_traj_min=[-2.0, -3.0],
        fut_traj_max=[2.0, 3.0],
        past_frames=8,
        future_frames=4,
        target_dt=0.4,
    )
    data = _tri_mask_batch()
    data.update(
        {
            "fut_traj": torch.zeros(1, 3, 4, 2),
            "past_traj_original_scale": torch.zeros(1, 3, 8, 6),
            "fut_traj_vel": torch.zeros(1, 3, 4, 2),
        }
    )
    prediction = torch.zeros(1, 2, 3, 4, 2)
    trainer.save_latent_states([prediction], [data], "tri_mask_cache")

    with open(tmp_path / "tri_mask_cache.pkl", "rb") as handle:
        cached = pickle.load(handle)
    assert cached["prediction_mask"].tolist() == [[True, True, False]]
    assert cached["start_frame"].tolist() == [123]
    assert cached["future_valid_mask"][0, 1].tolist() == [
        True,
        True,
        False,
        False,
    ]
    metadata = cached["meta_data"]
    assert metadata["past_traj_min"] == [-1.0] * 6
    assert metadata["past_traj_max"] == [1.0] * 6
    assert metadata["fut_traj_min"] == [-2.0, -3.0]
    assert metadata["fut_traj_max"] == [2.0, 3.0]
    assert metadata["past_frames"] == 8
    assert metadata["future_frames"] == 4
    assert metadata["target_dt"] == pytest.approx(0.4)
