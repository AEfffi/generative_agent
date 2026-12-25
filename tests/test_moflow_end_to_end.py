"""Synthetic integration test for the masked multi-agent Juelich path."""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import torch


OFFICIAL_ROOT = Path(__file__).resolve().parents[1] / "moflow_official"
if str(OFFICIAL_ROOT) not in sys.path:
    sys.path.insert(0, str(OFFICIAL_ROOT))

from data.dataloader_juelich import (  # noqa: E402
    JuelichDataset,
    _load_imle_entries,
    seq_collate_imle_train,
    seq_collate_juelich,
)
from models.backbone_juelich import (  # noqa: E402
    JuelichIMLETransformer,
    JuelichMotionTransformer,
)
from models.flow_matching import FlowMatcher  # noqa: E402
from models.imle import IMLE  # noqa: E402
from trainer.denoising_model_trainers import Trainer  # noqa: E402
from trainer.imle_trainers import IMLETrainer  # noqa: E402


class AttrDict(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


class NullLogger:
    def info(self, *_args, **_kwargs):
        pass


def _model_config():
    return AttrDict(
        USE_AGENT_ORDER_EMBEDDING=False,
        NUM_PROPOSED_QUERY=2,
        MODEL_OUT_DIM=24,
        REGRESSION_MLPS=[16, 24],
        CLASSIFICATION_MLPS=[16, 1],
        CONTEXT_ENCODER=AttrDict(
            D_MODEL=16,
            AGENTS=1,
            NUM_ATTN_LAYERS=1,
            NUM_ATTN_HEAD=2,
            DROPOUT_OF_ATTN=0.0,
            USE_AGENT_ORDER_EMBEDDING=False,
        ),
        MOTION_DECODER=AttrDict(
            D_MODEL=16,
            NUM_DECODER_BLOCKS=1,
            NUM_ATTN_HEAD=2,
            DROPOUT_OF_ATTN=0.0,
        ),
    )


def _teacher_config(sample_dir):
    return AttrDict(
        past_frames=8,
        future_frames=12,
        target_dt=1.0,
        data_norm="min_max",
        normalize_context=True,
        rotate=False,
        rotate_aug=False,
        device=torch.device("cpu"),
        agents=1,
        dataset="juelich",
        sample_dir=str(sample_dir),
        yml_dict={"dataset": "juelich"},
        MODEL=_model_config(),
        denoising_method="fm",
        objective="pred_data",
        sampling_steps=2,
        solver="euler",
        sigma_data=0.13,
        LOSS_VELOCITY=False,
        fm_wrapper="direct",
        fm_rew_sqrt=False,
        t_schedule="uniform",
        tied_noise=False,
        denoising_head_preds=2,
        fm_in_scaling=False,
        drop_method=None,
        LOSS_REG_SQUARED=False,
        LOSS_REG_REDUCTION="mean",
        LOSS_NN_MODE="scene",
        OPTIMIZATION=AttrDict(
            LOSS_WEIGHTS=AttrDict(reg=1.0, cls=1.0, vel=0.0)
        ),
    )


def _imle_config():
    return AttrDict(
        past_frames=8,
        future_frames=12,
        target_dt=1.0,
        data_norm="min_max",
        normalize_context=True,
        rotate=False,
        rotate_aug=False,
        objective="set",
        denoising_head_preds=2,
        num_to_gen=2,
        MODEL=_model_config(),
        loss_reg_chamfer_weight=1.0,
        loss_reg_gt_weight=1.0,
        loss_reg_reduction="mean",
        loss_reg_squared=False,
    )


def _scene(scene_id, agent_ids, target_mask, offset):
    agent_ids = np.asarray(agent_ids, dtype=np.int64)
    target_mask = np.asarray(target_mask, dtype=bool)
    times = np.arange(20, dtype=np.float32)
    past = np.empty((len(agent_ids), 8, 2), dtype=np.float32)
    past_valid_mask = np.ones((len(agent_ids), 8), dtype=bool)
    future = np.full((len(agent_ids), 12, 2), np.nan, dtype=np.float32)
    for local_index, agent_id in enumerate(agent_ids):
        trajectory = np.stack(
            (
                offset + local_index + 0.3 * times,
                -offset + 0.1 * agent_id + 0.2 * times + 0.01 * times**2,
            ),
            axis=-1,
        )
        past[local_index] = trajectory[:8]
        if target_mask[local_index]:
            future[local_index] = trajectory[8:]
        else:
            # A late entrant remains useful context at the anchor despite
            # lacking the beginning of the eight-step history.
            past_valid_mask[local_index, :4] = False
            past[local_index, :4] = np.nan
    return {
        "scene_id": np.int64(scene_id),
        "recording_name": "synthetic",
        "start_frame": np.int64(scene_id),
        "obs_traj": past,
        "past_valid_mask": past_valid_mask,
        "fut_traj": future,
        "context_mask": np.ones(len(agent_ids), dtype=bool),
        "prediction_mask": np.ones(len(agent_ids), dtype=bool),
        "future_valid_mask": np.repeat(
            target_mask[:, None], 12, axis=1
        ),
        "target_mask": target_mask,
        "agent_ids": agent_ids,
    }


def _write_training_pickle(root):
    directory = root / "original" / "toy"
    directory.mkdir(parents=True)
    scenes = [
        _scene(41, [30, 10, 20], [True, False, True], offset=0.0),
        _scene(77, [9], [True], offset=5.0),
    ]
    with open(directory / "toy_train.pkl", "wb") as handle:
        pickle.dump(
            {
                "schema_version": 2,
                "obs_len": 8,
                "pred_len": 12,
                "scenes": scenes,
            },
            handle,
        )


def test_teacher_cache_and_imle_run_with_variable_agents_and_masks(tmp_path):
    torch.manual_seed(23)
    _write_training_pickle(tmp_path)
    cache_dir = tmp_path / "imle" / "toy"
    cache_dir.mkdir(parents=True)

    teacher_cfg = _teacher_config(cache_dir)
    teacher_dataset = JuelichDataset(
        cfg=teacher_cfg,
        training=True,
        split="train",
        data_dir=tmp_path,
        subset="toy",
    )
    teacher_batch = seq_collate_juelich(
        [teacher_dataset[0], teacher_dataset[1]]
    )
    assert teacher_batch["past_traj"].shape == (2, 3, 8, 6)
    assert teacher_batch["target_mask"].tolist() == [
        [False, True, True],
        [True, False, False],
    ]
    assert teacher_batch["past_valid_mask"][0].tolist() == [
        [False, False, False, False, True, True, True, True],
        [True] * 8,
        [True] * 8,
    ]
    assert len(teacher_cfg.past_traj_min) == 6
    assert len(teacher_cfg.fut_traj_min) == 2

    teacher_backbone = JuelichMotionTransformer(
        teacher_cfg.MODEL, NullLogger(), teacher_cfg
    )
    teacher = FlowMatcher(teacher_cfg, teacher_backbone, NullLogger())
    teacher.train()
    teacher_loss, *_ = teacher(
        teacher_batch, {"cur_epoch": 0}
    )
    assert torch.isfinite(teacher_loss)
    teacher_loss.backward()

    teacher.eval()
    trainer = object.__new__(Trainer)
    trainer.denoiser = teacher
    trainer.cfg = teacher_cfg
    trainer.logger = NullLogger()
    trainer.save_samples = True
    (
        prediction,
        _prediction_states,
        time_steps,
        latent_states,
        scores,
    ) = trainer.sample_from_denoising_model(teacher_batch)
    assert prediction.shape == (2, 2, 3, 12, 2)
    assert latent_states.shape == (2, 2, 2, 3, 24)
    # The incomplete-history agent is still a causal prediction agent. Only
    # padded slots outside prediction_mask must remain exactly neutral.
    assert torch.count_nonzero(prediction[1, :, 1:]) == 0
    assert torch.count_nonzero(latent_states[1, :, :, 1:]) == 0

    final_latent = latent_states[:, -1:].reshape(2, 1, 2, 3, 12, 2)
    trainer.save_latent_states(
        [time_steps],
        [final_latent],
        [prediction],
        [teacher_batch],
        [scores],
        "synthetic_train_cache",
    )

    imle_cfg = _imle_config()
    imle_dataset = JuelichDataset(
        cfg=imle_cfg,
        training=True,
        split="train",
        data_dir=tmp_path,
        subset="toy",
        imle=True,
    )
    imle_batch = seq_collate_imle_train(
        [imle_dataset[0], imle_dataset[1]]
    )
    assert imle_batch["y_t"].shape == (2, 2, 3, 12, 2)
    assert imle_batch["y_pred_data"].shape == (2, 2, 3, 12, 2)
    assert imle_batch["scene_id"].tolist() == [41, 77]
    assert imle_batch["agent_ids"].tolist() == [
        [10, 20, 30],
        [9, -1, -1],
    ]

    imle_backbone = JuelichIMLETransformer(
        imle_cfg.MODEL, NullLogger(), imle_cfg
    )
    imle = IMLE(imle_cfg, imle_backbone, NullLogger())
    imle.train()
    imle_loss, chamfer_loss, gt_loss = imle(imle_batch)
    assert torch.isfinite(imle_loss)
    assert torch.isfinite(chamfer_loss)
    assert torch.isfinite(gt_loss)
    imle_loss.backward()

    imle.eval()
    with torch.no_grad():
        generated = imle(imle_batch, num_to_gen=1)
    assert generated.shape == (2, 1, 2, 3, 24)
    assert torch.count_nonzero(generated[1, :, :, 1:]) == 0

    imle_trainer = object.__new__(IMLETrainer)
    imle_trainer.imle_model = imle
    imle_trainer.cfg = imle_cfg
    generated_metric_scale = imle_trainer.sample_from_imle(imle_batch)
    assert generated_metric_scale.shape == (2, 2, 3, 12, 2)
    assert torch.count_nonzero(generated_metric_scale[1, :, 1:]) == 0


def test_imle_cache_rejects_an_extra_valid_context_agent(tmp_path):
    cache_dir = tmp_path / "imle" / "toy"
    cache_dir.mkdir(parents=True)
    cached = {
        # [B,S,K,A,T,D]; the loader selects the final state S.
        "y_t": np.zeros((1, 1, 2, 2, 12, 2), dtype=np.float32),
        "y_pred_data": np.zeros((1, 2, 2, 12, 2), dtype=np.float32),
        "scene_id": np.asarray([5], dtype=np.int64),
        "agent_ids": np.asarray([[11, 99]], dtype=np.int64),
        "context_mask": np.asarray([[True, True]], dtype=bool),
        "target_mask": np.asarray([[True, False]], dtype=bool),
        "past_valid_mask": np.ones((1, 2, 8), dtype=bool),
    }
    with open(cache_dir / "extra_agent_train_cache.pkl", "wb") as handle:
        pickle.dump(cached, handle)

    current_scene = {
        "scene_id": torch.tensor(5, dtype=torch.int64),
        "agent_ids": torch.tensor([11], dtype=torch.int64),
        "target_mask": torch.tensor([True]),
        "past_valid_mask": torch.ones((1, 8), dtype=torch.bool),
    }
    with pytest.raises(ValueError, match=r"extra=\[99\]"):
        _load_imle_entries(tmp_path, "toy", [current_scene])
