import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "moflow_official"))

from data.dataloader_juelich import (  # noqa: E402
    JuelichDataset,
    _load_imle_entries,
    seq_collate_juelich,
)


class Config(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as error:
            raise AttributeError(key) from error

    def __setattr__(self, key, value):
        self[key] = value


def _cfg(data_norm="min_max", rotate_aug=False, target_dt=None):
    cfg = Config(
        past_frames=4,
        future_frames=3,
        data_norm=data_norm,
        rotate=False,
        rotate_aug=rotate_aug,
    )
    if target_dt is not None:
        cfg.target_dt = target_dt
    return cfg


def _scene(
    scene_id,
    agent_ids,
    target_mask,
    start_frame=0,
    offset=0.0,
    past_valid_mask=None,
    future_valid_mask=None,
    prediction_mask=None,
):
    agent_ids = np.asarray(agent_ids, dtype=np.int64)
    target_mask = np.asarray(target_mask, dtype=bool)
    if past_valid_mask is None:
        past_valid_mask = np.ones((len(agent_ids), 4), dtype=bool)
    else:
        past_valid_mask = np.asarray(past_valid_mask, dtype=bool)
    if prediction_mask is None:
        prediction_mask = np.ones(len(agent_ids), dtype=bool)
    else:
        prediction_mask = np.asarray(prediction_mask, dtype=bool)
    if future_valid_mask is None:
        future_valid_mask = np.repeat(
            target_mask[:, None], 3, axis=1
        )
    else:
        future_valid_mask = np.asarray(future_valid_mask, dtype=bool)
    past = np.empty((len(agent_ids), 4, 2), dtype=np.float32)
    future = np.full((len(agent_ids), 3, 2), np.nan, dtype=np.float32)
    for index, agent_id in enumerate(agent_ids):
        times = np.arange(7, dtype=np.float32)
        xy = np.stack(
            (
                offset + 0.1 * agent_id + times,
                offset - 0.2 * agent_id + 0.25 * times + index,
            ),
            axis=-1,
        )
        past[index] = xy[:4]
        past[index, ~past_valid_mask[index]] = np.nan
        future[index, future_valid_mask[index]] = xy[4:][
            future_valid_mask[index]
        ]
    return {
        "scene_id": np.int64(scene_id),
        "recording_name": "recording",
        "start_frame": np.int64(start_frame),
        "obs_traj": past,
        "fut_traj": future,
        "context_mask": np.ones(len(agent_ids), dtype=bool),
        "prediction_mask": prediction_mask,
        "past_valid_mask": past_valid_mask,
        "future_valid_mask": future_valid_mask,
        "target_mask": target_mask,
        "agent_ids": agent_ids,
    }


def _write_schema(root, subset, split, scenes):
    directory = root / "original" / subset
    directory.mkdir(parents=True, exist_ok=True)
    data = {
        "schema_version": 2,
        "obs_len": 4,
        "pred_len": 3,
        "scenes": scenes,
    }
    with open(directory / f"{subset}_{split}.pkl", "wb") as file:
        pickle.dump(data, file)


def test_schema_v2_loader_pads_scene_agents_and_masks(tmp_path):
    scenes = [
        _scene(
            100,
            agent_ids=[20, 10, 30],
            target_mask=[False, True, True],
            start_frame=5,
            past_valid_mask=[
                [False, True, True, True],
                [True, True, True, True],
                [True, True, True, True],
            ],
            future_valid_mask=[
                [True, True, False],
                [True, True, True],
                [True, True, True],
            ],
        ),
        _scene(
            101,
            agent_ids=[7],
            target_mask=[True],
            start_frame=9,
        ),
    ]
    # A censored prediction agent contributes its actually observed future to
    # train statistics; invalid timestamps still do not.
    scenes[0]["fut_traj"][0, 0, 0] = (
        scenes[0]["obs_traj"][0, -1, 0] + 100.0
    )
    _write_schema(tmp_path, "toy", "train", scenes)
    cfg = _cfg()
    dataset = JuelichDataset(
        cfg=cfg,
        training=True,
        split="train",
        data_dir=tmp_path,
        subset="toy",
    )

    assert len(dataset) == 2
    assert dataset[0]["agent_ids"].tolist() == [10, 20, 30]
    assert dataset[0]["target_mask"].tolist() == [True, False, True]
    assert dataset[0]["prediction_mask"].tolist() == [True, True, True]
    assert dataset[0]["past_valid_mask"].tolist() == [
        [True, True, True, True],
        [False, True, True, True],
        [True, True, True, True],
    ]
    assert dataset[0]["past_traj"][1, 0].eq(0).all()
    assert dataset[0]["past_traj_original_scale"][1, 0].eq(0).all()
    assert dataset[0]["fut_traj"][1, :2].ne(0).any()
    assert dataset[0]["fut_traj"][1, 2].ne(0).any()
    assert dataset[0]["future_valid_mask"][1].tolist() == [
        True,
        True,
        False,
    ]
    assert torch.isfinite(
        dataset[0]["fut_traj_original_scale"][1, :2]
    ).all()
    assert dataset[0]["fut_traj_original_scale"][1, :2].ne(0).any()
    # The censored third point is a causal constant-velocity completion from
    # the anchor. It remains present after min-max normalization, while the
    # validity mask keeps it out of statistics and supervision.
    torch.testing.assert_close(
        dataset[0]["fut_traj_original_scale"][1, 2],
        torch.tensor([3.0, 0.75]),
    )
    assert dataset[0]["fut_traj"][1, 2].ne(0).any()
    assert len(cfg.past_traj_min) == len(cfg.past_traj_max) == 6
    assert len(cfg.fut_traj_min) == len(cfg.fut_traj_max) == 2
    assert np.isfinite(cfg.past_traj_min).all()
    assert np.isfinite(cfg.fut_traj_min).all()
    assert cfg.fut_traj_max[0] == pytest.approx(100.0)
    assert cfg.max_agents == 3
    assert "MODEL" not in cfg

    batch = seq_collate_juelich([dataset[0], dataset[1]])
    assert all(torch.is_tensor(value) for value in batch.values())
    assert batch["past_traj"].shape == (2, 3, 4, 6)
    assert batch["fut_traj"].shape == (2, 3, 3, 2)
    assert batch["context_mask"].dtype == torch.bool
    assert batch["context_mask"].tolist() == [
        [True, True, True],
        [True, False, False],
    ]
    assert batch["target_mask"].tolist() == [
        [True, False, True],
        [True, False, False],
    ]
    assert batch["prediction_mask"].tolist() == [
        [True, True, True],
        [True, False, False],
    ]
    assert batch["past_valid_mask"].shape == (2, 3, 4)
    assert batch["past_valid_mask"][0].tolist() == [
        [True, True, True, True],
        [False, True, True, True],
        [True, True, True, True],
    ]
    assert not batch["past_valid_mask"][1, 1:].any()
    assert batch["future_valid_mask"].shape == (2, 3, 3)
    assert batch["future_valid_mask"][0].tolist() == [
        [True, True, True],
        [True, True, False],
        [True, True, True],
    ]
    assert not batch["future_valid_mask"][1, 1:].any()
    assert batch["agent_ids"].dtype == torch.int64
    assert batch["agent_ids"].tolist() == [
        [10, 20, 30],
        [7, -1, -1],
    ]
    assert batch["scene_id"].dtype == torch.int64
    assert batch["scene_id"].tolist() == [100, 101]
    assert batch["start_frame"].dtype == torch.int64
    assert batch["start_frame"].tolist() == [5, 9]
    assert batch["fut_traj"][1, 1:].eq(0).all()


def test_schema_v2_loader_keeps_targetless_partial_future_scene(tmp_path):
    scene = _scene(
        12,
        agent_ids=[7],
        target_mask=[False],
        future_valid_mask=[[True, False, False]],
    )
    _write_schema(tmp_path, "targetless", "train", [scene])

    dataset = JuelichDataset(
        cfg=_cfg(data_norm="original", target_dt=0.4),
        training=True,
        split="train",
        data_dir=tmp_path,
        subset="targetless",
    )

    assert len(dataset) == 1
    assert dataset[0]["prediction_mask"].tolist() == [True]
    assert dataset[0]["target_mask"].tolist() == [False]
    assert dataset[0]["future_valid_mask"].tolist() == [
        [True, False, False]
    ]
    assert torch.isfinite(dataset[0]["fut_traj"]).all()


def test_schema_v2_loader_rejects_serialized_scene_without_future(tmp_path):
    scene = _scene(
        13,
        agent_ids=[7],
        target_mask=[False],
        future_valid_mask=[[False, False, False]],
    )
    _write_schema(tmp_path, "no_future", "train", [scene])

    with pytest.raises(ValueError, match="at least one valid future point"):
        JuelichDataset(
            cfg=_cfg(data_norm="original"),
            training=True,
            split="train",
            data_dir=tmp_path,
            subset="no_future",
        )


def test_split_selection_does_not_refit_eval_statistics(tmp_path):
    train = [_scene(1, [1], [True], offset=0.0)]
    validation = [_scene(2, [1], [True], offset=1000.0)]
    _write_schema(tmp_path, "toy", "train", train)
    _write_schema(tmp_path, "toy", "val", validation)

    cfg = _cfg()
    JuelichDataset(
        cfg=cfg,
        training=True,
        split="train",
        data_dir=tmp_path,
        subset="toy",
    )
    train_stats = (
        list(cfg.past_traj_min),
        list(cfg.past_traj_max),
        list(cfg.fut_traj_min),
        list(cfg.fut_traj_max),
    )
    validation_dataset = JuelichDataset(
        cfg=cfg,
        training=False,
        split="val",
        data_dir=tmp_path,
        subset="toy",
    )
    assert validation_dataset.split == "val"
    assert train_stats == (
        cfg.past_traj_min,
        cfg.past_traj_max,
        cfg.fut_traj_min,
        cfg.fut_traj_max,
    )


def test_legacy_pickle_is_read_scene_wise(tmp_path):
    trajectories = np.stack(
        [
            np.stack((np.arange(7), np.zeros(7)), axis=-1),
            np.stack((np.arange(7), np.ones(7)), axis=-1),
            np.stack((np.arange(7), np.full(7, 2.0)), axis=-1),
        ],
        axis=0,
    ).astype(np.float32)
    data = {
        "traj": trajectories,
        "frame_list": np.asarray([4, 8], dtype=np.int32),
        "num_peds_in_seq": [2, 1],
        "seq_start_end": [(0, 2), (2, 3)],
    }
    directory = tmp_path / "original" / "legacy"
    directory.mkdir(parents=True)
    with open(directory / "legacy_test.pkl", "wb") as file:
        pickle.dump(data, file)

    dataset = JuelichDataset(
        cfg=_cfg(data_norm="original"),
        training=False,
        split="test",
        data_dir=tmp_path,
        subset="legacy",
    )
    assert len(dataset) == 2
    assert dataset[0]["past_traj"].shape == (2, 4, 6)
    assert dataset[0]["context_mask"].tolist() == [True, True]
    assert dataset[0]["prediction_mask"].tolist() == [True, True]
    assert dataset[0]["target_mask"].tolist() == [True, True]
    assert dataset[0]["future_valid_mask"].all()
    assert dataset[0]["agent_ids"].tolist() == [0, 1]
    assert dataset[1]["scene_id"].item() == 1
    assert dataset[1]["start_frame"].item() == 8


def test_rotation_augmentation_uses_one_rigid_scene_rotation(tmp_path):
    scene = _scene(
        3,
        agent_ids=[4, 8],
        target_mask=[True, False],
    )
    _write_schema(tmp_path, "toy", "train", [scene])
    dataset = JuelichDataset(
        cfg=_cfg(data_norm="original", rotate_aug=True),
        training=True,
        split="train",
        data_dir=tmp_path,
        subset="toy",
    )

    torch.manual_seed(17)
    item = dataset[0]
    rotated_abs = item["past_traj_original_scale"][..., :2]
    original_abs = torch.as_tensor(scene["obs_traj"])
    original_distance = torch.linalg.vector_norm(
        original_abs[0] - original_abs[1], dim=-1
    )
    rotated_distance = torch.linalg.vector_norm(
        rotated_abs[0] - rotated_abs[1], dim=-1
    )
    torch.testing.assert_close(rotated_distance, original_distance)
    assert item["target_mask"].tolist() == [True, False]
    expected_completion = torch.tensor(
        [[1.0, 0.25], [2.0, 0.5], [3.0, 0.75]]
    )
    torch.testing.assert_close(
        torch.linalg.vector_norm(
            item["fut_traj_original_scale"][1], dim=-1
        ),
        torch.linalg.vector_norm(expected_completion, dim=-1),
    )


def test_velocity_channels_are_causal_m_per_second_and_masked(tmp_path):
    scene = _scene(
        12,
        agent_ids=[1, 2],
        target_mask=[True, False],
        past_valid_mask=[
            [True, True, True, True],
            [False, False, True, True],
        ],
        future_valid_mask=[
            [True, True, True],
            [True, True, False],
        ],
    )
    _write_schema(tmp_path, "toy", "train", [scene])
    dataset = JuelichDataset(
        cfg=_cfg(data_norm="original", target_dt=0.5),
        training=True,
        split="train",
        data_dir=tmp_path,
        subset="toy",
    )
    item = dataset[0]

    # _scene moves by (1.0, 0.25) metres per model step. At dt=0.5 s
    # this is (2.0, 0.5) m/s. Past velocity is aligned to the current
    # timestamp, so the anchor (last past point) is not spuriously zero.
    past_velocity = item["past_traj_original_scale"][..., 4:6]
    torch.testing.assert_close(
        past_velocity[0],
        torch.tensor(
            [[0.0, 0.0], [2.0, 0.5], [2.0, 0.5], [2.0, 0.5]]
        ),
    )
    torch.testing.assert_close(
        past_velocity[1],
        torch.tensor(
            [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [2.0, 0.5]]
        ),
    )

    # Future v[0] uses the observed anchor as predecessor. The censored final
    # timestamp continues with the causal anchor-velocity completion.
    torch.testing.assert_close(
        item["fut_traj_vel"][0],
        torch.tensor(
            [[2.0, 0.5], [2.0, 0.5], [2.0, 0.5]]
        ),
    )
    torch.testing.assert_close(
        item["fut_traj_vel"][1],
        torch.tensor(
            [[2.0, 0.5], [2.0, 0.5], [2.0, 0.5]]
        ),
    )


def test_imle_rejects_rotation_augmentation_of_unrotated_cache(tmp_path):
    _write_schema(
        tmp_path,
        "toy",
        "train",
        [_scene(4, agent_ids=[1], target_mask=[True])],
    )

    with pytest.raises(ValueError, match="cached IMLE targets"):
        JuelichDataset(
            cfg=_cfg(data_norm="original", rotate_aug=True),
            training=True,
            split="train",
            data_dir=tmp_path,
            subset="toy",
            imle=True,
        )


def test_schema_v2_imle_cache_checks_masks_time_and_start_frame(tmp_path):
    _write_schema(
        tmp_path,
        "toy",
        "train",
        [
            _scene(
                44,
                agent_ids=[3, 4],
                target_mask=[False, True],
                start_frame=17,
                past_valid_mask=[
                    [False, False, False, True],
                    [True, True, True, True],
                ],
                future_valid_mask=[
                    [True, False, False],
                    [True, True, True],
                ],
            ),
        ],
    )
    cfg = _cfg(data_norm="original", target_dt=0.4)
    dataset = JuelichDataset(
        cfg=cfg,
        training=True,
        split="train",
        data_dir=tmp_path,
        subset="toy",
    )

    cache_dir = tmp_path / "imle" / "toy"
    cache_dir.mkdir(parents=True)
    padded_agents = 2
    cache = {
        "y_t": np.zeros(
            (1, 1, 2, padded_agents, 3, 2), dtype=np.float32
        ),
        "y_pred_data": np.zeros(
            (1, 2, padded_agents, 3, 2), dtype=np.float32
        ),
        "scene_id": np.asarray([44], dtype=np.int64),
        "start_frame": np.asarray([17], dtype=np.int64),
        # Cache order deliberately differs from the current scene order.
        "agent_ids": np.asarray([[4, 3]], dtype=np.int64),
        "context_mask": np.asarray([[True, True]], dtype=bool),
        "prediction_mask": np.asarray([[True, True]], dtype=bool),
        "target_mask": np.asarray([[True, False]], dtype=bool),
        "past_valid_mask": np.asarray(
            [
                [
                    [True, True, True, True],
                    [False, False, False, True],
                ],
            ],
            dtype=bool,
        ),
        "future_valid_mask": np.asarray(
            [
                [
                    [True, True, True],
                    [True, False, False],
                ],
            ],
            dtype=bool,
        ),
        "past_traj_original_scale": (
            dataset.scenes[0]["past_traj_original_scale"]
            .numpy()[None, [1, 0]]
        ),
        "fut_traj_original_scale": (
            dataset.scenes[0]["fut_traj_original_scale"]
            .numpy()[None, [1, 0]]
        ),
        "meta_data": {
            "schema_version": 2,
            "past_frames": 4,
            "future_frames": 3,
            "target_dt": 0.4,
            "past_traj_min": cfg.past_traj_min,
            "past_traj_max": cfg.past_traj_max,
            "fut_traj_min": cfg.fut_traj_min,
            "fut_traj_max": cfg.fut_traj_max,
            "cfg": {"data_norm": "original"},
        },
    }
    cache_path = cache_dir / "toy_train_cache.pkl"
    with open(cache_path, "wb") as file:
        pickle.dump(cache, file)

    aligned, _ = _load_imle_entries(
        tmp_path, "toy", dataset.scenes, cfg=cfg
    )
    assert len(aligned) == 1

    cache["start_frame"][0] = 99
    with open(cache_path, "wb") as file:
        pickle.dump(cache, file)
    with pytest.raises(ValueError, match="start_frame mismatch"):
        _load_imle_entries(tmp_path, "toy", dataset.scenes, cfg=cfg)

    cache["start_frame"][0] = 17
    cache["future_valid_mask"][0, 0, 0] = False
    with open(cache_path, "wb") as file:
        pickle.dump(cache, file)
    with pytest.raises(ValueError, match="future_valid_mask mismatch"):
        _load_imle_entries(tmp_path, "toy", dataset.scenes, cfg=cfg)

    cache["future_valid_mask"][0, 0, 0] = True
    cache["meta_data"]["target_dt"] = 1.0
    with open(cache_path, "wb") as file:
        pickle.dump(cache, file)
    with pytest.raises(ValueError, match="metadata mismatch for target_dt"):
        _load_imle_entries(tmp_path, "toy", dataset.scenes, cfg=cfg)

    cache["meta_data"]["target_dt"] = 0.4
    past_min = cache["meta_data"].pop("past_traj_min")
    with open(cache_path, "wb") as file:
        pickle.dump(cache, file)
    with pytest.raises(
        ValueError, match="metadata is incomplete.*past_traj_min.*regenerate"
    ):
        _load_imle_entries(tmp_path, "toy", dataset.scenes, cfg=cfg)

    cache["meta_data"]["past_traj_min"] = past_min
    cache["past_traj_original_scale"][0, 1, -1, 0] += 0.25
    with open(cache_path, "wb") as file:
        pickle.dump(cache, file)
    with pytest.raises(
        ValueError, match="past_traj_original_scale mismatch"
    ):
        _load_imle_entries(tmp_path, "toy", dataset.scenes, cfg=cfg)

    cache["past_traj_original_scale"][0, 1, -1, 0] -= 0.25
    # This timestamp is censored, but its constant-velocity completion is
    # still part of the teacher-cache input contract.
    cache["fut_traj_original_scale"][0, 1, -1, 1] += 0.25
    with open(cache_path, "wb") as file:
        pickle.dump(cache, file)
    with pytest.raises(
        ValueError, match="fut_traj_original_scale mismatch"
    ):
        _load_imle_entries(tmp_path, "toy", dataset.scenes, cfg=cfg)

    cache["fut_traj_original_scale"][0, 1, -1, 1] -= 0.25
    cache["fut_traj_original_scale"][0, 0, 0, 0] += 0.25
    with open(cache_path, "wb") as file:
        pickle.dump(cache, file)
    with pytest.raises(
        ValueError, match="fut_traj_original_scale mismatch"
    ):
        _load_imle_entries(tmp_path, "toy", dataset.scenes, cfg=cfg)

    cache["fut_traj_original_scale"][0, 0, 0, 0] -= 0.25
    cache.pop("past_traj_original_scale")
    with open(cache_path, "wb") as file:
        pickle.dump(cache, file)
    with pytest.raises(
        ValueError,
        match="lacks causal scene contract.*past_traj_original_scale",
    ):
        _load_imle_entries(tmp_path, "toy", dataset.scenes, cfg=cfg)


@pytest.mark.parametrize("meta_data", [None, {}])
def test_genuine_legacy_imle_cache_without_metadata_remains_readable(
    tmp_path, meta_data
):
    cache_dir = tmp_path / "imle" / "toy"
    cache_dir.mkdir(parents=True)
    cache = {
        "y_t": np.zeros((1, 2, 1, 3, 2), dtype=np.float32),
        "y_pred_data": np.zeros((1, 2, 1, 3, 2), dtype=np.float32),
    }
    if meta_data is not None:
        cache["meta_data"] = meta_data
    with open(cache_dir / "legacy_train_cache.pkl", "wb") as file:
        pickle.dump(cache, file)

    current_scene = {
        "scene_id": torch.tensor(9, dtype=torch.int64),
        "agent_ids": torch.tensor([17], dtype=torch.int64),
    }
    aligned, loaded_meta = _load_imle_entries(
        tmp_path, "toy", [current_scene], cfg=_cfg(data_norm="original")
    )

    assert len(aligned) == 1
    assert aligned[0]["y_t"].shape == (2, 1, 3, 2)
    assert loaded_meta == {}
