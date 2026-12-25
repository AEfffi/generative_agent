"""Juelich scene dataset with variable context and target agent sets.

Schema-v2 pickles contain one entry per scene and keep every agent visible at
the prediction anchor, even when only the anchor itself or a partial future is
observed.  Three agent masks deliberately have different jobs:
``context_mask`` marks anchor-visible agents, ``prediction_mask`` marks causal
forecast starts, and ``target_mask`` marks the strict complete-history and
complete-future evaluation cohort.  ``future_valid_mask`` carries timestamp
level censoring.  Legacy target-only pickles remain readable. Padding is
deliberately deferred to the collate function so a dataset item always
represents one unpadded scene.
"""

from __future__ import annotations

import glob
import math
import os
import pickle

import numpy as np
import torch

from utils.normalization import normalize_min_max


_AGENT_TENSOR_KEYS = (
    "past_traj",
    "fut_traj",
    "past_traj_original_scale",
    "fut_traj_original_scale",
    "fut_traj_vel",
)


def _pad_agent_tensor(batch, key, max_agents, agent_dim=0):
    """Stack ``key`` while zero-padding its agent dimension."""
    reference = batch[0][key]
    output_shape = [len(batch), *reference.shape]
    output_shape[1 + agent_dim] = max_agents
    output = reference.new_zeros(output_shape)
    for batch_index, item in enumerate(batch):
        value = item[key]
        if value.ndim != reference.ndim:
            raise ValueError(
                f"{key} rank differs within batch: "
                f"{value.ndim} != {reference.ndim}"
            )
        for dim, (actual, expected) in enumerate(
            zip(value.shape, reference.shape)
        ):
            if dim != agent_dim and actual != expected:
                raise ValueError(
                    f"{key} shape differs within batch outside agent axis: "
                    f"{tuple(value.shape)} vs {tuple(reference.shape)}"
                )
        slices = [batch_index, *([slice(None)] * value.ndim)]
        slices[1 + agent_dim] = slice(0, value.shape[agent_dim])
        output[tuple(slices)] = value
    return output


def seq_collate_juelich(batch):
    """Pad variable-agent scene dictionaries into a tensor-only batch."""
    if not batch:
        raise ValueError("cannot collate an empty batch")

    max_agents = max(int(item["context_mask"].numel()) for item in batch)
    output = {
        key: _pad_agent_tensor(batch, key, max_agents)
        for key in _AGENT_TENSOR_KEYS
    }

    batch_size = len(batch)
    context_mask = torch.zeros((batch_size, max_agents), dtype=torch.bool)
    prediction_mask = torch.zeros(
        (batch_size, max_agents), dtype=torch.bool
    )
    target_mask = torch.zeros((batch_size, max_agents), dtype=torch.bool)
    past_frames = int(batch[0]["past_valid_mask"].shape[1])
    past_valid_mask = torch.zeros(
        (batch_size, max_agents, past_frames), dtype=torch.bool
    )
    future_frames = int(batch[0]["future_valid_mask"].shape[1])
    future_valid_mask = torch.zeros(
        (batch_size, max_agents, future_frames), dtype=torch.bool
    )
    agent_ids = torch.full(
        (batch_size, max_agents), -1, dtype=torch.int64
    )
    for batch_index, item in enumerate(batch):
        num_agents = int(item["context_mask"].numel())
        context_mask[batch_index, :num_agents] = item["context_mask"]
        prediction_mask[batch_index, :num_agents] = item[
            "prediction_mask"
        ]
        target_mask[batch_index, :num_agents] = item["target_mask"]
        past_valid_mask[batch_index, :num_agents] = item[
            "past_valid_mask"
        ]
        future_valid_mask[batch_index, :num_agents] = item[
            "future_valid_mask"
        ]
        agent_ids[batch_index, :num_agents] = item["agent_ids"]

    output.update(
        {
            "indexes": torch.stack(
                [item["indexes"] for item in batch], dim=0
            ),
            "batch_size": torch.tensor(batch_size, dtype=torch.int64),
            "context_mask": context_mask,
            "prediction_mask": prediction_mask,
            "target_mask": target_mask,
            "past_valid_mask": past_valid_mask,
            "future_valid_mask": future_valid_mask,
            "agent_ids": agent_ids,
            "scene_id": torch.stack(
                [item["scene_id"] for item in batch], dim=0
            ).to(torch.int64),
            "start_frame": torch.stack(
                [item["start_frame"] for item in batch], dim=0
            ).to(torch.int64),
        }
    )
    return output


def seq_collate_imle_train(batch):
    """IMLE variant of :func:`seq_collate_juelich`.

    Teacher trajectories use ``[K, A, ...]`` per scene, hence their agent axis
    is one rather than zero.
    """
    output = seq_collate_juelich(batch)
    max_agents = output["context_mask"].shape[1]
    output["y_t"] = _pad_agent_tensor(
        batch, "y_t", max_agents, agent_dim=1
    )
    output["y_pred_data"] = _pad_agent_tensor(
        batch, "y_pred_data", max_agents, agent_dim=1
    )
    return output


def rotate_traj(
    past_rel,
    future_rel,
    past_abs,
    agents=None,
    rotate_time_frame=0,
):
    """Canonicalize every scene with one shared rotation.

    ``agents`` is retained as a no-op compatibility argument.  A per-agent
    angle would rotate the social geometry apart; the mean context direction
    therefore determines one angle for the whole scene.
    """
    if past_rel.ndim != 4:
        raise ValueError("past_rel must have shape [B,A,P,2]")
    direction = past_rel[:, :, rotate_time_frame].mean(dim=1)
    theta = torch.atan2(direction[:, 1], direction[:, 0])
    cos_theta = torch.cos(theta)
    sin_theta = torch.sin(theta)
    rotation = torch.stack(
        (
            torch.stack((cos_theta, sin_theta), dim=-1),
            torch.stack((-sin_theta, cos_theta), dim=-1),
        ),
        dim=1,
    )

    def apply(values):
        return torch.einsum("bij,batj->bati", rotation, values)

    return apply(past_rel), apply(future_rel), apply(past_abs)


def _cfg_get(cfg, key, default=None):
    getter = getattr(cfg, "get", None)
    if getter is not None:
        return getter(key, default)
    return getattr(cfg, key, default)


def _velocity(
    values,
    valid_mask=None,
    dt=1.0,
    initial_value=None,
    initial_valid=None,
):
    """Causally aligned velocity, neutral outside valid transitions.

    ``dt=1`` preserves historical step-difference semantics for legacy
    configurations.  The active Juelich config supplies ``target_dt`` so the
    two channels are physical metres per second.  By default ``v[0]=0`` and
    ``v[t]=(x[t]-x[t-1])/dt``.  For a future relative to the anchor,
    ``initial_value=0`` makes ``v[0]`` the anchor-to-first-future velocity.
    """
    dt = float(dt)
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError(f"velocity dt must be finite and > 0, got {dt}")
    velocity = torch.zeros_like(values)
    velocity[:, 1:] = (values[:, 1:] - values[:, :-1]) / dt
    if valid_mask is not None:
        valid_mask = torch.as_tensor(
            valid_mask, dtype=torch.bool, device=values.device
        )
        if tuple(valid_mask.shape) != tuple(values.shape[:2]):
            raise ValueError(
                "velocity validity must match [A,T], got "
                f"{tuple(valid_mask.shape)} for {tuple(values.shape)}"
            )
        pair_valid = torch.zeros_like(valid_mask)
        pair_valid[:, 1:] = (
            valid_mask[:, :-1] & valid_mask[:, 1:]
        )
        velocity = velocity.masked_fill(~pair_valid[..., None], 0)
    if initial_value is not None:
        initial_value = torch.as_tensor(
            initial_value, dtype=values.dtype, device=values.device
        )
        try:
            first_velocity = (values[:, 0] - initial_value) / dt
        except RuntimeError as error:
            raise ValueError(
                "initial_value is not broadcastable to [A,D]"
            ) from error
        if initial_valid is None:
            first_valid = (
                torch.ones(
                    values.shape[0],
                    dtype=torch.bool,
                    device=values.device,
                )
                if valid_mask is None
                else valid_mask[:, 0]
            )
        else:
            first_valid = torch.as_tensor(
                initial_valid, dtype=torch.bool, device=values.device
            )
            if tuple(first_valid.shape) != (values.shape[0],):
                raise ValueError(
                    "initial_valid must have shape [A], got "
                    f"{tuple(first_valid.shape)}"
                )
            if valid_mask is not None:
                first_valid = first_valid & valid_mask[:, 0]
        velocity[:, 0] = torch.where(
            first_valid[:, None],
            first_velocity,
            torch.zeros_like(first_velocity),
        )
    return velocity


def _legacy_scenes(data, past_frames, future_frames):
    """Convert a historical flat ``traj`` pickle into scene dictionaries."""
    trajectories = np.asarray(data["traj"])
    if trajectories.ndim != 3 or trajectories.shape[-1] != 2:
        raise ValueError(
            "legacy traj must have shape [N,P+F,2], got "
            f"{trajectories.shape}"
        )
    required_frames = past_frames + future_frames
    if trajectories.shape[1] != required_frames:
        raise ValueError(
            f"legacy traj has T={trajectories.shape[1]}, "
            f"expected {required_frames}"
        )

    seq_start_end = data.get("seq_start_end")
    if seq_start_end is None:
        seq_start_end = [(index, index + 1) for index in range(len(trajectories))]
    frame_list = np.asarray(
        data.get("frame_list", np.zeros(len(seq_start_end), dtype=np.int64))
    )
    if len(frame_list) != len(seq_start_end):
        raise ValueError("legacy frame_list and seq_start_end lengths differ")

    scenes = []
    for scene_index, (start, end) in enumerate(seq_start_end):
        start, end = int(start), int(end)
        scene_traj = trajectories[start:end]
        num_agents = len(scene_traj)
        if num_agents < 1:
            raise ValueError("legacy scenes must contain at least one agent")
        scenes.append(
            {
                "scene_id": scene_index,
                "recording_name": "",
                "start_frame": int(frame_list[scene_index]),
                "obs_traj": scene_traj[:, :past_frames],
                "fut_traj": scene_traj[:, past_frames:],
                "context_mask": np.ones(num_agents, dtype=bool),
                "prediction_mask": np.ones(num_agents, dtype=bool),
                "past_valid_mask": np.ones(
                    (num_agents, past_frames), dtype=bool
                ),
                "future_valid_mask": np.ones(
                    (num_agents, future_frames), dtype=bool
                ),
                "target_mask": np.ones(num_agents, dtype=bool),
                # Historical files do not carry real IDs.  Local deterministic
                # IDs preserve uniqueness and stable ordering within a scene.
                "agent_ids": np.arange(num_agents, dtype=np.int64),
            }
        )
    return scenes


def _validated_scenes(data, past_frames, future_frames):
    """Read schema-v2 scenes, or upgrade a legacy pickle in memory."""
    if "scenes" not in data:
        return _legacy_scenes(data, past_frames, future_frames)
    if int(data.get("schema_version", 2)) != 2:
        raise ValueError(
            "pickles containing 'scenes' must use schema_version=2"
        )

    scenes = []
    seen_scene_ids = set()
    for fallback_id, raw_scene in enumerate(data["scenes"]):
        obs = np.asarray(raw_scene["obs_traj"], dtype=np.float32)
        future = np.asarray(raw_scene["fut_traj"], dtype=np.float32)
        if obs.ndim != 3 or obs.shape[1:] != (past_frames, 2):
            raise ValueError(
                "obs_traj must have shape [A,P,2], got "
                f"{obs.shape}"
            )
        if future.shape != (obs.shape[0], future_frames, 2):
            raise ValueError(
                "fut_traj must have shape [A,F,2], got "
                f"{future.shape}"
            )

        context_mask = np.asarray(
            raw_scene.get(
                "context_mask", np.ones(obs.shape[0], dtype=bool)
            ),
            dtype=bool,
        )
        prediction_mask = np.asarray(
            raw_scene.get("prediction_mask", context_mask),
            dtype=bool,
        )
        past_valid_mask = np.asarray(
            raw_scene.get(
                "past_valid_mask",
                np.ones((obs.shape[0], past_frames), dtype=bool),
            ),
            dtype=bool,
        )
        future_valid_mask = np.asarray(
            raw_scene.get(
                "future_valid_mask",
                np.isfinite(future).all(axis=-1),
            ),
            dtype=bool,
        )
        target_mask = np.asarray(raw_scene["target_mask"], dtype=bool)
        agent_ids = np.asarray(raw_scene["agent_ids"], dtype=np.int64)
        expected = (obs.shape[0],)
        if (
            context_mask.shape != expected
            or prediction_mask.shape != expected
            or target_mask.shape != expected
            or agent_ids.shape != expected
            or past_valid_mask.shape != (obs.shape[0], past_frames)
            or future_valid_mask.shape
            != (obs.shape[0], future_frames)
        ):
            raise ValueError(
                "invalid context/prediction/target/agent/time mask shape for "
                f"A={obs.shape[0]}, P={past_frames}, F={future_frames}"
            )
        if np.any(prediction_mask & ~context_mask):
            raise ValueError(
                "prediction_mask must be a subset of context_mask"
            )
        if np.any(target_mask & ~context_mask):
            raise ValueError("target_mask must be a subset of context_mask")
        if np.any(target_mask & ~prediction_mask):
            raise ValueError(
                "target_mask must be a subset of prediction_mask"
            )
        if not np.array_equal(prediction_mask, context_mask):
            raise ValueError(
                "schema-v2 currently requires prediction_mask == "
                "context_mask for every anchor-visible agent"
            )
        if np.any(
            future_valid_mask
            & ~prediction_mask[:, None]
        ):
            raise ValueError(
                "future_valid_mask may only mark prediction agents"
            )

        # Scene pickles are unpadded.  Accept and remove invalid slots from
        # externally-produced files, then restore the invariant "A=context".
        obs = obs[context_mask]
        future = future[context_mask]
        prediction_mask = prediction_mask[context_mask]
        past_valid_mask = past_valid_mask[context_mask]
        future_valid_mask = future_valid_mask[context_mask]
        target_mask = target_mask[context_mask]
        agent_ids = agent_ids[context_mask]
        if len(agent_ids) < 1:
            raise ValueError("every supervised scene needs context")
        if not future_valid_mask.any():
            raise ValueError(
                "every serialized supervised scene needs at least one "
                "valid future point"
            )
        if np.any(agent_ids < 0) or len(np.unique(agent_ids)) != len(agent_ids):
            raise ValueError("valid agent_ids must be unique and non-negative")

        order = np.argsort(agent_ids, kind="stable")
        obs = obs[order]
        future = future[order]
        prediction_mask = prediction_mask[order]
        past_valid_mask = past_valid_mask[order]
        future_valid_mask = future_valid_mask[order]
        target_mask = target_mask[order]
        agent_ids = agent_ids[order]
        for valid in past_valid_mask:
            first_valid = int(np.argmax(valid))
            if (
                valid.sum() < 1
                or not valid[-1]
                or valid[:first_valid].any()
                or not valid[first_valid:].all()
            ):
                raise ValueError(
                    "past_valid_mask must mark a contiguous anchor suffix "
                    "with at least one point"
                )
        if not np.isfinite(obs[past_valid_mask]).all():
            raise ValueError("valid context observations must be finite")
        if not np.isfinite(future[future_valid_mask]).all():
            raise ValueError("valid future observations must be finite")
        strict_targets = (
            past_valid_mask.all(axis=1)
            & future_valid_mask.all(axis=1)
        )
        if not np.array_equal(target_mask, strict_targets):
            raise ValueError(
                "target_mask must exactly mark agents with complete past "
                "and complete future"
            )
        obs = obs.copy()
        obs[~past_valid_mask] = np.nan
        future = future.copy()
        future[~future_valid_mask] = np.nan

        scene_id = int(raw_scene.get("scene_id", fallback_id))
        if scene_id < 0 or scene_id in seen_scene_ids:
            raise ValueError("scene_id values must be unique and non-negative")
        seen_scene_ids.add(scene_id)
        scenes.append(
            {
                "scene_id": scene_id,
                "recording_name": str(
                    raw_scene.get("recording_name", "")
                ),
                "start_frame": int(raw_scene.get("start_frame", 0)),
                "obs_traj": obs,
                "fut_traj": future,
                "context_mask": np.ones(len(agent_ids), dtype=bool),
                "prediction_mask": prediction_mask,
                "past_valid_mask": past_valid_mask,
                "future_valid_mask": future_valid_mask,
                "target_mask": target_mask,
                "agent_ids": agent_ids,
            }
        )
    if not scenes:
        raise ValueError("pickle contains no scenes")
    return scenes


def _prepare_scene(raw_scene, cfg, rotate_time_frame):
    """Build context features and a causal, fully finite future tensor.

    Censored future timestamps are not ground truth.  They are completed with
    a constant-velocity extrapolation from the anchor using only the last
    observed past velocity.  ``future_valid_mask`` is retained separately and
    remains the sole authority for supervision and metrics.
    """
    past_abs = torch.as_tensor(
        raw_scene["obs_traj"], dtype=torch.float32
    )
    past_valid_mask = torch.as_tensor(
        raw_scene["past_valid_mask"], dtype=torch.bool
    )
    prediction_mask = torch.as_tensor(
        raw_scene["prediction_mask"], dtype=torch.bool
    )
    target_mask = torch.as_tensor(
        raw_scene["target_mask"], dtype=torch.bool
    )
    future_valid_mask = torch.as_tensor(
        raw_scene["future_valid_mask"], dtype=torch.bool
    )
    future_abs = torch.as_tensor(
        raw_scene["fut_traj"], dtype=torch.float32
    )

    initial_pos = past_abs[:, -1:]
    past_abs = torch.nan_to_num(
        past_abs, nan=0.0, posinf=0.0, neginf=0.0
    )
    past_rel = torch.nan_to_num(
        past_abs - initial_pos, nan=0.0, posinf=0.0, neginf=0.0
    ).contiguous()
    past_abs[~past_valid_mask] = 0
    past_rel[~past_valid_mask] = 0
    observed_future_rel = torch.nan_to_num(
        future_abs - initial_pos, nan=0.0, posinf=0.0, neginf=0.0
    ).contiguous()

    target_dt = _cfg_get(cfg, "target_dt", 1.0)
    anchor_velocity = _velocity(
        past_rel, past_valid_mask, target_dt
    )[:, -1]
    future_offsets = (
        torch.arange(
            1,
            future_abs.shape[1] + 1,
            dtype=past_rel.dtype,
            device=past_rel.device,
        )[None, :, None]
        * float(target_dt)
        * anchor_velocity[:, None]
    )
    future_rel = torch.where(
        future_valid_mask[..., None],
        observed_future_rel,
        future_offsets,
    ).contiguous()
    future_rel[~prediction_mask] = 0

    if _cfg_get(cfg, "rotate", False):
        past_rel, future_rel, past_abs = rotate_traj(
            past_rel[None],
            future_rel[None],
            past_abs[None],
            rotate_time_frame=rotate_time_frame,
        )
        past_rel = past_rel[0]
        future_rel = future_rel[0]
        past_abs = past_abs[0]

    past_vel = _velocity(past_rel, past_valid_mask, target_dt)
    past_features = torch.cat(
        (past_abs, past_rel, past_vel), dim=-1
    ).contiguous()
    past_features[~past_valid_mask] = 0
    future_vel = _velocity(
        future_rel,
        None,
        target_dt,
        initial_value=0.0,
        initial_valid=prediction_mask,
    )
    return {
        "past_traj_original_scale": past_features,
        "fut_traj_original_scale": future_rel,
        "fut_traj_vel": future_vel,
        "context_mask": torch.as_tensor(
            raw_scene["context_mask"], dtype=torch.bool
        ),
        "prediction_mask": prediction_mask,
        "past_valid_mask": past_valid_mask,
        "future_valid_mask": future_valid_mask,
        "target_mask": target_mask,
        "agent_ids": torch.as_tensor(
            raw_scene["agent_ids"], dtype=torch.int64
        ),
        "scene_id": torch.tensor(
            raw_scene["scene_id"], dtype=torch.int64
        ),
        "start_frame": torch.tensor(
            raw_scene["start_frame"], dtype=torch.int64
        ),
        # Muss erhalten bleiben: ``start_frame`` zaehlt je Aufnahme neu ab
        # null. Ohne den Namen laufen mehrere Aufnahmen in einem Split zu
        # einer einzigen Pseudo-Aufnahme zusammen, und jede Auswahl "an
        # dieser Stelle der Gesamtzeit" waehlt dann aus einem gemischten,
        # ueberlappenden Frame-Bereich.
        "recording_name": str(raw_scene.get("recording_name", "")),
    }


def _fit_channel_stats(scenes):
    past_values = torch.cat(
        [
            scene["past_traj_original_scale"][
                scene["past_valid_mask"]
            ].reshape(-1, 6)
            for scene in scenes
        ],
        dim=0,
    )
    future_values = torch.cat(
        [
            scene["fut_traj_original_scale"][
                scene["future_valid_mask"]
            ].reshape(-1, 2)
            for scene in scenes
        ],
        dim=0,
    )
    return (
        past_values.amin(dim=0).tolist(),
        past_values.amax(dim=0).tolist(),
        future_values.amin(dim=0).tolist(),
        future_values.amax(dim=0).tolist(),
    )


def _normalize_scenes(scenes, cfg):
    data_norm = _cfg_get(cfg, "data_norm", "original")
    if data_norm not in {"min_max", "original"}:
        raise NotImplementedError(
            f"Data normalization [{data_norm}] is not implemented yet."
        )
    for scene in scenes:
        past = scene["past_traj_original_scale"]
        future = scene["fut_traj_original_scale"]
        if data_norm == "min_max":
            scene["past_traj"] = normalize_min_max(
                past,
                cfg.past_traj_min,
                cfg.past_traj_max,
                -1,
                1,
            ).contiguous()
            scene["past_traj"][~scene["past_valid_mask"]] = 0
            scene["fut_traj"] = normalize_min_max(
                future,
                cfg.fut_traj_min,
                cfg.fut_traj_max,
                -1,
                1,
            ).contiguous()
        else:
            scene["past_traj"] = past
            scene["fut_traj"] = future.clone()


def _apply_rotation_augmentation(scene, cfg):
    """Return a rotated clone using exactly one angle for the whole scene."""
    past_abs, past_rel, _ = scene[
        "past_traj_original_scale"
    ].chunk(3, dim=-1)
    future_rel = scene["fut_traj_original_scale"]

    angle = torch.rand((), device=past_abs.device) * (2 * math.pi)
    rotation = torch.stack(
        (
            torch.stack((torch.cos(angle), torch.sin(angle))),
            torch.stack((-torch.sin(angle), torch.cos(angle))),
        )
    )

    def apply(values):
        return torch.matmul(values, rotation.transpose(0, 1))

    past_abs = apply(past_abs)
    past_rel = apply(past_rel)
    future_rel = apply(future_rel)
    past_features = torch.cat(
        (
            past_abs,
            past_rel,
            _velocity(
                past_rel,
                scene["past_valid_mask"],
                _cfg_get(cfg, "target_dt", 1.0),
            ),
        ),
        dim=-1,
    ).contiguous()
    past_features[~scene["past_valid_mask"]] = 0
    future_vel = _velocity(
        future_rel,
        None,
        _cfg_get(cfg, "target_dt", 1.0),
        initial_value=0.0,
        initial_valid=scene["prediction_mask"],
    )

    if _cfg_get(cfg, "data_norm", "original") == "min_max":
        past_normalized = normalize_min_max(
            past_features,
            cfg.past_traj_min,
            cfg.past_traj_max,
            -1,
            1,
        ).contiguous()
        past_normalized[~scene["past_valid_mask"]] = 0
        future_normalized = normalize_min_max(
            future_rel,
            cfg.fut_traj_min,
            cfg.fut_traj_max,
            -1,
            1,
        ).contiguous()
    else:
        past_normalized = past_features
        future_normalized = future_rel
    return (
        past_normalized,
        future_normalized,
        past_features,
        future_rel,
        future_vel,
    )


def _select_cached_agents(value, indices):
    if value.ndim < 2:
        raise ValueError(
            "cached teacher tensors must have shape [K,A,...]"
        )
    index = torch.as_tensor(indices, dtype=torch.int64)
    return value.index_select(1, index)


def _metadata_matches(actual, expected):
    """Numerically compare scalar/list cache contract values."""
    try:
        actual_array = np.asarray(actual)
        expected_array = np.asarray(expected)
        if actual_array.shape != expected_array.shape:
            return False
        if (
            np.issubdtype(actual_array.dtype, np.number)
            and np.issubdtype(expected_array.dtype, np.number)
        ):
            return bool(
                np.allclose(
                    actual_array,
                    expected_array,
                    rtol=1e-6,
                    atol=1e-7,
                    equal_nan=True,
                )
            )
        return bool(np.array_equal(actual_array, expected_array))
    except (TypeError, ValueError):
        return actual == expected


def _validate_imle_metadata(meta_data, cfg, path):
    """Validate cache timing and normalization semantics when declared.

    Truly legacy caches without metadata remain readable.  A schema-v2 cache,
    however, advertises stable scene/mask semantics and is therefore required
    to carry the complete tri-mask contract.
    """
    if meta_data is None:
        return False
    if not isinstance(meta_data, dict):
        raise ValueError(f"IMLE cache meta_data must be a dict: {path}")
    if not meta_data:
        return False

    schema_v2_cache = int(meta_data.get("schema_version", 1)) >= 2
    if schema_v2_cache:
        required_metadata = (
            "past_frames",
            "future_frames",
            "target_dt",
            "past_traj_min",
            "past_traj_max",
            "fut_traj_min",
            "fut_traj_max",
        )
        missing_metadata = [
            key
            for key in required_metadata
            if meta_data.get(key) is None
        ]
        if missing_metadata:
            raise ValueError(
                "schema-v2 IMLE cache metadata is incomplete; missing "
                f"{missing_metadata} in {path}; regenerate the cache"
            )

    if cfg is not None:
        expected_values = {
            "past_frames": _cfg_get(cfg, "past_frames"),
            "future_frames": _cfg_get(cfg, "future_frames"),
            "target_dt": _cfg_get(
                cfg, "target_dt", _cfg_get(cfg, "dt")
            ),
            "past_traj_min": _cfg_get(cfg, "past_traj_min"),
            "past_traj_max": _cfg_get(cfg, "past_traj_max"),
            "fut_traj_min": _cfg_get(cfg, "fut_traj_min"),
            "fut_traj_max": _cfg_get(cfg, "fut_traj_max"),
        }
        for key, expected in expected_values.items():
            actual = meta_data.get(key)
            if actual is None or expected is None:
                continue
            if not _metadata_matches(actual, expected):
                raise ValueError(
                    f"IMLE cache metadata mismatch for {key} in {path}: "
                    f"cached={actual!r}, current={expected!r}"
                )

        cached_cfg = meta_data.get("cfg")
        if isinstance(cached_cfg, dict):
            cached_norm = cached_cfg.get("data_norm")
            current_norm = _cfg_get(cfg, "data_norm")
            if (
                cached_norm is not None
                and current_norm is not None
                and cached_norm != current_norm
            ):
                raise ValueError(
                    "IMLE cache metadata mismatch for data_norm in "
                    f"{path}: cached={cached_norm!r}, "
                    f"current={current_norm!r}"
                )
    return schema_v2_cache


def _validate_cached_mask(
    entry,
    key,
    current,
    positions,
    scene_id,
):
    """Align one cached agent mask and compare it exactly."""
    cached = entry[key]
    if cached is None:
        return
    cached = np.asarray(cached, dtype=bool)
    if cached.ndim != current.ndim:
        raise ValueError(
            f"IMLE cache {key} rank mismatch in scene_id={scene_id}"
        )
    if entry["agent_ids"] is not None:
        num_slots = np.asarray(entry["agent_ids"]).shape[0]
        if cached.shape[0] != num_slots:
            raise ValueError(
                f"IMLE cache {key}/agent_ids shape mismatch in "
                f"scene_id={scene_id}"
            )
    aligned = cached[positions]
    if not np.array_equal(aligned, current):
        raise ValueError(
            f"IMLE cache {key} mismatch in scene_id={scene_id}"
        )


def _validate_cached_trajectory(
    entry,
    key,
    current,
    positions,
    scene_id,
):
    """Align one original-scale trajectory and compare it numerically."""
    cached = np.asarray(entry[key])
    current = np.asarray(current)
    if cached.ndim != current.ndim:
        raise ValueError(
            f"IMLE cache {key} rank mismatch in scene_id={scene_id}: "
            f"cached={cached.shape}, current={current.shape}"
        )
    num_slots = np.asarray(entry["agent_ids"]).shape[0]
    if cached.shape[0] != num_slots:
        raise ValueError(
            f"IMLE cache {key}/agent_ids shape mismatch in "
            f"scene_id={scene_id}"
        )
    aligned = cached[positions]
    if aligned.shape != current.shape:
        raise ValueError(
            f"IMLE cache {key} shape mismatch in scene_id={scene_id}: "
            f"cached={aligned.shape}, current={current.shape}"
        )
    try:
        matches = np.allclose(
            aligned.astype(np.float32, copy=False),
            current.astype(np.float32, copy=False),
            rtol=1e-6,
            atol=1e-7,
            equal_nan=True,
        )
    except (TypeError, ValueError):
        matches = False
    if not matches:
        raise ValueError(
            f"IMLE cache {key} mismatch in scene_id={scene_id}; "
            "the scene coordinates or completion changed, regenerate "
            "the cache"
        )


def _load_imle_entries(data_dir, subset, scenes, cfg=None):
    """Load teacher targets and align them by stable ``scene_id``."""
    cache_dir = os.path.join(data_dir, "imle", subset)
    os.makedirs(cache_dir, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(cache_dir, "*train*.pkl")))
    if not paths:
        raise FileNotFoundError(f"no IMLE cache files found in {cache_dir}")

    keyed_entries = {}
    positional_entries = []
    meta_data = None
    for path in paths:
        with open(path, "rb") as file:
            data = pickle.load(file)
        path_meta_data = data.get("meta_data")
        schema_v2_cache = _validate_imle_metadata(
            path_meta_data, cfg, path
        )
        if meta_data is None and path_meta_data is not None:
            meta_data = path_meta_data
        if "y_t" not in data or "y_pred_data" not in data:
            raise KeyError(f"IMLE cache lacks teacher targets: {path}")

        y_t = np.asarray(data["y_t"])
        # Denoising caches store a state/time axis after B.  Historical
        # loader behavior selected its final state.
        if y_t.ndim >= 6:
            y_t = y_t[:, -1]
        y_pred_data = np.asarray(data["y_pred_data"])
        if len(y_t) != len(y_pred_data):
            raise ValueError("IMLE teacher arrays have different batch sizes")

        scene_ids = data.get("scene_id")
        cached_ids = data.get("agent_ids")
        cached_context = data.get("context_mask")
        cached_prediction = data.get("prediction_mask")
        cached_target = data.get("target_mask")
        cached_past_valid = data.get("past_valid_mask")
        cached_future_valid = data.get("future_valid_mask")
        cached_start_frame = data.get("start_frame")
        cached_past_original = data.get("past_traj_original_scale")
        cached_future_original = data.get("fut_traj_original_scale")
        if schema_v2_cache:
            required_contract = {
                "scene_id": scene_ids,
                "agent_ids": cached_ids,
                "context_mask": cached_context,
                "prediction_mask": cached_prediction,
                "target_mask": cached_target,
                "past_valid_mask": cached_past_valid,
                "future_valid_mask": cached_future_valid,
                "start_frame": cached_start_frame,
                "past_traj_original_scale": cached_past_original,
                "fut_traj_original_scale": cached_future_original,
            }
            missing_contract = [
                key
                for key, value in required_contract.items()
                if value is None
            ]
            if missing_contract:
                raise ValueError(
                    "schema-v2 IMLE cache lacks causal scene contract "
                    f"{missing_contract}: {path}; regenerate the cache"
                )
        for key, value in (
            ("scene_id", scene_ids),
            ("agent_ids", cached_ids),
            ("context_mask", cached_context),
            ("prediction_mask", cached_prediction),
            ("target_mask", cached_target),
            ("past_valid_mask", cached_past_valid),
            ("future_valid_mask", cached_future_valid),
            ("start_frame", cached_start_frame),
            ("past_traj_original_scale", cached_past_original),
            ("fut_traj_original_scale", cached_future_original),
        ):
            if value is not None and len(value) != len(y_t):
                raise ValueError(
                    f"IMLE cache {key} batch length mismatch in {path}"
                )
        for row in range(len(y_t)):
            if y_t[row].ndim < 2 or y_pred_data[row].ndim < 2:
                raise ValueError(
                    "IMLE teacher rows must have shape [K,A,...]"
                )
            if y_t[row].shape[1] != y_pred_data[row].shape[1]:
                raise ValueError(
                    "IMLE teacher rows disagree on the agent dimension"
                )
            if (
                cached_ids is not None
                and len(np.asarray(cached_ids[row]))
                != y_t[row].shape[1]
            ):
                raise ValueError(
                    "IMLE cache agent_ids/teacher agent dimension mismatch "
                    f"in row={row}: {path}"
                )
            entry = {
                "y_t": torch.as_tensor(y_t[row], dtype=torch.float32),
                "y_pred_data": torch.as_tensor(
                    y_pred_data[row], dtype=torch.float32
                ),
                "agent_ids": (
                    None
                    if cached_ids is None
                    else np.asarray(cached_ids[row], dtype=np.int64)
                ),
                "context_mask": (
                    None
                    if cached_context is None
                    else np.asarray(cached_context[row], dtype=bool)
                ),
                "prediction_mask": (
                    None
                    if cached_prediction is None
                    else np.asarray(
                        cached_prediction[row], dtype=bool
                    )
                ),
                "target_mask": (
                    None
                    if cached_target is None
                    else np.asarray(cached_target[row], dtype=bool)
                ),
                "past_valid_mask": (
                    None
                    if cached_past_valid is None
                    else np.asarray(cached_past_valid[row], dtype=bool)
                ),
                "future_valid_mask": (
                    None
                    if cached_future_valid is None
                    else np.asarray(
                        cached_future_valid[row], dtype=bool
                    )
                ),
                "start_frame": (
                    None
                    if cached_start_frame is None
                    else int(np.asarray(cached_start_frame)[row])
                ),
                "past_traj_original_scale": (
                    None
                    if cached_past_original is None
                    else np.asarray(cached_past_original[row])
                ),
                "fut_traj_original_scale": (
                    None
                    if cached_future_original is None
                    else np.asarray(cached_future_original[row])
                ),
                "schema_v2": schema_v2_cache,
            }
            if scene_ids is None:
                positional_entries.append(entry)
            else:
                scene_id = int(np.asarray(scene_ids)[row])
                if scene_id in keyed_entries:
                    raise ValueError(
                        f"duplicate scene_id={scene_id} in IMLE caches"
                    )
                keyed_entries[scene_id] = entry

    aligned = []
    for index, scene in enumerate(scenes):
        scene_id = int(scene["scene_id"])
        if keyed_entries:
            if scene_id not in keyed_entries:
                raise KeyError(
                    f"IMLE cache has no entry for scene_id={scene_id}"
                )
            entry = keyed_entries[scene_id]
        else:
            if index >= len(positional_entries):
                raise ValueError("IMLE cache is shorter than the dataset")
            entry = positional_entries[index]

        scene_agent_ids = scene["agent_ids"].cpu().numpy()
        if entry["agent_ids"] is not None:
            cached_agent_slots = np.asarray(
                entry["agent_ids"], dtype=np.int64
            )
            if cached_agent_slots.ndim != 1:
                raise ValueError(
                    "IMLE cache agent_ids must be one-dimensional in "
                    f"scene_id={scene_id}"
                )
            valid = (
                np.ones_like(cached_agent_slots, dtype=bool)
                if entry["context_mask"] is None
                else np.asarray(entry["context_mask"], dtype=bool)
            )
            if valid.shape != cached_agent_slots.shape:
                raise ValueError(
                    "IMLE cache context_mask/agent_ids shape mismatch in "
                    f"scene_id={scene_id}"
                )
            cached_agent_ids = cached_agent_slots[valid]
            if (
                np.any(cached_agent_ids < 0)
                or len(np.unique(cached_agent_ids))
                != len(cached_agent_ids)
            ):
                raise ValueError(
                    "IMLE cache valid agent_ids must be unique and "
                    f"non-negative in scene_id={scene_id}"
                )

            cached_agent_set = {
                int(agent_id) for agent_id in cached_agent_ids
            }
            scene_agent_set = {
                int(agent_id) for agent_id in scene_agent_ids
            }
            if (
                len(cached_agent_ids) != len(scene_agent_ids)
                or cached_agent_set != scene_agent_set
            ):
                missing = sorted(scene_agent_set - cached_agent_set)
                extra = sorted(cached_agent_set - scene_agent_set)
                raise ValueError(
                    f"IMLE cache agent mismatch in scene_id={scene_id}: "
                    f"missing={missing}, extra={extra}"
                )

            valid_positions = np.flatnonzero(valid)
            lookup = {
                int(agent_id): int(valid_positions[position])
                for position, agent_id in enumerate(cached_agent_ids)
            }
            positions = [
                lookup[int(agent_id)] for agent_id in scene_agent_ids
            ]
        else:
            positions = list(range(len(scene_agent_ids)))

        for mask_key in (
            "context_mask",
            "prediction_mask",
            "target_mask",
            "past_valid_mask",
            "future_valid_mask",
        ):
            if entry[mask_key] is None:
                continue
            if mask_key not in scene:
                raise ValueError(
                    f"current scene lacks {mask_key} required by IMLE cache "
                    f"in scene_id={scene_id}"
                )
            _validate_cached_mask(
                entry,
                mask_key,
                scene[mask_key].cpu().numpy(),
                positions,
                scene_id,
            )
        if entry["schema_v2"]:
            for trajectory_key in (
                "past_traj_original_scale",
                "fut_traj_original_scale",
            ):
                if trajectory_key not in scene:
                    raise ValueError(
                        f"current scene lacks {trajectory_key} required by "
                        f"schema-v2 IMLE cache in scene_id={scene_id}"
                    )
                current = scene[trajectory_key]
                if torch.is_tensor(current):
                    current = current.detach().cpu().numpy()
                _validate_cached_trajectory(
                    entry,
                    trajectory_key,
                    current,
                    positions,
                    scene_id,
                )
        if (
            entry["start_frame"] is not None
            and entry["start_frame"] != int(scene["start_frame"])
        ):
            raise ValueError(
                "IMLE cache start_frame mismatch in "
                f"scene_id={scene_id}: cached={entry['start_frame']}, "
                f"current={int(scene['start_frame'])}"
            )

        aligned.append(
            {
                "y_t": _select_cached_agents(
                    entry["y_t"], positions
                ),
                "y_pred_data": _select_cached_agents(
                    entry["y_pred_data"], positions
                ),
            }
        )
    return aligned, {} if meta_data is None else meta_data


class JuelichDataset:
    """Scene-wise Juelich data with separate context and target masks."""

    def __init__(
        self,
        cfg,
        training=True,
        data_dir=None,
        subset=None,
        rotate_time_frame=0,
        imle=False,
        split=None,
    ):
        if split is None:
            split = "train" if training else "test"
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be 'train', 'val' or 'test'")
        if data_dir is None or subset is None:
            raise ValueError("data_dir and subset are required")

        data_file_path = os.path.join(
            data_dir,
            "original",
            subset,
            f"{subset}_{split}.pkl",
        )
        with open(data_file_path, "rb") as file:
            serialized = pickle.load(file)

        self.cfg = cfg
        self.training = bool(training)
        self.split = split
        self.rotate_time_frame = rotate_time_frame
        self.imle = bool(imle)
        self.rotate_aug = bool(
            _cfg_get(cfg, "rotate_aug", False) and training
        )
        if self.imle and self.rotate_aug:
            raise ValueError(
                "rotate_aug cannot be combined with cached IMLE targets: "
                "the context and ground truth would rotate while the cached "
                "teacher trajectories stayed in the original frame"
            )

        raw_scenes = _validated_scenes(
            serialized, cfg.past_frames, cfg.future_frames
        )
        self.scenes = [
            _prepare_scene(scene, cfg, rotate_time_frame)
            for scene in raw_scenes
        ]
        self.max_agents = max(
            int(scene["context_mask"].sum()) for scene in self.scenes
        )
        # Diagnostic only.  Dynamic A comes from each collated batch; do not
        # resize the model's agent embedding/checkpoint state here.
        prior_max_agents = int(_cfg_get(cfg, "max_agents", 0) or 0)
        cfg.max_agents = max(prior_max_agents, self.max_agents)

        # ``training`` controls fitting; validation/test datasets only consume
        # the train statistics already attached to the shared config.
        if training:
            (
                cfg.past_traj_min,
                cfg.past_traj_max,
                cfg.fut_traj_min,
                cfg.fut_traj_max,
            ) = _fit_channel_stats(self.scenes)
        elif _cfg_get(cfg, "data_norm", "original") == "min_max":
            required_stats = (
                "past_traj_min",
                "past_traj_max",
                "fut_traj_min",
                "fut_traj_max",
            )
            missing = [
                key for key in required_stats if not hasattr(cfg, key)
            ]
            if missing:
                raise ValueError(
                    "validation/test requires train normalization stats: "
                    + ", ".join(missing)
                )
        _normalize_scenes(self.scenes, cfg)

        self.imle_meta_data = None
        if imle:
            self.imle_entries, self.imle_meta_data = _load_imle_entries(
                data_dir, subset, self.scenes, cfg=cfg
            )

    def __len__(self):
        return len(self.scenes)

    def __getitem__(self, item):
        scene = self.scenes[item]
        if self.rotate_aug:
            (
                past_traj,
                future_traj,
                past_original,
                future_original,
                future_velocity,
            ) = _apply_rotation_augmentation(scene, self.cfg)
        else:
            past_traj = scene["past_traj"]
            future_traj = scene["fut_traj"]
            past_original = scene["past_traj_original_scale"]
            future_original = scene["fut_traj_original_scale"]
            future_velocity = scene["fut_traj_vel"]

        output = {
            "indexes": torch.tensor([item], dtype=torch.int32),
            "past_traj": past_traj,
            "fut_traj": future_traj,
            "past_traj_original_scale": past_original,
            "fut_traj_original_scale": future_original,
            "fut_traj_vel": future_velocity,
            "context_mask": scene["context_mask"],
            "prediction_mask": scene["prediction_mask"],
            "target_mask": scene["target_mask"],
            "past_valid_mask": scene["past_valid_mask"],
            "future_valid_mask": scene["future_valid_mask"],
            "agent_ids": scene["agent_ids"],
            "scene_id": scene["scene_id"],
            "start_frame": scene["start_frame"],
        }
        if self.imle:
            output.update(self.imle_entries[item])
        return output
