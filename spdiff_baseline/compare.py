"""Paired MoFlow / Social-GRU / causal SPDiff evaluation on identical scenes."""
from __future__ import annotations

import argparse
import copy
import hashlib
import time
from datetime import datetime, timezone

import numpy as np
import torch

from simple_social_step.data import DataSettings, build_split, train_normalization
from simple_social_step.metrics import MetricAccumulator
from simple_social_step.model import constant_velocity

from .common import load_checkpoint, now_iso, project_path, resolve_device
from .evaluate import (
    SampleMetrics, compare_normalization, fingerprint_scene, sampling_options,
    scene_iterator, synchronize, validate_data_hashes, validate_options, write_outputs,
)


def load_gru_checkpoint(path, device):
    payload = torch.load(project_path(path), map_location="cpu", weights_only=False)
    kind = payload.get("format")
    if kind == "simple_social_step/v1":
        from simple_social_step.common import load_checkpoint as loader
        label = "social_gru"
    elif kind == "social_gru_codex/v1":
        from social_gru_codex.common import load_checkpoint as loader
        label = "social_gru_codex"
    else:
        raise ValueError(f"Unsupported Social-GRU checkpoint format: {kind!r}")
    model, payload = loader(path, device)
    return model, payload, label


def validate_pair(spdiff, gru, data_dir=None):
    left, right = (DataSettings.from_dict(payload["settings"]["data"]) for payload in (spdiff, gru))
    for key in ("past_frames", "future_frames", "dt", "subset"):
        if getattr(left, key) != getattr(right, key):
            raise ValueError(f"Data contract differs between SPDiff and GRU: {key}")
    for name, payload in (("SPDiff", spdiff), ("GRU", gru)):
        if not np.isclose(payload["model_config"].get("dt", left.dt), left.dt):
            raise ValueError(f"{name} model dt differs from its data contract")
    if data_dir is None and left.path.resolve() != right.path.resolve():
        raise ValueError("Data directories differ; --data-dir is only for explicitly relocated identical data")
    compare_normalization(spdiff["normalization"], gru["normalization"], "SPDiff versus GRU")
    values = dict(spdiff["settings"]["data"])
    if data_dir is not None:
        values["directory"] = data_dir
    return DataSettings.from_dict(values)


def validate_moflow_config(cfg, settings, num_samples):
    for key in ("past_frames", "future_frames"):
        if int(getattr(cfg, key)) != getattr(settings, key):
            raise ValueError(f"MoFlow data contract differs: {key}")
    if not np.isclose(float(cfg.get("target_dt", 1.0)), settings.dt):
        raise ValueError("MoFlow data contract differs: target_dt")
    if bool(cfg.get("rotate", False)) or bool(cfg.get("rotate_aug", False)):
        raise ValueError("Rotated MoFlow context is not supported by this fixed-world comparison")
    if str(cfg.get("data_norm", "")) != "min_max":
        raise ValueError("Expected MoFlow min_max normalization")
    if int(cfg.denoising_head_preds) != num_samples:
        raise ValueError(f"MoFlow produces {cfg.denoising_head_preds} modes; --num-samples must match for equal-K comparison")


def load_moflow_runtime(checkpoint, kind, settings, device):
    from saliency.runtime import _load_runtime, _load_teacher_runtime

    # The shared Saliency loader accepts only train/test. Initialize from train
    # to compute normalization; do not read test during a validation comparison.
    config = {
        "model": {"checkpoint": str(project_path(checkpoint)), "device": str(device)},
        "data": {"directory": str(settings.path), "subset": settings.subset, "split": "train"},
        "vector_field": {"enabled": False},
    }
    if kind == "student":
        return _load_runtime(config)
    config["teacher"] = {"enabled": True, **config["model"]}
    return _load_teacher_runtime(config)


def causal_moflow_batch(raw, device):
    # Omit target membership, future validity and all future coordinates from
    # the model call. They are exclusively used by MetricAccumulator below.
    keys = ("past_traj", "past_traj_original_scale", "past_valid_mask", "context_mask",
            "prediction_mask", "agent_ids", "indexes", "batch_size", "scene_id", "start_frame")
    return {key: raw[key].to(device) for key in keys if key in raw}


def predict_moflow(runtime, kind, raw, seed):
    from saliency.predict import _predict_relative, _predict_teacher_relative

    causal = causal_moflow_batch(raw, runtime.device)
    devices = list(range(torch.cuda.device_count())) if runtime.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        if kind == "student":
            relative = _predict_relative(runtime, causal, causal["past_traj_original_scale"], seed)
        else:
            relative = _predict_teacher_relative(runtime, causal, seed)
    anchor = causal["past_traj_original_scale"][:, :, -1, :2]
    return relative + anchor[:, None, :, None]


def checkpoint_info(path, payload, model):
    return {
        "checkpoint": str(project_path(path)), "format": payload.get("format"),
        "seed": payload.get("seed"), "epoch": payload.get("epoch"),
        "model_id": payload.get("model_id"),
        "run_label": payload.get("run_label", payload.get("settings", {}).get("profile", "unknown")),
        "update": payload.get("update"), "best_update": payload.get("best_update"),
        "planned_updates": payload.get("planned_updates"),
        "selection_metric": payload.get("selection_metric"),
        "model_config": payload.get("model_config"),
        "training": payload.get("settings", {}).get("training"),
        "parameters": sum(p.numel() for p in model.parameters()),
    }


@torch.no_grad()
def compare_checkpoints(spdiff_checkpoint, gru_checkpoint, moflow_checkpoint, *,
                        split="val", device=torch.device("cpu"), moflow_kind="student",
                        data_dir=None, num_samples=20, sampling_steps=None, sampler=None,
                        seed=42, fixed_index=0, batch_size=4, max_scenes=None):
    if split not in {"val", "test"}:
        raise ValueError("Comparison split must be val or test")
    validate_options(num_samples, fixed_index, batch_size, max_scenes)
    spdiff_model, spdiff_payload = load_checkpoint(spdiff_checkpoint, device)
    gru_model, gru_payload, gru_label = load_gru_checkpoint(gru_checkpoint, device)
    settings = validate_pair(spdiff_payload, gru_payload, data_dir)
    runtime = load_moflow_runtime(moflow_checkpoint, moflow_kind, settings, device)
    validate_moflow_config(runtime.cfg, settings, num_samples)
    live_normalization = train_normalization(runtime.cfg)
    compare_normalization(spdiff_payload["normalization"], live_normalization, "SPDiff versus shared train data")
    compare_normalization(gru_payload["normalization"], live_normalization, "GRU versus shared train data")
    hashes = {
        "spdiff": validate_data_hashes(spdiff_payload, settings, split),
        gru_label: validate_data_hashes(gru_payload, settings, split),
    }
    data_cfg = copy.deepcopy(runtime.cfg)
    for key in ("fut_traj_min", "fut_traj_max"):
        data_cfg[key] = torch.as_tensor(data_cfg[key]).cpu().tolist()
    # A SINGLE dataset provides both normalized MoFlow input and original-scale
    # inputs/targets for GRU/SPDiff; scene IDs are never joined after evaluation.
    dataset = build_split(settings, split, data_cfg)
    indices = list(range(min(len(dataset), max_scenes or len(dataset))))
    if not indices:
        raise ValueError("Empty comparison split")
    options = sampling_options(spdiff_payload, num_samples=num_samples, sampling_steps=sampling_steps,
                               sampler=sampler, seed=seed)
    generated = {name: SampleMetrics(settings.future_frames, settings.dt, fixed_index)
                 for name in ("spdiff", "moflow")}
    deterministic = {name: MetricAccumulator(settings.future_frames, settings.dt)
                     for name in (gru_label, "constant_velocity")}
    times = {name: 0.0 for name in ("spdiff", "moflow", gru_label, "constant_velocity")}
    digest = hashlib.sha256()
    for item, batch in scene_iterator(dataset, indices, batch_size):
        from data.dataloader_juelich import seq_collate_juelich

        fingerprint_scene(digest, batch)
        inputs = batch.inputs.to(device)
        index = batch.meta.dataset_index[0]
        raw = seq_collate_juelich([item])
        tasks = {
            "spdiff": lambda: spdiff_model.sample(
                inputs.past_position, inputs.past_valid, inputs.agent_mask,
                horizon=settings.future_frames, **{**options, "seed": options["seed"] + index}),
            "moflow": lambda: predict_moflow(runtime, moflow_kind, raw, seed + index),
            gru_label: lambda: gru_model.rollout(
                inputs.past_position, inputs.past_valid, inputs.agent_mask,
                horizon=settings.future_frames).positions,
            "constant_velocity": lambda: constant_velocity(
                inputs.past_position, inputs.past_valid, inputs.agent_mask,
                settings.future_frames, settings.dt),
        }
        for name, predict in tasks.items():
            synchronize(device)
            start = time.perf_counter()
            predicted = predict()
            synchronize(device)
            times[name] += time.perf_counter() - start
            expected = (1, num_samples, inputs.agent_mask.shape[1], settings.future_frames, 2)
            if name in generated:
                if tuple(predicted.shape) != expected:
                    raise ValueError(f"Unexpected {name} output {tuple(predicted.shape)}, expected {expected}")
                generated[name].add(predicted.cpu(), batch.targets)
            else:
                if tuple(predicted.shape) != (1, *expected[2:]) or not torch.isfinite(predicted).all():
                    raise ValueError(f"Invalid {name} output")
                deterministic[name].add(
                    MetricAccumulator.distances(predicted[:, None].cpu(), batch.targets.future_position),
                    batch.targets.target_mask, batch.targets.future_valid, batch.targets.prediction_mask,
                )
    models = {name: {"protocols": value.summary(name)} for name, value in generated.items()}
    for name, value in deterministic.items():
        models[name] = {"protocols": {"deterministic": value.summary(name, "K=1, free rollout, no future GT input")}}
    models["spdiff"].update(checkpoint_info(spdiff_checkpoint, spdiff_payload, spdiff_model))
    models[gru_label].update(checkpoint_info(gru_checkpoint, gru_payload, gru_model))
    models["moflow"].update(checkpoint=str(runtime.checkpoint), model_kind=moflow_kind,
                              model_config=str(runtime.model_config),
                              parameters=sum(p.numel() for p in runtime.model.parameters()))
    for name, seconds in times.items():
        models[name]["timing"] = {"seconds": seconds, "seconds_per_scene": seconds / len(indices)}
    steps = int(options["sampling_steps"] or spdiff_model.config.diffusion_steps)
    models["spdiff"]["sampling"] = {**options, "sampling_steps": steps,
                                       "denoiser_calls_per_scene": settings.future_frames * steps}
    models["moflow"]["sampling"] = {
        "num_samples": num_samples,
        "network_calls_per_scene": 1 if moflow_kind == "student" else int(runtime.cfg.sampling_steps),
    }
    return {
        "created": now_iso(), "split": split, "models": models,
        "run_label": models["spdiff"]["run_label"],
        "num_scenes": len(indices), "full_split_num_scenes": len(dataset),
        "subset_evaluation": len(indices) != len(dataset), "dataset_indices": indices,
        "cohort_and_data_sha256": digest.hexdigest(), "data": settings.__dict__,
        "verified_data_hashes": hashes, "device": str(device),
        "seed": seed, "fixed_index": fixed_index,
        "seed_rule": "seed + original dataset_index, one unpadded scene per model call",
        "loader_batch_size": batch_size, "inference_scene_batch_size": 1,
        "limitations": [
            "Best-of-K is an oracle; no fair deterministic-K=1 ranking against these columns.",
            "Model comparisons do not isolate diffusion versus flow: encoders, losses and training budgets differ.",
            "Historical GRU/MoFlow checkpoints may lack training-data byte hashes; the shared current loader and train normalization are verified.",
            "Timing includes synchronization and initial invocation, with no warm-up correction; inference only.",
            "MoFlow already has an autoregressive physical decoder; this is not AR versus non-AR.",
            "Use validation for choices; test only after configuration and checkpoints are fixed.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spdiff-checkpoint", required=True)
    parser.add_argument("--gru-checkpoint", required=True)
    parser.add_argument("--moflow-checkpoint", required=True)
    parser.add_argument("--moflow-kind", choices=("student", "teacher"), default="student")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-dir")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--sampling-steps", type=int)
    parser.add_argument("--sampler", choices=("ddim", "ddpm"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fixed-index", type=int, default=0)
    parser.add_argument("--max-scenes", type=int)
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    if args.num_threads < 1:
        parser.error("--num-threads must be positive")
    torch.set_num_threads(args.num_threads)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = project_path(args.output_dir or f"outputs/spdiff_baseline/comparisons/{args.split}_{stamp}")
    if output.exists():
        raise FileExistsError(f"Comparison output already exists: {output}")
    report = compare_checkpoints(
        args.spdiff_checkpoint, args.gru_checkpoint, args.moflow_checkpoint,
        split=args.split, device=resolve_device(args.device), moflow_kind=args.moflow_kind,
        data_dir=args.data_dir, num_samples=args.num_samples, sampling_steps=args.sampling_steps,
        sampler=args.sampler, seed=args.seed, fixed_index=args.fixed_index,
        batch_size=args.batch_size, max_scenes=args.max_scenes,
    )
    write_outputs(output, report)
    print(f"Written: {output}")


if __name__ == "__main__":
    main()
