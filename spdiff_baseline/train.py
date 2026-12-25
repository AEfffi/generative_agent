"""Train the causal SPDiff adaptation independently of MoFlow and Social-GRU.

Checkpoint selection uses validation JADE averaged over a fixed bank of free
scene rollouts. The validation split alone selects checkpoints; no oracle
sample is used. A resumed run restores the optimizer, random state and cursor.
"""
from __future__ import annotations

import argparse
import copy
import math
import platform
import random
import re
import time

import numpy as np
import torch

from simple_social_step.data import (
    DataSettings, build_split, describe_split, loader_config, make_loader,
    subset_indices, train_normalization,
)
from simple_social_step.metrics import MetricAccumulator
from simple_social_step.train import curriculum_horizon, learning_rate_at
from .common import (
    MODEL_ID, file_sha256, fresh_directory, load_checkpoint, load_settings,
    now_iso, project_path, resolve_device, save_checkpoint, set_seed,
    source_hashes, write_json,
)
from .evaluate import sample_spread
from .model import SPDiff, SPDiffConfig


def epoch_indices(indices: list[int], seed: int, epoch: int) -> list[int]:
    order = np.random.default_rng(np.random.SeedSequence([seed, epoch])).permutation(len(indices))
    return [indices[int(index)] for index in order]


def resume_contract(settings: dict) -> dict:
    contract = copy.deepcopy(settings)
    contract["training"].pop("max_minutes", None)
    contract.pop("config_path", None)
    return contract


def restore_rng(payload: dict) -> None:
    torch.set_rng_state(payload["torch_rng_state"].cpu())
    np.random.set_state(payload["numpy_rng_state"])
    random.setstate(payload["python_rng_state"])
    if torch.cuda.is_available() and payload.get("cuda_rng_states"):
        torch.cuda.set_rng_state_all([state.cpu() for state in payload["cuda_rng_states"]])


@torch.no_grad()
def evaluate_loader(model, loader, device, future_frames, dt, evaluation) -> dict:
    """Stable per-scene seeds, independent of validation batch padding/order."""
    model.eval()
    accumulator = MetricAccumulator(future_frames, dt)
    spread_sum, spread_count = np.zeros(future_frames), 0
    for batch in loader:
        for index, scene_index in enumerate(batch.meta.dataset_index):
            mask = batch.inputs.agent_mask[index]
            # Trim trailing batch padding before sampling so its noise cannot
            # alter a real person's sample when another batch has more agents.
            active = mask.nonzero(as_tuple=False).flatten()
            width = int(active[-1]) + 1 if len(active) else 1
            past = batch.inputs.past_position[index:index + 1, :width].to(device)
            valid = batch.inputs.past_valid[index:index + 1, :width].to(device)
            agents = batch.inputs.agent_mask[index:index + 1, :width].to(device)
            predicted = model.sample(
                past, valid, agents, horizon=future_frames,
                num_samples=int(evaluation["num_samples"]),
                seed=int(evaluation["seed"]) + int(scene_index),
                sampling_steps=evaluation.get("sampling_steps"),
                sampler=evaluation.get("sampler", "ddim"),
            )
            if not torch.isfinite(predicted).all():
                raise FloatingPointError("Non-finite SPDiff validation predictions")
            future = batch.targets.future_position[index:index + 1, :width].to(device)
            target_mask = batch.targets.target_mask[index:index + 1, :width]
            accumulator.add(
                MetricAccumulator.distances(predicted, future),
                target_mask,
                batch.targets.future_valid[index:index + 1, :width],
                batch.targets.prediction_mask[index:index + 1, :width],
            )
            total, count = sample_spread(predicted.cpu(), target_mask)
            spread_sum += total
            spread_count += count
    result = accumulator.summary(
        "spdiff_validation_samples", "JADE_avg: expected error over fixed-seed free scene samples; no oracle",
    )
    if not result["num_target_slots"] or not result["JADE_avg"]:
        raise ValueError("Validation contains no strict target agents or metric horizons")
    result["sample_spread_per_step_m"] = (spread_sum / max(spread_count, 1)).tolist()
    return result


def estimate_acceleration_scale(batches, model_config: dict, normalization: dict) -> dict:
    """RMS next-acceleration per component over the given training scenes.

    The diffusion target is normalized by this data-derived number instead of a
    hand-set constant, so that it has about unit scale for the noise schedule.
    ``rms_per_component_mps2`` ([x, y]) is the per-axis variant used by
    ``per_axis_acceleration_scale``. ``batches`` must come from the training split only.
    """
    with torch.random.fork_rng(devices=[]):  # building the probe must not move the training RNG
        probe = SPDiff(SPDiffConfig(**{**model_config, "acceleration_scale_mps2": 1.0,
                                       "per_axis_acceleration_scale": False, "acceleration_scale_xy_mps2": None,
                                       "gradient_checkpointing": False}), normalization)
    chunks = []
    for batch in batches:
        inputs, targets = batch.inputs, batch.targets
        chunks.append(probe.teacher_accelerations(
            inputs.past_position, inputs.past_valid, inputs.agent_mask,
            targets.future_position, targets.future_valid & targets.prediction_mask[..., None],
        ))
    values = torch.cat(chunks) if chunks else torch.zeros(0, 2)
    if not len(values):
        raise ValueError("No supervised accelerations to estimate the target scale from")
    scale = float(values.square().mean().sqrt())
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Estimated acceleration scale is not positive")
    return {
        "scale_mps2": round(scale, 4), "num_targets": int(len(values)),
        "std_per_component_mps2": [round(float(v), 4) for v in values.std(0)],
        "rms_per_component_mps2": [round(float(v), 4) for v in values.square().mean(0).sqrt()],
        "source": "RMS of teacher-forced next accelerations over the training scenes used for training",
    }


def _validate_settings(settings: dict, num_threads: int, stop_after: int | None) -> None:
    training, evaluation = settings["training"], settings["evaluation"]
    for key in ("epochs", "batch_size", "seed"):
        if int(training[key]) < (0 if key == "seed" else 1):
            raise ValueError(f"Invalid {key}")
    for key in ("max_updates", "max_minutes", "validate_every_updates", "max_train_scenes", "max_val_scenes"):
        value = training.get(key)
        if value is not None and (not math.isfinite(float(value)) or value <= 0):
            raise ValueError(f"{key} must be positive or null")
    for key in ("learning_rate", "grad_clip"):
        if not math.isfinite(float(training[key])) or float(training[key]) <= 0:
            raise ValueError(f"Invalid {key}")
    if num_threads < 1 or (stop_after is not None and stop_after < 1):
        raise ValueError("Thread and invocation update limits must be positive")
    if int(evaluation["batch_size"]) < 1 or int(evaluation["num_samples"]) < 1:
        raise ValueError("Evaluation batch size and sample count must be positive")
    diffusion_steps = int(settings["model"].get("diffusion_steps", 50))
    steps = evaluation.get("sampling_steps")
    if steps is not None and not 1 <= int(steps) <= diffusion_steps:
        raise ValueError("Evaluation sampling_steps must be within the diffusion chain")
    final_steps = evaluation.get("final_sampling_steps")
    if final_steps is not None and not 1 <= int(final_steps) <= diffusion_steps:
        raise ValueError("Evaluation final_sampling_steps must be within the diffusion chain")
    scale = settings["model"].get("acceleration_scale_mps2", 2.0)
    if scale != "auto" and (not isinstance(scale, (int, float)) or not math.isfinite(float(scale)) or scale <= 0):
        raise ValueError("acceleration_scale_mps2 must be a positive number or 'auto'")
    per_axis = settings["model"].get("acceleration_scale_xy_mps2")
    if settings["model"].get("per_axis_acceleration_scale", False):
        if per_axis != "auto" and not (isinstance(per_axis, (list, tuple)) and len(per_axis) == 2 and all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and v > 0
                for v in per_axis)):
            raise ValueError("acceleration_scale_xy_mps2 must be 'auto' or two positive numbers [x, y]")
    elif per_axis is not None:
        raise ValueError("acceleration_scale_xy_mps2 requires per_axis_acceleration_scale: true")
    decay = training.get("ema_decay")
    if decay is not None and (isinstance(decay, bool) or not isinstance(decay, (int, float)) or not 0 < decay < 1):
        raise ValueError("ema_decay must be null or in (0, 1)")
    every = training.get("validate_every_epochs")
    if every is not None and (isinstance(every, bool) or not isinstance(every, int) or every < 1):
        raise ValueError("validate_every_epochs must be a positive integer or null")
    if evaluation.get("sampler", "ddim") not in ("ddim", "ddpm"):
        raise ValueError("Unknown validation sampler")
    if evaluation.get("sampler") == "ddpm" and steps not in (None, diffusion_steps):
        raise ValueError("DDPM validation requires the full diffusion chain")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--profile", default="pilot")
    parser.add_argument("--run-name")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", help="Explicit checkpoint_last.pt in the same run directory")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--max-updates", type=int)
    parser.add_argument("--max-minutes", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--data-dir")
    parser.add_argument("--subset", help="Pickle-Subset im Datenordner, z. B. uni oder bi2009")
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--stop-after-updates", type=int, help="Invocation only; preserves the planned schedule")
    args = parser.parse_args()
    settings = load_settings(args.config, args.profile or None)
    training = settings["training"]
    for key in ("seed", "epochs", "max_updates", "max_minutes", "batch_size"):
        if getattr(args, key) is not None:
            training[key] = getattr(args, key)
    if args.data_dir:
        settings["data"]["directory"] = args.data_dir
    if args.subset:
        settings["data"]["subset"] = args.subset
    _validate_settings(settings, args.num_threads, args.stop_after_updates)
    torch.set_num_threads(args.num_threads)
    seed = int(training["seed"])
    run_name = args.run_name or f"{settings['profile']}_seed{seed}"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_name):
        raise ValueError("run-name must be a single safe directory name")
    run_dir = project_path(settings["output_root"]) / run_name
    resumed = None
    device = resolve_device(args.device)
    if args.resume:
        if project_path(args.resume).resolve() != (run_dir / "checkpoint_last.pt").resolve():
            raise ValueError("Resume requires this run's checkpoint_last.pt; choose the original run-name")
        model, resumed = load_checkpoint(args.resume, device)
        if resume_contract(settings) != resume_contract(resumed["settings"]):
            raise ValueError("Resume settings differ; start a new named experiment")
        if resumed.get("runtime") != {"device": str(device), "num_threads": args.num_threads}:
            raise ValueError("Resume requires the same device and thread count")
    elif run_dir.exists():
        raise FileExistsError(f"Run already exists: {run_dir}; choose a new name or explicit --resume")
    set_seed(seed)
    data_settings = DataSettings.from_dict(settings["data"])
    cfg = loader_config(data_settings)
    train_dataset = build_split(data_settings, "train", cfg)
    normalization = train_normalization(cfg)
    val_dataset = build_split(data_settings, "val", cfg)
    if not len(train_dataset) or not len(val_dataset):
        raise ValueError("Training and validation splits must be nonempty")
    descriptions = {"train": describe_split(train_dataset), "val": describe_split(val_dataset)}
    if set(descriptions["train"]["recordings"]) & set(descriptions["val"]["recordings"]):
        raise ValueError("Training and validation recordings overlap")
    train_indices = subset_indices(len(train_dataset), training.get("max_train_scenes"), seed)
    train_indices = list(range(len(train_dataset))) if train_indices is None else train_indices
    val_indices = subset_indices(len(val_dataset), training.get("max_val_scenes"), seed + 1)
    val_loader = make_loader(val_dataset, settings["evaluation"]["batch_size"], False, indices=val_indices)
    batches_per_epoch = math.ceil(len(train_indices) / int(training["batch_size"]))
    planned = int(training["epochs"]) * batches_per_epoch
    if training.get("max_updates") is not None:
        planned = min(planned, int(training["max_updates"]))
    hashes = source_hashes()
    data_hashes = {
        split: file_sha256(data_settings.path / "original" / data_settings.subset / f"{data_settings.subset}_{split}.pkl")
        for split in ("train", "val")
    }
    model_config = dict(settings["model"])
    if "dt" in model_config and float(model_config["dt"]) != data_settings.dt:
        raise ValueError("Model and data dt differ")
    model_config["dt"] = data_settings.dt
    if resumed:
        if resumed["source_hashes"] != hashes or resumed["data_hashes"] != data_hashes:
            raise ValueError("Source/data changed since checkpoint; resume refused")
        if resumed["normalization"] != normalization or resumed["planned_updates"] != planned:
            raise ValueError("Normalization or planned schedule changed since checkpoint")
        scale_info = resumed.get("acceleration_scale_info")
    else:
        per_axis_auto = (bool(model_config.get("per_axis_acceleration_scale"))
                         and model_config.get("acceleration_scale_xy_mps2") == "auto")
        if model_config.get("acceleration_scale_mps2") == "auto" or per_axis_auto:
            scale_info = estimate_acceleration_scale(
                make_loader(train_dataset, 1, False, indices=train_indices), model_config, normalization)
            if model_config.get("acceleration_scale_mps2") == "auto":
                model_config["acceleration_scale_mps2"] = scale_info["scale_mps2"]
            if per_axis_auto:
                model_config["acceleration_scale_xy_mps2"] = scale_info["rms_per_component_mps2"]
        else:
            scale_info = {"scale_mps2": float(model_config.get("acceleration_scale_mps2", 2.0)),
                          "source": "fixed in the configuration"}
        if model_config.get("acceleration_scale_xy_mps2") is not None:
            model_config["acceleration_scale_xy_mps2"] = tuple(float(v) for v in model_config["acceleration_scale_xy_mps2"])
            scale_info = {**scale_info, "per_axis_mps2": list(model_config["acceleration_scale_xy_mps2"])}
        model = SPDiff(SPDiffConfig(**model_config), normalization).to(device)
    # Optional exponential moving average of the weights: it is validated, selected
    # and stored under "model" in checkpoint_best.pt, so every loader uses it
    # unchanged; checkpoint_last.pt keeps the raw weights plus "ema_model".
    ema_decay = training.get("ema_decay")
    ema = None
    if ema_decay is not None:
        ema = copy.deepcopy(model).eval()
        ema.requires_grad_(False)
        if resumed:
            if "ema_model" not in resumed:
                raise ValueError("Resume checkpoint has no EMA weights")
            ema.load_state_dict(resumed["ema_model"], strict=True)
    validate_every_epochs = int(training.get("validate_every_epochs") or 1)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(training["learning_rate"]), weight_decay=float(training["weight_decay"]),
    )
    update = epoch = next_batch = 0
    best_score, best_update = math.inf, None
    history, elapsed_before = [], 0.0
    if resumed:
        optimizer.load_state_dict(resumed["optimizer"])
        update, epoch, next_batch = (int(resumed[key]) for key in ("update", "epoch", "next_batch"))
        best_score, best_update = resumed["best_score"], resumed["best_update"]
        history, elapsed_before = list(resumed["history"]), float(resumed["elapsed_seconds"])
        restore_rng(resumed)
    else:
        fresh_directory(run_dir)
    run_label = {"smoke": "SMOKE-TEST (not a performance result)", "pilot": "PILOT (not converged)"}.get(
        settings["profile"], "regular training run",
    )
    started, invocation_updates = time.monotonic(), 0
    log = (run_dir / "train.log").open("a" if resumed else "x", encoding="utf-8", buffering=1)

    def emit(message):
        print(message, flush=True)
        log.write(message + "\n")

    def elapsed():
        return elapsed_before + time.monotonic() - started

    def payload():
        state = {
            "settings": settings, "seed": seed, "optimizer": optimizer.state_dict(),
            "update": update, "epoch": epoch, "next_batch": next_batch,
            "planned_updates": planned, "best_score": best_score, "best_update": best_update,
            "selection_metric": "JADE_avg", "history": history,
            "elapsed_seconds": elapsed(), "run_label": run_label,
            "torch_rng_state": torch.get_rng_state(), "numpy_rng_state": np.random.get_state(),
            "python_rng_state": random.getstate(),
            "cuda_rng_states": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "source_hashes": hashes, "data_hashes": data_hashes,
            "acceleration_scale_info": scale_info,
            "runtime": {"device": str(device), "num_threads": args.num_threads},
        }
        if ema is not None:
            state.update(ema_decay=float(ema_decay), ema_model=ema.state_dict())
        return state

    # Wall time per update excluding validation, to size the cluster budget.
    mark = {"time": time.monotonic(), "update": update, "paused": 0.0}

    def validate():
        nonlocal best_score, best_update
        began = time.monotonic()
        selected = model if ema is None else ema
        result = evaluate_loader(selected, val_loader, device, data_settings.future_frames, data_settings.dt, settings["evaluation"])
        score = float(result["JADE_avg"][-1])
        if not math.isfinite(score):
            raise FloatingPointError("Validation score is not finite")
        spread = float(result["sample_spread_per_step_m"][-1])
        history.append({"kind": "val", "update": update, "epoch": epoch, "elapsed_s": elapsed(),
                        "val_JADE_avg": result["JADE_avg"], "val_JFDE_avg": result["JFDE_avg"],
                        "val_sample_spread_m": result["sample_spread_per_step_m"],
                        "num_target_slots": result["num_target_slots"], "num_target_scenes": result["num_target_scenes"]})
        improved = score < best_score
        if improved:
            best_score, best_update = score, update
            if ema is None:
                save_checkpoint(run_dir / "checkpoint_best.pt", model, **payload())
            else:
                state = {key: value for key, value in payload().items() if key != "ema_model"}
                save_checkpoint(run_dir / "checkpoint_best.pt", ema, **state, weights="ema")
        save_checkpoint(run_dir / "checkpoint_last.pt", model, **payload())
        write_json(run_dir / "history.json", history)
        emit(f"[val] update={update} JADE_avg={score:.6f} JFDE_avg={result['JFDE_avg'][-1]:.6f} "
             f"sample_spread={spread:.4f}m validation_seconds={time.monotonic() - began:.0f}" + (" * best" if improved else ""))
        model.train()
        mark["paused"] += time.monotonic() - began

    emit(f"SPDiff causal adaptation | {run_label} | seed={seed} device={device}")
    emit(f"Parameters={sum(p.numel() for p in model.parameters())}; planned updates={planned}; start={update}")
    if scale_info:
        emit(f"Acceleration scale {scale_info['scale_mps2']} m/s^2 ({scale_info['source']})")
        if "per_axis_mps2" in scale_info:
            emit(f"Per-axis acceleration scales [x, y] = {scale_info['per_axis_mps2']} m/s^2")
    if ema is not None:
        emit(f"EMA of the weights, decay {ema_decay}: validated and stored in checkpoint_best.pt")
    if validate_every_epochs != 1:
        emit(f"Validation every {validate_every_epochs} epochs and at the end")
    if not resumed:
        save_checkpoint(run_dir / "checkpoint_last.pt", model, **payload())
    stop_reason = "planned training completed"
    model.train()
    try:
        while update < planned and epoch < int(training["epochs"]):
            order = epoch_indices(train_indices, seed, epoch)
            remaining = order[next_batch * int(training["batch_size"]):]
            loader = make_loader(train_dataset, training["batch_size"], False, indices=remaining)
            epoch_start_update, interrupted = update, False
            for batch in loader:
                horizon = curriculum_horizon(training["curriculum"], update / planned, data_settings.future_frames)
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate_at(training, update / planned)
                inputs, targets = batch.inputs.to(device), batch.targets.to(device)
                result = model.training_loss(
                    inputs.past_position, inputs.past_valid, inputs.agent_mask,
                    targets.future_position, targets.future_valid & targets.prediction_mask[..., None],
                    horizon=horizon,
                )
                did_update = int(result["num_valid"]) > 0
                if did_update:
                    loss = result["loss"]
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite training loss")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(training["grad_clip"]), error_if_nonfinite=True)
                    optimizer.step()
                    if ema is not None:
                        with torch.no_grad():
                            for average, parameter in zip(ema.parameters(), model.parameters()):
                                average.lerp_(parameter, 1.0 - float(ema_decay))
                    update += 1
                    invocation_updates += 1
                    if update == 1 or update % 20 == 0:
                        now = time.monotonic()
                        seconds = (now - mark["time"] - mark["paused"]) / max(update - mark["update"], 1)
                        mark.update(time=now, update=update, paused=0.0)
                        entry = {"kind": "train", "update": update, "epoch": epoch, "horizon": horizon,
                                 "learning_rate": optimizer.param_groups[0]["lr"], "grad_norm": float(norm),
                                 "seconds_per_update": seconds}
                        entry.update({key: float(result[key].detach()) for key in ("loss", "denoise_loss", "rollout_loss")})
                        history.append(entry)
                        emit(f"update={update} epoch={epoch} horizon={horizon} loss={entry['loss']:.6f} denoise={entry['denoise_loss']:.6f} rollout={entry['rollout_loss']:.6f} s/update={seconds:.2f}")
                next_batch += 1
                epoch_finished = next_batch == batches_per_epoch
                if epoch_finished:
                    epoch, next_batch = epoch + 1, 0
                interval = training.get("validate_every_updates")
                due = epoch_finished and (epoch % validate_every_epochs == 0 or epoch >= int(training["epochs"]))
                if due or (did_update and interval and update % int(interval) == 0):
                    validate()
                timeout = training.get("max_minutes")
                if update >= planned:
                    interrupted = True
                elif args.stop_after_updates and invocation_updates >= args.stop_after_updates:
                    interrupted, stop_reason = True, "invocation update limit (resumable)"
                elif timeout is not None and time.monotonic() - started >= float(timeout) * 60:
                    interrupted, stop_reason = True, "invocation time limit (resumable)"
                if interrupted:
                    break
            if interrupted:
                break
            if update == epoch_start_update:
                raise ValueError("Epoch has no supervised updates")
        if not history or history[-1].get("kind") != "val" or history[-1]["update"] != update:
            validate()
    except KeyboardInterrupt:
        emit("Interrupted; resume from the previous durable validation checkpoint. Unsaved updates will repeat.")
        raise
    finally:
        log.close()
    manifest = {
        "created": now_iso(), "model_id": MODEL_ID, "run_label": run_label,
        "run_dir": str(run_dir), "stop_reason": stop_reason, "updates_done": update,
        "planned_updates": planned, "best_update": best_update, "best_val_JADE_avg": best_score,
        "selection_metric": "JADE_avg", "selection": "validation only, expected scene error of fixed-seed free samples",
        "best_checkpoint_weights": "raw" if ema is None else f"ema (decay {ema_decay})",
        "validate_every_epochs": validate_every_epochs,
        "validation_seed_rule": "evaluation.seed + dataset_index, sampled per scene after removing batch padding",
        "elapsed_seconds": elapsed(), "settings": settings, "normalization": normalization,
        "acceleration_scale_info": scale_info, "model_config": model.config.to_dict(),
        "data": descriptions, "source_hashes": hashes, "data_hashes": data_hashes,
        "train_scene_subset": len(train_indices), "val_scene_subset": len(val_loader.dataset),
        "num_parameters": sum(p.numel() for p in model.parameters()),
        "seed": seed, "device": str(device), "torch": torch.__version__,
        "num_threads": args.num_threads, "python": platform.python_version(),
        "limitations": [
            "Paper-inspired causal adaptation; not an unchanged reproduction of SPDiff.",
            "Training budget and model assumptions differ from existing MoFlow/GRU runs; report them in comparisons.",
            "No performance conclusion from smoke/pilot training or a single seed.",
        ],
    }
    write_json(run_dir / "run_manifest.json", manifest)
    print(f"Finished: {stop_reason}; {update}/{planned} updates; best val JADE_avg={best_score:.6f}; {run_dir}")


if __name__ == "__main__":
    main()
