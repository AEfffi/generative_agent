"""Evaluate causal SPDiff samples with the shared Juelich cohort and metrics."""
from __future__ import annotations

import argparse
import hashlib
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from simple_social_step.data import (
    DataSettings, _WithRecording, build_split, collate_scenes, loader_config,
    train_normalization,
)
from simple_social_step.metrics import MetricAccumulator

from .common import load_checkpoint, now_iso, project_path, resolve_device, write_json


def validate_options(num_samples, fixed_index, batch_size, max_scenes=None):
    if num_samples < 1 or not 0 <= fixed_index < num_samples:
        raise ValueError("num_samples must be positive and fixed_index must index a sample")
    if batch_size < 1 or (max_scenes is not None and max_scenes < 1):
        raise ValueError("batch_size and max_scenes must be positive")


def compare_normalization(expected, actual, label="checkpoint"):
    for key in ("position_min", "position_max", "velocity_min", "velocity_max"):
        a, b = np.asarray(expected[key]), np.asarray(actual[key])
        if a.shape != b.shape or not np.allclose(a, b, rtol=1e-6, atol=1e-7):
            raise ValueError(f"Training normalization differs for {label}: {key}")


def validate_data_hashes(payload, settings, split):
    """New checkpoints bind data bytes; legacy GRU checkpoints may lack hashes."""
    from .common import file_sha256

    observed = {}
    for name in ("train", split):
        path = settings.path / "original" / settings.subset / f"{settings.subset}_{name}.pkl"
        digest = file_sha256(path)
        expected = payload.get("data_hashes", {}).get(name)
        if expected is not None and digest != expected:
            raise ValueError(f"Data bytes differ from checkpoint: {name}")
        observed[name] = {"sha256": digest, "matched_checkpoint_hash": expected is not None}
    return observed


def scene_iterator(dataset, indices, batch_size):
    # Load in chunks, predict one unpadded scene at a time. Seeds and sampled
    # noise shapes therefore do not depend on loader batch size or neighbours
    # in the batch. The inference batch size is explicitly recorded as one.
    loader = DataLoader(_WithRecording(dataset, indices), batch_size=batch_size,
                        shuffle=False, collate_fn=list, num_workers=0)
    for items in loader:
        for item in items:
            yield item, collate_scenes([item])


def fingerprint_scene(digest, batch):
    for value in (batch.meta.dataset_index, batch.meta.recording_name,
                  batch.meta.scene_id, batch.meta.start_frame):
        digest.update(repr(value).encode())
    for value in (batch.meta.agent_ids, batch.inputs.past_position,
                  batch.inputs.past_valid, batch.inputs.agent_mask,
                  batch.targets.future_position, batch.targets.future_valid,
                  batch.targets.prediction_mask, batch.targets.target_mask):
        array = value.cpu().contiguous().numpy()
        digest.update(str((array.shape, str(array.dtype))).encode())
        digest.update(array.tobytes())


def sample_spread(predicted, target_mask):
    """Spread of K samples around their own mean, summed over target agents.

    Per prediction step: RMS distance of the samples to the sample mean (unbiased
    over K), returned as ([H] sums, number of target agents). Needs no future GT
    except the cohort mask; K=1 has no spread.
    """
    samples = predicted.shape[1]
    steps = predicted.shape[3]
    if samples < 2:
        return np.zeros(steps), int(target_mask.sum())
    centred = predicted - predicted.mean(dim=1, keepdim=True)
    spread = (centred.square().sum(-1).sum(1) / (samples - 1)).sqrt()  # [B,A,H]
    mask = target_mask.to(spread.device).bool()
    return (spread * mask[..., None]).sum(dim=(0, 1)).double().cpu().numpy(), int(mask.sum())


class SampleMetrics:
    """Keep sample selection independent of GT except explicit oracle columns."""
    def __init__(self, horizon, dt, fixed_index=0):
        self.fixed_index = fixed_index
        self.values = {name: MetricAccumulator(horizon, dt) for name in
                       ("fixed_index", "mean_trajectory", "all_samples")}
        self.spread_sum = np.zeros(horizon)
        self.spread_count = 0

    def add(self, predicted, targets):
        if predicted.ndim != 5 or predicted.shape[1] <= self.fixed_index:
            raise ValueError("Expected samples [B,K,A,H,2] with valid fixed_index")
        if not torch.isfinite(predicted).all():
            raise FloatingPointError("Non-finite trajectory predictions")
        total, count = sample_spread(predicted, targets.target_mask)
        self.spread_sum += total[:len(self.spread_sum)]
        self.spread_count += count
        samples = {
            "all_samples": predicted,
            "fixed_index": predicted[:, self.fixed_index:self.fixed_index + 1],
            "mean_trajectory": predicted.mean(dim=1, keepdim=True),
        }
        for name, prediction in samples.items():
            self.values[name].add(
                MetricAccumulator.distances(prediction, targets.future_position),
                targets.target_mask, targets.future_valid, targets.prediction_mask,
            )

    def summary(self, model_name):
        k = self.values["all_samples"].num_modes
        notes = {
            "fixed_index": f"K=1, fixed scene sample {self.fixed_index}, chosen without future GT",
            "mean_trajectory": f"K=1, pointwise mean of {k} samples; not a model sample",
            "all_samples": f"K={k}: *_min is BEST-OF-{k} ORACLE; *_avg is average sample error",
        }
        result = {name: value.summary(f"{model_name}_{name}", notes[name])
                  for name, value in self.values.items()}
        if not result["fixed_index"]["num_target_slots"]:
            raise ValueError("Evaluation contains no strict target agents")
        spread = self.spread_sum / max(self.spread_count, 1)
        error = np.asarray(result["mean_trajectory"]["per_step_error_m"])
        result["all_samples"]["sample_spread_per_step_m"] = spread.tolist()
        result["all_samples"]["spread_to_mean_error_ratio_per_step"] = (spread / np.maximum(error, 1e-9)).tolist()
        result["all_samples"]["spread_note"] = (
            "RMS distance of the K samples to their mean, target cohort. Ratio to the error of the "
            "mean trajectory: about 1 for a calibrated unbiased ensemble; clearly below 1 means "
            "under-dispersed samples or a biased mean.")
        return result


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def sampling_options(payload, *, num_samples=None, sampling_steps=None, sampler=None, seed=None):
    saved = payload.get("settings", {}).get("evaluation", {})
    method = sampler or saved.get("sampler", "ddim")
    if sampling_steps is None:
        # Training-time validation uses the cheap ``sampling_steps``; reports use the
        # longer ``final_sampling_steps`` because few DDIM steps shrink sample spread.
        sampling_steps = (payload.get("model_config", {}).get("diffusion_steps")
                          if method == "ddpm" else saved.get("final_sampling_steps", saved.get("sampling_steps", 10)))
    return {
        "num_samples": int(num_samples if num_samples is not None else saved.get("num_samples", 20)),
        "sampling_steps": sampling_steps,
        "sampler": method,
        "seed": int(seed if seed is not None else saved.get("seed", 42)),
    }


@torch.no_grad()
def evaluate_model(model, dataset, settings, *, device=torch.device("cpu"), num_samples=20,
                   sampling_steps=None, sampler="ddim", seed=42, fixed_index=0,
                   batch_size=4, max_scenes=None):
    validate_options(num_samples, fixed_index, batch_size, max_scenes)
    indices = list(range(min(len(dataset), max_scenes or len(dataset))))
    if not indices:
        raise ValueError("Empty evaluation split")
    accumulator = SampleMetrics(settings.future_frames, settings.dt, fixed_index)
    digest = hashlib.sha256()
    elapsed = 0.0
    model.eval()
    for _, batch in scene_iterator(dataset, indices, batch_size):
        fingerprint_scene(digest, batch)
        inputs = batch.inputs.to(device)
        synchronize(device)
        start = time.perf_counter()
        prediction = model.sample(
            inputs.past_position, inputs.past_valid, inputs.agent_mask,
            horizon=settings.future_frames, num_samples=num_samples,
            seed=seed + batch.meta.dataset_index[0], sampling_steps=sampling_steps,
            sampler=sampler,
        )
        synchronize(device)
        elapsed += time.perf_counter() - start
        expected = (1, num_samples, inputs.agent_mask.shape[1], settings.future_frames, 2)
        if tuple(prediction.shape) != expected:
            raise ValueError(f"Unexpected SPDiff output {tuple(prediction.shape)}, expected {expected}")
        accumulator.add(prediction.cpu(), batch.targets)
    steps = int(sampling_steps or model.config.diffusion_steps)
    return {
        "protocols": accumulator.summary("spdiff"),
        "cohort_and_data_sha256": digest.hexdigest(),
        "num_scenes": len(indices), "dataset_indices": indices,
        "subset_evaluation": len(indices) != len(dataset),
        "full_split_num_scenes": len(dataset),
        "sampling": {"num_samples": num_samples, "sampling_steps": steps, "sampler": sampler,
                     "seed": seed, "seed_rule": "seed + original dataset_index, one unpadded scene",
                     "fixed_index": fixed_index, "denoiser_calls_per_scene": settings.future_frames * steps,
                     "loader_batch_size": batch_size, "inference_scene_batch_size": 1},
        "timing": {"seconds": elapsed, "seconds_per_scene": elapsed / len(indices),
                   "note": "Inference only, includes device synchronization; no warm-up correction"},
    }


def markdown_report(report):
    groups = report["models"] if "models" in report else {"spdiff": {"protocols": report["protocols"]}}
    first = next(iter(next(iter(groups.values()))["protocols"].values()))
    horizon = first["horizons_s"][-1]
    labels = [str(report.get("run_label", ""))] + [str(group.get("run_label", "")) for group in groups.values()]
    provisional = any("smoke" in label.lower() or "pilot" in label.lower() for label in labels)
    title = f"# Model comparison: {report['split']}" + (" — SMOKE / PILOT, no final performance conclusion" if provisional else "")
    lines = [title, "",
             "Errors in metres. All rows use the same strict cohort. A fixed sample and a sample mean are GT-independent.", "",
             f"| Model | Protocol | ADE {horizon:g} s | FDE {horizon:g} s | JADE {horizon:g} s | JFDE {horizon:g} s |",
             "|---|---|---:|---:|---:|---:|"]
    oracle = []
    for model_name, group in groups.items():
        for name, values in group["protocols"].items():
            if name == "all_samples":
                cells = " | ".join(f"{values[key + '_min'][-1]:.4f}" for key in ("ADE", "FDE", "JADE", "JFDE"))
                oracle.append(f"| {model_name} | Best-of-{values['num_modes']} ORACLE | {cells} |")
                cells = " | ".join(f"{values[key + '_avg'][-1]:.4f}" for key in ("ADE", "FDE", "JADE", "JFDE"))
                lines.append(f"| {model_name} | Average sample error | {cells} |")
            else:
                cells = " | ".join(f"{values[key][-1]:.4f}" for key in ("ADE", "FDE", "JADE", "JFDE"))
                lines.append(f"| {model_name} | {name} | {cells} |")
    spreads = [(name, group["protocols"]["all_samples"]) for name, group in groups.items()
               if "sample_spread_per_step_m" in group["protocols"].get("all_samples", {})]
    if spreads:
        lines += ["", f"Sample spread at {horizon:g} s (RMS distance of the K samples to their mean) and its ratio to the "
                      "mean-trajectory error (about 1 = calibrated; well below 1 = under-dispersed or biased):", "",
                  "| Model | K | Spread [m] | Spread / mean-trajectory error |", "|---|---:|---:|---:|"]
        for name, values in spreads:
            lines.append(f"| {name} | {values['num_modes']} | {values['sample_spread_per_step_m'][-1]:.4f} | "
                         f"{values['spread_to_mean_error_ratio_per_step'][-1]:.2f} |")
    if oracle:
        lines += ["", "Oracle results: sample selection uses the observed future; do not rank these against deterministic K=1.", "",
                  f"| Model | Protocol | ADE {horizon:g} s | FDE {horizon:g} s | JADE {horizon:g} s | JFDE {horizon:g} s |", "|---|---|---:|---:|---:|---:|", *oracle]
    lines += ["", f"Evaluated {report['num_scenes']} scenes; subset evaluation: {report['subset_evaluation']}.",
              f"Strict cohort: {first['num_target_slots']} target slots in {first['num_target_scenes']} scenes.",
              "ADE/FDE are person-weighted; JADE/JFDE are scene-weighted. Full horizons, denominators, timing and provenance are in JSON.",
              "", *report.get("limitations", []), ""]
    return "\n".join(lines)


def write_outputs(output, report):
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "metrics.json", report)
    (output / "comparison.md").write_text(markdown_report(report), encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    groups = report["models"] if "models" in report else {"spdiff": {"protocols": report["protocols"]}}
    for name, group in groups.items():
        protocols = group["protocols"]
        key = "mean_trajectory" if "mean_trajectory" in protocols else next(iter(protocols))
        values = protocols[key]
        ax.plot(values["per_step_time_s"], values["per_step_error_m"], label=f"{name}: {key}")
    label = str(report.get("run_label", ""))
    if "models" in report:
        label = str(report["models"].get("spdiff", {}).get("run_label", label))
    ax.set(xlabel="Prediction time [s]", ylabel="Mean position error [m]",
           title=f"GT-independent paths, same strict cohort\nSPDiff: {label}" if label else "GT-independent paths, same strict cohort")
    ax.grid(alpha=.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "error_curves.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-dir")
    parser.add_argument("--subset", help="Pickle-Subset im Datenordner")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--sampling-steps", type=int)
    parser.add_argument("--sampler", choices=("ddim", "ddpm"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--fixed-index", type=int, default=0)
    parser.add_argument("--max-scenes", type=int)
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    if args.num_threads < 1:
        parser.error("--num-threads must be positive")
    torch.set_num_threads(args.num_threads)
    output = project_path(args.output_dir) if args.output_dir else project_path(args.checkpoint).parent / f"eval_{args.split}"
    if output.exists():
        raise FileExistsError(f"Evaluation output already exists: {output}")
    device = resolve_device(args.device)
    model, payload = load_checkpoint(args.checkpoint, device)
    values = dict(payload["settings"]["data"])
    if args.data_dir:
        values["directory"] = args.data_dir
    if args.subset:
        values["subset"] = args.subset
    settings = DataSettings.from_dict(values)
    cfg = loader_config(settings)
    build_split(settings, "train", cfg)
    compare_normalization(payload["normalization"], train_normalization(cfg), "SPDiff")
    hashes = validate_data_hashes(payload, settings, args.split)
    dataset = build_split(settings, args.split, cfg)
    options = sampling_options(payload, num_samples=args.num_samples, sampling_steps=args.sampling_steps,
                               sampler=args.sampler, seed=args.seed)
    report = evaluate_model(model, dataset, settings, device=device, fixed_index=args.fixed_index,
                            batch_size=args.batch_size, max_scenes=args.max_scenes, **options)
    report.update(created=now_iso(), split=args.split, checkpoint=str(project_path(args.checkpoint)),
                  checkpoint_update=payload.get("update"), data=values, data_hashes=hashes,
                  model_id=payload.get("model_id"),
                  run_label=payload.get("run_label", payload.get("settings", {}).get("profile", "unknown")),
                  selection_metric=payload.get("selection_metric"),
                  limitations=["SPDiff adaptation, not an unchanged reproduction of the published simulation benchmark.",
                               "Use validation for choices; test only after configuration and checkpoints are fixed."])
    write_outputs(output, report)
    print(f"Written: {output}")


if __name__ == "__main__":
    main()
