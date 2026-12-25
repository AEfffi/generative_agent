"""Export aligned three-model trajectory and optional neighbour-effect GIFs.

Uses explicit checkpoints and one shared scene. No model training, checkpoint
selection or oracle sample selection occurs here. Defaults to validation.
"""
from __future__ import annotations

import argparse
import copy
import glob
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from simple_social_step.common import now_iso, project_path, resolve_device, write_json
from simple_social_step.data import _WithRecording, build_split, collate_scenes, train_normalization
from spdiff_baseline.common import load_checkpoint
from spdiff_baseline.compare import (
    causal_moflow_batch, checkpoint_info, load_gru_checkpoint, load_moflow_runtime,
    predict_moflow, validate_moflow_config, validate_pair,
)
from spdiff_baseline.evaluate import (
    compare_normalization, fingerprint_scene, sampling_options, validate_data_hashes,
)


def checkpoint_path(value: str) -> Path:
    """Resolve an explicitly supplied path/glob, never silently choose a run."""
    matches = [Path(path) for path in glob.glob(str(project_path(value))) if Path(path).is_file()]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one checkpoint for {value!r}; found {len(matches)}")
    return matches[0].resolve()


def select_scene(dataset, dt, scene_index=None, target_agent_id=None):
    if scene_index is not None:
        if not 0 <= scene_index < len(dataset):
            raise ValueError("scene-index is outside the selected split")
        if target_agent_id is None:
            raise ValueError("Explicit --scene-index also requires --target-agent-id")
        scene = dataset.scenes[scene_index]
        ids = np.asarray(scene["agent_ids"])
        hits = np.flatnonzero(ids == target_agent_id)
        if len(hits) != 1 or not bool(scene["context_mask"][int(hits[0])]):
            raise ValueError(f"Target ID {target_agent_id} is not present at the anchor")
        return int(scene_index), int(hits[0]), "explicit scene and target ID; no outcome-based search"
    if target_agent_id is not None:
        raise ValueError("--target-agent-id requires --scene-index")
    # The legacy encounter selector also inspects real future trajectories.
    # For this new comparison selection must use observations alone.
    best = None
    for index, scene in enumerate(dataset.scenes):
        past = np.asarray(scene["past_traj_original_scale"])[..., :2]
        valid = np.asarray(scene["past_valid_mask"], dtype=bool)
        context = np.asarray(scene["context_mask"], dtype=bool)
        ids = np.asarray(scene["agent_ids"])
        if past.shape[1] < 2:
            continue
        known = context & valid[:, -1] & valid[:, -2]
        clean = np.where(valid[..., None] & context[:, None, None], past, 0.0)
        position = clean[:, -1]
        velocity = (position - clean[:, -2]) / dt
        relative = position[None] - position[:, None]
        relative_v = velocity[None] - velocity[:, None]
        distance = np.linalg.norm(relative, axis=-1)
        approach = (relative * relative_v).sum(-1)
        ttc = -approach / np.maximum((relative_v**2).sum(-1), 1e-8)
        closest = np.linalg.norm(relative + ttc[..., None] * relative_v, axis=-1)
        speed = np.linalg.norm(velocity, axis=-1)
        cosine = (velocity @ velocity.T) / np.maximum(speed[:, None] * speed[None], 1e-8)
        nonself = ~np.eye(len(ids), dtype=bool)
        encounter = (known[:, None] & known[None] & nonself & (approach < 0)
                     & (ttc > 0) & (ttc <= 4.8) & (closest <= 0.6) & (cosine < -0.3))
        nearby = context[:, None] & context[None] & nonself & (distance <= 3.0)
        for target in np.flatnonzero(known):
            score = (int(encounter[target].sum()), int(nearby[target].sum()),
                     -index, -int(ids[target]))
            if best is None or score > best[0]:
                best = score, index, int(target)
    if best is None:
        raise ValueError("No scene has a target with two valid observations; provide an explicit scene/ID")
    return best[1], best[2], (
        "observations only: most projected opposing encounters within 4.8 s and 0.6 m, "
        "then neighbours within 3 m; future coordinates and target membership never inspected"
    )


def sender_slots(scene, limit=4, sender_ids=None):
    """Identical measured edges in all models; use only anchor geometry/IDs."""
    ids, target = np.asarray(scene["agent_ids"]), int(scene["target_index"])
    if sender_ids is not None:
        if len(sender_ids) != len(set(sender_ids)):
            raise ValueError("Sender IDs must be unique")
        output = []
        for agent_id in sender_ids:
            hits = np.flatnonzero(ids == agent_id)
            if len(hits) != 1 or int(hits[0]) == target:
                raise ValueError(f"Invalid sender ID {agent_id}; sender must be present and distinct from target")
            output.append(int(hits[0]))
        return output
    if limit < 1:
        raise ValueError("max-senders must be positive")
    anchor = scene["past"][:, -1]
    distance = np.linalg.norm(anchor - anchor[target], axis=-1)
    order = np.lexsort((ids, distance))
    return [int(index) for index in order if index != target][:limit]


@torch.no_grad()
def moflow_direct_effects(runtime, raw, predicted, *, target, senders, mode, seed):
    from saliency.predict import _predict_relative

    causal = causal_moflow_batch(raw, runtime.device)
    anchor = causal["past_traj_original_scale"][:, :, -1, :2]
    relative = predicted - anchor[:, None, :, None]
    horizon, agents = predicted.shape[3], predicted.shape[2]
    vectors = np.full((horizon, agents, 2), np.nan)
    measured = np.zeros((horizon, agents), dtype=bool)
    baseline = relative[0, mode, target]
    devices = list(range(torch.cuda.device_count())) if runtime.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        for sender in senders:
            for step in range(horizon):
                edge = torch.ones((1, horizon, agents, agents), dtype=torch.bool, device=runtime.device)
                edge[0, step, target, sender] = False
                modified = {**causal, "social_edge_mask": edge}
                alternative = _predict_relative(
                    runtime, modified, modified["past_traj_original_scale"], seed,
                )[0, mode, target]
                base_previous = torch.zeros_like(baseline[step]) if step == 0 else baseline[step - 1]
                alt_previous = torch.zeros_like(alternative[step]) if step == 0 else alternative[step - 1]
                vector = (alternative[step] - alt_previous) - (baseline[step] - base_previous)
                vectors[step, sender] = vector.cpu().numpy()
                measured[step, sender] = True
    return {"effect_m": np.linalg.norm(vectors, axis=-1), "effect_vector_m": vectors,
            "measured_mask": measured, "effect_sign": "gated minus ungated next target movement",
            "scope": "sender->target recurrent decoder edge off in one physical step; fixed scene plan and noise"}


@torch.no_grad()
def predict_scene(args, device):
    spdiff_path, gru_path, moflow_path = [checkpoint_path(value) for value in
                                        (args.spdiff_checkpoint, args.gru_checkpoint, args.moflow_checkpoint)]
    spdiff, spdiff_payload = load_checkpoint(spdiff_path, device)
    gru, gru_payload, gru_label = load_gru_checkpoint(gru_path, device)
    settings = validate_pair(spdiff_payload, gru_payload, args.data_dir)
    runtime = load_moflow_runtime(moflow_path, args.moflow_kind, settings, device)
    validate_moflow_config(runtime.cfg, settings, args.num_samples)
    live = train_normalization(runtime.cfg)
    for name, payload in (("spdiff", spdiff_payload), ("gru", gru_payload)):
        compare_normalization(payload["normalization"], live, name)
    hashes = {name: validate_data_hashes(payload, settings, args.split)
              for name, payload in (("spdiff", spdiff_payload), ("gru", gru_payload))}
    cfg = copy.deepcopy(runtime.cfg)
    for name in ("fut_traj_min", "fut_traj_max"):
        cfg[name] = torch.as_tensor(cfg[name]).cpu().tolist()
    dataset = build_split(settings, args.split, cfg)
    index, target, selection_rule = select_scene(
        dataset, settings.dt, args.scene_index, args.target_agent_id,
    )
    from data.dataloader_juelich import seq_collate_juelich

    item = _WithRecording(dataset)[index]
    batch, raw = collate_scenes([item]), seq_collate_juelich([item])
    inputs = batch.inputs.to(device)
    options = sampling_options(spdiff_payload, num_samples=args.num_samples,
                               sampling_steps=args.sampling_steps, sampler=args.sampler,
                               seed=args.seed + index)
    if not 0 <= args.fixed_index < args.num_samples:
        raise ValueError("fixed-index is outside the generated scene samples")
    if args.influence and (options["sampler"] != "ddim" or args.moflow_kind != "student"):
        raise ValueError("Neighbour effects currently require SPDiff DDIM and a MoFlow student; omit --influence for other samplers")
    predicted = {
        "moflow": predict_moflow(runtime, args.moflow_kind, raw, args.seed + index),
        "gru": gru.rollout(inputs.past_position, inputs.past_valid, inputs.agent_mask,
                           horizon=settings.future_frames).positions[:, None],
        "spdiff": spdiff.sample(inputs.past_position, inputs.past_valid, inputs.agent_mask,
                                horizon=settings.future_frames, **options),
    }
    scene = {
        "past": batch.inputs.past_position[0].numpy(),
        "past_valid": batch.inputs.past_valid[0].numpy(),
        "future": batch.targets.future_position[0].numpy(),
        "future_valid": batch.targets.future_valid[0].numpy(),
        "target_mask": batch.targets.target_mask[0].numpy(),
        "agent_ids": batch.meta.agent_ids[0].numpy(),
        "target_index": target, "dt": settings.dt,
    }
    digest = hashlib.sha256()
    fingerprint_scene(digest, batch)
    run_labels = {
        "spdiff": str(spdiff_payload.get("run_label", spdiff_payload["settings"].get("profile", "unknown"))),
        "gru": str(gru_payload.get("run_label", gru_label)),
        "moflow": f"MoFlow {args.moflow_kind}, explicit checkpoint",
    }
    metadata = {
        "created": now_iso(), "scene_index": index, "scene_id": batch.meta.scene_id[0],
        "recording_name": batch.meta.recording_name[0], "start_frame": batch.meta.start_frame[0],
        "split": args.split, "seed": args.seed, "scene_seed": args.seed + index,
        "fixed_index": args.fixed_index, "selection_rule": selection_rule,
        "target_agent_id": int(scene["agent_ids"][target]), "run_labels": run_labels,
        "checkpoint_paths": {"spdiff": str(spdiff_path), "gru": str(gru_path), "moflow": str(moflow_path)},
        "checkpoint_info": {
            "spdiff": checkpoint_info(spdiff_path, spdiff_payload, spdiff),
            "gru": checkpoint_info(gru_path, gru_payload, gru),
            "moflow": {"kind": args.moflow_kind, "run_config": str(runtime.model_config)},
        },
        "sampling": options, "verified_data_hashes": hashes,
        "cohort_and_data_sha256": digest.hexdigest(),
        "preview": args.preview or any(word in run_labels["spdiff"].lower() for word in ("smoke", "pilot")),
        "limitations": [
            "One scene/person illustrates behaviour; it is not a full-split model ranking.",
            "A fixed sample number is not a matched semantic mode across model architectures.",
            "Differences in encoders, losses and training budgets remain model-level confounders.",
        ],
    }
    if args.influence:
        from .influence import gru_direct_effects, spdiff_direct_effects

        senders = sender_slots(scene, args.max_senders, args.sender_agent_ids)
        common = {"horizon": settings.future_frames, "target_index": target, "sender_indices": senders}
        spdiff_effects = spdiff_direct_effects(
            spdiff, inputs.past_position, inputs.past_valid, inputs.agent_mask, **common,
            seed=options["seed"], num_samples=args.num_samples, fixed_index=args.fixed_index,
            sampling_steps=options["sampling_steps"], sampler=options["sampler"],
        )
        gru_effects = gru_direct_effects(gru, inputs.past_position, inputs.past_valid,
                                        inputs.agent_mask, **common)
        metadata["influence"] = {
            "moflow": moflow_direct_effects(runtime, raw, predicted["moflow"], target=target,
                                             senders=senders, mode=args.fixed_index, seed=args.seed + index),
            "gru": gru_effects, "spdiff": spdiff_effects,
        }
        metadata["measured_sender_ids"] = [int(scene["agent_ids"][slot]) for slot in senders]
        metadata["influence_selection_rule"] = "explicit sender IDs" if args.sender_agent_ids else (
            f"{len(senders)} nearest agents at the observed anchor, identical sender IDs in all models"
        )
        metadata["limitations"].append(
            "Only the recorded sender subset was measured. Effects remove model-specific message paths; they do not establish human causality."
        )
        # Refuse an influence picture whose selected trajectory is not the
        # actual fixed scene sample plotted next to the other models.
        for name, effect in (("spdiff", spdiff_effects), ("gru", gru_effects)):
            baseline = effect.get("baseline_positions")
            if baseline is not None:
                expected = predicted[name][0, args.fixed_index if name == "spdiff" else 0].cpu().numpy()
                np.testing.assert_allclose(np.asarray(baseline), expected, atol=3e-5, rtol=3e-5)
    return scene, {name: value[0].cpu().numpy() for name, value in predicted.items()}, metadata


def save_bundle(output, scene, predictions, metadata):
    from .render import _jsonable

    arrays = {f"scene_{name}": np.asarray(value) for name, value in scene.items()}
    arrays.update({f"pred_{name}": value for name, value in predictions.items()})
    for name, influence in metadata.get("influence", {}).items():
        for key in ("effect_m", "measured_mask", "effect_vector_m"):
            if key in influence:
                arrays[f"influence_{name}_{key}"] = np.asarray(influence[key])
    np.savez_compressed(output / "predictions.npz", **arrays)
    checksum = hashlib.sha256((output / "predictions.npz").read_bytes()).hexdigest()
    write_json(output / "comparison_manifest.json", _jsonable({**metadata, "predictions_file_sha256": checksum}))


def load_bundle(path):
    path = project_path(path)
    metadata = json.loads(path.with_name("comparison_manifest.json").read_text(encoding="utf-8"))
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    if metadata.get("predictions_file_sha256", checksum) != checksum:
        raise ValueError("Prediction bundle checksum does not match its scene manifest")
    with np.load(path, allow_pickle=False) as data:
        scene = {name.removeprefix("scene_"): data[name] for name in data.files if name.startswith("scene_")}
        scene["target_index"], scene["dt"] = int(scene["target_index"]), float(scene["dt"])
        predicted = {name.removeprefix("pred_"): data[name] for name in data.files if name.startswith("pred_")}
    return scene, predicted, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spdiff-checkpoint")
    parser.add_argument("--gru-checkpoint")
    parser.add_argument("--moflow-checkpoint")
    parser.add_argument("--moflow-kind", choices=("student", "teacher"), default="student")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--scene-index", type=int)
    parser.add_argument("--target-agent-id", type=int)
    parser.add_argument("--data-dir")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--fixed-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sampling-steps", type=int)
    parser.add_argument("--sampler", choices=("ddim", "ddpm"))
    parser.add_argument("--influence", action="store_true", help="Measure the same directed sender subset for each physical step (more compute)")
    parser.add_argument("--detail", action="store_true", help="Additional zoomed neighbour-effect GIF with labelled senders, values and effect direction")
    parser.add_argument("--preview", action="store_true", help="Mark intermediate checkpoints as a technical preview")
    parser.add_argument("--max-senders", type=int, default=4)
    parser.add_argument("--sender-agent-ids", type=int, nargs="+")
    parser.add_argument("--render-bundle", help="Render saved predictions.npz without loading models")
    parser.add_argument("--duration-ms", type=int, default=700)
    parser.add_argument("--dpi", type=int, default=100)
    parser.add_argument("--view-bounds", type=float, nargs=4, metavar=("XMIN", "XMAX", "YMIN", "YMAX"))
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    if args.num_threads < 1 or args.num_samples < 1 or args.duration_ms < 10 or args.duration_ms % 10 or args.dpi < 40:
        parser.error("Threads/samples must be positive; frame duration a positive multiple of 10 ms; dpi >=40")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = project_path(args.output_dir or f"outputs/model_comparison/{args.split}_{stamp}")
    if output.exists():
        raise FileExistsError(f"Comparison directory already exists: {output}")
    torch.set_num_threads(args.num_threads)
    if args.render_bundle:
        scene, predicted, metadata = load_bundle(args.render_bundle)
    else:
        if not all((args.spdiff_checkpoint, args.gru_checkpoint, args.moflow_checkpoint)):
            parser.error("Provide all three checkpoints, or --render-bundle")
        scene, predicted, metadata = predict_scene(args, resolve_device(args.device))
    if args.view_bounds is not None:
        metadata["view_bounds"] = args.view_bounds
    if args.preview:
        metadata["preview"] = True
    if args.detail and not metadata.get("influence"):
        raise ValueError("--detail requires --influence or a bundle containing measured effects")
    from .render import render_comparison

    artifacts = render_comparison(scene, predicted, metadata, output,
                                  duration_ms=args.duration_ms, dpi=args.dpi)
    if args.detail:
        from .detail import render_influence_details

        artifacts["detail"] = render_influence_details(
            scene, predicted, metadata, output / "nachbareffekte_detail",
            duration_ms=args.duration_ms, dpi=args.dpi,
        )
    save_bundle(output, scene, predicted, metadata)
    write_json(output / "artifacts.json", artifacts)
    print(f"Written: {output}")


if __name__ == "__main__":
    main()
