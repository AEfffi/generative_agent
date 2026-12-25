"""Command line: all-neighbour step influence on one person for MoFlow, Social-GRU and SPDiff.

    .venv/bin/python -m model_comparison.step_run \
      --spdiff-checkpoint outputs/spdiff_baseline/full_seed42/checkpoint_best.pt \
      --gru-checkpoint outputs/simple_social_step/full_pairgate_seed42/checkpoint_best.pt \
      --moflow-checkpoint 'outputs/bi2009_ar_hier_v2_12g_m8/imle_bi2009/*/models/checkpoint_best.pt' \
      --split test --scene-index 420 --target-agent-id 166 \
      --output-dir outputs/model_comparison/schritt_einfluss_test420_id166

``--render-npz <dir>/step_influence.npz`` redraws a stored result without any inference.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from simple_social_step.common import now_iso, project_path, resolve_device, write_json
from simple_social_step.data import (
    _WithRecording, build_split, collate_scenes, describe_split, loader_config, train_normalization,
)
from spdiff_baseline.common import load_checkpoint
from spdiff_baseline.compare import (
    load_gru_checkpoint, load_moflow_runtime, predict_moflow, validate_moflow_config, validate_pair,
)
from spdiff_baseline.evaluate import (
    compare_normalization, fingerprint_scene, sampling_options, validate_data_hashes,
)

from .run import checkpoint_path, select_scene
from .step_influence import (
    MODEL_KEYS, gru_all_sender_effects, moflow_all_sender_effects, moflow_from_npz, physical_analysis,
    spdiff_all_sender_effects,
)
from .step_render import _bar_scale, render_overview, render_step, scale_for

ARRAYS = ("predictions", "effects_m", "direct", "share", "collective_m")
CAUSALITY = "Lokaler Modelleffekt (Kante in genau einem Schritt entfernt), keine menschliche Kausalität."


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def save_bundle(path: Path, scene: dict, results: dict, manifest: dict) -> None:
    flat = {f"scene__{key}": np.asarray(value) for key, value in scene.items() if isinstance(value, np.ndarray)}
    for key, res in results.items():
        for name in ARRAYS:
            flat[f"{key}__{name}"] = np.asarray(res[name])
        flat.update({f"{key}__mask__{name}": np.asarray(value) for name, value in res["masks"].items()})
        flat.update({f"{key}__geo__{name}": np.asarray(value) for name, value in res["geometry"].items()})
    np.savez_compressed(path, **flat)
    meta = {"scene": {k: v for k, v in scene.items() if not isinstance(v, np.ndarray)},
            "labels": {key: {"label": res["label"], "note": res.get("note", "")} for key, res in results.items()},
            "manifest": manifest}
    write_json(path.with_name("step_influence_meta.json"), meta)


def load_bundle(path: Path):
    data = np.load(path, allow_pickle=False)
    meta = json.loads(path.with_name("step_influence_meta.json").read_text(encoding="utf-8"))
    scene = dict(meta["scene"])
    scene.update({name[len("scene__"):]: data[name] for name in data.files if name.startswith("scene__")})
    results = {}
    for key, info in meta["labels"].items():
        res = {name: data[f"{key}__{name}"] for name in ARRAYS}
        res["masks"] = {n.split("__mask__")[1]: data[n] for n in data.files if n.startswith(f"{key}__mask__")}
        res["geometry"] = {n.split("__geo__")[1]: data[n] for n in data.files if n.startswith(f"{key}__geo__")}
        res.update(label=info["label"], note=info["note"])
        results[key] = res
    return scene, results, meta["manifest"]


def write_edges_csv(path: Path, scene: dict, results: dict) -> None:
    ids, dt = scene["agent_ids"], scene["dt"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "step", "time_start_s", "sender_id", "effect_cm", "kernel_or_attention_share",
                         "distance_m", "closing_speed_mps", "ttc_s", "closest_distance_m", "very_close",
                         "approaching_encounter", "physically_plausible", "meaningful", "relevant", "rejected"])
        for key, res in results.items():
            for step in range(res["effects_m"].shape[0]):
                for sender in np.flatnonzero(res["direct"][step]):
                    geo, masks = res["geometry"], res["masks"]
                    writer.writerow([key, step + 1, round(dt * step, 2), int(ids[sender]),
                                     round(100 * float(res["effects_m"][step, sender]), 6),
                                     float(res["share"][step, sender]), round(float(geo["distance_m"][step, sender]), 4),
                                     round(float(geo["closing_speed_mps"][step, sender]), 4),
                                     round(float(geo["ttc_s"][step, sender]), 4),
                                     round(float(geo["closest_distance_m"][step, sender]), 4),
                                     *(int(bool(masks[name][step, sender])) for name in
                                       ("very_close", "approaching_encounter", "physically_plausible", "meaningful",
                                        "relevant", "rejected"))])


def render_all(output: Path, scene: dict, results: dict, manifest: dict, *, top_k: int, log_axis: bool,
               color_max_cm: float | None, dpi: int, duration_ms: int) -> None:
    banner = ("VORSCHAU – SPDiff-Checkpoint ist kein abgeschlossenes Training · " if manifest.get("preview") else "") + CAUSALITY
    scale_m = scale_for(results, color_max_cm)
    bars = _bar_scale(results, top_k, log_axis)
    (output / "schritte").mkdir(exist_ok=True)
    frames = []
    for step in range(scene["horizon"]):
        frames.append(Image.fromarray(render_step(output / "schritte" / f"schritt_{step + 1:02d}.png", step, scene,
                                                  results, scale_m=scale_m, top_k=top_k, log_axis=log_axis,
                                                  banner=banner, dpi=dpi, bar_scale=bars)))
    frames[0].save(output / "schritt_einfluss.gif", save_all=True, append_images=frames[1:], loop=0, optimize=True,
                   disposal=2, duration=[duration_ms] * (len(frames) - 1) + [2 * duration_ms])
    render_overview(output / "uebersicht.png", scene, results, scale_m=scale_m, banner=banner)


def checked_hashes(payload, checkpoint: Path, settings, split: str, allow_mismatch: bool) -> dict:
    """Byte hashes of the data files, or - only when explicitly allowed - the split description.

    Pickles that were re-serialised (cluster copy versus local copy) differ in bytes while holding the
    same scenes. With ``--allow-data-hash-mismatch`` the local train/val description (scenes, recordings,
    slots, censoring counts) must equal the one stored in the run manifest next to the checkpoint.
    The test split is not described there; its content is then not verified.
    """
    try:
        return validate_data_hashes(payload, settings, split)
    except ValueError as error:
        if not allow_mismatch:
            raise ValueError(f"{error}. If the pickles are a re-serialisation of identical data, repeat with "
                             "--allow-data-hash-mismatch (checked against the run manifest).") from error
        manifest_path = checkpoint.parent / "run_manifest.json"
        if not manifest_path.is_file():
            raise ValueError("--allow-data-hash-mismatch needs run_manifest.json next to the checkpoint") from error
        stored = json.loads(manifest_path.read_text(encoding="utf-8")).get("data", {})
        local = {name: describe_split(build_split(settings, name, loader_config(settings))) for name in ("train", "val")}
        for name in ("train", "val"):
            if json.loads(json.dumps(local[name])) != stored.get(name):
                raise ValueError(f"The local {name} data differs in content from the training run: {error}") from error
        return {"override": "byte hashes differ; train/val split description equals the run manifest",
                "test_split_content_verified": False, "original_error": str(error)}


def compute(args, device):
    paths = {name: checkpoint_path(getattr(args, f"{name}_checkpoint")) for name in ("spdiff", "gru", "moflow")}
    spdiff, spdiff_payload = load_checkpoint(paths["spdiff"], device)
    gru, gru_payload, gru_label = load_gru_checkpoint(paths["gru"], device)
    settings = validate_pair(spdiff_payload, gru_payload, args.data_dir)
    runtime = load_moflow_runtime(paths["moflow"], "student", settings, device)
    validate_moflow_config(runtime.cfg, settings, args.num_samples)
    live = train_normalization(runtime.cfg)
    for name, payload in (("spdiff", spdiff_payload), ("gru", gru_payload)):
        compare_normalization(payload["normalization"], live, name)
    hashes = {"spdiff": checked_hashes(spdiff_payload, paths["spdiff"], settings, args.split, args.allow_data_hash_mismatch),
              "gru": validate_data_hashes(gru_payload, settings, args.split)}
    cfg = copy.deepcopy(runtime.cfg)
    for name in ("fut_traj_min", "fut_traj_max"):
        cfg[name] = torch.as_tensor(cfg[name]).cpu().tolist()
    dataset = build_split(settings, args.split, cfg)
    if args.scene_index is None or args.target_agent_id is None:
        raise ValueError("--scene-index and --target-agent-id are required (no outcome-based search here)")
    index, target, rule = select_scene(dataset, settings.dt, args.scene_index, args.target_agent_id)
    from data.dataloader_juelich import seq_collate_juelich

    item = _WithRecording(dataset)[index]
    batch, raw = collate_scenes([item]), seq_collate_juelich([item])
    inputs = batch.inputs.to(device)
    horizon, dt = settings.future_frames, settings.dt
    options = sampling_options(spdiff_payload, num_samples=args.num_samples, sampling_steps=args.sampling_steps,
                               sampler="ddim", seed=args.seed + index)
    if not 0 <= args.fixed_index < args.num_samples:
        raise ValueError("fixed-index is outside the generated samples")
    ids = batch.meta.agent_ids[0].numpy()
    past = np.where(batch.inputs.past_valid[0, ..., None].numpy(), batch.inputs.past_position[0].numpy(), np.nan
                    ).astype(np.float64)
    scene = {
        "past": past, "future": batch.targets.future_position[0].numpy().astype(np.float64),
        "future_valid": batch.targets.future_valid[0].numpy(), "agent_ids": ids,
        "context": batch.inputs.agent_mask[0].numpy(), "target": int(target), "dt": float(dt),
        "horizon": int(horizon),
        "title": f"{'Test' if args.split == 'test' else 'Val'} · {batch.meta.recording_name[0]} · Szene {index}",
    }
    raw_results = {}
    _log("Social-GRU: alle Kanten, alle Schritte")
    raw_results["gru"] = gru_all_sender_effects(gru, inputs, horizon=horizon, target=target)
    _log("SPDiff: alle Kanten, alle Schritte (gebündelte DDIM-Läufe)")
    raw_results["spdiff"] = spdiff_all_sender_effects(
        spdiff, inputs.past_position, inputs.past_valid, inputs.agent_mask, horizon=horizon, target=target,
        seed=options["seed"], num_samples=args.num_samples, fixed_index=args.fixed_index,
        sampling_steps=options["sampling_steps"], max_sender_distance_m=args.max_sender_distance,
        chunk=args.chunk, progress=_log)
    labels = {
        "gru": f"{gru_payload.get('run_label', gru_label)} · deterministisch, 1 Pfad",
        "spdiff": f"{spdiff_payload.get('run_label', 'SPDiff')} · Update {spdiff_payload.get('update')} · "
                  f"Sample {args.fixed_index}, DDIM-{options['sampling_steps']}",
    }
    notes = {"gru": "", "spdiff": f"fixed sample {args.fixed_index} chosen before looking at the future"}
    if args.moflow_npz:
        raw_results["moflow"] = moflow_from_npz(project_path(args.moflow_npz), ids, int(ids[target]))
        labels["moflow"] = f"gespeicherte Diagnose · Modus {raw_results['moflow']['oracle_mode']} (beste ADE = Orakelwahl)"
        notes["moflow"] = "stored student diagnostic; scene mode chosen by lowest ADE against the real future"
    else:
        _log("MoFlow: alle Kanten, alle Schritte (Student-Läufe)")
        predicted = predict_moflow(runtime, "student", raw, args.seed + index)
        raw_results["moflow"] = moflow_all_sender_effects(runtime, raw, predicted, target=target,
                                                          mode=args.fixed_index, seed=args.seed + index)
        labels["moflow"] = f"Student · Sample {args.fixed_index}"
        notes["moflow"] = f"fixed sample {args.fixed_index} chosen before looking at the future"
    results = {}
    for key in MODEL_KEYS:
        analysis = physical_analysis(raw_results[key], past, target, dt)
        results[key] = {"predictions": raw_results[key]["predictions"], "share": raw_results[key]["share"],
                        "effects_m": analysis["effects_m"], "direct": analysis["direct"],
                        "masks": analysis["masks"], "geometry": analysis["geometry"],
                        "collective_m": analysis["collective_m"], "label": labels[key], "note": notes[key]}
    digest = hashlib.sha256()
    fingerprint_scene(digest, batch)
    run_label = str(spdiff_payload.get("run_label", spdiff_payload["settings"].get("profile", "unknown")))
    manifest = {
        "created": now_iso(), "split": args.split, "scene_index": index, "target_agent_id": int(ids[target]),
        "recording": batch.meta.recording_name[0], "start_frame": batch.meta.start_frame[0],
        "selection_rule": rule, "checkpoints": {k: str(v) for k, v in paths.items()},
        "sampling": options, "fixed_index": args.fixed_index, "seed": args.seed,
        "max_sender_distance_m": args.max_sender_distance,
        "spdiff_max_single_vs_bank_error_m": raw_results["spdiff"]["max_single_vs_bank_error_m"],
        "verified_data_hashes": hashes, "cohort_and_data_sha256": digest.hexdigest(),
        "preview": bool(args.preview or any(word in run_label.lower() for word in ("smoke", "pilot"))),
        "moflow_source": "stored diagnostic (oracle scene mode)" if args.moflow_npz else "recomputed, fixed sample index",
        "method": ("Every direct sender j -> target is removed in one physical step only (denominator fixed), "
                   "same paired noise and prior states; effect = change of the target's next position. Direct = "
                   "kernel/attention share > 1e-8. Physical filter and thresholds as in the earlier MoFlow diagnostic."),
        "limitations": [CAUSALITY, "One scene and person illustrate behaviour; no model ranking.",
                        "A sample index is not a matched semantic mode across architectures.",
                        "MoFlow direct set = all context agents (attention is not exported by this path)."
                        if not args.moflow_npz else "MoFlow attention taken from the stored diagnostic."],
    }
    return scene, results, manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spdiff-checkpoint")
    parser.add_argument("--gru-checkpoint")
    parser.add_argument("--moflow-checkpoint")
    parser.add_argument("--moflow-npz", help="stored student diagnostic anchor_XX_scene_XXXXX.npz (oracle mode)")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--scene-index", type=int)
    parser.add_argument("--target-agent-id", type=int)
    parser.add_argument("--data-dir")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--fixed-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sampling-steps", type=int)
    parser.add_argument("--max-sender-distance", type=float, help="optional: skip SPDiff senders farther than this [m]")
    parser.add_argument("--chunk", type=int, default=16, help="SPDiff senders evaluated per batched call")
    parser.add_argument("--top-k", type=int, default=8, help="bars per model and step")
    parser.add_argument("--log-axis", action="store_true", help="logarithmic bar axis for very different effect sizes")
    parser.add_argument("--color-max-cm", type=float)
    parser.add_argument("--dpi", type=int, default=100)
    parser.add_argument("--duration-ms", type=int, default=900)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--allow-data-hash-mismatch", action="store_true",
                        help="accept re-serialised pickles if the split description equals the training run's manifest")
    parser.add_argument("--render-npz", help="redraw from a stored step_influence.npz without inference")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    torch.set_num_threads(args.num_threads)
    output = project_path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    if args.render_npz:
        scene, results, manifest = load_bundle(project_path(args.render_npz))
    else:
        scene, results, manifest = compute(args, resolve_device(args.device))
        save_bundle(output / "step_influence.npz", scene, results, manifest)
        write_json(output / "manifest.json", manifest)
    write_edges_csv(output / "edges.csv", scene, results)
    render_all(output, scene, results, manifest, top_k=args.top_k, log_axis=args.log_axis,
               color_max_cm=args.color_max_cm, dpi=args.dpi, duration_ms=args.duration_ms)
    _log(f"Fertig: {output}")


if __name__ == "__main__":
    main()
