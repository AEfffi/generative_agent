"""MoFlow-Vorhersagen auf denselben Szenen und derselben Kohorte auswerten.

Laedt den vorhandenen F12-Checkpoint (Student/IMLE oder Flow-Matching-Teacher)
ueber die Saliency-Laufzeit, sampelt die zwanzig gemeinsamen Szenenzukuenfte
mit dokumentiertem Seed und berechnet mit denselben Metrikfunktionen wie fuer
die Social-GRU:

``all_samples``  K=20. ``*_min`` = Best-of-20 (ORACLE: Auswahl nach echter
                 Zukunft), ``*_avg`` = Mittel ueber alle Samples (Zusatzgroesse).
``fixed_index``  K=1, GT-unabhaengig: vorab festgelegter gemeinsamer
                 Sampleindex fuer die ganze Szene (Standard 0). Eine
                 beobachtungsbasierte Szenenscore-Auswahl gibt es fuer den
                 Student nicht; modellinterne Modusnummern werden nicht mit
                 anderen Architekturen gleichgesetzt.
``mean_trajectory``
                 K=1, GT-unabhaengig: punktweises Mittel der K Szenenzukuenfte
                 je Person. Kein Modell-Sample (kann physikalisch unplausibel
                 sein), aber die faire Gegenstueck-Groesse zu einer
                 deterministischen Regression, die selbst zum Mittel tendiert.

Beispiel::

    .venv/bin/python -m simple_social_step.moflow_reference --split test \
        --checkpoint "outputs/bi2009_ar_hier_v2_12g_m8/imle_bi2009/*/models/checkpoint_best.pt"
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import ROOT
from .common import now_iso, project_path, resolve_device, write_json
from .metrics import MetricAccumulator

DEFAULT_GLOBS = {
    "student": [
        "outputs/bi2009_ar_hier_v2_12g_m8/imle_bi2009/*/models/checkpoint_best.pt",
        "test_outputs/bi2009_ar_hier_v2_12g_m8/imle_bi2009/*/models/checkpoint_best.pt",
    ],
    "teacher": [
        "outputs/bi2009_ar_hier_v2_12g_m8/cor_fm_bi2009/*/models/checkpoint_best.pt",
        "test_outputs/bi2009_ar_hier_v2_12g_m8/cor_fm_bi2009/*/models/checkpoint_best.pt",
    ],
}


def resolve_checkpoint(kind: str, value: str | None) -> Path:
    patterns = [value] if value else DEFAULT_GLOBS[kind]
    for pattern in patterns:
        path = project_path(pattern)
        if path.is_file():
            return path
        matches = sorted(ROOT.glob(pattern), key=lambda item: item.stat().st_mtime)
        if matches:
            if len(matches) > 1:
                print(f"Warnung: {len(matches)} Treffer fuer {pattern}, nehme den neuesten")
            return matches[-1]
    raise FileNotFoundError(f"Kein MoFlow-{kind}-Checkpoint fuer {patterns}")


def _stored_metrics(checkpoint: Path, split: str) -> dict[str, Any] | None:
    path = checkpoint.parent.parent / f"metrics_{split}.json"
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as handle:
        stored = json.load(handle)
    keys = ("ADE_min", "FDE_min", "ADE_avg", "FDE_avg", "JADE_min", "JFDE_min",
            "JADE_avg", "JFDE_avg", "num_trajs", "num_target_scenes", "num_scenes")
    return {"file": str(path), **{key: stored.get(key) for key in keys}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-kind", choices=("student", "teacher"), default="student")
    parser.add_argument("--checkpoint", default=None, help="Pfad oder Glob relativ zum Projekt")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--data-dir", default="data/interim/moflow_bi2009")
    parser.add_argument("--subset", default="bi2009")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fixed-index", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-scenes", type=int, default=None)
    parser.add_argument("--output-dir", default="outputs/simple_social_step/moflow_reference")
    args = parser.parse_args()

    # Erst hier importieren: zieht die MoFlow-Modelle und deren Abhaengigkeiten.
    from data.dataloader_juelich import JuelichDataset, seq_collate_juelich
    from saliency.predict import _predict_relative, _predict_teacher_relative
    from saliency.runtime import _load_runtime, _load_teacher_runtime

    device = resolve_device(args.device)
    checkpoint = resolve_checkpoint(args.model_kind, args.checkpoint)
    config = {
        "model": {"checkpoint": str(checkpoint), "device": str(device)},
        "data": {"directory": args.data_dir, "subset": args.subset, "split": "test"},
        "vector_field": {"enabled": False},
    }
    if args.model_kind == "student":
        runtime = _load_runtime(config)
    else:
        config["teacher"] = {"enabled": True, "checkpoint": str(checkpoint), "device": str(device)}
        runtime = _load_teacher_runtime(config)
    cfg = runtime.cfg
    if args.split == "test":
        dataset = runtime.dataset
    else:
        # Statistik des Trainingssplits liegt bereits auf cfg; fuer den Loader
        # wieder als CPU-Listen.
        data_cfg = copy.deepcopy(cfg)
        data_cfg.fut_traj_min = torch.as_tensor(cfg.fut_traj_min).cpu().tolist()
        data_cfg.fut_traj_max = torch.as_tensor(cfg.fut_traj_max).cpu().tolist()
        dataset = JuelichDataset(
            data_cfg, training=False, data_dir=str(project_path(args.data_dir)),
            subset=args.subset, split="val", rotate_time_frame=cfg.rotate_time_frame,
        )
    indices = list(range(len(dataset)))
    if args.max_scenes is not None:
        indices = indices[: int(args.max_scenes)]
    loader = DataLoader(
        torch.utils.data.Subset(dataset, indices),
        batch_size=int(args.batch_size),
        shuffle=False,
        collate_fn=seq_collate_juelich,
    )

    future_frames = int(cfg.future_frames)
    dt = float(cfg.get("target_dt", 0.4))
    all_samples = MetricAccumulator(future_frames, dt)
    fixed = MetricAccumulator(future_frames, dt)
    mean_trajectory = MetricAccumulator(future_frames, dt)
    records: dict[str, list[np.ndarray]] = {
        key: []
        for key in ("pred_fixed_index", "pred_scene_oracle", "pred_mean_trajectory", "agent_mask")
    }
    num_modes = None
    offset = 0
    for batch_number, batch in enumerate(loader):
        batch_device = {key: value.to(device) for key, value in batch.items()}
        seed = int(args.seed) + batch_number
        with torch.no_grad():
            if args.model_kind == "student":
                relative = _predict_relative(
                    runtime, batch_device, batch_device["past_traj_original_scale"], seed
                )
            else:
                relative = _predict_teacher_relative(runtime, batch_device, seed)
        relative = relative.detach().cpu().double()  # [B,K,A,F,2]
        num_modes = int(relative.shape[1])
        if not 0 <= args.fixed_index < num_modes:
            raise ValueError(f"--fixed-index muss in 0..{num_modes - 1} liegen")
        context = batch["context_mask"].bool()
        prediction_mask = batch["prediction_mask"].bool() & context
        target_mask = batch["target_mask"].bool() & context
        future_valid = batch["future_valid_mask"].bool() & prediction_mask[..., None]
        anchor = batch["past_traj_original_scale"][:, :, -1, :2].double()
        future = anchor[:, :, None] + batch["fut_traj_original_scale"].double()
        predicted = anchor[:, None, :, None] + relative
        distances = MetricAccumulator.distances(predicted, future)
        all_samples.add(distances, target_mask, future_valid, prediction_mask)
        index = int(args.fixed_index)
        fixed.add(distances[:, index : index + 1], target_mask, future_valid, prediction_mask)
        averaged = predicted.mean(dim=1)  # [B,A,F,2], ohne Kenntnis der Zukunft
        mean_trajectory.add(
            MetricAccumulator.distances(averaged[:, None], future),
            target_mask, future_valid, prediction_mask,
        )

        counts = target_mask.sum(dim=-1).clamp_min(1).double()
        scene_ade = (distances.mean(dim=-1) * target_mask[:, None]).sum(dim=-1) / counts[:, None]
        best = scene_ade.argmin(dim=1)
        records["pred_fixed_index"].append(predicted[:, index].float().numpy())
        records["pred_mean_trajectory"].append(averaged.float().numpy())
        records["pred_scene_oracle"].append(
            predicted[torch.arange(predicted.shape[0]), best].float().numpy()
        )
        records["agent_mask"].append(context.numpy())
        offset += predicted.shape[0]
        if batch_number % 50 == 0:
            print(f"{offset}/{len(indices)} Szenen")

    output_dir = project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"moflow_{args.model_kind}_{args.split}"
    max_agents = max(part.shape[1] for part in records["agent_mask"])

    def stack(parts: list[np.ndarray]) -> np.ndarray:
        padded = []
        for part in parts:
            pad = [(0, 0)] * part.ndim
            pad[1] = (0, max_agents - part.shape[1])
            padded.append(np.pad(part, pad))
        return np.concatenate(padded, axis=0)

    scenes = [dataset.scenes[i] for i in indices]
    np.savez_compressed(
        output_dir / f"{stem}_predictions.npz",
        pred_fixed_index=stack(records["pred_fixed_index"]),
        pred_mean_trajectory=stack(records["pred_mean_trajectory"]),
        pred_scene_oracle=stack(records["pred_scene_oracle"]),
        agent_mask=stack(records["agent_mask"]),
        dataset_index=np.asarray(indices),
        scene_id=np.asarray([int(scene["scene_id"]) for scene in scenes]),
        start_frame=np.asarray([int(scene["start_frame"]) for scene in scenes]),
        recording_name=np.asarray([str(scene["recording_name"]) for scene in scenes]),
    )
    report = {
        "created": now_iso(),
        "model_kind": args.model_kind,
        "checkpoint": str(checkpoint),
        "split": args.split,
        "seed": int(args.seed),
        "seed_rule": "pro Batch seed + Batchnummer (Batchgroesse in batch_size)",
        "batch_size": int(args.batch_size),
        "fixed_index": int(args.fixed_index),
        "num_modes": num_modes,
        "num_scenes": len(indices),
        "protocols": {
            "all_samples": all_samples.summary(
                "moflow_all_samples",
                f"K={num_modes}: *_min = Best-of-{num_modes} ORACLE, *_avg = Mittel ueber Samples",
            ),
            "mean_trajectory": mean_trajectory.summary(
                "moflow_mean_trajectory",
                f"K=1: punktweises Mittel der {num_modes} Szenenzukuenfte je Person "
                "(GT-unabhaengig, kein Modell-Sample)",
            ),
            "fixed_index": fixed.summary(
                "moflow_fixed_index",
                f"K=1: fester gemeinsamer Sampleindex {args.fixed_index}, Seed {args.seed}",
            ),
        },
        "stored_metrics_for_cross_check": _stored_metrics(checkpoint, args.split),
        "notes": [
            "Best-of-K waehlt nach echter Zukunft und ist ein Oracle-Wert.",
            "Kein Szenenscore fuer den Student verfuegbar; daher fester Sampleindex.",
            "Auf val wurde der MoFlow-Checkpoint ausgewaehlt (strikte JADE); val-Werte "
            "sind fuer MoFlow daher leicht optimistisch.",
        ],
    }
    write_json(output_dir / f"{stem}_metrics.json", report)
    summary = report["protocols"]
    print(
        f"MoFlow {args.model_kind} {args.split}: Best-of-{num_modes} ADE/FDE@4.8 "
        f"{summary['all_samples']['ADE_min'][-1]:.4f}/{summary['all_samples']['FDE_min'][-1]:.4f}, "
        f"Mittel {summary['all_samples']['ADE_avg'][-1]:.4f}/{summary['all_samples']['FDE_avg'][-1]:.4f}, "
        f"Index {args.fixed_index} {summary['fixed_index']['ADE'][-1]:.4f}/"
        f"{summary['fixed_index']['FDE'][-1]:.4f} -> {output_dir}"
    )


if __name__ == "__main__":
    main()
