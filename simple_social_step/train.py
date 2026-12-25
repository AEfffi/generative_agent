"""Social-GRU auf echten Trainingsdaten trainieren (freie Rollouts).

Beispiele (im Projektordner)::

    .venv/bin/python -m simple_social_step.train --profile smoke --device cpu
    .venv/bin/python -m simple_social_step.train --profile pilot --run-name pilot
    .venv/bin/python -m simple_social_step.train --profile full --run-name full_seed42
    .venv/bin/python -m simple_social_step.train --profile full --run-name full_seed42 \
        --resume outputs/simple_social_step/full_seed42/checkpoint_last.pt

Jedes Update rollt die Szene frei aus der echten Vergangenheit aus; es werden
ausschliesslich eigene Vorhersagen zurueckgefuehrt, ohne ``detach`` zwischen
den Schritten. Der Horizont waechst nach ``training.curriculum`` von 1 (One-
Step-Vortraining) bis 12. Die Checkpointwahl nutzt nur die Validierung
(freier 12-Schritt-Rollout, ADE bei 4,8 s auf der strikten Kohorte).
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import time
from typing import Any

import numpy as np
import torch

from .common import (
    file_sha256,
    git_commit,
    load_checkpoint,
    load_settings,
    now_iso,
    project_path,
    resolve_device,
    save_checkpoint,
    set_seed,
    write_json,
)
from .data import (
    DataSettings,
    build_split,
    describe_split,
    loader_config,
    make_loader,
    subset_indices,
    train_normalization,
)
from .evaluate import evaluate_loader
from .metrics import masked_position_loss
from .model import build_model


# Ein Lauf mit einer dieser Dateien gilt als vorhanden und wird nicht stillschweigend ersetzt.
RESULT_FILES = ("checkpoint_best.pt", "checkpoint_last.pt", "run_manifest.json", "history.jsonl")


def curriculum_horizon(curriculum: list[list[float]], progress: float, maximum: int) -> int:
    horizon = int(curriculum[0][1])
    for start, value in curriculum:
        if progress >= float(start):
            horizon = int(value)
    return max(1, min(int(maximum), horizon))


def learning_rate_at(training: dict[str, Any], progress: float) -> float:
    """Zustandslose Lernrate; Fortsetzen braucht keinen Scheduler-Zustand."""
    base = float(training["learning_rate"])
    if str(training.get("lr_schedule", "constant")) != "cosine":
        return base
    floor = float(training.get("lr_min_ratio", 0.05))
    progress = min(max(float(progress), 0.0), 1.0)
    return base * (floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def _validation_score(summary: dict[str, Any]) -> float:
    return float(summary["ADE"][-1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--profile", default="pilot", help="smoke, pilot, full oder leer")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", default=None, help="checkpoint_last.pt fortsetzen")
    parser.add_argument("--overwrite", action="store_true",
                        help="Einen bereits vorhandenen Lauf gleichen Namens ersetzen (sonst Abbruch)")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-updates", type=int, default=None)
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--subset", default=None, help="Pickle-Subset im Datenordner, z. B. uni oder bi2009")
    parser.add_argument("--no-social", action="store_true", help="Kontrollmodell ohne Nachbarpfad")
    parser.add_argument("--pair-gate", action="store_true", help="gelerntes Paargewicht einschalten")
    parser.add_argument("--bandwidth-m", type=float, default=None, help="Distanzbandbreite in Metern")
    args = parser.parse_args()

    settings = load_settings(args.config, args.profile or None)
    training = settings["training"]
    for key in ("seed", "epochs", "max_updates", "max_minutes", "batch_size"):
        value = getattr(args, key)
        if value is not None:
            training[key] = value
    if args.data_dir:
        settings["data"]["directory"] = args.data_dir
    if args.subset:
        settings["data"]["subset"] = args.subset
    if args.no_social:
        settings["model"]["use_social"] = False
    if args.pair_gate:
        settings["model"]["pair_gate"] = True
    if args.bandwidth_m is not None:
        settings["model"]["bandwidth_m"] = float(args.bandwidth_m)

    run_name = args.run_name or settings["profile"]
    run_dir = project_path(settings["output_root"]) / run_name
    existing = [name for name in RESULT_FILES if (run_dir / name).exists()]
    if existing and not args.resume and not args.overwrite:
        raise FileExistsError(
            f"Lauf {run_name!r} hat schon Ergebnisse ({', '.join(existing)}) in {run_dir}. "
            "Anderen --run-name waehlen, mit --resume fortsetzen oder bewusst --overwrite angeben."
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    seed = int(training["seed"])
    set_seed(seed)

    data_settings = DataSettings.from_dict(settings["data"])
    cfg = loader_config(data_settings)
    train_dataset = build_split(data_settings, "train", cfg)
    val_dataset = build_split(data_settings, "val", cfg)
    normalization = train_normalization(cfg)
    data_hashes = {
        split: file_sha256(data_settings.path / "original" / data_settings.subset / f"{data_settings.subset}_{split}.pkl")
        for split in ("train", "val")
    }
    train_indices = subset_indices(len(train_dataset), training.get("max_train_scenes"), seed)
    val_indices = subset_indices(len(val_dataset), training.get("max_val_scenes"), seed + 1)
    train_loader = make_loader(
        train_dataset, training["batch_size"], shuffle=True, seed=seed, indices=train_indices
    )
    val_loader = make_loader(
        val_dataset,
        settings.get("evaluation", {}).get("batch_size", 8),
        shuffle=False,
        indices=val_indices,
    )

    model = build_model(settings["model"], normalization, data_settings.dt).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    epochs = int(training["epochs"])
    planned_updates = epochs * len(train_loader)
    if training.get("max_updates"):
        planned_updates = min(planned_updates, int(training["max_updates"]))
    validate_every = training.get("validate_every_updates")
    max_minutes = training.get("max_minutes")
    curriculum = training["curriculum"]
    future_frames = int(data_settings.future_frames)

    update = 0
    start_epoch = 0
    best_score = math.inf
    best_update = None
    history: list[dict[str, Any]] = []
    elapsed_before = 0.0
    if args.resume:
        resumed_model, payload = load_checkpoint(args.resume, device)
        model.load_state_dict(resumed_model.state_dict())
        optimizer.load_state_dict(payload["optimizer"])
        stored_hashes = payload.get("data_hashes")
        if stored_hashes is not None and stored_hashes != data_hashes:
            raise ValueError("Die Daten weichen vom fortgesetzten Lauf ab (SHA-256 der Pickles); neuen Lauf starten")
        update = int(payload["update"])
        start_epoch = int(payload["epoch"])
        best_score = float(payload.get("best_score", math.inf))
        best_update = payload.get("best_update")
        history = list(payload.get("history", []))
        elapsed_before = float(payload.get("elapsed_seconds", 0.0))
        if payload.get("torch_rng_state") is not None:
            torch.set_rng_state(payload["torch_rng_state"].cpu())
        print(f"Fortgesetzt bei Update {update}, Epoche {start_epoch}")

    data_description = {
        "train": describe_split(train_dataset),
        "val": describe_split(val_dataset),
        "train_scene_subset": None if train_indices is None else len(train_indices),
        "val_scene_subset": None if val_indices is None else len(val_indices),
    }
    run_label = {
        "smoke": "SMOKE-TEST (kein Ergebnis)",
        "pilot": "PILOTLAUF (kurzes Training)",
        "full": "regulaerer Lauf",
    }.get(settings["profile"], settings["profile"])
    print(
        f"Social-GRU {run_label}: {sum(p.numel() for p in model.parameters())} Parameter, "
        f"Geraet {device}, {len(train_loader)} Updates/Epoche, geplant {planned_updates} Updates"
    )

    started = time.time()

    def elapsed() -> float:
        return elapsed_before + time.time() - started

    def checkpoint_payload(epoch: int) -> dict[str, Any]:
        return {
            "optimizer": optimizer.state_dict(),
            "update": update,
            "epoch": epoch,
            "best_score": best_score,
            "best_update": best_update,
            "history": history,
            "settings": settings,
            "seed": seed,
            "elapsed_seconds": elapsed(),
            "torch_rng_state": torch.get_rng_state(),
            "run_label": run_label,
            "planned_updates": planned_updates,
            "data_hashes": data_hashes,
        }

    def validate(epoch: int) -> None:
        nonlocal best_score, best_update
        summaries, _ = evaluate_loader(
            model, val_loader, device, future_frames, data_settings.dt, include_baselines=False
        )
        model.train()
        summary = summaries["social_gru"]
        score = _validation_score(summary)
        entry = {
            "kind": "val",
            "update": update,
            "epoch": epoch,
            "elapsed_s": round(elapsed(), 1),
            "val_ADE": summary["ADE"],
            "val_FDE": summary["FDE"],
            "val_JADE": summary["JADE"],
            "val_per_step_error_m": summary["per_step_error_m"],
            "val_num_target_slots": summary["num_target_slots"],
        }
        history.append(entry)
        improved = score < best_score
        if improved:
            best_score = score
            best_update = update
            save_checkpoint(run_dir / "checkpoint_best.pt", model, **checkpoint_payload(epoch))
        save_checkpoint(run_dir / "checkpoint_last.pt", model, **checkpoint_payload(epoch))
        print(
            f"[val] Update {update} Epoche {epoch}: ADE@4.8 {summary['ADE'][-1]:.4f} "
            f"FDE@4.8 {summary['FDE'][-1]:.4f} JADE@4.8 {summary['JADE'][-1]:.4f}"
            + ("  * bester" if improved else "")
        )

    stop_reason = "alle Epochen abgeschlossen"
    model.train()
    epoch = start_epoch
    running: list[float] = []
    stop = update >= planned_updates
    while not stop and epoch < epochs:
        completed_epoch = True
        for batch in train_loader:
            progress = update / max(planned_updates, 1)
            horizon = curriculum_horizon(curriculum, progress, future_frames)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate_at(training, progress)
            inputs = batch.inputs.to(device)
            targets = batch.targets.to(device)
            output = model.rollout(
                inputs.past_position, inputs.past_valid, inputs.agent_mask, horizon=horizon
            )
            loss, count = masked_position_loss(
                output.positions, targets.future_position, targets.future_valid, horizon
            )
            if int(count) == 0:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(training["grad_clip"]))
            optimizer.step()
            update += 1
            running.append(float(loss.detach()))
            if update % 20 == 0 or update == 1:
                entry = {
                    "kind": "train",
                    "update": update,
                    "epoch": epoch,
                    "horizon": horizon,
                    "loss_m": float(np.mean(running)),
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "grad_norm": float(grad_norm),
                    "elapsed_s": round(elapsed(), 1),
                }
                history.append(entry)
                print(
                    f"Update {update:6d} | Epoche {epoch} | Horizont {horizon:2d} | "
                    f"Loss {entry['loss_m']:.4f} m | {entry['elapsed_s']:.0f} s"
                )
                running = []
            if validate_every and update % int(validate_every) == 0:
                validate(epoch)
            if update >= planned_updates:
                stop = True
                stop_reason = f"geplante {planned_updates} Updates erreicht"
                completed_epoch = update % len(train_loader) == 0
                break
            if max_minutes is not None and elapsed() > float(max_minutes) * 60.0:
                stop = True
                stop_reason = f"Zeitbudget {max_minutes} min erreicht"
                completed_epoch = False
                break
        if completed_epoch:
            epoch += 1
        validate(epoch)

    best = None
    if (run_dir / "checkpoint_best.pt").is_file():
        _, best_payload = load_checkpoint(run_dir / "checkpoint_best.pt", "cpu")
        best = {"update": best_payload["update"], "epoch": best_payload["epoch"]}
    manifest = {
        "created": now_iso(),
        "run_label": run_label,
        "run_dir": str(run_dir),
        "stop_reason": stop_reason,
        "updates_done": update,
        "planned_updates": planned_updates,
        "epochs_started": epoch,
        "elapsed_seconds": round(elapsed(), 1),
        "best_checkpoint": str(run_dir / "checkpoint_best.pt"),
        "best": best,
        "best_val_ADE_4_8s": best_score,
        "selection": "nur Validierung: freier 12-Schritt-Rollout, ADE bei 4,8 s, strikte Kohorte",
        "seed": seed,
        "optimizer": {
            "name": "AdamW",
            "learning_rate": training["learning_rate"],
            "lr_schedule": training.get("lr_schedule", "constant"),
            "lr_min_ratio": training.get("lr_min_ratio"),
            "weight_decay": training["weight_decay"],
            "grad_clip": training["grad_clip"],
            "batch_size_scenes": training["batch_size"],
        },
        "curriculum": curriculum,
        "settings": settings,
        "normalization": normalization,
        "num_parameters": int(sum(p.numel() for p in model.parameters())),
        "data": data_description,
        "data_hashes": data_hashes,
        "device": str(device),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "git": git_commit(),
        "limitations": [
            "Deterministische Regression (K=1) kann mehrere plausible Wege mitteln.",
            "velocity_residual ist eine explizite Modellannahme (Startpunkt Constant Velocity).",
        ],
    }
    write_json(run_dir / "run_manifest.json", manifest)
    with (run_dir / "history.jsonl").open("w", encoding="utf-8") as handle:
        for entry in history:
            handle.write(json.dumps(entry) + "\n")
    print(f"Fertig ({stop_reason}). Bester Val-ADE@4.8: {best_score:.4f} -> {run_dir}")


if __name__ == "__main__":
    main()
