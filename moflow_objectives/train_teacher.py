"""MoFlow-Teacher mit neuem Trainingsziel trainieren, neu oder als Feinabstimmung.

Vom Projektordner aus, zum Beispiel:

    python -m moflow_objectives.train_teacher --variant V1
    python -m moflow_objectives.train_teacher --variant F3 --init-checkpoint <alter Teacher>/models/checkpoint_best.pt

Alles Übrige entspricht dem alten Teacher: Eingabekonfiguration ``configs/teacher_bi2009_base.yml``
und dieselben Schalter wie ``src/run_experiment.teacher_cmd``. Weitere Optionen von
``moflow_official/fm_juelich.py`` lassen sich nach ``--`` anhängen.

Vor dem Training wird geprüft: Datendateien (SHA-256) wie bei der Kalibrierung, harte
Kontaktgrenze aus den Trainingsdaten neu gemessen, Normierung gleich, Startcheckpoint
der Feinabstimmung unverändert. Weicht etwas ab, bricht der Lauf ab.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from . import MOFLOW, ROOT

import git  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

import fm_juelich  # noqa: E402  (liegt über MOFLOW im Suchpfad)
from models.backbone_juelich import JuelichMotionTransformer  # noqa: E402

from .flow_matcher import ObjectiveFlowMatcher  # noqa: E402
from .losses import anchor_nearest_neighbour  # noqa: E402
from .trainer import ObjectiveTrainer  # noqa: E402
from .variants import VARIANTS, variant_config  # noqa: E402
from .walls import attach_walls, measure_wall_bands  # noqa: E402

PACKAGE = Path(__file__).resolve().parent
RUN_INFO = "objective_run.json"
RADIUS_TOLERANCE_M = 1e-4  # von Hand gesetzt: Rundung der gespeicherten Kontaktgrenze
NORMALIZATION_TOLERANCE = 1e-5  # von Hand gesetzt: Rundung der gespeicherten Normierung
WALL_TOLERANCE_M = 1e-4  # von Hand gesetzt: Rundung der gespeicherten Wandgeometrie
STEP_STD_FLOOR_M = 1e-3  # von Hand gesetzt: untere Grenze der Streuung je Schritt (nie durch fast null teilen)
STEP_STD_DIGITS = 5  # von Hand gesetzt: Nachkommastellen von flow_step_std in der Konfiguration


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    parser.add_argument("--output-root", default="outputs/moflow_objectives/bi2009")
    parser.add_argument("--data-dir", default="data/interim/moflow_bi2009")
    parser.add_argument("--subset", default="bi2009")
    parser.add_argument("--base-config", default=str(PACKAGE / "configs" / "teacher_bi2009_base.yml"))
    parser.add_argument("--calibration", default=str(PACKAGE / "configs" / "calibration_bi2009.json"))
    parser.add_argument("--init-checkpoint", help="Start der F- und W-Varianten; Standard: Teacher der Kalibrierung")
    parser.add_argument("--wall-calibration", default=str(PACKAGE / "configs" / "calibration_bi2009_wall.json"),
                        help="Wandlage, Gewicht und Start-Teacher der W-Varianten (calibrate_wall)")
    parser.add_argument("--epochs", type=int, help="Standard: aus der Variante")
    parser.add_argument("--lr", type=float, help="Standard: aus der Variante")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--checkpoint-frequency", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu"), default="auto")
    parser.add_argument("--max-train-scenes", type=int, help="nur für Probeläufe")
    parser.add_argument("--max-eval-scenes", type=int, help="nur für Probeläufe")
    parser.add_argument("--allow-other-data", action="store_true",
                        help="andere Datendateien als bei der Kalibrierung zulassen (Gewichte dann neu kalibrieren)")
    parser.add_argument("--dry-run", action="store_true", help="nur Konfiguration schreiben und Befehl zeigen")
    args, passthrough = parser.parse_known_args(argv)
    return args, [value for value in passthrough if value != "--"]


def project_path(value) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def data_hashes(data_dir: Path, subset: str) -> dict[str, str]:
    return {split: sha256(data_dir / "original" / subset / f"{subset}_{split}.pkl")
            for split in ("train", "val", "test")}


def fm_arguments(args, variant, config_path: Path, data_dir: Path, epochs: int, lr: float, passthrough,
                 flow_scale: tuple[float, float] | None = None) -> list[str]:
    """Dieselben Schalter wie ``src/run_experiment.teacher_cmd`` für den alten Teacher.

    Echtes Flow Matching (``single_draw``) braucht unabhängiges Rauschen (kein ``--tied_noise``) und
    bekommt Streuung und Zeitmitte aus den Daten (``measure_flow_scale``).
    """
    if variant.single_draw and flow_scale is None:
        raise ValueError(f"Variante {variant.name} braucht die gemessene Streuung der Zukunft")
    single = ([] if not variant.single_draw else
              ["--sigma_data", f"{flow_scale[0]:.4f}", "--logit_norm_mean", f"{flow_scale[1]:.4f}"])
    return [
        "--cfg", str(config_path), "--exp", variant.name, "--subset", args.subset, "--data_dir", str(data_dir),
        "--epochs", str(epochs), "--batch_size", str(args.batch_size), "--init_lr", str(lr),
        "--checkpt_freq", str(args.checkpoint_frequency), "--fix_random_seed", "--seed", str(args.seed),
        "--num_workers", str(args.num_workers), *([] if variant.single_draw else ["--tied_noise"]),
        "--fm_in_scaling", "--sampling_steps", "10",
        "--loss_nn_mode", "scene" if variant.single_draw else "both", "--loss_reg_reduction", "mean",
        *([] if variant.xt_dropout else ["--drop_method", "None"]), *single, *passthrough,
    ]


def measure_flow_scale(base: dict, data_dir: Path, subset: str) -> tuple[float, float]:
    """Streuung σ der normierten Zukunft im Trainingssplit und die dazu passende Mitte der Trainingszeiten.

    Das Rauschen im Flow hat Streuung 1, und x_t = t·x1 + (1 − t)·Rauschen. Signal und Rauschen sind
    gleich groß bei t/(1 − t) = 1/σ, also bei logit(t) = ln(1/σ). Dorthin kommt die Mitte der
    logit-normalen Zeitverteilung (bisher −0,5 von Hand; damit lagen nur rund 8 % der Zeiten dort, wo x_t
    mehr Signal als Rauschen ist). σ: Wurzel aus dem Mittel der Varianzen von x und y.
    """
    from data.dataloader_juelich import JuelichDataset
    from easydict import EasyDict

    cfg = EasyDict({**base, "data_norm": "min_max"})
    train = JuelichDataset(cfg=cfg, training=True, split="train", data_dir=str(data_dir), subset=subset)
    points = torch.cat([scene["fut_traj"][scene["future_valid_mask"]] for scene in train.scenes]).double()
    sigma = float(points.var(dim=0, unbiased=False).mean().sqrt())
    return sigma, math.log(1.0 / sigma)


def measure_step_std(base: dict, data_dir: Path, subset: str) -> tuple[list[list[float]], tuple[float, float]]:
    """D2: Streuung der Zukunft je Schritt und Achse im Trainingssplit, dazu σ und Zeitmitte im skalierten Raum.

    Streuung als RMS in Metern über alle bekannten Punkte, ohne Mittelwert abzuziehen: Das Rauschen im Fluss
    liegt um null, und RMS 1 heißt dann, dass Signal und Rauschen je Schritt und Achse gleich groß sind.
    σ und Zeitmitte ln(1/σ) danach wie in ``measure_flow_scale``, aber mit den gerundeten Werten, die das
    Training benutzt. Nur ``train`` wird gelesen.
    """
    from data.dataloader_juelich import JuelichDataset
    from easydict import EasyDict

    cfg = EasyDict({**base, "data_norm": "min_max"})
    train = JuelichDataset(cfg=cfg, training=True, split="train", data_dir=str(data_dir), subset=subset)
    steps = int(base["future_frames"])
    square = torch.zeros(steps, 2, dtype=torch.float64)
    count = torch.zeros(steps, 1, dtype=torch.float64)
    for scene in train.scenes:
        future = scene["fut_traj_original_scale"][..., :2].double()
        valid = scene["future_valid_mask"].bool()
        square += torch.where(valid[..., None], future, torch.zeros_like(future)).square().sum(dim=0)
        count += valid.sum(dim=0).double()[:, None]
    if bool((count == 0).any()):
        raise SystemExit("Streuung je Schritt: ein Zukunftsschritt hat in train keinen bekannten Punkt")
    rms = (square / count).sqrt().clamp_min(STEP_STD_FLOOR_M)
    step_std = [[round(float(value), STEP_STD_DIGITS) for value in row] for row in rms]
    scale = torch.tensor(step_std, dtype=torch.float64)
    points = torch.cat([(scene["fut_traj_original_scale"][..., :2].double() / scale)[scene["future_valid_mask"].bool()]
                        for scene in train.scenes])
    sigma = float(points.var(dim=0, unbiased=False).mean().sqrt())
    return step_std, (sigma, math.log(1.0 / sigma))


def backup_with_objectives(original):
    """Alte Codesicherung plus Kopie dieses Pakets in den Laufordner."""
    def backup(cfg, logger):
        try:
            original(cfg, logger=logger)
        except (git.exc.GitError, OSError) as error:
            logger.warning(f"Sicherung von moflow_official übersprungen: {error!r}")
        target = Path(cfg.cfg_dir) / "code_backup_objectives"
        shutil.rmtree(target, ignore_errors=True)
        shutil.copytree(PACKAGE, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    return backup


def check_scales(dataset, cfg, calibration: dict, logger) -> float:
    """Kontaktgrenze und Normierung der Trainingsdaten gegen die Kalibrierung prüfen."""
    radius = float(torch.quantile(anchor_nearest_neighbour(dataset.scenes), 0.01))
    expected = float(calibration["contact_radius_m"])
    if abs(radius - expected) > RADIUS_TOLERANCE_M:
        raise SystemExit(f"Kontaktgrenze der Daten {radius:.5f} m, Kalibrierung {expected:.5f} m: bitte neu kalibrieren")
    for key, values in calibration["normalization"].items():
        actual = torch.as_tensor(getattr(cfg, key), dtype=torch.float64)
        if not torch.allclose(actual, torch.as_tensor(values, dtype=torch.float64), atol=NORMALIZATION_TOLERANCE):
            raise SystemExit(f"Normierung {key} weicht von der Kalibrierung ab: {actual.tolist()} gegen {values}")
    logger.info(f"Kontaktgrenze aus den Trainingsdaten (1-%-Quantil nächster Nachbar): {radius:.4f} m")
    return radius


def check_walls(dataset, wall_calibration: dict, logger) -> dict:
    """Wandgeometrie der Trainingsdaten neu messen und gegen die Wand-Kalibrierung prüfen."""
    bands = measure_wall_bands(dataset.scenes)
    stored = wall_calibration["walls"]
    if sorted(bands) != sorted(stored):
        raise SystemExit(f"Gangbreiten {sorted(bands)} passen nicht zur Wand-Kalibrierung {sorted(stored)}")
    for key, band in bands.items():
        for name in ("x_min", "x_max", "edge_low", "edge_high", "width_m"):
            if abs(getattr(band, name) - float(stored[key][name])) > WALL_TOLERANCE_M:
                raise SystemExit(f"Wand {key} m, {name}: Daten {getattr(band, name):.4f}, Kalibrierung {stored[key][name]}")
        logger.info(f"Wand {key} m: Bereich x {band.x_min:+.2f} … {band.x_max:+.2f} m, Randlinien "
                    f"{band.edge_low:.3f} / {band.edge_high:.3f} m ({band.points} echte Punkte)")
    return bands


def limit(loader: DataLoader, max_scenes: int | None, shuffle: bool) -> DataLoader:
    """Nur für Probeläufe: ``max_scenes`` gleichmäßig über den Split verteilte Szenen.

    Gleichmäßig statt der ersten, weil Szenen am Aufnahmebeginn oft keine Zielpersonen haben.
    """
    if not max_scenes or len(loader.dataset) <= max_scenes:
        return loader
    indices = torch.linspace(0, len(loader.dataset) - 1, max_scenes).round().long().unique().tolist()
    return DataLoader(Subset(loader.dataset, indices), batch_size=loader.batch_size, shuffle=shuffle,
                      num_workers=loader.num_workers, collate_fn=loader.collate_fn, pin_memory=loader.pin_memory)


def git_state() -> dict:
    try:
        repo = git.Repo(ROOT, search_parent_directories=True)
        return {"commit": repo.head.object.hexsha,
                "status": repo.git.status("--short", "--", "moflow_objectives", "moflow_official")}
    except (git.exc.GitError, OSError, ValueError) as error:
        return {"error": repr(error)}


def main(argv=None) -> None:
    args, passthrough = parse_args(argv)
    variant = VARIANTS[args.variant]
    calibration_path = project_path(args.calibration)
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    epochs = args.epochs or variant.epochs
    lr = args.lr or variant.lr
    if epochs < 2:
        raise SystemExit("Mindestens 2 Epochen: der Lernratenplan braucht Aufwärmphase und Abklingen")
    data_dir = project_path(args.data_dir)
    output_root = project_path(args.output_root)

    hashes = data_hashes(data_dir, args.subset)
    if hashes != calibration["data"]["sha256"] and not args.allow_other_data:
        raise SystemExit(f"Datendateien weichen von der Kalibrierung ab:\n{json.dumps(hashes, indent=2)}")
    wall_calibration = None
    if variant.wall:
        wall_calibration = json.loads(project_path(args.wall_calibration).read_text(encoding="utf-8"))
        if hashes != wall_calibration["data"]["sha256"] and not args.allow_other_data:
            raise SystemExit("Datendateien weichen von der Wand-Kalibrierung ab")
    init = None
    if variant.start:
        if wall_calibration is None:
            raise SystemExit(f"Variante {variant.name} startet aus {variant.start}, braucht aber die Wand-Kalibrierung")
        init = project_path(args.init_checkpoint or wall_calibration["init_checkpoint"]["path"])
        if sha256(init) != wall_calibration["init_checkpoint"]["sha256"]:
            raise SystemExit(f"Startcheckpoint {init} ist nicht der kalibrierte {variant.start}")
    elif variant.finetune:
        init = project_path(args.init_checkpoint or calibration["init_checkpoint"]["path"])
        if sha256(init) != calibration["init_checkpoint"]["sha256"]:
            raise SystemExit(f"Startcheckpoint {init} ist nicht der kalibrierte alte Teacher")

    base = yaml.safe_load(project_path(args.base_config).read_text(encoding="utf-8"))
    # D2: Streuung je Schritt vor dem Schreiben der Konfiguration (steht dort unter OBJECTIVE.flow_step_std).
    step_std, step_flow_scale = (measure_step_std(base, data_dir, args.subset) if variant.per_step_flow
                                 else (None, None))
    config = variant_config(base, variant, calibration, epochs=epochs, lr=lr, results_root=str(output_root),
                            wall_calibration=wall_calibration, flow_step_std=step_std)
    config_path = output_root / "configs" / f"teacher_{variant.name}.yml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(config, sort_keys=True, allow_unicode=True), encoding="utf-8")
    if variant.per_step_flow:
        flow_scale = step_flow_scale
    else:
        flow_scale = measure_flow_scale(base, data_dir, args.subset) if variant.single_draw else None
    fm_args = fm_arguments(args, variant, config_path, data_dir, epochs, lr, passthrough, flow_scale)
    if args.dry_run:
        print(f"Konfiguration: {config_path}")
        print("fm_juelich-Argumente:", " ".join(fm_args))
        return

    if args.device == "cpu":
        os.environ["ACCELERATE_USE_CPU"] = "true"
        fm_juelich.pick_device = lambda: "cpu"
    saved_argv = sys.argv
    sys.argv = [str(MOFLOW / "fm_juelich.py"), *fm_args]
    try:
        fm = fm_juelich.parse_config()
    finally:
        sys.argv = saved_argv
    fm_juelich.back_up_code_git = backup_with_objectives(fm_juelich.back_up_code_git)

    cfg, logger, tb_log = fm_juelich.init_basics(fm)
    train_loader, val_loader, test_loader = fm_juelich.build_data_loader(cfg, fm)
    radius = check_scales(train_loader.dataset, cfg, calibration, logger)
    train_loader = limit(train_loader, args.max_train_scenes, shuffle=True)
    val_loader = limit(val_loader, args.max_eval_scenes, shuffle=False)
    test_loader = limit(test_loader, args.max_eval_scenes, shuffle=False)
    bands = None
    if variant.wall:
        bands = check_walls(train_loader.dataset if not hasattr(train_loader.dataset, "dataset")
                            else train_loader.dataset.dataset, wall_calibration, logger)
        for name, loader in (("Training", train_loader), ("Validierung", val_loader), ("Test", test_loader)):
            logger.info(f"Wandtabelle {name}: {attach_walls(loader, bands)} Szenen mit Wand")

    model = JuelichMotionTransformer(model_config=cfg.MODEL, logger=logger, config=cfg)
    denoiser = ObjectiveFlowMatcher(cfg, model, logger=logger)
    accumulate = int(cfg.get("gradient_accumulate_every", 1))
    trainer = ObjectiveTrainer(cfg, denoiser, train_loader, test_loader, val_loader=val_loader, tb_log=tb_log,
                               logger=logger, gradient_accumulate_every=accumulate, ema_decay=0.995,
                               ema_update_every=1)
    start = trainer.load_initial_weights(init) if init is not None else None

    info_path = Path(cfg.cfg_dir) / RUN_INFO
    upload_info = MOFLOW.parent / "upload_info.txt"
    info = {
        "format": "moflow_objectives_run/v1",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "variant": asdict(variant),
        "objective": denoiser.settings.to_dict(),
        "loss_weights": {key: float(value) for key, value in cfg.OPTIMIZATION.LOSS_WEIGHTS.items()},
        "epochs": epochs, "lr": lr, "seed": args.seed, "batch_size": args.batch_size,
        "gradient_accumulate_every": accumulate, "effective_batch_size": args.batch_size * accumulate,
        "optimizer_steps": trainer.train_num_steps, "use_ema_eval": trainer.use_ema_eval,
        "measured_contact_radius_m": radius,
        "flow_scale": None if flow_scale is None else {"sigma_data": flow_scale[0], "logit_norm_mean": flow_scale[1],
                                                       "logit_norm_std": float(cfg.get("logit_norm_std", 1.5)),
                                                       "space": "je Schritt skaliert" if variant.per_step_flow
                                                       else "min_max",
                                                       # D3: t-Gewichtung und ihre feste Normierung Z
                                                       **({"flow_time_eps": denoiser.settings.flow_time_eps,
                                                           "flow_time_norm": round(denoiser.flow_time_norm, 6)}
                                                          if denoiser.settings.flow_time_eps > 0 else {})},
        "flow_step_std": step_std,
        "motion_decoder": {key: value for key, value in cfg.MODEL.MOTION_DECODER.items()},
        "data": {"dir": str(data_dir), "subset": args.subset, "sha256": hashes},
        "calibration": {"file": str(calibration_path), "sha256": sha256(calibration_path)},
        "init_checkpoint": None if init is None else {"path": str(init), "sha256": sha256(init), **start},
        "walls": None if bands is None else {key: band.to_dict() for key, band in bands.items()},
        "wall_calibration": None if wall_calibration is None else {
            "file": str(project_path(args.wall_calibration)), "sha256": sha256(project_path(args.wall_calibration))},
        "probe_limits": {"max_train_scenes": args.max_train_scenes, "max_eval_scenes": args.max_eval_scenes},
        "moflow_official": str(MOFLOW),
        "upload_info": upload_info.read_text(encoding="utf-8") if upload_info.is_file() else None,
        "git": git_state(),
        "command": [sys.executable, "-m", "moflow_objectives.train_teacher", *(argv or sys.argv[1:])],
        "fm_juelich_arguments": fm_args,
        "python": platform.python_version(), "torch": torch.__version__, "device": str(cfg.device),
    }
    info_path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    terms = ", ".join(denoiser.settings.active) or "keine (altes Ziel)"
    logger.info(f"Variante {variant.name}: {variant.description}. Neue Terme: {terms}.")
    logger.info(f"Lernschritte {trainer.train_num_steps} ({trainer.steps_per_epoch} je Epoche, je {accumulate} "
                f"Batches à {args.batch_size} Szenen), Auswertung mit {'EMA' if trainer.use_ema_eval else 'rohen'} "
                "Gewichten")
    if flow_scale is not None:
        logger.info(f"Fluss: sigma_data {flow_scale[0]:.4f}, Zeitmitte {flow_scale[1]:.4f}, "
                    f"Raum {'je Schritt skaliert' if variant.per_step_flow else 'min_max'}")
    if denoiser.settings.pair_rel_weight > 0.0:
        logger.info(
            f"Paar-Relativvektor-Verlust (kausal, CVM): Gewicht {denoiser.settings.pair_rel_weight:.3f}, "
            f"Breite {denoiser.settings.pair_rel_bandwidth_m:.2f} m, Radius {denoiser.settings.pair_rel_radius_m:.2f} m"
        )
    if denoiser.settings.flow_time_eps > 0.0:
        logger.info(
            f"Fluss-Zeitgewichtung: eps {denoiser.settings.flow_time_eps:.3f}, "
            f"Normierung Z = {denoiser.flow_time_norm:.4f}"
        )
    if init is not None:
        logger.info(f"Feinabstimmung ab {init} (alter Schritt {start['step']}), {epochs} Epochen, Lernrate {lr}")

    trainer.train()
    info["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if torch.cuda.is_available():
        # Höchster belegter GPU-Speicher des Laufs (Grundlage für das 12-GB-Budget späterer Läufe).
        info["cuda_max_memory_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
        info["cuda_max_memory_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 3)
    info_path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"Fertig: {cfg.cfg_dir}")


if __name__ == "__main__":
    main()
