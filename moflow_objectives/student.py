"""Student (IMLE, ein Schritt) aus einem Teacher des neuen Trainingsziels destillieren.

Vom Projektordner aus, für D1 zum Beispiel, zwei Aufrufe nacheinander (gleiche Argumente, anderer ``--step``):

    python -m moflow_objectives.student --step samples \\
        --teacher-run outputs/moflow_objectives/bi2009_d1_20261113/teacher_D1 \\
        --output-root outputs/moflow_objectives/student_d1_20261115 \\
        --imle-data-dir data/interim/moflow_bi2009_student_d1_20261115
    python -m moflow_objectives.student --step train …

``samples``: Der Teacher zieht mit seinem eigenen Sampler (``ObjectiveFlowMatcher.sample``; bei D1 20 unabhängige
Ziehungen) für jede Trainingsszene 20 Zukünfte. Das macht der unveränderte ``Trainer.test`` auf dem Trainingssplit,
genau wie ``eval_juelich.py --eval_on_train --save_samples`` beim alten Student, nur mit dem Teacher des neuen Ziels.
Die Dateien kommen in einen eigenen Datenordner (``<imle-data-dir>/imle/<subset>/``, die Rohdaten dort nur
verlinkt). Teacher-Lauf und ``data/interim/moflow_bi2009`` bleiben unberührt; ein belegter Zielordner bricht ab.

``train``: ``imle_juelich.py`` mit dem Rezept des alten Students (50 Epochen, Lernrate 1e-4, Seed 42, Kontext und
passende Decoder-Gewichte des Teachers als Start) und ``--base-config`` (Standard ``configs/student_bi2009_base.yml``),
dort ohne Kollisions- und Abstandsregel (Entscheidung 12.11.). Batchgröße und Zahl der Kandidaten M kommen aus
``--base-config`` (``train_batch_size``, ``num_to_gen``; fehlt ein Eintrag, gilt wie beim alten Student 2 bzw. 8);
ein ausdrücklicher Schalter geht vor. Beide Schritte schreiben in ``student_run.json``.

Student v2 (27.11., aus Teacher D2 oder D2a): ``--base-config moflow_objectives/configs/student_bi2009_v2.yml``
(Decoder v2, eigenes Rauschen je Zukunft, M = 16, Batch 1 mit 4 gesammelten Schritten, EMA-Auswertung) und
``--checkpoint best_avg`` oder ``last``, je nach gewähltem Teacher-Checkpoint. Vor beiden Schritten, auch mit
``--dry-run``, prüft ``match_teacher``, ob Teacher und ``--base-config`` dieselbe Architektur beschreiben. Sonst
übernähme der Student die Decoder-Gewichte nicht, und ``imle_juelich.build_network`` warnte nur.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import MOFLOW

import yaml  # noqa: E402

from .train_teacher import backup_with_objectives, data_hashes, git_state, limit, project_path, sha256  # noqa: E402

PACKAGE = Path(__file__).resolve().parent
RUN_INFO = "student_run.json"
SAMPLE_PATTERN = "denoising_samples_train_batch_*.pkl"
SPLITS = ("train", "val", "test")
RULE_WEIGHTS = ("loss_collision_weight", "loss_diversity_weight")  # beim alten Student 0,5 und 0,02
OLD_BATCH_SIZE, OLD_NUM_TO_GEN = 2, 8  # alter Student, wenn --base-config keinen Eintrag hat
# Abgleich Teacher und Student (27.11.): alles, was festlegt, wie die übernommenen Gewichte gemeint sind.
MATCHED_MODEL = ("CONTEXT_ENCODER", "MOTION_DECODER", "NUM_PROPOSED_QUERY", "MODEL_OUT_DIM")
MATCHED_TOP = ("past_frames", "future_frames", "target_dt", "denoising_head_preds", "k_preds")
MEMORY_ONLY = ("SOCIAL_CHECKPOINT",)  # Paarrechnung im Rückwärtsschritt neu rechnen: nur Speicher, gleiche Gewichte
V2_CONFIG = "moflow_objectives/configs/student_bi2009_v2.yml"
# Speicher (27.11.): Spitzenbedarf eines Trainingsschritts je Szene und Kandidat bei 143 Personen (dichteste
# bi2009-Trainingsszene), gemessen auf der CPU über alle lebenden Tensoren, auch beim Neu-Rechnen im
# Rückwärtsschritt (outputs/moflow_student_v2_bau/messungen/student_peak_cpu.jsonl). Dazu kommen 1,5 GiB für CUDA,
# Gewichte, AdamW, EMA und Verschnitt; eine 12-GB-Karte gilt bis 10,5 GiB als sicher (beides Rückmeldung Gemini 27.11.).
PEAK_GIB_PER_ROW = {"v1": 1.0, "v2": 0.69, "v2 ohne Checkpointing": 2.25}
CARD_EXTRA_GIB, SMALL_CARD_GIB = 1.5, 10.5


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--step", required=True, choices=("samples", "train"))
    parser.add_argument("--teacher-run", required=True,
                        help="Teacher-Lauf: Ordner teacher_<Variante> oder der Laufordner darin")
    parser.add_argument("--checkpoint", choices=("last", "best", "best_avg"), default="last",
                        help="Teacher-Gewichte (Standard last, wie im Endvergleich; best_avg: kleinster val JADE_avg)")
    parser.add_argument("--expect-teacher-sha", help="Abbruch, wenn der Teacher-Checkpoint eine andere SHA-256 hat")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--imle-data-dir", required=True,
                        help="eigener Datenordner für die Teacher-Ziele (nicht der Ordner der Rohdaten)")
    parser.add_argument("--data-dir", default="data/interim/moflow_bi2009",
                        help="Rohdaten: original/<subset>/<subset>_<split>.pkl")
    parser.add_argument("--subset", default="bi2009")
    parser.add_argument("--calibration", default=str(PACKAGE / "configs" / "calibration_bi2009.json"),
                        help="Prüfsummen der Datendateien")
    parser.add_argument("--allow-other-data", action="store_true")
    parser.add_argument("--base-config", default=str(PACKAGE / "configs" / "student_bi2009_base.yml"))
    parser.add_argument("--name", help="Kurzname in den Ordnernamen (Standard: Variante des Teachers, z. B. D1)")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int,
                        help="Szenen je Stapel (Standard: train_batch_size aus --base-config, sonst 2)")
    parser.add_argument("--num-to-gen", type=int,
                        help="Kandidaten M je Szene im IMLE-Verlust (Standard: num_to_gen aus --base-config, sonst 8)")
    parser.add_argument("--checkpoint-frequency", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu"), default="auto")
    parser.add_argument("--max-train-scenes", type=int,
                        help="nur für Probeläufe: Ziele für so viele Szenen (der Student braucht alle)")
    parser.add_argument("--dry-run", action="store_true", help="nur prüfen und den Plan zeigen")
    return parser.parse_args(argv)


def teacher_files(run: Path, checkpoint: str) -> tuple[Path, Path]:
    """Konfiguration (``*_updated.yml``) und Gewichte des Teachers."""
    configs = sorted(run.glob("*_updated.yml")) or sorted(run.glob("*/*_updated.yml"))
    if len(configs) != 1:
        found = [str(path) for path in configs] or "keine"
        raise SystemExit(f"Erwartet genau eine *_updated.yml in {run} oder eine Ebene darunter, gefunden: {found}")
    weights = configs[0].parent / "models" / f"checkpoint_{checkpoint}.pt"
    if not weights.is_file():
        raise SystemExit(f"Teacher-Checkpoint fehlt: {weights}")
    return configs[0], weights


def teacher_name(config: Path) -> str:
    """``teacher_D1_updated.yml`` → ``D1``."""
    stem = config.name.removesuffix("_updated.yml")
    return stem.removeprefix("teacher_") or stem


def layout(output_root: Path, imle_data_dir: Path, subset: str, name: str) -> dict[str, Path]:
    return {"work": output_root / f"teacher_samples_{name}",
            "imle": imle_data_dir / "imle" / subset,
            "original": imle_data_dir / "original" / subset,
            "config": output_root / "configs" / f"student_{name}.yml",
            "student": output_root / f"student_{name}",
            "info": output_root / RUN_INFO}


def student_config(base: dict, output_root: Path) -> dict:
    config = copy.deepcopy(base)
    config["results_root_dir"] = str(output_root)
    return config


def resolve_from_config(args, base: dict) -> None:
    """Batchgröße und M aus ``--base-config``, wenn kein Schalter sie setzt (fehlt der Eintrag: alter Student)."""
    if args.batch_size is None:
        args.batch_size = int(base.get("train_batch_size", OLD_BATCH_SIZE))
    if args.num_to_gen is None:
        args.num_to_gen = int(base.get("num_to_gen", OLD_NUM_TO_GEN))


def settings(args) -> dict:
    """Die Einstellungen, mit denen dieser Aufruf rechnet (für ``student_run.json`` und ``--dry-run``)."""
    return {"base_config": str(project_path(args.base_config)), "checkpoint": args.checkpoint,
            "batch_size": args.batch_size, "num_to_gen": args.num_to_gen, "epochs": args.epochs, "lr": args.lr}


def _same(teacher, student) -> bool:
    if isinstance(teacher, bool) or isinstance(student, bool):
        return type(teacher) is type(student) and teacher == student
    if isinstance(teacher, (int, float)) and isinstance(student, (int, float)):
        # 4.8 gegen 4.800000000000001 (TTC_HORIZON_S) ist derselbe Wert
        return math.isclose(teacher, student, rel_tol=1e-9, abs_tol=1e-9)
    return teacher == student


def _differences(teacher, student, path: str, skip=()) -> list[str]:
    if isinstance(teacher, dict) and isinstance(student, dict):
        lines = []
        for key in sorted(set(teacher) | set(student), key=str):
            if key not in skip:
                lines += _differences(teacher.get(key, "<fehlt>"), student.get(key, "<fehlt>"), f"{path}.{key}")
        return lines
    return [] if _same(teacher, student) else [f"{path}: Teacher {teacher!r}, Student {student!r}"]


def effective_settings(config: dict, *, student: bool) -> dict:
    """Einstellungen, die bestimmen, was die Gewichte sehen, mit dem Wert, den der Lauf auch ohne Eintrag hat."""
    values = {"normalize_context": bool(config.get("normalize_context", config.get("NORMALIZE_CONTEXT", False))),
              "data_norm": config.get("data_norm", "min_max"), "rotate": bool(config.get("rotate", False)),
              "MODEL.USE_PRE_NORM": bool((config.get("MODEL") or {}).get("USE_PRE_NORM", False))}
    if student:  # setzt imle_juelich.py aus seinen Schaltern, und student.py übergibt keinen davon
        values.update({"data_norm": "min_max", "rotate": False, "MODEL.USE_PRE_NORM": False})
    return values


def match_teacher(teacher: dict, base: dict, subset: str) -> list[str]:
    """Unterschiede zwischen der ``*_updated.yml`` des Teachers und ``--base-config`` (leer: passt).

    ``imle_juelich.build_network`` übernimmt nur Decoder-Gewichte gleicher Form und warnt bei den übrigen nur; mit
    der falschen Konfiguration lernte der Student seinen Decoder stillschweigend von vorn (Bauplan 26.11., Falle 5).
    Nicht verglichen: ``SOCIAL_CHECKPOINT`` (nur Speicher), ``PER_MODE_NOISE`` (nur beim Student), ``DROPOUT`` und
    ``NUM_LAYERS`` (ergänzt der Teacher-Lauf in ``MODEL``, beide ungenutzt).
    """
    teacher_model, student_model = teacher.get("MODEL") or {}, base.get("MODEL") or {}
    lines = []
    for key in MATCHED_MODEL:
        skip = MEMORY_ONLY if key == "MOTION_DECODER" else ()
        lines += _differences(teacher_model.get(key, "<fehlt>"), student_model.get(key, "<fehlt>"), f"MODEL.{key}",
                              skip)
    for key in MATCHED_TOP:
        lines += _differences(teacher.get(key, "<fehlt>"), base.get(key, "<fehlt>"), key)
    ours, theirs = effective_settings(base, student=True), effective_settings(teacher, student=False)
    lines += [f"{key}: Teacher {theirs[key]!r}, Student {ours[key]!r}"
              for key in ours if not _same(theirs[key], ours[key])]
    if teacher.get("subset") not in (None, subset):
        lines.append(f"subset: Teacher {teacher['subset']!r}, Student {subset!r} (--subset)")
    return lines


def memory_estimate_gib(base: dict, batch_size: int, num_to_gen: int) -> tuple[float, str]:
    """Geschätzter Kartenspeicher eines Trainingsschritts bei 143 Personen (bi2009) und welcher Decoder."""
    decoder = (base.get("MODEL") or {}).get("MOTION_DECODER") or {}
    if not decoder.get("LOCAL_PAIR_ATTENTION"):
        kind = "v1"
    else:
        kind = "v2" if decoder.get("SOCIAL_CHECKPOINT") else "v2 ohne Checkpointing"
    return batch_size * num_to_gen * PEAK_GIB_PER_ROW[kind] + CARD_EXTRA_GIB, kind


def cuda_peak() -> dict | None:
    """Höchster Kartenspeicher dieses Prozesses (Speicherprüfung Student v2, 27.11.); ohne CUDA None."""
    import torch

    if not torch.cuda.is_available():
        return None
    gib = 2**30
    return {"device": torch.cuda.get_device_name(),
            "total_gib": round(torch.cuda.get_device_properties(0).total_memory / gib, 1),
            "max_allocated_gib": round(torch.cuda.max_memory_allocated() / gib, 2),
            "max_reserved_gib": round(torch.cuda.max_memory_reserved() / gib, 2)}


def student_arguments(args, config_path: Path, imle_data_dir: Path, teacher_weights: Path, name: str) -> list[str]:
    """Schalter für ``imle_juelich.py`` wie ``src/run_experiment.student_cmd`` beim alten Student."""
    # Ohne main() (z. B. im Test) gelten für fehlende Werte die des alten Students.
    batch_size = OLD_BATCH_SIZE if args.batch_size is None else args.batch_size
    num_to_gen = OLD_NUM_TO_GEN if args.num_to_gen is None else args.num_to_gen
    return ["--cfg", str(config_path), "--exp", f"student_{name}", "--subset", args.subset,
            "--data_dir", str(imle_data_dir), "--epochs", str(args.epochs), "--batch_size", str(batch_size),
            "--init_lr", str(args.lr), "--checkpt_freq", str(args.checkpoint_frequency), "--fix_random_seed",
            "--seed", str(args.seed), "--load_pretrained", "--ckpt_path", str(teacher_weights),
            "--num_to_gen", str(num_to_gen), "--loss_reg_reduction", "mean",
            "--num_workers", str(args.num_workers)]


def link_original_data(data_dir: Path, target: Path, subset: str) -> None:
    """Rohdaten in den eigenen Datenordner verlinken; vorhandene Einträge müssen auf dieselben Dateien zeigen."""
    target.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        source = (data_dir / "original" / subset / f"{subset}_{split}.pkl").resolve()
        link = target / source.name
        if link.is_symlink() or link.exists():
            if link.resolve() != source:
                raise SystemExit(f"{link} zeigt nicht auf {source}: anderen --imle-data-dir wählen")
            continue
        link.symlink_to(source)


def occupied(path: Path) -> bool:
    return path.exists() and (not path.is_dir() or any(path.iterdir()))


def read_info(path: Path) -> dict:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"format": "moflow_objectives_student/v1"}


def write_info(path: Path, info: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def use_cpu(module) -> None:
    os.environ["ACCELERATE_USE_CPU"] = "true"
    module.pick_device = lambda: "cpu"


def make_samples(args, paths, teacher_config: Path, teacher_weights: Path, data_dir: Path, info: dict) -> None:
    """Schritt 1: Teacher-Ziele für jede Trainingsszene, mit dem Sampler des Teachers."""
    import eval_juelich
    from models.backbone_juelich import JuelichMotionTransformer
    from trainer.denoising_model_trainers import Trainer

    from .flow_matcher import ObjectiveFlowMatcher

    work = paths["work"]
    steps = int(yaml.safe_load(teacher_config.read_text(encoding="utf-8"))["sampling_steps"])
    (work / "models").mkdir(parents=True)
    shutil.copy2(teacher_config, work / teacher_config.name)
    link = work / "models" / teacher_weights.name
    link.symlink_to(teacher_weights.resolve())
    eval_args = ["--ckpt_path", str(link), "--subset", args.subset, "--data_dir", str(data_dir),
                 "--sampling_steps", str(steps), "--batch_size", str(args.batch_size), "--save_samples",
                 "--max_saved_sample_batches", "0", "--eval_on_train", "--fix_random_seed", "--seed", str(args.seed),
                 "--num_workers", str(args.num_workers)]
    info["samples"] = {"started": now(), "work_dir": str(work), "imle_dir": str(paths["imle"]),
                       "sampler": "ObjectiveFlowMatcher.sample", "sampling_steps": steps,
                       "max_train_scenes": args.max_train_scenes, "eval_juelich_arguments": eval_args}
    write_info(paths["info"], info)

    if args.device == "cpu":
        use_cpu(eval_juelich)
    saved_argv = sys.argv
    sys.argv = [str(MOFLOW / "eval_juelich.py"), *eval_args]
    try:
        evaluation = eval_juelich.parse_config()
    finally:
        sys.argv = saved_argv
    cfg, logger, tb_log = eval_juelich.init_basics(evaluation)
    train_loader, test_loader = eval_juelich.build_data_loader(cfg, evaluation)
    train_loader = limit(train_loader, args.max_train_scenes, shuffle=False)
    model = JuelichMotionTransformer(model_config=cfg.MODEL, logger=logger, config=cfg)
    denoiser = ObjectiveFlowMatcher(cfg, model, logger=logger)
    logger.info(f"Teacher-Ziele mit {type(denoiser).__name__}.sample: {cfg.denoising_head_preds} Zukünfte je Szene, "
                f"{steps} Schritte, Gewichte {teacher_weights} ({info['teacher']['sha256'][:12]})")
    trainer = Trainer(cfg, denoiser, train_loader, test_loader, tb_log=tb_log, logger=logger,
                      gradient_accumulate_every=1, ema_decay=0.995, ema_update_every=1,
                      save_samples=True, max_saved_sample_batches=0)
    trainer.test(mode=args.checkpoint, eval_on_train=True)

    files = sorted((work / "samples").glob(SAMPLE_PATTERN))
    if not files:
        raise SystemExit(f"Keine Teacher-Ziele unter {work / 'samples'}")
    paths["imle"].mkdir(parents=True, exist_ok=True)
    size = 0
    for path in files:
        size += path.stat().st_size
        shutil.move(str(path), paths["imle"] / path.name)
    link.unlink()  # nur der eigene Verweis auf den Teacher; der Teacher-Lauf bleibt, wie er ist
    info["samples"].update({"finished": now(), "files": len(files), "megabytes": round(size / 1e6, 1),
                            "train_scenes": len(train_loader.dataset), "device": str(cfg.device),
                            "cuda_peak": cuda_peak()})
    write_info(paths["info"], info)
    logger.info(f"{len(files)} Dateien ({size / 1e6:.0f} MB) nach {paths['imle']}")


def train_student(args, paths, teacher_weights: Path, imle_data_dir: Path, name: str, info: dict) -> None:
    """Schritt 2: ``imle_juelich.py`` auf den Teacher-Zielen aus Schritt 1."""
    import imle_juelich

    config = student_config(yaml.safe_load(project_path(args.base_config).read_text(encoding="utf-8")),
                            project_path(args.output_root))
    paths["config"].parent.mkdir(parents=True, exist_ok=True)
    paths["config"].write_text(yaml.safe_dump(config, sort_keys=True, allow_unicode=True), encoding="utf-8")
    arguments = student_arguments(args, paths["config"], imle_data_dir, teacher_weights, name)
    info["student"] = {"started": now(), "config": str(paths["config"]),
                       "base_config": {"file": str(project_path(args.base_config)),
                                       "sha256": sha256(project_path(args.base_config))},
                       "rule_weights": {key: float(config.get(key, 0.0)) for key in RULE_WEIGHTS},
                       "batch_size": args.batch_size, "num_to_gen": args.num_to_gen,
                       "imle_juelich_arguments": arguments}
    write_info(paths["info"], info)

    if args.device == "cpu":
        use_cpu(imle_juelich)
    imle_juelich.back_up_code_git = backup_with_objectives(imle_juelich.back_up_code_git)
    saved_argv = sys.argv
    sys.argv = [str(MOFLOW / "imle_juelich.py"), *arguments]
    try:
        imle_juelich.main()
    finally:
        sys.argv = saved_argv
    runs = sorted(paths["student"].glob("*/models/checkpoint_last.pt"))  # den gibt es nach jedem Lauf
    info["student"].update({"finished": now(), "run_dir": str(runs[0].parent.parent) if len(runs) == 1 else None,
                            "cuda_peak": cuda_peak()})
    write_info(paths["info"], info)


def main(argv=None) -> None:
    args = parse_args(argv)
    output_root = project_path(args.output_root)
    data_dir = project_path(args.data_dir)
    imle_data_dir = project_path(args.imle_data_dir)
    if imle_data_dir.resolve() == data_dir.resolve():
        raise SystemExit("--imle-data-dir muss ein eigener Ordner sein, nicht der Ordner der Rohdaten")
    teacher_config, teacher_weights = teacher_files(project_path(args.teacher_run), args.checkpoint)
    base = yaml.safe_load(project_path(args.base_config).read_text(encoding="utf-8"))
    resolve_from_config(args, base)
    differences = match_teacher(yaml.safe_load(teacher_config.read_text(encoding="utf-8")), base, args.subset)
    if differences:
        raise SystemExit(
            f"Teacher {teacher_config} und --base-config {project_path(args.base_config)} beschreiben nicht dasselbe "
            "Modell:\n  " + "\n  ".join(differences) + "\nSo übernähme der Student die Gewichte des Teachers nicht "
            f"vollständig. Für einen Teacher mit Decoder v2 (D2, D2a): --base-config {V2_CONFIG}")
    name = args.name or teacher_name(teacher_config)
    paths = layout(output_root, imle_data_dir, args.subset, name)

    digest = sha256(teacher_weights)
    if args.expect_teacher_sha and digest != args.expect_teacher_sha:
        raise SystemExit(f"Teacher-Checkpoint {teacher_weights} hat SHA-256 {digest}, erwartet {args.expect_teacher_sha}")
    calibration = json.loads(project_path(args.calibration).read_text(encoding="utf-8"))
    hashes = data_hashes(data_dir, args.subset)
    if hashes != calibration["data"]["sha256"] and not args.allow_other_data:
        raise SystemExit(f"Datendateien weichen von der Kalibrierung ab:\n{json.dumps(hashes, indent=2)}")

    info = read_info(paths["info"])
    if args.step == "samples":
        for key, hint in (("work", "--output-root"), ("imle", "--imle-data-dir")):
            if occupied(paths[key]):
                raise SystemExit(f"{paths[key]} ist schon belegt: anderen {hint} wählen (nichts wird überschrieben)")
    else:
        if info.get("teacher", {}).get("sha256") != digest:
            raise SystemExit(f"{paths['info']} nennt einen anderen Teacher als {teacher_weights}: zuerst --step samples")
        if not any(paths["imle"].glob("*train*.pkl")):
            raise SystemExit(f"Keine Teacher-Ziele in {paths['imle']}: zuerst --step samples")
        if occupied(paths["student"]) or paths["config"].exists():
            raise SystemExit(f"{paths['student']} oder {paths['config']} gibt es schon: anderen --output-root wählen")

    if args.dry_run:
        print(f"Teacher: {teacher_weights} (SHA-256 {digest[:12]}…), Kurzname {name}")
        print(f"Student: {project_path(args.base_config).name}, Batch {args.batch_size}, M = {args.num_to_gen}, "
              f"{args.epochs} Epochen, Lernrate {args.lr:g}; passt zum Teacher")
        gib, kind = memory_estimate_gib(base, args.batch_size, args.num_to_gen)
        fits = "passt in" if gib <= SMALL_CARD_GIB else "zu viel für"
        print(f"Speicher bei 143 Personen (Decoder {kind}): etwa {gib:.1f} GiB, {fits} eine 12-GB-Karte")
        for key, path in paths.items():
            print(f"  {key:8s} {path}")
        # auch bei --step samples: submit_student.sh prüft nur mit diesem Schritt
        print("imle_juelich-Argumente:", " ".join(student_arguments(
            args, paths["config"], imle_data_dir, teacher_weights, name)))
        return

    if args.step == "samples":
        link_original_data(data_dir, paths["original"], args.subset)
        info.update({"created": now(), "name": name,
                     "teacher": {"config": str(teacher_config), "checkpoint": str(teacher_weights),
                                 "kind": args.checkpoint, "sha256": digest},
                     "data": {"dir": str(data_dir), "subset": args.subset, "sha256": hashes},
                     "imle_data_dir": str(imle_data_dir), "seed": args.seed})
    upload_info = MOFLOW.parent / "upload_info.txt"
    info.setdefault("runs", []).append({
        "step": args.step, "time": now(), "git": git_state(), "moflow_official": str(MOFLOW),
        "upload_info": upload_info.read_text(encoding="utf-8") if upload_info.is_file() else None,
        "command": [sys.executable, "-m", "moflow_objectives.student", *(argv or sys.argv[1:])],
        "settings": settings(args), "python": platform.python_version()})
    write_info(paths["info"], info)
    if args.step == "samples":
        make_samples(args, paths, teacher_config, teacher_weights, data_dir, info)
    else:
        train_student(args, paths, teacher_weights, imle_data_dir, name, info)


if __name__ == "__main__":
    main()
