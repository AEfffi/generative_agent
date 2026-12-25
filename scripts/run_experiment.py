#!/usr/bin/env python
"""Einfacher Kommandozeilen-Launcher fuer das Juelich-MoFlow-Experiment.

Beispiele (im Projektordner):

    .venv/bin/python scripts/run_experiment.py --mode all
    .venv/bin/python scripts/run_experiment.py --mode teacher --epochs 50
    .venv/bin/python scripts/run_experiment.py --mode eval
    .venv/bin/python scripts/run_experiment.py --mode student

Die eigentliche Pipeline liegt in ``src/run_experiment.py``. Dieser Launcher
stellt deren wichtigste Einstellungen als Kommandozeilenparameter bereit, ohne
dass fuer jeden Lauf Python-Code geaendert werden muss.
"""

from __future__ import annotations

import argparse
import runpy
from dataclasses import replace
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PIPELINE = ROOT / "src/run_experiment.py"

# Kurzname je Datensatz. Er landet in den Pickle-Dateinamen und im
# Datenordner ``data/interim/moflow_<subset>`` -- zwei Datensaetze duerfen
# sich deshalb nie denselben Kurznamen teilen, sonst ueberschreibt der eine
# still die vorverarbeiteten Szenen des anderen.
SUBSET_OF_DATASET = {
    "bidirectional": "bi",
    "unidirectional": "uni",
    "bidirectional-2009": "bi2009",
    "crossing-90": "cross90",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("all", "teacher", "train", "eval", "student"),
        default="all",
        help=(
            "all=Teacher+Auswertung+Student; teacher=Teacher trainieren und "
            "auswerten; train=nur Teacher trainieren; eval=vorhandenen Teacher "
            "auswerten; student=vorhandenen Teacher destillieren und Student auswerten"
        ),
    )
    parser.add_argument(
        "--dataset",
        choices=tuple(SUBSET_OF_DATASET),
        default="bidirectional",
        help="Zu verwendender Juelich-Datensatz",
    )
    parser.add_argument(
        "--name",
        default=None,
        help="Name des Experiments (Standard: bi_erster_lauf bzw. uni_erster_lauf)",
    )
    parser.add_argument("--epochs", type=int, default=10, help="Teacher-Epochen")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Szenen pro Teacher-Batch (Attention skaliert quadratisch mit Agentenzahl)",
    )
    parser.add_argument("--eval-batch-size", type=int, default=2)
    parser.add_argument(
        "--pred-len",
        type=int,
        default=12,
        help="Anzahl direkt ausgegebener Zukunftsschritte (1 = echter F1-Student)",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-4, help="Teacher-Lernrate")
    parser.add_argument("--student-epochs", type=int, default=10, help="Student-Epochen")
    parser.add_argument("--student-batch-size", type=int, default=2)
    parser.add_argument("--student-learning-rate", type=float, default=1e-4)
    parser.add_argument(
        "--student-num-to-gen",
        type=int,
        default=20,
        help="IMLE-Kandidaten pro Student-Trainingsschritt; kleiner spart Speicher",
    )
    parser.add_argument(
        "--num-futures",
        type=int,
        default=20,
        help="Gekoppelte Szenenmodi; Aenderung erfordert neues Training",
    )
    parser.add_argument("--sampling-steps", type=int, default=10)
    parser.add_argument(
        "--decoder",
        choices=("joint-ar", "mtr"),
        default="joint-ar",
        help=(
            "joint-ar=schrittweiser gemeinsamer Interaktionsdecoder; "
            "mtr=bisherige One-shot-Baseline"
        ),
    )
    parser.add_argument("--collision-radius", type=float, default=0.4)
    parser.add_argument("--teacher-collision-weight", type=float, default=0.5)
    parser.add_argument("--student-collision-weight", type=float, default=0.5)
    parser.add_argument(
        "--teacher-scene-loss-weight",
        type=float,
        default=0.7,
        help="Anteil des gekoppelten Szenen-WTA im hybriden Teacher-Loss",
    )
    parser.add_argument(
        "--student-agent-aux-weight",
        type=float,
        default=0.25,
        help="Lokaler Agenten-Chamfer zusätzlich zur gekoppelten Distillation",
    )
    parser.add_argument("--mode-diversity-margin", type=float, default=0.35)
    parser.add_argument("--mode-diversity-weight", type=float, default=0.02)
    parser.add_argument(
        "--local-residual-max-acceleration",
        type=float,
        default=2.0,
    )
    parser.add_argument(
        "--legacy-ar",
        action="store_true",
        help="Alten AR-Kopf ohne hierarchisches lokales Residuum/TTC trainieren",
    )
    parser.add_argument(
        "--max-saved-sample-batches",
        type=int,
        default=1,
        help=(
            "Beispiel-Batches pro Testauswertung, die als Pickle gespeichert "
            "werden; Metriken verwenden weiterhin den kompletten Split"
        ),
    )
    parser.add_argument(
        "--max-train-agents",
        type=int,
        default=None,
        help="Optionales Kontext-Slot-Budget; Standard None = kompletter Split",
    )
    parser.add_argument(
        "--max-eval-agents",
        type=int,
        default=None,
        help="Optionales Val-/Test-Slot-Budget; Standard None = vollständige Auswertung",
    )
    parser.add_argument(
        "--scene-stride",
        type=int,
        default=1,
        help="Ankerabstand auf dem Modellraster; 1 = jeder Anker",
    )
    parser.add_argument("--checkpoint-frequency", type=int, default=2)
    parser.add_argument("--allow-inferred-metadata", action="store_true", help="Unbestaetigte Rohbildraten fuer einen vorlaeufigen Lauf explizit zulassen")
    parser.add_argument("--verified-only", action="store_true", help="Nur Aufnahmen mit belegter Rohbildrate aus *_verified laden")
    parser.add_argument(
        "--output",
        default=None,
        help="Ausgabeordner relativ zum Projekt (Standard passend zum Datensatz)",
    )
    parser.add_argument(
        "--force-data",
        action="store_true",
        help="Vereinheitlichte Pickles auch dann neu erzeugen, wenn sie existieren",
    )
    return parser.parse_args()


def positive(name: str, value: int | float) -> None:
    if value <= 0:
        raise SystemExit(f"{name} muss groesser als 0 sein (erhalten: {value}).")


def main() -> None:
    args = parse_args()
    for name in (
        "epochs",
        "batch_size",
        "eval_batch_size",
        "pred_len",
        "student_epochs",
        "student_batch_size",
        "student_num_to_gen",
        "num_futures",
        "sampling_steps",
        "max_saved_sample_batches",
        "scene_stride",
        "checkpoint_frequency",
    ):
        positive(name.replace("_", "-"), getattr(args, name))
    for name in ("max_train_agents", "max_eval_agents"):
        value = getattr(args, name)
        if value is not None:
            positive(name.replace("_", "-"), value)
    positive("learning-rate", args.learning_rate)
    positive("student-learning-rate", args.student_learning_rate)
    positive("collision-radius", args.collision_radius)
    positive(
        "local-residual-max-acceleration",
        args.local_residual_max_acceleration,
    )
    positive("mode-diversity-margin", args.mode_diversity_margin)
    for name in ("teacher_collision_weight", "student_collision_weight"):
        if getattr(args, name) < 0:
            raise SystemExit(f"{name.replace('_', '-')} darf nicht negativ sein.")
    if not 0.0 <= args.teacher_scene_loss_weight <= 1.0:
        raise SystemExit("teacher-scene-loss-weight muss in [0, 1] liegen.")
    for name in ("student_agent_aux_weight", "mode_diversity_weight"):
        if getattr(args, name) < 0:
            raise SystemExit(f"{name.replace('_', '-')} darf nicht negativ sein.")

    # run_name verhindert, dass der if-__main__-Block der Pipeline sofort mit
    # den Standardeinstellungen laeuft, bevor wir sie unten ueberschreiben.
    pipeline = runpy.run_path(str(PIPELINE), run_name="moflow_experiment_pipeline")
    defaults = pipeline["EXPERIMENT"]

    subset = SUBSET_OF_DATASET[args.dataset]
    experiment_name = args.name or f"{subset}_erster_lauf"
    output = args.output or f"outputs/moflow_{subset}"
    mode_flags = {
        "all": (True, True, True),
        "teacher": (True, True, False),
        "train": (True, False, False),
        "eval": (False, True, False),
        "student": (False, False, True),
    }
    run_training, run_eval, run_student = mode_flags[args.mode]

    settings = replace(
        defaults,
        force_unify=args.force_data,
        allow_inferred_metadata=args.allow_inferred_metadata,
        verified_fps_only=args.verified_only,
        run_training=run_training,
        run_eval=run_eval,
        run_student=run_student,
        dataset=args.dataset,
        subset_name=subset,
        pred_len=args.pred_len,
        scene_stride=args.scene_stride,
        max_train_agents=args.max_train_agents,
        max_eval_agents=args.max_eval_agents,
        epochs=args.epochs,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        init_lr=args.learning_rate,
        checkpt_freq=args.checkpoint_frequency,
        exp_name=experiment_name,
        student_epochs=args.student_epochs,
        student_batch_size=args.student_batch_size,
        student_lr=args.student_learning_rate,
        student_num_to_gen=args.student_num_to_gen,
        num_futures=args.num_futures,
        sampling_steps=args.sampling_steps,
        motion_decoder_name=(
            "JointAutoregressiveDecoder"
            if args.decoder == "joint-ar"
            else "MTRDecoder"
        ),
        ar_hierarchical_local_residual=not args.legacy_ar,
        ar_ttc_pair_features=not args.legacy_ar,
        ar_local_residual_max_acceleration_mps2=(
            args.local_residual_max_acceleration
        ),
        teacher_scene_loss_weight=args.teacher_scene_loss_weight,
        student_agent_aux_weight=args.student_agent_aux_weight,
        mode_diversity_margin_m=args.mode_diversity_margin,
        teacher_diversity_weight=args.mode_diversity_weight,
        student_diversity_weight=args.mode_diversity_weight,
        collision_radius_m=args.collision_radius,
        teacher_collision_weight=args.teacher_collision_weight,
        student_collision_weight=args.student_collision_weight,
        max_saved_sample_batches=args.max_saved_sample_batches,
        out_dir=output,
    )

    print(
        f"Modus={args.mode}, Datensatz={args.dataset}, Experiment={experiment_name}, "
        f"Ausgabe={output}",
        flush=True,
    )
    pipeline["main"](settings)


if __name__ == "__main__":
    main()
