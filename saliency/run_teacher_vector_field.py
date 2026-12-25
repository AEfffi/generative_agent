#!/usr/bin/env python
"""Dichte Multi-Agent-Vektorfelder aus Teacher- oder Student-Checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from saliency.teacher_vector_field import run_model_vector_fields  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-kind",
        choices=("teacher", "student"),
        default="teacher",
    )
    parser.add_argument(
        "--checkpoint",
        default="auto",
        help="Teacher-checkpoint_best.pt oder 'auto' fuer den neuesten Lauf.",
    )
    parser.add_argument(
        "--checkpoint-glob",
        default="outputs/*/cor_fm_bi/*/models/checkpoint_best.pt",
    )
    parser.add_argument("--run-config", default="auto")
    parser.add_argument("--data-dir", default="data/interim/moflow_bi")
    parser.add_argument("--subset", default="bi")
    parser.add_argument("--split", default="test", choices=("train", "test"))
    parser.add_argument(
        "--device", default="auto", choices=("auto", "cpu", "cuda", "mps")
    )
    parser.add_argument(
        "--output",
        default="outputs/teacher_vector_field/teacher_multi_agent_vector_field.png",
    )
    parser.add_argument("--min-scene-agents", type=int, default=10)
    parser.add_argument("--max-distance-m", type=float, default=0.6)
    parser.add_argument(
        "--selection",
        choices=("densest", "midpoint"),
        default="densest",
        help="Dichteste Begegnung insgesamt oder Begegnung nahe der Aufnahme-Mitte.",
    )
    parser.add_argument(
        "--time-fraction",
        type=float,
        default=0.5,
        help="Relative Aufnahmezeit fuer --selection midpoint (0..1).",
    )
    parser.add_argument(
        "--opposite-direction-cos",
        type=float,
        default=-0.3,
        help="Maximales Richtungskosinus fuer entgegenkommende Paare.",
    )
    parser.add_argument("--edge-margin-steps", type=int, default=2)
    parser.add_argument(
        "--anchor-count",
        type=int,
        default=1,
        help="Anzahl zeitlich getrennter Ankerbilder.",
    )
    parser.add_argument(
        "--anchor-gap-steps",
        type=int,
        default=0,
        help="Mindestabstand der Anker im 0,4-s-Modellraster.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = {
        "model": {"device": args.device},
        "teacher": {
            "enabled": True,
            "checkpoint": args.checkpoint,
            "checkpoint_glob": args.checkpoint_glob,
            "run_config": args.run_config,
            "device": args.device,
        },
        "data": {
            "directory": args.data_dir,
            "subset": args.subset,
            "split": args.split,
        },
        "analysis": {"dt_seconds": 0.4},
        "vector_field": {
            "grid_points": [25, 15],
            "bandwidth_m": 0.8,
            "min_weight": 0.15,
            "arrow_seconds": 0.5,
            "show_all_predictions": True,
            "show_neighbor_predictions": True,
            "box_margin_m": 1.0,
            "neighbor_radius_m": 3.0,
            "min_relevant_neighbors": 3,
            "same_direction_cos": 0.3,
            "opposite_direction_cos": -0.3,
            "field_speed_threshold_mps": 0.05,
            "oncoming_warning_fraction": 0.2,
        },
        "output": {"dpi": 160},
    }
    if args.model_kind == "student":
        config["model"].update(
            {
                "checkpoint": args.checkpoint,
                "run_config": args.run_config,
            }
        )
        config["teacher"]["enabled"] = False
        config["vector_field"]["enabled"] = False
    outputs = run_model_vector_fields(
        config,
        output=args.output,
        model_kind=args.model_kind,
        anchor_count=args.anchor_count,
        anchor_gap_steps=args.anchor_gap_steps,
        min_scene_agents=args.min_scene_agents,
        max_distance_m=args.max_distance_m,
        opposite_direction_cos=args.opposite_direction_cos,
        edge_margin_steps=args.edge_margin_steps,
        time_fraction=args.time_fraction if args.selection == "midpoint" else None,
        seed=args.seed,
    )
    for output in outputs:
        print(f"{args.model_kind.title()}-Vektorfeld geschrieben: {output}")


if __name__ == "__main__":
    main()
