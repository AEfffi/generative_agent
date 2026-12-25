#!/usr/bin/env python
"""Zeitaufgelöster Feldvergleich: echte Zukunft gegen vorhergesagte Modi.

Beantwortet, ob eine rueckwaerts laufende Hypothese die ganze Szene umdreht
(Rekonstruktionsfehler) oder nur die Zielperson (Modusproblem).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from saliency.mode_field_diagnosis import run_mode_field_diagnosis  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-kind", choices=("teacher", "student"), default="student")
    parser.add_argument("--checkpoint", default="auto")
    parser.add_argument(
        "--checkpoint-glob",
        default="outputs/*/imle_bi/*/models/checkpoint_best.pt",
    )
    parser.add_argument("--run-config", default="auto")
    parser.add_argument("--data-dir", default="data/interim/moflow_bi")
    parser.add_argument("--subset", default="bi")
    parser.add_argument("--split", default="test", choices=("train", "test"))
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument(
        "--output",
        default="outputs/mode_field_diagnosis/mode_field.png",
    )
    parser.add_argument(
        "--scene-index",
        type=int,
        default=None,
        help="Konkrete Szene erzwingen; sonst die dichteste Ankerszene.",
    )
    parser.add_argument("--anchor-count", type=int, default=1)
    parser.add_argument("--anchor-gap-steps", type=int, default=0)
    parser.add_argument("--min-scene-agents", type=int, default=10)
    parser.add_argument("--max-distance-m", type=float, default=0.6)
    parser.add_argument(
        "--selection", choices=("densest", "midpoint"), default="densest"
    )
    parser.add_argument("--time-fraction", type=float, default=0.5)
    parser.add_argument(
        "--neighbor-radius-m",
        type=float,
        default=3.0,
        help="Radius fuer die Dichte-Einordnung der Ankerszene.",
    )
    parser.add_argument(
        "--window-steps",
        type=int,
        default=1,
        help="Wie viele Schrittsegmente je Feld gepoolt werden.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = {
        "model": {"device": args.device},
        "teacher": {
            "enabled": args.model_kind == "teacher",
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
            # Die Diagnose liest die Szenen ueber runtime.dataset.scenes; der
            # separate SceneStore aus dem Pickle wird nicht gebraucht und
            # passt bei szenenindizierten Splits ohnehin nicht zur Datasetlaenge.
            "enabled": False,
            "grid_points": [25, 15],
            "bandwidth_m": 0.8,
            "min_weight": 0.15,
            "box_margin_m": 1.0,
            "x_limits": [-5.0, 5.0],
            "neighbor_radius_m": args.neighbor_radius_m,
            "sequence_window_steps": args.window_steps,
        },
        "output": {"dpi": 160},
    }
    if args.model_kind == "student":
        config["model"].update(
            {
                "checkpoint": args.checkpoint,
                "checkpoint_glob": args.checkpoint_glob,
                "run_config": args.run_config,
            }
        )
    outputs = run_mode_field_diagnosis(
        config,
        output=args.output,
        model_kind=args.model_kind,
        scene_index=args.scene_index,
        anchor_count=args.anchor_count,
        anchor_gap_steps=args.anchor_gap_steps,
        min_scene_agents=args.min_scene_agents,
        max_distance_m=args.max_distance_m,
        time_fraction=(
            args.time_fraction if args.selection == "midpoint" else None
        ),
        seed=args.seed,
    )
    for output in outputs:
        print(f"geschrieben: {output}")


if __name__ == "__main__":
    main()
