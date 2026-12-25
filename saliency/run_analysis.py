#!/usr/bin/env python
"""Startpunkt fuer die konfigurierbare Saliency-Analyse."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from saliency.analyzer import run_analysis  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Saliency-Karten fuer den trainierten Juelich-Studenten erzeugen."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "saliency/config.yaml",
        help="Analyse-Konfiguration (Standard: saliency/config.yaml)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optionaler Checkpoint-Pfad; ueberschreibt model.checkpoint.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        nargs="+",
        default=None,
        help="Optionale Sample-Indizes; ueberschreibt analysis.sample_indices.",
    )
    parser.add_argument(
        "--agent-index",
        type=int,
        default=None,
        help="Lokaler Zielagent innerhalb der gewaehlten Szene.",
    )
    parser.add_argument(
        "--future-steps",
        choices=("all", "final"),
        default=None,
        help="Alle Zukunftsschritte oder nur den letzten erklaeren.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optionaler Ausgabeordner; ueberschreibt output.directory.",
    )
    parser.add_argument(
        "--no-vector-field",
        action="store_true",
        help="Nur Gradienten-Saliency berechnen; kein raeumliches Vektorfeld.",
    )
    parser.add_argument(
        "--no-teacher",
        action="store_true",
        help="Den zusaetzlichen Flow-Matching-Teacher nicht laden/auswerten.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides = {
        "checkpoint": args.checkpoint,
        "sample_indices": args.samples,
        "agent_index": args.agent_index,
        "future_steps": args.future_steps,
        "output_directory": args.output,
        "disable_vector_field": args.no_vector_field,
        "disable_teacher": args.no_teacher,
    }
    result = run_analysis(args.config, overrides=overrides)
    print(f"\nSaliency-Analyse abgeschlossen: {result}")


if __name__ == "__main__":
    main()
