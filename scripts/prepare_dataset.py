#!/usr/bin/env python
"""Szenen-Pickles fuer einen registrierten Datensatz bauen -- ohne ein Modell zu trainieren.

Die Pickles unter ``data/interim/moflow_<subset>`` sind die gemeinsame Eingabe von
MoFlow, Social-GRU und SPDiff. Bisher entstanden sie nur als erster Schritt des
MoFlow-Trainings; hier lassen sie sich fuer jeden Datensatz aus
``pedestrian_fm.data.DATASET_PROFILES`` einzeln erzeugen:

    .venv/bin/python scripts/prepare_dataset.py --list
    .venv/bin/python scripts/prepare_dataset.py --dataset unidirectional
    .venv/bin/python scripts/prepare_dataset.py --dataset bidirectional-2009 --force

Die Ausgabe nennt danach die Aufrufe, mit denen die drei Modelle auf genau diesen
Pickles trainiert und die Daten verglichen werden. Ein bereits aktueller
Bestand wird nicht neu gebaut (``--force`` erzwingt es). Nur der Stride 1 ist ein
vollstaendiger Datensatz; groessere Strides sind Smoke-Laeufe.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pedestrian_fm.data import (  # noqa: E402
    DATASET_PROFILES,
    DATASET_SPLITS,
    DATASET_SUBSETS,
    interim_location,
)
from run_experiment import ExperimentSettings, prepare_data  # noqa: E402


def available() -> list[str]:
    """Datensaetze mit Profil, Split-Zuordnung und Kurznamen."""
    return [name for name in DATASET_SUBSETS if name in DATASET_PROFILES and name in DATASET_SPLITS]


def state(directory: str, subset: str) -> str:
    """Kurzstatus der vorbereiteten Pickles; weist Smoke-Teilmengen aus."""
    path = ROOT / directory / "original" / subset / f"{subset}_train.pkl"
    if not path.exists():
        return "noch nicht gebaut"
    with open(path, "rb") as handle:
        data = pickle.load(handle)
    stride = int(data.get("scene_stride", 1))
    status = "vorbereitet" if stride == 1 else f"vorbereitet, aber AUSGEDUENNT (Stride {stride})"
    if any(item.get("fps_status") == "inferred" for item in data.get("recording_metadata", {}).values()):
        status += ", VORLAEUFIGE Bildraten"
    return status


def commands(dataset: str, *, allow_inferred_metadata: bool = False) -> str:
    directory, subset = interim_location(dataset)
    opt_in = " --allow-inferred-metadata" if allow_inferred_metadata else ""
    return "\n".join([
        f"  Daten vergleichen:  .venv/bin/python -m model_comparison.dataset_card --dataset {subset}={directory}:{subset}",
        f"  MoFlow (Teacher):   .venv/bin/python scripts/run_experiment.py --dataset {dataset}{opt_in} --mode all",
        f"  Social-GRU:         .venv/bin/python -m simple_social_step.train --data-dir {directory} --subset {subset}",
        f"  SPDiff:             .venv/bin/python -m spdiff_baseline.train --data-dir {directory} --subset {subset}",
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=available())
    parser.add_argument("--list", action="store_true", help="registrierte Datensaetze anzeigen")
    parser.add_argument("--force", action="store_true", help="Pickles auch dann neu bauen, wenn sie aktuell sind")
    parser.add_argument("--allow-inferred-metadata", action="store_true", help="Unbestaetigte Rohbildraten explizit fuer vorlaeufige Daten zulassen")
    parser.add_argument("--verified-only", action="store_true", help="Nur Aufnahmen mit belegter Rohbildrate; separater Datenordner *_verified")
    parser.add_argument("--target-dt", type=float, default=0.4)
    parser.add_argument("--obs-len", type=int, default=8)
    parser.add_argument("--pred-len", type=int, default=12)
    parser.add_argument("--scene-stride", type=int, default=1, help="1 = jeder Modellanker (vollstaendig)")
    args = parser.parse_args()

    if args.list or not args.dataset:
        for name in available():
            directory, subset = interim_location(name)
            print(f"{name:22s} -> {directory} ({subset})  {state(directory, subset)}")
        return
    if args.scene_stride < 1:
        parser.error("--scene-stride muss >= 1 sein")

    directory, subset = interim_location(args.dataset)
    settings = replace(
        ExperimentSettings(), dataset=args.dataset, subset_name=subset, force_unify=args.force,
        target_dt=args.target_dt, obs_len=args.obs_len, pred_len=args.pred_len, scene_stride=args.scene_stride,
        allow_inferred_metadata=args.allow_inferred_metadata,
        verified_fps_only=args.verified_only,
    )
    prepared = prepare_data(settings)
    directory = str(prepared.relative_to(ROOT))
    print(f"\nFertig: {directory} (Subset {subset})")
    if args.scene_stride != 1:
        print(f"Achtung: Szenen-Stride {args.scene_stride} -- nur jeder {args.scene_stride}. Anker, kein vollstaendiger Datensatz.")
    print(commands(args.dataset, allow_inferred_metadata=args.allow_inferred_metadata) if not args.verified_only else "\n".join([
        f"  MoFlow (Teacher): .venv/bin/python scripts/run_experiment.py --dataset {args.dataset} --verified-only --mode all",
        f"  Social-GRU: .venv/bin/python -m simple_social_step.train --data-dir {directory} --subset {subset}",
        f"  SPDiff: .venv/bin/python -m spdiff_baseline.train --data-dir {directory} --subset {subset}",
    ]))


if __name__ == "__main__":
    main()
