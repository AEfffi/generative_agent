"""Auswaehlbare Rohdaten-Profile fuer die Visualisierungsskripte."""

from __future__ import annotations

import argparse
from pathlib import Path

from pedestrian_fm.data import DATASET_PROFILES, VISUALIZATION, read_header_framerate, read_header_scale

# Die Einstellungen liegen absichtlich im Paket: dort kann man sie zentral
# aendern, ohne diese Hilfsdatei oder lange Kommandozeilenoptionen anzufassen.
DATASETS = DATASET_PROFILES


def add_dataset_arguments(parser: argparse.ArgumentParser) -> None:
    """Gemeinsame Kommandozeilenoptionen fuer Datensatzauswahl hinzufuegen."""
    parser.add_argument(
        "--dataset",
        choices=DATASETS,
        default=VISUALIZATION.dataset,
        help="eingebautes Datenprofil (Standard aus pedestrian_fm.data.VISUALIZATION)",
    )
    parser.add_argument(
        "--data-dir",
        help="eigener Ordner mit .txt-Aufnahmen; ueberschreibt --dataset",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Bildrate fuer --data-dir oder zum Ueberschreiben des Profils",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=None,
        help="Positions-Skalierung (0.01 fuer cm -> m, 1 fuer Meter)",
    )
    parser.add_argument(
        "--list-datasets",
        action="store_true",
        help="verfuegbare Datenprofile anzeigen und beenden",
    )
    parser.add_argument(
        "--allow-inferred-metadata", action="store_true",
        help="vorlaeufig abgeleitete Bildraten explizit zulassen (Crossing B/C/E/F/G)",
    )


def print_datasets() -> None:
    """Alle eingebauten Profile in einer kopierbaren Form ausgeben."""
    print("Verfuegbare Datenprofile:")
    for name, profile in DATASETS.items():
        overrides = "; Rate/Einheit je Aufnahme" if profile.fps_by_recording or profile.scale_by_recording else ""
        print(
            f"  {name:26s} {profile.directory} "
            f"(Standard {profile.fps_raw:g} FPS, scale={profile.scale:g}{overrides})"
        )


def resolve_dataset(args, root: Path) -> tuple[Path, float, float, str]:
    """Aufloesen von CLI-Auswahl zu Ordner, FPS, Skalierung und Anzeigename."""
    profile = DATASETS[args.dataset]
    raw_dir = Path(args.data_dir) if args.data_dir else root / profile.directory
    if not raw_dir.is_absolute():
        raw_dir = root / raw_dir

    fps_raw = args.fps if args.fps is not None else profile.fps_raw
    scale = args.scale if args.scale is not None else profile.scale
    if fps_raw <= 0:
        raise ValueError("--fps muss groesser als 0 sein")
    if scale <= 0:
        raise ValueError("--scale muss groesser als 0 sein")

    label = raw_dir.name if args.data_dir else profile.label
    return raw_dir, fps_raw, scale, label


def resolve_recording_framerate(args, path: Path, fallback: float) -> float:
    """Explizite CLI-Rate, Dateiheader und aufnahmespezifisches Profil aufloesen."""
    if args.fps is not None:
        return float(args.fps)
    profile = DATASETS[args.dataset]
    if not args.data_dir:
        if (
            path.stem in profile.inferred_fps_recordings
            and not getattr(args, "allow_inferred_metadata", False)
            and read_header_framerate(path) is None
        ):
            raise ValueError(
                f"Bildrate von {path.stem} ist nur abgeleitet; "
                "--allow-inferred-metadata oder eine belegte --fps angeben."
            )
        fallback = (profile.fps_by_recording or {}).get(path.stem, fallback)
    return float(read_header_framerate(path, fallback=fallback))


def resolve_recording_scale(args, path: Path, fallback: float) -> float:
    """Explizite CLI-Skalierung, Einheit im Header und Aufnahmeprofil aufloesen."""
    if args.scale is not None:
        return float(args.scale)
    if not args.data_dir:
        fallback = (DATASETS[args.dataset].scale_by_recording or {}).get(path.stem, fallback)
    return float(read_header_scale(path, fallback=fallback))
