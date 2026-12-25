#!/usr/bin/env python
"""Uni- und bidirektionale Aufnahmen vereinheitlichen (Meter, 0,4-s-Raster).

Die beiden Juelich-Datensaetze unterscheiden sich in Bildrate (25 vs. 16 fps)
und Einheit (cm vs. m). Dieses Skript bringt beide auf ein gemeinsames Format,
damit MoFlow (``moflow_official/``) darauf laufen kann. Die eigentliche Logik
liegt in ``pedestrian_fm.data.unify``; die Split-Zuordnung kommt zentral aus
``pedestrian_fm.data.DATASET_SPLITS``.

Alle Einstellungen stehen im ``UNIFY``-Block weiter unten -- Werte anpassen
und die Datei per Play-Button oder Kommandozeile starten:

    .venv/bin/python scripts/unify_data.py

Erzeugt unter ``data/interim/unified/``:

* ``txt/{train,val,test}/<aufnahme>.txt`` -- SocialGAN-Format
  (``schritt  agent_id  x  y``), gut zum Draufschauen und Weiterverarbeiten
* ``original/<subset>/<subset>_{train,val,test}.pkl`` -- direkt ladbar von
  ``moflow_official``s ``JuelichDataset`` mit ``type='original'``
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pedestrian_fm.data import DATASET_PROFILES, DATASET_SPLITS  # noqa: E402
from pedestrian_fm.data.unify import (  # noqa: E402
    build_socialgan_pickle,
    save_socialgan_pickle,
    unify_dataset_splits,
    write_socialgan_txt,
)


@dataclass(frozen=True)
class UnifySettings:
    """Einstellungen fuer die Vereinheitlichung."""

    # Schluessel aus DATASET_PROFILES, die zusammen ein Dataset ergeben.
    datasets: tuple[str, ...] = ("unidirectional", "bidirectional")

    # Gemeinsamer Zeitschritt in Sekunden. 0,4 s = ETH/UCY-Konvention.
    target_dt: float = 0.4

    # Horizonte fuer die Szenenfenster im Pickle (8 + 12 = MoFlow-Standard).
    obs_len: int = 8
    pred_len: int = 12

    # Fensterschritt in Rasterschritten (1 = maximale Ueberlappung).
    stride: int = 1

    # Historischer Name: Mindestzahl strikter Vollhorizont-Targets. 0 behaelt
    # zensierte Szenen ohne strict target fuer die maskierte Supervision.
    min_agents: int = 0

    # Mindestzahl beobachteter Zukunftspunkte ueber alle Anchor-Agenten.
    # Supervised Pickles brauchen mindestens einen; die vollstaendige
    # 0-Future-/Presence-Sicht liefert separat iter_all_anchor_windows.
    min_future_points: int = 1

    # Spuren, die nach dem Abtasten kuerzer sind, fallen komplett weg.
    min_steps: int = 1
    allow_inferred_metadata: bool = False

    # Name des Datensatzes in den Pickle-Dateinamen (wie "eth", "hotel", ...).
    subset_name: str = "juelich"

    # Zielordner relativ zum Projektordner.
    out_dir: str = "data/interim/unified"

    # Welche Ausgaben geschrieben werden.
    write_txt: bool = True
    write_pickle: bool = True


# >>> HIER die Vereinheitlichung einstellen. <<<
################
################
UNIFY = UnifySettings()
################
################


def main() -> None:
    out_root = ROOT / UNIFY.out_dir

    # Aufnahme -> vereinheitlichtes Recording, ueber alle Datensaetze gesammelt.
    per_split: dict[str, dict] = {"train": {}, "val": {}, "test": {}}
    for key in UNIFY.datasets:
        dataset_splits = unify_dataset_splits(
            DATASET_PROFILES[key],
            DATASET_SPLITS[key],
            ROOT,
            dt=UNIFY.target_dt,
            min_steps=UNIFY.min_steps,
            allow_inferred_metadata=UNIFY.allow_inferred_metadata,
        )
        for split, recordings in dataset_splits.items():
            per_split[split].update(recordings)

    if UNIFY.write_txt:
        print("\nSocialGAN-Textdateien:")
        for split, recordings in per_split.items():
            for name, recording in recordings.items():
                path = out_root / "txt" / split / f"{name}.txt"
                rows = write_socialgan_txt(recording, path)
                print(f"  {path.relative_to(ROOT)} ({rows} Zeilen)")

    if UNIFY.write_pickle:
        print("\nMoFlow-Pickles:")
        for split, recordings in per_split.items():
            data = build_socialgan_pickle(
                recordings,
                obs_len=UNIFY.obs_len,
                pred_len=UNIFY.pred_len,
                stride=UNIFY.stride,
                min_agents=UNIFY.min_agents,
                min_future_points=UNIFY.min_future_points,
            )
            path = (
                out_root
                / "original"
                / UNIFY.subset_name
                / f"{UNIFY.subset_name}_{split}.pkl"
            )
            save_socialgan_pickle(data, path)
            scenes = len(data["frame_list"])
            strict_targets = data["traj"].shape[0]
            context_slots = sum(
                len(scene["agent_ids"]) for scene in data["scenes"]
            )
            print(
                f"  {path.relative_to(ROOT)} "
                f"({scenes} supervised Szenen, {context_slots} "
                f"Kontext-Slots, {strict_targets} strikte Targets)"
            )

    print(
        "\nFertig. MoFlow liest die Pickles ueber JuelichDataset(type='original') mit"
        f"\n  --data_dir {Path(UNIFY.out_dir)} --subset {UNIFY.subset_name}"
    )


if __name__ == "__main__":
    main()
