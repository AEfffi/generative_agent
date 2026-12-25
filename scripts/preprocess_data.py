#!/usr/bin/env python
"""Normalisierungs-Statistik aus dem Trainings-Split fitten und speichern.

Beim Bauen der Datasets wird :class:`NormStats` ohnehin im Speicher auf dem
Train-Split gefittet, aber fuer reproduzierbare Trainingslaeufe ist es praktisch,
sie auf die Platte einzufrieren, damit jeder Lauf (und die Auswertung) dieselbe
Skalierung nutzt.

    python scripts/preprocess_data.py            # -> data/processed/norm_stats.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pedestrian_fm.data import build_datasets  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs/data.yaml"))
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)["data"]

    processed_dir = ROOT / cfg.pop("processed_dir", "data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)
    cfg["raw_dir"] = str(ROOT / cfg["raw_dir"])
    cfg.pop("batch_size", None)

    datasets = build_datasets(**cfg)
    stats = datasets["train"].stats

    out = processed_dir / "norm_stats.json"
    payload = {
        "obs_len": cfg["obs_len"],
        "pred_len": cfg["pred_len"],
        "frame_skip": cfg["frame_skip"],
        "scale": cfg["scale"],
        "stats": stats.to_dict(),
    }
    with open(out, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"Auf {len(datasets['train'])} Train-Szenen gefittet.")
    print(f"  min={stats.min}  max={stats.max}")
    print(f"Geschrieben: {out}")


if __name__ == "__main__":
    main()
