#!/usr/bin/env python
"""Schneller Plausibilitaets-Check der Daten-Pipeline.

Baut die Datasets aus ``configs/data.yaml``, gibt Statistiken pro Split und die
Tensor-Formen eines Batches aus und plottet (optional) eine einzelne Szene.

    python scripts/inspect_data.py                 # Stats + ein Batch
    python scripts/inspect_data.py --plot out.png  # + einen Szenen-Plot speichern
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pedestrian_fm.data import build_datasets, make_dataloader  # noqa: E402


def load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)["data"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs/data.yaml"))
    parser.add_argument("--plot", default=None, help="Szenen-Plot hier speichern")
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    cfg["raw_dir"] = str(ROOT / cfg["raw_dir"])
    batch_size = cfg.pop("batch_size", 32)
    cfg.pop("processed_dir", None)

    datasets = build_datasets(**cfg)

    print("=== Dataset-Groessen (Szenen-Fenster) ===")
    for name, ds in datasets.items():
        agents = [w.num_agents for w in ds.windows]
        print(
            f"  {name:5s}: {len(ds):6d} Szenen | "
            f"Agenten/Szene min={min(agents)} max={max(agents)} "
            f"mean={np.mean(agents):.1f}"
        )

    train = datasets["train"]
    print("\n=== Normalisierungs-Statistik (zukuenftig-relativ, Meter) ===")
    print(f"  min={train.stats.min}  max={train.stats.max}  dt={train.dt:.4f}s")

    loader = make_dataloader(train, batch_size=batch_size, shuffle=False)
    batch = next(iter(loader))
    print("\n=== ein Batch ===")
    for k in ("obs_feat", "obs_xy", "fut_xy", "fut_rel", "target", "mask"):
        print(f"  {k:9s}: {tuple(batch[k].shape)}  ({batch[k].dtype})")
    print(f"  num_agents: {batch['num_agents'].tolist()}")
    tgt = batch["target"][batch["mask"]]
    print(f"  Ziel-Bereich: [{tgt.min():.3f}, {tgt.max():.3f}] (erwartet ~[-1,1])")

    if args.plot:
        _plot_scene(train, Path(args.plot))
        print(f"\nSzenen-Plot gespeichert unter {args.plot}")


def _plot_scene(dataset, outfile: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Die dichteste Szene fuer eine aussagekraeftigere Vorschau waehlen.
    densest = max(range(len(dataset)), key=lambda i: dataset.windows[i].num_agents)
    sample = dataset[densest]
    obs = sample["obs_xy"].numpy()  # [N, obs, 2]
    fut = sample["fut_xy"].numpy()  # [N, pred, 2]
    fig, ax = plt.subplots(figsize=(9, 5))
    for i in range(obs.shape[0]):
        ax.plot(obs[i, :, 0], obs[i, :, 1], "-", color="tab:blue", alpha=0.7)
        ax.plot(fut[i, :, 0], fut[i, :, 1], "--", color="tab:red", alpha=0.7)
        ax.plot(obs[i, -1, 0], obs[i, -1, 1], "k.", ms=4)
    ax.set_aspect("equal")
    ax.set_title(f"{sample['recording']} @ Frame {sample['start_frame']} "
                 f"(blau=Beob., rot=Zukunft)")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    fig.tight_layout()
    fig.savefig(outfile, dpi=120)


if __name__ == "__main__":
    main()
