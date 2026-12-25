"""Wandterm am Start-Teacher messen und daraus sein Gewicht ableiten.

    python -m moflow_objectives.calibrate_wall \
        --checkpoint "outputs/moflow_objectives/bi2009_v3v4_20261109/teacher_V3/*/models/checkpoint_last.pt"

Wie ``calibrate`` für die übrigen Terme: Gemessen wird im Trainingsmodus ohne Gradienten auf
zufälligen Trainingsszenen, je Flusszeit t auf einem festen Raster, gemittelt über die
t-Verteilung des Trainings. Das Gewicht macht den Wandterm beim Start-Teacher zu einem festen
Anteil (``WALL_SHARE``) seines eigenen Regressionsterms. Dazu kommen die Wandgeometrie aus den
Trainingsdaten (``walls.measure_wall_bands``), der Anteil der Personen hinter der Wand in den
fertigen Stichproben und die Prüfsumme des Start-Checkpoints. Die Datei ist der Vertrag, gegen
den ``train_teacher`` die W-Varianten prüft.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone

from . import ROOT  # noqa: F401  (setzt den Suchpfad für moflow_official)

import torch  # noqa: E402
import yaml  # noqa: E402
from easydict import EasyDict  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from data.dataloader_juelich import JuelichDataset, seq_collate_juelich  # noqa: E402
from models.backbone_juelich import JuelichMotionTransformer  # noqa: E402
from utils.normalization import unnormalize_min_max  # noqa: E402

from .calibrate import T_BINS, expected, project_path, relative, single_checkpoint, t_probabilities  # noqa: E402
from .flow_matcher import ObjectiveFlowMatcher  # noqa: E402
from .train_teacher import data_hashes, sha256  # noqa: E402
from .trainer import ContactProbe  # noqa: E402
from .walls import attach_walls, measure_wall_bands  # noqa: E402

# von Hand gesetzt (12.11.): wie die Kollision (Hauptziel ihrer Varianten) 30 % der Regression beim Start-Teacher.
WALL_SHARE = 0.3


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", required=True, help="Start-Teacher der W-Varianten (Glob, genau ein Treffer)")
    parser.add_argument("--data-dir", default="data/interim/moflow_bi2009")
    parser.add_argument("--subset", default="bi2009")
    parser.add_argument("--batches", type=int, default=100, help="zufällige Trainings-Batches (je 2 Szenen)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-threads", type=int, default=6)
    parser.add_argument("--output", default="moflow_objectives/configs/calibration_bi2009_wall.json")
    return parser.parse_args(argv)


def build(checkpoint, data_dir, subset):
    run_dir = checkpoint.parent.parent
    configs = sorted(run_dir.glob("*_updated.yml"))
    if len(configs) != 1:
        raise SystemExit(f"Erwartet genau eine *_updated.yml in {run_dir}")
    cfg = EasyDict(yaml.safe_load(configs[0].read_text(encoding="utf-8")))
    cfg.device = "cpu"
    cfg.OBJECTIVE = {**dict(cfg.get("OBJECTIVE") or {}), "wall_weight": 1.0}
    train = JuelichDataset(cfg=cfg, training=True, split="train", data_dir=str(data_dir), subset=subset)
    logger = logging.getLogger("moflow_objectives.calibrate_wall")
    logger.setLevel(logging.WARNING)
    model = JuelichMotionTransformer(model_config=cfg.MODEL, logger=logger, config=cfg)
    matcher = ObjectiveFlowMatcher(cfg, model, logger=logger)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    matcher.load_state_dict(state["model"], strict=True)
    return cfg, train, matcher, configs[0], int(state.get("step", -1))


def measure(args) -> dict:
    torch.set_num_threads(args.num_threads)
    checkpoint = single_checkpoint(args.checkpoint)
    data_dir = project_path(args.data_dir)
    cfg, train, matcher, config_file, step = build(checkpoint, data_dir, args.subset)
    bands = measure_wall_bands(train.scenes)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(train, batch_size=int(cfg.train_batch_size), shuffle=True, generator=generator,
                        num_workers=0, collate_fn=seq_collate_juelich)
    attach_walls(loader, bands)
    grid = [(index + 0.5) / T_BINS for index in range(T_BINS)]
    sums = {name: [0.0] * T_BINS for name in ("reg", "wall")}
    samples = ContactProbe(float(cfg.OBJECTIVE.get("contact_threshold_m", 0.275)))
    torch.manual_seed(args.seed)
    begin, batches = time.perf_counter(), 0
    with torch.no_grad():
        for batch in loader:
            if batches == args.batches:
                break
            matcher.train()
            for index, t in enumerate(grid):
                cfg.t_schedule = f"fest=={t}"
                parent, terms, _, _ = matcher.losses_with_terms(batch, {"cur_epoch": 0}, ("wall",))
                sums["reg"][index] += float(parent[1])
                sums["wall"][index] += float(terms["wall"])
            cfg.t_schedule = "logit_normal"
            matcher.eval()
            final = matcher.sample(batch, num_trajs=int(cfg.denoising_head_preds))[0]
            final = final.reshape(*final.shape[:3], int(cfg.future_frames), 2)
            final = unnormalize_min_max(final, cfg.fut_traj_min, cfg.fut_traj_max, -1, 1)
            final = final.masked_fill(~batch["prediction_mask"].bool()[:, None, :, None, None], 0.0)
            samples.update(final, batch)
            batches += 1
            print(f"[{time.strftime('%H:%M:%S')}] {batches}/{args.batches} Batches, {time.perf_counter() - begin:.0f} s",
                  flush=True)
    profile = {"t": grid, **{name: [value / max(batches, 1) for value in sums[name]] for name in sums}}
    probability = t_probabilities(cfg, T_BINS)
    reg, wall = expected(profile, probability, "reg"), expected(profile, probability, "wall")
    return {
        "format": "moflow_objectives_wall_calibration/v1",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "init_checkpoint": {"path": relative(checkpoint), "sha256": sha256(checkpoint), "step": step,
                            "config": relative(config_file)},
        "data": {"dir": relative(data_dir), "subset": args.subset, "sha256": data_hashes(data_dir, args.subset)},
        "walls": {key: band.to_dict() for key, band in bands.items()},
        "wall_share": WALL_SHARE,
        "expected": {"reg": reg, "wall": wall},
        "wall_weight": WALL_SHARE * reg / max(wall, 1e-12),
        "measurement": {"batches": batches, "scenes": batches * int(cfg.train_batch_size), "seed": args.seed,
                        "t_probability": probability, "seconds": round(time.perf_counter() - begin),
                        "mode": "Trainingsmodus (Dropout an), ohne Gradienten"},
        "profile": profile,
        "samples": samples.summary(),
    }


def main(argv=None) -> None:
    args = parse_args(argv)
    result = measure(args)
    output = project_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    share = result["samples"]
    print(f"Geschrieben: {output}")
    print(f"Wandterm {result['expected']['wall']:.4f}, Regression {result['expected']['reg']:.4f} -> Gewicht "
          f"{result['wall_weight']:.5f} ({100 * WALL_SHARE:.0f} % der Regression)")
    print(f"Hinter der Wand in den Stichproben: Modell {100 * share['wall_share_model']:.1f} %, echt "
          f"{100 * share['wall_share_real']:.1f} % ({share['wall_persons']} Personen)")


if __name__ == "__main__":
    main()
