"""Größe der Zielterme am alten Teacher messen und daraus die Gewichte ableiten.

    python -m moflow_objectives.calibrate \
        --checkpoint "test_outputs/bi2009_ar_hier_v2_12g_m8/cor_fm_bi2009/*/models/checkpoint_best.pt"

Gemessen wird wie im Training (Dropout an, ohne Gradienten) auf zufälligen
Trainingsszenen, und zwar je Flusszeit t auf einem festen Raster. Gemittelt über die
logit-normale t-Verteilung des Trainings ergibt sich die typische Größe jedes Terms. Das
Gewicht macht daraus einen festen Anteil des Regressionsterms (``TARGET_SHARE``). Dazu
kommen der Kontaktanteil der Schätzung x̂1 je t und der fertigen Stichproben, die harte
Kontaktgrenze (1-%-Quantil des nächsten Nachbarn) und die Prüfsummen von Daten und
Checkpoint. Die Datei ist der Vertrag, gegen den ``train_teacher`` prüft.

Mit ``--reuse`` werden nur die Gewichte aus einem vorhandenen Profil neu berechnet
(zum Beispiel für eine andere Zeitgewichtung ``--t-power``).
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import math
import time
from datetime import datetime, timezone
from pathlib import Path

from . import ROOT

import torch  # noqa: E402
import yaml  # noqa: E402
from easydict import EasyDict  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from data.dataloader_juelich import JuelichDataset, seq_collate_juelich  # noqa: E402
from models.backbone_juelich import JuelichMotionTransformer  # noqa: E402
from utils.normalization import unnormalize_min_max  # noqa: E402

from .flow_matcher import CALIBRATED_TERMS as TERMS, ObjectiveFlowMatcher  # noqa: E402
from .losses import anchor_nearest_neighbour  # noqa: E402
from .train_teacher import data_hashes, sha256  # noqa: E402
from .trainer import ContactProbe  # noqa: E402

# von Hand gesetzt (Absprache 03.11.): Anteil am Regressionsterm, den jeder neue Term beim
# alten Teacher ausmacht. Kollision am stärksten (Hauptziel), Kinematik schwach, weil die
# echte Beschleunigung zum Teil Messrauschen ist.
TARGET_SHARE = {"collision": 0.3, "energy": 0.2, "kinematic": 0.1}
SOFT_WEIGHT = 0.25  # von Hand gesetzt: weiche Grenze zählt ein Viertel der harten
KINEMATIC_ORDER = 2  # Beschleunigung
T_BINS = 10  # von Hand gesetzt: Raster der Flusszeit, Mittelpunkte 0,05 … 0,95
NORMALIZATION_KEYS = ("past_traj_min", "past_traj_max", "fut_traj_min", "fut_traj_max")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", default="test_outputs/bi2009_ar_hier_v2_12g_m8/cor_fm_bi2009/*/models/checkpoint_best.pt")
    parser.add_argument("--data-dir", default="data/interim/moflow_bi2009")
    parser.add_argument("--subset", default="bi2009")
    parser.add_argument("--batches", type=int, default=24, help="zufällige Trainings-Batches (je 2 Szenen)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--t-power", type=float, default=0.0, help="Zeitgewicht t^p der Kollisionsstrafe")
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--output", default="moflow_objectives/configs/calibration_bi2009.json")
    parser.add_argument("--reuse", help="vorhandene Kalibrierung: nur Gewichte neu berechnen")
    return parser.parse_args(argv)


def project_path(value) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def relative(path: Path) -> str:
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def single_checkpoint(pattern: str) -> Path:
    matches = sorted(Path(path) for path in glob.glob(str(project_path(pattern))) if Path(path).is_file())
    if len(matches) != 1:
        raise SystemExit(f"Erwartet genau einen Checkpoint für {pattern!r}, gefunden {len(matches)}")
    return matches[0].resolve()


def t_probabilities(cfg, bins: int) -> list[float]:
    """Wahrscheinlichkeit je t-Abschnitt unter der Trainingsverteilung (logit-normal oder gleich)."""
    edges = [index / bins for index in range(bins + 1)]
    if cfg.t_schedule == "uniform":
        return [1.0 / bins] * bins
    if cfg.t_schedule != "logit_normal":
        raise SystemExit(f"t_schedule {cfg.t_schedule!r} wird hier nicht unterstützt")

    def cdf(edge):
        if edge <= 0.0:
            return 0.0
        if edge >= 1.0:
            return 1.0
        value = (math.log(edge / (1 - edge)) - cfg.logit_norm_mean) / cfg.logit_norm_std
        return 0.5 * (1 + math.erf(value / math.sqrt(2)))

    return [cdf(high) - cdf(low) for low, high in zip(edges[:-1], edges[1:])]


def expected(profile: dict, probability: list[float], name: str, t_power: float = 0.0) -> float:
    return sum(p * value * (t ** t_power) for p, t, value in zip(probability, profile["t"], profile[name]))


def derive_weights(result: dict, t_power: float) -> dict:
    profile, probability = result["profile"], result["measurement"]["t_probability"]
    reg = expected(profile, probability, "reg")
    sizes = {"collision": expected(profile, probability, "collision", t_power),
             "energy": expected(profile, probability, "energy"),
             "kinematic": expected(profile, probability, "kinematic")}
    result["t_power"] = float(t_power)
    result["expected"] = {"reg": reg, "cls": expected(profile, probability, "cls"),
                          "old_collision": expected(profile, probability, "old_collision"), **sizes}
    result["weights"] = {name: TARGET_SHARE[name] * reg / max(size, 1e-12) for name, size in sizes.items()}
    return result


def build(checkpoint: Path, data_dir: Path, subset: str, radius_soft_weight: float):
    run_dir = checkpoint.parent.parent
    configs = sorted(run_dir.glob("*_updated.yml"))
    if len(configs) != 1:
        raise SystemExit(f"Erwartet genau eine *_updated.yml in {run_dir}")
    cfg = EasyDict(yaml.safe_load(configs[0].read_text(encoding="utf-8")))
    cfg.device = "cpu"
    # Die neuen Varianten wählen nur ganze Szenen (omega 1); der Regressionsterm als Maßstab ebenso.
    cfg.OPTIMIZATION.LOSS_WEIGHTS.omega = 1.0
    train = JuelichDataset(cfg=cfg, training=True, split="train", data_dir=str(data_dir), subset=subset)
    radius = float(torch.quantile(anchor_nearest_neighbour(train.scenes), 0.01))
    cfg.OBJECTIVE = {"collision_weight": 1.0, "hard_radius_m": radius,
                     "soft_radius_m": float(cfg.get("collision_radius_m", 0.4)), "soft_weight": radius_soft_weight,
                     "t_power": 0.0, "energy_weight": 1.0, "kinematic_weight": 1.0,
                     "kinematic_order": KINEMATIC_ORDER, "contact_threshold_m": radius}
    logger = logging.getLogger("moflow_objectives.calibrate")
    logger.setLevel(logging.WARNING)
    model = JuelichMotionTransformer(model_config=cfg.MODEL, logger=logger, config=cfg)
    matcher = ObjectiveFlowMatcher(cfg, model, logger=logger)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    matcher.load_state_dict(state["model"], strict=True)
    return cfg, train, matcher, radius, configs[0], int(state.get("step", -1))


def measure(args) -> dict:
    torch.set_num_threads(args.num_threads)
    checkpoint = single_checkpoint(args.checkpoint)
    data_dir = project_path(args.data_dir)
    cfg, train, matcher, radius, config_file, step = build(checkpoint, data_dir, args.subset, SOFT_WEIGHT)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(train, batch_size=int(cfg.train_batch_size), shuffle=True, generator=generator,
                        num_workers=0, collate_fn=seq_collate_juelich)
    grid = [(index + 0.5) / T_BINS for index in range(T_BINS)]
    names = ("reg", "cls", "old_collision", *TERMS, "contact_share_x1")
    sums = {name: [0.0] * T_BINS for name in names}
    samples = ContactProbe(radius)
    torch.manual_seed(args.seed)
    begin = time.perf_counter()
    batches = 0
    with torch.no_grad():
        for batch in loader:
            if batches == args.batches:
                break
            matcher.train()
            for index, t in enumerate(grid):
                cfg.t_schedule = f"fest=={t}"
                parent, terms, _, prediction = matcher.losses_with_terms(batch, {"cur_epoch": 0}, TERMS)
                probe = ContactProbe(radius)
                probe.update(prediction, batch)
                values = {"reg": parent[1], "cls": parent[2], "old_collision": matcher.last_collision_loss,
                          **terms, "contact_share_x1": probe.summary()["contact_share_model"]}
                for name in names:
                    sums[name][index] += float(values[name])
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
    profile = {"t": grid, **{name: [value / max(batches, 1) for value in sums[name]] for name in names}}
    result = {
        "format": "moflow_objectives_calibration/v1",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "checkpoint": {"path": relative(checkpoint), "sha256": sha256(checkpoint), "step": step,
                       "config": relative(config_file)},
        "init_checkpoint": {"path": relative(checkpoint), "sha256": sha256(checkpoint)},
        "data": {"dir": relative(data_dir), "subset": args.subset, "sha256": data_hashes(data_dir, args.subset)},
        "normalization": {key: [float(value) for value in cfg[key]] for key in NORMALIZATION_KEYS},
        "contact_radius_m": radius,
        "soft_radius_m": float(cfg.OBJECTIVE["soft_radius_m"]),
        "soft_weight": SOFT_WEIGHT,
        "kinematic_order": KINEMATIC_ORDER,
        "target_share": TARGET_SHARE,
        "measurement": {"batches": batches, "scenes": batches * int(cfg.train_batch_size), "seed": args.seed,
                        "t_probability": t_probabilities(cfg, T_BINS), "seconds": round(time.perf_counter() - begin),
                        "mode": "Trainingsmodus (Dropout an), ohne Gradienten; Kollision ungewichtet (t^0)"},
        "profile": profile,
        "samples": samples.summary(),
    }
    return result


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.reuse:
        result = json.loads(project_path(args.reuse).read_text(encoding="utf-8"))
    else:
        result = measure(args)
    result = derive_weights(result, args.t_power)
    output = project_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    exp = result["expected"]
    print(f"Geschrieben: {output}")
    print(f"Kontaktgrenze {result['contact_radius_m']:.4f} m; Regression im Mittel {exp['reg']:.4f}")
    for name, weight in result["weights"].items():
        print(f"  {name:10s} Größe {exp[name]:.5f} -> Gewicht {weight:.4f} ({100 * TARGET_SHARE[name]:.0f} % der Regression)")
    share = result["samples"]
    print(f"Kontaktanteil fertige Stichproben {100 * share['contact_share_model']:.1f} %, echt "
          f"{100 * share['contact_share_real']:.1f} % ({share['persons']} Personen)")


if __name__ == "__main__":
    main()
