"""Ego-Teacher trainieren: Original-MoFlow (Flow Matching, ``cor_fm``) mit einem Schritt je Person (Bauplan B3/B4).

    .venv/bin/python -m ego_moflow.train_teacher --run-dir outputs/ego_moflow/<Reihe>/teacher_seed42
    … --resume            # setzt einen abgebrochenen Lauf an derselben Stelle fort
    … --max-train-scenes 4 --max-val-scenes 2 --epochs 2       # kleiner Probelauf

Training
--------
Je Optimierungsschritt 2 Szenen mit allen 12 Ankern (Teacher Forcing wie V1 und Policy ``ego_all``). Ein Fenster ist
eine Szene an einem Anker; die Kohorte ist die Startkohorte mit gültigem Ankerpunkt. Den Verlust rechnet der
unveränderte ``FlowMatcher.p_losses`` (Gewinner je Person, ``LOSS_NN_MODE agent``; Mittel über die Personen eines
Fensters, dann über die Fenster). Ankergruppen rechnen dieselbe Summe in Teilen; jede Gruppe zählt mit dem Anteil
ihrer Fenster an allen Fenstern des Schritts, wie das Mittel in ``p_losses`` (Test). Fenster ohne bekannten nächsten
Punkt fallen weg, weil ``p_losses`` sie ablehnt. Rauschen und Zeit zieht ``p_losses`` selbst (``tied_noise``,
logit-normal), ebenso das Ausblenden der verrauschten Eingabe (``drop_method emb``).

Optimierer, Lernratenplan und Gradientengrenze wie das Original; ausgewertet werden die rohen Gewichte (wie D1,
ohne EMA). Gewicht der Bewertung 0,02 (Entscheidung 05.12., Gemini F3/W1).

Auswertung
----------
Festgelegt ist ``checkpoints/last.pt`` (Epoche 50). Nach Epoche 1 (Prüfung gegen den Zusammenfall auf einen
Kandidaten), alle ``--val-every`` Epochen und nach der letzten misst der Lauf auf val, nur zur Beobachtung:
Verlust (``loss``, ``loss_reg``, ``loss_cls`` mit festen Ziehungen), mit dem festen Startrauschen die Fehler des
gewählten Kandidaten (argmax ``cls_head``, top-1), des besten der 20 (min-of-20) und des Medoids, und
K_eff = exp(H) der gewählten und der gewinnenden (nächsten) Kandidaten. Alle ``--checkpoint-every`` Epochen bleibt
ein Zwischenstand ``checkpoints/epoch_XXX.pt``. Der Testsplit wird nie geladen.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch

from agent_based_pedestrians.scenes import load_real_data
from agent_flow.run_train import RealSource, anchor_ranges

from .config import FORMAT_TEACHER, Scales, TeacherConfig, plain, teacher_cfg
from .data import measure_scales, select, training_windows, trim_agents, unnormalize_delta, window_count
from .decide import effective_modes, euler_candidates, gather_mode, medoid_index, start_noise
from .model import build_teacher, count_parameters
from .training import (
    GIB, GROUP_CHOICES, ROOT, append_jsonl, build_optimization, check_finite, choose_groups, densest_batch, load_payload,
    manifest, pick_device, remaining, restore_rng, resume_choices, rng_state, same, save_payload, steps_per_epoch,
)

VAL_SEED = 20261205  # feste Ziehungen für den val-Verlust, gleich in jeder Auswertung


def say(message: str) -> None:
    print(message, flush=True)


def windows(obs, targets, scales: Scales, dt: float, anchors=None, need_target: bool = True):
    """Fenster eines Szenen-Batches (wahlweise nur einige Anker), ohne leere Fenster und hintere Füllplätze."""
    x_data, delta, valid = training_windows(obs, targets, scales, dt, anchors)
    keep = window_count(valid) if need_target else x_data["prediction_mask"].any(-1)
    if not bool(keep.any()):
        return None
    return trim_agents(select(x_data, keep), delta[keep], valid[keep])


def teacher_step(matcher, obs, targets, scales: Scales, dt: float, groups: int, epoch: int) -> dict | None:
    """Vorwärts und Rückwärts für einen Szenen-Batch; die Gradienten sammeln sich in ``.grad``.

    Gruppe g zählt mit n_g / n (Fenster), damit die Summe dem Mittel über alle n Fenster in ``p_losses`` entspricht.
    """
    horizon = targets.position.shape[2]
    parts = [part for anchors in anchor_ranges(horizon, groups)
             if (part := windows(obs, targets, scales, dt, anchors)) is not None]
    total = sum(part[0]["context_mask"].shape[0] for part in parts)
    if total == 0:
        return None
    sums = {"loss": 0.0, "loss_reg": 0.0, "loss_cls": 0.0}
    points = 0
    for x_data, _, valid in parts:
        count = x_data["context_mask"].shape[0]
        loss, loss_reg, loss_cls, _ = matcher(x_data, {"cur_epoch": epoch})
        (loss * (count / total)).backward()
        for key, value in (("loss", loss), ("loss_reg", loss_reg), ("loss_cls", loss_cls)):
            sums[key] += float(value.detach()) * count
        points += int(valid.sum())
    return {**sums, "windows": total, "points": points}


@torch.no_grad()
def validate(matcher, source, scales: Scales, start: torch.Tensor, dt: float, config: TeacherConfig, device) -> dict:
    """val mit festem Startrauschen; nur zur Beobachtung."""
    matcher.eval()
    sums = {key: 0.0 for key in ("loss", "loss_reg", "loss_cls", "top1", "min", "medoid", "mean", "hit", "spread",
                                 "step_true", "step_chosen")}
    windows_seen, points = 0, 0
    chosen_all, winner_all, medoid_all = [], [], []
    for index, (obs, targets, _) in enumerate(source.batches("val", config.batch_size, limit=config.max_val_scenes)):
        part = windows(obs.to(device), targets.to(device), scales, dt)
        if part is None:
            continue
        x_data, delta, valid = part
        count = x_data["context_mask"].shape[0]
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            torch.manual_seed(VAL_SEED + index)
            loss, loss_reg, loss_cls, _ = matcher(x_data, {"cur_epoch": -1})
        sums["loss"] += float(loss) * count
        sums["loss_reg"] += float(loss_reg) * count
        sums["loss_cls"] += float(loss_cls) * count
        windows_seen += count
        values, score = euler_candidates(matcher, x_data, start)
        candidates = unnormalize_delta(values, scales)                  # [W,K,A,2] in m
        error = (candidates - delta[:, None]).norm(dim=-1)              # [W,K,A]
        chosen, winner, medoid = score.argmax(1), error.argmin(1), medoid_index(candidates)
        mask = valid
        sums["top1"] += float(error.gather(1, chosen[:, None])[:, 0][mask].sum())
        sums["min"] += float(error.min(1).values[mask].sum())
        sums["medoid"] += float(error.gather(1, medoid[:, None])[:, 0][mask].sum())
        sums["mean"] += float(error.mean(1)[mask].sum())
        sums["hit"] += float((chosen == winner)[mask].sum())
        spread = (candidates - candidates.mean(1, keepdim=True)).norm(dim=-1).mean(1)
        sums["spread"] += float(spread[mask].sum())
        sums["step_true"] += float(delta.norm(dim=-1)[mask].sum())
        sums["step_chosen"] += float(gather_mode(candidates, chosen).norm(dim=-1)[mask].sum())
        points += int(mask.sum())
        chosen_all.append(chosen[mask].cpu())
        winner_all.append(winner[mask].cpu())
        medoid_all.append(medoid[mask].cpu())
    modes = int(matcher.cfg.denoising_head_preds)
    share = 1.0 / max(points, 1)
    return {
        "loss": sums["loss"] / max(windows_seen, 1), "loss_reg_m": sums["loss_reg"] / max(windows_seen, 1),
        "loss_cls": sums["loss_cls"] / max(windows_seen, 1),
        "top1_cm": 100 * sums["top1"] * share, "min_of_20_cm": 100 * sums["min"] * share,
        "medoid_cm": 100 * sums["medoid"] * share, "mittel_20_cm": 100 * sums["mean"] * share,
        "wahl_trifft_gewinner": sums["hit"] * share, "faecher_cm": 100 * sums["spread"] * share,
        "schritt_echt_cm": 100 * sums["step_true"] * share, "schritt_gewaehlt_cm": 100 * sums["step_chosen"] * share,
        "k_eff_gewaehlt": effective_modes(torch.cat(chosen_all), modes) if chosen_all else float("nan"),
        "k_eff_gewinner": effective_modes(torch.cat(winner_all), modes) if winner_all else float("nan"),
        "k_eff_medoid": effective_modes(torch.cat(medoid_all), modes) if medoid_all else float("nan"),
        "zielpunkte": points, "fenster": windows_seen,
    }


def load_teacher(checkpoint: Path, device="cpu"):
    """Teacher (``FlowMatcher``) aus einem Checkpoint dieses Laufs, im Auswertungsmodus; dazu Skalen und Startrauschen."""
    payload = load_payload(checkpoint, FORMAT_TEACHER)
    scales = Scales.from_dict(payload["scales"])
    config = TeacherConfig(**payload["train_config"])
    device = torch.device(device)
    matcher = build_teacher(teacher_cfg(config, scales, device)).to(device)
    matcher.load_state_dict(payload["model"])
    matcher.eval()
    return matcher, scales, payload["start_noise"], payload


def _payload(matcher, config: TeacherConfig, cfg, scales: Scales, start: torch.Tensor, epoch: int) -> dict:
    return {"format": FORMAT_TEACHER, "train_config": asdict(config), "cfg": plain(cfg), "scales": scales.to_dict(),
            "start_noise": start, "model": matcher.state_dict(), "epoch": epoch}


def train(config: TeacherConfig, run_dir: Path, data, device=torch.device("cpu"), resume: bool = False,
          stop_after: int | None = None, log=say, source=None, scales: Scales | None = None) -> dict:
    """Trainieren oder fortsetzen. ``stop_after`` beendet nach so vielen Epochen (Test des Fortsetzens).

    ``source`` und ``scales`` nur für Tests mit künstlichen Szenen (``data`` ist dann ``None``).
    """
    run_dir, device = Path(run_dir), torch.device(device)
    last = run_dir / "checkpoints" / "last.pt"
    source = source if source is not None else RealSource(data)
    dt = float(data.settings.dt) if data is not None else 0.4
    payload = None
    if resume:
        payload = load_payload(last, FORMAT_TEACHER)
        if not same(payload["train_config"], asdict(config)):
            raise ValueError("Die Konfiguration passt nicht zum Lauf, der fortgesetzt werden soll")
        scales = Scales.from_dict(payload["scales"])
    else:
        if last.exists():
            raise FileExistsError(f"{run_dir} enthält schon einen Lauf; mit --resume fortsetzen oder anderen Ordner wählen")
        scales = scales if scales is not None else measure_scales(data, source, config.max_train_scenes, log)
    cfg = teacher_cfg(config, scales, device)
    torch.manual_seed(config.seed)
    matcher = build_teacher(cfg).to(device)
    scenes = min(source.size("train"), config.max_train_scenes or source.size("train"))
    per_epoch = steps_per_epoch(scenes, config.batch_size)
    optimizer, scheduler = build_optimization(matcher, cfg, per_epoch)
    start = start_noise(config.start_noise_seed)
    state = {"updates": 0, "windows": 0, "points": 0, "train_seconds": 0.0, "val_seconds": 0.0}
    first = 0
    if resume:
        matcher.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        restore_rng(payload)
        start = payload["start_noise"]
        stored = int(payload["anchor_groups"])
        groups, _ = pick_groups(matcher, config, data, scales, dt, device, log, stored=stored)
        state = dict(payload["state"])
        first = payload["epoch"] + 1
        log(f"Fortsetzen nach Epoche {first} von {config.epochs}, "
            + (f"{groups} Ankergruppen wie zuvor" if groups == stored else
               f"{groups} statt {stored} Ankergruppen (kleinere Karte; gleicher Gradient bis auf Rundung)"))
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        groups, measured = pick_groups(matcher, config, data, scales, dt, device, log)
        parameters = count_parameters(matcher.model)
        (run_dir / "config.json").write_text(json.dumps(
            {"format": FORMAT_TEACHER, "train": asdict(config), "cfg": plain(cfg), "scales": scales.to_dict(),
             "start_noise": start.flatten().tolist(), "anchor_groups": groups, "parameters": parameters,
             "steps_per_epoch": per_epoch}, indent=2, ensure_ascii=False), encoding="utf-8")
        (run_dir / "manifest.json").write_text(json.dumps(manifest(
            "teacher", asdict(config), data, device,
            {"scales": scales.to_dict(), "anchor_groups": groups, "speichermessung": measured,
             "parameters": parameters, "scenes": {"train": source.size("train"), "val": source.size("val")}}),
            indent=2, ensure_ascii=False), encoding="utf-8")
        log(f"Ego-Teacher: {parameters['gesamt']} Parameter, {per_epoch} Schritte je Epoche, {groups} Ankergruppen, "
            f"Gewicht der Bewertung {config.cls_weight}, Startrauschen {start.flatten().tolist()}")
    loop_begin = time.perf_counter()
    for epoch in range(first, config.epochs):
        if stop_after is not None and epoch - first >= stop_after:
            break
        matcher.train()
        cuda = device.type == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        begin = time.perf_counter()
        sums = {"loss": 0.0, "loss_reg": 0.0, "loss_cls": 0.0, "windows": 0, "points": 0}
        updates = 0
        for obs, targets, _ in source.batches("train", config.batch_size, shuffle=True,
                                              seed=config.seed * 1000 + epoch, limit=config.max_train_scenes):
            optimizer.zero_grad(set_to_none=True)
            result = teacher_step(matcher, obs.to(device), targets.to(device), scales, dt, groups, epoch)
            if result is not None:
                norm = torch.nn.utils.clip_grad_norm_(matcher.parameters(), cfg.OPTIMIZATION.GRAD_NORM_CLIP)
                check_finite(norm, state["updates"] + updates)
                optimizer.step()
                for key in sums:
                    sums[key] += result[key]
            scheduler.step()  # wie im Original: ein Schritt der Lernrate je Batch
            updates += 1
        seconds = time.perf_counter() - begin
        memory = None
        if cuda:
            memory = {"belegt_gib": torch.cuda.max_memory_allocated(device) / GIB,
                      "reserviert_gib": torch.cuda.max_memory_reserved(device) / GIB}
        state["updates"] += updates
        state["windows"] += sums["windows"]
        state["points"] += sums["points"]
        state["train_seconds"] += seconds
        checked = epoch == 0 or (epoch + 1) % config.val_every == 0 or epoch == config.epochs - 1
        val, begin = None, time.perf_counter()
        if checked:
            val = validate(matcher, source, scales, start, dt, config, device)
            state["val_seconds"] += time.perf_counter() - begin
        windows_done = max(sums["windows"], 1)
        row = {"epoch": epoch + 1, "loss": sums["loss"] / windows_done, "loss_reg_m": sums["loss_reg"] / windows_done,
               "loss_cls": sums["loss_cls"] / windows_done, "fenster": sums["windows"], "zielpunkte": sums["points"],
               "schritte": updates, "lernrate": optimizer.param_groups[0]["lr"], "train_seconds": seconds,
               "val_seconds": time.perf_counter() - begin if checked else 0.0, "gpu_speicher": memory, "val": val,
               "gesamt": dict(state)}
        append_jsonl(run_dir / "metrics.jsonl", row)
        save_payload(last, {**_payload(matcher, config, cfg, scales, start, epoch),
                            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                            "anchor_groups": groups, "state": dict(state), **rng_state()})
        if (epoch + 1) % config.checkpoint_every == 0:
            save_payload(run_dir / "checkpoints" / f"epoch_{epoch + 1:03d}.pt",
                         _payload(matcher, config, cfg, scales, start, epoch))
        text = (f"Epoche {epoch + 1}/{config.epochs}: Verlust {row['loss']:.4f} (reg {row['loss_reg_m']:.4f} m, "
                f"cls {row['loss_cls']:.3f}), {sums['windows']} Fenster, {updates} Schritte, {seconds:.0f} s")
        if val is not None:
            text += (f"; val top-1 {val['top1_cm']:.2f} cm, min-of-20 {val['min_of_20_cm']:.2f} cm, Medoid "
                     f"{val['medoid_cm']:.2f} cm, K_eff gewählt {val['k_eff_gewaehlt']:.2f} / gewinnend "
                     f"{val['k_eff_gewinner']:.2f}, Fächer {val['faecher_cm']:.2f} cm")
        if memory is not None:
            text += f"; GPU höchstens {memory['reserviert_gib']:.2f} GiB"
        log(text + remaining(loop_begin, epoch + 1 - first, config.epochs - epoch - 1))
        if epoch == 0 and val is not None and val["k_eff_gewinner"] < 2.0:
            log("WARNUNG: Nach Epoche 1 gewinnt fast immer derselbe Kandidat (K_eff < 2); Fächer prüfen.")
    return state


def pick_groups(matcher, config: TeacherConfig, data, scales: Scales, dt: float, device, log,
                stored: int = 0) -> tuple[int, list]:
    """Ankergruppen: vorgegeben, auf der CPU 1, auf CUDA am dichtesten Batch gemessen.

    ``stored`` (Fortsetzen): die gespeicherte Zahl, solange sie auf diese Karte passt, sonst die nächstgrößere passende.
    """
    if config.anchor_groups:
        return config.anchor_groups, []
    if device.type != "cuda" or data is None:
        return (stored or 1), []
    obs, targets, persons = densest_batch(data, config.batch_size)
    obs, targets = obs.to(device), targets.to(device)
    log(f"Speichermessung auf dem dichtesten Batch ({persons} Personen):")

    def run_step(groups: int) -> None:
        matcher.train()
        matcher.zero_grad(set_to_none=True)
        try:
            teacher_step(matcher, obs, targets, scales, dt, groups, 0)
        finally:
            matcher.zero_grad(set_to_none=True)

    return choose_groups(run_step, device, config.memory_limit_gib, log,
                         resume_choices(stored) if stored else GROUP_CHOICES)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    defaults = TeacherConfig()
    parser.add_argument("--run-dir", required=True)
    for name in ("epochs", "batch_size", "sampling_steps", "anchor_groups", "val_every", "checkpoint_every",
                 "start_noise_seed", "seed"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(defaults, name))
    for name in ("learning_rate", "weight_decay", "memory_limit_gib"):
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(defaults, name))
    parser.add_argument("--loss-cls-weight", "--loss_cls_weight", dest="cls_weight", type=float,
                        default=defaults.cls_weight, help="Gewicht der Bewertung (Original 1,0; Standard 0,02)")
    parser.add_argument("--max-train-scenes", type=int)
    parser.add_argument("--max-val-scenes", type=int)
    parser.add_argument("--device", default="cpu", help="cpu, cuda, mps oder auto")
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    torch.set_num_threads(args.num_threads)
    fields = {name: getattr(args, name) for name in TeacherConfig.__dataclass_fields__ if hasattr(args, name)}
    config = TeacherConfig(**fields)
    data = load_real_data(config.directory, config.subset)
    run_dir = Path(args.run_dir) if Path(args.run_dir).is_absolute() else ROOT / args.run_dir
    train(config, run_dir, data, pick_device(args.device), resume=args.resume)
    say(f"Fertig: {run_dir} (ausgewertet wird checkpoints/last.pt)")


if __name__ == "__main__":
    main()
