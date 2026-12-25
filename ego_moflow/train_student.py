"""Student-Folgejob (Bauplan B5, Entscheidungen 05.12.): erst der Original-Student, dann der Bewertungskopf.

    .venv/bin/python -m ego_moflow.train_student --teacher <Lauf>/teacher_seed42/checkpoints/last.pt \
        --run-dir outputs/ego_moflow/<Reihe>/student_seed42
    … --resume            # setzt an der Stelle fort, an der der Job stehen blieb

Ablauf (jede Stufe wird gespeichert; ``--resume`` überspringt Fertiges):

1. **Ziehungen des Teachers** (wie beim Original vor der Destillation): je train-Szene und Anker einmal 20 Kandidaten
   je Person mit ``FlowMatcher.sample`` (Zufall wie dort: Rauschen je Person, über die 20 gleich; Seed
   ``teacher_sample_seed`` + Batchnummer). Dazu auf val die 20 Kandidaten und die Wahl des Teachers mit seinem
   festen Startrauschen (Vergleich). Datei ``teacher_tables.pt``.
2. **Original-Student** (IMLE wie ``models/imle.py``, Objective ``set``): je Person M = 4 Rauschziehungen zu je 20
   Kandidaten; Chamfer-Abstand (Meter) zwischen den 20 Kandidaten des Students und den 20 des Teachers; je Person
   zählt die nächste der M Ziehungen. Mittel über die Personen eines Fensters, dann über die Fenster (wie beim
   Teacher). Gewichte von Encoder und Decoder aus dem Teacher (ohne AdaLN), wie ``--load_pretrained``. Kein neuer
   Kopf. Zur Laufzeit: fester Rauschvektor z [128] (Seed 0), gewählt wird der Medoid der 20 Kandidaten.
3. **z-Probe**: dieselbe Auswertung mit z aus den Seeds 1–4 (wie stark hängt der gewählte Schritt an z?).
4. **Bewertungskopf** (zweite Variante, Gemini F4): kleiner Kopf wie ``cls_head`` auf dem abgetrennten Ausgabetoken
   (``readout.detach()``) des fertigen, eingefrorenen Students, Kreuzentropie gegen den Kandidaten, der dem echten
   nächsten Punkt am nächsten liegt. Die 20 Kandidaten bleiben reines IMLE.

Optimierer, Lernratenplan und Gradientengrenze wie das Original. Ausgewertet wird ``checkpoints/last.pt``
(Epoche 50) bzw. ``checkpoints/score_last.pt``. Nach Epoche 1, alle ``--val-every`` Epochen und nach der letzten:
val-Log (Medoid = top-1, min-of-20, K_eff, Chamfer zum festen Teacher, Abstand zur Wahl des Teachers). Der Testsplit
wird nie geladen.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from agent_based_pedestrians.scenes import file_sha256, load_real_data
from agent_flow.run_train import RealSource, anchor_ranges

from .config import FORMAT_SCORE, FORMAT_STUDENT, Scales, StudentConfig, plain, student_cfg
from .data import select, training_windows, trim_agents, unnormalize_delta, window_count
from .decide import effective_modes, euler_candidates, fixed_z, medoid_index
from .model import ScoreHead, build_student, count_parameters, transfer_teacher_weights
from .train_teacher import load_teacher, say
from .training import (
    GIB, GROUP_CHOICES, ROOT, append_jsonl, build_optimization, check_finite, choose_groups, densest_batch, load_payload,
    manifest, pick_device, remaining, restore_rng, resume_choices, rng_state, same, save_payload, steps_per_epoch,
)

TABLES_FORMAT = "ego_moflow_teacher_tables_v1"


def _persons(agents: torch.Tensor) -> int:
    present = agents.nonzero()
    return int(present.max()) + 1 if len(present) else 0


@torch.no_grad()
def teacher_tables(matcher, source, split: str, scales: Scales, dt: float, batch_size: int, limit, device, *,
                   seed: int | None = None, start: torch.Tensor | None = None) -> dict:
    """Je Szene ``{Datensatzindex: [12,K,n,2]}`` (Meter, CPU); mit ``start`` zusätzlich die Wahl ``[12,n]``."""
    matcher.eval()
    modes = int(matcher.cfg.denoising_head_preds)
    candidates, chosen = {}, {}
    for number, (obs, targets, meta) in enumerate(source.batches(split, batch_size, limit=limit)):
        obs, targets = obs.to(device), targets.to(device)
        x_data, _, _ = training_windows(obs, targets, scales, dt)
        (x_data,) = trim_agents(x_data)
        if start is None:
            with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                torch.manual_seed(int(seed) + number)
                values, _, _, _, score = matcher.sample(x_data, modes)
        else:
            values, score = euler_candidates(matcher, x_data, start)
        horizon, batch = targets.position.shape[2], obs.agents.shape[0]
        metric = unnormalize_delta(values, scales).float().cpu()
        metric = metric.reshape(horizon, batch, *metric.shape[1:])            # [12,B,K,A,2]
        picks = score.argmax(1).cpu().reshape(horizon, batch, -1)             # [12,B,A]
        for b, index in enumerate(meta.dataset_index):
            n = _persons(obs.agents[b])
            candidates[int(index)] = metric[:, b, :, :n].clone()
            if start is not None:
                chosen[int(index)] = picks[:, b, :n].clone()
    return {"candidates": candidates, "chosen": chosen}


def aligned(obs, targets, scales: Scales, dt: float, anchors=None, need_target: bool = False,
            tables: list | None = None, picks: list | None = None):
    """Fenster wie beim Teacher; dazu die Teacher-Kandidaten ``[W,A,K,2]`` und die Teacher-Wahl ``[W,A]``.

    Ohne ``need_target`` bleiben alle Fenster mit mindestens einer Person (die Destillation braucht keinen echten
    nächsten Punkt, wie im Original), sonst nur Fenster mit mindestens einem bekannten nächsten Punkt.
    """
    x_data, delta, valid = training_windows(obs, targets, scales, dt, anchors)
    horizon = targets.position.shape[2]
    offsets = list(range(horizon)) if anchors is None else list(anchors)
    batch, slots = obs.agents.shape
    others = [delta, valid]
    if tables is not None:
        modes = tables[0].shape[1]
        target = delta.new_zeros((len(offsets), batch, slots, modes, 2))
        for b, table in enumerate(tables):
            target[:, b, :table.shape[2]] = table[offsets].permute(0, 2, 1, 3).to(target)
        others.append(target.reshape(len(offsets) * batch, slots, modes, 2))
    if picks is not None:
        choice = torch.zeros((len(offsets), batch, slots), dtype=torch.long, device=delta.device)
        for b, pick in enumerate(picks):
            choice[:, b, :pick.shape[1]] = pick[offsets].to(choice.device)
        others.append(choice.reshape(len(offsets) * batch, slots))
    keep = window_count(valid) if need_target else x_data["prediction_mask"].any(-1)
    if not bool(keep.any()):
        return None
    return trim_agents(select(x_data, keep), *(other[keep] for other in others))


def _window_mean(values: torch.Tensor, window: torch.Tensor, windows: int) -> torch.Tensor:
    """Mittel je Fenster über seine Personen, dann über die Fenster mit Personen."""
    total = values.new_zeros(windows).index_add(0, window, values)
    count = torch.bincount(window, minlength=windows).to(values)
    present = count > 0
    return (total[present] / count[present]).mean()


def chamfer(generated: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    """Chamfer wie ``models/imle.py`` (Objective ``set``, Mittel über T = 1): ``[..., Kg, 2]``, ``[..., Kt, 2]``."""
    distance = (generated[..., :, None, :] - teacher[..., None, :, :]).norm(dim=-1)   # [..., Kg, Kt]
    return distance.min(-1).values.mean(-1) + distance.min(-2).values.mean(-1)


def imle_loss(student, x_data: dict, target: torch.Tensor, scales: Scales) -> tuple[torch.Tensor, dict]:
    out, _, b_index, a_index = student.compact(x_data)                 # [N,M,K,2], M aus num_to_gen
    generated = unnormalize_delta(out, scales)
    teacher = target[b_index, a_index]                                   # [N,Kt,2]
    per_draw = chamfer(generated, teacher[:, None])                      # [N,M]
    selected = per_draw.min(-1).values                                   # IMLE: nächste Ziehung je Person
    loss = _window_mean(selected, b_index, x_data["context_mask"].shape[0])
    return loss, {"personen": int(b_index.numel()), "chamfer_m": float(selected.detach().mean())}


def student_step(student, obs, targets, tables: list, scales: Scales, dt: float, groups: int) -> dict | None:
    horizon = targets.position.shape[2]
    parts = [part for anchors in anchor_ranges(horizon, groups)
             if (part := aligned(obs, targets, scales, dt, anchors, False, tables)) is not None]
    total = sum(part[0]["context_mask"].shape[0] for part in parts)
    if total == 0:
        return None
    loss_sum, persons = 0.0, 0
    for x_data, _, _, target in parts:
        count = x_data["context_mask"].shape[0]
        loss, info = imle_loss(student, x_data, target, scales)
        (loss * (count / total)).backward()
        loss_sum += float(loss.detach()) * count
        persons += info["personen"]
    return {"loss": loss_sum, "windows": total, "persons": persons}


def score_step(student, head, obs, targets, scales: Scales, dt: float, z: torch.Tensor, groups: int) -> dict | None:
    """Kreuzentropie des Kopfs gegen den Kandidaten, der dem echten nächsten Punkt am nächsten liegt."""
    horizon = targets.position.shape[2]
    parts = [part for anchors in anchor_ranges(horizon, groups)
             if (part := aligned(obs, targets, scales, dt, anchors, True)) is not None]
    total = sum(part[0]["context_mask"].shape[0] for part in parts)
    if total == 0:
        return None
    loss_sum, points, hits = 0.0, 0, 0
    for x_data, delta, valid in parts:
        count = x_data["context_mask"].shape[0]
        with torch.no_grad():
            out, readout, b_index, a_index = student.compact(x_data, noise=z)
            candidates = unnormalize_delta(out[:, 0], scales)                    # [N,K,2]
            known = valid[b_index, a_index]
            label = (candidates - delta[b_index, a_index][:, None]).norm(dim=-1).argmin(-1)
        logits = head(readout[:, 0])                                             # [N,K]
        loss_person = F.cross_entropy(logits[known], label[known], reduction="none")
        loss = _window_mean(loss_person, b_index[known], count)
        (loss * (count / total)).backward()
        loss_sum += float(loss.detach()) * count
        points += int(known.sum())
        hits += int((logits.detach().argmax(-1) == label)[known].sum())
    return {"loss": loss_sum, "windows": total, "points": points, "hits": hits}


@torch.no_grad()
def validate(student, source, scales: Scales, z: torch.Tensor, dt: float, config: StudentConfig, device,
             reference: dict, head=None, return_steps: bool = False) -> dict:
    """val mit festem z: Wahl per Medoid (ohne Kopf) oder argmax des Kopfs; nur zur Beobachtung."""
    student.eval()
    if head is not None:
        head.eval()
    keys = ("top1", "min", "mean", "medoid", "chamfer", "teacher_gap", "teacher_top1", "spread", "step_true",
            "step_chosen", "hit")
    sums = {key: 0.0 for key in keys}
    points, chosen_all, steps = 0, [], []
    for obs, targets, meta in source.batches("val", config.batch_size, limit=config.max_val_scenes):
        tables = [reference["candidates"][int(index)] for index in meta.dataset_index]
        picks = [reference["chosen"][int(index)] for index in meta.dataset_index]
        part = aligned(obs.to(device), targets.to(device), scales, dt, None, True, tables, picks)
        if part is None:
            continue
        x_data, delta, valid, teacher_all, teacher_pick = part
        out, readout, b_index, a_index = student.compact(x_data, noise=z)
        candidates = unnormalize_delta(out[:, 0], scales)                          # [N,K,2]
        known = valid[b_index, a_index]
        truth = delta[b_index, a_index]
        error = (candidates - truth[:, None]).norm(dim=-1)                         # [N,K]
        medoid = medoid_index(candidates.transpose(0, 1)[None])[0]                 # [N]
        choice = medoid if head is None else head(readout[:, 0]).argmax(-1)
        chosen_step = candidates.gather(1, choice[:, None, None].expand(-1, 1, 2))[:, 0]
        teacher_set = teacher_all[b_index, a_index]                                # [N,K,2]
        teacher_step = teacher_set.gather(1, teacher_pick[b_index, a_index][:, None, None].expand(-1, 1, 2))[:, 0]
        sums["top1"] += float(error.gather(1, choice[:, None])[:, 0][known].sum())
        sums["min"] += float(error.min(1).values[known].sum())
        sums["mean"] += float(error.mean(1)[known].sum())
        sums["medoid"] += float(error.gather(1, medoid[:, None])[:, 0][known].sum())
        sums["chamfer"] += float(chamfer(candidates, teacher_set)[known].sum())
        sums["teacher_gap"] += float((chosen_step - teacher_step).norm(dim=-1)[known].sum())
        sums["teacher_top1"] += float((teacher_step - truth).norm(dim=-1)[known].sum())
        sums["spread"] += float((candidates - candidates.mean(1, keepdim=True)).norm(dim=-1).mean(1)[known].sum())
        sums["step_true"] += float(truth.norm(dim=-1)[known].sum())
        sums["step_chosen"] += float(chosen_step.norm(dim=-1)[known].sum())
        sums["hit"] += float((choice == error.argmin(1))[known].sum())
        points += int(known.sum())
        chosen_all.append(choice[known].cpu())
        if return_steps:
            steps.append(chosen_step[known].cpu())
    share = 1.0 / max(points, 1)
    result = {"top1_cm": 100 * sums["top1"] * share, "min_of_20_cm": 100 * sums["min"] * share,
              "mittel_20_cm": 100 * sums["mean"] * share, "medoid_cm": 100 * sums["medoid"] * share,
              "chamfer_teacher_cm": 100 * sums["chamfer"] * share,
              "abstand_teacher_wahl_cm": 100 * sums["teacher_gap"] * share,
              "teacher_top1_cm": 100 * sums["teacher_top1"] * share, "faecher_cm": 100 * sums["spread"] * share,
              "schritt_echt_cm": 100 * sums["step_true"] * share, "schritt_gewaehlt_cm": 100 * sums["step_chosen"] * share,
              "wahl_trifft_naechsten": sums["hit"] * share,
              "k_eff_gewaehlt": effective_modes(torch.cat(chosen_all)) if chosen_all else float("nan"),
              "zielpunkte": points, "wahl": "medoid" if head is None else "kopf"}
    if return_steps:
        result["_steps"] = torch.cat(steps) if steps else torch.zeros((0, 2))
    return result


def load_student(checkpoint: Path, device="cpu"):
    """Student aus einem Checkpoint dieses Laufs, im Auswertungsmodus; dazu Skalen und festes z."""
    payload = load_payload(checkpoint, FORMAT_STUDENT)
    scales = Scales.from_dict(payload["scales"])
    config = StudentConfig(**payload["train_config"])
    student = build_student(student_cfg(config, scales, torch.device(device))).to(device)
    student.load_state_dict(payload["model"])
    student.eval()
    return student, scales, payload["z"], payload


def load_score_head(checkpoint: Path, student, device="cpu") -> ScoreHead:
    payload = load_payload(checkpoint, FORMAT_SCORE)
    head = ScoreHead(student.model_cfg).to(device)
    head.load_state_dict(payload["model"])
    head.eval()
    return head


def _student_payload(student, config, cfg, scales, z, teacher_info, epoch) -> dict:
    return {"format": FORMAT_STUDENT, "train_config": asdict(config), "cfg": plain(cfg), "scales": scales.to_dict(),
            "z": z, "teacher": teacher_info, "model": student.state_dict(), "epoch": epoch}


def _log_val(text: str, val: dict | None) -> str:
    if val is None:
        return text
    return (text + f"; val top-1 ({val['wahl']}) {val['top1_cm']:.2f} cm, min-of-20 {val['min_of_20_cm']:.2f} cm, "
            f"K_eff {val['k_eff_gewaehlt']:.2f}, Chamfer zum Teacher {val['chamfer_teacher_cm']:.2f} cm, "
            f"Abstand zur Teacher-Wahl {val['abstand_teacher_wahl_cm']:.2f} cm")


def pick_groups(student, config: StudentConfig, data, scales: Scales, dt: float, device, log,
                stored: int = 0) -> tuple[int, list]:
    """Wie beim Teacher; ``stored`` beim Fortsetzen (bleibt, solange sie auf diese Karte passt)."""
    if config.anchor_groups:
        return config.anchor_groups, []
    if device.type != "cuda" or data is None:
        return (stored or 1), []
    obs, targets, persons = densest_batch(data, config.batch_size)
    obs, targets = obs.to(device), targets.to(device)
    modes = int(student.cfg.denoising_head_preds)
    tables = [torch.zeros((targets.position.shape[2], modes, _persons(obs.agents[b]), 2))
              for b in range(obs.agents.shape[0])]
    log(f"Speichermessung auf dem dichtesten Batch ({persons} Personen, M = {config.num_to_gen}):")

    def run_step(groups: int) -> None:
        student.train()
        student.zero_grad(set_to_none=True)
        try:
            student_step(student, obs, targets, tables, scales, dt, groups)
        finally:
            student.zero_grad(set_to_none=True)

    return choose_groups(run_step, device, config.memory_limit_gib, log,
                         resume_choices(stored) if stored else GROUP_CHOICES)


def train(config: StudentConfig, teacher_path: Path, run_dir: Path, data, device=torch.device("cpu"),
          resume: bool = False, stop_after: int | None = None, log=say, source=None) -> dict:
    """Alle vier Stufen; ``stop_after`` beendet die Student-Epochen nach so vielen (Test des Fortsetzens).

    ``source`` nur für Tests mit künstlichen Szenen (``data`` ist dann ``None``).
    """
    run_dir, device, teacher_path = Path(run_dir), torch.device(device), Path(teacher_path)
    last = run_dir / "checkpoints" / "last.pt"
    tables_path = run_dir / "teacher_tables.pt"
    source = source if source is not None else RealSource(data)
    dt = float(data.settings.dt) if data is not None else 0.4
    teacher_info = {"pfad": str(teacher_path), "sha256": file_sha256(teacher_path)}
    if not resume and (last.exists() or tables_path.exists()):
        raise FileExistsError(f"{run_dir} enthält schon einen Lauf; mit --resume fortsetzen oder anderen Ordner wählen")
    run_dir.mkdir(parents=True, exist_ok=True)
    matcher, scales, start, teacher_payload = load_teacher(teacher_path, device)
    teacher_info["epoche"] = int(teacher_payload["epoch"]) + 1

    # 1. Ziehungen des Teachers
    if tables_path.exists():
        stored = load_payload(tables_path, TABLES_FORMAT)
        if stored["teacher"]["sha256"] != teacher_info["sha256"] or not same(stored["train_config"], asdict(config)):
            raise ValueError("teacher_tables.pt passt nicht zu Teacher oder Konfiguration")
        train_tables, val_reference = stored["train"], stored["val"]
        log(f"Teacher-Ziehungen geladen ({len(train_tables)} train-Szenen)")
    else:
        begin = time.perf_counter()
        train_tables = teacher_tables(matcher, source, "train", scales, dt, config.batch_size, config.max_train_scenes,
                                      device, seed=config.teacher_sample_seed)["candidates"]
        val_reference = teacher_tables(matcher, source, "val", scales, dt, config.batch_size, config.max_val_scenes,
                                       device, start=start)
        save_payload(tables_path, {"format": TABLES_FORMAT, "teacher": teacher_info, "train_config": asdict(config),
                                   "train": train_tables, "val": val_reference})
        log(f"Teacher-Ziehungen: {len(train_tables)} train-Szenen (zufällig, Seed {config.teacher_sample_seed}), "
            f"{len(val_reference['candidates'])} val-Szenen (festes Startrauschen), {time.perf_counter() - begin:.0f} s")
    del matcher
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Original-Student
    cfg = student_cfg(config, scales, device)
    torch.manual_seed(config.seed)
    student = build_student(cfg).to(device)
    scenes = min(source.size("train"), config.max_train_scenes or source.size("train"))
    per_epoch = steps_per_epoch(scenes, config.batch_size)
    optimizer, scheduler = build_optimization(student, cfg, per_epoch)
    z = fixed_z(config.z_seed, student.dim)
    state = {"updates": 0, "windows": 0, "persons": 0, "train_seconds": 0.0, "val_seconds": 0.0}
    first = 0
    if last.exists():
        payload = load_payload(last, FORMAT_STUDENT)
        if not same(payload["train_config"], asdict(config)) or payload["teacher"]["sha256"] != teacher_info["sha256"]:
            raise ValueError("Die Konfiguration oder der Teacher passt nicht zum Lauf, der fortgesetzt werden soll")
        student.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        restore_rng(payload)
        saved_groups, state, first = int(payload["anchor_groups"]), dict(payload["state"]), payload["epoch"] + 1
        groups, _ = pick_groups(student, config, data, scales, dt, device, log, stored=saved_groups)
        z = payload["z"]
        log(f"Student: Fortsetzen nach Epoche {first} von {config.epochs}, "
            + (f"{groups} Ankergruppen wie zuvor" if groups == saved_groups else
               f"{groups} statt {saved_groups} Ankergruppen (kleinere Karte; gleicher Gradient bis auf Rundung)"))
    else:
        transfer = transfer_teacher_weights(student, teacher_payload["model"])
        groups, measured = pick_groups(student, config, data, scales, dt, device, log)
        parameters = count_parameters(student)
        (run_dir / "config.json").write_text(json.dumps(
            {"format": FORMAT_STUDENT, "train": asdict(config), "cfg": plain(cfg), "scales": scales.to_dict(),
             "teacher": teacher_info, "z_norm": float(z.norm()), "anchor_groups": groups, "parameters": parameters,
             "gewichte_aus_teacher": {"geladen": transfer["geladen"], "uebersprungen": len(transfer["uebersprungen"])},
             "steps_per_epoch": per_epoch}, indent=2, ensure_ascii=False), encoding="utf-8")
        (run_dir / "manifest.json").write_text(json.dumps(manifest(
            "student", asdict(config), data, device,
            {"teacher": teacher_info, "anchor_groups": groups, "speichermessung": measured, "parameters": parameters,
             "gewichte_aus_teacher": transfer, "scenes": {"train": source.size("train"), "val": source.size("val")}}),
            indent=2, ensure_ascii=False), encoding="utf-8")
        log(f"Student: {parameters['gesamt']} Parameter, M = {config.num_to_gen}, {per_epoch} Schritte je Epoche, "
            f"{groups} Ankergruppen; aus dem Teacher geladen: {transfer['geladen']}, "
            f"übersprungen {len(transfer['uebersprungen'])} (AdaLN-frei, Form)")
    loop_begin = time.perf_counter()
    for epoch in range(first, config.epochs):
        if stop_after is not None and epoch - first >= stop_after:
            return state
        student.train()
        cuda = device.type == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        begin = time.perf_counter()
        sums = {"loss": 0.0, "windows": 0, "persons": 0}
        updates = 0
        for obs, targets, meta in source.batches("train", config.batch_size, shuffle=True,
                                                 seed=config.seed * 1000 + epoch, limit=config.max_train_scenes):
            tables = [train_tables[int(index)] for index in meta.dataset_index]
            optimizer.zero_grad(set_to_none=True)
            result = student_step(student, obs.to(device), targets.to(device), tables, scales, dt, groups)
            if result is not None:
                norm = torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.OPTIMIZATION.GRAD_NORM_CLIP)
                check_finite(norm, state["updates"] + updates)
                optimizer.step()
                for key in sums:
                    sums[key] += result[key]
            scheduler.step()
            updates += 1
        seconds = time.perf_counter() - begin
        memory = None
        if cuda:
            memory = {"belegt_gib": torch.cuda.max_memory_allocated(device) / GIB,
                      "reserviert_gib": torch.cuda.max_memory_reserved(device) / GIB}
        state["updates"] += updates
        state["windows"] += sums["windows"]
        state["persons"] += sums["persons"]
        state["train_seconds"] += seconds
        checked = epoch == 0 or (epoch + 1) % config.val_every == 0 or epoch == config.epochs - 1
        val, begin = None, time.perf_counter()
        if checked:
            val = validate(student, source, scales, z, dt, config, device, val_reference)
            state["val_seconds"] += time.perf_counter() - begin
        row = {"stufe": "student", "epoch": epoch + 1, "chamfer_m": sums["loss"] / max(sums["windows"], 1),
               "fenster": sums["windows"], "personen": sums["persons"], "schritte": updates,
               "lernrate": optimizer.param_groups[0]["lr"], "train_seconds": seconds,
               "val_seconds": time.perf_counter() - begin if checked else 0.0, "gpu_speicher": memory, "val": val,
               "gesamt": dict(state)}
        append_jsonl(run_dir / "metrics.jsonl", row)
        save_payload(last, {**_student_payload(student, config, cfg, scales, z, teacher_info, epoch),
                            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                            "anchor_groups": groups, "state": dict(state), **rng_state()})
        if (epoch + 1) % config.checkpoint_every == 0:
            save_payload(run_dir / "checkpoints" / f"epoch_{epoch + 1:03d}.pt",
                         _student_payload(student, config, cfg, scales, z, teacher_info, epoch))
        text = (f"Student Epoche {epoch + 1}/{config.epochs}: Chamfer {row['chamfer_m'] * 100:.2f} cm, "
                f"{sums['windows']} Fenster, {updates} Schritte, {seconds:.0f} s")
        if memory is not None:
            text += f", GPU höchstens {memory['reserviert_gib']:.2f} GiB"
        log(_log_val(text, val) + remaining(loop_begin, epoch + 1 - first, config.epochs - epoch - 1)
            + (" (danach z-Probe und Kopf)" if config.score_epochs else ""))
    del optimizer, scheduler
    student.eval()
    for parameter in student.parameters():
        parameter.requires_grad_(False)

    # 3. z-Probe
    probe_path = run_dir / "z_probe.json"
    if not probe_path.exists():
        begin = time.perf_counter()
        base = validate(student, source, scales, z, dt, config, device, val_reference, return_steps=True)
        rows = []
        for seed in config.z_probe_seeds:
            other = validate(student, source, scales, fixed_z(seed, student.dim), dt, config, device, val_reference,
                             return_steps=True)
            gap = (other.pop("_steps") - base["_steps"]).norm(dim=-1)
            rows.append({"z_seed": int(seed), **other, "abstand_zur_wahl_mit_z0_cm": 100 * float(gap.mean()),
                         "anteil_ueber_1cm": float((gap > 0.01).double().mean())})
        base.pop("_steps")
        probe = {"z0": {"z_seed": config.z_seed, **base}, "proben": rows, "sekunden": time.perf_counter() - begin}
        probe_path.write_text(json.dumps(probe, indent=2, ensure_ascii=False), encoding="utf-8")
        gaps = [row["abstand_zur_wahl_mit_z0_cm"] for row in rows]
        tops = [row["top1_cm"] for row in rows]
        log(f"z-Probe: top-1 mit z0 {base['top1_cm']:.2f} cm, mit Seeds {list(config.z_probe_seeds)}: "
            + ", ".join(f"{value:.2f}" for value in tops) + " cm; gewählter Schritt weicht im Mittel um "
            + ", ".join(f"{value:.2f}" for value in gaps) + " cm von z0 ab")

    # 4. Bewertungskopf
    if config.score_epochs:
        train_score_head(student, config, source, scales, z, dt, device, run_dir, groups, val_reference, log)
    return state


def train_score_head(student, config: StudentConfig, source, scales, z, dt, device, run_dir: Path, groups: int,
                     val_reference: dict, log) -> None:
    from easydict import EasyDict

    path = run_dir / "checkpoints" / "score_last.pt"
    torch.manual_seed(config.seed + 1)
    head = ScoreHead(student.model_cfg).to(device)
    scenes = min(source.size("train"), config.max_train_scenes or source.size("train"))
    options = EasyDict({"OPTIMIZATION": {**student.cfg.OPTIMIZATION, "NUM_EPOCHS": config.score_epochs,
                                         "LR": config.score_learning_rate, "WEIGHT_DECAY": config.score_weight_decay}})
    optimizer, scheduler = build_optimization(head, options, steps_per_epoch(scenes, config.batch_size))
    first = 0
    if path.exists():
        payload = load_payload(path, FORMAT_SCORE)
        if not same(payload["train_config"], asdict(config)):
            raise ValueError("Bewertungskopf: Konfiguration passt nicht")
        head.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        restore_rng(payload)
        first = payload["epoch"] + 1
        if first >= config.score_epochs:
            return
        log(f"Bewertungskopf: Fortsetzen nach Epoche {first}")
    else:
        log(f"Bewertungskopf: {sum(p.numel() for p in head.parameters())} Parameter, {config.score_epochs} Epochen "
            f"auf dem abgetrennten Ausgabetoken (Student eingefroren, festes z)")
    z = z.to(device)
    for epoch in range(first, config.score_epochs):
        head.train()
        begin = time.perf_counter()
        sums = {"loss": 0.0, "windows": 0, "points": 0, "hits": 0}
        for obs, targets, _ in source.batches("train", config.batch_size, shuffle=True,
                                              seed=(config.seed + 1) * 1000 + epoch, limit=config.max_train_scenes):
            optimizer.zero_grad(set_to_none=True)
            result = score_step(student, head, obs.to(device), targets.to(device), scales, dt, z, groups)
            if result is not None:
                norm = torch.nn.utils.clip_grad_norm_(head.parameters(), options.OPTIMIZATION.GRAD_NORM_CLIP)
                check_finite(norm, epoch)
                optimizer.step()
                for key in sums:
                    sums[key] += result[key]
            scheduler.step()
        seconds = time.perf_counter() - begin
        checked = epoch == 0 or (epoch + 1) % config.val_every == 0 or epoch == config.score_epochs - 1
        val = validate(student, source, scales, z, dt, config, device, val_reference, head=head) if checked else None
        row = {"stufe": "kopf", "epoch": epoch + 1, "kreuzentropie": sums["loss"] / max(sums["windows"], 1),
               "trifft_naechsten": sums["hits"] / max(sums["points"], 1), "zielpunkte": sums["points"],
               "train_seconds": seconds, "val": val}
        append_jsonl(run_dir / "metrics.jsonl", row)
        save_payload(path, {"format": FORMAT_SCORE, "train_config": asdict(config), "model": head.state_dict(),
                            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "epoch": epoch,
                            **rng_state()})
        log(_log_val(f"Kopf Epoche {epoch + 1}/{config.score_epochs}: Kreuzentropie {row['kreuzentropie']:.3f}, "
                     f"trifft den nächsten Kandidaten {100 * row['trifft_naechsten']:.1f} %, {seconds:.0f} s", val))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    defaults = StudentConfig()
    parser.add_argument("--teacher", required=True, help="checkpoints/last.pt des Ego-Teachers")
    parser.add_argument("--run-dir", required=True)
    for name in ("epochs", "batch_size", "num_to_gen", "anchor_groups", "val_every", "checkpoint_every", "z_seed",
                 "score_epochs", "teacher_sample_seed", "seed"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(defaults, name))
    for name in ("learning_rate", "weight_decay", "memory_limit_gib", "score_learning_rate", "score_weight_decay"):
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(defaults, name))
    parser.add_argument("--z-probe-seeds", type=int, nargs="+", default=list(defaults.z_probe_seeds))
    parser.add_argument("--max-train-scenes", type=int)
    parser.add_argument("--max-val-scenes", type=int)
    parser.add_argument("--device", default="cpu", help="cpu, cuda, mps oder auto")
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    torch.set_num_threads(args.num_threads)
    fields = {name: getattr(args, name) for name in StudentConfig.__dataclass_fields__ if hasattr(args, name)}
    fields["z_probe_seeds"] = tuple(fields["z_probe_seeds"])
    config = StudentConfig(**fields)
    data = load_real_data(config.directory, config.subset)
    resolve = lambda value: Path(value) if Path(value).is_absolute() else ROOT / value  # noqa: E731
    run_dir, teacher = resolve(args.run_dir), resolve(args.teacher)
    train(config, teacher, run_dir, data, pick_device(args.device), resume=args.resume)
    say(f"Fertig: {run_dir} (ausgewertet werden checkpoints/last.pt und checkpoints/score_last.pt)")


if __name__ == "__main__":
    main()
