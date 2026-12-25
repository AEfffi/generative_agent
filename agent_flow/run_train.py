"""Ego-Agent mit Flow Matching trainieren (Bauplan B5): Teacher Forcing auf allen 12 Ankern, wie Policy ``ego_all``.

    .venv/bin/python -m agent_flow.run_train --variant V1 --seed 42 --run-dir outputs/agent_flow/probe/V1_seed42
    … --resume            # setzt einen abgebrochenen Lauf an derselben Stelle fort

Varianten (B7):

``V1``  Ego-Transformer + Flow-Kopf (Hauptmodell)
``V2``  Ego-Transformer + fester Kopf mit dem Verlust der Policy (Wirkung des Kopfs: V1 gegen V2)
``V3``  Kern der Policy ``ego_all`` (neu trainiert) + Flow-Kopf. V1 gegen V3 trennt nicht nur den Kern: V3 sieht
        auch die Wände und nimmt die Eingaben der Policy statt der MoFlow-Merkmale.

Je Szenen-Batch (8 Szenen) gibt es einen Optimierungsschritt. Darin stehen alle 12 Anker der Szenen
(``scenes.ego_anchor_view``: echte Vergangenheit bis zum Anker, Ziel ist der nächste echte Punkt, Kohorte = Startkohorte),
gestapelt zu einem Durchlauf. Jeder gültige Zielpunkt zählt gleich viel. Mit ``--anchor-groups`` laufen die Anker in
Gruppen nacheinander durch Vorwärts- und Rückwärtsrechnung (weniger Speicher, derselbe Gradient, ``backward_batch``);
geschnitten und gestutzt wird weiter einmal je Szenen-Batch. Die Skalen kommen aus train: Min-Max der
MoFlow-Merkmale (``features.fit_stats``), Geschwindigkeitsskala (``scenes.measure_scales``) und die Streuung des
Ein-Schritt-Ziels r je Achse (``measure_residual_scale``).

Ausgewertet wird der **letzte Stand** (``checkpoints/last.pt``), vorab festgelegt wie bei Policy und D1. Alle
``--val-every`` Epochen (und nach der letzten) misst der Lauf auf val zur Beobachtung: den Ein-Schritt-Verlust mit
festen Ziehungen und einen geschlossenen Rollout mit ``--val-worlds`` Welten (JADE_avg, minJADE). Diese Werte wählen
nichts aus. Der Testsplit wird hier nie geladen.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor

from agent_based_pedestrians.data import Observation, Targets
from agent_based_pedestrians.geometry import Walls
from agent_based_pedestrians.scenes import (
    RealData, ego_anchor_view, file_sha256, load_real_data, load_split, make_loader, subset_indices, to_observation,
)

from .features import FeatureStats, anchor_state, fit_stats
from .flow import FlowSettings, draw_pairs, fixed_loss, flow_loss, residual_target, time_grid
from .model import AgentFlowConfig, EgoAgentFlow, count_parameters
from .rollout import sample_futures, world_errors

FORMAT = "agent_flow_run/v1"
ROOT = Path(__file__).resolve().parents[1]
WARMUP_SHARE = 0.05  # wie Policy und MoFlow-Teacher: Anteil der Schritte mit ansteigender Lernrate
FINAL_SHARE = 0.01   # Lernrate am Ende als Anteil des Startwerts
VARIANTS = {"V1": ("transformer", "flow"), "V2": ("transformer", "fixed"), "V3": ("policy", "flow")}
# Kern der eingefrorenen Policy ego_all (outputs/agent_based_pedestrians/schritt_20261114/
# ego_all_distance_track_fill_bw6_seed42/config.json), ohne die Skalen; die kommen wie dort aus train.
POLICY_CORE = {"past_frames": 8, "dt": 0.4, "hidden_dim": 64, "pair_dim": 64, "message_dim": 32, "bandwidth_m": 6.0,
               "use_social": True, "use_walls": True, "kernel": "distance", "lookahead_s": 4.8,
               "neighbor_history": False, "observer_dim": 32, "neighbor_track": True, "fill_history": True,
               "own_position": "absolute"}
VAL_LOSS_SEED = 20261203  # feste Ziehungen für den Ein-Schritt-Verlust auf val, gleich in jeder Epoche


@dataclass(frozen=True)
class TrainConfig:
    variant: str = "V1"
    epochs: int = 96
    batch_size: int = 8              # Szenen je Optimierungsschritt, wie Policy
    learning_rate: float = 5e-4
    weight_decay: float = 0.01
    lr_schedule: str = "cosine"
    clip_norm: float = 1.0
    width: int = 64
    heads: int = 4
    layers: int = 2
    dropout: float = 0.1
    head_width: int = 64
    head_blocks: int = 2
    time_frequencies: int = 4
    bandwidth_m: float = 6.0
    lookahead_s: float = 4.8
    t_schedule: str = "uniform"
    t_mean: float = 0.0
    t_std: float = 1.0
    draws: int = 8
    steps: int = 10
    anchor_groups: int = 1           # Anker je Optimierungsschritt in so vielen Gruppen nacheinander (Speicher)
    val_every: int = 8
    val_worlds: int = 5
    seed: int = 42
    max_train_scenes: int | None = None  # nur für Probeläufe
    max_val_scenes: int | None = None
    directory: str = "data/interim/moflow_bi2009"
    subset: str = "bi2009"

    def __post_init__(self):
        if self.variant not in VARIANTS:
            raise ValueError(f"Unbekannte Variante: {self.variant}")
        if self.lr_schedule not in ("constant", "cosine"):
            raise ValueError("lr_schedule muss constant oder cosine sein")
        if min(self.epochs, self.batch_size, self.val_every, self.val_worlds, self.anchor_groups) < 1 \
                or self.learning_rate <= 0:
            raise ValueError("Epochen, Batchgröße, val_every, val_worlds, anchor_groups und Lernrate müssen positiv sein")
        if self.time_frequencies < 0:
            raise ValueError("time_frequencies darf nicht negativ sein")

    @property
    def flow(self) -> FlowSettings:
        return FlowSettings(self.t_schedule, self.t_mean, self.t_std, self.draws, self.steps)


def learning_rate_at(update: int, total_updates: int, config: TrainConfig) -> float:
    """Wie ``agent_based_pedestrians.run_train.learning_rate_at``: 5 % linear hoch, dann Kosinus bis 1 %."""
    if config.lr_schedule == "constant":
        return config.learning_rate
    warmup = max(1, int(round(WARMUP_SHARE * total_updates)))
    if update < warmup:
        return config.learning_rate * (update + 1) / warmup
    progress = min(1.0, (update - warmup) / max(1, total_updates - warmup))
    return config.learning_rate * (FINAL_SHARE + (1.0 - FINAL_SHARE) * 0.5 * (1.0 + math.cos(math.pi * progress)))


class RealSource:
    """Szenen-Batches aus dem vorhandenen Loader (wie ``agent_based_pedestrians.run_train.RealSource``)."""

    def __init__(self, data: RealData):
        self.data = data

    def size(self, split: str) -> int:
        return len(load_split(self.data, split))

    def batches(self, split: str, batch_size: int, shuffle: bool = False, seed: int = 0, limit: int | None = None):
        dataset = load_split(self.data, split)
        indices = subset_indices(len(dataset), limit, seed=0)  # feste Teilmenge, unabhängig von der Epoche
        for batch in make_loader(dataset, batch_size, shuffle, seed=seed, indices=indices):
            obs, targets = to_observation(batch, self.data.bands)
            yield obs, targets, batch.meta


def anchor_ranges(horizon: int, groups: int) -> list[range]:
    """Die Anker 0 … horizon − 1 in ``groups`` zusammenhängende, möglichst gleich große Gruppen."""
    if not 1 <= groups <= horizon:
        raise ValueError(f"anchor_groups muss zwischen 1 und {horizon} liegen")
    bounds = [round(index * horizon / groups) for index in range(groups + 1)]
    return [range(bounds[index], bounds[index + 1]) for index in range(groups)]


def anchor_batch(obs: Observation, targets: Targets,
                 anchors: range | None = None) -> tuple[Observation, Tensor, Tensor]:
    """Anker eines Szenen-Batches gestapelt (ohne Angabe alle): Beobachtung ``[F·B, ...]``, Ziel ``[F·B,A,2]``,
    gültig ``[F·B,A]``, ankerweise hintereinander."""
    views, goals, valid = [], [], []
    for offset in range(targets.position.shape[2]) if anchors is None else anchors:
        view, target = ego_anchor_view(obs, targets, offset)
        views.append(view)
        goals.append(target.position[:, :, 0])
        valid.append(target.valid[:, :, 0] & view.agents)
    walls = Walls(*(torch.cat([getattr(view.walls, name) for view in views]) for name in ("segments", "normals", "valid")))
    stacked = Observation(torch.cat([view.history for view in views]), torch.cat([view.valid for view in views]),
                          torch.cat([view.agents for view in views]), walls)
    return stacked, torch.cat(goals), torch.cat(valid)



@torch.no_grad()
def measure_residual_scale(source, dt: float, limit: int | None = None) -> dict:
    """Streuung (RMS) und Mittel von r = Δp − v·Δt je Achse über alle gültigen Ein-Schritt-Ziele in train."""
    total = torch.zeros(2, dtype=torch.float64)
    squares = torch.zeros(2, dtype=torch.float64)
    count = 0
    for obs, targets, _ in source.batches("train", 64, limit=limit):
        stacked, goal, valid = anchor_batch(obs, targets)
        _, position, velocity = anchor_state(stacked.history, stacked.valid, stacked.agents, dt)
        residual = (goal - position - velocity * dt)[valid].double()
        total += residual.sum(0)
        squares += residual.square().sum(0)
        count += int(valid.sum())
    if count == 0:
        raise ValueError("Keine Zielpunkte in train")
    return {"rms_m": (squares / count).sqrt().tolist(), "mean_m": (total / count).tolist(), "points": count}


def stacked_loss(model: EgoAgentFlow, stacked: Observation, goal: Tensor, valid: Tensor, settings: FlowSettings,
                 generator: torch.Generator | None, pairs: tuple[Tensor, Tensor] | None = None) -> tuple[Tensor, int]:
    context = model.context(stacked)
    anchor = torch.where(stacked.agents[..., None], stacked.history[:, :, -1], 0.0)
    residual = residual_target(context, goal, anchor, model.config.dt)
    if model.config.head == "fixed":
        return fixed_loss(model, context, residual, valid)
    return flow_loss(model, context, residual, valid, settings, generator, pairs)


def batch_loss(model: EgoAgentFlow, obs: Observation, targets: Targets, settings: FlowSettings,
               generator: torch.Generator) -> tuple[Tensor, int]:
    """Verlust über alle Anker in einem Durchlauf (val); Rückgabe (Verlust, gültige Zielpunkte)."""
    return stacked_loss(model, *anchor_batch(obs, targets), settings, generator)


def backward_batch(model: EgoAgentFlow, obs: Observation, targets: Targets, settings: FlowSettings,
                   generator: torch.Generator, groups: int = 1) -> tuple[float, int]:
    """Verlust eines Szenen-Batches mit Rückwärtsrechnung; Rückgabe (Verlust, gültige Zielpunkte).

    Die Anker laufen in ``groups`` zusammenhängenden Gruppen nacheinander; die Gradienten sammeln sich in ``.grad``.
    Jede Gruppe zählt mit dem Anteil ihrer gültigen Zielpunkte an allen. Rauschen und Zeiten werden vorher für alle
    Zielpunkte gezogen, in derselben Reihenfolge wie in einem Durchlauf. Der Gradient ist damit derselbe wie ohne
    Gruppen, bis auf Rundung (Dropout zieht seine Masken je Durchlauf). Mit ``groups = 1`` ist es genau ein Durchlauf.
    """
    parts = [anchor_batch(obs, targets, anchors) for anchors in anchor_ranges(targets.position.shape[2], groups)]
    counts = [int(valid.sum()) for _, _, valid in parts]
    total = sum(counts)
    if total == 0:
        raise ValueError("Kein gültiger Zielpunkt")
    pairs = draw_pairs(total, settings, generator) if model.config.head == "flow" else None
    loss_sum, start = 0.0, 0
    for (stacked, goal, valid), count in zip(parts, counts):
        if count == 0:
            continue
        part = None if pairs is None else (pairs[0][start:start + count], pairs[1][start:start + count])
        loss, _ = stacked_loss(model, stacked, goal, valid, settings, None, part)
        (loss * (count / total) if len(parts) > 1 else loss).backward()
        loss_sum += float(loss.detach()) * count
        start += count
    return loss_sum / total, total


@torch.no_grad()
def validate(model: EgoAgentFlow, source, config: TrainConfig, device, split: str = "val") -> dict:
    """Ein-Schritt-Verlust (feste Ziehungen) und geschlossener Rollout mit K Welten; nur zur Beobachtung."""
    model.eval()
    flow = model.config.head == "flow"
    worlds = config.val_worlds if flow else 1
    grid = time_grid(config.flow) if flow else None
    loss_sum, points, first_sum, first_points = 0.0, 0, 0.0, 0
    sums: dict[str, float] = {}
    for index, (obs, targets, meta) in enumerate(source.batches(split, config.batch_size, limit=config.max_val_scenes)):
        obs, targets = obs.to(device), targets.to(device)
        generator = torch.Generator().manual_seed(VAL_LOSS_SEED + index)
        loss, count = batch_loss(model, obs, targets, config.flow, generator)
        loss_sum += float(loss) * count
        points += count
        positions = sample_futures(model, obs, targets.position.shape[2], worlds, list(meta.dataset_index), grid)
        first_valid = targets.valid[:, :, 0] & obs.agents
        first = (positions[:, :, :, 0] - targets.position[:, None, :, 0]).norm(dim=-1).mean(1)
        first_sum += float(first[first_valid].sum())
        first_points += int(first_valid.sum())
        for key, value in world_errors(positions, targets, obs.agents).items():
            sums[key] = sums.get(key, 0) + value
    scenes = max(sums.get("scenes", 0), 1)
    result = {key.replace("_sum", "_m"): sums[key] / scenes for key in sums if key.endswith("_sum")}
    unit = "m2" if flow else "m"
    return {**result, f"one_step_loss_{unit}": loss_sum / max(points, 1),
            "first_step_cm": 100 * first_sum / max(first_points, 1), "worlds": worlds,
            "scenes": sums.get("scenes", 0), "persons": sums.get("persons", 0), "one_step_points": points}


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def code_fingerprint() -> dict:
    """SHA-256 über die Python-Dateien dieses Pakets (ohne Tests) und die importierten Policy-Dateien."""
    package = Path(__file__).resolve().parent
    files = sorted(path for path in package.rglob("*.py") if "tests" not in path.relative_to(package).parts)
    policy = ROOT / "agent_based_pedestrians"
    files += [policy / name for name in ("data.py", "geometry.py", "rollout.py", "scenes.py", "model.py", "config.py")]
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(ROOT).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return {"sha256": digest.hexdigest(), "dateien": len(files)}


def manifest(config: TrainConfig, source, device, extra: dict) -> dict:
    info = {"format": FORMAT, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "python": platform.python_version(),
            "torch": torch.__version__, "device": str(device), "threads": torch.get_num_threads(),
            "command": [sys.executable, "-m", "agent_flow.run_train", *sys.argv[1:]], "code": code_fingerprint(),
            **extra}
    try:
        info["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                            check=True).stdout.strip()
        info["git_status"] = subprocess.run(["git", "status", "--short", "--", "agent_flow", "agent_based_pedestrians"],
                                            cwd=ROOT, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        info["git_error"] = repr(error)
    data = getattr(source, "data", None)
    if hasattr(data, "settings"):
        folder = data.settings.path / "original" / data.settings.subset
        info["data_sha256"] = {split: file_sha256(folder / f"{data.settings.subset}_{split}.pkl")
                               for split in ("train", "val")}
        info["scenes"] = {"train": source.size("train"), "val": source.size("val")}
    return info


def build_model_config(config: TrainConfig, stats: FeatureStats, velocity_scale: float, position_scale: float,
                       residual_rms: list[float]) -> AgentFlowConfig:
    core, head = VARIANTS[config.variant]
    policy = None
    if core == "policy":
        policy = {**POLICY_CORE, "position_scale_m": position_scale, "velocity_scale_mps": velocity_scale}
    return AgentFlowConfig(core=core, head=head, width=config.width, heads=config.heads, layers=config.layers,
                           dropout=config.dropout, head_width=config.head_width, head_blocks=config.head_blocks,
                           time_frequencies=config.time_frequencies, bandwidth_m=config.bandwidth_m, lookahead_s=config.lookahead_s,
                           velocity_scale_mps=velocity_scale, residual_rms_m=tuple(residual_rms),
                           feature_min=stats.minimum, feature_max=stats.maximum, policy=policy)


def save_checkpoint(path: Path, model, optimizer, config: TrainConfig, epoch: int, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    payload = {"format": FORMAT, "train_config": asdict(config), "model_config": model.config.to_dict(),
               "model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
               "torch_rng": torch.get_rng_state(), **state}
    if torch.cuda.is_available():
        payload["cuda_rng"] = torch.cuda.get_rng_state_all()
    torch.save(payload, temporary)
    temporary.replace(path)


def load_model(checkpoint: Path, device="cpu") -> tuple[EgoAgentFlow, dict]:
    """Modell aus einem Checkpoint dieses Runners, im Auswertungsmodus."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("format") != FORMAT:
        raise ValueError(f"{checkpoint} ist kein Checkpoint von {FORMAT}")
    model = EgoAgentFlow(AgentFlowConfig(**payload["model_config"])).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    return model, payload


def prepare(config: TrainConfig, source, data: RealData | None, log=print) -> tuple[AgentFlowConfig, dict]:
    """Skalen aus train messen und die Modellkonfiguration bauen."""
    begin = time.perf_counter()
    stats = fit_stats(data.train)
    residual = measure_residual_scale(source, data.settings.dt, limit=config.max_train_scenes)
    model_config = build_model_config(config, stats, data.velocity_scale_mps, data.position_scale_m, residual["rms_m"])
    log(f"Skalen aus train ({time.perf_counter() - begin:.0f} s): r-Streuung {residual['rms_m'][0]:.4f} / "
        f"{residual['rms_m'][1]:.4f} m (x/y), Mittel {residual['mean_m'][0]:+.4f} / {residual['mean_m'][1]:+.4f} m, "
        f"{residual['points']} Zielpunkte; Geschwindigkeitsskala {data.velocity_scale_mps:.4f} m/s")
    extra = {"feature_stats": stats.to_dict(), "residual": residual,
             "scales": {"velocity_scale_mps": data.velocity_scale_mps, "position_scale_m": data.position_scale_m,
                        "quelle": "train (scenes.measure_scales, features.fit_stats, measure_residual_scale)"}}
    return model_config, extra


def train(config: TrainConfig, run_dir: Path, source, model_config: AgentFlowConfig, extra: dict,
          device=torch.device("cpu"), resume: bool = False, stop_after: int | None = None, log=print) -> dict:
    """Trainieren oder fortsetzen. ``stop_after`` beendet nach so vielen Epochen (für Tests des Fortsetzens)."""
    run_dir = Path(run_dir)
    device = torch.device(device)
    last = run_dir / "checkpoints" / "last.pt"
    torch.manual_seed(config.seed)
    model = EgoAgentFlow(model_config).to(device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config.learning_rate, weight_decay=config.weight_decay)
    state = {"updates": 0, "target_points": 0, "scene_exposures": 0, "train_seconds": 0.0}
    scenes_per_epoch = min(source.size("train"), config.max_train_scenes or source.size("train"))
    total_updates = config.epochs * math.ceil(scenes_per_epoch / config.batch_size)
    start = 0
    if resume:
        # Auf die CPU laden: Die Zufallszustände müssen CPU-ByteTensoren bleiben (torch.set_rng_state und
        # torch.cuda.set_rng_state_all lehnen GPU-Tensoren ab). Modell und Optimierer legen ihre Werte selbst aufs Gerät.
        payload = torch.load(last, map_location="cpu", weights_only=False)
        if json.loads(json.dumps(payload["train_config"])) != json.loads(json.dumps(asdict(config))):
            raise ValueError("Die Konfiguration passt nicht zum Lauf, der fortgesetzt werden soll")
        if json.loads(json.dumps(payload["model_config"])) != json.loads(json.dumps(model_config.to_dict())):
            raise ValueError("Die gemessenen Skalen passen nicht zum Lauf, der fortgesetzt werden soll")
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        torch.set_rng_state(payload["torch_rng"])
        if "cuda_rng" in payload and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(payload["cuda_rng"])
        state = {key: payload[key] for key in state}
        start = payload["epoch"] + 1
    else:
        if last.exists():
            raise FileExistsError(f"{run_dir} enthält schon einen Lauf; mit --resume fortsetzen oder anderen Ordner wählen")
        run_dir.mkdir(parents=True, exist_ok=True)
        parameters = count_parameters(model)
        (run_dir / "config.json").write_text(json.dumps({"format": FORMAT, "train": asdict(config),
                                                         "model": model_config.to_dict(), "parameters": parameters},
                                                        indent=2), encoding="utf-8")
        (run_dir / "manifest.json").write_text(json.dumps(manifest(config, source, device,
                                                                   {**extra, "parameters": parameters}),
                                                          indent=2, ensure_ascii=False), encoding="utf-8")
        log(f"{config.variant}: Kern {model_config.core}, Kopf {model_config.head}, Parameter {parameters}")
    for epoch in range(start, config.epochs):
        if stop_after is not None and epoch - start >= stop_after:
            break
        model.train()
        cuda = device.type == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        begin, loss_sum, points, scenes, updates = time.perf_counter(), 0.0, 0, 0, 0
        for obs, targets, _ in source.batches("train", config.batch_size, shuffle=True,
                                              seed=config.seed * 1000 + epoch, limit=config.max_train_scenes):
            obs, targets = obs.to(device), targets.to(device)
            update = state["updates"] + updates
            for group in optimizer.param_groups:
                group["lr"] = learning_rate_at(update, total_updates, config)
            generator = torch.Generator().manual_seed(config.seed * 1_000_003 + update)
            optimizer.zero_grad(set_to_none=True)
            loss, count = backward_batch(model, obs, targets, config.flow, generator, config.anchor_groups)
            torch.nn.utils.clip_grad_norm_(trainable, config.clip_norm, error_if_nonfinite=True)
            optimizer.step()
            loss_sum += loss * count
            points += count
            scenes += obs.agents.shape[0]
            updates += 1
        seconds = time.perf_counter() - begin
        memory = None
        if cuda:  # Spitze im Training dieser Epoche (ohne val), in GiB
            memory = {"allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
                      "reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30}
        state["updates"] += updates
        state["target_points"] += points
        state["scene_exposures"] += scenes
        state["train_seconds"] += seconds
        begin = time.perf_counter()
        checked = (epoch + 1) % config.val_every == 0 or epoch == config.epochs - 1
        val = validate(model, source, config, device) if checked else None
        unit = "m2" if model_config.head == "flow" else "m"
        row = {"epoch": epoch, "variant": config.variant, f"train_loss_{unit}": loss_sum / max(points, 1),
               "target_points": points, "scenes": scenes, "updates": updates,
               "learning_rate": optimizer.param_groups[0]["lr"], "train_seconds": seconds,
               "val_seconds": time.perf_counter() - begin, "gpu_memory": memory, "val": val,
               "total": {key: state[key] for key in state}}
        with open(run_dir / "metrics.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        save_checkpoint(last, model, optimizer, config, epoch, state)
        result = ""
        if val is not None:
            result = (f"; val JADE_avg {val['JADE_avg_m']:.3f} m, minJADE {val['minJADE_m']:.3f} m "
                      f"(K = {val['worlds']}), erster Schritt {val['first_step_cm']:.1f} cm")
        if memory is not None:
            result += f"; GPU-Speicher höchstens {memory['reserved_gib']:.2f} GiB"
        log(f"Epoche {epoch + 1}/{config.epochs} ({config.variant}): Verlust {row[f'train_loss_{unit}']:.5f} {unit}, "
            f"{points} Zielpunkte, {updates} Schritte, {seconds:.0f} s{result}")
    return state


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    defaults = TrainConfig()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--variant", default=defaults.variant, choices=sorted(VARIANTS))
    for name in ("epochs", "batch_size", "width", "heads", "layers", "head_width", "head_blocks", "time_frequencies",
                 "draws", "steps", "anchor_groups", "val_every", "val_worlds", "seed"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(defaults, name))
    for name in ("learning_rate", "weight_decay", "clip_norm", "dropout", "bandwidth_m", "lookahead_s", "t_mean",
                 "t_std"):
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(defaults, name))
    parser.add_argument("--lr-schedule", default=defaults.lr_schedule, choices=("constant", "cosine"))
    parser.add_argument("--t-schedule", default=defaults.t_schedule, choices=("logit_normal", "uniform"))
    parser.add_argument("--max-train-scenes", type=int)
    parser.add_argument("--max-val-scenes", type=int)
    parser.add_argument("--device", default="cpu", help="cpu, cuda, mps oder auto")
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    torch.set_num_threads(args.num_threads)
    fields = {name: getattr(args, name) for name in TrainConfig.__dataclass_fields__ if hasattr(args, name)}
    config = TrainConfig(**fields)
    data = load_real_data(config.directory, config.subset)
    source = RealSource(data)
    model_config, extra = prepare(config, source, data)
    run_dir = Path(args.run_dir) if Path(args.run_dir).is_absolute() else ROOT / args.run_dir
    train(config, run_dir, source, model_config, extra, pick_device(args.device), resume=args.resume)
    print(f"Fertig: {run_dir} (ausgewertet wird checkpoints/last.pt)")


if __name__ == "__main__":
    main()
