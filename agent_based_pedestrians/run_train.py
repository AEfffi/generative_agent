"""Ego-Policy auf echten Daten trainieren: Einzelaktionen oder gemeinsame Rollouts.

    .venv/bin/python -m agent_based_pedestrians.run_train --mode ego_one_step --anchors all \\
        --run-dir outputs/agent_based_pedestrians/pilot/ego_all
    .venv/bin/python -m agent_based_pedestrians.run_train --mode joint_rollout \\
        --run-dir outputs/agent_based_pedestrians/pilot/joint
    … --resume            # setzt einen abgebrochenen Lauf an derselben Stelle fort

Zwei Trainingsarten für dieselbe Architektur:

``ego_one_step``   Nächste eigene Aktion aus echten Beobachtungen. ``--anchors first`` nutzt je Person
                   und Szene nur den ersten Zukunftspunkt; ``--anchors all`` bildet an allen zwölf
                   Rasterzeitpunkten ein Ein-Schritt-Beispiel aus echten Messungen
                   (``scenes.ego_anchor_view``) und hat damit dieselben echten Zielpunkte wie der
                   gemeinsame Rollout. Im Rechengraphen steht nie eine vorhergesagte Position.
``joint_rollout``  Gemeinsame freie Rollouts mit Curriculum über die Horizonte (Standard 1, 4, 8, 12
                   Schritte, gleich viele Epochen je Stufe, der Rest für die letzte).

Weitere Schalter (seit dem Pilot vom 13.11.):

``--kernel approach``     Nachbarn nach dem engsten Abstand gewichten, den sie bei gleichbleibender Bewegung
                          erreichen (``config.ModelConfig.kernel``); ``--bandwidth-m`` ändert die Bandbreite.
``--neighbor-history``    Die Zielperson sieht von jedem Nachbarn nicht nur Position und Geschwindigkeit jetzt,
                          sondern eine Zusammenfassung seiner beobachteten acht Punkte.
``--neighbor-track``      Stattdessen die acht beobachteten Punkte jedes Nachbarn direkt, relativ zur jetzigen
                          Position der Zielperson (8 × 3 Zahlen je Paar), ohne Zusammenfassung.
``--fill-history``        Vorverarbeitung der Bahnen: Punkte vor dem ersten Erscheinen einer Person werden mit ihrer
                          ersten beobachteten Position gefüllt, Geschwindigkeit null; jeder Punkt trägt Position,
                          Geschwindigkeit und die Angabe „beobachtet“ (``data.fill_history``).
``--anchors first``       Nur der nächste Schritt je Szene. Die Szenen starten alle 0,4 s; so kommt jeder gemessene
                          Zeitpunkt genau einmal vor, mit allen dann anwesenden Personen. ``--val-every`` spart die
                          Validierung in Zwischenepochen, weil dann viele kurze Epochen nötig sind.
``--exit-speed-mps``      Versuch zum Austritt: Wer keinen nächsten Messpunkt hat, bekommt ein gesetztes Ziel
                          (0 = bleibt stehen; 420 = geht mit 420 m/s weiter, also 168 m je Schritt). Ohne Angabe
                          hat diese Person für den Schritt kein Lernziel. Nur Training; Validierung und Auswertung
                          rechnen weiter ausschließlich mit gemessenen Punkten.
``--lr-schedule cosine``  Lernrate steigt in den ersten 5 % der Schritte linear an und fällt dann als
                          Kosinus auf 1 % des Startwerts. Im Pilot schwankte der Validierungsfehler bei
                          fester Lernrate von Epoche zu Epoche um bis zu 0,05 m.
``--seed``                Startgewichte und Reihenfolge der Szenen; für Wiederholungen je Seed ein Lauf.

Je Szenen-Batch gibt es in beiden Arten genau einen Optimizerschritt. Jede Epoche schreibt eine Zeile
nach ``metrics.jsonl``: Verlust, echte Zielpunkte, Szenen, Optimizerschritte, Rechenzeit und die
Validierung. Ausgewählt wird in beiden Arten nach derselben Größe: Szenenfehler (JADE, K = 1) eines
freien 12-Schritt-Rollouts auf dem Validierungssplit. ``checkpoints/last.pt`` enthält alles für die
Fortsetzung, ``checkpoints/best.pt`` den besten Stand. Der Testsplit wird hier nie geladen.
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
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from .config import ModelConfig
from .data import Observation, Targets
from .evaluate import metric_sums
from .model import EgoPolicy
from .rollout import rollout
from .scenes import (
    RealData, ego_anchor_view, file_sha256, load_real_data, load_split, make_loader, subset_indices, to_observation,
)
from .train import objective

FORMAT = "agent_based_pedestrians_run/v2"  # v2: Kernwahl, Bandbreite und Lernratenplan in der Konfiguration
READABLE = (FORMAT, "agent_based_pedestrians_run/v1")  # Checkpoints des Pilots bleiben auswertbar
WARMUP_SHARE = 0.05  # von Hand gesetzt wie beim MoFlow-Teacher: Anteil der Schritte mit ansteigender Lernrate
FINAL_SHARE = 0.01  # von Hand gesetzt: Lernrate am Ende als Anteil des Startwerts
ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {"full": {}, "no_social": {"use_social": False}, "no_walls": {"use_walls": False}}


@dataclass(frozen=True)
class TrainConfig:
    mode: str = "ego_one_step"
    anchors: str = "all"  # nur ego_one_step: "first" oder "all"
    variant: str = "full"
    epochs: int = 8
    batch_size: int = 8  # Szenen je Optimizerschritt
    learning_rate: float = 1e-3  # von Hand gesetzt: Startwert aus dem Smoke-Test, nicht abgestimmt
    lr_schedule: str = "constant"  # "constant" (Pilot) oder "cosine"
    weight_decay: float = 0.0
    kernel: str = "distance"  # "distance" (Pilot) oder "approach"
    bandwidth_m: float = 1.5  # von Hand gesetzt wie im Gerüst und in der Social-GRU
    lookahead_s: float = 4.8  # nur approach: Vorhersagehorizont
    neighbor_history: bool = False  # True: eine Zusammenfassung der beobachteten Bahn jedes Nachbarn geht mit ein
    neighbor_track: bool = False  # True: die acht beobachteten Punkte jedes Nachbarn gehen direkt mit ein
    fill_history: bool = False  # True: fehlende frühere Punkte mit der ersten beobachteten Position füllen
    own_position: str = "absolute"  # "relative": eigene Bahn relativ zum eigenen Anker, Ort nur über die Wände
    val_every: int = 1  # Validierung nach jeder so vielten Epoche (und immer nach der letzten)
    # Austritt (nur ego_one_step): Wer am Anker gemessen ist, aber keinen nächsten Messpunkt hat.
    #   None   kein Lernziel für diesen Schritt (Standard)
    #   0.0    gesetztes Ziel „bleibt stehen“
    #   > 0    gesetztes Ziel „geht mit dieser Geschwindigkeit in m/s in seiner Gehrichtung weiter“ (Versuch)
    exit_speed_mps: float | None = None
    curriculum: tuple[int, ...] = (1, 4, 8, 12)  # nur joint_rollout
    horizon: int = 12
    seed: int = 42
    max_train_scenes: int | None = None  # nur für Probeläufe
    max_val_scenes: int | None = None
    directory: str = "data/interim/moflow_bi2009"
    subset: str = "bi2009"

    def __post_init__(self):
        if self.mode not in ("ego_one_step", "joint_rollout"):
            raise ValueError("mode muss ego_one_step oder joint_rollout sein")
        if self.anchors not in ("first", "all"):
            raise ValueError("anchors muss first oder all sein")
        if self.variant not in VARIANTS:
            raise ValueError(f"Unbekannte Variante: {self.variant}")
        if self.lr_schedule not in ("constant", "cosine"):
            raise ValueError("lr_schedule muss constant oder cosine sein")
        if self.own_position not in ("absolute", "relative"):
            raise ValueError("own_position muss absolute oder relative sein")
        if self.val_every < 1:
            raise ValueError("val_every muss mindestens 1 sein")
        if self.exit_speed_mps is not None:
            if self.mode != "ego_one_step":
                raise ValueError("exit_speed_mps gibt es nur für ego_one_step")
            if not (math.isfinite(self.exit_speed_mps) and self.exit_speed_mps >= 0):
                raise ValueError("exit_speed_mps muss eine endliche Zahl ab 0 sein")
        if self.epochs < 1 or self.batch_size < 1 or self.horizon < 1 or self.learning_rate <= 0:
            raise ValueError("Epochen, Batchgröße, Horizont und Lernrate müssen positiv sein")
        if not self.curriculum or list(self.curriculum) != sorted(self.curriculum) or self.curriculum[-1] != self.horizon:
            raise ValueError("Das Curriculum muss aufsteigen und beim vollen Horizont enden")


def curriculum_horizon(epoch: int, config: TrainConfig) -> int:
    """Horizont des gemeinsamen Rollouts in Epoche ``epoch`` (ab 0): gleich viele Epochen je Stufe.

    Die letzte Epoche trainiert immer am vollen Horizont, auch wenn es weniger Epochen als Stufen gibt.
    """
    if config.mode != "joint_rollout":
        return 1
    if epoch >= config.epochs - 1:
        return int(config.curriculum[-1])
    stage = min(len(config.curriculum) - 1, epoch * len(config.curriculum) // config.epochs)
    return int(config.curriculum[stage])


class RealSource:
    """Szenen-Batches aus dem vorhandenen Loader, mit den Wänden der jeweiligen Aufnahme."""

    def __init__(self, data: RealData):
        self.data = data

    def size(self, split: str) -> int:
        return len(load_split(self.data, split))

    def batches(self, split: str, batch_size: int, shuffle: bool = False, seed: int = 0, limit: int | None = None,
                indices: list[int] | None = None):
        dataset = load_split(self.data, split)
        if indices is None:
            indices = subset_indices(len(dataset), limit, seed=0)  # feste Teilmenge, unabhängig von der Epoche
        for batch in make_loader(dataset, batch_size, shuffle, seed=seed, indices=indices):
            obs, targets = to_observation(batch, self.data.bands)
            yield obs, targets, batch.meta


def model_config(config: TrainConfig, position_scale_m: float, velocity_scale_mps: float) -> ModelConfig:
    return ModelConfig(position_scale_m=position_scale_m, velocity_scale_mps=velocity_scale_mps, kernel=config.kernel,
                       bandwidth_m=config.bandwidth_m, lookahead_s=config.lookahead_s,
                       neighbor_history=config.neighbor_history, neighbor_track=config.neighbor_track,
                       fill_history=config.fill_history, own_position=config.own_position,
                       **VARIANTS[config.variant])


def learning_rate_at(update: int, total_updates: int, config: TrainConfig) -> float:
    """Lernrate für den Optimizerschritt ``update`` (ab 0); hängt nur vom Zähler ab und übersteht so das Fortsetzen."""
    if config.lr_schedule == "constant":
        return config.learning_rate
    warmup = max(1, int(round(WARMUP_SHARE * total_updates)))
    if update < warmup:
        return config.learning_rate * (update + 1) / warmup
    progress = min(1.0, (update - warmup) / max(1, total_updates - warmup))
    return config.learning_rate * (FINAL_SHARE + (1.0 - FINAL_SHARE) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def exit_targets(view: Observation, target: Targets, speed_mps: float, dt: float) -> Targets:
    """Gesetztes Ziel für Personen ohne gemessenen nächsten Punkt (Austritt); nur als Trainingsversuch.

    ``speed_mps = 0``: Das Ziel ist die jetzige Position, die Person „bleibt stehen“. ``speed_mps > 0``: Das Ziel
    liegt ``speed_mps · dt`` weiter in der Richtung des letzten gemessenen Schritts; ohne bekannten letzten Schritt
    bleibt die Person ohne Ziel. Gemessene Ziele bleiben unverändert. Validierung und Auswertung benutzen diese
    Ziele nie.
    """
    gone = view.agents & ~target.valid[:, :, 0]
    anchor = view.history[:, :, -1]
    step = anchor - view.history[:, :, -2]
    length = step.norm(dim=-1, keepdim=True)
    moving = view.valid[..., -1] & view.valid[..., -2] & (length[..., 0] > 1e-6)
    direction = torch.where(moving[..., None], step / length.clamp_min(1e-6), torch.zeros_like(step))
    placed = gone & (moving | (speed_mps == 0))
    goal = anchor + direction * speed_mps * dt
    position = torch.where(placed[:, :, None, None], goal[:, :, None], target.position)
    return Targets(position, target.valid | placed[..., None], target.strict)


def training_loss(model, obs, targets, config: TrainConfig, horizon: int):
    """Verlust eines Szenen-Batches und Zahl der Zielpunkte darin (echte, dazu gesetzte Austrittsziele, falls gewählt)."""
    if config.mode == "joint_rollout":
        return objective(model, obs, targets, "joint_rollout", horizon)
    offsets = range(targets.position.shape[2]) if config.anchors == "all" else range(1)
    total, count = 0.0, 0
    for offset in offsets:
        view, target = ego_anchor_view(obs, targets, offset)
        if config.exit_speed_mps is not None:
            target = exit_targets(view, target, config.exit_speed_mps, model.config.dt)
        if not bool((target.valid[:, :, 0] & view.agents).any()):
            continue
        loss, points = objective(model, view, target, "ego_one_step")
        total = total + loss * points
        count += points
    if count == 0:
        raise ValueError("Kein gültiger Zielpunkt im Batch")
    return total / count, count


@torch.no_grad()
def validate(model, source, config: TrainConfig, device, split: str = "val") -> dict:
    """Freier Rollout über den vollen Horizont (K = 1) und Ein-Schritt-Fehler am Szenenanker.

    Läuft der freie Rollout davon (Positionen nicht mehr endlich, etwa beim Versuch mit sehr schnellem Austritt),
    bricht das Training nicht ab: Die Rolloutfehler gelten dann als unendlich, ``diverged_batches`` zählt die
    betroffenen Batches, und der Ein-Schritt-Fehler bleibt gemessen.
    """
    model.eval()
    sums: dict[str, float] = {}
    one_step, points, diverged = 0.0, 0, 0
    for obs, targets, _ in source.batches(split, config.batch_size, limit=config.max_val_scenes):
        obs, targets = obs.to(device), targets.to(device)
        first = obs.history[:, :, -1] + model(obs).displacement  # derselbe erste Schritt wie im Rollout
        valid = targets.valid[:, :, 0] & obs.agents
        error = (first - targets.position[:, :, 0]).norm(dim=-1)
        one_step += float(error[valid].sum())
        points += int(valid.sum())
        try:
            positions = rollout(model, obs, config.horizon).positions
            batch_sums = metric_sums(positions, targets, obs.agents)
        except ValueError as problem:
            if "finite" not in str(problem):
                raise
            diverged += 1
            continue
        for key, value in batch_sums.items():
            sums[key] = value if key == "horizon_steps" else sums.get(key, 0) + value
    if diverged or not sums:
        rollout_errors = dict.fromkeys(("JADE_m", "JFDE_m", "ADE_m", "FDE_m"), math.inf)
    else:
        persons, scenes = max(sums["persons"], 1), max(sums["scenes"], 1)
        rollout_errors = {"JADE_m": sums["JADE_sum"] / scenes, "JFDE_m": sums["JFDE_sum"] / scenes,
                          "ADE_m": sums["ADE_sum"] / persons, "FDE_m": sums["FDE_sum"] / persons}
    return {**rollout_errors, "one_step_cm": 100 * one_step / max(points, 1), "persons": sums.get("persons", 0),
            "scenes": sums.get("scenes", 0), "one_step_points": points, "diverged_batches": diverged}


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def code_fingerprint() -> dict:
    """SHA-256 über die Python-Dateien dieses Pakets (ohne Tests): Welcher Code hat einen Lauf erzeugt?

    Das Paket ist nicht unter Versionskontrolle; ``git_commit`` allein sagt darüber nichts.
    """
    package = Path(__file__).resolve().parent
    files = sorted(path for path in package.rglob("*.py") if "tests" not in path.relative_to(package).parts)
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(package).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return {"sha256": digest.hexdigest(), "dateien": len(files)}


def manifest(config: TrainConfig, source, device) -> dict:
    info = {"format": FORMAT, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "python": platform.python_version(),
            "torch": torch.__version__, "device": str(device), "threads": torch.get_num_threads(),
            "command": [sys.executable, "-m", "agent_based_pedestrians.run_train", *sys.argv[1:]],
            "code": code_fingerprint()}
    try:
        info["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                            check=True).stdout.strip()
        info["git_status"] = subprocess.run(["git", "status", "--short", "--", "agent_based_pedestrians"], cwd=ROOT,
                                            capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        info["git_error"] = repr(error)
    data = getattr(source, "data", None)
    if hasattr(data, "settings"):  # echte Daten; synthetische Quellen der Tests haben keine Dateien
        folder = data.settings.path / "original" / data.settings.subset
        info["data_sha256"] = {split: file_sha256(folder / f"{data.settings.subset}_{split}.pkl") for split in ("train", "val")}
        info["geometry"] = {"quelle": "Gangbreite aus dem Aufnahmenamen, Wandbereich in x aus dem Trainingssplit "
                                      "(moflow_objectives.walls.measure_wall_bands)",
                            "bands": {key: band.to_dict() for key, band in data.bands.items()}}
        info["scales"] = {"position_scale_m": data.position_scale_m, "velocity_scale_mps": data.velocity_scale_mps,
                          "quelle": "Trainingssplit (scenes.measure_scales)", "contact_m": data.contact_m}
        info["scenes"] = {"train": source.size("train"), "val": source.size("val")}
    return info


def save_checkpoint(path: Path, model, optimizer, config: TrainConfig, epoch: int, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save({"format": FORMAT, "train_config": asdict(config), "model_config": asdict(model.config),
                "model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                "torch_rng": torch.get_rng_state(), **state}, temporary)
    temporary.replace(path)


def load_policy(checkpoint: Path, device="cpu") -> tuple[EgoPolicy, dict]:
    """Modell aus einem Checkpoint dieses Runners, im Auswertungsmodus."""
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    if payload.get("format") not in READABLE:
        raise ValueError(f"{checkpoint} ist kein Checkpoint von {READABLE}")
    model = EgoPolicy(ModelConfig(**payload["model_config"])).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    return model, payload


def train(config: TrainConfig, run_dir: Path, source, scales: tuple[float, float], device=torch.device("cpu"),
          resume: bool = False, stop_after: int | None = None, log=print) -> dict:
    """Trainieren oder fortsetzen. ``stop_after`` beendet nach so vielen Epochen (für Tests des Fortsetzens)."""
    run_dir = Path(run_dir)
    last, best = run_dir / "checkpoints" / "last.pt", run_dir / "checkpoints" / "best.pt"
    torch.manual_seed(config.seed)
    model = EgoPolicy(model_config(config, *scales)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    state = {"best_JADE_m": float("inf"), "best_epoch": None, "updates": 0, "target_points": 0, "scene_exposures": 0,
             "train_seconds": 0.0}
    scenes_per_epoch = min(source.size("train"), config.max_train_scenes or source.size("train"))
    total_updates = config.epochs * math.ceil(scenes_per_epoch / config.batch_size)
    start = 0
    if resume:
        payload = torch.load(last, map_location=device, weights_only=False)
        earlier = {**asdict(TrainConfig()), **payload["train_config"]}  # später eingeführte Einstellungen: Standardwert
        if json.loads(json.dumps(earlier)) != json.loads(json.dumps(asdict(config))):
            raise ValueError("Die Konfiguration passt nicht zum Lauf, der fortgesetzt werden soll")
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        torch.set_rng_state(payload["torch_rng"])
        state = {key: payload[key] for key in state}
        start = payload["epoch"] + 1
    else:
        if last.exists():
            raise FileExistsError(f"{run_dir} enthält schon einen Lauf; mit --resume fortsetzen oder anderen Ordner wählen")
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(json.dumps({"format": FORMAT, "train": asdict(config),
                                                         "model": asdict(model.config)}, indent=2), encoding="utf-8")
        (run_dir / "manifest.json").write_text(json.dumps(manifest(config, source, device), indent=2, ensure_ascii=False),
                                               encoding="utf-8")
    for epoch in range(start, config.epochs):
        if stop_after is not None and epoch - start >= stop_after:
            break
        horizon = curriculum_horizon(epoch, config)
        model.train()
        begin, loss_sum, points, scenes, updates = time.perf_counter(), 0.0, 0, 0, 0
        for obs, targets, _ in source.batches("train", config.batch_size, shuffle=True,
                                              seed=config.seed * 1000 + epoch, limit=config.max_train_scenes):
            obs, targets = obs.to(device), targets.to(device)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate_at(state["updates"] + updates, total_updates, config)
            optimizer.zero_grad(set_to_none=True)
            loss, count = training_loss(model, obs, targets, config, horizon)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            loss_sum += float(loss.detach()) * count
            points += count
            scenes += obs.agents.shape[0]
            updates += 1
        seconds = time.perf_counter() - begin
        state["updates"] += updates
        state["target_points"] += points
        state["scene_exposures"] += scenes
        state["train_seconds"] += seconds
        begin = time.perf_counter()
        checked = (epoch + 1) % config.val_every == 0 or epoch == config.epochs - 1
        val = validate(model, source, config, device) if checked else None
        improved = checked and val["JADE_m"] < state["best_JADE_m"]
        if improved:
            state["best_JADE_m"], state["best_epoch"] = val["JADE_m"], epoch
        row = {"epoch": epoch, "mode": config.mode, "anchors": config.anchors if config.mode == "ego_one_step" else None,
               "horizon": horizon, "train_loss_m": loss_sum / max(points, 1), "target_points": points, "scenes": scenes,
               "updates": updates, "learning_rate": optimizer.param_groups[0]["lr"], "train_seconds": seconds,
               "val_seconds": time.perf_counter() - begin,
               "val": val, "best": improved, "total": {key: state[key] for key in ("updates", "target_points",
                                                                                     "scene_exposures", "train_seconds")}}
        with open(run_dir / "metrics.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        save_checkpoint(last, model, optimizer, config, epoch, state)
        if improved:
            save_checkpoint(best, model, optimizer, config, epoch, state)
        result = "" if val is None else (f"; val JADE {val['JADE_m']:.3f} m, ein Schritt {val['one_step_cm']:.1f} cm"
                                         f"{' (bester Stand)' if improved else ''}")
        if val is not None and val.get("diverged_batches"):
            result += f", freier Rollout in {val['diverged_batches']} Batches nicht endlich"
        log(f"Epoche {epoch + 1}/{config.epochs} ({config.mode}, Horizont {horizon}): Verlust {row['train_loss_m']:.4f} m, "
            f"{points} Zielpunkte, {updates} Schritte, {seconds:.0f} s{result}")
    return state


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    defaults = TrainConfig()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--mode", default=defaults.mode, choices=("ego_one_step", "joint_rollout"))
    parser.add_argument("--anchors", default=defaults.anchors, choices=("first", "all"))
    parser.add_argument("--variant", default=defaults.variant, choices=sorted(VARIANTS))
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--lr-schedule", default=defaults.lr_schedule, choices=("constant", "cosine"))
    parser.add_argument("--weight-decay", type=float, default=defaults.weight_decay)
    parser.add_argument("--kernel", default=defaults.kernel, choices=("distance", "approach"))
    parser.add_argument("--bandwidth-m", type=float, default=defaults.bandwidth_m)
    parser.add_argument("--lookahead-s", type=float, default=defaults.lookahead_s)
    parser.add_argument("--neighbor-history", action="store_true",
                        help="Zusammenfassung der beobachteten acht Punkte jedes Nachbarn als Eingabe")
    parser.add_argument("--fill-history", action="store_true",
                        help="fehlende frühere Punkte mit der ersten beobachteten Position füllen (Geschwindigkeit null)")
    parser.add_argument("--val-every", type=int, default=defaults.val_every)
    parser.add_argument("--own-position", default=defaults.own_position, choices=("absolute", "relative"),
                        help="eigene Bahn absolut (Standard) oder relativ zum eigenen jetzigen Punkt")
    parser.add_argument("--exit-speed-mps", type=float,
                        help="Versuch: gesetztes Ziel für Personen ohne nächsten Messpunkt; 0 = bleibt stehen, "
                             "> 0 = geht so schnell (m/s) in Gehrichtung weiter. Ohne Angabe: kein Ziel")
    parser.add_argument("--neighbor-track", action="store_true",
                        help="die acht beobachteten Punkte jedes Nachbarn direkt als Eingabe (relativ zur Zielperson)")
    parser.add_argument("--curriculum", type=int, nargs="+", default=list(defaults.curriculum))
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--max-train-scenes", type=int)
    parser.add_argument("--max-val-scenes", type=int)
    parser.add_argument("--device", default="cpu", help="cpu, cuda, mps oder auto")
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    torch.set_num_threads(args.num_threads)
    config = TrainConfig(mode=args.mode, anchors=args.anchors, variant=args.variant, epochs=args.epochs,
                         batch_size=args.batch_size, learning_rate=args.learning_rate, lr_schedule=args.lr_schedule,
                         weight_decay=args.weight_decay, kernel=args.kernel, bandwidth_m=args.bandwidth_m,
                         lookahead_s=args.lookahead_s, neighbor_history=args.neighbor_history,
                         neighbor_track=args.neighbor_track, fill_history=args.fill_history, val_every=args.val_every,
                         own_position=args.own_position,
                         exit_speed_mps=args.exit_speed_mps,
                         curriculum=tuple(args.curriculum), seed=args.seed, max_train_scenes=args.max_train_scenes,
                         max_val_scenes=args.max_val_scenes)
    data = load_real_data(config.directory, config.subset)
    run_dir = Path(args.run_dir) if Path(args.run_dir).is_absolute() else ROOT / args.run_dir
    state = train(config, run_dir, RealSource(data), (data.position_scale_m, data.velocity_scale_mps),
                  pick_device(args.device), resume=args.resume)
    best = ("kein Stand mit endlichem val JADE" if state["best_epoch"] is None
            else f"bester Stand Epoche {state['best_epoch'] + 1} mit val JADE {state['best_JADE_m']:.3f} m")
    print(f"Fertig: {run_dir}; {best}")


if __name__ == "__main__":
    main()
