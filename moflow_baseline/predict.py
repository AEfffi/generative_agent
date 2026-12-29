"""Bahnen beider Baselines in Metern auf der Fläche, je Szene eine Datei. Aufgerufen von ``evaluate.py``.

Eigener Prozess, weil der Autorencode dieselben Paketnamen hat wie ``moflow_official``. Gezogen und entnormiert wird mit
den Funktionen der Autoren (``sample_from_denoising_model``, ``sample_from_imle``), mit den Gewichten aus
``checkpoint_best.pt`` wie in ihrer Auswertung. Eigen ist nur der Closed-Loop: Jede Person geht den ersten Schritt eines
Vorschlags, ihre Vergangenheit rückt um einen Punkt weiter, dann sagt das Netz neu vorher. Die echte Zukunft steht in der
Eingabe auf NaN.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .data import features, read_scenes
from .network import ViewFlowMatcher, ViewIMLE, ViewStudent, ViewTeacher
from .run import DATA_DIR, prepare_process, verify_original
from .shared import (CENTRAL, LINES, LOCK_FILE, MODEL_SEED, RUNS, STEPS, WORLDS, best, fixed_noise, protocol, rank_order,
                     resolve, world_seed)

from data.dataloader_eth_ucy import rotate_traj  # noqa: E402
from trainer.denoising_model_trainers import Trainer  # noqa: E402
from trainer.imle_trainers import IMLETrainer  # noqa: E402
from utils.config import Config  # noqa: E402
from utils.normalization import normalize_min_max  # noqa: E402

ROTATE_FRAME = 6  # wie im Training: Richtung des letzten Schritts
QUIET = logging.getLogger("moflow_baseline.predict")
QUIET.addHandler(logging.NullHandler())
QUIET.propagate = False


def load(runs: Path, view: str, phase: str):
    """Netz mit den Gewichten des besten Stands und seine Einstellungen aus dem Lauf."""
    checkpoint = best(runs, view, phase)
    settings = sorted(checkpoint.parent.parent.glob("*_updated.yml"))
    if len(settings) != 1:
        raise SystemExit(f"{checkpoint.parent.parent}: genau eine *_updated.yml erwartet")
    cfg = Config(str(settings[0]), "auswertung", train_mode=False)
    cfg.device = "cpu"
    if cfg.view != view or cfg.data_norm != "min_max" or bool(cfg.rotate) != (view == "solo"):
        raise SystemExit(f"{settings[0]} passt nicht zur Sicht {view}")
    if phase == "teacher" and (cfg.sampling_steps, cfg.get("solver", "euler")) != (10, "euler"):
        raise SystemExit("Teacher: 10 Euler-Schritte erwartet")
    for key, value in protocol(runs, view)[phase]["normierung"].items():
        setattr(cfg, key, torch.tensor(value, dtype=torch.float32))
    model = (ViewFlowMatcher(cfg, ViewTeacher(cfg.MODEL, QUIET, cfg), QUIET) if phase == "teacher"
             else ViewIMLE(cfg, ViewStudent(cfg.MODEL, QUIET, cfg), QUIET))
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
    return SimpleNamespace(model=model.eval(), cfg=cfg, phase=phase, rotate=view == "solo")


def inputs(net, past, valid, rows) -> dict:
    """Eingabe des Netzes aus Orten ``[B,A,8,2]``; ``rows`` ``[B,n]`` sind die vorherzusagenden Personen."""
    everyone, _, _ = features(past, valid, past[:, :, -1:], net.rotate, ROTATE_FRAME)
    own = everyone.gather(1, rows[..., None, None].expand(-1, -1, *everyone.shape[2:]))
    return {"context": everyone, "context_valid": valid, "rows": rows, "past_traj_original_scale": own,
            "past_traj": normalize_min_max(own, net.cfg.past_traj_min, net.cfg.past_traj_max, -1, 1),
            "fut_traj": torch.full((*own.shape[:2], STEPS, 2), float("nan")), "batch_size": torch.tensor(len(past))}


def draw(net, x_data: dict) -> torch.Tensor:
    """20 Zukünfte ``[B*n,20,12,2]`` in Metern, bezogen auf den letzten Punkt, mit den Funktionen der Autoren."""
    trainer = SimpleNamespace(denoiser=net.model, imle_model=net.model, cfg=net.cfg, save_samples=False)
    if net.phase == "teacher":
        return Trainer.sample_from_denoising_model(trainer, x_data)[0]
    return IMLETrainer.sample_from_imle(trainer, x_data)


def turned_axes(past) -> torch.Tensor:
    """Drehung je Person ``[P,2,2]`` aus der Funktion der Autoren: Zeile i ist der gedrehte Einheitsvektor i."""
    axes = torch.eye(2).expand(len(past), 1, 2, 2)
    return rotate_traj(past - past[:, :, -1:], axes, past, 1, ROTATE_FRAME)[1][:, 0]


def turn_back(offsets, axes) -> torch.Tensor:
    """Gedrehte Verschiebungen ``[P,...,2]`` zurück in die Richtungen der Fläche."""
    return torch.einsum("p...d,ped->p...e", offsets, axes)


def solo(net, past, valid) -> torch.Tensor:
    """Vorschläge ``[P,20,12,2]`` für einzelne Personen ``[P,8,2]``, bezogen auf ihren letzten Punkt."""
    past, valid = past[:, None], valid[:, None]
    rows = torch.zeros((len(past), 1), dtype=torch.long)
    return turn_back(draw(net, inputs(net, past, valid, rows)), turned_axes(past))


@contextmanager
def same_noise(vector):
    """Der Student zieht je Person einen Rauschvektor ``[B,1,D]``; hier bekommen alle denselben."""
    original = torch.randn

    def fixed(size, device=None):
        if tuple(size[1:]) != (1, len(vector)):
            raise RuntimeError(f"Unerwartete Rauschziehung {tuple(size)}")
        return vector.expand(size).clone()

    torch.randn = fixed
    try:
        yield
    finally:
        torch.randn = original


def closed_loop(net, past, valid, choose) -> torch.Tensor:
    """Orte ``[P,12,2]``: Jede Person geht den ersten Schritt des Vorschlags ``choose(erste Schritte)`` und setzt neu an."""
    track = []
    noise = fixed_noise(net.cfg.MODEL.CONTEXT_ENCODER.D_MODEL)
    for _ in range(STEPS):
        with same_noise(noise):
            first = solo(net, past, valid)[:, :, 0]
        position = past[:, -1] + first[torch.arange(len(past)), choose(first)]
        past = torch.cat((past[:, 1:], position[:, None]), 1)
        valid = torch.cat((valid[:, 1:], torch.ones_like(valid[:, :1])), 1)
        track.append(position)
    return torch.stack(track, 1)


def predict_scene(nets: dict, scene: dict) -> dict[str, np.ndarray]:
    """Alle Zeilen für eine Szene: Orte ``[K,n,12,2]`` der vorhergesagten Personen."""
    seed, persons = MODEL_SEED + scene["index"], len(scene["past"])
    rows = torch.from_numpy(scene["rows"])
    past, valid = scene["past"][rows], scene["past_valid"][rows]
    result = {}
    for name, (_, view, phase, _) in LINES.items():
        net = nets[view, phase]
        if name == "solo_welt":
            track = closed_loop(net, past, valid, lambda first: rank_order(first)[:, 0])[None]
        elif name == "solo_welten":
            # je Welt und Schritt eine Zahl für jede Person der Szene, wie bei Ego-MoFlow; verwendet werden die Zeilen rows
            generators = [torch.Generator().manual_seed(world_seed(scene["index"], world)) for world in range(WORLDS)]

            def choose(first):
                place = torch.cat([torch.randint(0, CENTRAL, (persons, 1), generator=generator)[rows]
                                   for generator in generators])
                return rank_order(first).gather(1, place)[:, 0]

            track = closed_loop(net, past.repeat(WORLDS, 1, 1), valid.repeat(WORLDS, 1), choose)
            track = track.reshape(WORLDS, len(rows), STEPS, 2)
        else:
            torch.manual_seed(seed)
            futures = (solo(net, past, valid) if view == "solo"
                       else draw(net, inputs(net, scene["past"][None], scene["past_valid"][None], rows[None])))
            track = (futures + past[:, None, -1:]).transpose(0, 1)
        if not bool(torch.isfinite(track).all()):
            raise RuntimeError(f"Szene {scene['index']}, {name}: Bahn mit ungültigen Orten")
        result[name] = track.numpy().astype(np.float32)
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Bahnen von MoFlow-Original und Solo-MoFlow je Szene speichern.")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--runs", default=RUNS)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--stempel", required=True, help="Kennung des Laufs aus evaluate.py; steht in jeder Datei")
    parser.add_argument("--max-szenen", type=int, help="nur Probelauf: die ersten Einträge der Datei")
    parser.add_argument("--teil", type=int, nargs=2, default=(0, 1), metavar=("NUMMER", "VON"), help="nur jede VON-te Szene")
    own = parser.parse_args(argv)
    output = resolve(own.output_dir)
    if own.split == "test" and not (output / LOCK_FILE).exists():
        raise SystemExit("Testsatz nur über moflow_baseline.evaluate (dort wird der einmalige Lauf gesperrt)")
    prepare_process()
    verify_original()
    torch.set_num_threads(1)  # bei so kleinen Stapeln am schnellsten; mehrere Prozesse teilen sich die Szenen
    runs, folder = resolve(own.runs), output / "bahnen"
    folder.mkdir(parents=True, exist_ok=True)
    nets = {key: load(runs, *key) for key in sorted({(view, phase) for _, view, phase, _ in LINES.values()})}
    scenes = [scene for scene in read_scenes(resolve(own.data_dir) / f"bi2009_{own.split}.pkl")
              if own.max_szenen is None or scene["index"] < own.max_szenen][own.teil[0]::own.teil[1]]
    began = time.time()
    for number, scene in enumerate(scenes, 1):
        target = folder / f"szene_{scene['index']:04d}.npz"
        if target.exists():
            continue
        with torch.no_grad():
            tracks = predict_scene(nets, scene)
        temporary = target.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, person=scene["ids"][scene["rows"]], zeile=scene["rows"],
                            meta=np.array(json.dumps({"stempel": own.stempel, "index": scene["index"], "start_frame": scene["start_frame"],
                                                      "aufnahme": scene["recording"]})), **tracks)
        temporary.replace(target)
        if number % 25 == 0 or number == len(scenes):
            print(f"  Prozess {own.teil[0] + 1}: {number}/{len(scenes)} Szenen, {(time.time() - began) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
