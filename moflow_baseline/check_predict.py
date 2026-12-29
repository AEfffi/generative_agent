"""Prüft die Vorhersagewege der Auswertung mit zufälligen Gewichten (etwa 20 s, braucht keinen fertigen Lauf).

  python -m moflow_baseline.check_predict

Der Closed-Loop wird Person für Person mit eigener Drehung noch einmal gerechnet, die Rückdrehung an der echten Zukunft
geprüft und der Fehler auf der Fläche mit dem ADE der Autoren im gedrehten Bild verglichen.
"""
from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from . import run
from .check import QUIET, require, say, settings
from .data import JuelichDataset, collate, features, read_scenes
from .network import ViewFlowMatcher, ViewIMLE, ViewStudent, ViewTeacher
from .predict import ROTATE_FRAME, closed_loop, draw, inputs, predict_scene, same_noise, solo, turn_back, turned_axes
from .shared import CENTRAL, LINES, MODEL_SEED, STEPS, WORLDS, fixed_noise, rank_order, world_seed

from trainer.denoising_model_trainers import Trainer  # noqa: E402

PATH = run.DATA_DIR + "/bi2009_val.pkl"


def networks(folder: Path) -> dict:
    """Alle vier Netze mit zufälligen Gewichten und den Grenzen der Validierungsdaten."""
    nets = {}
    for view in run.VIEWS:
        cfg = settings("teacher", view, folder)
        JuelichDataset(cfg, PATH, training=True, view=view, rotate_time_frame=ROTATE_FRAME, max_scenes=60)
        limits = {key: getattr(cfg, key) for key in ("fut_traj_min", "fut_traj_max", "past_traj_min", "past_traj_max")}
        for phase in ("teacher", "student"):
            cfg = settings(phase, view, folder)
            for key, value in limits.items():
                setattr(cfg, key, value)
            torch.manual_seed(11)
            model = (ViewFlowMatcher(cfg, ViewTeacher(cfg.MODEL, QUIET, cfg), QUIET) if phase == "teacher"
                     else ViewIMLE(cfg, ViewStudent(cfg.MODEL, QUIET, cfg), QUIET))
            nets[view, phase] = SimpleNamespace(model=model.eval(), cfg=cfg, phase=phase, rotate=view == "solo")
    return nets


def one_person(net, past: np.ndarray, valid: np.ndarray, place) -> np.ndarray:
    """Closed-Loop einer Person ``[8,2]``, ohne die Funktionen aus ``predict``: eigene Drehung in float64, ein Aufruf
    des Netzes je Schritt. ``place(Schritt)`` ist der Platz in der Rangfolge vom zentralsten Vorschlag an."""
    past, valid, track = past.astype(np.float64).copy(), valid.copy(), []
    low, high = float(net.cfg.fut_traj_min), float(net.cfg.fut_traj_max)
    for step in range(STEPS):
        step_back = past[-2] - past[-1]
        angle = np.arctan2(step_back[1], step_back[0]) if np.any(step_back) else 0.0
        turn = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
        offset = np.where(valid[:, None], past, 0.0) - past[-1]
        shifted = offset @ turn.T
        feature = np.concatenate([np.where(valid[:, None], past, 0.0) @ turn.T, shifted,
                                  np.concatenate([np.diff(shifted, axis=0), np.zeros((1, 2))])], axis=1)
        feature[~valid] = 0.0
        feature = torch.tensor(feature, dtype=torch.float32)[None, None]
        x_data = {"context": feature, "context_valid": torch.tensor(valid)[None, None], "rows": torch.zeros((1, 1), dtype=torch.long),
                  "past_traj_original_scale": feature}
        with same_noise(fixed_noise()):
            out = net.model(x_data, num_to_gen=1)[0, 0, :, 0].double().numpy()  # [20,24], normiert
        first = ((out[:, :2] + 1) / 2 * (high - low) + low) @ turn  # turn ist orthogonal: Zeilenvektor mal turn dreht zurück
        order = np.argsort(np.linalg.norm(first[:, None] - first[None], axis=-1).sum(-1), kind="stable")
        past = np.concatenate([past[1:], (past[-1] + first[order[place(step)]])[None]])
        valid = np.append(valid[1:], True)
        track.append(past[-1])
    return np.array(track)


def check_turning(scene: dict) -> None:
    past, valid = scene["past"][scene["rows"]][:, None], scene["past_valid"][scene["rows"]][:, None]
    _, turned, _ = features(past, valid, scene["future"][:, None], True, ROTATE_FRAME)
    back = turn_back(turned, turned_axes(past))[:, 0] + past[:, 0, -1:]
    worst = float((back - scene["future"]).abs().max())
    moved = float((turned[:, 0] + past[:, 0, -1:] - scene["future"]).abs().max())
    require(worst < 1e-4 < moved, f"Rückdrehung weicht um {worst:.1e} m ab")
    say(f"Rückdrehung: echte Zukunft von {len(past)} Personen kommt wieder heraus (größte Abweichung {worst:.0e} m, "
        f"ohne Rückdrehung {moved:.1f} m)")


def check_inputs(nets: dict, scene: dict, number: int) -> None:
    """Dieselbe Eingabe wie im Training, nur ohne die echte Zukunft."""
    rows, worst = torch.from_numpy(scene["rows"]), 0.0
    for view in run.VIEWS:
        net = nets[view, "student"]
        data = JuelichDataset(net.cfg, PATH, training=False, view=view, rotate_time_frame=ROTATE_FRAME, max_scenes=number + 1)
        if view == "scene":
            theirs = collate([data[number]])
            ours = inputs(net, scene["past"][None], scene["past_valid"][None], rows[None])
        else:
            count = len(rows)
            theirs = collate([data[i] for i in range(len(data) - count, len(data))])
            ours = inputs(net, scene["past"][rows][:, None], scene["past_valid"][rows][:, None], torch.zeros((count, 1), dtype=torch.long))
        require(bool(torch.isnan(ours["fut_traj"]).all()), "Die echte Zukunft steht in der Eingabe")
        for key in ("context", "context_valid", "rows", "past_traj", "past_traj_original_scale"):
            require(ours[key].shape == theirs[key].shape, f"{view}/{key}: andere Form")
            worst = max(worst, float((ours[key].float() - theirs[key].float()).abs().max()))
    require(worst < 1e-5, f"Eingabe weicht vom Training ab: {worst:.1e}")
    say(f"Eingabe wie im Training, die echte Zukunft steht auf NaN (größte Abweichung {worst:.0e})")


def check_loop(nets: dict, scene: dict, tracks: dict) -> None:
    net, rows = nets["solo", "student"], scene["rows"]
    past, valid = scene["past"].numpy(), scene["past_valid"].numpy()
    chosen = list(range(0, len(rows), max(1, len(rows) // 4)))[:4]
    worst = 0.0
    for person in chosen:
        single = one_person(net, past[rows[person]], valid[rows[person]], lambda step: 0)
        worst = max(worst, float(np.abs(single - tracks["solo_welt"][0, person]).max()))
    for world in (0, WORLDS - 1):
        generator = torch.Generator().manual_seed(world_seed(scene["index"], world))
        places = torch.stack([torch.randint(0, CENTRAL, (len(past), 1), generator=generator)[:, 0] for _ in range(STEPS)])
        for person in chosen[:2]:
            single = one_person(net, past[rows[person]], valid[rows[person]], lambda step: int(places[step, rows[person]]))
            worst = max(worst, float(np.abs(single - tracks["solo_welten"][world, person]).max()))
    require(worst < 1e-3, f"Closed-Loop weicht von der einzelnen Rechnung um {worst:.1e} m ab")
    spread = float(np.abs(tracks["solo_welten"] - tracks["solo_welt"]).max())
    require(spread > 0.01, "Die 20 Welten unterscheiden sich nicht")
    say(f"Closed-Loop: {len(chosen)} Personen einzeln nachgerechnet, eine Welt und zwei der 20 Welten (größte Abweichung {worst:.0e} m)")


def check_error(nets: dict, scene: dict, tracks: dict) -> None:
    """minADE auf der Fläche gegen ``compute_ADE_FDE`` der Autoren im Bild des Netzes, bei denselben gezogenen Zukünften."""
    rows = torch.from_numpy(scene["rows"])
    past, valid = scene["past"][rows][:, None], scene["past_valid"][rows][:, None]
    _, turned, _ = features(past, valid, scene["future"][:, None], True, ROTATE_FRAME)
    for name, (_, view, phase, _) in LINES.items():
        if name in ("solo_welt", "solo_welten"):
            continue
        net = nets[view, phase]
        torch.manual_seed(MODEL_SEED + scene["index"])
        if view == "solo":
            drawn = draw(net, inputs(net, past, valid, torch.zeros((len(rows), 1), dtype=torch.long)))
            truth = turned[:, 0]
        else:
            drawn = draw(net, inputs(net, scene["past"][None], scene["past_valid"][None], rows[None]))
            truth = scene["future"] - past[:, 0, -1:]
        theirs = float(Trainer.compute_ADE_FDE(None, (drawn - truth[:, None]).norm(dim=-1), STEPS)[0]) / len(rows)
        ours = float(np.linalg.norm(tracks[name] - scene["future"].numpy()[None], axis=-1).mean(-1).min(0).mean())
        require(abs(theirs - ours) < 1e-4, f"{name}: minADE {ours} gegen {theirs}")
        say(f"{LINES[name][0]}: minADE auf der Fläche {ours:.4f} m = {theirs:.4f} m nach der Formel der Autoren")


def main() -> None:
    logging.disable(logging.INFO)
    run.prepare_process()
    torch.set_num_threads(2)
    scenes = read_scenes(PATH)
    number = next(i for i, scene in enumerate(scenes) if 12 <= len(scene["rows"]) <= 20 and len(scene["past"]) > len(scene["rows"])
                  and not bool(scene["past_valid"][scene["rows"]].all()))
    scene = scenes[number]
    with tempfile.TemporaryDirectory() as temporary, torch.no_grad():
        nets = networks(Path(temporary))
        check_turning(scene)
        check_inputs(nets, scene, number)
        tracks = predict_scene(nets, scene)
        for name, (_, _, _, samples) in LINES.items():
            require(tracks[name].shape == (samples, len(scene["rows"]), STEPS, 2), f"{name}: Form {tracks[name].shape}")
        again = predict_scene(nets, scene)
        require(all(np.array_equal(tracks[name], again[name]) for name in LINES), "Zweiter Aufruf gibt andere Bahnen")
        say(f"Szene {scene['index']}: {len(scene['rows'])} von {len(scene['past'])} Personen vorhergesagt, zweimal genau gleich")
        check_loop(nets, scene, tracks)
        check_error(nets, scene, tracks)
    print("Alle Prüfungen bestanden.")


if __name__ == "__main__":
    main()
