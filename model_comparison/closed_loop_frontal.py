"""Weltbaukasten, Frontalbegegnung: MoFlow offen gegen im geschlossenen Kreis (Auftrag 4, Abschnitt 4.3).

    .venv/bin/python -m model_comparison.closed_loop_frontal --modelle teacher_d1_s42
    .venv/bin/python -m model_comparison.closed_loop_frontal --modelle student --wiederholungen 3 --output-dir …  # Probe

Dieselben Messungen wie für die Agenten-Policy (Vorlagen in ``outputs/agent_based_pedestrians/schritt_20261114/
skripte/``: ``frontal_reaktion.py``, ``frontal_paar_allein.py``, ``frontal_varianten.py``), je Modell und Art
(``offen``: Umplanen erst nach 12 Schritten, ``kreis1``: nach jedem Schritt). Beide Arten laufen durch denselben
Code (``closed_loop.run_closed``), sie unterscheiden sich nur im Umplanabstand.

(a) Reaktion vor dem Zusammentreffen: ohne Eingangsrauschen, b = 0 und b = 0,3 m, Modell-Seed 0, Welt 0. Erster
    Schritt, in dem A mit B um mehr als 1 cm von A allein abweicht; A allein bekommt das Rauschband aus der
    gemeinsamen Szene. Dazu der Abstand A–B direkt davor und der Schritt des kleinsten Abstands. Die Reaktion
    zählt nur, wenn sie nicht nach dem kleinsten Abstand beginnt.
(b) Gemeinsam gegen getrennt: Wiederholungen mit Eingangsrauschen wie in den Daten, Welt j = r mod 20, Modell-Seed
    0 + r. Je Wiederholung gemeinsam, A allein und B allein (Alleinläufe mit dem Band der gemeinsamen Szene, sonst
    enthielte der Unterschied beim Teacher auch Rauschunterschiede). Zusammenstoß gemeinsam und getrennt, Abstand
    (Median), Gewinn durch Wechselwirkung = Mittel(Abstand gemeinsam − Abstand getrennt), Ausgang (rechts, links,
    Zusammenstoß, nicht vorbei) und die Ablenkung von A am Schirm (mit B minus allein).

Ausgabe: ``<output-dir>/frontal_kreis_<modell>.json`` je Modell.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from model_comparison.closed_loop import run_closed
from simple_social_step import ROOT

MODELS = ("teacher_d1_s42", "teacher_d1_s43", "student")
KINDS = {"offen": 12, "kreis1": 1}  # Art -> Umplanen alle k Schritte
ONSET_M = 0.01  # wie frontal_reaktion.py: Reaktion ab 1 cm Unterschied
OFFSETS_M = (0.0, 0.3)  # wie frontal_varianten.py


def load_suite(names):
    from model_comparison.run import checkpoint_path
    from model_comparison.thinning_run import CHECKPOINTS, SUITE_KEYS
    from model_comparison.worldbuilder.suite import ModelSuite
    from simple_social_step.data import DataSettings

    paths = {SUITE_KEYS[name]: checkpoint_path(CHECKPOINTS[name]) for name in names}
    extras = {key.removeprefix("moflow_teacher_"): path for key, path in paths.items()
              if key.startswith("moflow_teacher_")}
    suite = ModelSuite(DataSettings(), torch.device("cpu"), moflow_student=paths.get("moflow_student"),
                       extra_teachers=extras)
    return suite, {name: (SUITE_KEYS[name], paths[SUITE_KEYS[name]]) for name in names}


def reaction(suite, key: str, k: int, offset: float, threshold: float) -> dict:
    from model_comparison.worldbuilder.metrics import evaluate, outcome
    from model_comparison.worldbuilder.scene import PRESETS

    scene = PRESETS["frontal"].make(suite.context, {"b": offset})
    target, partner = scene.target, scene.partner
    both, anchors, tapes = run_closed(suite, scene, key, seed=0, repetitions=1, k=k, world_of=lambda r: 0, record=True)
    alone, _, _ = run_closed(suite, scene, key, seed=0, repetitions=1, keep=[target], k=k, world_of=lambda r: 0,
                             tapes=tapes)
    track = np.concatenate([anchors[0][:, None], both[0]], axis=1)  # [A,H+1,2], Index 0 = Anker
    gap = np.linalg.norm(track[target] - track[partner], axis=-1)
    change = np.linalg.norm(both[0, target] - alone[0, 0], axis=-1)  # je Zukunftsschritt 1..H
    onset = np.flatnonzero(change > ONSET_M)
    closest = int(np.argmin(gap))
    step = None if onset.size == 0 else int(onset[0]) + 1
    ev = evaluate(both, anchors, scene, suite.settings.dt, None)
    return {"reaktion_schritt": step, "abstand_davor_m": None if step is None else float(gap[step - 1]),
            "naechster_schritt": closest, "kleinster_abstand_m": float(gap[closest]),  # an den Schritten, wie frontal_reaktion.py
            "d_min_m": float(ev["d_min"][0]),  # zwischen den Schritten, wie frontal_varianten.py
            "vor_dem_zusammentreffen": step is not None and step <= closest,
            "wirkung_ende_cm": float(100 * change[-1]), "ausgang": float(outcome(ev, threshold)[0]),
            "abstaende_m": [round(float(value), 3) for value in gap]}


def paired(suite, key: str, k: int, repetitions: int, sigma: float, threshold: float) -> dict:
    from model_comparison.worldbuilder.metrics import closest_approach, default_screen_distance, evaluate, outcome
    from model_comparison.worldbuilder.scene import PRESETS, Scene

    dt = suite.settings.dt
    scene = PRESETS["frontal"].make(suite.context)
    target, partner = scene.target, scene.partner
    screen = default_screen_distance(scene, suite.settings.future_frames * dt)
    common = dict(seed=0, repetitions=repetitions, noise_sigma=sigma, k=k)
    both, anchors, tapes = run_closed(suite, scene, key, record=True, **common)
    only_a, anchors_a, _ = run_closed(suite, scene, key, keep=[target], tapes=tapes, **common)
    only_b, anchors_b, _ = run_closed(suite, scene, key, keep=[partner], tapes=tapes, **common)
    if not (np.allclose(anchors_a[:, 0], anchors[:, target]) and np.allclose(anchors_b[:, 0], anchors[:, partner])):
        raise RuntimeError("Alleinläufe sehen andere Anker als die gemeinsame Szene")
    joint = np.concatenate([anchors[:, :, None], both], axis=2)  # [R,A,H+1,2]
    apart_a = np.concatenate([anchors_a[:, 0, None], only_a[:, 0]], axis=1)  # [R,H+1,2]
    apart_b = np.concatenate([anchors_b[:, 0, None], only_b[:, 0]], axis=1)
    d_joint = closest_approach(joint[:, target], joint[:, partner])[0]
    d_apart = closest_approach(apart_a, apart_b)[0]
    ev = evaluate(both, anchors, scene, dt, screen)
    solo = Scene(persons=(scene.persons[target],), target=0, partner=None, screen_distance=screen)
    ev_alone = evaluate(only_a, anchors_a, solo, dt, screen)
    result = outcome(ev, threshold)
    return {"zusammenstoss_gemeinsam": float((d_joint < threshold).mean()),
            "zusammenstoss_getrennt": float((d_apart < threshold).mean()),
            "abstand_gemeinsam_m": float(np.median(d_joint)), "abstand_getrennt_m": float(np.median(d_apart)),
            "abstand_gewinn_m": float(np.mean(d_joint - d_apart)),
            "rechts": float((result == 1).mean()), "links": float((result == -1).mean()),
            "zusammenstoss": float((result == 0).mean()), "nicht_vorbei": float((result == 2).mean()),
            "ablenkung_m": float(np.nanmean(ev["screen_lateral"] - ev_alone["screen_lateral"])),
            "streuung_allein_m": float(np.nanstd(ev_alone["screen_lateral"]))}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Frontalbegegnung im Weltbaukasten: MoFlow offen gegen im Kreis.")
    parser.add_argument("--modelle", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--wiederholungen", type=int, default=100)
    parser.add_argument("--output-dir", default="outputs/abschluss_20261115/kreis/weltbaukasten")
    parser.add_argument("--num-threads", type=int, default=1)
    args = parser.parse_args(argv)
    torch.set_num_threads(args.num_threads)
    output = Path(args.output_dir)
    output = output if output.is_absolute() else ROOT / output
    output.mkdir(parents=True, exist_ok=True)
    began = time.time()
    suite, loaded = load_suite(args.modelle)
    threshold = round(suite.context.nn_p1, 2)
    sigma = suite.context.track_noise_sigma
    meta = {"wiederholungen": args.wiederholungen, "rauschen_m": sigma, "schwelle_m": threshold,
            "reaktion_ab_cm": 100 * ONSET_M, "vorlage": "frontal", "arten": KINDS, "modell_seed": 0,
            "welt": "r mod 20 (mit Rauschen), 0 (ohne)"}
    print(json.dumps(meta, ensure_ascii=False), f"geladen in {time.time() - began:.0f} s", flush=True)
    for name in args.modelle:
        key, path = loaded[name]
        row: dict = {"checkpoint": str(path.relative_to(ROOT)), "arten": {}}
        for kind, k in KINDS.items():
            start = time.time()
            entry = {f"b{offset:g}": reaction(suite, key, k, offset, threshold) for offset in OFFSETS_M}
            entry["rauschen"] = paired(suite, key, k, args.wiederholungen, sigma, threshold)
            entry["sekunden"] = time.time() - start
            row["arten"][kind] = entry
            print(f"{name} {kind}: b0 {json.dumps({x: entry['b0'][x] for x in ('reaktion_schritt', 'abstand_davor_m', 'naechster_schritt', 'vor_dem_zusammentreffen', 'ausgang')})} "
                  f"| Rauschen {json.dumps({x: round(v, 3) for x, v in entry['rauschen'].items()})} | {entry['sekunden']:.0f} s",
                  flush=True)
        (output / f"frontal_kreis_{name}.json").write_text(
            json.dumps({"meta": meta, "modell": name, **row}, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
