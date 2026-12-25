"""Prüfung der Nachbarrose bei t+1 (nur val, nichts trainiert): Ist der erste Punkt wirklich der nächste Schritt,
und sind die gespeicherten Schübe genau das, was das Modell tut?

    PYTHONPATH=$PWD:$PWD/src .venv/bin/python -m model_comparison.rose_scene_check \
        outputs/abschluss_20261115/rosen_szene_103 --modelle teacher_d1_s42 student gru agent_s42

MoFlow (Teacher und Student) gibt die 12 Zukunftspunkte auf einmal aus; die Policy rechnet einen Schritt, setzt ihn
als neue Vergangenheit ein und rechnet den nächsten. Die Rose liest bei allen den ersten Punkt (Index 0).

Teil 1, Zeitpunkt (nur gespeicherte Bilder): Ist der erste Punkt wirklich t+1 = 0,4 s nach dem Anker, dann liegt er
nahe an der gemessenen Position bei t+1, weit weg von der bei t+2, und der Weg Anker → erster Punkt ist etwa so lang
wie der gemessene. Zum Vergleich: konstante Geschwindigkeit aus den letzten zwei beobachteten Punkten.

Teil 2, Nachrechnen: für einige Bilder je Modell die stärksten Nachbarn (größter Ausschlag bei der gewählten Weite)
in vier Richtungen. Der Nachbar wird in der Rohszene (``obs_traj``, alle 8 Punkte) verschoben, und die Szene läuft
über den normalen Weg (Rohdaten → Eingabe des Modells → Vorhersage, dasselbe Rauschen wie im Lauf). Die Änderung
des ersten Punkts von Z muss gleich dem gespeicherten Schub sein. Die Rose selbst rechnet über einen anderen Weg
(Adapter mit Gradient, Verschiebung in der fertigen Eingabe), deshalb ist das eine unabhängige Gegenprobe.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

MOVING_M = 0.12  # von Hand gesetzt: gemessener Schritt ab 0,12 m (0,3 m/s) zählt für das Längenverhältnis
TIMING_COLUMNS = ("fehler_t1_m", "fehler_t2_m", "schritt_vorhersage_m", "schritt_gemessen_m", "fehler_konstant_m", "ist_z")


def num(value: float, digits: int, width: int = 0) -> str:
    """Zahl mit Dezimalkomma, rechtsbündig in ``width`` Zeichen."""
    return f"{value:{width}.{digits}f}".replace(".", ",")


def timing(data: dict) -> np.ndarray:
    """Je Person mit Anker, Vorpunkt und gemessenem t+1 und t+2 eine Zeile mit den Spalten ``TIMING_COLUMNS``."""
    past, valid = np.asarray(data["beobachtet"], np.float64), np.asarray(data["gueltig"], bool)
    first = np.asarray(data["vorhersage"], np.float64)[:, 0]
    truth, known = np.asarray(data["zukunft_echt"], np.float64), np.asarray(data["zukunft_gueltig"], bool)
    rows = np.flatnonzero(valid[:, -1] & valid[:, -2] & known[:, 0] & known[:, 1])
    anchor = past[rows, -1]
    constant = 2.0 * anchor - past[rows, -2]
    return np.column_stack([
        np.linalg.norm(first[rows] - truth[rows, 0], axis=-1),
        np.linalg.norm(first[rows] - truth[rows, 1], axis=-1),
        np.linalg.norm(first[rows] - anchor, axis=-1),
        np.linalg.norm(truth[rows, 0] - anchor, axis=-1),
        np.linalg.norm(constant - truth[rows, 0], axis=-1),
        (rows == int(data["ziel"])).astype(np.float64),
    ]).reshape(-1, len(TIMING_COLUMNS))


def timing_report(folder: Path, models: list[str]) -> str:
    from model_comparison.rose_scene_draw import LABELS

    lines = ["Teil 1: Ist der erste Punkt wirklich t+1 (0,4 s nach dem Anker)? Mediane in cm über alle Personen mit",
             "gemessenem t+1 und t+2 in allen Bildern; Verhältnis nur für gehende Personen (gemessener Schritt ≥ 12 cm).",
             f"  {'Modell':22s} {'Fälle':>6s} {'zu t+1':>7s} {'zu t+2':>7s} {'Schritt vorh./gem.':>19s} "
             f"{'nur Z zu t+1':>13s}"]
    constant = []
    for name in models:
        rows = []
        for path in sorted((folder / "teile" / name).glob("bild_*.npz")):
            with np.load(path) as data:
                rows.append(timing(data))
        table = np.concatenate(rows)
        constant.append(table[:, 4])
        moving = table[:, 3] >= MOVING_M
        own = table[table[:, 5] > 0]
        lines.append(f"  {LABELS.get(name, name):22s} {len(table):6d} {num(100 * np.median(table[:, 0]), 1, 7)} "
                     f"{num(100 * np.median(table[:, 1]), 1, 7)} "
                     f"{num(np.median(table[moving, 2] / table[moving, 3]), 2, 19)} {num(100 * np.median(own[:, 0]), 1, 13)}")
    lines.append(f"  {'konstante Geschw.':22s} {len(constant[0]):6d} {num(100 * np.median(constant[0]), 1, 7)}")
    return "\n".join(lines) + "\n"


def recompute_report(folder: Path, models: list[str], frames: list[int] | None, top: int, direction_rows: list[int],
                     shift: float) -> str:
    from model_comparison import rose_scene_run
    from model_comparison.rose_scene_draw import LABELS
    from model_comparison.thinning_run import MODEL_SEED, thinned_raw

    stamp = json.loads((folder / "lauf.json").read_text(encoding="utf-8"))
    args = SimpleNamespace(modelle=models, szene=stamp["bezug"], bezug=stamp["bezug"],
                           verschiebungen=stamp["verschiebungen_m"], richtungen=len(stamp["richtungen"]),
                           naechste=stamp["naechste"], rauschen=stamp["rauschen"], sender=stamp["sender"], referenz="")
    roses = rose_scene_run.SceneRoses(args, rose_scene_run.raw_val_scenes(), stamp["von"], stamp["bis"], stamp["ziel_id"])
    if roses.stamp_id != stamp["stamp_id"]:
        raise SystemExit(f"Einstellungen passen nicht zum Lauf ({roses.stamp_id} statt {stamp['stamp_id']})")
    level = int(np.flatnonzero(np.isclose(stamp["verschiebungen_m"], shift))[0])
    frames = frames or [stamp["von"], (stamp["von"] + stamp["bis"] + 1) // 2, stamp["bis"]]
    runner, fixed = roses.runner, stamp["rauschen"] == "fest"
    angles = [round(float(np.degrees(np.arctan2(*roses.directions[row][::-1]))) % 360) for row in direction_rows]
    lines = [f"Teil 2: Nachgerechnet über die Rohszene, Bilder {', '.join(map(str, frames))}; je Modell und Bild die {top} "
             f"stärksten Nachbarn × {len(direction_rows)} Richtungen ({', '.join(f'{a}°' for a in angles)}), Schub "
             f"{100 * shift:.0f} cm, Antwort = Änderung des ersten Punkts von Z.",
             f"  {'Modell':22s} {'Schübe':>6s} {'Antwort Median':>15s} {'größte':>8s} {'Abweichung max':>15s} "
             f"{'Grundlauf':>10s}"]
    for name in models:
        roses.prepare(name)
        answers, gaps, bases = [], [], []
        for number in frames:
            with np.load(folder / "teile" / name / f"bild_{number:04d}.npz") as file:
                saved = {key: file[key] for key in ("sender", "ziel", "schub", "vorhersage")}
            index, item, ids, anchor, future, target, senders = roses.selection(number)[:7]
            if not np.array_equal(senders, saved["sender"]) or target != int(saved["ziel"]):
                raise SystemExit(f"{name}, Bild {number}: andere Personen als im Lauf")
            seed = MODEL_SEED + (roses.reference if fixed else index)
            memory: dict = {}
            batches = runner.batches(index, ids)
            official = runner.predict(name, batches, seed, None, memory)
            if fixed and name in roses.frozen:
                memory[name] = [rose_scene_run.frozen_noise(memory[name][0], ids, roses.frozen[name],
                                                            (MODEL_SEED, roses.reference))]
                official = runner.predict(name, batches, seed, np.arange(len(ids)), memory)
            k = (roses.future if fixed else future) if official.shape[0] > 1 else 0
            bases.append(float(np.abs(official[k] - saved["vorhersage"]).max()))
            peaks = np.nan_to_num(np.linalg.norm(saved["schub"][:, :, level, 0], axis=-1).max(1), nan=-1.0)
            raw = runner.raw_scenes[index]
            for slot in np.argsort(-peaks)[:top]:
                row = int(np.flatnonzero(np.asarray(raw["agent_ids"]) == ids[senders[slot]])[0])
                for direction in direction_rows:
                    moved = dict(raw)
                    moved["obs_traj"] = np.array(raw["obs_traj"], copy=True)
                    moved["obs_traj"][row] += (roses.directions[direction] * shift).astype(moved["obs_traj"].dtype)
                    pushed = runner.predict(name, runner.suite.batches_from_raw(thinned_raw(moved, ids), runner.cfg_keys),
                                            seed, np.arange(len(ids)), memory)
                    answer = pushed[k, target, 0] - official[k, target, 0]
                    answers.append(float(np.linalg.norm(answer)))
                    gaps.append(float(np.abs(answer - saved["schub"][slot, direction, level, 0]).max()))
        lines.append(f"  {LABELS.get(name, name):22s} {len(answers):6d} {num(1000 * np.median(answers), 3, 12)} mm "
                     f"{num(1000 * max(answers), 1, 5)} mm {num(1e6 * max(gaps), 2, 11)} µm {num(1e6 * max(bases), 2, 7)} µm")
    return "\n".join(lines) + "\n"


FRONT_M = 0.3  # von Hand gesetzt: vorn/hinten ab 0,3 m entlang der Gehrichtung von Z (wie gru_gate_check)
STANDING_MPS = 0.3  # von Hand gesetzt: darunter gilt eine Person als stehend
PLACES, KINDS = ("vorn", "seitlich", "hinten"), ("gleich", "entgegen", "quer", "steht")
DISTANCE_BINS = ((0.0, 1.5), (1.5, 3.0), (3.0, 5.0), (5.0, np.inf))  # von Hand gesetzt, m
SHORT = {"teacher_d1_s42": "Teacher", "teacher_d1_s43": "Teacher43", "student": "Student", "gru": "GRU",
         "agent_s42": "Policy"}


def cell_of(past: np.ndarray, valid: np.ndarray, target: int, row: int, dt: float) -> int:
    """Gruppe (Lage × Richtung) der Person ``row`` aus Sicht von Z, als Index in PLACES × KINDS."""
    def last_step(person: int) -> np.ndarray:
        points = past[person][valid[person]]
        return points[-1] - points[-2] if len(points) >= 2 else np.zeros(2)

    own = last_step(target)
    heading = own / np.linalg.norm(own) if np.linalg.norm(own) > 1e-9 else np.array([1.0, 0.0])
    along = float((past[row, -1] - past[target, -1]) @ heading)
    place = 0 if along > FRONT_M else 2 if along < -FRONT_M else 1
    step = last_step(row)
    if np.linalg.norm(step) / dt < STANDING_MPS:
        kind = 3
    else:
        cosine = float(step @ heading / np.linalg.norm(step))
        kind = 0 if cosine > 0.5 else 1 if cosine < -0.5 else 2
    return place * len(KINDS) + kind


def who_report(folder: Path, models: list[str], shift: float) -> str:
    """Anteil an der Gesamtwirkung bei t+1 je Gruppe (Lage × Richtung zu Z) und wer die zwei stärksten sind."""
    from model_comparison.rose_scene_draw import DT_S

    stamp = json.loads((folder / "lauf.json").read_text(encoding="utf-8"))
    level = int(np.flatnonzero(np.isclose(stamp["verschiebungen_m"], shift))[0])
    cells, rings = len(PLACES) * len(KINDS), len(DISTANCE_BINS)
    share, top, mean_ring, people, people_ring, frames = {}, {}, {}, None, None, {}
    for name in models:
        total, best, count = np.zeros(cells), np.zeros(cells), np.zeros(cells)
        ring_sum, ring_count = np.zeros(rings), np.zeros(rings)
        paths = sorted((folder / "teile" / name).glob("bild_*.npz"))
        for path in paths:
            with np.load(path) as data:
                past, valid = np.asarray(data["beobachtet"], np.float64), np.asarray(data["gueltig"], bool)
                senders, target, distance = data["sender"], int(data["ziel"]), np.asarray(data["abstand_m"])
                strength = np.nan_to_num(np.nanmax(np.linalg.norm(data["schub"][:, :, level, 0], axis=-1), axis=1))
            cell = np.array([cell_of(past, valid, target, int(row), DT_S) for row in senders])
            ring = np.searchsorted([high for _, high in DISTANCE_BINS], distance, side="right").clip(0, rings - 1)
            np.add.at(total, cell, strength)
            np.add.at(count, cell, 1.0)
            np.add.at(best, cell[np.argsort(-strength)[:2]], 1.0)
            np.add.at(ring_sum, ring, strength)
            np.add.at(ring_count, ring, 1.0)
        share[name], top[name], frames[name] = total / total.sum(), best, len(paths)
        mean_ring[name] = ring_sum / np.maximum(ring_count, 1.0)
        people = count / len(paths) if people is None else people
        people_ring = ring_count / len(paths) if people_ring is None else people_ring
    columns = [SHORT.get(name, name) for name in models]
    heads = " ".join(f"{c:>8s}" for c in columns)
    de = lambda value: f"{value:g}".replace(".", ",")  # noqa: E731
    lines = [f"Teil 3: Wer wirkt bei t+1 am stärksten? Stärke einer Person = größte Antwort von Z über die "
             f"{len(stamp['richtungen'])} Richtungen bei {100 * shift:.0f} cm.",
             f"Lage und Richtung aus Sicht von Z: vorn/hinten ab {de(FRONT_M)} m entlang der Gehrichtung von Z; gleich: "
             f"cos > 0,5, entgegen: cos < −0,5; steht: unter {de(STANDING_MPS)} m/s. Bilder je Modell: "
             + ", ".join(f"{c} {frames[n]}" for c, n in zip(columns, models)),
             "",
             f"  {'':20s} {'Personen':>8s}   {'Anteil an der Gesamtwirkung':^{9 * len(models)}s}   "
             f"{'unter den zwei stärksten':^{9 * len(models)}s}",
             f"  {'Gruppe':20s} {'je Bild':>8s}   {heads}   {heads}"]
    for index in np.flatnonzero(people > 0):
        place, kind = PLACES[index // len(KINDS)], KINDS[index % len(KINDS)]
        lines.append(f"  {place + ', ' + kind:20s} {num(people[index], 1, 8)}   "
                     + " ".join(f"{100 * share[name][index]:7.0f}%" for name in models) + "   "
                     + " ".join(f"{int(top[name][index]):8d}" for name in models))
    lines += ["", f"  {'Abstand zu Z':20s} {'Personen':>8s}   mittlere Stärke je Person (mm)",
              f"  {'':20s} {'je Bild':>8s}   {heads}"]
    for index, (low, high) in enumerate(DISTANCE_BINS):
        label = f"ab {de(low)} m" if not np.isfinite(high) else f"{de(low)}–{de(high)} m"
        lines.append(f"  {label:20s} {num(people_ring[index], 1, 8)}   "
                     + " ".join(num(1000 * mean_ring[name][index], 2, 8) for name in models))
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Prüfung der Nachbarrose bei t+1 (nur val, nur lesen und nachrechnen)")
    parser.add_argument("ordner", help="Lauf von rose_scene_run (mit lauf.json und teile/)")
    parser.add_argument("--modelle", nargs="+", help="Standard: alle Modelle mit Bildern im Ordner")
    parser.add_argument("--bilder", type=int, nargs="+", help="Teil 2: Standard erstes, mittleres und letztes Bild")
    parser.add_argument("--top", type=int, default=3, help="Teil 2: so viele stärkste Nachbarn je Bild")
    parser.add_argument("--richtungen", type=int, nargs="+", default=[0, 6, 12, 18],
                        help="Teil 2: Zeilen der Schubrichtungen (bei 24 Richtungen: 0°, 90°, 180°, 270°)")
    parser.add_argument("--weite", type=float, default=0.3)
    parser.add_argument("--nur-zeit", action="store_true", help="nur Teil 1 (ohne Modelle zu laden)")
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--output", help="Standard: <ordner>/pruefung_t1.txt")
    args = parser.parse_args(argv)
    torch.set_num_threads(args.num_threads)
    folder = Path(args.ordner)
    models = args.modelle or sorted(path.name for path in (folder / "teile").iterdir() if any(path.glob("bild_*.npz")))
    began = time.perf_counter()
    text = timing_report(folder, models) + "\n" + who_report(folder, models, args.weite)
    if not args.nur_zeit:
        text += "\n" + recompute_report(folder, models, args.bilder, args.top, args.richtungen, args.weite)
    text += f"\n{time.perf_counter() - began:.0f} s\n"
    output = Path(args.output) if args.output else folder / "pruefung_t1.txt"
    output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
