"""Sollwerte aus echten Daten für den Doppelspalt-Test (Phase 2 in ``DOPPELSPALT_TEST.md``).

Gibt es im Jülich-Korridor eine Seitenvorliebe? Gemessen im Trainingssplit, val und test
zur Kontrolle:

(a) Lage im Korridor: Gehen die Leute bevorzugt in der Hälfte rechts von ihrer Laufrichtung?
(b) Echte Frontalbegegnungen: Auf welcher Seite gehen zwei entgegenkommende Personen
    aneinander vorbei, abhängig vom seitlichen Versatz b am Anker? Seite, Ausgang und
    kleinster Abstand kommen aus denselben Funktionen wie im Weltbaukasten.
(c) Wie oft unterschreiten diese Begegnungen die Kollisionsschwellen?

    .venv/bin/python -m model_comparison.encounter_reference \\
        --output-dir outputs/model_comparison/doppelspalt_sollwerte_bi2009
"""
from __future__ import annotations

import argparse
import csv
import math
import platform
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.special import expit

from model_comparison.dataset_card import nearest_neighbour_distances
from model_comparison.worldbuilder.metrics import (
    BOOTSTRAP_DRAWS,
    FIXED_THRESHOLDS_M,
    evaluate,
    interpolate,
    lateral,
    outcome,
    unit,
)
from model_comparison.worldbuilder.scene import MAX_SPEED_MPS, Person, Scene
from simple_social_step.common import ROOT, file_sha256, now_iso, project_path, write_json
from simple_social_step.data import DataSettings, build_split, loader_config

WALK_VX_MPS = 0.3  # von Hand gesetzt (Auftrag Phase 2a): nur wer klar längs geht, hat eine Laufrichtung
SECTION_HALF_M = 3.0  # von Hand gesetzt: Mittelteil |x| <= 3 m; der Korridor reicht von -4 bis +4 m (Breitenprofil)
EDGE_QUANTILE = 0.005  # von Hand gesetzt: Korridormitte = Mitte zwischen 0,5-%- und 99,5-%-Quantil von y
PERSON_POINTS = 5  # von Hand gesetzt: eine Person zählt ab 5 Punkten (2 s) im Mittelteil
CLOSEST_M = 0.6  # wie model_comparison.run.select_scene: projizierter kleinster Abstand am Anker
OPPOSITE_COS = -0.3  # wie select_scene: Laufrichtungen eher entgegengesetzt
REFERENCE_TTC_S = 2.0  # wie t* der Weltbaukasten-Vorlagen: je Paar zählt das Fenster mit der TTC am nächsten daran
ISOLATION_M = (1.5, 1.0)  # von Hand gesetzt (Auftrag Phase 2b): kein Dritter näher an A oder B
HEAD_ON_M = 0.1  # von Hand gesetzt: |b| darunter gilt als genau frontal
BIN_M = 0.1  # von Hand gesetzt: Klassenbreite der Kurve "Anteil rechts vorbei gegen b"
Z95 = 1.959963984540054  # Normalquantil für 95-%-Intervalle
OUTCOMES = (("rechts", 1), ("links", -1), ("zusammenstoss", 0), ("nicht_vorbei", 2))

SURFACE, INK, SECONDARY, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, BLUE, ORANGE = "#e1e0d9", "#c3c2b7", "#2a78d6", "#eb6834"


# Daten ---------------------------------------------------------------------------------------

def scene_positions(scene: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Absolute Positionen [A,P+F,2], Gültigkeit [A,P+F] und IDs einer aufbereiteten Szene.

    Der Loader speichert die Zukunft relativ zum Anker (letzter beobachteter Punkt); absolut ist
    sie deshalb nur für Personen mit gültigem Anker.
    """
    past = np.asarray(scene["past_traj_original_scale"], dtype=np.float64)[..., :2]
    future = np.asarray(scene["fut_traj_original_scale"], dtype=np.float64)[..., :2] + past[:, -1:, :]
    past_valid = np.asarray(scene["past_valid_mask"], dtype=bool)
    future_valid = np.asarray(scene["future_valid_mask"], dtype=bool) & past_valid[:, -1:]
    return (np.concatenate([past, future], axis=1), np.concatenate([past_valid, future_valid], axis=1),
            np.asarray(scene["agent_ids"]).astype(int))


def anchor_velocity(past: np.ndarray, dt: float, mode: str = "fit") -> np.ndarray:
    """Geschwindigkeit am Anker [N,2] aus den Past-Punkten [N,P,2].

    ``fit``: Steigung der Ausgleichsgeraden durch alle P Punkte; sie glättet Messrauschen und
    Schrittpendeln. ``last``: letzter Schritt, wie ``run.select_scene`` (Kontrolle).
    """
    if mode == "last":
        return (past[:, -1] - past[:, -2]) / dt
    if mode != "fit":
        raise ValueError(f"Unbekannte Geschwindigkeit: {mode}")
    time = np.arange(past.shape[1]) - (past.shape[1] - 1) / 2
    centered = past - past.mean(axis=1, keepdims=True)
    return (time[None, :, None] * centered).sum(axis=1) / (time ** 2).sum() / dt


def line_at_anchor(past: np.ndarray, velocity: np.ndarray, dt: float, mode: str = "fit") -> np.ndarray:
    """Startpunkt der geraden Fortsetzung: die Ausgleichsgerade am Anker (bei ``last`` der Anker)."""
    if mode == "last":
        return past[:, -1]
    return past.mean(axis=1) + velocity * dt * (past.shape[1] - 1) / 2


def name_width(recording: str) -> float | None:
    """Korridorbreite aus dem Aufnahmenamen (``bot-360-...`` = 3,6 m), nur zum Gegenprüfen."""
    match = re.match(r"^[a-z]+-(\d{3})-", recording)
    return int(match.group(1)) / 100 if match else None


# (a) Lage im Korridor --------------------------------------------------------------------------

def observed_tracks(scenes: list[dict[str, Any]]) -> dict[tuple[str, int], dict[int, np.ndarray]]:
    """Beobachtete Punkte je Person, jeder Zeitpunkt einmal: {(Aufnahme, ID): {Bild: [x, y]}}.

    Die Fenster überlappen (Schrittweite ein Bild), jedes Bild kommt also in mehreren vor.
    """
    tracks: dict[tuple[str, int], dict[int, np.ndarray]] = defaultdict(dict)
    for scene in scenes:
        past = np.asarray(scene["past_traj_original_scale"], dtype=np.float64)[..., :2]
        valid = np.asarray(scene["past_valid_mask"], dtype=bool)
        start = int(scene["start_frame"])
        for row, agent in enumerate(np.asarray(scene["agent_ids"]).astype(int)):
            for step in np.flatnonzero(valid[row]):
                tracks[(str(scene["recording_name"]), int(agent))][start + int(step)] = past[row, step]
    return tracks


def width_profile(tracks: dict[tuple[str, int], dict[int, np.ndarray]]) -> dict[str, Any]:
    """Breite der Belegung je 1-m-Streifen längs des Korridors, Median über Aufnahmen gleicher Breite."""
    edges = np.arange(-7.0, 8.0)
    points: dict[str, list[np.ndarray]] = defaultdict(list)
    for (recording, _), track in tracks.items():
        points[recording].append(np.array(list(track.values())))
    spans: dict[str, list[list[float]]] = defaultdict(list)
    for recording, chunks in points.items():
        xy = np.concatenate(chunks)
        row = []
        for low, high in zip(edges[:-1], edges[1:]):
            y = xy[(xy[:, 0] >= low) & (xy[:, 0] < high), 1]
            row.append(float(np.quantile(y, 1 - EDGE_QUANTILE) - np.quantile(y, EDGE_QUANTILE)) if len(y) else math.nan)
        spans[str(name_width(recording))].append(row)
    profile = {}
    for width, rows in spans.items():
        values = np.array(rows)
        profile[width] = [None if np.isnan(column).all() else round(float(np.nanmedian(column)), 2)
                          for column in values.T]
    return {"streifen_ab_x_m": edges[:-1].tolist(), "spannweite_y_m": profile}


def walking_points(tracks: dict[tuple[str, int], dict[int, np.ndarray]],
                   dt: float) -> dict[str, list[tuple[int, np.ndarray, np.ndarray]]]:
    """Je Aufnahme und Person die y-Werte im Mittelteil mit Laufrichtung (+1 = in +x).

    Die Laufrichtung kommt aus zentralen Differenzen über zwei Bilder.
    """
    points: dict[str, list[tuple[int, np.ndarray, np.ndarray]]] = defaultdict(list)
    for (recording, agent), track in tracks.items():
        frames = np.array(sorted(track))
        if len(frames) < 3:
            continue
        xy = np.array([track[frame] for frame in frames])
        vx = (xy[2:, 0] - xy[:-2, 0]) / (2 * dt)
        middle = xy[1:-1]
        keep = (frames[2:] - frames[:-2] == 2) & (np.abs(vx) > WALK_VX_MPS) & (np.abs(middle[:, 0]) <= SECTION_HALF_M)
        if keep.any():
            points[recording].append((agent, middle[keep, 1], np.sign(vx[keep])))
    return points


def lane_summary(points: dict[str, list[tuple[int, np.ndarray, np.ndarray]]],
                 rng: np.random.Generator | None = None) -> tuple[dict[str, Any], dict[int, np.ndarray]]:
    """Anteil der Personen, die überwiegend in ihrer rechten Korridorhälfte gehen.

    Gibt die Zusammenfassung und je Laufrichtung die Abstände rechts der Mitte (aus Sicht der
    gehenden Person, in m) für das Histogramm zurück.
    """
    recordings: dict[str, Any] = {}
    right_by_recording, time_flags = [], []
    offsets: dict[int, list[np.ndarray]] = {1: [], -1: []}
    distances: dict[int, list[np.ndarray]] = {1: [], -1: []}
    for recording, people in sorted(points.items()):
        y_all = np.concatenate([y for _, y, _ in people])
        center = float(np.quantile(y_all, EDGE_QUANTILE) + np.quantile(y_all, 1 - EDGE_QUANTILE)) / 2
        rows, flags = [], []
        spread: dict[int, list[np.ndarray]] = {1: [], -1: []}
        for _, y, direction in people:
            offset = direction * (center - y)  # positiv = rechts der Mitte, aus Sicht der Laufrichtung
            flags.append(offset > 0)
            for sign in (1, -1):
                offsets[sign].append(offset[direction == sign])
                spread[sign].append(np.abs(offset[direction == sign]))
            if len(y) >= PERSON_POINTS:
                rows.append((np.mean(offset > 0), np.median(offset), np.sign(direction.sum())))
        table = np.array(rows, dtype=np.float64).reshape(-1, 3)
        right = table[:, 0] > 0.5
        right_by_recording.append(right)
        time_flags.append(np.concatenate(flags))
        recordings[recording] = {
            "korridormitte_y_m": center,
            "breite_laut_name_m": name_width(recording),
            "personen_rechts": share(right),
            "personen_rechts_plus_x": share(right[table[:, 2] > 0]),
            "personen_rechts_minus_x": share(right[table[:, 2] < 0]),
            "zeit_rechts": float(time_flags[-1].mean()),
            "median_abstand_rechts_m": float(np.median(table[:, 1])) if len(table) else None,
            "abstand_zur_mitte_m": {name: float(np.concatenate(spread[sign]).mean())
                                    for sign, name in ((1, "plus_x"), (-1, "minus_x"))},
        }
        for sign in (1, -1):
            distances[sign] += spread[sign]
    total = share(np.concatenate(right_by_recording)) if right_by_recording else share(np.zeros(0))
    if rng is not None:
        total["bootstrap_aufnahmen"] = cluster_interval(right_by_recording, rng)
    summary = {"aufnahmen": recordings, "personen_rechts": total,
               "zeit_rechts": float(np.concatenate(time_flags).mean()) if time_flags else None,
               "abstand_zur_mitte_m": {name: float(np.concatenate(distances[sign]).mean()) if distances[sign] else None
                                       for sign, name in ((1, "plus_x"), (-1, "minus_x"))}}
    return summary, {sign: np.concatenate(chunks) if chunks else np.zeros(0) for sign, chunks in offsets.items()}


# (b) Frontalbegegnungen ------------------------------------------------------------------------

def approach_geometry(anchor: np.ndarray, velocity: np.ndarray) -> tuple[np.ndarray, ...]:
    """Paarweise Größen am Anker für Personen [N,2] bei geradem Weitergehen.

    Gibt Annäherung (negativ: sie kommen sich näher) [N,N], TTC [N,N], projizierten kleinsten
    Abstand [N,N], Kosinus der Laufrichtungen [N,N] und Tempo [N] zurück.
    """
    relative = anchor[None] - anchor[:, None]
    relative_v = velocity[None] - velocity[:, None]
    approach = (relative * relative_v).sum(-1)
    ttc = -approach / np.maximum((relative_v ** 2).sum(-1), 1e-8)
    closest = np.linalg.norm(relative + ttc[..., None] * relative_v, axis=-1)
    speed = np.linalg.norm(velocity, axis=-1)
    cosine = (velocity @ velocity.T) / np.maximum(speed[:, None] * speed[None], 1e-8)
    return approach, ttc, closest, cosine, speed


def lateral_offset(anchors: np.ndarray, velocity: np.ndarray) -> tuple[float, float]:
    """TTC und seitlicher Versatz b zweier Personen [2,2] (A zuerst) bei geradem Weitergehen.

    b ist der seitliche Anteil des projizierten kleinsten Abstands aus Sicht von A (positiv:
    B liegt links von A, wie in den Weltbaukasten-Vorlagen).
    """
    relative, relative_v = anchors[1] - anchors[0], velocity[1] - velocity[0]
    ttc = -float(relative @ relative_v) / max(float(relative_v @ relative_v), 1e-8)
    return ttc, float(lateral(unit(velocity[0]), relative + ttc * relative_v))


def find_encounters(scenes: list[dict[str, Any]], dt: float, past_frames: int, future_frames: int,
                    velocity: str = "fit") -> list[dict[str, Any]]:
    """Echte Frontalbegegnungen, jedes Personenpaar einer Aufnahme einmal.

    Kriterium am Anker wie ``run.select_scene``: Annäherung, 0 < TTC <= Horizont, projizierter
    kleinster Abstand <= 0,6 m, Kosinus der Laufrichtungen < -0,3. Beide Personen haben alle
    Past- und Zukunftspunkte. Von den überlappenden Fenstern zählt je Paar das, dessen TTC am
    nächsten an ``REFERENCE_TTC_S`` liegt. A ist die Person, die eher in +x läuft.
    """
    horizon = future_frames * dt
    best: dict[tuple[str, int, int], dict[str, Any]] = {}
    for index, scene in enumerate(scenes):
        positions, valid, ids = scene_positions(scene)
        rows = np.flatnonzero(valid.all(axis=1))
        if len(rows) < 2:
            continue
        past = positions[rows, :past_frames]
        speed_vector = anchor_velocity(past, dt, velocity)
        approach, ttc, closest, cosine, speed = approach_geometry(past[:, -1], speed_vector)
        plausible = speed <= MAX_SPEED_MPS
        hit = np.triu((approach < 0) & (ttc > 0) & (ttc <= horizon) & (closest <= CLOSEST_M)
                      & (cosine < OPPOSITE_COS) & plausible[:, None] & plausible[None], 1)
        for first, second in zip(*np.nonzero(hit)):
            a, b = (first, second) if speed_vector[first, 0] >= speed_vector[second, 0] else (second, first)
            key = (str(scene["recording_name"]), *sorted((int(ids[rows[a]]), int(ids[rows[b]]))))
            candidate = {"scene_index": index, "rows": (int(rows[a]), int(rows[b])), "ttc_s": float(ttc[a, b])}
            if key not in best or abs(candidate["ttc_s"] - REFERENCE_TTC_S) < abs(best[key]["ttc_s"] - REFERENCE_TTC_S):
                best[key] = candidate
    return [best[key] for key in sorted(best)]


def nearest_third(positions: np.ndarray, valid: np.ndarray, pair: list[int], first: int, last: int) -> float:
    """Kleinster Abstand einer dritten Person zu A oder B in den Bildern ``first`` bis ``last``."""
    frames = np.arange(first, last + 1)
    best = math.inf
    for other in range(len(positions)):
        if other in pair:
            continue
        seen = frames[valid[other, frames]]
        if len(seen):
            distance = np.minimum(np.linalg.norm(positions[other, seen] - positions[pair[0], seen], axis=-1),
                                  np.linalg.norm(positions[other, seen] - positions[pair[1], seen], axis=-1))
            best = min(best, float(distance.min()))
    return best


def position_at(track: np.ndarray, time: float, dt: float) -> np.ndarray:
    """Punkt einer Bahn [T,2] (Schritt 0 = Anker) zur Zeit ``time``, linear zwischen den Punkten."""
    return interpolate(track[None], np.array([time / dt]))[0]


def describe_encounter(scene: dict[str, Any], rows: tuple[int, int], dt: float, past_frames: int,
                       velocity: str = "fit", extras: bool = True) -> dict[str, Any]:
    """Versatz b am Anker und der echte Ausgang einer Begegnung, gemessen wie im Weltbaukasten.

    b wie in ``lateral_offset``. ``extras=False`` lässt Ausweichen, Tempo und die dritte Person
    weg (Trainingssplit: knapp 2 statt 12 s); so misst die Vergleichszeile des Weltbaukastens.
    """
    positions, valid, ids = scene_positions(scene)
    pair = list(rows)
    past = positions[pair, :past_frames]
    speed_vector = anchor_velocity(past, dt, velocity)
    anchors = past[:, -1]
    future = positions[pair, past_frames:]
    world = Scene(persons=(Person("A", *anchors[0], *speed_vector[0]), Person("B", *anchors[1], *speed_vector[1])),
                  target=0, partner=1)
    result = evaluate(future[None], anchors[None], world, dt, screen_distance=None)
    ttc, offset = lateral_offset(anchors, speed_vector)
    t_c, side = float(result["t_c"][0]), float(result["side"][0])
    record = {
        "aufnahme": str(scene["recording_name"]), "start_frame": int(scene["start_frame"]),
        "id_a": int(ids[pair[0]]), "id_b": int(ids[pair[1]]), "ttc_s": ttc, "b_m": offset, "seite": side,
        "vorbei": bool(result["passed"][0]), "d_min_m": float(result["d_min"][0]), "t_c_s": t_c,
    }
    if not extras:
        return record
    horizon = future.shape[1] * dt
    tracks = np.concatenate([anchors[:, None], future], axis=1)
    line = line_at_anchor(past, speed_vector, dt, velocity)
    evasive, speed_change = [], []
    for person in range(2):
        track = tracks[person]
        straight = line[person] + speed_vector[person] * t_c
        deviation = float(lateral(unit(speed_vector[person]), position_at(track, t_c, dt) - straight))
        evasive.append(-side * deviation)  # positiv = zur Seite, auf der sie vorbeigehen
        before, after = max(t_c - dt, 0.0), min(t_c + dt, horizon)
        speed = np.linalg.norm(position_at(track, after, dt) - position_at(track, before, dt)) / (after - before)
        speed_change.append(float(speed / np.linalg.norm(speed_vector[person]) - 1))
    last = min(past_frames - 1 + int(math.ceil(t_c / dt)), positions.shape[1] - 1)
    return {
        **record, "ausweichen_a_m": evasive[0], "ausweichen_b_m": evasive[1], "tempo_a": speed_change[0],
        "tempo_b": speed_change[1], "dritter_m": nearest_third(positions, valid, pair, past_frames - 1, last),
    }


def measure_encounters(scenes: list[dict[str, Any]], dt: float, past_frames: int, future_frames: int,
                       velocity: str = "fit", extras: bool = True) -> list[dict[str, Any]]:
    return [describe_encounter(scenes[item["scene_index"]], item["rows"], dt, past_frames, velocity, extras)
            for item in find_encounters(scenes, dt, past_frames, future_frames, velocity)]


# Statistik -------------------------------------------------------------------------------------

def wilson(count: int, total: int) -> list[float] | None:
    """95-%-Wilson-Intervall eines Anteils (Fälle als unabhängig gezählt)."""
    if total == 0:
        return None
    p = count / total
    denominator = 1 + Z95 ** 2 / total
    center = (p + Z95 ** 2 / (2 * total)) / denominator
    half = Z95 * math.sqrt(p * (1 - p) / total + Z95 ** 2 / (4 * total ** 2)) / denominator
    return [center - half, center + half]


def share(flags: np.ndarray) -> dict[str, Any]:
    flags = np.asarray(flags, dtype=bool)
    count, total = int(flags.sum()), int(flags.size)
    return {"anteil": count / total if total else None, "n": total, "wilson95": wilson(count, total)}


def cluster_interval(groups: list[np.ndarray], rng: np.random.Generator) -> list[float] | None:
    """95-%-Bereich eines Anteils per Bootstrap über ganze Aufnahmen.

    Fälle aus derselben Aufnahme hängen zusammen (dieselben Personen, dieselben Spuren); mit
    weniger als drei Aufnahmen sagt ein solcher Bootstrap nichts.
    """
    groups = [np.asarray(group, dtype=bool) for group in groups if len(group)]
    if len(groups) < 3:
        return None
    counts = np.array([group.sum() for group in groups])
    sizes = np.array([group.size for group in groups])
    picks = rng.integers(0, len(groups), size=(BOOTSTRAP_DRAWS, len(groups)))
    return np.quantile(counts[picks].sum(axis=1) / sizes[picks].sum(axis=1), [0.025, 0.975]).tolist()


def fit_side_curve(offset: np.ndarray, right: np.ndarray) -> dict[str, float] | None:
    """Kurve P(rechts vorbei | b) = 1 / (1 + exp(-(b - b0) / w)), Maximum-Likelihood per Newton-Verfahren.

    b0 ist der Versatz, bei dem es 50 : 50 steht: b0 < 0 heißt Vorliebe für rechts vorbei
    (in m). w ist die Entscheidungsbreite: Um so viel muss sich b ändern, damit es von 50 % auf
    73 % kippt.
    """
    offset, right = np.asarray(offset, dtype=np.float64), np.asarray(right, dtype=np.float64)
    if len(offset) < 2 or right.min() == right.max():
        return None
    design = np.column_stack([np.ones_like(offset), offset])
    coefficients = np.zeros(2)
    try:
        for _ in range(100):
            probability = expit(design @ coefficients)
            weight = probability * (1 - probability)
            step = np.linalg.solve((design * weight[:, None]).T @ design, design.T @ (right - probability))
            coefficients += step
            if np.abs(step).max() < 1e-10:
                break
    except np.linalg.LinAlgError:
        return None
    intercept, slope = coefficients
    if not (np.isfinite(slope) and slope > 0):
        return None
    return {"b0_m": float(-intercept / slope), "w_m": float(1 / slope)}


def curve_interval(offsets: list[np.ndarray], rights: list[np.ndarray],
                   rng: np.random.Generator) -> dict[str, list[float]] | None:
    """95-%-Bereiche von b0 und w per Bootstrap über ganze Aufnahmen."""
    if len(offsets) < 3:
        return None
    fits = []
    for picks in rng.integers(0, len(offsets), size=(BOOTSTRAP_DRAWS, len(offsets))):
        fit = fit_side_curve(np.concatenate([offsets[i] for i in picks]), np.concatenate([rights[i] for i in picks]))
        if fit is not None:
            fits.append((fit["b0_m"], fit["w_m"]))
    values = np.array(fits)
    return {"b0_m": np.quantile(values[:, 0], [0.025, 0.975]).tolist(),
            "w_m": np.quantile(values[:, 1], [0.025, 0.975]).tolist()}


def quantiles(values: np.ndarray) -> dict[str, float] | None:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return None
    q10, median, q90 = np.quantile(values, [0.1, 0.5, 0.9])
    return {"median": float(median), "q10": float(q10), "q90": float(q90)}


def encounter_summary(records: list[dict[str, Any]], thresholds: list[float], threshold: float,
                      rng: np.random.Generator | None = None) -> dict[str, Any]:
    """Ausgänge, Seitenanteile, Kurve und Abstände der Begegnungen.

    Die Seite zählt nur, wenn beide aneinander vorbei sind. Die Ausgänge sind genau die des
    Weltbaukastens (``metrics.outcome``) mit dem Gegenüber als einziger anderer Person.
    """
    if not records:
        return {"begegnungen": 0}

    def column(key: str) -> np.ndarray:
        return np.array([record[key] for record in records])

    offset, side, d_min = column("b_m"), column("seite"), column("d_min_m")
    passed, recordings = column("vorbei").astype(bool), column("aufnahme")
    names = sorted(set(recordings.tolist()))
    head_on, right = np.abs(offset) < HEAD_ON_M, side > 0
    codes = outcome({"side": side, "passed": passed, "d_min": d_min}, threshold)

    def outcome_shares(mask: np.ndarray) -> dict[str, float] | None:
        return {name: float(np.mean(codes[mask] == code)) for name, code in OUTCOMES} if mask.any() else None

    bin_count = int(round(2 * CLOSEST_M / BIN_M))
    bin_index = np.clip(np.floor((offset + CLOSEST_M) / BIN_M).astype(int), 0, bin_count - 1)
    bins = [{"von_m": round(-CLOSEST_M + k * BIN_M, 6), "bis_m": round(-CLOSEST_M + (k + 1) * BIN_M, 6),
             **share(right[passed & (bin_index == k)])} for k in range(bin_count)]
    summary: dict[str, Any] = {
        "begegnungen": len(records), "aufnahmen": len(names), "ttc_s": quantiles(column("ttc_s")),
        "frontal": int(head_on.sum()),
        "ausgang": {"alle": outcome_shares(np.ones_like(passed)), "frontal": outcome_shares(head_on)},
        "rechts_vorbei": {"alle": share(right[passed]), "frontal": share(right[passed & head_on])},
        "seite_wie_b": float(np.mean((side == np.sign(offset))[passed])) if passed.any() else None,
        "kurve": fit_side_curve(offset[passed], right[passed]),
        "klassen": bins,
        "kleinster_abstand_m": {"alle": quantiles(d_min), "frontal": quantiles(d_min[head_on])},
        "unterschreitung": [{"schwelle_m": value, "alle": float(np.mean(d_min < value)),
                             "frontal": float(np.mean(d_min[head_on] < value)) if head_on.any() else None}
                            for value in thresholds],
        "ausweichen_m": quantiles(np.concatenate([column("ausweichen_a_m")[passed], column("ausweichen_b_m")[passed]])),
        "tempo_relativ": quantiles(np.concatenate([column("tempo_a"), column("tempo_b")])),
        "dritter_m": quantiles(column("dritter_m")[np.isfinite(column("dritter_m"))]),
        "isoliert": [{"radius_m": radius, "begegnungen": int(np.sum(column("dritter_m") > radius))}
                     for radius in ISOLATION_M],
        "je_aufnahme": {name: {"begegnungen": int(np.sum(recordings == name)),
                               "rechts_vorbei": share(right[passed & (recordings == name)]),
                               "frontal_rechts_vorbei": share(right[passed & head_on & (recordings == name)])}
                        for name in names},
    }
    if rng is not None:
        for key, mask in (("alle", passed), ("frontal", passed & head_on)):
            summary["rechts_vorbei"][key]["bootstrap_aufnahmen"] = cluster_interval(
                [right[mask & (recordings == name)] for name in names], rng)
        summary["kurve_bootstrap_aufnahmen"] = curve_interval(
            [offset[passed & (recordings == name)] for name in names],
            [right[passed & (recordings == name)] for name in names], rng)
    return summary


# Ausgaben --------------------------------------------------------------------------------------

def style_axis(axis) -> None:
    axis.set_facecolor(SURFACE)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        axis.spines[spine].set_color(AXIS)
    axis.tick_params(colors=AXIS, labelcolor=SECONDARY, labelsize=9)
    axis.grid(True, color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)


def plot_lanes(path: Path, offsets: dict[int, np.ndarray], lanes: dict[str, dict[str, Any]]) -> None:
    """Links: wo die Leute je Laufrichtung gehen. Rechts: Anteil überwiegend rechts je Aufnahme."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.25, 1]})
    figure.patch.set_facecolor(SURFACE)
    edges = np.arange(-1.9, 1.9 + 1e-9, 0.1)
    centers = (edges[:-1] + edges[1:]) / 2
    for sign, color, name in ((1, BLUE, "gehen in +x"), (-1, ORANGE, "gehen in −x")):
        counts, _ = np.histogram(offsets[sign], bins=edges)
        values = counts / max(counts.sum(), 1)
        left.plot(centers, values, drawstyle="steps-mid", color=color, linewidth=1.6, label=name)
        peak = int(np.argmax(values))
        left.annotate(name, (centers[peak], values[peak]), xytext=(0, 6), textcoords="offset points",
                      color=SECONDARY, fontsize=9, ha="center")
    left.set_ylim(0, left.get_ylim()[1] * 1.12)
    left.axvline(0, color=AXIS, linewidth=1.2)
    for half, label in ((1.5, "Wand bei 3,0 m"), (1.8, "Wand bei 3,6 m")):
        for sign in (-1, 1):
            left.axvline(sign * half, color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)))
        left.text(-half, 0.001, label, color=MUTED, fontsize=7.5, ha="right", va="bottom", rotation=90)
    left.set_xlim(-1.95, 1.95)
    left.set_xlabel("Abstand zur Korridormitte aus Sicht der gehenden Person [m]\n← links          rechts →",
                    color=SECONDARY, fontsize=9)
    left.set_ylabel("Anteil der Zeit je 10-cm-Streifen", color=SECONDARY, fontsize=9)
    left.set_title("Lage im Korridor (Trainingssplit, Mittelteil)", color=INK, fontsize=10, loc="left")
    left.legend(frameon=False, fontsize=9, labelcolor=SECONDARY, loc="upper center", ncols=2)
    style_axis(left)

    names = list(lanes)
    for position, name in enumerate(names):
        item = lanes[name]
        stats = item["personen_rechts"]
        if stats["anteil"] is None:
            continue
        color = BLUE if item["split"] == "train" else MUTED
        low, high = stats["wilson95"]
        right.plot([low, high], [position, position], color=color, linewidth=1.6, solid_capstyle="round")
        right.plot([stats["anteil"]], [position], "o", color=color, markersize=6,
                   markeredgecolor=SURFACE, markeredgewidth=1.5)
    right.axvline(0.5, color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
    right.set_yticks(range(len(names)), [f"{name} ({lanes[name]['split']})" for name in names], fontsize=8)
    right.invert_yaxis()
    bounds = [value for name in names if lanes[name]["personen_rechts"]["wilson95"]
              for value in lanes[name]["personen_rechts"]["wilson95"]]
    right.set_xlim(min([0.4, *bounds]) - 0.03, max([0.6, *bounds]) + 0.03)
    right.set_xlabel("Anteil überwiegend rechts (Punkt) mit 95-%-Intervall", color=SECONDARY, fontsize=9)
    right.set_title("Je Aufnahme (blau: Training, grau: val/test)", color=INK, fontsize=10, loc="left")
    style_axis(right)
    figure.tight_layout()
    figure.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(figure)


def plot_side_curve(path: Path, summary: dict[str, Any]) -> None:
    """Anteil rechts vorbei gegen den Versatz b, mit angepasster Kurve und Fallzahlen."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, (top, bottom) = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True,
                                         gridspec_kw={"height_ratios": [3, 1]})
    figure.patch.set_facecolor(SURFACE)
    centers = np.array([(item["von_m"] + item["bis_m"]) / 2 for item in summary["klassen"]])
    for center, item in zip(centers, summary["klassen"]):
        if item["anteil"] is None:
            continue
        low, high = item["wilson95"]
        top.plot([center, center], [low, high], color=BLUE, linewidth=1.6, solid_capstyle="round")
        top.plot([center], [item["anteil"]], "o", color=BLUE, markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.5)
    fit = summary["kurve"]
    if fit is not None:
        grid = np.linspace(-CLOSEST_M, CLOSEST_M, 241)
        top.plot(grid, expit((grid - fit["b0_m"]) / fit["w_m"]), color=SECONDARY, linewidth=1.4)
        top.text(0.02, 0.95, f"Kurve: b0 = {fit['b0_m']:+.3f} m, w = {fit['w_m']:.3f} m",
                 transform=top.transAxes, color=SECONDARY, fontsize=9, va="top")
    top.axhline(0.5, color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
    top.axvline(0, color=AXIS, linewidth=1.2)
    top.set_ylim(-0.02, 1.02)
    top.set_ylabel("Anteil rechts vorbei", color=SECONDARY, fontsize=9)
    top.set_title("Echte Frontalbegegnungen (Trainingssplit): Seite gegen Versatz am Anker",
                  color=INK, fontsize=10, loc="left")
    style_axis(top)
    counts = [item["n"] for item in summary["klassen"]]
    bottom.bar(centers, counts, width=BIN_M * 0.9, color=AXIS)
    bottom.set_ylabel("Begegnungen", color=SECONDARY, fontsize=9)
    bottom.set_xlabel("seitlicher Versatz b am Anker [m] (positiv: Gegenüber liegt links von A)",
                      color=SECONDARY, fontsize=9)
    style_axis(bottom)
    figure.tight_layout()
    figure.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(figure)


def git_state() -> dict[str, str]:
    def run(*command: str) -> str:
        try:
            return subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return "unbekannt"
    return {"commit": run("git", "rev-parse", "--short", "HEAD"),
            "status_short_model_comparison": run("git", "status", "--short", "--", "model_comparison")}


def _pct(value: float | None) -> str:
    return "–" if value is None else f"{100 * value:.0f} %"


def _signed(value: float | None) -> str:
    return "–" if value is None else f"{value:+.2f} m"


def _interval(values: list[float] | None, scale: float = 100, unit_text: str = " %", digits: int = 0) -> str:
    if values is None:
        return "–"
    return f"{scale * values[0]:.{digits}f}–{scale * values[1]:.{digits}f}{unit_text}"


def write_report(path: Path, summary: dict[str, Any]) -> None:
    """BERICHT.md: was gerechnet wurde, Zahlen, Grenzen (ohne Deutung über die Zahlen hinaus)."""
    train = summary["splits"]["train"]
    lane, meet = train["lage"], train["begegnungen"]
    lines = [
        "# Doppelspalt-Test, Phase 2: Sollwerte aus echten Daten",
        "",
        f"Erstellt {summary['erstellt']} mit `model_comparison/encounter_reference.py`. Daten: "
        f"`{summary['daten']['ordner']}` (Subset `{summary['daten']['subset']}`), Raster {summary['daten']['dt_s']} s, "
        f"{summary['daten']['past']} beobachtete und {summary['daten']['future']} zukünftige Punkte.",
        "",
        "## Was gerechnet wurde",
        "",
        f"- **(a) Lage im Korridor.** Alle beobachteten Punkte, jeder Zeitpunkt einmal, im Mittelteil "
        f"|x| ≤ {SECTION_HALF_M:g} m, wenn die Person mit mehr als {WALK_VX_MPS:g} m/s längs geht. Die Korridormitte "
        "ist je Aufnahme gemessen (Mitte zwischen 0,5-%- und 99,5-%-Quantil von y). Eine Person zählt als "
        f"„überwiegend rechts“, wenn sie mehr als die Hälfte ihrer Zeit rechts der Mitte geht (ab {PERSON_POINTS} Punkten).",
        f"- **(b) Frontalbegegnungen.** Kriterium am Anker wie `run.select_scene`: Annäherung, 0 < TTC ≤ "
        f"{summary['daten']['future'] * summary['daten']['dt_s']:g} s, projizierter kleinster Abstand ≤ {CLOSEST_M:g} m, "
        f"Laufrichtungen mit Kosinus < {OPPOSITE_COS:g}. Beide Personen mit allen Punkten. Jedes Paar zählt "
        f"einmal, im Fenster mit TTC am nächsten an {REFERENCE_TTC_S:g} s. Die Geschwindigkeit am Anker ist "
        "die Steigung der Ausgleichsgeraden durch die beobachteten Punkte. Seite, Ausgang und kleinster "
        "Abstand kommen aus `worldbuilder.metrics`, wie im Weltbaukasten. b ist der seitliche Versatz am "
        "Anker (positiv: B liegt links von A); „frontal“ heißt "
        f"|b| < {HEAD_ON_M:g} m.",
        "- **(c) Kollisionsschwellen.** Anteil der Begegnungen, deren kleinster Abstand (Mitte zu Mitte) unter "
        "der Schwelle liegt.",
        "",
        "Intervalle: Wilson zählt die Fälle als unabhängig. Der Bootstrap über Aufnahmen berücksichtigt, dass "
        "Fälle aus derselben Aufnahme zusammenhängen, und ist deshalb das ehrlichere Maß.",
        "",
        "## (a) Lage im Korridor",
        "",
        f"Trainingssplit: **{_pct(lane['personen_rechts']['anteil'])}** von {lane['personen_rechts']['n']} Personen "
        f"gehen überwiegend in ihrer rechten Korridorhälfte (Wilson {_interval(lane['personen_rechts']['wilson95'])}, "
        f"Bootstrap über Aufnahmen {_interval(lane['personen_rechts'].get('bootstrap_aufnahmen'))}). "
        f"Anteil der Zeit rechts der Mitte: {_pct(lane['zeit_rechts'])}.",
        "",
        f"Mittlerer Abstand zur Korridormitte: {lane['abstand_zur_mitte_m']['plus_x']:.2f} m für Personen, die in +x "
        f"gehen, {lane['abstand_zur_mitte_m']['minus_x']:.2f} m für Personen, die in −x gehen (Trainingssplit). "
        "Die Spalte „Mitte: +x / −x“ zeigt das je Aufnahme.",
        "",
        "| Aufnahme | Split | Breite laut Name | gemessene Mitte y | Personen | überwiegend rechts (Wilson) | "
        "+x / −x | Median Abstand rechts der Mitte | Mitte: +x / −x |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for split, content in summary["splits"].items():
        for name, item in content["lage"]["aufnahmen"].items():
            stats = item["personen_rechts"]
            lines.append(
                f"| {name} | {split} | {item['breite_laut_name_m']} m | {item['korridormitte_y_m']:.2f} m | {stats['n']} | "
                f"{_pct(stats['anteil'])} ({_interval(stats['wilson95'])}) | "
                f"{_pct(item['personen_rechts_plus_x']['anteil'])} / {_pct(item['personen_rechts_minus_x']['anteil'])} | "
                f"{_signed(item['median_abstand_rechts_m'])} | {item['abstand_zur_mitte_m']['plus_x']:.2f} / "
                f"{item['abstand_zur_mitte_m']['minus_x']:.2f} m |")
    profile = summary["breitenprofil"]
    lines += [
        "",
        "Breite der Belegung (99,5-%- minus 0,5-%-Quantil von y) je 1-m-Streifen ab x, Median über die "
        "Aufnahmen gleicher Breite; konstant heißt: Dort ist der Korridor.",
        "",
        "| Breite laut Name | " + " | ".join(f"{x:+.0f}" for x in profile["streifen_ab_x_m"]) + " |",
        "|---|" + "---|" * len(profile["streifen_ab_x_m"]),
    ]
    for width, spans in profile["spannweite_y_m"].items():
        lines.append(f"| {width} m | " + " | ".join("–" if v is None else f"{v:.2f}" for v in spans) + " |")
    outcome_all, outcome_front = meet["ausgang"]["alle"], meet["ausgang"]["frontal"]
    right_all, right_front = meet["rechts_vorbei"]["alle"], meet["rechts_vorbei"]["frontal"]
    fit, fit_ci = meet["kurve"], meet.get("kurve_bootstrap_aufnahmen")
    threshold = summary["schwelle_m"]
    lines += [
        "",
        "![Lage im Korridor](lage_im_korridor.png)",
        "",
        "## (b) Frontalbegegnungen",
        "",
        f"Trainingssplit: {meet['begegnungen']} Begegnungen aus {meet['aufnahmen']} Aufnahmen, davon {meet['frontal']} "
        f"frontal. TTC am gewählten Anker im Median {meet['ttc_s']['median']:.2f} s "
        f"(10–90 %: {meet['ttc_s']['q10']:.2f}–{meet['ttc_s']['q90']:.2f} s).",
        "",
        f"| | alle | frontal (|b| < {HEAD_ON_M:g} m) |",
        "|---|---|---|",
        f"| rechts vorbei | {_pct(outcome_all['rechts'])} | {_pct(outcome_front['rechts'])} |",
        f"| links vorbei | {_pct(outcome_all['links'])} | {_pct(outcome_front['links'])} |",
        f"| Zusammenstoß (< {threshold:.2f} m) | {_pct(outcome_all['zusammenstoss'])} | "
        f"{_pct(outcome_front['zusammenstoss'])} |",
        f"| nicht vorbei | {_pct(outcome_all['nicht_vorbei'])} | {_pct(outcome_front['nicht_vorbei'])} |",
        f"| Seite allein: rechts vorbei unter den Vorbeigegangenen | {_pct(right_all['anteil'])} (Wilson "
        f"{_interval(right_all['wilson95'])}, Bootstrap {_interval(right_all.get('bootstrap_aufnahmen'))}) | "
        f"{_pct(right_front['anteil'])} (Wilson {_interval(right_front['wilson95'])}, Bootstrap "
        f"{_interval(right_front.get('bootstrap_aufnahmen'))}) |",
        f"| kleinster Abstand, Median (10 %) | {meet['kleinster_abstand_m']['alle']['median']:.2f} m "
        f"({meet['kleinster_abstand_m']['alle']['q10']:.2f} m) | {meet['kleinster_abstand_m']['frontal']['median']:.2f} m "
        f"({meet['kleinster_abstand_m']['frontal']['q10']:.2f} m) |",
        "",
        f"- Seite wie das Vorzeichen von b: {_pct(meet['seite_wie_b'])} der Vorbeigegangenen.",
        f"- Kurve P(rechts vorbei | b): b0 = {fit['b0_m']:+.3f} m (Bootstrap {_interval(fit_ci and fit_ci['b0_m'], 1, ' m', 3)}), "
        f"w = {fit['w_m']:.3f} m (Bootstrap {_interval(fit_ci and fit_ci['w_m'], 1, ' m', 3)})." if fit else "- Kurve: –",
        f"- Ausweichen zur Vorbeigangsseite (je Person gegenüber geradeaus): Median "
        f"{100 * meet['ausweichen_m']['median']:.0f} cm (10–90 %: {100 * meet['ausweichen_m']['q10']:.0f} bis "
        f"{100 * meet['ausweichen_m']['q90']:.0f} cm).",
        f"- Tempo kurz um die Begegnung gegenüber vorher: Median {100 * meet['tempo_relativ']['median']:+.0f} % "
        f"(10–90 %: {100 * meet['tempo_relativ']['q10']:+.0f} bis {100 * meet['tempo_relativ']['q90']:+.0f} %).",
        f"- Nächste dritte Person (an A oder B, vom Anker bis zur Begegnung): Median "
        f"{meet['dritter_m']['median']:.2f} m. Ohne Dritten näher als "
        + ", ".join(f"{item['radius_m']:g} m: {item['begegnungen']}" for item in meet["isoliert"]) + " Begegnungen.",
        "",
        "![Seite gegen Versatz](seite_gegen_versatz.png)",
        "",
        "| b von … bis [m] | Begegnungen (vorbei) | rechts vorbei (Wilson) |",
        "|---|---|---|",
    ]
    for item in meet["klassen"]:
        lines.append(f"| {item['von_m']:+.1f} … {item['bis_m']:+.1f} | {item['n']} | {_pct(item['anteil'])} "
                     f"({_interval(item['wilson95'])}) |")
    lines += ["", "Je Aufnahme (Trainingssplit):", "",
              "| Aufnahme | Begegnungen | rechts vorbei | frontal: Fälle | frontal: rechts vorbei |", "|---|---|---|---|---|"]
    for name, item in meet["je_aufnahme"].items():
        lines.append(f"| {name} | {item['begegnungen']} | {_pct(item['rechts_vorbei']['anteil'])} | "
                     f"{item['frontal_rechts_vorbei']['n']} | {_pct(item['frontal_rechts_vorbei']['anteil'])} |")
    lines += ["", "Kontrollen:", "", "| | Begegnungen | rechts vorbei | frontal: Fälle | frontal: rechts vorbei | b0 |",
              "|---|---|---|---|---|---|"]
    checks = [(f"{split} (Ausgleichsgerade)", content["begegnungen"]) for split, content in summary["splits"].items()]
    checks.append(("train, Geschwindigkeit aus dem letzten Schritt", summary["kontrolle_letzter_schritt"]))
    for label, item in checks:
        if not item.get("begegnungen"):
            continue
        b0 = item["kurve"]["b0_m"] if item["kurve"] else None
        lines.append(f"| {label} | {item['begegnungen']} | {_pct(item['rechts_vorbei']['alle']['anteil'])} | "
                     f"{item['rechts_vorbei']['frontal']['n']} | {_pct(item['rechts_vorbei']['frontal']['anteil'])} | "
                     f"{'–' if b0 is None else f'{b0:+.3f} m'} |")
    lines += ["", "## (c) Kollisionsschwellen", "", "| Schwelle | Herkunft | alle | frontal |", "|---|---|---|---|"]
    origins = summary["schwellen_herkunft"]
    for item in meet["unterschreitung"]:
        key = f"{item['schwelle_m']:.3f}"
        lines.append(f"| {key} m | {origins[key]} | {_pct(item['alle'])} | {_pct(item['frontal'])} |")
    lines += [
        "",
        "## Grenzen",
        "",
        "- Der Datensatz ist dicht. Fast jede Begegnung hat eine dritte Person in der Nähe (siehe oben); "
        "die Sollwerte gelten für Begegnungen im Gedränge, nicht für zwei Personen allein.",
        "- Begegnungen sind nicht unabhängig: Dieselbe Person begegnet vielen anderen, und Spuren halten "
        "über eine ganze Aufnahme. Deshalb der Bootstrap über Aufnahmen.",
        "- Ob links und rechts im Datensatz links und rechts in der echten Welt sind, hängt von der "
        "Händigkeit des Koordinatensystems ab. Die Drehung um 90° beim Aufbereiten ändert sie nicht; die "
        "Rohdaten selbst sind nicht geprüft. Für den Vergleich Modell gegen dieselben Daten ist das egal.",
        "- Die beiden Laufrichtungen sind verschieden verteilt (siehe (a)). Laufrichtungen umkehren ist für "
        "diese Daten also keine Symmetrie.",
        "- Dritte Personen zählen in Zukunftsbildern nur, wenn sie am Anker sichtbar waren (sonst ist ihre "
        "Zukunft nicht absolut bekannt).",
        "- Handgesetzte Werte stehen in `manifest.json` mit ihrer Herkunft.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sollwerte aus echten Daten (Doppelspalt-Test, Phase 2)")
    parser.add_argument("--data-dir", default="data/interim/moflow_bi2009")
    parser.add_argument("--subset", default="bi2009")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--seed", type=int, default=42, help="nur für den Bootstrap")
    parser.add_argument("--output-dir", default="outputs/model_comparison/doppelspalt_sollwerte_bi2009")
    args = parser.parse_args()
    if "train" not in args.splits:
        parser.error("Der Trainingssplit ist der Sollwert und muss dabei sein")

    settings = DataSettings(directory=args.data_dir, subset=args.subset)
    dt, past, future = settings.dt, settings.past_frames, settings.future_frames
    output = project_path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    scenes = {split: build_split(settings, split, loader_config(settings)).scenes for split in args.splits}
    nearest = nearest_neighbour_distances(scenes["train"])  # wie measure_context im Weltbaukasten
    nn_p1, nn_p5 = float(nearest.quantile(0.01)), float(nearest.quantile(0.05))
    origins = {f"{nn_p1:.3f}": "1-%-Quantil Nachbarabstand (train)", f"{nn_p5:.3f}": "5-%-Quantil Nachbarabstand (train)"}
    for value in FIXED_THRESHOLDS_M:
        origins.setdefault(f"{value:.3f}", "von Hand (Weltbaukasten)")
    thresholds = sorted({nn_p1, nn_p5, *FIXED_THRESHOLDS_M})

    splits: dict[str, Any] = {}
    lane_table: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    train_offsets: dict[int, np.ndarray] = {}
    profile: dict[str, Any] = {}
    for split in args.splits:
        tracks = observed_tracks(scenes[split])
        lanes, offsets = lane_summary(walking_points(tracks, dt), rng if split == "train" else None)
        records = measure_encounters(scenes[split], dt, past, future)
        splits[split] = {"lage": lanes,
                         "begegnungen": encounter_summary(records, thresholds, nn_p1, rng if split == "train" else None)}
        lane_table.update({name: {**item, "split": split} for name, item in lanes["aufnahmen"].items()})
        rows += [{"split": split, **record} for record in records]
        if split == "train":
            train_offsets, profile = offsets, width_profile(tracks)
        print(f"{split}: {len(records)} Begegnungen, {lanes['personen_rechts']['n']} Personen", flush=True)
    check = encounter_summary(measure_encounters(scenes["train"], dt, past, future, "last"), thresholds, nn_p1)

    summary = {
        "erstellt": now_iso(),
        "daten": {"ordner": args.data_dir, "subset": args.subset, "dt_s": dt, "past": past, "future": future},
        "schwelle_m": nn_p1, "schwellen_herkunft": origins, "breitenprofil": profile,
        "splits": splits, "kontrolle_letzter_schritt": check,
    }
    parameters = {
        "WALK_VX_MPS": (WALK_VX_MPS, "von Hand (Auftrag Phase 2a)"),
        "SECTION_HALF_M": (SECTION_HALF_M, "von Hand, aus dem Breitenprofil"),
        "EDGE_QUANTILE": (EDGE_QUANTILE, "von Hand"),
        "PERSON_POINTS": (PERSON_POINTS, "von Hand"),
        "CLOSEST_M": (CLOSEST_M, "wie run.select_scene"),
        "OPPOSITE_COS": (OPPOSITE_COS, "wie run.select_scene"),
        "horizon_s": (future * dt, "aus den Daten"),
        "REFERENCE_TTC_S": (REFERENCE_TTC_S, "wie t* im Weltbaukasten"),
        "ISOLATION_M": (list(ISOLATION_M), "von Hand (Auftrag Phase 2b)"),
        "HEAD_ON_M": (HEAD_ON_M, "von Hand"),
        "BIN_M": (BIN_M, "von Hand"),
        "nn_p1_m": (nn_p1, "gemessen (train)"),
        "nn_p5_m": (nn_p5, "gemessen (train)"),
        "FIXED_THRESHOLDS_M": (list(FIXED_THRESHOLDS_M), "von Hand (Weltbaukasten)"),
        "BOOTSTRAP_DRAWS": (BOOTSTRAP_DRAWS, "von Hand (Weltbaukasten)"),
    }
    manifest = {
        "erstellt": summary["erstellt"],
        "befehl": "python -m model_comparison.encounter_reference " + " ".join(sys.argv[1:]),
        "daten": {**summary["daten"], "sha256": {
            split: file_sha256(settings.path / "original" / settings.subset / f"{settings.subset}_{split}.pkl")
            for split in args.splits}},
        "parameter": {name: {"wert": value, "herkunft": origin} for name, (value, origin) in parameters.items()},
        "seed": args.seed, "git": git_state(),
        "versionen": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__},
    }
    write_json(output / "summary.json", summary)
    write_json(output / "manifest.json", manifest)
    write_csv(output / "begegnungen.csv", rows)
    plot_lanes(output / "lage_im_korridor.png", train_offsets, lane_table)
    plot_side_curve(output / "seite_gegen_versatz.png", splits["train"]["begegnungen"])
    write_report(output / "BERICHT.md", summary)
    print(f"Fertig: {output}")


if __name__ == "__main__":
    main()
