"""Verhalten der Kreuzungs-Teacher auf echten Validierungsszenen, reproduzierbar (ab 09.11.).

Ersetzt die Probeskripte ``val_sway.py`` und ``val_speed.py`` vom 09.11. und folgt Abschnitt 1 des
Auftrags „Menschliches Ausweichen gezielt verbessern“ (``output/moflow_auftrag_an_claude_2026-11-09.md``):

- Eine Kohorte für alle Quellen, nur aus den echten Bahnen bestimmt (wie ``real_distances.scene_cohort``:
  volle echte Zukunft, zwei gültige letzte Punkte). Keine Vorhersage fällt heraus, weil sie steht.
- Laufrichtung kausal aus der beobachteten Vergangenheit (Ausgleichsgerade bis zum Anker), nicht aus
  der Sehne zum Endpunkt. Ohne erkennbare Richtung sind richtungsbezogene Größen NaN; ihr Anteil
  steht im Ergebnis.
- Nettofortschritt entlang dieser Richtung, Luftlinie und Weglänge getrennt; Tempo je Schritt,
  Stillstandsdauer und Endstillstand.
- Seitlich: glatter Bogen (Parabel durch Anker und 12 Punkte) und Rest nach der Parabel getrennt.
- Begegnungen aus der echten Vergangenheit (Konfliktpaare bei geradem Weitergehen) mit Ausgang
  Kontakt, Passage abgeschlossen oder am Horizont offen; Ausweichbeginn je Person.
- Unsicherheit per Bootstrap über die Aufnahmen: Die 20 Zukünfte einer Szene entstehen gemeinsam,
  und überlappende Fenster teilen Personen; unabhängig sind nur die Aufnahmen.

    .venv/bin/python -m moflow_objectives.behavior \\
        --runs outputs/moflow_objectives/cross90_20261108 --variants F3 V3 V0 \\
        --checkpoints checkpoint_best_avg checkpoint_last --reference F3:checkpoint_last \\
        --output-dir outputs/moflow_objectives/verhalten_cross90/kontrolle

``--reference F3:checkpoint_last`` vergleicht alle Quellen mit diesem einen Checkpoint. Nur
``--reference F3`` paart je Checkpoint: F4:checkpoint_last mit F3:checkpoint_last, F4:checkpoint_best_avg
mit F3:checkpoint_best_avg (so für den Pilot, siehe ``PILOT_F4.md``). Je Quelle wird die Messung
unter ``quellen/`` gespeichert und wiederverwendet, solange Checkpoint (SHA-256), Szenen und
Einstellungen gleich sind. Ergebnis: ``ERGEBNIS.md``, ``verhalten.json`` und ``bilder/``.
"""

from __future__ import annotations

import argparse
import copy
import functools
import hashlib
import json
import math
import platform
import shutil
import struct
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from . import ROOT

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from model_comparison.dataset_card import STANDING_SPEED_MPS  # noqa: E402
from model_comparison.encounter_metrics import EPS_FLOOR_M, EPS_NULL_FACTOR  # noqa: E402
from model_comparison.encounter_reference import CLOSEST_M, REFERENCE_TTC_S, approach_geometry  # noqa: E402
from model_comparison.real_distances import closest_approach, person_hits, scene_cohort  # noqa: E402
from model_comparison.worldbuilder.metrics import BOOTSTRAP_DRAWS  # noqa: E402
from model_comparison.worldbuilder.scene import MAX_SPEED_MPS  # noqa: E402

from .evaluate import CHECKPOINT_RULES, project_path, reuse, shown_path, validation_entry, write_stamp  # noqa: E402

FORMAT = "moflow_objectives_behavior/v1"
PROFILE = ROOT / "model_comparison" / "worldbuilder" / "crossing_profile.json"
SEED = 42  # wie in allen Vergleichen: Seed einer Szene = 42 + Datensatzindex
SCENE_STRIDE = 12  # von Hand gesetzt: Abstand = Zukunftslänge in Bildern, so überlappen sich bewertete Zukünfte nicht
MIN_PAST_POINTS = 4  # von Hand gesetzt: Laufrichtung aus mindestens 4 zusammenhängenden Punkten bis zum Anker (1,2 s)
# Laufrichtung erst ab 0,1 m/s (Stehgrenze wie dataset_card): Die Ausgleichsgerade über 8 Punkte ist bei
# 4,8 cm Trackingrauschen dann auf etwa 10° genau (Steigungsfehler 0,019 m/s).
DIRECTION_MPS = STANDING_SPEED_MPS
CROSSING_COS = math.cos(math.radians(45.0))  # von Hand gesetzt: kreuzend 45–135°, entgegen über 135°, sonst gleichläufig
# Passage abgeschlossen, wenn der Abstand nach seinem kleinsten Wert um mehr als zweimal das Rauschen des Abstands
# zweier Personen (√2 × Trackingrauschen aus dem Profil) wieder gewachsen ist.
PASS_NOISE_FACTOR = 2.0  # von Hand gesetzt
END_STEPS = 3  # wie findings.measure_baseline: Endstillstand aus den letzten 3 Schritten (1,2 s)
MIN_FREE = 200  # von Hand gesetzt: so viele freie Personen braucht die Ausweichgrenze, sonst zählen alle gehenden
HIST_BINS = 2000  # von Hand gesetzt: Auflösung der Mediane im Bootstrap (Spanne / 2000, im Behälter interpoliert)
MIN_RECORDINGS = 3  # wie real_distances.cluster_rate: darunter kein Bootstrap-Bereich
PLOT_ENCOUNTERS = 3  # von Hand gesetzt: Kreuzungsbegegnungen mit Bild, je eine aus verschiedenen Aufnahmen
PLOT_SAMPLES = 5  # von Hand gesetzt: so viele der 20 gemeinsamen Zukünfte je Bildzeile
OUTCOMES = ("kontakt", "abgeschlossen", "offen")
KINDS = ("kreuzend", "entgegen", "gleichlaeufig")
CONFIG_IGNORED = {"cfg_dir", "cfg_name", "cfg_path", "description", "log_dir", "model_dir", "model_path",
                  "sample_dir", "tag", "results_root_dir"}
TRUTH = "echt"

# Kennzahl: (Statistik, Einheit, Beschreibung). "median" über alle Zukünfte aller Personen (jede Person zählt
# mit ihren K Zukünften gleich viel), "mean"/"share" als Mittel.
METRICS: dict[str, tuple[str, str, str]] = {
    "netto_m": ("median", "m", "Nettofortschritt entlang der beobachteten Laufrichtung (Anker → Endpunkt)"),
    "luftlinie_m": ("median", "m", "Luftlinie Anker → Endpunkt (die Größe hinter den früheren „67–82 %“)"),
    "weg_m": ("median", "m", "zurückgelegte Weglänge über die 12 Schritte"),
    "tempo_rel": ("median", "", "mittleres Tempo der Zukunft geteilt durch das beobachtete Tempo"),
    "stillstand_s": ("mean", "s", "Stillstandsdauer: Zeit mit Schritttempo unter 0,1 m/s"),
    "endstillstand": ("share", "", "steht am Ende: Tempo der letzten 1,2 s unter 0,1 m/s"),
    "seitlich_max_m": ("median", "m", "größte seitliche Auslenkung von der beobachteten Laufrichtung"),
    "bogen_m": ("median", "m", "glatter Bogen: größte Auslenkung der Parabel durch die seitliche Lage"),
    "rest_cm": ("median", "cm", "Rest der seitlichen Lage nach der Parabel (RMS), das frühere „Wobble“"),
    "a_seitlich_rms": ("median", "m/s²", "seitliche Beschleunigung RMS"),
    "a_rms": ("median", "m/s²", "Beschleunigung RMS (Betrag)"),
    "kontakt": ("share", "", "kommt einer anderen Person der Kohorte näher als die Kontaktgrenze"),
    "weicht_aus": ("share", "", "seitliche Lage überschreitet irgendwann die Ausweichgrenze"),
    "ausweichbeginn_s": ("median", "s", "erster Zeitpunkt über der Ausweichgrenze (nur wer ausweicht)"),
    "ade_m": ("mean", "m", "mittlerer Abstand zur echten Zukunft über 12 Schritte (ADE, Mittel über Zukünfte)"),
    "fde_m": ("mean", "m", "Abstand zum echten Endpunkt (FDE, Mittel über Zukünfte)"),
}
# Gegenprobe „A allein“: je Szene eine kreuzende Begegnung (TTC am nächsten an 2 s, wie die Bilder). Im Modell
# wird B ausgeblendet (Kontext-, Vorhersage- und Zielmaske, also wie ein Füllplatz); A behält Zeile und
# Zufallszahlen. Reaktion auf B = Kennzahl von A mit B minus dieselbe Kennzahl ohne B, je Zukunft gepaart.
REACTION = ("bogen_m", "seitlich_max_m", "netto_m", "stillstand_s", "tempo_rel")


# Geometrie -----------------------------------------------------------------------------------

@functools.lru_cache(maxsize=4)
def parabola(points: int) -> np.ndarray:
    """Projektion [T,T] auf die Ausgleichsparabel über ``points`` gleich verteilte Zeitpunkte."""
    time = np.arange(points, dtype=np.float64)
    design = np.stack([np.ones_like(time), time, time ** 2], axis=1)
    return design @ np.linalg.pinv(design)


def fitted_velocity(past: np.ndarray, valid: np.ndarray, dt: float, min_points: int = MIN_PAST_POINTS) -> np.ndarray:
    """Geschwindigkeit am Anker [A,2] aus der Ausgleichsgeraden über die gültigen Punkte bis zum Anker.

    Es zählt nur der zusammenhängende gültige Abschnitt, der am Anker endet (``valid`` [A,P]); mit
    weniger als ``min_points`` Punkten ist sie NaN. Kausal: nur beobachtete Punkte.
    """
    agents, points = valid.shape
    run = np.zeros(agents, dtype=int)
    for column in range(points - 1, -1, -1):
        run += valid[:, column] & (run == points - 1 - column)
    velocity = np.full((agents, 2), np.nan)
    for length in np.unique(run[run >= min_points]):
        rows = np.flatnonzero(run == length)
        segment = past[rows, points - length:]
        time = np.arange(length) - (length - 1) / 2
        centered = segment - segment.mean(axis=1, keepdims=True)
        velocity[rows] = (time[None, :, None] * centered).sum(axis=1) / (time ** 2).sum() / dt
    return velocity


def frames(velocity: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vorwärts- und Linksrichtung [A,2] (NaN unter ``DIRECTION_MPS``) und beobachtetes Tempo [A]."""
    speed = np.linalg.norm(velocity, axis=-1)
    usable = np.isfinite(speed) & (speed >= DIRECTION_MPS)
    forward = np.full_like(velocity, np.nan)
    forward[usable] = velocity[usable] / speed[usable, None]
    return forward, np.stack([-forward[:, 1], forward[:, 0]], axis=-1), speed


def measure_tracks(tracks: np.ndarray, truth: np.ndarray, forward: np.ndarray, normal: np.ndarray,
                   observed_speed: np.ndarray, pairs: np.ndarray, eps: np.ndarray, contact_m: float,
                   pass_margin_m: float, dt: float) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Kennzahlen je Zukunft und Person [K,n] und Ausgang je Paar [K,P] (Index in ``OUTCOMES``).

    ``tracks`` [K,n,T+1,2] beginnen am Anker, ``truth`` [n,T,2] ist die echte Zukunft. Die Rahmen
    [n,2] und ``pairs`` [P,2] (lokale Indizes) stammen aus der echten Vergangenheit, ``eps`` [T+1]
    ist die Ausweichgrenze je Zeitpunkt. Alle Quellen laufen durch diese eine Funktion.
    """
    samples, persons, points, _ = tracks.shape
    step = np.diff(tracks, axis=2)
    speed = np.linalg.norm(step, axis=-1) / dt  # [K,n,T]
    relative = tracks - tracks[:, :, :1]
    side = np.einsum("knti,ni->knt", relative, normal)  # NaN ohne Laufrichtung
    smooth = side @ parabola(points).T
    has_direction = np.isfinite(normal[:, 0])
    beyond = np.abs(np.nan_to_num(side)) > eps
    evades = beyond.any(-1)
    onset = np.where(evades, beyond.argmax(-1) * dt, np.nan)
    evades = evades.astype(np.float64)
    evades[:, ~has_direction] = np.nan
    onset[:, ~has_direction] = np.nan
    minimum = np.stack([closest_approach(tracks[k]) for k in range(samples)])  # [K,n,n]
    start = np.linalg.norm(tracks[0, :, None, 0] - tracks[0, None, :, 0], axis=-1)
    contact = person_hits(minimum, start, contact_m, np.ones((persons, persons), dtype=bool))
    error = np.linalg.norm(tracks[:, :, 1:] - truth[None], axis=-1)  # [K,n,T]
    values = {
        "netto_m": (relative[:, :, -1] * forward).sum(-1),
        "luftlinie_m": np.linalg.norm(relative[:, :, -1], axis=-1),
        "weg_m": speed.sum(-1) * dt,
        "tempo_rel": speed.mean(-1) / np.where(has_direction, observed_speed, np.nan),
        "stillstand_s": (speed < STANDING_SPEED_MPS).sum(-1) * dt,
        "endstillstand": (speed[..., -END_STEPS:].mean(-1) < STANDING_SPEED_MPS).astype(np.float64),
        "seitlich_max_m": np.abs(side).max(-1),
        "bogen_m": np.abs(smooth).max(-1),
        "rest_cm": 100 * np.sqrt(((side - smooth) ** 2).mean(-1)),
        "a_seitlich_rms": np.sqrt(((np.diff(side, n=2, axis=2) / dt ** 2) ** 2).mean(-1)),
        "a_rms": np.sqrt(((np.linalg.norm(np.diff(tracks, n=2, axis=2), axis=-1) / dt ** 2) ** 2).mean(-1)),
        "kontakt": contact.astype(np.float64),
        "weicht_aus": evades,
        "ausweichbeginn_s": onset,
        "ade_m": error.mean(-1),
        "fde_m": error[..., -1],
    }
    if len(pairs):
        first, second = pairs[:, 0], pairs[:, 1]
        closest = minimum[:, first, second]
        end = np.linalg.norm(tracks[:, first, -1] - tracks[:, second, -1], axis=-1)
        outcome = np.where(closest < contact_m, 0, np.where(end - closest > pass_margin_m, 1, 2))
    else:
        outcome = np.zeros((samples, 0), dtype=int)
    return {name: value.astype(np.float32) for name, value in values.items()}, outcome.astype(np.int8)


# Kohorte und Begegnungen aus den echten Bahnen -----------------------------------------------

@dataclass
class Layout:
    """Bewertete Szenen, Kohorte, Rahmen und Begegnungen; alles nur aus echten Bahnen bestimmt."""

    scenes: list[dict[str, Any]]
    recordings: list[str]
    rows: list[np.ndarray]  # Agentenzeilen der Kohorte je Szene
    offsets: np.ndarray  # erster globaler Personenindex je Szene, plus Gesamtzahl am Ende
    pairs: list[np.ndarray]  # [P,2] lokale Indizes je Szene
    person: dict[str, np.ndarray]  # je Person der Kohorte
    pair: dict[str, np.ndarray]  # je Konfliktpaar
    truth: list[np.ndarray]  # [n,T,2] echte Zukunft je Szene
    anchors: list[np.ndarray]  # [n,2]
    pasts: list[np.ndarray]  # [n,P,2] beobachtete Vergangenheit, NaN wo ungültig (für die Bilder)
    context: list[np.ndarray]  # [M,2] Anker aller beobachteten Personen der Szene (für die Bilder)
    eps: np.ndarray  # Ausweichgrenze [T+1]
    eps_source: str
    plots: list[dict[str, Any]]
    alone: dict[str, np.ndarray] = field(default_factory=dict)  # Gegenprobe: je Szene ein Paar (A gemessen, B aus)

    def fingerprint(self) -> str:
        digest = hashlib.sha256(json.dumps(self.scenes, sort_keys=True).encode())
        digest.update(np.round(self.eps, 6).tobytes())
        return digest.hexdigest()


def build_layout(dataset, indices: list[int], dt: float, future_frames: int, contact_m: float,
                 encounter_kind: int = 0) -> Layout:
    """``encounter_kind``: Art der Begegnung für Bilder und Gegenprobe (Index in ``KINDS``; Kreuzung 0, im
    Gegenstromkorridor bi2009 1 = entgegen)."""
    from spdiff_baseline.evaluate import scene_iterator

    horizon = future_frames * dt
    recordings = sorted({str(dataset.scenes[index]["recording_name"]) for index in indices})
    number = {name: position for position, name in enumerate(recordings)}
    scenes, rows_all, pairs_all, truth_all, anchors_all, pasts, context, sides = [], [], [], [], [], [], [], []
    person, pair = defaultdict(list), defaultdict(list)
    offset = 0
    for scene_number, (_, batch) in enumerate(scene_iterator(dataset, indices, 4)):
        cohort, anchor, _, agents = scene_cohort(batch)
        anchor = np.nan_to_num(anchor)
        past = batch.inputs.past_position[0].double().numpy()
        valid = (batch.inputs.past_valid[0] & batch.inputs.agent_mask[0][:, None]).numpy().astype(bool)
        velocity = fitted_velocity(past, valid, dt)
        forward, normal, speed = frames(velocity)
        present = valid[:, -1]
        moving = np.isfinite(forward[:, 0]) & (speed <= MAX_SPEED_MPS) & present
        start = np.linalg.norm(anchor[:, None] - anchor[None], axis=-1)
        approach, ttc, closest, cosine, _ = approach_geometry(anchor, np.nan_to_num(velocity))
        conflict = ((approach < 0) & (ttc > 0) & (ttc <= horizon) & (closest <= CLOSEST_M) & (start >= contact_m)
                    & moving[:, None] & moving[None])
        np.fill_diagonal(conflict, False)
        rows = np.flatnonzero(cohort)
        local = np.full(len(anchor), -1)
        local[rows] = np.arange(len(rows))
        others = present[None] & ~np.eye(len(anchor), dtype=bool)
        recording = number[str(batch.meta.recording_name[0])]
        person["aufnahme"].append(np.full(len(rows), recording))
        person["szene"].append(np.full(len(rows), scene_number))
        person["vorwaerts"].append(forward[rows])
        person["links"].append(normal[rows])
        person["tempo_beobachtet_mps"].append(speed[rows])
        person["naechster_m"].append(np.where(others, start, np.inf)[rows].min(-1) if len(rows) else np.zeros(0))
        person["konflikte"].append(conflict[rows].sum(-1))
        first, second = np.nonzero(np.triu(conflict, 1))
        keep = (local[first] >= 0) & (local[second] >= 0)
        first, second = first[keep], second[keep]
        kind = np.where(np.abs(cosine[first, second]) <= CROSSING_COS, 0, np.where(cosine[first, second] < 0, 1, 2))
        local_pairs = np.stack([local[first], local[second]], axis=1) if len(first) else np.zeros((0, 2), dtype=int)
        pair["aufnahme"].append(np.full(len(local_pairs), recording))
        pair["szene"].append(np.full(len(local_pairs), scene_number))
        pair["art"].append(kind)
        pair["a"].append(offset + local_pairs[:, 0])
        pair["b"].append(offset + local_pairs[:, 1])
        pair["ttc_s"].append(ttc[first, second])
        pair["abstand_projiziert_m"].append(closest[first, second])
        pair["abstand_anker_m"].append(start[first, second])
        truth = batch.targets.future_position[0].double().numpy()[rows]
        truth_all.append(truth)
        anchors_all.append(anchor[rows])
        pasts.append(np.where(valid[rows, :, None], past[rows], np.nan))
        context.append(anchor[present])
        relative = np.concatenate([np.zeros((len(rows), 1, 2)), truth - anchor[rows, None]], axis=1)
        sides.append((relative * normal[rows, None]).sum(-1))
        rows_all.append(rows)
        pairs_all.append(local_pairs)
        scenes.append({"index": int(batch.meta.dataset_index[0]), "aufnahme": str(batch.meta.recording_name[0]),
                       "start_frame": int(batch.meta.start_frame[0]), "personen": int(agents),
                       "kohorte": int(len(rows)), "paare": int(len(local_pairs))})
        offset += len(rows)
    person_arrays = {key: np.concatenate(value) for key, value in person.items()}
    pair_arrays = {key: np.concatenate(value) for key, value in pair.items()}
    pair_arrays["art"] = pair_arrays["art"].astype(np.int8)
    side = np.concatenate(sides)
    walking = np.isfinite(person_arrays["vorwaerts"][:, 0])
    free = walking & (person_arrays["konflikte"] == 0)
    reference, eps_source = (free, "freie Personen") if free.sum() >= MIN_FREE else (walking, "alle gehenden Personen")
    eps = np.maximum(EPS_FLOOR_M, EPS_NULL_FACTOR * side[reference].std(axis=0))
    layout = Layout(scenes=scenes, recordings=recordings, rows=rows_all,
                    offsets=np.cumsum([0] + [len(rows) for rows in rows_all]), pairs=pairs_all,
                    person=person_arrays, pair=pair_arrays, truth=truth_all, anchors=anchors_all, pasts=pasts,
                    context=context, eps=eps, eps_source=f"{eps_source} ({int(reference.sum())})", plots=[])
    layout.plots = choose_plots(layout, encounter_kind)
    layout.alone = choose_alone(layout, encounter_kind)
    return layout


def choose_plots(layout: Layout, kind: int = 0) -> list[dict[str, Any]]:
    """Je Aufnahme die Begegnung der Art ``kind`` (Index in ``KINDS``, Standard kreuzend) mit der TTC am
    nächsten an 2 s; nur aus echten Daten."""
    best: dict[int, int] = {}
    pair = layout.pair
    for number in np.flatnonzero(pair["art"] == kind):
        recording = int(pair["aufnahme"][number])
        score = abs(float(pair["ttc_s"][number]) - REFERENCE_TTC_S)
        if recording not in best or score < abs(float(pair["ttc_s"][best[recording]]) - REFERENCE_TTC_S):
            best[recording] = int(number)
    plots = []
    for recording in sorted(best)[:PLOT_ENCOUNTERS]:
        number = best[recording]
        scene = int(pair["szene"][number])
        offset = int(layout.offsets[scene])
        local = (int(pair["a"][number]) - offset, int(pair["b"][number]) - offset)
        plots.append({"paar": number, "szene": scene, "lokal": local, "aufnahme": layout.recordings[recording],
                      "index": layout.scenes[scene]["index"], "ttc_s": float(pair["ttc_s"][number]),
                      "vergangenheit": layout.pasts[scene][list(local)], "umgebung": layout.context[scene]})
    return plots


def choose_alone(layout: Layout, kind: int = 0) -> dict[str, np.ndarray]:
    """Je Szene die Begegnung der Art ``kind`` (Standard kreuzend) mit der TTC am nächsten an 2 s; A wird
    gemessen, B ausgeblendet.

    Gleiche Regel wie ``choose_plots`` (erstes Minimum), daher ist jedes Bildpaar auch hier dabei.
    """
    pair = layout.pair
    crossing = np.flatnonzero(pair["art"] == kind)
    chosen = []
    for scene in range(len(layout.rows)):
        numbers = crossing[pair["szene"][crossing] == scene]
        if len(numbers):
            chosen.append(int(numbers[np.argmin(np.abs(pair["ttc_s"][numbers] - REFERENCE_TTC_S))]))
    chosen = np.array(chosen, dtype=np.int64)
    scenes = pair["szene"][chosen].astype(np.int64)
    hidden = [int(layout.rows[scene][int(pair["b"][number]) - int(layout.offsets[scene])])
              for number, scene in zip(chosen, scenes)]
    return {"paar": chosen, "szene": scenes, "a": pair["a"][chosen].astype(np.int64),
            "b": pair["b"][chosen].astype(np.int64), "b_zeile": np.array(hidden, dtype=np.int64),
            "aufnahme": pair["aufnahme"][chosen].astype(np.int64)}


# Quellen messen ------------------------------------------------------------------------------

def real_tracks(layout: Layout) -> Iterator[np.ndarray]:
    for anchor, truth in zip(layout.anchors, layout.truth):
        yield np.concatenate([anchor[:, None], truth], axis=1)[None]


def model_tracks(runtime, dataset, indices: list[int], layout: Layout) -> Iterator[np.ndarray]:
    from data.dataloader_juelich import seq_collate_juelich
    from spdiff_baseline.compare import predict_moflow
    from spdiff_baseline.evaluate import scene_iterator

    for scene_number, (item, batch) in enumerate(scene_iterator(dataset, indices, 4)):
        index = int(batch.meta.dataset_index[0])
        if index != layout.scenes[scene_number]["index"]:
            raise ValueError(f"Szene {scene_number}: Datensatzindex {index}, erwartet {layout.scenes[scene_number]['index']}")
        output = predict_moflow(runtime, "teacher", seq_collate_juelich([item]), SEED + index)[0]
        output = output.detach().cpu().numpy().astype(np.float64)  # [K,A,T,2]
        if output.shape[1] != batch.inputs.agent_mask.shape[1] or not np.isfinite(output).all():
            raise ValueError(f"Szene {index}: ungültige Vorhersage {output.shape}")
        rows = layout.rows[scene_number]
        anchor = layout.anchors[scene_number]
        start = np.broadcast_to(anchor[None, :, None], (output.shape[0], len(rows), 1, 2))
        yield np.concatenate([start, output[:, rows]], axis=2)


def alone_tracks(runtime, dataset, layout: Layout) -> Iterator[np.ndarray]:
    """Je Paar der Gegenprobe die Zukünfte von A [K,1,T+1,2] in derselben Szene ohne B, gleicher Seed.

    B bleibt als Zeile im Tensor, ist aber in Kontext-, Vorhersage- und Zielmaske aus; Encoder und
    Denoiser behandeln ihn damit wie einen Füllplatz. Form und Zufallszahlen von A ändern sich nicht.
    """
    from data.dataloader_juelich import seq_collate_juelich
    from spdiff_baseline.compare import predict_moflow
    from spdiff_baseline.evaluate import scene_iterator

    alone = layout.alone
    wanted = [layout.scenes[int(scene)]["index"] for scene in alone["szene"]]
    for position, (item, batch) in enumerate(scene_iterator(dataset, wanted, 4)):
        scene = int(alone["szene"][position])
        index = int(batch.meta.dataset_index[0])
        if index != wanted[position]:
            raise ValueError(f"Gegenprobe {position}: Datensatzindex {index}, erwartet {wanted[position]}")
        hidden = int(alone["b_zeile"][position])
        masked = dict(item)
        for key in ("context_mask", "prediction_mask", "target_mask"):
            masked[key] = item[key].clone()
            masked[key][hidden] = False
        output = predict_moflow(runtime, "teacher", seq_collate_juelich([masked]), SEED + index)[0]
        output = output.detach().cpu().numpy().astype(np.float64)  # [K,A,T,2]
        local = int(alone["a"][position]) - int(layout.offsets[scene])
        row = int(layout.rows[scene][local])
        if row == hidden or not np.isfinite(output[:, row]).all():
            raise ValueError(f"Szene {index}: ungültige Vorhersage für A ohne B")
        start = np.broadcast_to(layout.anchors[scene][local][None, None, None], (output.shape[0], 1, 1, 2))
        yield np.concatenate([start, output[:, [row]]], axis=2)


def measure_alone(tracks: Iterator[np.ndarray], layout: Layout, contact_m: float, pass_margin_m: float,
                  dt: float) -> dict[str, np.ndarray]:
    """Kennzahlen von A ohne B [K,P] mit denselben Rahmen wie in ``measure_source``; dazu A in den Bildpaaren."""
    alone = layout.alone
    plotted = {int(plot["paar"]): slot for slot, plot in enumerate(layout.plots)}
    parts: dict[str, list[np.ndarray]] = defaultdict(list)
    plot_tracks = {}
    for position, track in enumerate(tracks):
        person, scene = int(alone["a"][position]), int(alone["szene"][position])
        local = person - int(layout.offsets[scene])
        values, _ = measure_tracks(
            track, layout.truth[scene][[local]], layout.person["vorwaerts"][[person]], layout.person["links"][[person]],
            layout.person["tempo_beobachtet_mps"][[person]], np.zeros((0, 2), dtype=int), layout.eps, contact_m,
            pass_margin_m, dt)
        for name in REACTION:
            parts[name].append(values[name])
        if int(alone["paar"][position]) in plotted:
            plot_tracks[plotted[int(alone["paar"][position])]] = track[:, 0].astype(np.float32)
    if len(parts[REACTION[0]]) != len(alone["a"]):
        raise ValueError(f"{len(parts[REACTION[0]])} Paare gemessen, erwartet {len(alone['a'])}")
    result = {f"allein_{name}": np.concatenate(value, axis=1) for name, value in parts.items()}
    if plot_tracks:
        slots = sorted(plot_tracks)
        result["allein_bilder_platz"] = np.array(slots, dtype=np.int64)
        result["allein_bilder"] = np.stack([plot_tracks[slot] for slot in slots])  # [Bilder,K,T+1,2]
    return result


def measure_source(tracks: Iterator[np.ndarray], layout: Layout, contact_m: float, pass_margin_m: float,
                   dt: float) -> dict[str, np.ndarray]:
    parts: dict[str, list[np.ndarray]] = defaultdict(list)
    outcomes, plot_tracks = [], {}
    for scene_number, track in enumerate(tracks):
        span = slice(int(layout.offsets[scene_number]), int(layout.offsets[scene_number + 1]))
        values, outcome = measure_tracks(
            track, layout.truth[scene_number], layout.person["vorwaerts"][span], layout.person["links"][span],
            layout.person["tempo_beobachtet_mps"][span], layout.pairs[scene_number], layout.eps, contact_m,
            pass_margin_m, dt)
        for name, value in values.items():
            parts[name].append(value)
        outcomes.append(outcome)
        for slot, plot in enumerate(layout.plots):
            if plot["szene"] == scene_number:
                plot_tracks[slot] = track[:, list(plot["lokal"])].astype(np.float32)
    if len(layout.rows) != len(outcomes):
        raise ValueError(f"{len(outcomes)} Szenen gemessen, erwartet {len(layout.rows)}")
    result = {f"werte_{name}": np.concatenate(value, axis=1) for name, value in parts.items()}
    result["ausgang"] = np.concatenate(outcomes, axis=1)
    if plot_tracks:
        result["bilder"] = np.stack([plot_tracks[slot] for slot in range(len(layout.plots))])
    return result


def cached_measurement(target: Path, stamp: dict, compute, fallback: Path | None = None) -> dict[str, np.ndarray]:
    """Gespeicherte Messung wiederverwenden (gleicher Stempel) oder neu rechnen und speichern.

    ``fallback``: anderer ``quellen``-Ordner; eine Messung dort wird nur bei gleichem Stempel übernommen.
    """
    other = fallback / target.name if fallback is not None else None
    if other is not None and not target.exists() and other.is_file():
        marker = other.with_name(other.name + ".stempel.json")
        if marker.is_file() and json.loads(marker.read_text(encoding="utf-8")) == stamp:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(other, target)
            shutil.copy2(marker, target.with_name(target.name + ".stempel.json"))
    if reuse(target, stamp):
        with np.load(target) as stored:
            return {key: stored[key] for key in stored.files}
    result = compute()
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **result)
    write_stamp(target, stamp)
    return result


# Läufe, Checkpoints und Einstellungen ----------------------------------------------------------

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def find_runs(roots: list[Path], variants: list[str]) -> dict[str, Path]:
    """Laufordner ``teacher_<V>/<Ordner>`` je Variante; jede Variante in genau einem der Wurzelordner."""
    found: dict[str, Path] = {}
    for root in roots:
        for name in variants:
            folders = sorted(path for path in (root / f"teacher_{name}").glob("*") if (path / "models").is_dir())
            if len(folders) > 1:
                raise SystemExit(f"Mehrere Laufordner für {name}: {[str(path) for path in folders]}")
            if folders:
                if name in found:
                    raise SystemExit(f"{name} liegt in mehreren Wurzelordnern: {found[name]} und {folders[0]}")
                found[name] = folders[0]
    missing = [name for name in variants if name not in found]
    if missing:
        raise SystemExit(f"Keine Läufe für {missing} unter {[str(root) for root in roots]}")
    return found


def reference_pairs(reference: str | None, sources: list[dict[str, Any]]) -> dict[str, str]:
    """{Quelle: Bezug}. ``F3:checkpoint_last`` gilt für alle anderen Quellen; ``F3`` paart je Checkpoint
    (F4:checkpoint_last mit F3:checkpoint_last, F4:checkpoint_best_avg mit F3:checkpoint_best_avg)."""
    if reference is None:
        return {}
    names = [source["name"] for source in sources]
    if ":" in reference:
        if reference not in names:
            raise SystemExit(f"Bezug {reference} ist keine Quelle: {names}")
        return {name: reference for name in names if name != reference}
    pairs = {source["name"]: f"{reference}:{source['checkpoint']}" for source in sources
             if source["variante"] != reference and f"{reference}:{source['checkpoint']}" in names}
    if not pairs:
        raise SystemExit(f"Bezug {reference}: keine andere Quelle mit einem Checkpoint, den auch {reference} hat")
    return pairs


def describe_source(variant: str, run_dir: Path, checkpoint: str) -> dict[str, Any]:
    path = run_dir / "models" / f"{checkpoint}.pt"
    if not path.is_file():
        raise SystemExit(f"Checkpoint fehlt: {path}")
    entry = validation_entry(run_dir, checkpoint)
    step = torch.load(path, map_location="cpu", weights_only=False).get("step")
    epoch = entry.get("epoch")
    key = f"{variant}:{checkpoint}"
    return {"name": key, "slug": f"{variant}_{checkpoint}", "variante": variant, "checkpoint": checkpoint,
            "regel": CHECKPOINT_RULES[checkpoint] or "letzte Epoche", "epoche": epoch, "schritt": step,
            "pfad": shown_path(path), "sha256": sha256(path), "run_dir": run_dir,
            "label": f"{variant} Ep. {epoch:.0f}" if epoch is not None else key,
            "validierung": {name: entry.get(name) for name in ("JADE_avg", "JADE_min", "ADE_avg", "FDE_avg",
                                                                 "contact_share_model", "contact_share_real")}}


def run_manifest(run_dir: Path) -> dict[str, Any]:
    """Was einen Lauf festlegt: Daten, Start, Gewichte, Plan, Seed, Code (aus ``objective_run.json``)."""
    info = json.loads((run_dir / "objective_run.json").read_text(encoding="utf-8"))
    arguments, flags = info.get("fm_juelich_arguments", []), {}
    position = 0
    while position < len(arguments):
        flag = arguments[position]
        has_value = position + 1 < len(arguments) and not arguments[position + 1].startswith("--")
        if flag not in ("--cfg", "--data_dir", "--exp"):
            flags[flag] = arguments[position + 1] if has_value else True
        position += 2 if has_value else 1
    init = info.get("init_checkpoint") or {}
    return {
        "variante": info["variant"], "ziel": info["objective"], "verlustgewichte": info["loss_weights"],
        "epochen": info["epochs"], "lernrate": info["lr"], "seed": info["seed"], "batchgroesse": info["batch_size"],
        "daten_sha256": info["data"]["sha256"], "kalibrierung_sha256": info["calibration"]["sha256"],
        "start_sha256": init.get("sha256"), "start_schritt": init.get("step"),
        "git": info.get("git", {}).get("commit"), "fertig": info.get("finished"), "fm_juelich": flags,
    }


def flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if not isinstance(value, dict):
        return {prefix.rstrip("."): value}
    out: dict[str, Any] = {}
    for key, inner in value.items():
        out.update(flatten(inner, f"{prefix}{key}."))
    return out


def settings_diff(reference_dir: Path, other_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Unterschiede in Laufprotokoll und vollständiger Konfiguration (ohne Pfade und Namen)."""
    result = {}
    manifests = flatten(run_manifest(reference_dir)), flatten(run_manifest(other_dir))
    result["laufprotokoll"] = [{"schluessel": key, "bezug": manifests[0].get(key), "quelle": manifests[1].get(key)}
                               for key in sorted(set(manifests[0]) | set(manifests[1]))
                               if manifests[0].get(key) != manifests[1].get(key)]
    configs = []
    for folder in (reference_dir, other_dir):
        files = sorted(folder.glob("*_updated.yml"))
        configs.append(flatten(yaml.safe_load(files[0].read_text(encoding="utf-8"))) if files else {})
    result["konfiguration"] = [{"schluessel": key, "bezug": configs[0].get(key), "quelle": configs[1].get(key)}
                               for key in sorted(set(configs[0]) | set(configs[1]))
                               if key not in CONFIG_IGNORED and configs[0].get(key) != configs[1].get(key)]
    return result


# Trainingsterme aus TensorBoard (ohne das Paket tensorboard) ---------------------------------

def _varint(data: bytes, position: int) -> tuple[int, int]:
    result = shift = 0
    while True:
        byte = data[position]
        position += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, position
        shift += 7


def _fields(data: bytes) -> Iterator[tuple[int, int, Any]]:
    position = 0
    while position < len(data):
        key, position = _varint(data, position)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, position = _varint(data, position)
        elif wire == 1:
            value, position = data[position:position + 8], position + 8
        elif wire == 2:
            length, position = _varint(data, position)
            value, position = data[position:position + length], position + length
        elif wire == 5:
            value, position = data[position:position + 4], position + 4
        else:
            raise ValueError(f"Unbekannter Protobuf-Typ {wire}")
        yield number, wire, value


def read_scalars(path: Path) -> dict[str, list[tuple[int, float]]]:
    """Skalare ``{tag: [(Schritt, Wert)]}`` einer Ereignisdatei (TFRecord mit Event-Protobuf)."""
    data = path.read_bytes()
    scalars: dict[str, list[tuple[int, float]]] = defaultdict(list)
    position = 0
    while position + 12 <= len(data):
        (length,) = struct.unpack_from("<Q", data, position)
        record = data[position + 12:position + 12 + length]
        position += 12 + length + 4
        step, summary = 0, None
        for number, wire, value in _fields(record):
            if number == 2 and wire == 0:
                step = value
            elif number == 5 and wire == 2:
                summary = value
        if summary is None:
            continue
        for number, wire, value in _fields(summary):
            if number != 1 or wire != 2:
                continue
            tag = scalar = None
            for inner, inner_wire, inner_value in _fields(value):
                if inner == 1 and inner_wire == 2:
                    tag = inner_value.decode("utf-8", "replace")
                elif inner == 2 and inner_wire == 5:
                    scalar = struct.unpack("<f", inner_value)[0]
            if tag is not None and scalar is not None:
                scalars[tag].append((int(step), float(scalar)))
    return dict(scalars)


def training_terms(run_dir: Path) -> list[dict[str, float]] | None:
    """Je Epoche: Regression, ungewichtete Zielterme und ihr gewichteter Anteil an der Regression.

    Der Anteil ist Gewicht × Term / loss_reg der Trainingsschritte dieser Epoche; die 10 bzw. 30 %
    der Kalibrierung galten nur am Start (alter Teacher).
    """
    files = sorted((run_dir / "tb").glob("events.out.tfevents.*"))
    history_file = run_dir / "objective_validation.json"
    if not files or not history_file.is_file():
        return None
    scalars: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for file in files:
        for tag, values in read_scalars(file).items():
            scalars[tag].extend(values)
    history = json.loads(history_file.read_text(encoding="utf-8"))
    if "train/loss_reg" not in scalars or not history:
        return None
    per_epoch = history[0]["step"] / history[0]["epoch"]
    weights = run_manifest(run_dir)["ziel"]
    epochs = int(round(max(entry["epoch"] for entry in history)))
    rows = []
    for epoch in range(1, epochs + 1):
        low, high = (epoch - 1) * per_epoch, epoch * per_epoch

        def mean(tag: str) -> float | None:
            values = [value for step, value in scalars.get(tag, []) if low < step <= high]
            return float(np.mean(values)) if values else None

        regression = mean("train/loss_reg")
        row: dict[str, float] = {"epoche": epoch, "loss_reg": regression}
        for name in ("collision", "energy", "kinematic"):
            raw = mean(f"train/objective_{name}")
            if raw is not None and regression:
                row[f"{name}_roh"] = raw
                row[f"{name}_anteil"] = weights[f"{name}_weight"] * raw / regression
        rows.append(row)
    return rows


# Zusammenfassen ------------------------------------------------------------------------------

@dataclass
class Bootstrap:
    """Ziehungen über ganze Aufnahmen; ``counts`` [B,R]: wie oft Aufnahme r in Ziehung b vorkommt."""

    counts: np.ndarray

    @classmethod
    def create(cls, recordings: int, draws: int, seed: int) -> "Bootstrap":
        picks = np.random.default_rng(seed).integers(0, recordings, size=(draws, recordings))
        return cls(np.stack([np.bincount(row, minlength=recordings) for row in picks]).astype(np.float64))

    @property
    def recordings(self) -> int:
        return self.counts.shape[1]


def histogram_median(histogram: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Median je Zeile aus Häufigkeiten [B,bins], innerhalb des Behälters linear wie bei gleich verteilten Werten."""
    cumulative = np.cumsum(histogram, axis=-1)
    half = cumulative[:, -1] / 2
    position = np.minimum((cumulative < half[:, None]).sum(-1), histogram.shape[1] - 1)
    inside = np.take_along_axis(histogram, position[:, None], axis=1)[:, 0]
    before = np.take_along_axis(cumulative, position[:, None], axis=1)[:, 0] - inside
    fraction = np.where(inside > 0, (half - before) / np.maximum(inside, 1e-12), 0.5).clip(0.0, 1.0)
    median = edges[position] + fraction * (edges[position + 1] - edges[position])
    return np.where(cumulative[:, -1] > 0, median, np.nan)


def statistic(kind: str, values: np.ndarray, recording: np.ndarray, boot: Bootstrap,
              edges: np.ndarray | None) -> tuple[float, np.ndarray, np.ndarray, int]:
    """Schätzung, Bootstrap-Ziehungen [B], Wert je Aufnahme [R] und Zahl definierter Werte."""
    usable = np.isfinite(values)
    value, group = values[usable].astype(np.float64), recording[usable].astype(int)
    count = boot.recordings
    empty = (math.nan, np.full(len(boot.counts), np.nan), np.full(count, np.nan), 0)
    if not len(value):
        return empty
    if kind == "median":
        bins = len(edges) - 1
        index = np.clip(np.searchsorted(edges, value, side="right") - 1, 0, bins - 1)
        histogram = np.bincount(group * bins + index, minlength=count * bins).reshape(count, bins).astype(float)
        draws = histogram_median(boot.counts @ histogram, edges)
        per = np.array([np.median(value[group == r]) if (group == r).any() else np.nan for r in range(count)])
        return float(np.median(value)), draws, per, int(len(value))
    sums = np.bincount(group, weights=value, minlength=count)
    sizes = np.bincount(group, minlength=count).astype(float)
    totals = boot.counts @ sizes
    draws = np.where(totals > 0, (boot.counts @ sums) / np.maximum(totals, 1.0), np.nan)
    per = np.where(sizes > 0, sums / np.maximum(sizes, 1.0), np.nan)
    return float(value.mean()), draws, per, int(len(value))


def interval(draws: np.ndarray, recordings: int) -> list[float] | None:
    draws = draws[np.isfinite(draws)]
    if recordings < MIN_RECORDINGS or not len(draws):
        return None
    return np.quantile(draws, [0.025, 0.975]).tolist()


def person_groups(layout: Layout) -> tuple[dict[str, np.ndarray], dict[str, list[float]]]:
    """Gruppen über Personen der Kohorte, nur aus echten Daten; Schichtgrenzen = Terzile der gehenden."""
    person = layout.person
    total = len(person["aufnahme"])
    walking = np.isfinite(person["vorwaerts"][:, 0])
    in_kind = {kind: np.zeros(total, dtype=bool) for kind in KINDS}
    for number, kind in enumerate(KINDS):
        chosen = layout.pair["art"] == number
        in_kind[kind][layout.pair["a"][chosen]] = True
        in_kind[kind][layout.pair["b"][chosen]] = True
    near = person["naechster_m"]
    speed = person["tempo_beobachtet_mps"]
    near_edges = np.quantile(near[walking & np.isfinite(near)], [1 / 3, 2 / 3])
    speed_edges = np.quantile(speed[walking], [1 / 3, 2 / 3])
    groups = {
        "alle": np.ones(total, dtype=bool), "gehend": walking, "ohne_richtung": ~walking,
        "frei": walking & (person["konflikte"] == 0),
        "begegnung_kreuzend": in_kind["kreuzend"], "begegnung_entgegen": in_kind["entgegen"],
        "dichte_eng": walking & (near < near_edges[0]),
        "dichte_mittel": walking & (near >= near_edges[0]) & (near < near_edges[1]),
        "dichte_weit": walking & (near >= near_edges[1]),
        "tempo_langsam": walking & (speed < speed_edges[0]),
        "tempo_mittel": walking & (speed >= speed_edges[0]) & (speed < speed_edges[1]),
        "tempo_schnell": walking & (speed >= speed_edges[1]),
    }
    return groups, {"naechster_m": near_edges.tolist(), "tempo_mps": speed_edges.tolist()}


def summarize(data: dict[str, dict[str, np.ndarray]], layout: Layout, boot: Bootstrap,
              pairing: dict[str, str]) -> dict[str, Any]:
    """Alle Kennzahlen je Gruppe und Quelle; ``pairing`` {Quelle: Bezug} für die gepaarten Differenzen."""
    groups, edges_info = person_groups(layout)
    recording = layout.person["aufnahme"]
    edges = {}
    for name, (kind, _, _) in METRICS.items():
        if kind == "median":
            pooled = np.concatenate([source[f"werte_{name}"].ravel() for source in data.values()])
            pooled = pooled[np.isfinite(pooled)]
            low, high = np.quantile(pooled, [0.001, 0.999]) if len(pooled) else (0.0, 1.0)
            edges[name] = np.linspace(low, max(high, low + 1e-6), HIST_BINS + 1)
    alone = layout.alone
    reactions = {}  # (Quelle, Kennzahl): (A mit B [K,P], A ohne B [K,P])
    if len(alone.get("a", [])):
        for source, values in data.items():
            for name in REACTION:
                if f"allein_{name}" in values:
                    reactions[(source, name)] = (values[f"werte_{name}"][:, alone["a"]], values[f"allein_{name}"])
        for name in REACTION:
            pooled = [(with_b - without).ravel() for (_, key), (with_b, without) in reactions.items() if key == name]
            pooled = np.concatenate(pooled) if pooled else np.zeros(0)
            pooled = pooled[np.isfinite(pooled)]
            if METRICS[name][0] == "median" and len(pooled):
                low, high = np.quantile(pooled, [0.001, 0.999])
                edges[f"d_{name}"] = np.linspace(low, max(high, low + 1e-6), HIST_BINS + 1)
    rows, diffs, cache = [], [], {}

    def record(group: str, name: str, kind: str, source: str, values: np.ndarray, owner: np.ndarray,
               size: int, edge: str | None = None) -> None:
        estimate, draws, per, defined = statistic(kind, values.ravel(), np.broadcast_to(owner, values.shape).ravel(),
                                                  boot, edges.get(edge or name))
        cache[(group, name, source)] = (estimate, draws, per)
        rows.append({"gruppe": group, "kennzahl": name, "quelle": source, "schaetzung": estimate,
                     "bereich": interval(draws, boot.recordings), "einheiten": size, "definiert_anteil": defined / max(values.size, 1),
                     "je_aufnahme": [None if not np.isfinite(v) else float(v) for v in per]})

    for group, mask in groups.items():
        for name, (kind, _, _) in METRICS.items():
            for source, values in data.items():
                record(group, name, kind, source, values[f"werte_{name}"][:, mask], recording[mask], int(mask.sum()))
    for number, kind_name in enumerate(KINDS):
        chosen = layout.pair["art"] == number
        for code, outcome in enumerate(OUTCOMES):
            for source, values in data.items():
                hits = (values["ausgang"][:, chosen] == code).astype(np.float64)
                record(f"paare_{kind_name}", outcome, "share", source, hits, layout.pair["aufnahme"][chosen],
                       int(chosen.sum()))
    if len(alone.get("a", [])):
        owner, size = alone["aufnahme"], len(alone["a"])
        for source, values in data.items():
            for name in REACTION:
                kind = METRICS[name][0]
                record("a_mit_b", name, kind, source, values[f"werte_{name}"][:, alone["a"]], owner, size)
                if (source, name) in reactions:
                    with_b, without = reactions[(source, name)]
                    record("a_ohne_b", name, kind, source, without, owner, size)
                    record("reaktion_auf_b", name, kind, source, with_b - without, owner, size, edge=f"d_{name}")
    keys = sorted({(group, name) for group, name, _ in cache})
    for source, reference in pairing.items():
        for group, name in keys:
            if (group, name, reference) not in cache or (group, name, source) not in cache:
                continue
            base_estimate, base_draws, base_per = cache[(group, name, reference)]
            estimate, draws, per = cache[(group, name, source)]
            difference = per - base_per
            usable = np.isfinite(difference)
            sign = np.sign(estimate - base_estimate)
            entry = {"gruppe": group, "kennzahl": name, "quelle": source, "bezug": reference,
                     "differenz": estimate - base_estimate,
                     "bereich": interval(draws - base_draws, boot.recordings),
                     "aufnahmen_gleiche_richtung": int((np.sign(difference[usable]) == sign).sum()),
                     "aufnahmen": int(usable.sum())}
            truth = cache.get((group, name, TRUTH))
            if truth is not None and TRUTH not in (source, reference):
                # Näher an echt: |Quelle − echt| − |Bezug − echt|; negativ = Quelle liegt näher an den echten Bahnen.
                real_estimate, real_draws, real_per = truth
                gap_per = np.abs(per - real_per) - np.abs(base_per - real_per)
                gap_usable = np.isfinite(gap_per)
                entry["naeher_an_echt"] = {
                    "differenz": abs(estimate - real_estimate) - abs(base_estimate - real_estimate),
                    "bereich": interval(np.abs(draws - real_draws) - np.abs(base_draws - real_draws), boot.recordings),
                    "aufnahmen_naeher": int((gap_per[gap_usable] < 0).sum()), "aufnahmen": int(gap_usable.sum())}
            diffs.append(entry)
    counts = {name: int(mask.sum()) for name, mask in groups.items()}
    counts["gegenprobe_paare"] = int(len(alone.get("a", []))) if reactions else 0
    return {"zeilen": rows, "differenzen": diffs, "gruppen": counts, "schichtgrenzen": edges_info}


# Bilder --------------------------------------------------------------------------------------

def plot_encounters(folder: Path, layout: Layout, data: dict[str, dict[str, np.ndarray]], labels: dict[str, str],
                    plot_sources: list[str], dt: float, title: str = "Kreuzende Begegnung") -> list[str]:
    """Je Begegnung ein Bild: Zeilen = Modelle, Spalten = Pfad, seitliche Lage und Tempo über der Zeit.

    In jeder Zeile steht die echte Bahn (schwarz) und ``PLOT_SAMPLES`` vollständige gemeinsame Zukünfte
    des Modells (gleiche Farbe = dieselbe Zukunft für A und B), gleichmäßig über die seitliche
    Endlage von A verteilt. Kein Mittelwert über Zukünfte.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder.mkdir(parents=True, exist_ok=True)
    colors = ("#2a78d6", "#eb6834", "#2a9d8f", "#b5838d", "#e9c46a")
    written = []
    for slot, plot in enumerate(layout.plots):
        real = data[TRUTH]["bilder"][slot][0]  # [2,T+1,2]
        span = int(layout.offsets[plot["szene"]])
        persons = [span + plot["lokal"][0], span + plot["lokal"][1]]
        normal = layout.person["links"][persons]
        steps = real.shape[1]
        times = np.arange(steps) * dt
        middle = (np.arange(steps - 1) + 0.5) * dt
        figure, axes = plt.subplots(len(plot_sources), 3, figsize=(14, 3.8 * len(plot_sources)), squeeze=False)
        for row, source in enumerate(plot_sources):
            tracks = data[source]["bilder"][slot]  # [K,2,T+1,2]
            outcome = data[source]["ausgang"][:, plot["paar"]]
            end_side = (tracks[:, 0, -1] - tracks[:, 0, 0]) @ normal[0]
            order = np.argsort(end_side)
            chosen = list(dict.fromkeys(order[np.linspace(0, len(order) - 1, PLOT_SAMPLES).round().astype(int)]))
            path_axis, side_axis, speed_axis = axes[row]
            if len(plot["umgebung"]):
                path_axis.scatter(plot["umgebung"][:, 0], plot["umgebung"][:, 1], s=5, color="#c3c2b7", zorder=1)
            for person, style in ((0, "-"), (1, "--")):
                path_axis.plot(*plot["vergangenheit"][person].T, color="#898781", lw=1.6, ls=style)
                path_axis.plot(*real[person].T, color="black", lw=2.4, ls=style)
                side_axis.plot(times, (real[person] - real[person, 0]) @ normal[person], color="black", lw=2.4, ls=style)
                speed_axis.plot(middle, np.linalg.norm(np.diff(real[person], axis=0), axis=-1) / dt, color="black",
                                lw=2.4, ls=style)
                for color, k in zip(colors, chosen):
                    track = tracks[k, person]
                    label = f"Zukunft {k}: {OUTCOMES[outcome[k]]}" if person == 0 else None
                    path_axis.plot(*track.T, color=color, lw=1.2, ls=style, label=label)
                    side_axis.plot(times, (track - track[0]) @ normal[person], color=color, lw=1.2, ls=style)
                    speed_axis.plot(middle, np.linalg.norm(np.diff(track, axis=0), axis=-1) / dt, color=color,
                                    lw=1.2, ls=style)
            places = list(data[source].get("allein_bilder_platz", []))
            if slot in places:  # Gegenprobe: dieselben Zukünfte von A, wenn B ausgeblendet ist (strichpunktiert)
                alone = data[source]["allein_bilder"][places.index(slot)]  # [K,T+1,2]
                for number, (color, k) in enumerate(zip(colors, chosen)):
                    track = alone[k]
                    path_axis.plot(*track.T, color=color, lw=1.0, ls="-.", alpha=0.8,
                                   label="A ohne B (strichpunktiert)" if number == 0 else None)
                    side_axis.plot(times, (track - track[0]) @ normal[0], color=color, lw=1.0, ls="-.", alpha=0.8)
                    speed_axis.plot(middle, np.linalg.norm(np.diff(track, axis=0), axis=-1) / dt, color=color,
                                    lw=1.0, ls="-.", alpha=0.8)
            side_axis.fill_between(times, -layout.eps, layout.eps, color="#e1e0d9", zorder=0)
            speed_axis.axhline(STANDING_SPEED_MPS, color="#898781", lw=0.8, ls=":")
            path_axis.set_aspect("equal", adjustable="datalim")
            path_axis.set_title(f"{labels[source]}: Pfad (A durchgezogen, B gestrichelt)", fontsize=9)
            side_axis.set_title("seitliche Lage zur beobachteten Richtung [m]; grau = Ausweichgrenze", fontsize=9)
            speed_axis.set_title("Tempo [m/s]; gepunktet = Stillstandsgrenze 0,1 m/s", fontsize=9)
            side_axis.set_xlabel("Zeit [s]")
            speed_axis.set_xlabel("Zeit [s]")
            path_axis.legend(fontsize=7, loc="best")
        figure.suptitle(f"{title} {slot + 1}: {plot['aufnahme']}, Szene {plot['index']}, "
                        f"TTC {plot['ttc_s']:.1f} s; schwarz = echte Bahn, grau = beobachtete Vergangenheit",
                        fontsize=10)
        figure.tight_layout()
        target = folder / f"begegnung_{slot + 1}.png"
        figure.savefig(target, dpi=120)
        plt.close(figure)
        written.append(target.name)
    return written


# Bericht -------------------------------------------------------------------------------------

def _number(value: float | None, digits: int = 2) -> str:
    return "–" if value is None or not np.isfinite(value) else f"{value:.{digits}f}"


def _cell(row: dict[str, Any] | None, digits: int = 2, percent: bool = False) -> str:
    if row is None or row["schaetzung"] is None or not np.isfinite(row["schaetzung"]):
        return "–"
    scale, suffix = (100, " %") if percent else (1, "")
    text = f"{row['schaetzung'] * scale:.{digits}f}{suffix}"
    if row["bereich"]:
        low, high = (value * scale for value in row["bereich"])
        text += f" ({low:.{digits}f}–{high:.{digits}f})"
    return text


def _difference(row: dict[str, Any] | None, digits: int = 2, percent: bool = False) -> str:
    if row is None or not np.isfinite(row["differenz"]):
        return "–"
    scale = 100 if percent else 1
    text = f"{row['differenz'] * scale:+.{digits}f}"
    if row["bereich"]:
        low, high = (value * scale for value in row["bereich"])
        text += f" ({low:+.{digits}f} bis {high:+.{digits}f})"
    return text + f", {row['aufnahmen_gleiche_richtung']}/{row['aufnahmen']}"


PERSON_COLUMNS = (("netto_m", 2, False), ("weg_m", 2, False), ("tempo_rel", 2, False), ("stillstand_s", 2, False),
                  ("endstillstand", 1, True), ("seitlich_max_m", 3, False), ("bogen_m", 3, False),
                  ("rest_cm", 2, False), ("kontakt", 1, True), ("ade_m", 3, False))
ENCOUNTER_COLUMNS = (("netto_m", 2, False), ("stillstand_s", 2, False), ("seitlich_max_m", 3, False),
                     ("bogen_m", 3, False), ("weicht_aus", 1, True), ("ausweichbeginn_s", 1, False),
                     ("kontakt", 1, True))
DIFFERENCE_KEYS = (("gehend", "netto_m", 3, False), ("gehend", "stillstand_s", 3, False),
                   ("gehend", "endstillstand", 1, True), ("gehend", "bogen_m", 3, False),
                   ("gehend", "rest_cm", 2, False), ("gehend", "kontakt", 2, True), ("gehend", "ade_m", 3, False),
                   ("begegnung_kreuzend", "netto_m", 3, False), ("begegnung_kreuzend", "bogen_m", 3, False),
                   ("begegnung_kreuzend", "weicht_aus", 1, True),
                   ("paare_kreuzend", "abgeschlossen", 1, True), ("paare_kreuzend", "offen", 1, True),
                   ("paare_kreuzend", "kontakt", 1, True), ("paare_entgegen", "abgeschlossen", 1, True),
                   ("reaktion_auf_b", "bogen_m", 3, False), ("reaktion_auf_b", "seitlich_max_m", 3, False),
                   ("reaktion_auf_b", "netto_m", 3, False), ("reaktion_auf_b", "stillstand_s", 3, False))
# Vorab festgelegt in PILOT_F4.md, bevor es ein F4-Ergebnis gab: Hauptendpunkte (näher an echt), Nebenendpunkte,
# Wackelprüfung über die Gegenprobe (Reaktion auf B, ohne echtes Gegenstück) und Leitplanken (nicht schlechter).
PILOT_ROWS = (("E1 seitlicher Bogen (kreuzende Begegnung)", "begegnung_kreuzend", "bogen_m", 3, False),
              ("E2 Passage abgeschlossen (kreuzende Paare)", "paare_kreuzend", "abgeschlossen", 1, True),
              ("E3 Nettofortschritt (kreuzende Begegnung)", "begegnung_kreuzend", "netto_m", 3, False),
              ("N1 Tempo relativ (gehend)", "gehend", "tempo_rel", 3, False),
              ("N2 Stillstandsdauer (gehend)", "gehend", "stillstand_s", 3, False),
              ("W1 Reaktion auf B: Bogen", "reaktion_auf_b", "bogen_m", 3, False),
              ("W2 Reaktion auf B: Nettofortschritt", "reaktion_auf_b", "netto_m", 3, False),
              ("L1 Kontakt (gehend)", "gehend", "kontakt", 2, True),
              ("L2 Kontakt (kreuzende Paare)", "paare_kreuzend", "kontakt", 2, True),
              ("L3 ADE (gehend, Mittel über Zukünfte)", "gehend", "ade_m", 3, False),
              ("nur berichtet: Rest nach Parabel", "gehend", "rest_cm", 2, False),
              ("nur berichtet: Beschleunigung RMS", "gehend", "a_rms", 3, False))


def _gap(row: dict[str, Any] | None, digits: int = 2, percent: bool = False) -> str:
    gap = (row or {}).get("naeher_an_echt")
    if not gap or not np.isfinite(gap["differenz"]):
        return "–"
    scale = 100 if percent else 1
    text = f"{gap['differenz'] * scale:+.{digits}f}"
    if gap["bereich"]:
        low, high = (value * scale for value in gap["bereich"])
        text += f" ({low:+.{digits}f} bis {high:+.{digits}f})"
    return text + f", näher in {gap['aufnahmen_naeher']}/{gap['aufnahmen']}"


def write_report(path: Path, result: dict[str, Any], labels: dict[str, str]) -> None:
    summary = result["zusammenfassung"]
    lookup = {(row["gruppe"], row["kennzahl"], row["quelle"]): row for row in summary["zeilen"]}
    differences = {(row["gruppe"], row["kennzahl"], row["quelle"]): row for row in summary["differenzen"]}
    sources = [TRUTH] + [source["name"] for source in result["quellen"]]
    meta = result["einstellungen"]
    lines = [
        "# Verhalten auf echten Kreuzungsszenen (cross90, val)", "",
        f"Erstellt {result['erstellt']}. {meta['szenen']} Szenen (jede {meta['schrittweite']}.) aus "
        f"{len(result['aufnahmen'])} Aufnahmen, {summary['gruppen']['alle']} Personen der Kohorte, davon "
        f"{summary['gruppen']['gehend']} mit erkennbarer Laufrichtung. Seed je Szene 42 + Index. "
        f"Kontaktgrenze {meta['kontakt_m']:.3f} m (unverändert, 1-%-Quantil nächster Nachbar im Trainingssplit).",
        f"Klammern: 95-%-Bereich per Bootstrap über die {len(result['aufnahmen'])} Aufnahmen "
        f"({meta['bootstrap']} Ziehungen). Die 20 Zukünfte einer Szene sind keine unabhängigen Versuche.", "",
        "## Quellen", "",
        "| Quelle | Checkpoint | Regel | Epoche | Schritt | JADE_avg (Training, ganzes val) | Kontakt (Training) | SHA-256 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for source in result["quellen"]:
        validation = source["validierung"]
        lines.append(f"| {labels[source['name']]} | `{source['checkpoint']}` | {source['regel']} | "
                     f"{_number(source['epoche'], 0)} | {source['schritt']} | {_number(validation.get('JADE_avg'), 3)} | "
                     f"{_number(100 * validation['contact_share_model'] if validation.get('contact_share_model') is not None else None, 1)} % | "
                     f"`{source['sha256'][:12]}` |")
    if result.get("einstellungen_diff"):
        lines += ["", "## Einstellungen gegenüber dem Bezug (Laufprotokoll und volle Konfiguration, ohne Pfade)", ""]
        for name, diff in result["einstellungen_diff"].items():
            entries = [f"`{entry['schluessel']}`: {entry['bezug']!r} → {entry['quelle']!r}"
                       for part in ("laufprotokoll", "konfiguration") for entry in diff[part]]
            lines.append(f"- {name}: " + ("; ".join(entries) if entries else "keine Unterschiede"))
    header = "| Quelle | " + " | ".join(name for name, _, _ in PERSON_COLUMNS) + " |"
    lines += ["", "## Gehende Personen (Laufrichtung aus der Vergangenheit erkennbar)", "", header,
              "|" + "---|" * (len(PERSON_COLUMNS) + 1)]
    for source in sources:
        cells = [_cell(lookup.get(("gehend", name, source)), digits, percent) for name, digits, percent in PERSON_COLUMNS]
        if source == TRUTH:
            cells[-1] = "–"
        lines.append(f"| {labels[source]} | " + " | ".join(cells) + " |")
    lines += ["", "## Begegnungen", "",
              "Konfliktpaare aus der echten Vergangenheit: beide gehen, bei geradem Weitergehen kämen sie sich "
              f"innerhalb von 4,8 s auf höchstens {CLOSEST_M} m nahe. Ausgang je Zukunft: Kontakt (unter der "
              f"Kontaktgrenze), abgeschlossen (Abstand danach um mehr als {meta['passage_m']:.3f} m gewachsen), "
              "sonst am Horizont offen.", "",
              "| Quelle | Art | Paare | abgeschlossen | offen | Kontakt |", "|---|---|---|---|---|---|"]
    for kind in KINDS[:2]:
        for source in sources:
            cells = [_cell(lookup.get((f"paare_{kind}", outcome, source)), 1, True) for outcome in
                     ("abgeschlossen", "offen", "kontakt")]
            row = lookup.get((f"paare_{kind}", "kontakt", source))
            size = row["einheiten"] if row else 0
            lines.append(f"| {labels[source]} | {kind} | {size} | " + " | ".join(cells) + " |")
    header = "| Quelle | " + " | ".join(name for name, _, _ in ENCOUNTER_COLUMNS) + " |"
    lines += ["", f"Personen in kreuzenden Begegnungen ({summary['gruppen']['begegnung_kreuzend']}); "
              f"Ausweichgrenze aus {meta['ausweichgrenze_aus']}:", "", header, "|" + "---|" * (len(ENCOUNTER_COLUMNS) + 1)]
    for source in sources:
        cells = [_cell(lookup.get(("begegnung_kreuzend", name, source)), digits, percent)
                 for name, digits, percent in ENCOUNTER_COLUMNS]
        lines.append(f"| {labels[source]} | " + " | ".join(cells) + " |")
    pairing = result["bezug"]
    if pairing:
        lines += ["", "## Gepaarte Unterschiede (gleiche Szenen, Personen und Seeds)", "",
                  "Differenz Quelle minus Bezug (95-%-Bereich), dahinter: in wie vielen Aufnahmen dieselbe Richtung. "
                  "Anteile in Prozentpunkten.", "",
                  "| Gruppe | Kennzahl | " + " | ".join(f"{labels[s]} − {labels[r]}" for s, r in pairing.items()) + " |",
                  "|---|---|" + "---|" * len(pairing)]
        for group, name, digits, percent in DIFFERENCE_KEYS:
            cells = [_difference(differences.get((group, name, s)), digits, percent) for s in pairing]
            lines.append(f"| {group} | {name} | " + " | ".join(cells) + " |")
        lines += ["", "## Pilottabelle (Endpunkte wie in PILOT_F4.md)", "",
                  "Je Paar: Werte (95-%-Bereich), Differenz Quelle − Bezug mit Aufnahmen gleicher Richtung, und "
                  "„näher an echt“ = |Quelle − echt| − |Bezug − echt| (negativ = Quelle näher an den echten Bahnen) "
                  "mit Aufnahmen, in denen die Quelle näher liegt. Reaktion auf B hat kein echtes Gegenstück.", ""]
        for source, reference in pairing.items():
            lines += [f"### {labels[source]} gegen {labels[reference]}", "",
                      f"| Endpunkt | echt | {labels[reference]} | {labels[source]} | Differenz | näher an echt |",
                      "|---|---|---|---|---|---|"]
            for title, group, name, digits, percent in PILOT_ROWS:
                cells = [_cell(lookup.get((group, name, who)), digits, percent) for who in (TRUTH, reference, source)]
                row = differences.get((group, name, source))
                lines.append(f"| {title} | " + " | ".join(cells) + f" | {_difference(row, digits, percent)} | "
                             f"{_gap(row, digits, percent)} |")
            lines.append("")
    alone_count = summary["gruppen"].get("gegenprobe_paare", 0)
    if alone_count:
        lines += ["", "## Gegenprobe: dieselbe Szene ohne B (nur Modelle)", "",
                  f"{alone_count} kreuzende Paare, je Szene eines (TTC am nächsten an 2 s). B ist im Modell "
                  "ausgeblendet, A behält seine Zufallszahlen. Reaktion = A mit B − A ohne B, je Zukunft gepaart. "
                  "Mehr Bogen nur mit B ist Ausweichen; gleich viel Bogen mit und ohne B ist allgemeines Schwanken.", "",
                  "| Quelle | Kennzahl | A mit B | A ohne B | Reaktion auf B |", "|---|---|---|---|---|"]
        for source in sources[1:]:
            for name in REACTION:
                digits = 2 if name == "stillstand_s" else 3
                cells = [_cell(lookup.get((group, name, source)), digits)
                         for group in ("a_mit_b", "a_ohne_b", "reaktion_auf_b")]
                lines.append(f"| {labels[source]} | {name} | " + " | ".join(cells) + " |")
        lines.append(f"| {labels[TRUTH]} | bogen_m | {_cell(lookup.get(('a_mit_b', 'bogen_m', TRUTH)), 3)} | – | – |")
    lines += ["", "## Schichten der gehenden Personen", "",
              f"Dichte: Abstand zum nächsten Nachbarn am Anker, Terzile {summary['schichtgrenzen']['naechster_m'][0]:.2f} / "
              f"{summary['schichtgrenzen']['naechster_m'][1]:.2f} m. Tempo: beobachtet, Terzile "
              f"{summary['schichtgrenzen']['tempo_mps'][0]:.2f} / {summary['schichtgrenzen']['tempo_mps'][1]:.2f} m/s.", "",
              "| Schicht | Personen | Quelle | netto_m | bogen_m | stillstand_s | kontakt |", "|---|---|---|---|---|---|---|"]
    for group in ("frei", "dichte_eng", "dichte_mittel", "dichte_weit", "tempo_langsam", "tempo_mittel", "tempo_schnell"):
        for source in sources:
            cells = [_cell(lookup.get((group, "netto_m", source)), 2), _cell(lookup.get((group, "bogen_m", source)), 3),
                     _cell(lookup.get((group, "stillstand_s", source)), 2),
                     _cell(lookup.get((group, "kontakt", source)), 1, True)]
            lines.append(f"| {group} | {summary['gruppen'][group]} | {labels[source]} | " + " | ".join(cells) + " |")
    if result.get("validierungsverlauf"):
        history = result["validierungsverlauf"]
        epochs = sorted({entry["epoche"] for rows in history.values() for entry in rows})
        lines += ["", "## Validierung im Training je Epoche (ganzes val)", "",
                  "JADE_avg / Kontaktanteil, wie im Trainingslauf gemessen; gleiche Epochen nebeneinander.", "",
                  "| Epoche | " + " | ".join(history) + " |", "|---|" + "---|" * len(history)]
        for epoch in epochs:
            cells = []
            for rows in history.values():
                entry = next((row for row in rows if row["epoche"] == epoch), None)
                cells.append("–" if entry is None else
                             f"{entry['JADE_avg']:.3f} / {100 * entry['kontakt']:.1f} %")
            lines.append(f"| {epoch:.0f} | " + " | ".join(cells) + " |")
    if result.get("trainingsterme"):
        lines += ["", "## Trainingsterme: gewichteter Anteil an der Regression je Epoche", "",
                  "Gewicht × ungewichteter Term / loss_reg, gemittelt über die Trainingsschritte der Epoche "
                  "(TensorBoard des Laufs). Die 10 bzw. 30 % der Kalibrierung galten nur am alten Teacher.", "",
                  "| Lauf | Epoche | loss_reg | Kollision | Energy | Kinematik |", "|---|---|---|---|---|---|"]
        for run, rows in result["trainingsterme"].items():
            for row in rows:
                if row["epoche"] in (1, 2, 4, 8) or row["epoche"] == rows[-1]["epoche"] or row["epoche"] % 10 == 0:
                    lines.append(f"| {run} | {row['epoche']} | {_number(row['loss_reg'], 3)} | "
                                 + " | ".join(_number(100 * row[f'{name}_anteil'], 1) + " %" if f"{name}_anteil" in row
                                              else "–" for name in ("collision", "energy", "kinematic")) + " |")
    if result.get("bilder"):
        lines += ["", "## Bilder", ""]
        lines += [f"- `bilder/{name}`" for name in result["bilder"]]
    lines += ["", "## Messdefinitionen", ""]
    lines += [f"- `{name}`: {description} ({kind}{', ' + unit if unit else ''})"
              for name, (kind, unit, description) in METRICS.items()]
    lines += [f"- {text}" for text in result["definitionen"]]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# Ablauf --------------------------------------------------------------------------------------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", nargs="+", required=True, help="Wurzelordner mit teacher_<Variante>/…")
    parser.add_argument("--variants", nargs="+", required=True,
                        help="F3 (alle --checkpoints) oder F3:checkpoint_last (nur dieser)")
    parser.add_argument("--checkpoints", nargs="+", default=["checkpoint_best_avg", "checkpoint_last"],
                        choices=sorted(CHECKPOINT_RULES))
    parser.add_argument("--reference", help="Bezug der gepaarten Differenzen, z. B. F3:checkpoint_last")
    parser.add_argument("--plot-sources", nargs="+", help="Quellen in den Bildern (Standard: bis zu vier, Bezug zuerst)")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--reuse-from", help="Ergebnisordner, dessen gespeicherte Messungen übernommen werden "
                        "(nur bei gleichem Stempel, sonst wird neu gerechnet), z. B. der Kontrolllauf")
    parser.add_argument("--split", default="val")
    parser.add_argument("--stride", type=int, default=SCENE_STRIDE)
    parser.add_argument("--max-scenes", type=int, help="nur für Probeläufe")
    parser.add_argument("--device", default="cpu", help="cpu ist hier schneller als mps (Rückfall bei nested tensors)")
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--alone", action=argparse.BooleanOptionalAction, default=True,
                        help="Gegenprobe ohne B je Szene (verdoppelt etwa die Rechenzeit; --no-alone lässt sie weg)")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    from simple_social_step.data import DataSettings, build_split, train_normalization
    from spdiff_baseline.compare import load_moflow_runtime, validate_moflow_config
    from spdiff_baseline.evaluate import compare_normalization

    args = parse_args(argv)
    torch.set_num_threads(args.num_threads)
    output = project_path(args.output_dir)
    profile = json.loads(PROFILE.read_text(encoding="utf-8"))
    context = profile["context"]
    settings = DataSettings(directory="data/interim/moflow_cross90", subset=context["subset"], dt=context["dt"],
                            past_frames=context["past_frames"], future_frames=context["future_frames"])
    contact_m = float(context["nn_p1"])
    pass_margin_m = PASS_NOISE_FACTOR * math.sqrt(2.0) * float(context["track_noise_sigma"])
    wanted = [(entry.split(":")[0], [entry.split(":")[1]] if ":" in entry else args.checkpoints)
              for entry in args.variants]
    for _, checkpoints in wanted:
        if unknown := set(checkpoints) - set(CHECKPOINT_RULES):
            raise SystemExit(f"Unbekannter Checkpoint {sorted(unknown)}; erlaubt: {sorted(CHECKPOINT_RULES)}")
    variants = list(dict.fromkeys(variant for variant, _ in wanted))
    runs = find_runs([project_path(root) for root in args.runs], variants)
    sources = [describe_source(variant, runs[variant], checkpoint)
               for variant, checkpoints in wanted for checkpoint in checkpoints]
    names = [source["name"] for source in sources]
    if len(set(names)) != len(names):
        raise SystemExit(f"Quelle doppelt angegeben: {names}")
    if len(set(source["sha256"] for source in sources)) != len(sources):
        print("Hinweis: mindestens zwei Checkpoints sind byteidentisch (z. B. best_avg = last).")
    pairing = reference_pairs(args.reference, sources)
    data_files = {split: settings.path / "original" / settings.subset / f"{settings.subset}_{split}.pkl"
                  for split in ("train", args.split)}
    data_sha = {split: sha256(path) for split, path in data_files.items()}
    for source in sources:
        info = run_manifest(source["run_dir"])
        if info["daten_sha256"]["train"] != data_sha["train"] or info["daten_sha256"][args.split] != data_sha[args.split]:
            raise SystemExit(f"{source['name']}: lokale Daten weichen von den Trainingsdaten des Laufs ab")
        if abs(float(info["ziel"]["contact_threshold_m"]) - contact_m) > 1e-4:
            raise SystemExit(f"{source['name']}: Kontaktgrenze des Trainings {info['ziel']['contact_threshold_m']} "
                             f"statt {contact_m}")
    device = torch.device(args.device)

    def runtime(source):
        loaded = load_moflow_runtime(project_path(source["pfad"]), "teacher", settings, device)
        validate_moflow_config(loaded.cfg, settings, 20)
        # Alle Teacher müssen dieselbe Eingabeskalierung haben, sonst passt der gemeinsame Datensatz nicht.
        compare_normalization(train_normalization(loaded.cfg), profile["normalization"], source["name"])
        return loaded

    started = time.time()
    fallback = project_path(args.reuse_from) / "quellen" if args.reuse_from else None
    loader_cfg = copy.deepcopy(runtime(sources[0]).cfg)
    for name in ("fut_traj_min", "fut_traj_max"):  # wie CrossingSuite._load_teacher
        loader_cfg[name] = torch.as_tensor(loader_cfg[name]).cpu().tolist()
    dataset = build_split(settings, args.split, loader_cfg)
    indices = list(range(0, len(dataset), args.stride))[:args.max_scenes]
    layout = build_layout(dataset, indices, settings.dt, settings.future_frames, contact_m)
    print(f"Kohorte: {len(indices)} Szenen, {int(layout.offsets[-1])} Personen, {len(layout.pair['art'])} "
          f"Konfliktpaare ({time.time() - started:.0f} s)", flush=True)
    stamp_base = {"format": FORMAT, "szenen": layout.fingerprint(), "kontakt_m": contact_m,
                  "passage_m": pass_margin_m, "seed": SEED, "richtung_mps": DIRECTION_MPS,
                  "min_punkte": MIN_PAST_POINTS, "kreuzend_cos": CROSSING_COS, "bilder": [p["paar"] for p in layout.plots]}
    data = {TRUTH: cached_measurement(output / "quellen" / f"{TRUTH}.npz", {**stamp_base, "sha256": None},
                                      lambda: measure_source(real_tracks(layout), layout, contact_m, pass_margin_m,
                                                             settings.dt), fallback)}
    alone = layout.alone
    alone_stamp = (hashlib.sha256(np.stack([alone["paar"], alone["b_zeile"]]).tobytes()).hexdigest()
                   if args.alone and len(alone["a"]) else None)
    for source in sources:
        loaded = []

        def model(source=source, loaded=loaded):  # höchstens einmal je Quelle laden, nur wenn gerechnet wird
            if not loaded:
                loaded.append(runtime(source))
            return loaded[0]

        begin = time.time()
        data[source["name"]] = cached_measurement(
            output / "quellen" / f"{source['slug']}.npz", {**stamp_base, "sha256": source["sha256"]},
            lambda model=model: measure_source(model_tracks(model(), dataset, indices, layout), layout,
                                               contact_m, pass_margin_m, settings.dt), fallback)
        print(f"{source['name']}: fertig ({time.time() - begin:.0f} s)", flush=True)
        if alone_stamp:
            begin = time.time()
            data[source["name"]] = data[source["name"]] | cached_measurement(
                output / "quellen" / f"{source['slug']}_ohne_b.npz",
                {**stamp_base, "sha256": source["sha256"], "gegenprobe": alone_stamp},
                lambda model=model: measure_alone(alone_tracks(model(), dataset, layout), layout, contact_m,
                                                  pass_margin_m, settings.dt), fallback)
            print(f"{source['name']}: Gegenprobe ohne B fertig ({time.time() - begin:.0f} s)", flush=True)
    labels = {TRUTH: "echte Bahnen"} | {source["name"]: source["label"] for source in sources}
    boot = Bootstrap.create(len(layout.recordings), BOOTSTRAP_DRAWS, SEED)
    summary = summarize(data, layout, boot, pairing)
    paired = [name for source, partner in pairing.items() for name in (partner, source)]
    plot_sources = args.plot_sources or list(dict.fromkeys(paired + names))
    plot_sources = [name for name in plot_sources if name in data and name != TRUTH][:4]
    pictures = plot_encounters(output / "bilder", layout, data, labels, plot_sources, settings.dt) if layout.plots else []
    by_name = {source["name"]: source for source in sources}
    diff = {}
    for source, partner in pairing.items():
        first, second = by_name[partner], by_name[source]
        if first["variante"] != second["variante"]:
            diff.setdefault(f"{second['variante']} gegen {first['variante']}",
                            settings_diff(first["run_dir"], second["run_dir"]))
    terms = {variant: rows for variant in variants if (rows := training_terms(runs[variant]))}
    history = {}
    for variant in variants:
        history_file = runs[variant] / "objective_validation.json"
        if history_file.is_file():
            history[variant] = [{"epoche": entry["epoch"], "JADE_avg": entry["JADE_avg"], "JADE_min": entry["JADE_min"],
                                 "kontakt": entry["contact_share_model"]}
                                for entry in json.loads(history_file.read_text(encoding="utf-8"))
                                if entry["split"] == "val"]
    result = {
        "format": FORMAT, "erstellt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "bezug": pairing, "aufnahmen": layout.recordings,
        "einstellungen": {"split": args.split, "schrittweite": args.stride, "szenen": len(indices),
                          "kontakt_m": contact_m, "passage_m": pass_margin_m, "bootstrap": BOOTSTRAP_DRAWS,
                          "ausweichgrenze_m": layout.eps.tolist(), "ausweichgrenze_aus": layout.eps_source,
                          "daten_sha256": data_sha, "geraet": str(device), "python": platform.python_version(),
                          "torch": torch.__version__},
        "quellen": [{key: (shown_path(value) if isinstance(value, Path) else value) for key, value in source.items()}
                    for source in sources],
        "laufprotokolle": {variant: run_manifest(runs[variant]) for variant in variants},
        "einstellungen_diff": diff, "trainingsterme": terms, "validierungsverlauf": history,
        "zusammenfassung": summary, "bilder": pictures,
        "szenen": layout.scenes,
        "gegenprobe": {"paare": alone["paar"].tolist(), "b_zeile": alone["b_zeile"].tolist()} if alone_stamp else None,
        "definitionen": [
            "Kohorte: vorhergesagte Personen mit voller echter Zukunft und zwei gültigen letzten Punkten "
            "(wie Messung A und ContactProbe); für alle Quellen gleich.",
            f"Laufrichtung: Ausgleichsgerade über den zusammenhängenden gültigen Abschnitt bis zum Anker "
            f"(mindestens {MIN_PAST_POINTS} Punkte), ab {DIRECTION_MPS} m/s; sonst sind Richtungsgrößen NaN.",
            "Seitliche Lage: Abstand vom Anker entlang der Linksrichtung (links positiv), je Zeitpunkt.",
            "Bogen und Rest: Ausgleichsparabel über Anker und 12 Punkte der seitlichen Lage; Bogen = größter "
            "Betrag der Parabel, Rest = RMS der Abweichung von ihr.",
            f"Ausweichgrenze je Zeitpunkt: max({EPS_FLOOR_M} m, {EPS_NULL_FACTOR} × Streuung der seitlichen Lage "
            f"echter {layout.eps_source}), wie die Nullmessung im Doppelspalt-Test.",
            "Kontakt je Person: in derselben Zukunft einer anderen Person der Kohorte näher als die Grenze, "
            "zwischen den Punkten linear; am Anker mindestens die Grenze entfernt (wie Messung A).",
            f"Szenen: jede {args.stride}. des Splits, damit sich bewertete Zukünfte nicht überlappen; Bootstrap "
            "über Aufnahmen, Differenzen gepaart mit denselben Ziehungen.",
            "Näher an echt: |Quelle − echt| − |Bezug − echt| je Kennzahl, mit denselben Bootstrap-Ziehungen; "
            "negativ heißt, die Quelle liegt näher an den echten Bahnen.",
            "Gegenprobe ohne B: je Szene das kreuzende Paar mit der TTC am nächsten an 2 s; B ist in Kontext-, "
            "Vorhersage- und Zielmaske aus, A behält Zeile, Seed und Rahmen. Nur für Modelle (echt gibt es "
            "kein Gegenstück); Reaktion = A mit B − A ohne B, je Zukunft gepaart.",
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "verhalten.json").write_text(json.dumps(result, indent=1, ensure_ascii=False, default=float) + "\n",
                                           encoding="utf-8")
    write_report(output / "ERGEBNIS.md", result, labels)
    print(f"Fertig in {time.time() - started:.0f} s: {shown_path(output / 'ERGEBNIS.md')}")


if __name__ == "__main__":
    main()
