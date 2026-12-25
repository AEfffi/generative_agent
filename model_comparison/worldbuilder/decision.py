"""Entscheidungskurve: Wie hängt die Seitenwahl vom seitlichen Versatz b des Gegenübers ab?

Die Frontalbegegnung wird für eine Reihe von Versätzen b gerechnet (b > 0: das Gegenüber ist aus
Sicht von A nach links versetzt, A hat rechts mehr Platz). Je Modell und b zählt der Anteil der
Zukünfte, in denen A rechts vorbeigeht. Wie bei den echten Begegnungen
(``encounter_reference.encounter_summary``) zählt die Seite nur, wenn A am Gegenüber vorbei ist;
Modelle und echte Begegnungen bekommen dieselbe logistische Anpassung
P(rechts) = 1 / (1 + exp(-(b - b0) / w)):

- ``b0``: Versatz, bei dem es 50 : 50 steht. b0 < 0 heißt Vorliebe für rechts, b0 > 0 für links.
- ``w``: Entscheidungsbreite. Um so viel muss sich b ändern, damit es von 50 % auf 73 % kippt.

Eine gesunde Kurve steigt von nahe 0 bei negativem auf nahe 1 bei positivem b mit b0 ≈ 0 und der
Breite echter Begegnungen. Ein Modell mit fester Seite hat ein verschobenes b0; eines, das das
Gegenüber nicht beachtet, eine flache Kurve (große Breite oder keine Anpassung).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from model_comparison.encounter_reference import cluster_interval, fit_side_curve

from .metrics import default_screen_distance, evaluate, summarize
from .reference import WINDOW_M
from .scene import PRESETS

OFFSETS_M = (-0.4, -0.3, -0.2, -0.15, -0.1, -0.05, 0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4)  # von Hand gesetzt
# Das Raster ist dicht um 0, wo die echte Entscheidungsbreite liegt (w ≈ 0,14 m), und grob außen, wo die
# Kurve flach sein sollte. Die Vorlage „frontal“ erlaubt diese Versätze.
SEED = 0  # fester Seed des Bootstraps der echten Begegnungen
BIAS_M = 0.05  # von Hand gesetzt: |b0| darunter gilt als ausgewogen (etwa ein Drittel der echten Breite)
FLAT_WIDTH_M = 0.4  # von Hand gesetzt: ab dieser Breite ist die Kurve im Bereich ± 0,4 m praktisch flach


def reading(curve: dict[str, float] | None) -> str:
    """Deutung von b0 und w in einem Satz (für Oberfläche und Katalog)."""
    if curve is None:
        return "keine Anpassung (immer dieselbe Seite oder kein Zusammenhang mit b)"
    if curve["w_m"] > FLAT_WIDTH_M:
        return "flach: die Seitenwahl hängt kaum von b ab"
    if curve["b0_m"] < -BIAS_M:
        return "bevorzugt rechts"
    return "bevorzugt links" if curve["b0_m"] > BIAS_M else "ausgewogen"


def side_flags(evaluation: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """``(zählt, rechts)`` je Zukunft: Die Seite zählt nur, wenn A am Gegenüber vorbei ist (und eine hat)."""
    return evaluation["passed"] & (evaluation["side"] != 0), evaluation["side"] > 0


def real_curve(reference: Any, offsets: tuple[float, ...]) -> dict[str, Any]:
    """Echte Begegnungen: Anteil rechts vorbei je Versatz (Fenster ± ``WINDOW_M``), Intervall und Anpassung."""
    rng = np.random.default_rng(SEED)
    counted = reference.passed & (reference.side != 0)
    right = reference.side > 0
    names = sorted(set(reference.recording.tolist()))
    shares: list[float | None] = []
    intervals: list[list[float] | None] = []
    counts: list[int] = []
    for b in offsets:
        mask = counted & (np.abs(reference.offset - b) <= WINDOW_M)
        counts.append(int(mask.sum()))
        shares.append(float(right[mask].mean()) if mask.any() else None)
        intervals.append(cluster_interval([right[mask & (reference.recording == name)] for name in names], rng)
                         if mask.any() else None)
    inside = counted & (np.abs(reference.offset) <= max(abs(b) for b in offsets) + WINDOW_M)
    curve = fit_side_curve(reference.offset[inside], right[inside])
    return {"rechts": shares, "intervall": intervals, "begegnungen": counts, "quelle": reference.label,
            "kurve": curve, "deutung": reading(curve)}


def run_decision(suite: Any, reference: Any, keys: list[str], *, repetitions: int, seed: int, noise_sigma: float,
                 threshold: float, offsets: tuple[float, ...] = OFFSETS_M, lock: Any = None,
                 progress: Any = None) -> dict[str, Any]:
    """Die Frontalszene für jedes b mit den Modellen ``keys`` rechnen; je Modell Kurve, b0 und w."""
    context = suite.context
    horizon = context.future_frames * context.dt
    preset = PRESETS["frontal"]
    shares: dict[str, list[float | None]] = {key: [] for key in keys}
    counts: dict[str, list[int]] = {key: [] for key in keys}
    collisions: dict[str, list[float]] = {key: [] for key in keys}
    pooled: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {key: ([], []) for key in keys}
    for step, b in enumerate(offsets):
        if progress:
            progress(step, len(offsets), b)
        scene = preset.make(context, {"b": b})
        screen = default_screen_distance(scene, horizon)
        if lock is not None:
            with lock:
                futures, anchors, _ = suite.run(scene, keys, seed=seed, repetitions=repetitions, noise_sigma=noise_sigma)
        else:
            futures, anchors, _ = suite.run(scene, keys, seed=seed, repetitions=repetitions, noise_sigma=noise_sigma)
        for key in keys:
            repetitions_n, samples = futures[key].shape[:2]
            flat = futures[key].reshape(repetitions_n * samples, *futures[key].shape[2:])
            evaluation = evaluate(flat, np.repeat(anchors, samples, axis=0), scene, context.dt, screen)
            counted, right = side_flags(evaluation)
            counts[key].append(int(counted.sum()))
            shares[key].append(float(right[counted].mean()) if counted.any() else None)
            collisions[key].append(summarize(evaluation, repetitions_n, samples, [threshold],
                                             threshold)["ausgang"]["zusammenstoss"]["anteil"])
            pooled[key][0].append(np.full(int(counted.sum()), b))
            pooled[key][1].append(right[counted])
    models = []
    for key in keys:
        offsets_all, right_all = (np.concatenate(part) for part in pooled[key])
        curve = fit_side_curve(offsets_all, right_all) if len(offsets_all) else None
        models.append({"key": key, "label": suite.models[key].label, "rechts": shares[key],
                       "zaehlt": counts[key], "zusammenstoss": collisions[key], "kurve": curve,
                       "deutung": reading(curve)})
    return {
        "versatz_m": list(offsets), "modelle": models,
        "echt": None if reference is None else real_curve(reference, offsets),
        "einstellungen": {"wiederholungen": repetitions, "seed": seed, "eingangsrauschen_m": noise_sigma,
                          "schwelle_m": threshold, "fenster_m": WINDOW_M},
    }
