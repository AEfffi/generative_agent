"""Kennzahlen des Doppelspalt-Tests über viele Wiederholungen (Batch-Auswertung, ab Phase 1).

Grundlage sind die Größen je Zukunft aus ``worldbuilder.metrics`` (Seite, Ausgang, kleinster
Abstand, Ausweichen, Schirm). Dazu kommt, was der Auftrag in ``DOPPELSPALT_TEST.md`` (Abschnitt 8,
„Begriffe“ und „Zufall und Wiederholungen“) zusätzlich verlangt:

- Ausweichgrenze aus der Nullmessung: eps = max(5 cm, 2 × Streuung der seitlichen Abweichung von
  A allein zum selben Zeitpunkt); Koordination in sechs Klassen;
- Ablenkwinkel des letzten Schritts und Tempoänderung um den Begegnungszeitpunkt;
- Statistik über Wiederholungen: Bootstrap mit 10 000 Ziehungen, Sampleindex 0 als unabhängige
  Ja/Nein-Zählung (Wilson-Intervall, Binomialtests), Streuungsindex D, Rechts-Anteil je
  Sampleindex mit Chi-Quadrat-Test.

Die statistische Einheit ist die Wiederholung: MoFlows K Zukünfte eines Aufrufs entstehen
gemeinsam und sind keine unabhängigen Ziehungen.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import binomtest, chi2_contingency

from model_comparison.encounter_reference import OUTCOMES, quantiles
from model_comparison.worldbuilder.metrics import (
    dispersion_index,
    evaluate,
    interpolate,
    lateral,
    outcome,
    screen_crossing,
    share,
    unit,
)
from model_comparison.worldbuilder.scene import Scene

BOOTSTRAP_DRAWS = 10_000  # von Hand gesetzt (Auftrag): Ziehungen für den Bootstrap über Wiederholungen
EPS_FLOOR_M = 0.05  # von Hand gesetzt (Auftrag): kleinste Ausweichgrenze
EPS_NULL_FACTOR = 2.0  # von Hand gesetzt (Auftrag): Ausweichgrenze = 2 × Streuung der Nullmessung
PAIRING_MIN_HITS = 0.9  # von Hand gesetzt: gepaart, wenn Zukunft k allein in mindestens 90 % der Fälle die
#                         nächste zu Zukunft k mit Gegenüber ist (Zufall: 1/K)
SAME_FUTURE_M = 0.001  # von Hand gesetzt: darunter sind die K Zukünfte einer Wiederholung gleich (wie eine einzige)
COORDINATION_CLASSES = ("beide rechts", "beide links", "nur A", "nur B", "gegenläufig", "keiner")
OUTCOME_NAMES = {code: name for name, code in OUTCOMES}


def straight_deviation(tracks: np.ndarray, anchors: np.ndarray, velocity: np.ndarray, dt: float) -> np.ndarray:
    """Seitliche Abweichung [N,T] von geradeaus Weitergehen je Schritt.

    ``tracks`` [N,T,2] beginnen am Anker (Schritt 0); geradeaus heißt Anker plus
    Sollgeschwindigkeit der Szene mal Zeit, wie die Abweichung in ``metrics.evaluate``.
    """
    time = np.arange(tracks.shape[1]) * dt
    straight = anchors[:, None, :] + time[None, :, None] * np.asarray(velocity, dtype=np.float64)[None, None, :]
    return lateral(unit(velocity), tracks - straight)


def evasion_threshold(null_deviation: np.ndarray, t_c: np.ndarray, dt: float) -> np.ndarray:
    """Ausweichgrenze je Zukunft: max(5 cm, 2 × Streuung der Nullmessung zum Zeitpunkt t_c).

    ``null_deviation`` [N,T] ist die seitliche Abweichung von A allein je Schritt. Ihre Streuung
    über alle Zukünfte wird linear auf t_c interpoliert.
    """
    spread = np.asarray(null_deviation, dtype=np.float64).std(axis=0)
    return np.maximum(EPS_FLOOR_M, EPS_NULL_FACTOR * np.interp(t_c, np.arange(len(spread)) * dt, spread))


def coordination_class(deviation_a: np.ndarray, deviation_b: np.ndarray, eps_a: np.ndarray,
                       eps_b: np.ndarray) -> np.ndarray:
    """Index in ``COORDINATION_CLASSES`` je Zukunft; rechts heißt negative Abweichung (aus eigener Sicht)."""
    first = np.where(deviation_a < -eps_a, -1, np.where(deviation_a > eps_a, 1, 0))
    second = np.where(deviation_b < -eps_b, -1, np.where(deviation_b > eps_b, 1, 0))
    return np.select(
        [(first == -1) & (second == -1), (first == 1) & (second == 1), (first != 0) & (second == 0),
         (first == 0) & (second != 0), first * second == -1],
        [0, 1, 2, 3, 4], default=5,
    )


def deflection_angle(tracks: np.ndarray, heading: np.ndarray) -> np.ndarray:
    """Winkel in Grad zwischen Laufrichtung und letztem vorhergesagten Schritt [N], links positiv."""
    step = tracks[:, -1] - tracks[:, -2]
    return np.degrees(np.arctan2(lateral(heading, step), step @ heading))


def speed_change(tracks: np.ndarray, t_c: np.ndarray, speed: float, dt: float) -> np.ndarray:
    """Tempo in [t_c − dt, t_c + dt] relativ zum Anfangstempo, minus 1 (wie ``encounter_reference``)."""
    horizon = (tracks.shape[1] - 1) * dt
    before, after = np.clip(t_c - dt, 0.0, horizon), np.clip(t_c + dt, 0.0, horizon)
    moved = np.linalg.norm(interpolate(tracks, after / dt) - interpolate(tracks, before / dt), axis=-1)
    return moved / np.maximum(after - before, 1e-9) / speed - 1


def target_frame(track: np.ndarray, scene: Scene) -> tuple[np.ndarray, np.ndarray]:
    """Weg entlang und seitlich [N,T] der Bahn ``track`` [N,T,2] im festen Rahmen der Zielperson.

    Ursprung ist ihr Sollanker (ohne Rauschen), Richtung ihre Sollgeschwindigkeit; seitlich ist positiv
    links. So stehen Schirme fest im Raum und wackeln nicht mit dem verrauschten Anker.
    """
    person = scene.persons[scene.target]
    heading = unit(np.array([person.vx, person.vy]))
    relative = np.asarray(track, dtype=np.float64) - np.array([person.x, person.y])
    return relative @ heading, lateral(heading, relative)


def future_table(futures: np.ndarray, anchors: np.ndarray, scene: Scene, dt: float, screen: float | None,
                 threshold: float, null_deviation: np.ndarray | None = None,
                 screens: list[float] | None = None) -> dict[str, np.ndarray]:
    """Alle Größen je Zukunft aus ``futures`` [R,K,A,H,2] und Ankern [R,A,2].

    Zeilen: Wiederholung, darin Sampleindex. ``null_deviation`` (seitliche Abweichung von A allein
    je Schritt, aus der Nullmessung desselben Modells und Ensembles) setzt die Ausweichgrenze;
    ohne sie gilt die kleinste Grenze. Die Grenze für B kommt aus derselben Nullmessung von A.
    ``schirm_m`` ist die Kreuzung des Hauptschirms ``screen``, ``schirme_m`` [N,S] die der ``screens``.
    Steht das Gegenüber, sind Ausweichen, Winkel und Tempo von B nicht definiert (NaN); B weicht
    dann für die Koordination nie aus, und ``weg_b_m`` zeigt, wie weit das Modell die stehende Person
    trotzdem bewegt.
    """
    repetitions, samples = futures.shape[:2]
    flat = np.asarray(futures, dtype=np.float64).reshape(repetitions * samples, *futures.shape[2:])
    flat_anchors = np.repeat(np.asarray(anchors, dtype=np.float64), samples, axis=0)
    evaluation = evaluate(flat, flat_anchors, scene, dt, None)
    tracks = np.concatenate([flat_anchors[:, :, None, :], flat], axis=2)
    target = scene.persons[scene.target]
    velocity = np.array([target.vx, target.vy])
    if unit(velocity) is None:
        raise ValueError("Die Zielperson steht; Seite und Ausweichen sind dann nicht definiert")
    along, side = target_frame(tracks[:, scene.target], scene)
    table = {
        "wiederholung": np.repeat(np.arange(repetitions), samples),
        "index": np.tile(np.arange(samples), repetitions),
        "schirm_m": np.full(len(flat), np.nan) if screen is None else screen_crossing(along, side, screen),
        "schirme_m": (np.stack([screen_crossing(along, side, distance) for distance in screens], axis=-1)
                      if screens else np.zeros((len(flat), 0))),
        "entlang_m": along, "seitlich_verlauf_m": side,
        "ende_seitlich_m": evaluation["end_lateral"],
        "winkel_a_grad": deflection_angle(tracks[:, scene.target], unit(velocity)),
        "abweichung_verlauf": straight_deviation(tracks[:, scene.target], flat_anchors[:, scene.target], velocity, dt),
    }
    if scene.partner is None:
        return table
    partner = scene.persons[scene.partner]
    partner_heading = unit(np.array([partner.vx, partner.vy]))
    t_c = evaluation["t_c"]
    missing = np.full(len(t_c), np.nan)
    eps = (np.full(len(t_c), EPS_FLOOR_M) if null_deviation is None
           else evasion_threshold(null_deviation, t_c, dt))
    deviation_b = evaluation.get("deviation_partner", missing)
    partner_track = tracks[:, scene.partner]
    table.update({
        "seite": evaluation["side"], "vorbei": evaluation["passed"], "ausgang": outcome(evaluation, threshold),
        "d_min_m": evaluation["d_min"], "d_min_alle_m": evaluation["d_min_any"], "t_c_s": t_c,
        "abweichung_a_m": evaluation["deviation_target"], "abweichung_b_m": deviation_b,
        "ausweichgrenze_m": eps,
        "koordination": coordination_class(evaluation["deviation_target"], deviation_b, eps, eps),
        "winkel_b_grad": missing if partner_heading is None else deflection_angle(partner_track, partner_heading),
        "ende_seitlich_b_m": missing if partner_heading is None
        else lateral(partner_heading, partner_track[:, -1] - partner_track[:, 0]),
        "weg_b_m": np.linalg.norm(partner_track[:, -1] - partner_track[:, 0], axis=-1),
        "tempo_a": speed_change(tracks[:, scene.target], t_c, target.speed, dt),
        "tempo_b": missing if partner_heading is None else speed_change(partner_track, t_c, partner.speed, dt),
    })
    return table


def pairing_check(futures: np.ndarray, null_futures: np.ndarray, target: int, null_target: int) -> dict[str, Any] | None:
    """Gehört Zukunft k mit Gegenüber zu Zukunft k allein? Geprüft am ersten vorhergesagten Punkt von A.

    Beide Läufe haben je Wiederholung dasselbe Rauschen und denselben Modell-Seed. ``versatz_m``: Median
    über die Wiederholungen, wie weit das Gegenüber das Mittel der K Zukünfte verschiebt. Diese gemeinsame
    Verschiebung wird vor dem Vergleich abgezogen, damit sie keine Paarung verdeckt. ``treffer``: Anteil
    der (r, k), bei denen Zukunft k allein die nächste zu Zukunft k mit Gegenüber ist (Zufall 1/K);
    gepaart ab ``PAIRING_MIN_HITS``. ``gleich_m`` und ``andere_m``: Median-Abstand zu Zukunft k und zu
    den übrigen Zukünften allein. Bei einer Zukunft je Wiederholung oder K gleichen Zukünften (Streuung
    allein unter ``SAME_FUTURE_M``) gilt die Paarung über die Wiederholung (``grund``). None, wenn die
    Formen nicht passen.
    """
    first = np.asarray(futures, dtype=np.float64)[:, :, target, 0]
    second = np.asarray(null_futures, dtype=np.float64)[:, :, null_target, 0]
    if first.shape != second.shape:
        return None
    samples = first.shape[1]
    centre_first, centre_second = first.mean(axis=1, keepdims=True), second.mean(axis=1, keepdims=True)
    result: dict[str, Any] = {
        "versatz_m": float(np.median(np.linalg.norm(centre_first - centre_second, axis=-1))),
        "gleich_m": None, "andere_m": None, "treffer": None, "zufall": None, "gepaart": True, "grund": None}
    off = ~np.eye(samples, dtype=bool)
    if samples == 1:
        return {**result, "grund": "eine Zukunft je Aufruf"}
    if np.median(np.linalg.norm(second[:, :, None] - second[:, None, :], axis=-1)[:, off]) < SAME_FUTURE_M:
        return {**result, "grund": "K gleiche Zukünfte"}
    cross = np.linalg.norm((first - centre_first)[:, :, None] - (second - centre_second)[:, None, :], axis=-1)
    hits = float((cross.argmin(axis=2) == np.arange(samples)).mean())
    return {**result, "gleich_m": float(np.median(np.diagonal(cross, axis1=1, axis2=2))),
            "andere_m": float(np.median(cross[:, off])), "treffer": hits, "zufall": 1 / samples,
            "gepaart": hits >= PAIRING_MIN_HITS}


def screen_summary(crossings: np.ndarray, screens: list[float]) -> list[dict[str, Any]]:
    """Je Schirm: Anteil der Zukünfte, die ihn erreichen, und Lage der Kreuzungen (Median, Quantile)."""
    return [{"abstand_m": float(distance), "erreicht": float(np.isfinite(crossings[:, column]).mean()),
             **(_with_min(crossings[:, column]) or {})} for column, distance in enumerate(screens)]


def index_zero(first_side: np.ndarray, data_value: float | None = None) -> dict[str, Any] | None:
    """Sampleindex 0 als unabhängige Ja/Nein-Zählung über die Wiederholungen: rechts oder links vorbei.

    Wilson-Intervall und zweiseitige Binomialtests gegen 50 % und gegen den Datenwert. Wiederholungen,
    in denen Zukunft 0 keine Seite hat (genau frontal getroffen), zählen nicht mit; ihre Zahl steht
    unter ``ohne_seite``. Ohne jede Seite gibt es keine Zählung (None).
    """
    side = np.asarray(first_side)
    count, total = int((side > 0).sum()), int((side != 0).sum())
    if total == 0:
        return None
    test = binomtest(count, total, 0.5)
    interval = test.proportion_ci(confidence_level=0.95, method="wilson")
    result: dict[str, Any] = {"rechts": count, "von": total, "ohne_seite": int(side.size - total),
                              "anteil": count / total, "wilson95": [float(interval.low), float(interval.high)],
                              "p_gegen_50": float(test.pvalue)}
    if data_value is not None:
        result["datenwert"] = float(data_value)
        result["p_gegen_daten"] = float(binomtest(count, total, data_value).pvalue)
    return result


def per_index(side: np.ndarray) -> dict[str, Any]:
    """Rechts-Anteil je Sampleindex über die Wiederholungen [R,K] und Chi-Quadrat-Test Index × Seite.

    Spezialisieren sich einzelne Indizes auf eine Seite, wird p klein. Zukünfte ohne Seite zählen
    nicht; Indizes ohne jede Seite fallen aus dem Test.
    """
    side = np.asarray(side)
    right, left = (side > 0).sum(axis=0), (side < 0).sum(axis=0)
    result: dict[str, Any] = {"rechts_anteil": (right / np.maximum(right + left, 1)).tolist(),
                              "chi2": None, "p": None, "freiheitsgrade": None}
    table = np.stack([right, left], axis=1)
    table = table[table.sum(axis=1) > 0]
    if len(table) > 1 and (table.sum(axis=0) > 0).all():
        statistic, p_value, dof, _ = chi2_contingency(table)
        result.update(chi2=float(statistic), p=float(p_value), freiheitsgrade=int(dof))
    return result


def _with_min(values: np.ndarray) -> dict[str, float] | None:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    return None if values.size == 0 else {**quantiles(values), "min": float(values.min())}


def summarize_block(table: dict[str, np.ndarray], repetitions: int, samples: int, thresholds: list[float],
                    data_side: float | None = None, seed: int = 0,
                    screens: list[float] | None = None) -> dict[str, Any]:
    """Zusammenfassung eines Blocks (ein Modell, ein Szenario, ein Ensemble) über die Wiederholungen.

    Anteile: Mittel der Anteile je Wiederholung mit 95-%-Bootstrap-Intervall über Wiederholungen.
    ``data_side`` ist der Rechts-Anteil echter Begegnungen für den Binomialtest von Index 0;
    ``screens`` sind die Abstände der Spalten von ``schirme_m``.
    """
    rng = np.random.default_rng(seed)
    shape = (repetitions, samples)
    # Einmal je Block gezogen, für alle Anteile dieselben Stichproben: So hängt kein Intervall davon ab,
    # wie viele Größen vor ihm berechnet werden, und rechts, links und ohne Seite ergeben in jeder Ziehung 100 %.
    rows = rng.integers(0, repetitions, size=(BOOTSTRAP_DRAWS, repetitions)) if repetitions >= 2 else None

    def rate(flags: np.ndarray) -> dict[str, Any]:
        return share(np.asarray(flags).reshape(shape), rng, BOOTSTRAP_DRAWS, rows=rows)

    screen = table["schirm_m"]
    summary: dict[str, Any] = {
        "wiederholungen": repetitions, "zukuenfte_je_wiederholung": samples,
        "schirm": {"erreicht": float(np.isfinite(screen).mean()), **(_with_min(screen) or {})},
        "schirme": screen_summary(table["schirme_m"], screens or []),
        "ende_seitlich": _with_min(table["ende_seitlich_m"]),
        "winkel_a_grad": _with_min(table["winkel_a_grad"]),
    }
    if "seite" not in table:
        return summary
    side = table["seite"]
    summary.update({
        "seite": {"rechts": rate(side > 0), "links": rate(side < 0), "ohne": rate(side == 0)},
        "ausgang": {name: rate(table["ausgang"] == code) for name, code in OUTCOMES},
        "kollision": {f"{value:.3f}": rate(table["d_min_alle_m"] < value) for value in thresholds},
        "koordination": {label: rate(table["koordination"] == index)
                         for index, label in enumerate(COORDINATION_CLASSES)},
        "streuungsindex": dispersion_index((side > 0).reshape(shape)),
        "index0": index_zero(side.reshape(shape)[:, 0], data_side) if repetitions > 1 else None,
        "je_index": per_index(side.reshape(shape)) if samples > 1 and repetitions > 1 else None,
        "kleinster_abstand": _with_min(table["d_min_m"]),
        "kleinster_abstand_alle": _with_min(table["d_min_alle_m"]),
        "begegnung_s": _with_min(table["t_c_s"]),
        "ausweichgrenze_m": _with_min(table["ausweichgrenze_m"]),
        "tempo_a": _with_min(table["tempo_a"]), "tempo_b": _with_min(table["tempo_b"]),
        "winkel_b_grad": _with_min(table["winkel_b_grad"]),
        "ende_seitlich_b": _with_min(table["ende_seitlich_b_m"]),
        "weg_b": _with_min(table["weg_b_m"]),
    })
    return summary
