"""Begegnungsgrößen je vorhergesagter Zukunft und ihre Zusammenfassung.

Konventionen (wie in ``DOPPELSPALT_TEST.md``):

- ``lateral(h, v) = h_x * v_y - h_y * v_x``: positiv links von der Laufrichtung h, negativ rechts.
- Begegnungszeitpunkt und kleinster Abstand werden kontinuierlich bestimmt: Innerhalb jedes
  Vorhersageschritts bewegen sich beide Personen geradlinig (Schritt 0 ist der Anker).
- Vorbeigangsseite: Liegt das Gegenüber beim kleinsten Abstand links der Zielperson, ist die
  Zielperson **rechts vorbei** gegangen (bei einer Frontalbegegnung das Rechtsverkehr-Muster).
  Liegen die beiden dabei seitlich weniger als ``SIDE_EPS_M`` auseinander, gibt es keine Seite.
- Vorbei ist die Zielperson erst, wenn das Gegenüber am Ende der Vorhersage hinter ihr liegt
  (bezogen auf ihre Laufrichtung). Ein Zusammenstoß zählt mit jeder anderen Person der Szene.
- Ausweichen: seitliche Abweichung zum Begegnungszeitpunkt gegenüber geradeaus Weitergehen.
- Schirm: Linie quer zur Laufrichtung der Zielperson; gemessen wird die seitliche Position,
  an der ihre Bahn die Linie kreuzt.

Alle Abstände sind Mitte-zu-Mitte-Abstände gemessener Kopfpositionen, keine Körperkontakte.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import binom

from .scene import Scene

DEVIATION_EPS_M = 0.05  # von Hand gesetzt: kleinere seitliche Abweichungen gelten als geradeaus
SIDE_EPS_M = 0.001  # von Hand gesetzt: unter 1 mm seitlich entscheidet Rechenrauschen die Seite, nicht das Modell
NOT_PASSED = 2  # Ausgangscode: am Ende der Vorhersage noch nicht am Gegenüber vorbei
BOOTSTRAP_DRAWS = 2000  # von Hand gesetzt: Ziehungen für das Bootstrap-Intervall über Wiederholungen
FIXED_THRESHOLDS_M = (0.2, 0.3, 0.4, 0.5)  # von Hand gesetzt, zusätzlich zu den gemessenen nn_p1 und nn_p5


def lateral(heading: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    return heading[0] * vectors[..., 1] - heading[1] * vectors[..., 0]


def unit(vector: np.ndarray) -> np.ndarray | None:
    norm = float(np.linalg.norm(vector))
    return None if norm < 1e-9 else np.asarray(vector, dtype=np.float64) / norm


def closest_approach(first: np.ndarray, second: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Kleinster Abstand [N] und Zeitpunkt in Schritten [N] zweier Bahnen [N,T,2]."""
    relative = np.asarray(second, dtype=np.float64) - np.asarray(first, dtype=np.float64)
    start, change = relative[:, :-1], relative[:, 1:] - relative[:, :-1]
    denominator = (change ** 2).sum(-1)
    fraction = np.where(denominator > 1e-12,
                        -(start * change).sum(-1) / np.maximum(denominator, 1e-12), 0.0).clip(0.0, 1.0)
    distance = np.linalg.norm(start + fraction[..., None] * change, axis=-1)
    step = distance.argmin(axis=1)
    rows = np.arange(len(step))
    return distance[rows, step], step + fraction[rows, step]


def interpolate(track: np.ndarray, position: np.ndarray) -> np.ndarray:
    """Punkt [N,2] auf Bahnen [N,T,2] an gebrochenen Schrittpositionen [N]."""
    low = np.clip(np.floor(position).astype(int), 0, track.shape[1] - 1)
    high = np.clip(low + 1, 0, track.shape[1] - 1)
    weight = (position - low)[:, None]
    rows = np.arange(len(position))
    return (1 - weight) * track[rows, low] + weight * track[rows, high]


def screen_crossing(along: np.ndarray, side: np.ndarray, distance: float) -> np.ndarray:
    """Seitliche Position [N], an der ``along`` [N,T] erstmals ``distance`` erreicht; sonst NaN."""
    reached = along >= distance
    reached[:, 0] = False
    hit = reached.any(axis=1)
    index = np.where(hit, reached.argmax(axis=1), 1)
    rows = np.arange(len(index))
    before, after = along[rows, index - 1], along[rows, index]
    fraction = np.where(after - before > 1e-12, (distance - before) / np.maximum(after - before, 1e-12), 0.0)
    value = side[rows, index - 1] + fraction * (side[rows, index] - side[rows, index - 1])
    return np.where(hit, value, np.nan)


def default_screen_distance(scene: Scene, horizon_s: float) -> float | None:
    """Abstand vor der Zielperson, an dem sie bei konstanter Geschwindigkeit dem Gegenüber am nächsten käme."""
    target = scene.persons[scene.target]
    heading = unit(np.array([target.vx, target.vy]))
    if heading is None:
        return None
    if scene.screen_distance is not None:
        return scene.screen_distance
    if scene.partner is None:
        return target.speed * horizon_s / 2
    partner = scene.persons[scene.partner]
    relative = np.array([partner.x - target.x, partner.y - target.y])
    relative_velocity = np.array([partner.vx - target.vx, partner.vy - target.vy])
    speed2 = float(relative_velocity @ relative_velocity)
    time = 0.0 if speed2 < 1e-12 else max(0.0, -float(relative @ relative_velocity) / speed2)
    return float(np.clip(target.speed * time, 0.1, target.speed * horizon_s))


def evaluate(futures: np.ndarray, anchors: np.ndarray, scene: Scene, dt: float,
             screen_distance: float | None, eps: float = DEVIATION_EPS_M) -> dict[str, np.ndarray]:
    """Größen je Zukunft. ``futures`` [N,A,H,2], ``anchors`` [N,A,2] (tatsächliche Eingabe-Anker)."""
    futures = np.asarray(futures, dtype=np.float64)
    anchors = np.asarray(anchors, dtype=np.float64)
    tracks = np.concatenate([anchors[:, :, None, :], futures], axis=2)
    count = len(tracks)
    velocity = np.array([[person.vx, person.vy] for person in scene.persons], dtype=np.float64)
    target = scene.target
    heading = unit(velocity[target])
    output: dict[str, np.ndarray] = {}
    others = [index for index in range(tracks.shape[1]) if index != target]
    if others:
        distances = np.stack([closest_approach(tracks[:, target], tracks[:, other])[0] for other in others], axis=1)
        output["d_min_any"] = distances.min(axis=1)
        output["nearest_any"] = np.asarray(others)[distances.argmin(axis=1)]
    if heading is not None:
        relative = tracks[:, target] - anchors[:, target, None, :]
        along = relative @ heading
        side = lateral(heading, relative)
        output["end_lateral"] = side[:, -1]
        output["screen_lateral"] = (np.full(count, np.nan) if screen_distance is None
                                    else screen_crossing(along, side, screen_distance))
    if scene.partner is None:
        return output
    partner = scene.partner
    distance, position = closest_approach(tracks[:, target], tracks[:, partner])
    output["d_min"] = distance
    output["t_c"] = position * dt
    target_at, partner_at = interpolate(tracks[:, target], position), interpolate(tracks[:, partner], position)
    if heading is None:
        return output
    offset = lateral(heading, partner_at - target_at)
    output["side"] = np.where(np.abs(offset) < SIDE_EPS_M, 0.0, np.sign(offset))
    output["passed"] = (tracks[:, target, -1] - tracks[:, partner, -1]) @ heading > 0
    straight = anchors[:, target] + velocity[target] * output["t_c"][:, None]
    output["deviation_target"] = lateral(heading, target_at - straight)
    partner_heading = unit(velocity[partner])
    if partner_heading is not None:
        partner_straight = anchors[:, partner] + velocity[partner] * output["t_c"][:, None]
        output["deviation_partner"] = lateral(partner_heading, partner_at - partner_straight)
        output["coordination"] = coordination(output["deviation_target"], output["deviation_partner"], eps)
    return output


COORDINATION_LABELS = ("beide rechts", "beide links", "nur einer weicht aus", "gegenläufig", "keiner weicht aus")


def coordination(target: np.ndarray, partner: np.ndarray, eps: float) -> np.ndarray:
    """Klassenindex in ``COORDINATION_LABELS`` je Zukunft (rechts = negative Abweichung)."""
    first = np.where(target < -eps, -1, np.where(target > eps, 1, 0))
    second = np.where(partner < -eps, -1, np.where(partner > eps, 1, 0))
    return np.select(
        [(first == -1) & (second == -1), (first == 1) & (second == 1),
         (first == 0) ^ (second == 0), first * second == -1],
        [0, 1, 2, 3], default=4,
    )


def share(values: np.ndarray, rng: np.random.Generator, draws: int = BOOTSTRAP_DRAWS,
          rows: np.ndarray | None = None) -> dict[str, Any]:
    """Anteil über alle Zukünfte; Intervall per Bootstrap über Wiederholungen (Zeilen).

    Bei einer einzigen Wiederholung gibt es kein Intervall: MoFlows Zukünfte einer
    Wiederholung entstehen gemeinsam und sind keine unabhängigen Ziehungen. ``rows`` sind vorab
    gezogene Stichproben [Ziehungen, Wiederholungen]; ohne sie zieht ``rng`` neue.
    """
    matrix = np.asarray(values, dtype=np.float64)
    result: dict[str, Any] = {"anteil": float(matrix.mean()), "anzahl": int(matrix.sum()), "von": int(matrix.size),
                              "intervall": None}
    if matrix.shape[0] >= 2:
        if rows is None:
            rows = rng.integers(0, matrix.shape[0], size=(draws, matrix.shape[0]))
        means = matrix.mean(axis=1)[rows].mean(axis=1)
        result["intervall"] = [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]
    return result


def dispersion_index(flags: np.ndarray) -> float | None:
    """Streuungsindex D einer Ja/Nein-Matrix [R,K]: Varianz der Zeilenanteile, geteilt durch die bei Münzwürfen.

    D ≈ 1: wie unabhängige Münzwürfe. D < 1: die K Zukünfte einer Wiederholung gleichen sich aus.
    D > 1: ganze Wiederholungen entscheiden im Block. Nicht definiert für K = 1, R = 1 und Anteil 0 oder 1.
    """
    matrix = np.asarray(flags, dtype=np.float64)
    repetitions, samples = matrix.shape
    mean = float(matrix.mean())
    if samples < 2 or repetitions < 2 or mean in (0.0, 1.0):
        return None
    return float(matrix.mean(axis=1).var(ddof=1)) / (mean * (1 - mean) / samples)


def outcome(evaluation: dict[str, np.ndarray], threshold: float) -> np.ndarray | None:
    """Ausgang je Zukunft: +1 rechts vorbei, -1 links vorbei, 0 Zusammenstoß, ``NOT_PASSED`` nicht vorbei.

    Zusammenstoß heißt: kleinster Abstand zu irgendeiner anderen Person unter der Schwelle; er
    hat Vorrang vor allem anderen.
    """
    if "side" not in evaluation or "d_min" not in evaluation:
        return None
    distance = evaluation.get("d_min_any", evaluation["d_min"])
    result = np.where(evaluation["passed"], evaluation["side"], float(NOT_PASSED))
    return np.where(distance < threshold, 0.0, result)


def summarize(evaluation: dict[str, np.ndarray], repetitions: int, samples: int,
              thresholds: list[float], threshold: float | None = None) -> dict[str, Any]:
    """Zusammenfassung über ``repetitions`` x ``samples`` Zukünfte (Zeilen = Wiederholungen).

    ``seite`` zählt nur die Vorbeigangsseite, auch wenn die beiden sich dabei fast berühren.
    ``ausgang`` (mit ``threshold``) teilt in rechts vorbei, links vorbei, Zusammenstoß und nicht
    vorbei; die vier Anteile ergeben zusammen eins. Index 0 und Streuungsindex beziehen sich auf
    die Seite.
    """
    rng = np.random.default_rng(0)
    shape = (repetitions, samples)
    summary: dict[str, Any] = {"wiederholungen": repetitions, "zukuenfte_je_wiederholung": samples}
    if "side" in evaluation:
        side = evaluation["side"].reshape(shape)
        right = side > 0
        summary["seite"] = {"rechts": share(right, rng), "links": share(side < 0, rng), "mitte": share(side == 0, rng)}
        result = None if threshold is None else outcome(evaluation, threshold)
        if result is not None:
            result = result.reshape(shape)
            summary["ausgang"] = {"rechts": share(result == 1, rng), "links": share(result == -1, rng),
                                  "zusammenstoss": share(result == 0, rng),
                                  "nicht_vorbei": share(result == NOT_PASSED, rng), "schwelle": float(threshold)}
        first = right[:, 0]
        low, high = binom.interval(0.95, repetitions, 0.5)
        summary["index0"] = {"rechts": int(first.sum()), "von": repetitions,
                             "bereich_bei_50_50": [int(low), int(high)]}
        if samples > 1 and repetitions > 1:
            summary["streuungsindex"] = dispersion_index(right)
    if "d_min" in evaluation:
        distance = evaluation["d_min"].reshape(shape)
        summary["kleinster_abstand"] = {"median": float(np.median(distance)),
                                        "q10": float(np.quantile(distance, 0.1)),
                                        "min": float(distance.min())}
    if "d_min_any" in evaluation:
        anyone = evaluation["d_min_any"].reshape(shape)
        summary["kollision"] = {f"{threshold:.2f}": share(anyone < threshold, rng) for threshold in thresholds}
        summary["kleinster_abstand_alle"] = {"median": float(np.median(anyone)), "min": float(anyone.min())}
    if "coordination" in evaluation:
        counts = np.bincount(evaluation["coordination"].astype(int), minlength=len(COORDINATION_LABELS))
        summary["koordination"] = {label: int(count) for label, count in zip(COORDINATION_LABELS, counts)}
    if "screen_lateral" in evaluation:
        screen = evaluation["screen_lateral"]
        reached = np.isfinite(screen)
        summary["schirm"] = {"erreicht": float(reached.mean()),
                             "median": float(np.median(screen[reached])) if reached.any() else None}
    if "end_lateral" in evaluation:
        end = evaluation["end_lateral"]
        summary["ende_seitlich"] = {"median": float(np.median(end)), "q10": float(np.quantile(end, 0.1)),
                                    "q90": float(np.quantile(end, 0.9))}
    return summary


def score_label(weights: np.ndarray) -> dict[str, Any]:
    """Kennzeichnung der Auswahlgewichte [R,K] eines Modells; die Tabelle selbst zählt alle Zukünfte gleich.

    ``art`` ist ``equal_draws`` (alle Gewichte gleich: unabhängige Rauschziehungen, es gibt keine
    „bestbewertete“ Zukunft) oder ``selection_weights`` (feste Köpfe mit gelernten Auswahlgewichten; das sind
    keine nachgewiesen kalibrierten Eintrittswahrscheinlichkeiten). ``gewicht_beste``: mittleres Gewicht der
    bestbewerteten Zukunft; ``wirksame_zukuenfte``: exp(Entropie), 1 = eine Zukunft trägt alles.
    """
    weights = np.asarray(weights, dtype=np.float64)
    if bool((weights.max(axis=1) - weights.min(axis=1) <= 1e-9).all()):
        return {"art": "equal_draws", "gewicht_beste": None, "wirksame_zukuenfte": None}
    entropy = -(weights * np.log(np.clip(weights, 1e-12, None))).sum(axis=1)
    return {"art": "selection_weights", "gewicht_beste": float(weights.max(axis=1).mean()),
            "wirksame_zukuenfte": float(np.exp(entropy).mean())}


def repetition_spread(ends: np.ndarray) -> dict[str, float | None]:
    """Wie stark sich Zukünfte zwischen Wiederholungen und innerhalb einer Wiederholung unterscheiden.

    ``ends`` [R,K,2] sind die Endpunkte der Zielperson. ``zwischen_wiederholungen``: Median über
    k des RMS-Abstands von Zukunft k zu ihrem Mittel über die Wiederholungen. Ist er viel kleiner
    als ``zwischen_zukuenften`` (Median über r der Streuung der K Zukünfte), liefern weitere
    Wiederholungen fast dieselben Zukünfte, und Intervalle über Wiederholungen werden zu schmal.
    """
    ends = np.asarray(ends, dtype=np.float64)
    between = None
    if ends.shape[0] >= 2:
        deviation = ends - ends.mean(axis=0, keepdims=True)
        between = float(np.median(np.sqrt((deviation ** 2).sum(-1).mean(axis=0))))
    within = None
    if ends.shape[1] >= 2:
        deviation = ends - ends.mean(axis=1, keepdims=True)
        within = float(np.median(np.sqrt((deviation ** 2).sum(-1).mean(axis=1))))
    return {"zwischen_wiederholungen": between, "zwischen_zukuenften": within}
