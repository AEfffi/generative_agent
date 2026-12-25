"""Befunde: Fehlerbilder einer Vorhersage, gemessen an dem, was in echten Bahnen vorkommt.

Jede Größe wird je Zukunft und Person berechnet. Als Maßstab dienen die echten Bahnen des
Trainingssplits (``RealBaseline``): Was dort nie oder fast nie vorkommt, ist bei einem Modell ein
Fehlerbild. Die Maßstäbe werden aus den Daten gemessen und nicht von Hand gesetzt:

- **Wand**: Echte Bahnen halten die Korridorwand nur dort ein, wo sie wirklich steht. Dieser
  x-Bereich wird gemessen (bei bi2009 etwa ±4 m; an den Enden ist der Korridor offen, dort
  laufen auch echte Personen außerhalb der Linie). Nur in diesem Bereich zählt ein Punkt hinter
  der Wand als Verletzung.
- **Umkehr / Stehenbleiben**: Anteil echter Gehender, die gegen ihre Laufrichtung zurückgehen
  oder am Ende stehen (beides bei bi2009 unter 0,01 %).
- **Ruckeln**: Beschleunigung (RMS über die Zukunft einer Person) über dem 99,9-%-Wert echter
  Bahnen. Zu glatte Bahnen zählen nicht als Fehler: Die echte Beschleunigung enthält
  Messrauschen und Schrittpendeln, die ein Modell nicht nachbilden muss.
- **Stehende laufen los**: Anteil der Stehenden, die sich in echten Daten mehr als ``DRIFT_M``
  bewegen. Gibt es weniger als ``MIN_STANDING`` Stehende (bei bi2009 sind es 2), gilt statt einer
  Rate der Maßstab „ein festes Hindernis bleibt stehen“.

Die Ampel (``ok`` / ``warn`` / ``fail``) ist eine Lesehilfe mit von Hand gesetzten Grenzen (siehe
Konstanten oben); maßgeblich sind die Anteile selbst.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .scene import STANDING_SPEED_MPS, Scene

DRIFT_M = 0.3  # von Hand gesetzt: stehende Personen, die weiter laufen, gelten nicht mehr als festes Hindernis
WALL_BIN_M = 0.25  # von Hand gesetzt: Rasterbreite, mit der die Wand in x abgetastet wird
WALL_TOLERANCE = 1e-3  # von Hand gesetzt: bis zu 0,1 % der echten Punkte hinter der Wandlinie gelten als Rauschen
WALL_MIN_POINTS = 200  # von Hand gesetzt: weniger echte Punkte in einem Raster sagen nichts über die Wand
MIN_STANDING = 30  # von Hand gesetzt: weniger Stehende in den Daten sind keine Rate, nur Einzelfälle
JERK_QUANTILE = 0.999  # von Hand gesetzt: Ruckeln = über dem Wert, den 99,9 % der echten Personen nicht erreichen
OK_SHARE = 0.01  # von Hand gesetzt: Anteil, bis zu dem die Ampel grün bleibt (oder echter Wert, falls größer)
WARN_SHARE = 0.10  # von Hand gesetzt: ab diesem Anteil ist die Ampel rot
SIDE_OK = 0.15  # von Hand gesetzt: so viel darf der Rechts-Anteil vom echten abweichen, bis die Ampel gelb wird
SIDE_WARN = 0.30  # von Hand gesetzt: ab diesem Abstand rot
DISTANCE_RATIO = 1.5  # von Hand gesetzt: Abstand zwischen 1/1,5 und 1,5 mal dem echten Median ist grün


@dataclass(frozen=True)
class RealBaseline:
    """Was in echten Bahnen vorkommt (Trainingssplit); alle Werte sind aus den Daten gemessen."""

    persons: int
    wall_y: tuple[float, float] | None  # Lage der beiden Wände (aus der Datensatz-Geometrie)
    wall_span: tuple[float, float] | None  # x-Bereich, in dem echte Bahnen die Wand nie überschreiten
    wall_clearance_m: float | None  # 0,1-%-Quantil des Wandabstands echter Punkte in diesem Bereich
    accel_median: float  # RMS-Beschleunigung einer echten Person-Zukunft: Median
    accel_limit: float  # und 99,9-%-Wert (Grenze für „Ruckeln“)
    reversal_rate: float
    stop_rate: float
    walkers: int
    standing: int
    start_rate: float | None  # Stehende, die sich in der Zukunft mehr als ``DRIFT_M`` bewegen (ab ``MIN_STANDING``)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def real_paths(scenes: list[dict[str, Any]]) -> np.ndarray:
    """Vollständige echte Bahnen [N, Vergangenheit + Zukunft, 2] (absolut) aller Personen mit lückenlosen Daten."""
    paths = []
    for scene in scenes:
        valid = scene["context_mask"].bool() & scene["past_valid_mask"].all(1) & scene["future_valid_mask"].all(1)
        if not valid.any():
            continue
        past = scene["past_traj_original_scale"][valid][..., :2].double().numpy()
        future = scene["fut_traj_original_scale"][valid].double().numpy() + past[:, -1:, :]
        paths.append(np.concatenate([past, future], axis=1))
    if not paths:
        raise ValueError("Keine Person mit vollständiger Vergangenheit und Zukunft im Datensatz")
    return np.concatenate(paths)


def measure_wall_span(paths: np.ndarray, wall_y: tuple[float, float]) -> tuple[float, float] | None:
    """Zusammenhängender x-Bereich um die Mitte, in dem (fast) kein echter Punkt hinter einer Wand liegt."""
    x, y = paths[..., 0].ravel(), paths[..., 1].ravel()
    outside = (y < wall_y[0]) | (y > wall_y[1])
    start = np.floor(x.min() / WALL_BIN_M) * WALL_BIN_M
    index = ((x - start) // WALL_BIN_M).astype(int)
    count = np.bincount(index)
    bad = np.bincount(index, weights=outside, minlength=len(count))
    fine = (count >= WALL_MIN_POINTS) & (bad <= WALL_TOLERANCE * count)
    center = int((np.median(x) - start) // WALL_BIN_M)
    if not fine[center]:
        return None
    low = high = center
    while low > 0 and fine[low - 1]:
        low -= 1
    while high + 1 < len(fine) and fine[high + 1]:
        high += 1
    return float(start + low * WALL_BIN_M), float(start + (high + 1) * WALL_BIN_M)


def acceleration_rms(track: np.ndarray, dt: float) -> np.ndarray:
    """RMS des Beschleunigungsbetrags [m/s²] über die Punkte ``track`` [..., T, 2] (T ≥ 3)."""
    acceleration = np.diff(track, n=2, axis=-2) / dt ** 2
    return np.sqrt((np.linalg.norm(acceleration, axis=-1) ** 2).mean(axis=-1))


def displacement_cosine(displacement: np.ndarray, heading: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(displacement, axis=-1) * np.linalg.norm(heading, axis=-1)
    return (displacement * heading).sum(-1) / np.maximum(norm, 1e-9)


def measure_baseline(scenes: list[dict[str, Any]], dt: float, past_frames: int,
                     walls: tuple[float, float, float, float] | None) -> RealBaseline:
    """Maßstäbe aus den echten Bahnen eines Splits (``scenes`` wie ``JuelichDataset.scenes``)."""
    paths = real_paths(scenes)
    past, anchor = paths[:, :past_frames], paths[:, past_frames - 1]
    future = paths[:, past_frames:]
    wall_y = None if walls is None else (float(walls[2]), float(walls[3]))
    span = clearance = None
    if wall_y is not None:
        span = measure_wall_span(paths, wall_y)
        if span is not None:
            points = future.reshape(-1, 2)
            inside = (points[:, 0] >= span[0]) & (points[:, 0] <= span[1])
            clearance = float(np.quantile(np.minimum(points[inside, 1] - wall_y[0], wall_y[1] - points[inside, 1]),
                                          0.001))
    rms = acceleration_rms(paths[:, past_frames - 1:], dt)
    speed_past = np.linalg.norm(np.diff(past, axis=1), axis=-1).mean(1) / dt
    walking = speed_past >= STANDING_SPEED_MPS
    cosine = displacement_cosine(future[:, -1] - anchor, past[:, -1] - past[:, 0])
    speed_end = np.linalg.norm(np.diff(paths[:, -4:], axis=1), axis=-1).mean(1) / dt  # letzte 3 Schritte
    standing = ~walking
    start_rate = None
    if standing.sum() >= MIN_STANDING:
        start_rate = float((np.linalg.norm(future[standing, -1] - anchor[standing], axis=-1) > DRIFT_M).mean())
    return RealBaseline(
        persons=len(paths), wall_y=wall_y, wall_span=span, wall_clearance_m=clearance,
        accel_median=float(np.median(rms)), accel_limit=float(np.quantile(rms, JERK_QUANTILE)),
        reversal_rate=float((cosine[walking] < 0).mean()), stop_rate=float((speed_end[walking] < STANDING_SPEED_MPS).mean()),
        walkers=int(walking.sum()), standing=int(standing.sum()), start_rate=start_rate,
    )


def person_flags(futures: np.ndarray, anchors: np.ndarray, scene: Scene, baseline: RealBaseline,
                 dt: float) -> dict[str, np.ndarray]:
    """Je Zukunft und Person [N, A] Ja/Nein für jedes Fehlerbild. ``futures`` [N,A,H,2], ``anchors`` [N,A,2]."""
    futures = np.asarray(futures, dtype=np.float64)
    anchors = np.asarray(anchors, dtype=np.float64)
    count, people = futures.shape[:2]
    velocity = np.array([[person.vx, person.vy] for person in scene.persons], dtype=np.float64)
    walking = np.array([not person.standing for person in scene.persons])
    tracks = np.concatenate([anchors[:, :, None, :], futures], axis=2)
    flags: dict[str, np.ndarray] = {}
    if baseline.wall_y is not None and baseline.wall_span is not None:
        x, y = futures[..., 0], futures[..., 1]
        inside = (x >= baseline.wall_span[0]) & (x <= baseline.wall_span[1])
        behind = np.maximum(baseline.wall_y[0] - y, y - baseline.wall_y[1])
        flags["wand"] = (inside & (behind > 0)).any(axis=-1)
        flags["wand_tiefe"] = np.where(inside, behind, 0.0).max(axis=-1).clip(min=0.0)
    cosine = displacement_cosine(futures[:, :, -1] - anchors, np.broadcast_to(velocity, (count, people, 2)))
    flags["umkehr"] = (cosine < 0) & walking
    speed_end = np.linalg.norm(np.diff(tracks[:, :, -4:], axis=2), axis=-1).mean(-1) / dt
    flags["stehen"] = (speed_end < STANDING_SPEED_MPS) & walking
    flags["ruckeln"] = (acceleration_rms(tracks, dt) > baseline.accel_limit) & walking
    flags["loslaufen"] = (np.linalg.norm(futures[:, :, -1] - anchors, axis=-1) > DRIFT_M) & ~walking
    return flags


CHECKS = (
    # id, Name, Erklärung
    ("wand", "Durch die Wand",
     "Mindestens ein Punkt der Bahn liegt hinter der Korridorwand, und zwar dort, wo echte Bahnen die Wand nie "
     "überschreiten. Die Modelle bekommen die Wand nicht als Eingabe; sie kennen sie nur aus den Daten."),
    ("umkehr", "Kehrt um",
     "Eine gehende Person läuft insgesamt entgegen ihrer bisherigen Richtung zurück. Echte Gehende tun das "
     "fast nie."),
    ("stehen", "Bleibt stehen",
     "Eine gehende Person steht am Ende der Vorhersage (Tempo der letzten 1,2 s unter der Stehgrenze). Echte "
     "Gehende bleiben in 4,8 s fast nie stehen."),
    ("ruckeln", "Ruckelt",
     "Beschleunigung (RMS über die Bahn) über dem 99,9-%-Wert echter Bahnen. Zu glatte Bahnen zählen nicht, "
     "weil echte Beschleunigung auch Messrauschen enthält."),
    ("loslaufen", "Stehende läuft los",
     "Eine stehende Person (Hindernis, Pfosten der Wand) bewegt sich in der Vorhersage um mehr als 30 cm. "
     "Für das Modell ist sie dann kein festes Hindernis."),
)


def status_for(share: float | None, real: float | None) -> str:
    """Ampel eines seltenen Ereignisses: grün bis ``max(OK_SHARE, echter Wert)``, rot ab ``WARN_SHARE``."""
    if share is None:
        return "info"
    if share <= max(OK_SHARE, real or 0.0):
        return "ok"
    return "warn" if share < WARN_SHARE else "fail"


def real_shares(baseline: RealBaseline) -> dict[str, float | None]:
    return {"wand": 0.0 if baseline.wall_span is not None else None, "umkehr": baseline.reversal_rate,
            "stehen": baseline.stop_rate, "ruckeln": 1 - JERK_QUANTILE, "loslaufen": baseline.start_rate}


def assess(futures: np.ndarray, anchors: np.ndarray, scene: Scene, baseline: RealBaseline, dt: float
           ) -> list[dict[str, Any]]:
    """Befunde einer Vorhersage: je Fehlerbild der Anteil der Zukünfte, Echtwert und Ampel.

    ``anteil``: nur die Zielperson. ``irgendwer``: mindestens eine betroffene Person der Szene (bei der
    Wand zählen auch die Pfosten). Ein Fehlerbild ohne passende Person (z. B. keine Stehenden) fehlt.
    """
    flags = person_flags(futures, anchors, scene, baseline, dt)
    target = scene.target
    walking = np.array([not person.standing for person in scene.persons])
    others_standing = ~walking & (np.arange(len(walking)) != target)
    applies = {"wand": np.ones(len(walking), dtype=bool), "umkehr": walking, "stehen": walking, "ruckeln": walking,
               "loslaufen": others_standing}
    real = real_shares(baseline)
    rows = []
    for name, label, explanation in CHECKS:
        row: dict[str, Any] = {"id": name, "name": label, "erklaerung": explanation, "echt": real[name]}
        if name not in flags:
            rows.append({**row, "anteil": None, "irgendwer": None, "status": "info",
                         "hinweis": "Der Datensatz hat keine Wand, die sich in den echten Bahnen zeigt."})
            continue
        mask = applies[name]
        if not mask.any():
            continue
        share_target = float(flags[name][:, target].mean()) if mask[target] else None
        share_any = float(flags[name][:, mask].any(axis=1).mean())
        row.update(anteil=share_target, irgendwer=share_any,
                   status=status_for(share_target if share_target is not None else share_any, real[name]))
        if name == "wand" and share_target:
            row["tiefe_median_m"] = float(np.median(flags["wand_tiefe"][:, target][flags["wand"][:, target]]))
        if name == "loslaufen":
            row["hinweis"] = (f"Echt: {baseline.standing} Stehende im Datensatz" if baseline.start_rate is not None
                              else f"Zu wenige Stehende in den Daten ({baseline.standing}); Maßstab: ein festes "
                                   "Hindernis bleibt stehen")
        rows.append(row)
    return rows


def encounter_findings(summary: dict[str, Any], reference: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Befunde der Begegnung (Zusammenstoß, Seitenwahl, Abstand) im Vergleich mit echten Begegnungen.

    Nur bei einer Szene mit Gegenüber und passender echter Vergleichszeile (``reference.compare``).
    """
    outcome = summary.get("ausgang")
    if outcome is None or not reference or not reference.get("anwendbar"):
        return []
    real = reference["ausgang"]
    rows = []
    collision = outcome["zusammenstoss"]["anteil"]
    real_collision = real["zusammenstoss"]
    bounds = real_collision.get("intervall")
    rows.append({
        "id": "kollision", "name": "Zusammenstoß", "anteil": collision, "irgendwer": None,
        "echt": real_collision["anteil"],
        "status": status_for(collision, bounds[1] if bounds else real_collision["anteil"]),
        "erklaerung": "Anteil der Zukünfte, in denen die Zielperson irgendeiner anderen Person näher kommt als die "
                      "Schwelle. Echt: Zusammenstoß nur mit dem Gegenüber.",
    })
    passes = outcome["rechts"]["anteil"] + outcome["links"]["anteil"]
    real_passes = real["rechts"]["anteil"] + real["links"]["anteil"]
    if passes > 0 and real_passes > 0:
        right, real_right = outcome["rechts"]["anteil"] / passes, real["rechts"]["anteil"] / real_passes
        gap = abs(right - real_right)
        rows.append({
            "id": "seitenwahl", "name": "Anteil rechts vorbei", "anteil": right, "irgendwer": None, "echt": real_right,
            "status": "ok" if gap <= SIDE_OK else ("warn" if gap <= SIDE_WARN else "fail"),
            "erklaerung": "Anteil, der rechts vorbeigeht, unter allen, die vorbeikommen. Echte Begegnungen weichen "
                          "etwa gleich oft nach links und rechts aus; ein großer Abstand zum echten Wert heißt, das "
                          "Modell hat eine feste Seite gelernt (gebrochene Spiegelsymmetrie).",
        })
    distance, real_distance = summary.get("kleinster_abstand"), reference.get("kleinster_abstand")
    if distance and real_distance and real_distance["median"] > 0:
        ratio = distance["median"] / real_distance["median"]
        rows.append({
            "id": "abstand", "name": "Abstand beim Vorbeigehen", "anteil": distance["median"], "irgendwer": None,
            "echt": real_distance["median"], "einheit": "m",
            "status": "ok" if 1 / DISTANCE_RATIO <= ratio <= DISTANCE_RATIO else "warn",
            "erklaerung": "Kleinster Abstand zum Gegenüber (Median). Viel größer als echt: übervorsichtig; viel "
                          "kleiner: Beinahe-Zusammenstöße.",
        })
    return rows
