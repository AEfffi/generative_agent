"""Szenen des Weltbaukastens: Personen, Vorlagen und Umwandlung ins Schema-v2-Format.

Eine Person ist durch ihren Ankerpunkt (letzter beobachteter Punkt) und eine konstante
Geschwindigkeit beschrieben. Die beobachteten Punkte liegen auf der Geraden davor;
stehende Personen haben Geschwindigkeit null. ``raw_scene`` erzeugt daraus ein
Roh-Szenen-Dict, das dieselbe Validierung und Aufbereitung durchläuft wie die echten
Szenen-Pickles (``_validated_scenes`` und ``_prepare_scene`` im Jülich-Loader).

Die Vorlagen lesen ihre Standardwerte aus ``WorldContext``: Tempo und Abstände sind im
Trainingssplit gemessen, Korridormitte und Breite kommen aus der Datensatzgeometrie.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Callable

import numpy as np

STANDING_SPEED_MPS = 0.1  # gleiche Grenze wie model_comparison.dataset_card
MAX_PERSONS = 64  # von Hand gesetzt: Schutz gegen versehentlich riesige Szenen
MAX_SPEED_MPS = 5.0  # von Hand gesetzt: Plausibilitätsgrenze für Eingaben


@dataclass(frozen=True)
class Person:
    label: str
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)

    @property
    def standing(self) -> bool:
        return self.speed < STANDING_SPEED_MPS


@dataclass(frozen=True)
class Scene:
    """``target`` ist die ausgewertete Person, ``partner`` ihr Gegenüber (oder keins).

    ``screen_distance`` legt den Schirm fest: eine Linie quer zur Laufrichtung der
    Zielperson, so weit vor ihrem Ankerpunkt. ``None`` heißt automatisch (dort, wo sie
    bei konstanter Geschwindigkeit dem Gegenüber am nächsten käme).
    """

    persons: tuple[Person, ...]
    target: int = 0
    partner: int | None = None
    screen_distance: float | None = None
    name: str = "eigene Szene"

    def __post_init__(self) -> None:
        if not 1 <= len(self.persons) <= MAX_PERSONS:
            raise ValueError(f"Eine Szene braucht 1 bis {MAX_PERSONS} Personen")
        for person in self.persons:
            values = (person.x, person.y, person.vx, person.vy)
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"Person {person.label}: Position und Geschwindigkeit müssen endlich sein")
            if person.speed > MAX_SPEED_MPS:
                raise ValueError(f"Person {person.label}: Tempo über {MAX_SPEED_MPS} m/s ist nicht plausibel")
        if not 0 <= self.target < len(self.persons):
            raise ValueError("Die Zielperson muss Teil der Szene sein")
        if self.partner is not None and (not 0 <= self.partner < len(self.persons) or self.partner == self.target):
            raise ValueError("Das Gegenüber muss eine andere Person der Szene sein")
        if self.screen_distance is not None and not (math.isfinite(self.screen_distance) and self.screen_distance > 0):
            raise ValueError("Der Schirmabstand muss positiv sein")


def scene_to_dict(scene: Scene) -> dict[str, Any]:
    return {
        "name": scene.name,
        "persons": [asdict(person) for person in scene.persons],
        "target": scene.target,
        "partner": scene.partner,
        "screen_distance": scene.screen_distance,
    }


def scene_from_dict(data: dict[str, Any]) -> Scene:
    persons = data.get("persons")
    if not isinstance(persons, list):
        raise ValueError("'persons' muss eine Liste sein")
    parsed = []
    for index, item in enumerate(persons):
        if not isinstance(item, dict):
            raise ValueError("Jede Person muss ein Objekt sein")
        parsed.append(Person(
            label=str(item.get("label") or f"P{index + 1}")[:12],
            x=float(item["x"]), y=float(item["y"]),
            vx=float(item.get("vx", 0.0)), vy=float(item.get("vy", 0.0)),
        ))
    partner = data.get("partner")
    screen = data.get("screen_distance")
    return Scene(
        persons=tuple(parsed),
        target=int(data.get("target", 0)),
        partner=None if partner is None else int(partner),
        screen_distance=None if screen is None else float(screen),
        name=str(data.get("name") or "eigene Szene")[:60],
    )


def past_track(person: Person, past_frames: int, dt: float) -> np.ndarray:
    """Beobachtete Punkte [P,2] auf der Geraden vor dem Anker, letzter Punkt = Anker."""
    t = np.arange(-(past_frames - 1), 1, dtype=np.float64) * dt
    return np.stack([person.x + person.vx * t, person.y + person.vy * t], axis=-1)


def raw_scene(
    scene: Scene,
    past_frames: int,
    future_frames: int,
    dt: float,
    *,
    keep: list[int] | None = None,
    past_noise: np.ndarray | None = None,
    scene_id: int = 0,
) -> dict[str, Any]:
    """Roh-Szenen-Dict im Schema v2.

    ``keep`` wählt Personen aus (Nullmessung: nur die Zielperson). ``past_noise`` [A,P,2]
    wird auf die beobachteten Punkte aller Personen addiert. ``agent_ids`` sind die
    Indizes in der Szene; der Loader sortiert nach ID, die Reihenfolge bleibt also erhalten.
    ``fut_traj`` ist ein Platzhalter mit konstanter Geschwindigkeit: Der Loader verlangt
    eine gültige Zukunft, kein Modell liest sie, und keine Auswertung verwendet sie.
    """
    indices = list(range(len(scene.persons))) if keep is None else sorted(set(keep))
    if not indices or any(not 0 <= index < len(scene.persons) for index in indices):
        raise ValueError("Ungültige Personenauswahl")
    past = np.stack([past_track(scene.persons[index], past_frames, dt) for index in indices])
    if past_noise is not None:
        noise = np.asarray(past_noise, dtype=np.float64)
        if noise.shape != (len(scene.persons), past_frames, 2):
            raise ValueError("past_noise muss die Form [A,P,2] der ganzen Szene haben")
        past = past + noise[indices]
    velocity = np.array([[scene.persons[index].vx, scene.persons[index].vy] for index in indices])
    steps = np.arange(1, future_frames + 1, dtype=np.float64) * dt
    future = past[:, -1:, :] + steps[None, :, None] * velocity[:, None, :]
    count = len(indices)
    return {
        "obs_traj": past.astype(np.float32),
        "fut_traj": future.astype(np.float32),
        "context_mask": np.ones(count, dtype=bool),
        "prediction_mask": np.ones(count, dtype=bool),
        "target_mask": np.ones(count, dtype=bool),
        "past_valid_mask": np.ones((count, past_frames), dtype=bool),
        "future_valid_mask": np.ones((count, future_frames), dtype=bool),
        "agent_ids": np.asarray(indices, dtype=np.int64),
        "scene_id": int(scene_id),
        "start_frame": 0,
        "recording_name": f"synthetic:{scene.name}",
    }


@dataclass(frozen=True)
class WorldContext:
    """Was die Vorlagen und Warnungen über den Datensatz wissen müssen.

    ``bounds`` ist der Bereich aller gültigen beobachteten Positionen im Trainingssplit
    (x_min, x_max, y_min, y_max); ``walls`` die Korridorwände, falls der Datensatz welche hat.
    ``track_noise_sigma`` ist das Eingangsrauschen je Koordinate, mit dem gerade künstliche
    Spuren im Mittel so stark von einer Geraden abweichen wie echte beobachtete Spuren.
    ``wall_span`` ist der gemessene x-Bereich, in dem die Wand in den echten Bahnen wirklich hält;
    außerhalb sind die Korridorenden offen (``findings.measure_wall_span``).
    """

    subset: str
    label: str
    dt: float
    past_frames: int
    future_frames: int
    bounds: tuple[float, float, float, float]
    walls: tuple[float, float, float, float] | None
    speed_median: float
    speed_p25: float
    speed_p95: float
    nn_p1: float
    nn_p5: float
    nn_median: float
    share_standing: float
    track_noise_sigma: float
    wall_span: tuple[float, float] | None = None  # x-Bereich, in dem echte Bahnen die Wand nie überschreiten

    @property
    def area(self) -> tuple[float, float, float, float]:
        return self.walls if self.walls is not None else self.bounds

    @property
    def center(self) -> tuple[float, float]:
        x_min, x_max, y_min, y_max = self.area
        return (x_min + x_max) / 2, (y_min + y_max) / 2

    @property
    def width(self) -> float:
        _, _, y_min, y_max = self.area
        return y_max - y_min

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "area": self.area, "center": self.center, "width": self.width}


@dataclass(frozen=True)
class Parameter:
    name: str
    label: str
    default: float | str
    minimum: float = 0.0
    maximum: float = 1.0
    step: float = 0.05
    unit: str = ""
    help: str = ""
    options: tuple[tuple[str, str], ...] | None = None

    def coerce(self, value: Any) -> float | str:
        if self.options is not None:
            allowed = {key for key, _ in self.options}
            text = str(value)
            if text not in allowed:
                raise ValueError(f"{self.label}: unbekannte Auswahl {text!r}")
            return text
        number = float(value)
        if not math.isfinite(number) or not self.minimum - 1e-9 <= number <= self.maximum + 1e-9:
            raise ValueError(f"{self.label}: {number} liegt außerhalb von {self.minimum} bis {self.maximum}")
        return number


@dataclass(frozen=True)
class Preset:
    name: str
    label: str
    description: str
    parameters: Callable[[WorldContext], tuple[Parameter, ...]]
    build: Callable[[WorldContext, dict[str, Any]], Scene]

    def spec(self, context: WorldContext) -> dict[str, Any]:
        return {"name": self.name, "label": self.label, "description": self.description,
                "parameters": [asdict(parameter) for parameter in self.parameters(context)]}

    def resolve(self, context: WorldContext, values: dict[str, Any] | None = None) -> dict[str, Any]:
        """Alle Parameter der Vorlage: die angegebenen Werte (geprüft), sonst die Standardwerte."""
        values = values or {}
        return {parameter.name: parameter.coerce(values.get(parameter.name, parameter.default))
                for parameter in self.parameters(context)}

    def make(self, context: WorldContext, values: dict[str, Any] | None = None) -> Scene:
        return self.build(context, self.resolve(context, values))


def _speed(context: WorldContext, name: str = "v", label: str = "Tempo", default: float | None = None) -> Parameter:
    value = context.speed_median if default is None else default
    return Parameter(name, label, round(value, 2), 0.2, 2.0, 0.05, "m/s",
                     "Standard: Median der gehenden Personen im Trainingssplit")


def _t_star(default: float = 2.0, label: str = "Zeit bis zur Begegnung") -> Parameter:
    return Parameter("t_star", label, default, 0.5, 4.5, 0.1, "s",
                     "Ohne Ausweichen träfen sie sich nach dieser Zeit (Vorhersage reicht 4,8 s)")


def _offset() -> Parameter:
    return Parameter("b", "Seitlicher Versatz b", 0.0, -1.5, 1.5, 0.05, "m",
                     "Positiv: das Gegenüber ist aus Sicht von A nach links versetzt")


def _position(context: WorldContext) -> tuple[Parameter, Parameter]:
    x_min, x_max, y_min, y_max = context.area
    x_c, y_c = context.center
    return (
        Parameter("x_c", "Begegnungsort x", round(x_c, 2), round(x_min, 2), round(x_max, 2), 0.05, "m"),
        Parameter("y_c", "Begegnungsort y", round(y_c, 2), round(y_min, 2), round(y_max, 2), 0.05, "m",
                  "Standard: Korridormitte"),
    )


def _frontal_parameters(context: WorldContext) -> tuple[Parameter, ...]:
    return (_speed(context), _t_star(), _offset(), *_position(context))


def _frontal(context: WorldContext, p: dict[str, Any]) -> Scene:
    half = p["v"] * p["t_star"]
    return Scene(
        persons=(Person("A", p["x_c"] - half, p["y_c"] - p["b"] / 2, p["v"], 0.0),
                 Person("B", p["x_c"] + half, p["y_c"] + p["b"] / 2, -p["v"], 0.0)),
        target=0, partner=1, name="frontal",
    )


def _alone_parameters(context: WorldContext) -> tuple[Parameter, ...]:
    x_param, y_param = _position(context)
    return (_speed(context), _t_star(label="Zeit bis zum Begegnungsort"), x_param, y_param)


def _alone(context: WorldContext, p: dict[str, Any]) -> Scene:
    return Scene(persons=(Person("A", p["x_c"] - p["v"] * p["t_star"], p["y_c"], p["v"], 0.0),),
                 target=0, partner=None, name="einzeln")


def _standing(context: WorldContext, p: dict[str, Any]) -> Scene:
    return Scene(
        persons=(Person("A", p["x_c"] - p["v"] * p["t_star"], p["y_c"] - p["b"] / 2, p["v"], 0.0),
                 Person("C", p["x_c"], p["y_c"] + p["b"] / 2)),
        target=0, partner=1, name="stehende Person",
    )


def _overtake_parameters(context: WorldContext) -> tuple[Parameter, ...]:
    return (
        _speed(context, "v", "Tempo A (hinten)", context.speed_median),
        _speed(context, "v_c", "Tempo C (vorne, langsam)", context.speed_p25),
        _t_star(label="Zeit bis zum Auflaufen"), _offset(), *_position(context),
    )


def _overtake(context: WorldContext, p: dict[str, Any]) -> Scene:
    if p["v"] <= p["v_c"] + 1e-6:
        raise ValueError("Zum Überholen muss A schneller sein als C")
    gap = (p["v"] - p["v_c"]) * p["t_star"]
    return Scene(
        persons=(Person("A", p["x_c"] - gap, p["y_c"] - p["b"] / 2, p["v"], 0.0),
                 Person("C", p["x_c"], p["y_c"] + p["b"] / 2, p["v_c"], 0.0)),
        target=0, partner=1, name="überholen",
    )


GAP_CHOICES = (
    ("beide", "beide Lücken (Doppelspalt)"),
    ("links", "nur die linke Lücke (aus Sicht von A)"),
    ("rechts", "nur die rechte Lücke (aus Sicht von A)"),
    ("mitte", "eine Lücke in der Mitte (Engstelle)"),
)


WALL_MARGIN_M = 0.2  # von Hand gesetzt: halbe Schulterbreite, so nah steht die äußerste Person an der Wand


def _slit_parameters(context: WorldContext) -> tuple[Parameter, ...]:
    x_param, y_param = _position(context)
    width = context.width
    return (
        _speed(context), _t_star(label="Zeit bis zur Wand"),
        Parameter("gaps", "Offene Lücken", "beide", options=GAP_CHOICES),
        Parameter("gap_width", "Lückenbreite", 1.0, 0.4, round(width, 2), 0.05, "m",
                  "Mitte zu Mitte der beiden Personen, die die Lücke begrenzen (von Hand gesetzt)"),
        Parameter("gap_separation", "Abstand der Lückenmitten", round(width / 2, 2), 0.4, round(width, 2), 0.05, "m"),
        Parameter("spacing", "Größter Abstand in der Wand", round(context.nn_median, 2), 0.3, 1.5, 0.01, "m",
                  "Standard: Median des Abstands zum nächsten Nachbarn im Trainingssplit"),
        Parameter("x_c", "Wand bei x", x_param.default, x_param.minimum, x_param.maximum, 0.05, "m"),
        Parameter("y_c", "Mitte der Anordnung y", y_param.default, y_param.minimum, y_param.maximum, 0.05, "m"),
    )


def _fill_segment(low: float, high: float, spacing: float) -> list[float]:
    """Personen gleichmäßig von ``low`` bis ``high`` (beide Enden besetzt), Abstand höchstens ``spacing``."""
    if high - low < 1e-9:
        return [low]
    count = max(1, math.ceil((high - low) / spacing - 1e-9))
    return [low + (high - low) * index / count for index in range(count + 1)]


def wall_positions(y_min: float, y_max: float, centers: tuple[float, ...], gap_width: float,
                   spacing: float) -> list[float]:
    """y-Positionen einer Wand aus Personen zwischen den Korridorwänden mit Lücken.

    Jede Lücke ist von Mitte zu Mitte der begrenzenden Personen genau ``gap_width`` breit.
    Liegen die Lücken symmetrisch zur Korridormitte, ist auch die Wand symmetrisch. Ein Stück
    zwischen Korridorwand und Lücke, das kürzer als ``spacing / 2`` ist, bekommt nur eine Person
    an der Lückenkante: Der Rest bis zur Wand ist zu schmal zum Durchgehen, und zwei Personen
    so dicht nebeneinander kämen in den Trainingsdaten praktisch nie vor.
    """
    lower, upper = y_min + WALL_MARGIN_M, y_max - WALL_MARGIN_M
    segments = [(lower, upper)]
    for center in sorted(centers):
        low, high = center - gap_width / 2, center + gap_width / 2
        next_segments = []
        for start, end in segments:
            if high <= start or low >= end:
                next_segments.append((start, end))
                continue
            if low > start:
                next_segments.append((start, low))
            if high < end:
                next_segments.append((high, end))
        segments = next_segments
    positions = []
    for start, end in segments:
        at_lower, at_upper = math.isclose(start, lower), math.isclose(end, upper)
        if end - start < spacing / 2 and at_lower != at_upper:
            positions.append(end if at_lower else start)
        else:
            positions.extend(_fill_segment(start, end, spacing))
    return sorted(set(round(y, 6) for y in positions))


def slit_gap_centers(p: dict[str, Any]) -> dict[str, tuple[float, ...]]:
    """y-Mitten der offenen Lücken je Auswahl ``gaps``; links ist positives y (A geht in Richtung +x)."""
    half = p["gap_separation"] / 2
    return {"beide": (p["y_c"] + half, p["y_c"] - half), "links": (p["y_c"] + half,),
            "rechts": (p["y_c"] - half,), "mitte": (p["y_c"],)}


def _slit(context: WorldContext, p: dict[str, Any]) -> Scene:
    _, _, y_min, y_max = context.area
    y_c = p["y_c"]
    centers = slit_gap_centers(p)[p["gaps"]]
    wall = wall_positions(y_min, y_max, centers, p["gap_width"], p["spacing"])
    walker = Person("A", p["x_c"] - p["v"] * p["t_star"], y_c, p["v"], 0.0)
    posts = tuple(Person(f"W{index + 1}", p["x_c"], y) for index, y in enumerate(wall))
    persons = (walker, *posts)
    partner = None
    if posts and p["gaps"] != "mitte":
        nearest = min(range(len(posts)), key=lambda index: abs(posts[index].y - y_c))
        partner = 1 + nearest
    return Scene(persons=persons, target=0, partner=partner,
                 screen_distance=p["v"] * p["t_star"] + 0.5, name=f"Wand ({p['gaps']})")


PRESETS: dict[str, Preset] = {
    preset.name: preset
    for preset in (
        Preset("frontal", "Frontal (Grundfall)",
               "Zwei Personen laufen genau aufeinander zu; mit b seitlich versetzt.",
               _frontal_parameters, _frontal),
        Preset("einzeln", "Person allein (Nullmessung)",
               "Nur A, wie der Strahl ohne Spalt: zeigt die Streuung ohne Gegenüber.",
               _alone_parameters, _alone),
        Preset("stehend", "Stehende Person",
               "A läuft auf eine stehende Person C zu (das einzige Hindernis, das die Modelle kennen).",
               _frontal_parameters, _standing),
        Preset("ueberholen", "Überholen",
               "A holt einen langsameren Vordermann C ein; links oder rechts vorbei.",
               _overtake_parameters, _overtake),
        Preset("wand", "Wand mit Lücken (Doppelspalt)",
               "Eine Reihe stehender Personen quer zum Korridor mit einer oder zwei Lücken.",
               _slit_parameters, _slit),
    )
}


def scene_warnings(scene: Scene, context: WorldContext) -> list[str]:
    """Hinweise, wo eine Szene außerhalb dessen liegt, was die Trainingsdaten zeigen."""
    warnings = []
    x_min, x_max, y_min, y_max = context.bounds
    for person in scene.persons:
        track = past_track(person, context.past_frames, context.dt)
        if (track[:, 0].min() < x_min or track[:, 0].max() > x_max
                or track[:, 1].min() < y_min or track[:, 1].max() > y_max):
            warnings.append(f"{person.label}: beobachtete Punkte liegen außerhalb des Bereichs der Trainingsdaten")
        if not person.standing and person.speed > context.speed_p95:
            warnings.append(f"{person.label}: schneller als 95 % der gehenden Personen im Training "
                            f"({person.speed:.2f} gegen {context.speed_p95:.2f} m/s)")
    if any(person.standing for person in scene.persons) and context.share_standing < 0.01:
        warnings.append(f"Stehende Personen sind in den Trainingsdaten selten "
                        f"({100 * context.share_standing:.1f} % der Schritte); Ergebnisse vorsichtig deuten")
    anchors = np.array([[person.x, person.y] for person in scene.persons])
    if len(anchors) > 1:
        distance = np.linalg.norm(anchors[:, None] - anchors[None], axis=-1)
        np.fill_diagonal(distance, np.inf)
        if distance.min() < context.nn_p1:
            warnings.append(f"Zwei Personen stehen am Anker näher als in 99 % der Trainingsdaten "
                            f"({distance.min():.2f} m)")
    if scene.persons[scene.target].standing:
        warnings.append("Die Zielperson steht: Vorbeigangsseite und Schirm sind dann nicht definiert")
    return warnings
