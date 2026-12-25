"""Kreuzungsansicht der Aufnahme F/2 und eine editierbare 90°-Begegnung.

Die Karte stammt aus `experiments.crossing90.presentation_map.compute_map_spec`
für Szene 1585. Die Histogrammachsen sind x, dann y, in Weltkoordinaten.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .scene import PRESETS, Parameter, Person, Preset, Scene, WorldContext, _speed, _t_star

_MAP_FILE = Path(__file__).with_name("maps") / "crossing_90_f_2.json"


def crossing_geometry() -> dict[str, Any]:
    """Gemessene Aufenthaltsdichte, Kartenausschnitt und Referenz aus Trainingsspuren."""
    return json.loads(_MAP_FILE.read_text(encoding="utf-8"))


def _crossing_parameters(context: WorldContext) -> tuple[Parameter, ...]:
    geometry = crossing_geometry()
    x_min, x_max, y_min, y_max = geometry["view_bounds"]
    x, y = geometry["central_reference_m"]
    return (
        _speed(context),
        _t_star(),
        Parameter("x_c", "Begegnungsort x", round(x, 2), x_min, x_max, 0.01, "m",
                  "Standard aus den beobachteten Flüssen der Variante F"),
        Parameter("y_c", "Begegnungsort y", round(y, 2), y_min, y_max, 0.01, "m",
                  "Standard aus den beobachteten Flüssen der Variante F"),
    )


def _crossing_scene(context: WorldContext, values: dict[str, Any]) -> Scene:
    # Die Laufrichtungen folgen den beiden Zuflüssen des Beispiels F/2.
    speed = values["v"]
    distance = speed * values["t_star"]
    x, y = values["x_c"], values["y_c"]
    return Scene(
        persons=(Person("A", x + distance, y, -speed, 0.0), Person("B", x, y + distance, 0.0, -speed)),
        target=0,
        partner=1,
        name="90°-Begegnung",
    )


CROSSING_PRESETS = {
    "crossing90": Preset("crossing90", "90°-Begegnung",
                         "A nähert sich von rechts, B von oben. Bei gleichbleibendem Tempo treffen sie sich am Begegnungsort.",
                         _crossing_parameters, _crossing_scene),
    **PRESETS,
}
