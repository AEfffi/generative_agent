"""Echte Begegnungen als Vergleich für eine Weltbaukasten-Szene (letzte Zeile der Ergebnistabelle).

Grundlage ist die Messung aus Phase 2 des Doppelspalt-Tests (``model_comparison.encounter_reference``):
echte Frontalbegegnungen im Trainingssplit, je Personenpaar ein Fenster, Kriterium wie
``run.select_scene``. Zum Vergleich zählen die Begegnungen, deren seitlicher Versatz b am Anker
nah am b der Szene liegt. Ausgang, Seite und kleinster Abstand sind wie bei den Modellen gemessen
(``metrics``), mit dem Gegenüber als einziger anderer Person.

Nicht angeglichen sind Ort im Korridor, Tempo und Gedränge; fast jede echte Begegnung hat eine
dritte Person in der Nähe.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from model_comparison.encounter_reference import (
    CLOSEST_M,
    OPPOSITE_COS,
    OUTCOMES,
    approach_geometry,
    cluster_interval,
    lateral_offset,
    measure_encounters,
    quantiles,
)

from .metrics import outcome
from .scene import Scene

WINDOW_M = 0.05  # von Hand gesetzt: b der Szene ± 5 cm, klein gegen die gemessene Entscheidungsbreite w ≈ 0,14 m
SEED = 0  # fester Seed: dieselbe Szene ergibt denselben Bootstrap-Bereich


def scene_encounter(scene: Scene, horizon_s: float) -> dict[str, Any]:
    """Versatz b und TTC der Szene, wenn sie nach dem Kriterium der echten Begegnungen eine ist.

    Sonst steht in ``grund``, warum nicht. Die Personen der Szene gehen geradlinig; ihre
    Geschwindigkeit ist damit auch die Steigung der Ausgleichsgeraden, mit der die echten
    Begegnungen gemessen sind.
    """
    if scene.partner is None:
        return {"grund": "Die Szene hat kein Gegenüber."}
    pair = (scene.persons[scene.target], scene.persons[scene.partner])
    standing = [person.label for person in pair if person.standing]
    if standing:
        return {"grund": f"{' und '.join(standing)} steht; gezählt sind nur Begegnungen, bei denen beide "
                         "aufeinander zugehen."}
    anchors = np.array([[person.x, person.y] for person in pair])
    velocity = np.array([[person.vx, person.vy] for person in pair])
    approach, ttc, closest, cosine = (float(value[0, 1]) for value in approach_geometry(anchors, velocity)[:4])
    if cosine >= OPPOSITE_COS:
        return {"grund": f"Gezählt sind nur Begegnungen von vorn (Kosinus der Laufrichtungen unter {OPPOSITE_COS:g}); "
                         f"in der Szene ist er {cosine:.2f}."}
    if approach >= 0:
        return {"grund": "A und das Gegenüber gehen auseinander."}
    if ttc > horizon_s:
        return {"grund": f"Auf gerader Linie träfen sie sich erst nach {ttc:.1f} s, nach dem Vorhersagehorizont "
                         f"von {horizon_s:.1f} s."}
    if closest > CLOSEST_M:
        return {"grund": f"Auf gerader Linie kämen sie sich nur auf {closest:.2f} m nahe; echte Begegnungen sind "
                         f"bis {CLOSEST_M:g} m gezählt."}
    return {"b_m": lateral_offset(anchors, velocity)[1], "ttc_s": ttc}


@dataclass(frozen=True, eq=False)
class EncounterReference:
    """Echte Begegnungen eines Splits: je Begegnung Versatz b, Seite, vorbei, kleinster Abstand, TTC, Aufnahme."""

    label: str
    offset: np.ndarray
    side: np.ndarray
    passed: np.ndarray
    d_min: np.ndarray
    ttc: np.ndarray
    recording: np.ndarray

    @classmethod
    def from_records(cls, records: list[dict[str, Any]], label: str) -> EncounterReference:
        def column(key: str, dtype: Any = np.float64) -> np.ndarray:
            return np.array([record[key] for record in records], dtype=dtype)

        return cls(label, column("b_m"), column("seite"), column("vorbei", bool), column("d_min_m"),
                   column("ttc_s"), column("aufnahme", str))

    @classmethod
    def measure(cls, scenes: list[dict[str, Any]], dt: float, past_frames: int, future_frames: int,
                label: str) -> EncounterReference:
        return cls.from_records(measure_encounters(scenes, dt, past_frames, future_frames, extras=False), label)

    def compare(self, scene: Scene, threshold: float, horizon_s: float) -> dict[str, Any]:
        """Echte Begegnungen mit fast demselben Versatz b wie die Szene; Ausgang mit ``threshold``.

        Die Anteile haben dieselben Schlüssel wie bei den Modellen. Das Intervall ist hier ein
        Bootstrap über Aufnahmen, weil Fälle aus derselben Aufnahme zusammenhängen.
        """
        result: dict[str, Any] = {"quelle": self.label, "fenster_m": WINDOW_M}
        geometry = scene_encounter(scene, horizon_s)
        if "grund" in geometry:
            return {**result, "anwendbar": False, **geometry}
        mask = np.abs(self.offset - geometry["b_m"]) <= WINDOW_M
        if not mask.any():
            return {**result, "anwendbar": False,
                    "grund": f"Keine echte Begegnung mit b = {geometry['b_m']:+.2f} ± {WINDOW_M:g} m."}
        side, recording, distance = self.side[mask], self.recording[mask], self.d_min[mask]
        codes = outcome({"side": side, "passed": self.passed[mask], "d_min": distance}, threshold)
        names = np.unique(recording)
        rng = np.random.default_rng(SEED)

        def share(flags: np.ndarray) -> dict[str, Any]:
            return {"anteil": float(flags.mean()), "anzahl": int(flags.sum()), "von": int(flags.size),
                    "intervall": cluster_interval([flags[recording == name] for name in names], rng)}

        ttc = quantiles(self.ttc[mask])
        hints = []
        if not ttc["q10"] <= geometry["ttc_s"] <= ttc["q90"]:
            hints.append(f"Die Szene trifft sich nach {geometry['ttc_s']:.1f} s, die echten Begegnungen meist nach "
                         f"{ttc['q10']:.1f} bis {ttc['q90']:.1f} s (10–90 %). Der Vergleich ist dann nur grob.")
        if len(scene.persons) > 2:
            hints.append("Die Szene hat weitere Personen. Bei den echten Begegnungen zählt ein Zusammenstoß nur mit "
                         "dem Gegenüber; dritte Personen sind dort fast immer in der Nähe, stehen aber anders.")
        return {
            **result, "anwendbar": True, **geometry, "begegnungen": int(mask.sum()), "aufnahmen": len(names),
            "ausgang": {**{name: share(codes == code) for name, code in OUTCOMES}, "schwelle": float(threshold)},
            "seite": {"rechts": share(side > 0), "links": share(side < 0)},
            "kleinster_abstand": {"median": float(np.median(distance)), "q10": float(np.quantile(distance, 0.1)),
                                  "min": float(distance.min())},
            "ttc_echt_s": ttc, "hinweise": hints,
        }
