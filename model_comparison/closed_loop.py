"""MoFlow im geschlossenen Kreis: planen, die ersten Schritte gehen, neu planen (Auftrag 4).

Bauanleitung und Begründungen: ``docs/Bauanleitung_geschlossener_Kreis_2026-11-16.md``.

Offen plant MoFlow 12 Schritte für alle Personen auf einmal. Hier plant es, alle Personen gehen gleichzeitig die
ersten ``k`` Schritte ihres Plans, dann plant es aus der neuen Lage neu, bis 12 Schritte gegangen sind. Die
Gewichte bleiben fest; neu ist nur, wie die Vorhersage benutzt wird. Mit ``k = 12`` ist es genau die offene
Vorhersage.

* ``advance_raw`` schiebt eine Rohszene (Schema v2) um die gegangenen Schritte weiter. Danach läuft sie durch
  denselben Eingabeweg wie jede echte Szene (``ModelSuite.batches_from_raw``).
* ``rollout`` ist der Kreis für eine Szene und mehrere Welten: Welt j geht in jeder Runde die j-te Zukunft.
* ``SuitePredictor`` macht aus einem Modell der ``ModelSuite`` eine Vorhersage ``(raw, seed) -> [K,A,H,2]``,
  auf Wunsch mit aufgezeichnetem oder abgespieltem Rauschband (``thinning_run.Noise``).
* ``run_closed`` ist ``ModelSuite.run_scored`` im geschlossenen Kreis (Weltbaukasten).

Festlegungen (Abschnitt 3 der Bauanleitung): Personenmenge fest ab dem Anker, alle rücken gleichzeitig vor, eine
Ziehung je Welt durchgehend (nie mitteln, nie nach der echten Bahn wählen), Rauschen fest (derselbe Seed in jeder
Runde) oder als Gegenprobe frisch.
"""
from __future__ import annotations

from typing import Any, Callable, Iterable

import numpy as np

FRESH_SEED_STEP = 100_000  # von Hand gesetzt: frisches Rauschen in Runde r mit Seed + r · 100 000


def advance_raw(raw: dict[str, Any], executed: np.ndarray) -> dict[str, Any]:
    """Rohszene (Schema v2) um s = ``executed.shape[1]`` Schritte vorschieben.

    ``executed`` [A,s,2] in Metern, Zeilen wie ``raw``. Personen, Reihenfolge, ``context_mask`` und
    ``prediction_mask`` bleiben; ``raw`` selbst wird nicht verändert.

    * Die ältesten s Punkte fallen weg, die s gegangenen kommen hinten dazu (wie ``advance`` der Policy).
    * ``past_valid_mask`` wird mitgeschoben, hinten kommt s-mal True dazu (lückenloses Ende, wie der Loader will).
    * Die Zukunft ist ein Platzhalter (konstante Geschwindigkeit ab dem neuen Anker, Maske voll); kein Modell liest
      sie. Endlich muss sie sein, sonst lehnt der Loader die Szene ab.
    * ``target_mask`` = volle Vergangenheit: Der Loader verlangt ``target_mask == volle Vergangenheit & volle
      Zukunft`` (``_validated_scenes``). Ohne das bricht er ab, sobald jemand mit kurzer Vergangenheit eine volle
      bekommt.
    """
    executed = np.asarray(executed)
    obs = np.asarray(raw["obs_traj"])
    if executed.ndim != 3 or executed.shape[0] != obs.shape[0] or executed.shape[2] != 2:
        raise ValueError(f"executed muss die Form [A,s,2] mit A={obs.shape[0]} haben, nicht {executed.shape}")
    steps = executed.shape[1]
    if not 1 <= steps <= obs.shape[1]:
        raise ValueError(f"1 <= s <= {obs.shape[1]} Vergangenheitspunkte, nicht s={steps}")
    if not np.isfinite(executed).all():
        raise ValueError("Gegangene Schritte müssen endlich sein")
    out = dict(raw)
    out["obs_traj"] = np.concatenate([obs[:, steps:], executed.astype(obs.dtype)], axis=1)
    valid = np.asarray(raw["past_valid_mask"])
    out["past_valid_mask"] = np.concatenate([valid[:, steps:], np.ones((len(obs), steps), dtype=valid.dtype)], axis=1)
    future = np.asarray(raw["fut_traj"])
    last, previous = out["obs_traj"][:, -1].astype(np.float64), out["obs_traj"][:, -2].astype(np.float64)
    ahead = np.arange(1, future.shape[1] + 1, dtype=np.float64)[None, :, None]
    out["fut_traj"] = (last[:, None] + (last - previous)[:, None] * ahead).astype(future.dtype)
    out["future_valid_mask"] = np.ones(np.asarray(raw["future_valid_mask"]).shape, dtype=bool)
    out["target_mask"] = np.asarray(out["past_valid_mask"], dtype=bool).all(axis=1)
    out["start_frame"] = int(raw["start_frame"]) + steps
    return out


def fixed_seed(seed: int) -> Callable[[int], int]:
    """Rauschen fest: jede Runde mit demselben Seed (bei fester Personenzahl dasselbe Rauschband)."""
    return lambda round_: int(seed)


def fresh_seed(seed: int) -> Callable[[int], int]:
    """Rauschen frisch: Runde r mit Seed + r · FRESH_SEED_STEP (Runde 0 wie offen)."""
    return lambda round_: int(seed) + FRESH_SEED_STEP * int(round_)


def _checked(future: np.ndarray, persons: int, horizon: int) -> np.ndarray:
    future = np.asarray(future, dtype=np.float64)
    if future.ndim != 4 or future.shape[1:] != (persons, horizon, 2) or not np.isfinite(future).all():
        raise ValueError(f"Vorhersage der Form [K,{persons},{horizon},2] erwartet, nicht {future.shape}")
    return future


def rollout(raw0: dict[str, Any], predict: Callable[[dict[str, Any], int], np.ndarray], *, k: int,
            worlds: Iterable[int], seed_of_round: Callable[[int], int], horizon: int = 12,
            first: np.ndarray | None = None) -> tuple[np.ndarray, list[list[np.ndarray]]]:
    """Geschlossener Kreis für eine Szene. ``predict(raw, seed) -> [K,A,H,2]`` in Metern (absolute Lage).

    Je Welt j wird in jeder Runde die j-te Zukunft genommen und davon die ersten min(k, Rest) Schritte gegangen.
    Runde 0 ist für alle Welten derselbe Aufruf; ``first`` bringt ihn mit, wenn er schon gerechnet ist.
    Rückgabe: Bahnen [J,A,horizon,2] und je Welt die Pläne der Runden (je [A,H,2]).
    """
    if not 1 <= k <= horizon:
        raise ValueError(f"1 <= k <= {horizon}, nicht k={k}")
    persons = len(np.asarray(raw0["agent_ids"]).reshape(-1))
    future0 = _checked(predict(raw0, seed_of_round(0)) if first is None else first, persons, horizon)
    tracks, plans = [], []
    for world in worlds:
        if not 0 <= int(world) < future0.shape[0]:
            raise ValueError(f"Welt {world} gibt es nicht (K={future0.shape[0]})")
        raw, done, round_, walked, kept, future = raw0, 0, 0, [], [], future0
        while True:
            plan = future[int(world)]
            step = min(k, horizon - done)
            walked.append(plan[:, :step])
            kept.append(plan)
            done += step
            if done >= horizon:
                break
            raw = advance_raw(raw, plan[:, :step])
            round_ += 1
            future = _checked(predict(raw, seed_of_round(round_)), persons, horizon)
        tracks.append(np.concatenate(walked, axis=1))
        plans.append(kept)
    return np.stack(tracks), plans


def replan_change(plans: list[np.ndarray], k: int) -> np.ndarray:
    """Wie stark sich der Plan beim Umplanen ändert [A], in Metern.

    Plan r sagt für den ersten Schritt von Plan r+1 den Punkt ``plan_r[:, k]`` voraus; gemittelt wird
    ``|plan_r[:, k] − plan_{r+1}[:, 0]|`` über die Runden. Mit nur einem Plan (offen) NaN.
    """
    if len(plans) < 2:
        return np.full(plans[0].shape[0], np.nan)
    return np.mean([np.linalg.norm(old[:, k] - new[:, 0], axis=-1) for old, new in zip(plans[:-1], plans[1:])], axis=0)


class SuitePredictor:
    """Vorhersage [K,A,H,2] in Metern aus einer Rohszene, über denselben Eingabeweg wie jede echte Szene.

    ``tape``/``keep``: Rauschband aus der gemeinsamen Szene abspielen, jede behaltene Person bekommt ihre Zeile
    (``thinning_run.Noise``; bei festem Rauschen in jeder Runde dasselbe Band). ``record``: das Band jedes
    Aufrufs aufzeichnen (``last_tape``). Jede Runde wird geprüft, dass der Loader die Personen nicht umsortiert.
    """

    def __init__(self, suite, key: str, *, tape: list | None = None, keep: np.ndarray | None = None,
                 record: bool = False):
        if key not in suite.models:
            raise ValueError(f"Modell {key} ist nicht geladen")
        if record and tape is not None:
            raise ValueError("Entweder aufzeichnen oder abspielen")
        self.suite, self.key, self.tape, self.keep, self.record = suite, key, tape, keep, record
        self.cfg_keys = {key} if key.startswith("moflow_") else {"base"}
        self.batches: dict | None = None
        self.last_tape: list | None = None
        self.calls = 0

    def __call__(self, raw: dict[str, Any], seed: int) -> np.ndarray:
        batches = self.suite.batches_from_raw(raw, self.cfg_keys)
        order = np.asarray(batches[min(self.cfg_keys)][1]["agent_ids"]).reshape(-1)
        if not np.array_equal(order, np.asarray(raw["agent_ids"]).reshape(-1)):
            raise RuntimeError("Der Loader hat die Personen umsortiert; Zeilen passen nicht mehr zur Rohszene")
        self.batches = batches
        self.calls += 1
        if self.tape is None and not self.record:
            return self.suite._predict(self.key, batches, int(seed))
        from model_comparison.thinning_run import Noise

        with Noise(self.tape, self.keep) as noise:
            output = self.suite._predict(self.key, batches, int(seed))
        self.last_tape = noise.tape
        return output

    def anchors(self) -> np.ndarray:
        """Tatsächliche Eingabe-Anker [A,2] des letzten Aufrufs (wie ``ModelSuite.run_scored``)."""
        if self.batches is None:
            raise RuntimeError("Noch kein Aufruf")
        return self.batches[min(self.cfg_keys)][0].inputs.past_position[0, :, -1].numpy().astype(np.float64)


def run_closed(suite, scene, key: str, *, seed: int, repetitions: int, noise_sigma: float = 0.0,
               keep: list[int] | None = None, k: int = 1, world_of: Callable[[int], int] | None = None,
               tapes: list | None = None, record: bool = False, fresh: bool = False
               ) -> tuple[np.ndarray, np.ndarray, list | None]:
    """Wie ``ModelSuite.run_scored``, aber im geschlossenen Kreis; mit ``k = 12`` genau die offene Vorhersage.

    Je Wiederholung r: gleiche Eingangsstörung (``default_rng([seed, r])``, Stehende ohne Störung), Modell-Seed
    ``seed + r``, eine Welt ``world_of(r)`` (Standard r mod K). Mit ``keep`` sehen die Modelle nur diese Personen.
    ``tapes`` (je Wiederholung das Band aus der gemeinsamen Szene, von ``record=True``) gibt den behaltenen
    Personen ihr Rauschen aus der gemeinsamen Szene; sonst enthielte ein Vergleich „mit gegen ohne B“ beim Teacher
    auch Rauschunterschiede. Rückgabe: Bahnen [R,A',H,2], Anker [R,A',2] und, mit ``record``, die Bänder.
    """
    from model_comparison.worldbuilder.scene import raw_scene

    if fresh and tapes is not None:
        raise ValueError("Abgespielte Bänder passen nur zu festem Rauschen")
    if tapes is not None and len(tapes) < repetitions:
        raise ValueError("Zu wenige Rauschbänder für die Wiederholungen")
    settings = suite.settings
    indices = list(range(len(scene.persons))) if keep is None else sorted(set(keep))
    standing = [index for index, person in enumerate(scene.persons) if person.standing]
    samples = suite.models[key].samples
    world_of = (lambda repetition: repetition % samples) if world_of is None else world_of
    tracks, anchors, recorded = [], [], []
    for repetition in range(repetitions):
        noise = None
        if noise_sigma > 0:
            rng = np.random.default_rng([seed, repetition])
            noise = rng.normal(0.0, noise_sigma, size=(len(scene.persons), settings.past_frames, 2))
            noise[standing] = 0.0
        raw0 = raw_scene(scene, settings.past_frames, settings.future_frames, settings.dt, keep=indices,
                         past_noise=noise)
        predict = SuitePredictor(suite, key, tape=None if tapes is None else tapes[repetition],
                                 keep=None if tapes is None else np.asarray(indices), record=record)
        model_seed = seed + repetition
        first = predict(raw0, model_seed)
        anchors.append(predict.anchors())
        if record:
            recorded.append(predict.last_tape)
        seeds = (fresh_seed if fresh else fixed_seed)(model_seed)
        track, _ = rollout(raw0, predict, k=k, worlds=[world_of(repetition)], seed_of_round=seeds,
                           horizon=settings.future_frames, first=first)
        tracks.append(track[0])
    return np.stack(tracks), np.stack(anchors), (recorded if record else None)
