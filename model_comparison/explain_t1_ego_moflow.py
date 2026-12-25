"""Nachbarrose bei t+1 für Ego-MoFlow: CAT-K (W6b-A, W6b-B) und das alte Ego-MoFlow daneben (10.12.2026).

    PYTHONPATH=.:src .venv/bin/python -m model_comparison.explain_t1_ego_moflow \
        --modelle egomf_w6b_a egomf_w6b_b egomf_student --richtungen 24 --verschiebungen 0.1 0.3 0.5 \
        --verschiebungsart punkt                       # 63 val-Szenen wie der Hauptlauf, eigener Ausgabeordner
    PYTHONPATH=.:src .venv/bin/python -m model_comparison.explain_t1_ego_moflow rose \
        --modelle egomf_w6b_a egomf_w6b_b egomf_student --szene 257 --ziel-id 135 --von 257 --bis 266 --nur 257 \
        --verschiebungen 0.1 0.3 0.5 --verschiebungsart punkt     # Bild 257, Zielperson 135 (für die Rosetten)

Wunsch (10.12.): für CAT-K dieselbe Nachbarrose wie für alle anderen Modelle (Eingriff gegen
Gradient), die Rosetten der fünf wichtigsten Nachbarn und der Attention-Test.

Gerechnet wird wie im Hauptlauf ``outputs/abschluss_20261115/nachbarrose_t1_punkt`` (``explain_t1_run``, Stempel
48f8d911ca5d123a): dieselben 63 val-Szenen, Zielpersonen, Nachbarn und Schübe (nur der letzte beobachtete Punkt von N,
24 Richtungen, 10/30/50 cm), Antwort von Z bei t+1. Ebenso Bild 257 mit Zielperson 135 wie
``outputs/abschluss_20261115/rosen_szene_257_punkt`` (``rose_scene_run``, Stempel 6cadcec7dcbb4584). Die Rechnung
machen ``explain_t1_run`` und ``rose_scene_run`` selbst; neu ist nur der Adapter für Ego-MoFlow. Er wird für die Dauer
des Laufs eingesetzt (``mock.patch``); ``explain_t1_run``, ``rose_scene_run`` und ``ego_moflow`` bleiben unverändert.

* Vorhersage: wie ``thinning_run.Runner.predict`` (``ego_moflow.decide.rollout``), hier nur der erste Schritt.
  Gewählt wird fest (Medoid der 20 Kandidaten); das ist eine Welt, wie bei allen anderen Modellen.
* Gradient: durch den gewählten Kandidaten bei festgehaltener Wahl. Wechselt ein Schub die Wahl von Z (anderer
  Kandidat k*), sieht der Gradient das nicht (Gemini W5, 05.12.). Darum steht je Eingriff dabei, ob die Wahl von Z
  wechselt: ``wechsel_schub`` [Z,S,Richtung,Weite] und ``wechsel_weg`` [Z,S] (1 = gewechselt, 0 = gleich, −1 = Z
  selbst). ``wechsel_null`` zählt Nullzeilen mit anderer Wahl als im Grundlauf (muss 0 sein).
* Gewicht (Attention): Gewichte des gemeinsamen Szenen-Encoders (``ego_moflow.attention.read_attention``), Zeile der
  Zielperson, abgelesen im Grundlauf. ``gewicht`` = Schicht 1 (Mittel über die Köpfe), ``gewicht_rollout`` = Attention
  Rollout über alle 6 Schichten (Gemini F8, 05.12.: beide gegen den Eingriff prüfen). Beide summieren über alle
  Personen einschließlich Z auf 1, wie die Attention von MoFlow.
"""
from __future__ import annotations

import hashlib
import json
import sys
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from model_comparison import explain_run, explain_t1_run, rose_scene_run, thinning_run
from model_comparison.explain_run import SEED, SHIFT_KINDS
from model_comparison.thinning_run import MODEL_SEED

MODELS = ("egomf_w6b_a", "egomf_w6b_b", "egomf_student")  # CAT-K A (mit Anker), CAT-K B (ohne), altes Ego-MoFlow
GROUP = "ego_moflow_rose"  # nur für den Runner; der Gruppenname steht in keinem Stempel der Rose
HORIZON = 1  # Antwort bei t+1: der erste Schritt hängt nicht von den späteren ab
OUTPUT = "outputs/ego_moflow/ego_moflow_w6b_20261205/nachbarrose_t1_punkt"
OUTPUT_FRAME = "outputs/ego_moflow/ego_moflow_w6b_20261205/rosen_szene_257_punkt"


def register() -> None:
    """Eigene Gruppe mit den drei Modellen für ``thinning_run.Runner`` (zur Laufzeit, wie ``ego_moflow_welten``)."""
    thinning_run.GROUPS.setdefault(GROUP, MODELS)


class EgoMoFlowAdapter(explain_run.Adapter):
    """Ego-MoFlow mit fester Wahl, ableitbar nach den beobachteten Punkten; ``horizon`` Schritte im Kreis.

    ``calls``: je Aufruf seit ``setup`` die gewählten Kandidaten ``[Zeilen, A, Schritt]``. Gewichte nur im Grundlauf
    (``off is None``, so ruft ihn der Gradient auf): ``run`` gibt dann Schicht 1 zurück ``[B,F,i,j]``, der Rollout
    steht in ``rollout_weights``. Die Eingriffe verwerfen die Gewichte; dort gibt ``run`` ``None`` zurück.
    """

    def __init__(self, chooser, bands: dict, horizon: int = HORIZON):
        if getattr(chooser, "rule", None) not in ("medoid", "mean"):
            raise ValueError("Nur der Student mit Medoid-Wahl oder Mitte (W7); der Bewertungskopf ist nicht ableitbar")
        self.chooser, self.bands, self.horizon = chooser, bands, int(horizon)
        self.model = chooser.student  # ``requires_grad_(False)``: abgeleitet wird nur nach den Eingaben
        self.calls: list[torch.Tensor] = []
        self.rollout_weights: torch.Tensor | None = None

    def setup(self, batches, noise, seed, future, recording):
        from agent_based_pedestrians.scenes import to_observation

        obs, _ = to_observation(batches["base"][0], self.bands)  # derselbe Weg wie Runner.predict
        return self.start(obs)

    def start(self, obs) -> torch.Tensor:
        """Szene festhalten (Masken und Wände einer Zeile); Rückgabe die beobachteten Punkte ``[1,A,P,2]``."""
        self.valid, self.agents, self.walls = obs.valid, obs.agents, obs.walls
        self.calls, self.rollout_weights = [], None
        return obs.history.detach().clone()

    def run(self, position, off):
        from agent_based_pedestrians.data import Observation
        from agent_based_pedestrians.rollout import advance
        from ego_moflow.attention import read_attention
        from ego_moflow.data import observation_inputs

        rows = position.shape[0]
        agents = self.agents.expand(rows, -1) if off is None else self.agents.expand(rows, -1) & ~off
        walls = type(self.walls)(*(value.expand(rows, *value.shape[1:])
                                   for value in (self.walls.segments, self.walls.normals, self.walls.valid)))
        state = Observation(position, self.valid.expand(rows, -1, -1), agents, walls)
        read = off is None
        positions, chosen, first, rolled = [], [], [], []
        for _ in range(self.horizon):
            if read:
                with torch.no_grad():
                    x_data, _ = observation_inputs(state, self.chooser.scales, self.chooser.dt)
                reading = read_attention(self.chooser.student, x_data)
                first.append(reading["first"])
                rolled.append(reading["rollout"])
            displacement, index = self.chooser.decide(state, differentiable=True)  # wie ego_moflow.decide.rollout
            state = advance(state, displacement)
            positions.append(state.history[:, :, -1])
            chosen.append(index.detach())
        self.calls.append(torch.stack(chosen, -1))
        if not read:
            return torch.stack(positions, 2), None
        self.rollout_weights = torch.stack(rolled, 1)
        return torch.stack(positions, 2), torch.stack(first, 1)


def switches(calls: list[torch.Tensor], targets: np.ndarray, senders: np.ndarray, directions: int,
             levels: int) -> dict[str, np.ndarray]:
    """Wechsel der Wahl von Z je Eingriff aus den Aufrufen eines Laufs (erst der Grundlauf, dann ``interventions``).

    ``explain_t1_run.interventions`` rechnet die Eingriffe in fester Reihenfolge (erst jedes Weglassen, dann je Sender
    alle Richtungen und Weiten) und setzt vor jeden Stapel eine unveränderte Nullzeile. Ohne die Nullzeilen
    hintereinander gelegt ergeben die Aufrufe also genau diese Reihenfolge, gleich wie groß die Stapel sind.
    """
    if len(calls) < 2:
        raise ValueError("Erwartet: Grundlauf und mindestens ein Stapel der Eingriffe")
    base = calls[0][0, :, 0]  # [A] Wahl im Grundlauf, erster Schritt
    null = sum(int((call[0, :, 0] != base).sum()) for call in calls[1:])
    rows = torch.cat([call[1:, :, 0] for call in calls[1:]])  # [Eingriffe, A]
    plan = [(sender, None, None) for sender in range(len(senders))]
    plan += [(sender, direction, level) for sender in range(len(senders)) for direction in range(directions)
             for level in range(levels)]
    if len(rows) != len(plan):
        raise ValueError(f"{len(rows)} Eingriffe gerechnet, {len(plan)} erwartet")
    index = torch.as_tensor(np.asarray(targets), dtype=torch.long)
    changed = (rows[:, index] != base[index]).numpy().astype(np.int8)  # [Eingriffe, Z]
    removal = np.zeros((len(targets), len(senders)), np.int8)
    push = np.zeros((len(targets), len(senders), directions, levels), np.int8)
    for row, (sender, direction, level) in enumerate(plan):
        if direction is None:
            removal[:, sender] = changed[row]
        else:
            push[:, sender, direction, level] = changed[row]
    own = np.asarray(targets)[:, None] == np.asarray(senders)[None]  # Z selbst: kein Nachbar
    removal[own], push[own] = -1, -1
    return {"wechsel_weg": removal, "wechsel_schub": push, "wechsel_null": np.array(null),
            "wahl": base[index].numpy().astype(np.int16)}


def _meta(output: dict[str, np.ndarray], **extra) -> None:
    meta = json.loads(str(output["meta"]))
    meta.update(extra)
    output["meta"] = np.array(json.dumps(meta))


READING = {"wahl": "Medoid der 20 Kandidaten (fest, eine Welt)",
           "gewicht": "Encoder Schicht 1, Mittel über die Köpfe", "gewicht_rollout": "Attention Rollout, 6 Schichten"}
# W7 (11.12.2026): gegangen wird die Mitte (das Mittel) der 20 Kandidaten. ``wahl`` und ``wechsel_*`` zählen dann den
# Kandidaten, der der Mitte am nächsten liegt; der Schritt selbst hängt davon nicht ab (stetig, Gradient exakt).
READING_MEAN = {**READING, "wahl": "Mitte der 20 Kandidaten (Mittel, fest, eine Welt); wechsel_* = nächster zur Mitte"}


def _reading(adapter: EgoMoFlowAdapter) -> dict[str, str]:
    return READING_MEAN if adapter.chooser.rule == "mean" else READING


class Explainer(explain_t1_run.Explainer):
    """``explain_t1_run.Explainer`` für Ego-MoFlow: dieselbe Auswahl und derselbe Stempel, eigener Adapter.

    ``__init__`` baut dasselbe wie das Original (Runner, Adapter, Stempel), nur mit der Gruppe ``GROUP`` und
    ``EgoMoFlowAdapter``; der Stempel hat dieselben Einträge, also bei gleichen Einstellungen denselben Wert.
    """

    def __init__(self, args):
        names = [name for name in MODELS if name in args.modelle]
        if not names or len(names) != len(args.modelle):
            raise SystemExit(f"Unbekanntes Modell; möglich: {', '.join(MODELS)}")
        if getattr(args, "device", "cpu") != "cpu":
            raise SystemExit("Ego-MoFlow rechnet hier nur auf der CPU")
        register()
        self.args, self.names = SimpleNamespace(**dict(vars(args), variante=0)), names
        self.directions = explain_t1_run.DIRECTIONS[args.richtungen]
        self.shifts = tuple(float(value) for value in args.verschiebungen)
        self.kind = getattr(args, "verschiebungsart", "bahn")
        if self.kind not in SHIFT_KINDS:
            raise SystemExit(f"Verschiebungsart {self.kind!r}; möglich: {', '.join(SHIFT_KINDS)}")
        self.runner = runner = thinning_run.Runner(SimpleNamespace(
            gruppe=GROUP, modelle=names, stride=args.stride, max_szenen=args.max_szenen, stufen=[0.0], ziehungen=[1],
            nur_stempel=args.nur_stempel, device="cpu"))
        self.adapters = {name: EgoMoFlowAdapter(runner.ego_moflows[name][0], runner.bands) for name in names}
        for adapter in self.adapters.values():
            adapter.model.requires_grad_(False)
        self.stamp = {  # Einträge wie explain_t1_run.Explainer
            "format": explain_t1_run.FORMAT, "ausgabe": "t+1", "stride": args.stride, "max_ziele": args.max_ziele,
            "naechste": args.naechste, "verschiebungen_m": list(self.shifts), "richtungen": self.directions.tolist(),
            "verschiebungsart": self.kind, "seed": SEED, "variante": 0, "model_seed": MODEL_SEED,
            "szenen": runner.layout.fingerprint(), "indizes": runner.indices,
            "daten_sha256": runner.stamp["daten_sha256"], "kontakt_m": runner.contact_m,
        }
        self.stamp_id = hashlib.sha256(json.dumps(self.stamp, sort_keys=True).encode()).hexdigest()[:16]
        if getattr(args, "referenz", ""):
            raise SystemExit("Für Ego-MoFlow gibt es keinen alten H6-Lauf; bitte --referenz ''")
        self.reference, self.reference_stamp = None, None

    def scene(self, number: int, name: str) -> dict[str, np.ndarray]:
        output = super().scene(number, name)
        if json.loads(str(output["meta"]))["leer"]:
            return output
        adapter = self.adapters[name]
        targets, senders = output["ziel"], output["sender"]
        output.update(switches(adapter.calls, targets, senders, len(self.directions), len(self.shifts)))
        rolled = adapter.rollout_weights[0].cpu().numpy()  # [F,A,A]
        output["gewicht_rollout"] = rolled[:, targets][:, :, senders].transpose(1, 2, 0).astype(np.float32)
        _meta(output, **_reading(adapter))
        return output


class SceneRoses(rose_scene_run.SceneRoses):
    """``rose_scene_run.SceneRoses`` für Ego-MoFlow: Antwort nur bei t+1 (der Grundlauf wird mit dem ersten Schritt
    der normalen Vorhersage verglichen); dazu Wechsel der Wahl und Rollout wie oben."""

    def __init__(self, *args, **kwargs):
        with mock.patch.object(explain_t1_run, "Explainer", Explainer):
            super().__init__(*args, **kwargs)
        predict = self.runner.predict

        def first_steps(name, *rest, **named):  # normale Vorhersage, nur die ersten HORIZON Schritte
            return predict(name, *rest, **named)[:, :, :HORIZON]

        self.runner.predict = first_steps

    def frame(self, number: int, name: str) -> dict[str, np.ndarray]:
        output = super().frame(number, name)
        adapter, target, senders = self.adapters[name], int(output["ziel"]), output["sender"]
        extra = switches(adapter.calls, np.array([target]), senders, len(self.directions), len(self.shifts))
        output.update({"wechsel_weg": extra["wechsel_weg"][0], "wechsel_schub": extra["wechsel_schub"][0],
                       "wechsel_null": extra["wechsel_null"], "wahl": extra["wahl"]})
        output["gewicht_rollout"] = adapter.rollout_weights[0].cpu().numpy()[:, target][:, senders].astype(np.float32)
        _meta(output, **_reading(adapter))
        return output


def _with_default(argv: list[str], flag: str, value: str) -> list[str]:
    return argv if any(item == flag or item.startswith(flag + "=") for item in argv) else [*argv, flag, value]


def main(argv=None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["rose"]:  # Bild 257 (rose_scene_run)
        argv = _with_default(_with_default(argv[1:], "--output-dir", OUTPUT_FRAME), "--referenz", "")
        with mock.patch.object(rose_scene_run, "SceneRoses", SceneRoses):
            rose_scene_run.main(argv)
        return
    argv = _with_default(_with_default(argv, "--output-dir", OUTPUT), "--referenz", "")
    with mock.patch.object(explain_t1_run, "Explainer", Explainer):
        explain_t1_run.main(argv)


if __name__ == "__main__":
    main()
