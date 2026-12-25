"""Nachbarrose bei t+1 für CAT-K A mit Orakel-Wahl (11.12.2026, abends; Diagnose, nur val).

    PYTHONPATH=.:src .venv/bin/python -m model_comparison.explain_t1_ego_moflow_orakel \
        --modelle egomf_w6b_a_orakel --richtungen 24 --verschiebungen 0.1 0.3 0.5 --verschiebungsart punkt
    PYTHONPATH=.:src .venv/bin/python -m model_comparison.explain_t1_ego_moflow_orakel rose \
        --modelle egomf_w6b_a_orakel --szene 257 --ziel-id 135 --von 257 --bis 266 --nur 257 \
        --verschiebungen 0.1 0.3 0.5 --verschiebungsart punkt

Wunsch (11.12.): Nachbarrose für CAT-K mit Orakel-Wahl, falls sie weniger Kontakt bei gleich gutem
Energy Score bringt (Bedingung im Nachtrag „20 Welten“ der Vorabfestlegung ``docs/Orakel_Vorabfestlegung_2026-12-11.md``).

Gerechnet wird genau wie die Rose von CAT-K (``explain_t1_ego_moflow``, Stempel 48f8d911ca5d123a; Bild 257:
6cadcec7dcbb4584), nur wählt Z (und jeder andere Agent) seinen Kandidaten mit dem festen Orakel O2-schonend, Top-15
(``ego_moflow_orakel``): der mittigste Kandidat, der in 2 s bei konstanter Geschwindigkeit der Nachbarn niemandem
näher als die Kontaktgrenze kommt, sonst der mit dem größten Abstand. Das ist eine Welt, wie bei allen Modellen der Rose.

* Eingriff: Die Antwort von Z enthält jetzt auch die Regel. Ein Schub kann Z auf einen anderen Kandidaten
  umspringen lassen (``wechsel_schub``); das ist bei dieser Wahl der Hauptweg, auf dem ein Nachbar wirkt.
* Gradient: durch den gewählten Kandidaten bei festgehaltener Wahl, also nur der Generator. Das Umspringen sieht er
  nicht (die Regel ist stückweise konstant). R1 misst darum hier, wie viel der Antwort der Generator allein erklärt.
* Attention: unverändert die des Generators (die Regel hat keine).

Neu ist nur der Entscheider; ``explain_t1_ego_moflow``, ``explain_t1_run``, ``rose_scene_run``, ``ego_moflow`` und
``ego_moflow_orakel`` bleiben unverändert (Einsetzen per ``mock.patch`` für die Dauer des Laufs).
"""
from __future__ import annotations

import sys
from unittest import mock

import numpy as np
import torch

from ego_moflow.decide import _only_agents, gather_mode
from ego_moflow.decide import rollout as ego_rollout
from model_comparison import explain_t1_ego_moflow as ego_rose
from model_comparison import explain_t1_run, rose_scene_run, thinning_run
from model_comparison import ego_moflow_orakel as orakel

NAME = "egomf_w6b_a_orakel"
BASE = "egomf_w6b_a"
RULE, STEPS, TOP = "schonend", orakel.HORIZON_STEPS, 15   # O2-schonend, Top-15 (Hauptregel des Orakels)
OUTPUT = "outputs/ego_moflow/ego_moflow_orakel_20261211/nachbarrose_t1_punkt"
OUTPUT_FRAME = "outputs/ego_moflow/ego_moflow_orakel_20261211/rosen_szene_257_punkt"
READING = {**ego_rose.READING, "wahl": "Orakel O2-schonend, Top-15 (fest, eine Welt); Gradient bei festgehaltener Wahl"}


class DifferentiableOracle(orakel.OracleChooser):
    """Orakel-Wahl wie ``OracleChooser``, aber ableitbar nach den Eingaben: Die Wahl wird ohne Gradient getroffen,
    der gewählte Kandidat behält seinen Gradienten (wie der Medoid in ``StudentChooser``). Ohne Protokoll."""

    def decide(self, obs, differentiable: bool = False):
        candidates, _, _ = self.candidates(obs, differentiable)
        with torch.no_grad():
            fixed = candidates.detach()
            plain = type(obs)(obs.history.detach(), obs.valid, obs.agents, obs.walls)
            distance = orakel.closest_distance(fixed, plain, self.dt, self.steps * self.dt, self.contact_m)
            index, _, _ = orakel.oracle_choice(fixed, distance, self.oracle, self.top, self.contact_m)
        return _only_agents(gather_mode(candidates, index), obs), index


def register() -> None:
    thinning_run.CHECKPOINTS[NAME] = thinning_run.CHECKPOINTS[BASE]
    thinning_run.EGO_MOFLOW[NAME] = thinning_run.EGO_MOFLOW[BASE]
    thinning_run.LABELS[NAME] = "CAT-K A, Orakel O2-schonend Top-15"


def oracle_for(runner) -> DifferentiableOracle:
    return DifferentiableOracle(runner.ego_moflows[NAME][0], RULE, STEPS, TOP, contact_m=runner.contact_m)


def oracle_predict(runner, chooser):
    """Ersetzt ``runner.predict`` für das Orakel: normale Vorhersage (eine Welt, 12 Schritte) mit Orakel-Wahl."""
    from agent_based_pedestrians.scenes import to_observation

    plain = runner.predict

    @torch.no_grad()
    def predict(name, batches, seed, keep, memory):
        if name != NAME:
            return plain(name, batches, seed, keep, memory)
        obs, _ = to_observation(batches["base"][0], runner.bands)  # wie Runner.predict: ``keep`` steckt in ``batches``
        positions, _ = ego_rollout(chooser, obs, runner.settings.future_frames)
        return positions[0][None].numpy().astype(np.float64)

    return predict


class Explainer(ego_rose.Explainer):
    def __init__(self, args):
        with mock.patch.object(ego_rose, "MODELS", (NAME,)):
            super().__init__(args)
        chooser = oracle_for(self.runner)
        adapter = ego_rose.EgoMoFlowAdapter(chooser, self.runner.bands)
        adapter.model.requires_grad_(False)
        self.adapters[NAME] = adapter
        self.runner.predict = oracle_predict(self.runner, chooser)

    def scene(self, number, name):
        output = super().scene(number, name)
        if "wahl" in output:
            ego_rose._meta(output, **READING)
        return output


class SceneRoses(ego_rose.SceneRoses):
    def __init__(self, *args, **kwargs):
        with mock.patch.object(ego_rose, "Explainer", Explainer), mock.patch.object(ego_rose, "MODELS", (NAME,)):
            super().__init__(*args, **kwargs)

    def frame(self, number, name):
        output = super().frame(number, name)
        ego_rose._meta(output, **READING)
        return output


def main(argv=None) -> None:
    register()
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["rose"]:
        argv = ego_rose._with_default(ego_rose._with_default(argv[1:], "--output-dir", OUTPUT_FRAME), "--referenz", "")
        with mock.patch.object(rose_scene_run, "SceneRoses", SceneRoses), mock.patch.object(ego_rose, "MODELS", (NAME,)):
            rose_scene_run.main(argv)
        return
    argv = ego_rose._with_default(ego_rose._with_default(argv, "--output-dir", OUTPUT), "--referenz", "")
    with mock.patch.object(explain_t1_run, "Explainer", Explainer), mock.patch.object(ego_rose, "MODELS", (NAME,)):
        explain_t1_run.main(argv)


if __name__ == "__main__":
    main()
