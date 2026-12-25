"""Tests für die W7-Auswertung (``model_comparison.ego_moflow_w7``, 11.12.2026): Mitte als Wahl in Rose und Runner.

Mit kleinen, zufällig gesetzten Netzen aus den Tests von ``ego_moflow``; die echten Checkpoints prüft der Lauf selbst
(Grundlauf gegen die normale Vorhersage, Gegenprobe ``egomf_student_top1`` gegen den Lauf vom 07.12.).
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from ego_moflow.decide import StudentChooser, rollout
from model_comparison import ego_moflow_w7 as w7
from model_comparison import explain_t1_run, thinning_run
from model_comparison.explain_t1_ego_moflow import READING, READING_MEAN, EgoMoFlowAdapter, _reading
from model_comparison.tests.test_explain_t1_ego_moflow import chooser, nobody, scene


def mean_of(base: StudentChooser) -> StudentChooser:
    return StudentChooser(base.student, base.scales, base.z, base.dt, rule="mean")


def test_register_adds_the_w7_names_without_touching_the_old_ones():
    old = {name: thinning_run.EGO_MOFLOW[name] for name in ("egomf_student", "egomf_w6b_a", "egomf_w6b_b")}
    w7.register()
    w7.register()
    for name, path in w7.W7.items():
        assert thinning_run.EGO_MOFLOW[name] == thinning_run.CHECKPOINTS[name] == path
        assert "Medoid" in thinning_run.LABELS[name]
    for name, base in w7.MEAN.items():
        assert thinning_run.EGO_MOFLOW[name] == thinning_run.EGO_MOFLOW[base]
        assert "Mitte" in thinning_run.LABELS[name] and "Medoid" not in thinning_run.LABELS[name]
    assert thinning_run.GROUPS[w7.ROSE_GROUP] == w7.ROSE_MODELS
    assert set(thinning_run.GROUPS[w7.WELTEN_GROUP]) == set(w7.WORLD_MODELS) | set(w7.MEAN)
    assert {name: thinning_run.EGO_MOFLOW[name] for name in old} == old
    assert thinning_run.load_ego_moflow is w7.load_ego_moflow


def test_loader_walks_the_mean_only_for_the_mean_names(monkeypatch):
    base = chooser()
    monkeypatch.setattr(w7, "_original_loader", lambda name, path: (base, {"x": 1}))
    for name in w7.MEAN:
        loaded, cfg = w7.load_ego_moflow(name, None)
        assert loaded.rule == "mean" and loaded.student is base.student and cfg == {"x": 1}
    for name in ("egomf_w7_k15", "egomf_student", "egomf_w7_k10_top15"):
        assert w7.load_ego_moflow(name, None)[0] is base


def test_mean_rule_steps_to_the_average_of_the_candidates():
    base, obs = chooser(), scene()
    mean = mean_of(base)
    with torch.no_grad():
        candidates, _, _ = mean.candidates(obs)
        step, index = mean.decide(obs)
        medoid_step, _ = base.decide(obs)
    people = obs.agents[0]
    assert torch.allclose(step[0, people], candidates.mean(1)[0, people], atol=1e-6)
    assert not torch.allclose(step[0, people], medoid_step[0, people])
    assert index.shape == candidates.shape[:1] + candidates.shape[2:3]


def test_rose_adapter_takes_the_mean_and_rejects_the_head():
    base, obs = chooser(), scene()
    adapter = EgoMoFlowAdapter(mean_of(base), {})
    position0 = adapter.start(obs)
    with torch.no_grad():
        reference, _ = rollout(adapter.chooser, obs, 1)
    trajectory, _ = adapter.run(position0, None)
    assert torch.allclose(trajectory.detach(), reference, atol=1e-6)
    assert _reading(adapter) == READING_MEAN and _reading(EgoMoFlowAdapter(base, {})) == READING
    head = StudentChooser(base.student, base.scales, base.z, base.dt, rule="score", score_head=torch.nn.Identity())
    with pytest.raises(ValueError):
        EgoMoFlowAdapter(head, {})


def test_gradient_through_the_mean_matches_a_small_push():
    dtype = torch.float64
    obs = scene(dtype=dtype)
    adapter = EgoMoFlowAdapter(mean_of(chooser(dtype=dtype)), {})
    position0 = adapter.start(obs)
    base, _, jacobian = explain_t1_run.gradients_t1(adapter, position0, np.array([0]))
    column = jacobian[0, :, 1, -1, :]  # d(Punkt von Z bei t+1) / d(letzter beobachteter Punkt von Person 1)
    assert np.abs(column).max() > 1e-6
    step = 1e-5
    for axis in range(2):
        pushed = position0.clone()
        pushed[0, 1, -1, axis] += step
        moved, _ = adapter.run(pushed, nobody(1, obs.agents.shape[1]))
        numeric = ((moved[0, 0, 0] - base[0, 0]) / step).detach().numpy()
        assert np.allclose(numeric, column[:, axis], rtol=1e-3, atol=1e-7)


def test_order_of_the_full_scene_group_and_its_rules():
    assert w7.WELTEN_ORDER[:3] == ("egomf_w7_k15_top1", "egomf_w7_k15_top15", "egomf_w7_k15_alle20")
    assert w7.WORLD_MODELS["egomf_w7_k10_top15"] == ("egomf_w7_k10", 15)
    assert w7.WORLD_MODELS["egomf_student_top1"] == ("egomf_student", 1)
    assert not set(w7.MEAN) & set(w7.WORLD_MODELS)
    assert set(w7.ROSE_MODELS) <= set(w7.W7) | set(w7.MEAN)
