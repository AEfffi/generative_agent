"""Bausteine der H6-Auswertung ohne die großen Modelle: Rauschen, Auswahl, Gradient gegen Eingriff, Regeln."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from model_comparison.explain_report import FLOOR_M, rule_one, rule_two
from model_comparison.explain_run import (FixedNoise, GruAdapter, SHIFT_KINDS, SpdiffAdapter, choose, gradients,
                                          interventions)
from simple_social_step.model import SocialGRU, SocialGRUConfig
from spdiff_baseline.model import SPDiff, SPDiffConfig

NORMALIZATION = {"position_min": [-10.0, -10.0], "position_max": [10.0, 10.0],
                 "velocity_min": [-3.0, -3.0], "velocity_max": [3.0, 3.0]}
HORIZON = 3


def fixture(kind: str):
    """Kleines Modell in doppelter Genauigkeit und eine Szene mit drei Personen (eine mit Lücke am Anfang)."""
    torch.manual_seed(11)
    position = torch.tensor([[[[0.0, 0.0], [0.2, 0.01], [0.4, 0.03], [0.6, 0.03]],
                              [[1.0, 0.6], [0.9, 0.6], [0.8, 0.6], [0.7, 0.6]],
                              [[0.0, 0.0], [0.0, 0.0], [1.4, 1.0], [1.2, 1.0]]]], dtype=torch.float64)
    valid = torch.tensor([[[1, 1, 1, 1], [1, 1, 1, 1], [0, 0, 1, 1]]], dtype=torch.bool)
    inputs = SimpleNamespace(past_position=position, past_valid=valid, agent_mask=torch.ones((1, 3), dtype=torch.bool))
    batches = {"base": (SimpleNamespace(inputs=inputs), None)}
    if kind == "gru":
        model = SocialGRU(SocialGRUConfig(hidden_dim=5, pair_hidden_dim=5, message_dim=4, pair_gate=True), NORMALIZATION)
        torch.nn.init.normal_(model.head[-1].weight, std=0.1)
        return GruAdapter(model.double().eval().requires_grad_(False), HORIZON), batches, None
    model = SPDiff(SPDiffConfig(hidden_dim=5, history_dim=5, egnn_layers=1, diffusion_steps=2, train_sampling_steps=1,
                                gradient_checkpointing=False), NORMALIZATION)
    torch.nn.init.normal_(model.output[-1].weight, std=0.3)
    noise = torch.randn((1, 2, HORIZON, 3, 2), dtype=torch.float64)  # [1,K,H,A,2]
    adapter = SpdiffAdapter(model.double().eval().requires_grad_(False), {"sampling_steps": 2, "sampler": "ddim"}, HORIZON)
    return adapter, batches, noise


@pytest.mark.parametrize("kind", ["gru", "spdiff"])
def test_gradient_predicts_a_tiny_shift_of_track_and_last_point(kind):
    adapter, batches, noise = fixture(kind)
    position0 = adapter.setup(batches, noise, 0, 1, "aufnahme")
    targets, senders, shift = np.array([0, 1]), np.array([0, 1, 2]), 1e-6
    base, weights, jacobian = gradients(adapter, position0, targets)  # J: [Ausgabe, Ziel, Δx/Δy, Person, Punkt, x/y]
    result = interventions(adapter, position0, base, targets, senders, (shift,))
    assert float(result["null_m"]) < 1e-12 and base.shape == (3, HORIZON, 2)
    linear = {"bahn": jacobian.sum(axis=4), "punkt": jacobian[:, :, :, :, -1]}
    for output, name in enumerate(("mittel", "ende")):
        for kind_index, kind_name in enumerate(SHIFT_KINDS):
            for slot, target in enumerate(targets):
                for sender in senders:
                    measured = result[f"schub_{name}"][slot, sender, kind_index, :, 0] / shift  # [Richtung, Δx/Δy]
                    if sender == target:
                        assert np.isnan(measured).all()  # die Zielperson selbst ist kein Nachbar
                        continue
                    expected = linear[kind_name][output, slot, :, sender].T  # [Richtung, Δx/Δy]
                    assert np.abs(expected).max() > 1e-6  # der Nachbar wirkt überhaupt
                    assert measured == pytest.approx(expected, rel=2e-3, abs=2e-6)
    assert np.abs(jacobian[:, :, :, 2, :2]).max() == 0.0  # ungültige Punkte haben keinen Gradienten
    if weights is not None:
        assert weights.shape == (HORIZON, 3, 3) and float(weights.diagonal(dim1=1, dim2=2).abs().max()) == 0.0


def test_leaving_a_person_out_equals_a_scene_without_her():
    adapter, batches, _ = fixture("gru")
    position0 = adapter.setup(batches, None, 0, 0, "aufnahme")
    targets, senders = np.array([0]), np.array([1, 2])
    base, _, _ = gradients(adapter, position0, targets)
    result = interventions(adapter, position0, base, targets, senders, (0.01,))
    inputs = batches["base"][0].inputs
    keep = [0, 2]  # Person 1 wirklich gestrichen
    without = adapter.model.rollout(inputs.past_position[:, keep], inputs.past_valid[:, keep],
                                    inputs.agent_mask[:, keep], horizon=HORIZON).positions[0, 0]
    expected = (without - base[0]).norm(dim=-1)
    assert result["weg_norm"][0, 0] == pytest.approx(float(expected.mean()), abs=1e-12)
    assert result["weg_max"][0, 0] == pytest.approx(float(expected.max()), abs=1e-12)
    assert result["weg_norm"][0, 0] > 1e-6


def test_fixed_noise_gives_every_row_the_same_draw_once():
    value = torch.arange(6.0).reshape(1, 2, 3)
    with FixedNoise(value):
        drawn = torch.randn((4, 2, 3))
    assert torch.equal(drawn, value.expand(4, 2, 3)) and torch.randn(2).shape == (2,)
    with pytest.raises(RuntimeError):
        with FixedNoise(value):
            torch.randn((4, 2, 5))  # falsche Form
    with pytest.raises(RuntimeError):
        with FixedNoise(value):
            pass  # keine Ziehung


def test_choose_is_reproducible_and_adds_encounter_partners():
    anchor = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [9.0, 0.0]])
    cohort = np.array([0, 1, 2, 3])
    first = choose(60, cohort, anchor, {0: {4}}, samples=20, max_targets=2, nearest=1)
    again = choose(60, cohort, anchor, {0: {4}}, samples=20, max_targets=2, nearest=1)
    assert first[0] == again[0] and all(np.array_equal(a, b) for a, b in zip(first[1:], again[1:]))
    future, targets, senders = first
    assert 0 <= future < 20 and len(targets) == 2 and set(targets) <= set(cohort)
    for target in targets:  # der nächste Nachbar jeder Zielperson ist Sender
        distance = np.abs(anchor[:, 0] - anchor[target, 0])
        distance[target] = np.inf
        assert int(np.argmin(distance)) in senders
    assert (4 in senders) == (0 in targets)  # der ferne Begegnungspartner kommt nur über die Begegnung dazu
    everyone = choose(60, cohort, anchor, {}, samples=20, max_targets=4, nearest=0)[2]
    assert everyone.tolist() == [0, 1, 2, 3, 4]


def test_rule_one_needs_direction_within_45_degrees_and_size_within_factor_two():
    shifts = np.array([0.01])
    jacobian = np.zeros((6, 2, 2, 2))
    jacobian[:, 0] = 0.1 * np.eye(2)  # 1 cm in x -> 1 mm in x
    predicted = np.array([0.001, 0.0])
    turn = np.deg2rad(60.0)
    cases = [predicted, 0.6 * predicted, 0.4 * predicted, 2.5 * predicted,
             0.001 * np.array([np.cos(turn), np.sin(turn)]), np.zeros(2)]
    measured = np.zeros((6, len(SHIFT_KINDS), 2, 1, 2))
    measured[:, 0, 0, 0] = cases
    entry = {"starr": jacobian, "punkt": jacobian, "schub_mittel": measured, "schub_ende": measured}
    test = rule_one(entry, shifts, 0, 0)
    assert test["bestaetigt"][:, 0, 0].tolist() == [1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    assert test["zu_klein"][:, 0, 0].tolist() == [0.0, 0.0, 1.0, 0.0, 0.0, 1.0]
    assert test["zu_gross"][3, 0, 0] == 1.0 and test["richtung"][4, 0, 0] == 1.0
    tiny = dict(entry, starr=jacobian * (0.5 * FLOOR_M / 0.001))  # Vorhersage und Messung unter der Messgrenze
    measured_tiny = np.zeros_like(measured)
    assert np.isnan(rule_one(dict(tiny, schub_mittel=measured_tiny), shifts, 0, 0)["bestaetigt"]).all()
    assert rule_one(entry, shifts, 0, 0)["messbar"][:, 0, 0].all()


def test_rule_two_compares_neighbour_pairs_of_the_same_target():
    group = np.array([0, 0, 0, 1, 1, 2])
    effect = np.array([0.03, 0.02, 0.01, 0.05, 0.05, 0.01])
    score = np.array([3.0, 1.0, 2.0, 1.0, 2.0, 9.0])
    member = np.ones(6, dtype=bool)
    compared, owner, state, top, chance, top_owner = rule_two(score, effect, group, member)
    # Zielperson 0: (0,1) gleich, (0,2) gleich, (1,2) verschieden; Zielperson 1: Wirkungen gleich -> nicht messbar
    assert compared[:3].tolist() == [1.0, 1.0, 0.0] and np.isnan(compared[3]) and state.tolist() == [2, 2, 2, 0]
    # wichtigster Nachbar: nur Zielperson 0 zählt, bei Zielperson 1 zeichnet der Eingriff keinen aus
    assert owner.tolist() == [0, 0, 1, 3] and top.tolist() == [1.0] and chance.tolist() == [1 / 3]
    assert top_owner.tolist() == [0]
    tie = rule_two(np.array([1.0, 1.0, 2.0]), np.array([0.03, 0.02, 0.01]), np.zeros(3, dtype=int), np.ones(3, dtype=bool))
    assert np.isnan(tie[0][0]) and tie[2].tolist() == [1, 2, 2] and tie[0][1:].tolist() == [0.0, 0.0]
    only = rule_two(score, effect, group, np.array([1, 1, 0, 1, 1, 1], dtype=bool))  # Person 2 ist kein Nachbar
    assert only[0][0] == 1.0 and len(only[0]) == 2
