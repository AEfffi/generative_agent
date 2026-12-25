"""Anschluss des generativen Ego-Agenten (agent_flow) an die Nachbarrose (04.12.2026): kleine Modelle, keine Daten."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from agent_flow.model import EgoAgentFlow
from agent_flow.run_train import POLICY_CORE, VARIANTS
from agent_flow.tests.test_agent_flow import config, randomize_head, scene
from model_comparison.explain_run import EgoFlowAdapter
from model_comparison.explain_t1_run import DIRECTIONS, Explainer, gradients_t1, interventions

PERSONS = 4


def make(variant: str, horizon: int):
    """Kleines Modell der Variante in doppelter Genauigkeit, Adapter ohne Szenendatei (Wände unbekannt)."""
    core, head = VARIANTS[variant]
    policy = {**POLICY_CORE, "position_scale_m": 2.67, "velocity_scale_mps": 0.669} if core == "policy" else None
    torch.manual_seed(3)
    model = EgoAgentFlow(config(core=core, head=head, dropout=0.0, policy=policy))
    randomize_head(model)
    model = model.double().eval().requires_grad_(False)
    obs = scene(persons=PERSONS)
    adapter = EgoFlowAdapter(model, {}, horizon)
    adapter.valid, adapter.agents, adapter.recording = obs.valid, obs.agents, "unbekannt"
    adapter.noise = (torch.randn((horizon, PERSONS, 2), generator=torch.Generator().manual_seed(5), dtype=torch.float64)
                     if adapter.flow else None)
    return adapter, obs.history.double()


@pytest.mark.parametrize("variant", ["V1", "V2", "V3"])
def test_gradient_at_t1_predicts_a_tiny_push_of_the_last_point(variant):
    adapter, position0 = make(variant, 1)
    targets, senders, shift = np.array([0, 2]), np.arange(PERSONS), 1e-6
    base, weights, jacobian = gradients_t1(adapter, position0, targets)  # J: [Ziel, Δx/Δy, Person, Punkt, x/y]
    result = interventions(adapter, position0, base, targets, senders, DIRECTIONS[24], (shift,), "punkt")
    assert float(result["null_m"]) < 1e-12 and base.shape == (PERSONS, 1, 2) and weights.shape == (1, PERSONS, PERSONS)
    for slot, target in enumerate(targets):
        for sender in senders:
            measured = result["schub"][slot, sender, :, 0, 0] / shift  # [Richtung, Δx/Δy] bei t+1
            if sender == target:
                assert np.isnan(measured).all() and np.isnan(result["weg"][slot, sender]).all()
                continue
            expected = DIRECTIONS[24] @ jacobian[slot, :, sender, -1].T  # nur die Spalte des letzten Punkts
            assert np.abs(expected).max() > 1e-6  # der Nachbar wirkt schon im nächsten Schritt
            assert measured == pytest.approx(expected, rel=2e-3, abs=2e-6)
    assert np.abs(jacobian[:, :, 1, :2]).max() == 0.0  # ungültige frühe Punkte haben keinen Gradienten


@pytest.mark.parametrize("variant", ["V1", "V2", "V3"])
def test_leaving_out_by_mask_equals_the_scene_without_that_person(variant):
    """Weglassen per Maske = Szene ohne die Person; jede verbleibende Person behält ihr Rauschen (drei Schritte)."""
    adapter, position0 = make(variant, 3)
    keep = torch.tensor([0, 1, 3])
    off = torch.zeros((1, PERSONS), dtype=torch.bool)
    off[0, 2] = True
    masked, _ = adapter.run(position0, off)
    small = EgoFlowAdapter(adapter.model, {}, 3)
    small.valid, small.agents, small.recording = adapter.valid[:, keep], adapter.agents[:, keep], "unbekannt"
    small.noise = None if adapter.noise is None else adapter.noise[:, keep]
    alone, _ = small.run(position0[:, keep], None)
    assert masked.shape == (1, PERSONS, 3, 2)
    assert torch.allclose(masked[0, keep], alone[0], rtol=0.0, atol=1e-12)


def test_weights_are_the_attention_mean_or_the_policy_pair_weight():
    adapter, position0 = make("V1", 1)
    _, weights = adapter.run(position0, None)  # [1,F,i,j]
    assert torch.allclose(weights.sum(-1), torch.ones(1, 1, PERSONS, dtype=torch.float64))  # Softmax samt Zielperson
    adapter, position0 = make("V3", 1)
    _, weights = adapter.run(position0, None)
    diagonal = weights[0, 0].diagonal()
    assert float(diagonal.abs().max()) == 0.0 and float(weights.sum(-1).max()) < 1.0  # w_ij / (1 + Σ w_ik)


def test_ego_agents_run_in_their_own_process():
    with pytest.raises(SystemExit, match="eigenen Prozess"):
        Explainer(SimpleNamespace(modelle=["gru", "ego_v1_s42"]))
