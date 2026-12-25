"""Tests des ableitbaren Orakels für die Nachbarrose (model_comparison/explain_t1_ego_moflow_orakel.py)."""
import torch

from model_comparison import ego_moflow_orakel as orakel
from model_comparison import explain_t1_ego_moflow_orakel as rose
from model_comparison.tests.test_ego_moflow_orakel import CONTACT, observation
from model_comparison.tests.test_ego_moflow_orakel_welten import base


def depending(chooser, offsets):
    """Kandidaten hängen von den beobachteten Punkten ab (damit ein Gradient entsteht)."""
    chooser.candidates = lambda obs, differentiable=False: (offsets + 0.1 * obs.history[:, None, :, -1], None, None)
    return chooser


def test_same_choice_as_oracle_and_gradient_flows():
    generator = torch.Generator().manual_seed(5)
    offsets = 0.4 * torch.randn((1, 20, 3, 2), generator=generator)
    obs = observation(torch.tensor([[0.0, 0.0], [1.2, 0.1], [0.4, -0.9]]),
                      torch.tensor([[0.5, 0.0], [-0.5, 0.0], [0.0, 0.4]]))
    plain = depending(orakel.OracleChooser(base(), "schonend", 5, 15, CONTACT), offsets)
    ableitbar = depending(rose.DifferentiableOracle(base(), "schonend", 5, 15, CONTACT), offsets)
    step, index = plain.decide(obs)
    history = obs.history.clone().requires_grad_(True)
    moved = type(obs)(history, obs.valid, obs.agents, obs.walls)
    step_d, index_d = ableitbar.decide(moved, differentiable=True)
    assert torch.equal(index, index_d) and torch.allclose(step, step_d.detach())
    step_d[0, 0, 0].backward()
    assert history.grad[0, 0, -1, 0] == 0.1 and history.grad.abs().sum() == 0.1
