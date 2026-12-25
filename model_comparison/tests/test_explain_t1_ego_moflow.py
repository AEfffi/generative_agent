"""Tests für die Nachbarrose von Ego-MoFlow (``model_comparison.explain_t1_ego_moflow``, 10.12.2026).

Mit kleinen, zufällig gesetzten Netzen aus den Tests von ``ego_moflow``; die echten Checkpoints prüft der Lauf selbst
(Grundlauf gegen die normale Vorhersage, Weglassen per Maske gegen echtes Streichen, Stempel wie der Hauptlauf).
"""
from __future__ import annotations

import numpy as np
import torch

from ego_moflow.attention import read_attention
from ego_moflow.data import observation_inputs
from ego_moflow.decide import StudentChooser, fixed_z, rollout
from ego_moflow.model import _encode
from ego_moflow.tests.test_ego_moflow import SCALES, batch, default_dtype, student
from model_comparison import explain_t1_run, thinning_run
from model_comparison.explain_t1_ego_moflow import (GROUP, MODELS, EgoMoFlowAdapter, _with_default, register,
                                                    switches)


def chooser(seed: int = 0, dtype=torch.float32) -> StudentChooser:
    with default_dtype(dtype):
        model = student(seed).to(dtype).eval()
    return StudentChooser(model, SCALES, fixed_z(0, dtype=dtype), 0.4)


def scene(persons: int = 5, seed: int = 1, dtype=torch.float32):
    with default_dtype(dtype):
        obs, _ = batch((persons, seed))
    return obs


def nobody(rows: int, agents: int) -> torch.Tensor:
    return torch.zeros((rows, agents), dtype=torch.bool)


def test_first_step_is_the_normal_rollout_and_weights_come_only_from_the_base_run():
    choice, obs = chooser(), scene()
    adapter = EgoMoFlowAdapter(choice, {})
    position0 = adapter.start(obs)
    with torch.no_grad():
        reference, chosen = rollout(choice, obs, 1)
    trajectory, weights = adapter.run(position0, None)
    assert torch.allclose(trajectory.detach(), reference, atol=1e-6)
    assert torch.equal(adapter.calls[0], chosen)
    people = obs.agents[0]
    for matrix in (weights[0, 0], adapter.rollout_weights[0, 0]):  # Zeilen summieren über alle Personen auf 1
        assert torch.allclose(matrix[people].sum(-1), torch.ones(int(people.sum())), atol=1e-5)
    _, none = adapter.run(position0, nobody(1, obs.agents.shape[1]))
    assert none is None and len(adapter.calls) == 2
    adapter.start(obs)
    assert adapter.calls == [] and adapter.rollout_weights is None


def test_attention_of_the_student_reads_its_own_encoder():
    choice, obs = chooser(), scene()
    x_data, _ = observation_inputs(obs, SCALES, 0.4)
    reading = read_attention(choice.student, x_data)
    with torch.no_grad():
        reference, _ = _encode(choice.student, x_data)
    assert torch.allclose(reading["encoder_out"], reference, atol=1e-5)


def test_rows_of_one_call_do_not_mix():
    obs = scene()
    adapter = EgoMoFlowAdapter(chooser(), {})
    position0 = adapter.start(obs)
    agents = obs.agents.shape[1]
    pushed = position0.clone()
    pushed[0, 1, -1] += torch.tensor([0.3, 0.0])
    off = nobody(3, agents)
    off[2, 3] = True
    together, _ = adapter.run(torch.cat([position0, pushed, position0]), off)
    assert not torch.allclose(together[1], together[0])  # der Schub wirkt
    for row, position in enumerate((position0, pushed, position0)):
        alone, _ = adapter.run(position, off[row:row + 1])
        assert torch.allclose(together[row], alone[0], atol=1e-6)


def test_gradient_through_the_chosen_candidate_matches_a_small_push():
    dtype = torch.float64
    obs = scene(dtype=dtype)
    adapter = EgoMoFlowAdapter(chooser(dtype=dtype), {})
    position0 = adapter.start(obs)
    base, _, jacobian = explain_t1_run.gradients_t1(adapter, position0, np.array([0]))
    column = jacobian[0, :, 1, -1, :]  # d(Punkt von Z bei t+1) / d(letzter beobachteter Punkt von Person 1)
    assert np.abs(column).max() > 1e-6
    step = 1e-5
    for axis in range(2):
        pushed = position0.clone()
        pushed[0, 1, -1, axis] += step
        moved, _ = adapter.run(pushed, nobody(1, obs.agents.shape[1]))
        assert torch.equal(adapter.calls[-1], adapter.calls[0])  # dieselbe Wahl wie im Grundlauf
        numeric = ((moved[0, 0, 0] - base[0, 0]) / step).detach().numpy()
        assert np.allclose(numeric, column[:, axis], rtol=1e-3, atol=1e-7)


def test_removed_neighbour_is_invisible_to_the_others():
    obs = scene()
    adapter = EgoMoFlowAdapter(chooser(), {})
    position0 = adapter.start(obs).requires_grad_(True)
    off = nobody(1, obs.agents.shape[1])
    off[0, 1] = True
    trajectory, _ = adapter.run(position0, off)
    grad = torch.autograd.grad(trajectory[0, 0, 0].sum(), position0)[0]
    assert float(grad[0, 1].abs().max()) == 0.0
    assert float(grad[0, 2].abs().max()) > 0.0


class Recorder:
    """Ersatz-Adapter: Die Wahl einer Person wechselt nur, wenn ihr Partner weggelassen (7) oder um mindestens 30 cm
    genau nach +x geschoben wird (3). So lässt sich prüfen, dass ``switches`` jeden Eingriff richtig zuordnet."""

    budget = 360  # Stapel zu 10 Zeilen: viele Aufrufe

    def __init__(self, position0: torch.Tensor, partner: dict[int, int]):
        self.position0, self.partner, self.calls = position0, partner, []

    def run(self, position, off):
        rows, agents = position.shape[:2]
        moved = position[:, :, -1] - self.position0[:, :, -1]
        index = torch.zeros((rows, agents, 1), dtype=torch.long)
        for row in range(rows):
            for person in range(agents):
                partner = self.partner[person]
                shift = moved[row, partner]
                if off is not None and bool(off[row, partner]):
                    index[row, person, 0] = 7
                elif float(shift.norm()) > 0.2 and float(shift[0]) > 0.99 * float(shift.norm()):
                    index[row, person, 0] = 3
        self.calls.append(index)
        return position[:, :, -1:].clone(), None


def test_switches_follow_the_order_of_the_interventions():
    position0 = torch.randn((1, 6, 8, 2), generator=torch.Generator().manual_seed(0))
    partner = {0: 2, 1: 4, 2: 0, 3: 5, 4: 1, 5: 3}
    directions, shifts = explain_t1_run.DIRECTIONS[24], (0.1, 0.3, 0.5)
    targets, senders = np.array([0, 1, 3]), np.array([0, 2, 4, 5])
    recorder = Recorder(position0, partner)
    base, _ = recorder.run(position0, None)  # Grundlauf wie in gradients_t1
    explain_t1_run.interventions(recorder, position0, base[0], targets, senders, directions, shifts, "punkt")
    assert len(recorder.calls) > 3
    out = switches(recorder.calls, targets, senders, len(directions), len(shifts))
    assert int(out["wechsel_null"]) == 0
    for z, target in enumerate(targets):
        for s, sender in enumerate(senders):
            if target == sender:
                assert out["wechsel_weg"][z, s] == -1 and (out["wechsel_schub"][z, s] == -1).all()
                continue
            hit = sender == partner[target]
            expected = np.zeros((len(directions), len(shifts)), np.int8)
            expected[0, 1:] = 1 if hit else 0  # nur +x (Richtung 0), nur 30 und 50 cm
            assert out["wechsel_weg"][z, s] == int(hit)
            assert np.array_equal(out["wechsel_schub"][z, s], expected)


def test_register_and_default_arguments():
    register()
    register()
    assert thinning_run.GROUPS[GROUP] == MODELS
    assert all(name in thinning_run.CHECKPOINTS for name in MODELS)
    assert _with_default(["--modelle", "x"], "--referenz", "") == ["--modelle", "x", "--referenz", ""]
    assert _with_default(["--referenz=a"], "--referenz", "") == ["--referenz=a"]
