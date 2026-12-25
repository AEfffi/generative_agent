"""Contract checks for the prototype; no claims about learned motion quality."""
from dataclasses import replace

import pytest
import torch

from agent_based_pedestrians.config import ModelConfig
from agent_based_pedestrians.data import Observation, Targets
from agent_based_pedestrians.evaluate import metric_sums
from agent_based_pedestrians.geometry import Walls, wall_features
from agent_based_pedestrians.intervention import edge_effect
from agent_based_pedestrians.model import EgoPolicy
from agent_based_pedestrians.rollout import advance, rollout
from agent_based_pedestrians.smoke import example
from agent_based_pedestrians.train import objective, train_batch


@pytest.fixture
def policy():
    torch.manual_seed(7)
    torch.set_num_threads(1)
    model = EgoPolicy(ModelConfig())
    # Nonzero residuals exercise social and wall paths before any training.
    torch.nn.init.normal_(model.head[-1].weight, std=0.03)
    return model


def test_initial_policy_is_constant_velocity():
    obs, _ = example()
    model = EgoPolicy(ModelConfig())
    expected = obs.history[:, :, -1] - obs.history[:, :, -2]
    torch.testing.assert_close(model(obs).displacement, expected)
    future = rollout(model, obs, 12).positions
    times = torch.arange(1, 13, dtype=obs.history.dtype)
    torch.testing.assert_close(future, obs.history[:, :, -1, None] + expected[:, :, None] * times[None, None, :, None])


def test_agent_order_does_not_change_decisions(policy):
    obs, _ = example()
    order = torch.tensor([1, 0])
    permuted = replace(obs, history=obs.history[:, order], valid=obs.valid[:, order],
                       agents=obs.agents[:, order])
    original = policy(obs)
    actual = policy(permuted)
    torch.testing.assert_close(actual.displacement, original.displacement[:, order])
    torch.testing.assert_close(actual.weights, original.weights[:, order][:, :, order])


def test_nan_padding_does_not_change_active_predictions_or_gradients(policy):
    obs, _ = example()
    padded = Observation(
        torch.cat((obs.history, torch.full((1, 1, 8, 2), float("nan"))), 1),
        torch.cat((obs.valid, torch.zeros(1, 1, 8, dtype=torch.bool)), 1),
        torch.tensor([[True, True, False]]), obs.walls)
    torch.testing.assert_close(rollout(policy, padded, 3).positions[:, :2],
                               rollout(policy, obs, 3).positions)
    rollout(policy, padded, 3).positions[:, :2].square().mean().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in policy.parameters())


def test_missing_previous_frame_is_not_a_measured_velocity():
    obs, _ = example()
    valid = obs.valid.clone()
    valid[:, :, -2] = False
    history = obs.history.clone()
    history[:, :, -2] = float("nan")
    changed = replace(obs, history=history, valid=valid)
    model = EgoPolicy(ModelConfig())
    torch.testing.assert_close(model(changed).displacement, torch.zeros(1, 2, 2))


def test_finite_segments_and_unknown_walls():
    walls = Walls(
        torch.tensor([[[[0., 0.], [1., 0.]], [[float("nan"), 0.], [0., 0.]]]]),
        torch.tensor([[[0., 1.], [float("nan"), 0.]]]),
        torch.tensor([[True, False]]))
    actual = wall_features(torch.tensor([[[2., 1.]]]), walls, 1.)
    expected = torch.tensor([[[2.**0.5, -1., -1., 0., 1., 1., 0., 0., 0., 0., 0., 0.]]])
    torch.testing.assert_close(actual, expected)


def test_neighbor_old_history_cannot_enter_receiver_hidden_state(policy):
    obs, _ = example()
    history = obs.history.clone()
    history[:, 1, :6, 0] += 100
    changed = replace(obs, history=history)
    torch.testing.assert_close(policy(obs).displacement[:, 0], policy(changed).displacement[:, 0],
                               rtol=0, atol=0)


def test_ego_training_ignores_future_context_labels(policy):
    obs, targets = example()
    selected = torch.tensor([[True, False]])
    modified = targets.position.clone()
    modified[:, :, 1:] = float("nan")
    modified[:, 1, 0] = float("nan")
    # Even strict evaluation membership must not influence training.
    changed = replace(targets, position=modified, strict=torch.zeros_like(targets.strict))
    loss, count = objective(policy, obs, targets, "ego_one_step", ego_mask=selected)
    grad = torch.autograd.grad(loss, tuple(policy.parameters()))
    other_loss, other_count = objective(policy, obs, changed, "ego_one_step", ego_mask=selected)
    other_grad = torch.autograd.grad(other_loss, tuple(policy.parameters()))
    assert count == other_count == 1
    torch.testing.assert_close(loss, other_loss, rtol=0, atol=0)
    for a, b in zip(grad, other_grad):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_rollout_is_synchronous_and_does_not_mutate_input(policy):
    obs, _ = example()
    before = obs.history.clone()
    first = policy(obs)
    advanced = advance(obs, first.displacement)
    second = policy(advanced)
    actual = rollout(policy, obs, 2)
    torch.testing.assert_close(actual.positions[:, :, 0], advanced.history[:, :, -1])
    torch.testing.assert_close(actual.displacements[:, :, 1], second.displacement)
    torch.testing.assert_close(obs.history, before, rtol=0, atol=0)


def test_joint_rollout_keeps_gradients_through_neighbor_actions(policy):
    obs, _ = example()
    simulation = rollout(policy, obs, 3)
    sensitivity = torch.autograd.grad(simulation.positions[0, 0, -1, 0],
                                      simulation.decisions[0].displacement)[0]
    assert torch.isfinite(sensitivity).all()
    assert sensitivity[0, 1].abs().sum() > 0


def test_gate_keeps_original_normalization_and_is_directed(policy):
    obs, _ = example()
    gate = torch.ones(1, 2, 2)
    gate[:, 0, 1] = 0
    base = policy(obs)
    changed = policy(obs, gate)
    torch.testing.assert_close(base.coefficients, changed.coefficients, rtol=0, atol=0)
    torch.testing.assert_close(base.displacement[:, 1], changed.displacement[:, 1], rtol=0, atol=0)
    assert not torch.equal(base.displacement[:, 0], changed.displacement[:, 0])
    effect = edge_effect(policy, obs, 0, [1], step=1, horizon=3)
    torch.testing.assert_close(effect["trajectory_delta_m"][0], torch.zeros(2), rtol=0, atol=0)
    torch.testing.assert_close(effect["trajectory_delta_m"][1], effect["direct_vector_m"],
                               rtol=0, atol=5e-7)


def test_no_social_policy_has_zero_edge_effect():
    obs, _ = example()
    model = EgoPolicy(ModelConfig(use_social=False))
    torch.nn.init.normal_(model.head[-1].weight, std=0.03)
    effect = edge_effect(model, obs, 0, [1], horizon=3)
    torch.testing.assert_close(effect["trajectory_delta_m"], torch.zeros(3, 2), rtol=0, atol=0)


def test_rollout_gradient_matches_finite_difference(policy):
    obs, _ = example()
    policy = policy.double()
    walls = Walls(obs.walls.segments.double(), obs.walls.normals.double(), obs.walls.valid)
    history = obs.history.double().requires_grad_(True)
    obs = replace(obs, history=history, walls=walls)

    def result(h):
        return rollout(policy, replace(obs, history=h), 3).positions[0, 0, -1, 0]

    derivative = torch.autograd.grad(result(history), history)[0][0, 1, -1, 0]
    plus, minus = history.detach().clone(), history.detach().clone()
    eps = 1e-5
    plus[0, 1, -1, 0] += eps
    minus[0, 1, -1, 0] -= eps
    finite = (result(plus) - result(minus)) / (2 * eps)
    torch.testing.assert_close(derivative, finite, atol=1e-7, rtol=1e-4)


def test_metrics_have_person_and_scene_denominators():
    agents = torch.tensor([[True, True], [True, False]])
    reference = torch.zeros(2, 2, 2, 2)
    prediction = reference.clone()
    prediction[0, :, :, 0] = torch.tensor([[1., 3.], [3., 5.]])
    prediction[1, 0, :, 0] = 6.
    prediction[1, 1] = float("nan")
    targets = Targets(reference, agents[..., None].expand(2, 2, 2), agents)
    sums = metric_sums(prediction, targets, agents)
    assert sums == {"ADE_sum": 12., "FDE_sum": 14., "JADE_sum": 9., "JFDE_sum": 10.,
                    "persons": 3, "scenes": 2, "horizon_steps": 2}


def test_empty_evaluation_cohort_has_zero_counts():
    obs, targets = example()
    targets = replace(targets, strict=torch.zeros_like(targets.strict))
    sums = metric_sums(targets.position, targets, obs.agents)
    assert sums["persons"] == sums["scenes"] == 0
    assert sums["ADE_sum"] == sums["JADE_sum"] == 0


def test_k1_metrics_match_existing_repository_metrics(policy):
    pytest.importorskip("model_comparison")  # Abgleich nur lokal: auf dem Cluster liegt eine ältere Fassung
    from simple_social_step.metrics import MetricAccumulator

    obs, targets = example()
    prediction = rollout(policy, obs, 12).positions.detach()
    sums = metric_sums(prediction, targets, obs.agents)
    native = MetricAccumulator(num_steps=12, horizons=(12,))
    distances = native.distances(prediction[:, None], targets.position)
    native.add(distances, targets.strict, targets.valid, obs.agents)
    for key in ("ADE", "FDE", "JADE", "JFDE"):
        assert sums[f"{key}_sum"] == pytest.approx(native.sums[f"{key}_avg"][0], rel=1e-6)


def test_group_intervention_and_all_off_control(policy):
    obs, _ = example()
    history = torch.cat((obs.history, obs.history[:, :1] + 0.2), 1)
    obs = replace(obs, history=history, valid=torch.ones(1, 3, 8, dtype=torch.bool),
                  agents=torch.ones(1, 3, dtype=torch.bool))
    effect = edge_effect(policy, obs, 0, [1, 2], horizon=2)
    no_social = EgoPolicy(replace(policy.config, use_social=False))
    no_social.load_state_dict(policy.state_dict())
    expected = no_social(obs).displacement[0, 0] - policy(obs).displacement[0, 0]
    torch.testing.assert_close(effect["direct_vector_m"], expected)


def test_no_wall_policy_is_independent_of_geometry():
    obs, _ = example()
    model = EgoPolicy(ModelConfig(use_walls=False))
    torch.nn.init.normal_(model.head[-1].weight, std=0.03)
    shifted = replace(obs.walls, segments=obs.walls.segments + 100)
    torch.testing.assert_close(model(obs).displacement,
                               model(replace(obs, walls=shifted)).displacement, rtol=0, atol=0)


@pytest.mark.parametrize("fill", [False, True])
def test_relative_own_position_ignores_where_the_scene_lies(fill):
    """Szene samt Wänden verschoben: Mit relativer eigener Bahn bleibt jeder Schritt gleich, mit absoluter nicht."""
    obs, _ = example()
    offset = torch.tensor([3.0, -1.5], dtype=obs.history.dtype)
    moved = replace(obs, history=obs.history + offset,
                    walls=replace(obs.walls, segments=obs.walls.segments + offset))
    steps = {}
    for own in ("absolute", "relative"):
        torch.manual_seed(7)
        model = EgoPolicy(ModelConfig(own_position=own, fill_history=fill, neighbor_track=True))
        torch.nn.init.normal_(model.head[-1].weight, std=0.03)
        steps[own] = (model(obs).displacement, model(moved).displacement)
    torch.testing.assert_close(*steps["relative"], rtol=0, atol=1e-5)
    assert (steps["absolute"][0] - steps["absolute"][1]).abs().max() > 1e-4
    with pytest.raises(ValueError):
        ModelConfig(own_position="local")


@pytest.mark.parametrize("mode,count", [("ego_one_step", 2), ("joint_rollout", 24)])
def test_training_updates_parameters(mode, count):
    obs, targets = example()
    model = EgoPolicy(ModelConfig())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = model.head[-1].weight.detach().clone()
    report = train_batch(model, optimizer, obs, targets, mode)
    assert report["valid_target_points"] == count
    assert torch.isfinite(torch.tensor(report["loss_m"]))
    assert not torch.equal(before, model.head[-1].weight)


def test_invalid_anchor_and_incomplete_strict_targets_fail():
    obs, targets = example()
    valid = obs.valid.clone()
    valid[0, 0, -1] = False
    with pytest.raises(ValueError, match="anchor"):
        replace(obs, valid=valid)
    future_valid = targets.valid.clone()
    future_valid[0, 0, 4] = False
    with pytest.raises(ValueError, match="Strict cohort"):
        metric_sums(targets.position, replace(targets, valid=future_valid), obs.agents)

