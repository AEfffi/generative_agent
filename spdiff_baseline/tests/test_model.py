"""Behavioral checks for the adapted next-state diffusion contract."""

from dataclasses import replace

import pytest
import torch

from spdiff_baseline.model import SPDiff, SPDiffConfig


NORMALIZATION = {
    "position_min": [-5.0, -2.0], "position_max": [5.0, 2.0],
    "velocity_min": [-2.0, -2.0], "velocity_max": [2.0, 2.0],
}


def make_model(**options):
    config = SPDiffConfig(hidden_dim=12, history_dim=10, egnn_layers=2,
                          diffusion_steps=8, train_sampling_steps=2)
    torch.manual_seed(123)
    return SPDiff(replace(config, **options), NORMALIZATION)


def scene():
    time = torch.arange(8) * 0.4
    past = torch.zeros((1, 3, 8, 2))
    past[0, 0, :, 0] = time * 0.6
    past[0, 1, :, 0] = 3.0 - time * 0.4
    past[0, 1, :, 1] = 0.5
    past[0, 2, :, 0] = 1.0
    past[0, 2, :, 1] = 1.5
    valid = torch.ones((1, 3, 8), dtype=torch.bool)
    valid[0, 2, :6] = False
    mask = torch.ones((1, 3), dtype=torch.bool)
    return past, valid, mask


def test_next_acceleration_has_immediate_correct_position_effect():
    model = make_model()
    state = model.encode_history(*scene())
    acceleration = torch.tensor([[[0.5, -0.25], [-1.0, 0.0], [0.0, 0.5]]])
    advanced = model.advance(state, acceleration)
    torch.testing.assert_close(advanced.velocity, state.velocity + acceleration * 0.4)
    torch.testing.assert_close(advanced.position, state.position + state.velocity * 0.4 + acceleration * 0.4**2)
    torch.testing.assert_close(model.acceleration_target(state, advanced.position), acceleration,
                               atol=1e-6, rtol=1e-5)


def test_causal_kinematics_and_unknown_single_point_history():
    model = make_model()
    past, valid, mask = scene()
    valid[0, 2, :-1] = False
    state = model.encode_history(past, valid, mask)
    torch.testing.assert_close(state.velocity[0, :2, 0], torch.tensor([0.6, -0.4]))
    assert not state.velocity_known[0, 2]
    assert not state.acceleration_known[0, 2]
    assert torch.count_nonzero(state.velocity[0, 2]) == 0
    # A sole observed position carries no fabricated motion direction.
    assert torch.count_nonzero(state.intent_velocity[0, 2]) == 0


def test_sampling_seed_is_repeatable_and_does_not_change_ambient_rng():
    model = make_model().eval()
    args = scene()
    state = torch.random.get_rng_state().clone()
    first = model.sample(*args, horizon=4, num_samples=3, seed=77, sampling_steps=3)
    assert torch.equal(torch.random.get_rng_state(), state)
    repeated = model.sample(*args, horizon=4, num_samples=3, seed=77, sampling_steps=3)
    torch.testing.assert_close(first, repeated, atol=0, rtol=0)
    different = model.sample(*args, horizon=4, num_samples=3, seed=78, sampling_steps=3)
    assert not torch.equal(first, different)
    assert first.shape == (1, 3, 3, 4, 2)


def test_agent_permutation_with_corresponding_noise_permutates_samples():
    model = make_model().eval()
    past, valid, mask = scene()
    noise = torch.randn((1, 2, 3, 3, 2))
    permutation = torch.tensor([2, 0, 1])
    original = model.sample(past, valid, mask, horizon=3, num_samples=2,
                            initial_noise=noise, sampling_steps=3)
    permuted = model.sample(past[:, permutation], valid[:, permutation], mask[:, permutation],
                            horizon=3, num_samples=2, initial_noise=noise[:, :, :, permutation], sampling_steps=3)
    torch.testing.assert_close(permuted, original[:, :, permutation], atol=2e-6, rtol=2e-6)


def test_padding_and_missing_past_values_cannot_change_real_predictions():
    model = make_model().eval()
    past, valid, mask = scene()
    noise = torch.randn((1, 2, 3, 3, 2))
    reference = model.sample(past, valid, mask, horizon=3, num_samples=2,
                             initial_noise=noise, sampling_steps=2)
    poisoned = past.clone()
    poisoned[~valid] = float("nan")
    poisoned = torch.cat((poisoned, torch.full((1, 1, 8, 2), float("nan"))), dim=1)
    padded_valid = torch.cat((valid, torch.ones((1, 1, 8), dtype=torch.bool)), dim=1)
    padded_mask = torch.cat((mask, torch.zeros((1, 1), dtype=torch.bool)), dim=1)
    padded_noise = torch.cat((noise, torch.full((1, 2, 3, 1, 2), float("nan"))), dim=3)
    actual = model.sample(poisoned, padded_valid, padded_mask, horizon=3, num_samples=2,
                          initial_noise=padded_noise, sampling_steps=2)
    torch.testing.assert_close(actual[:, :, :3], reference, atol=2e-6, rtol=2e-6)
    assert torch.count_nonzero(actual[:, :, 3]) == 0


def test_sample_rolls_its_own_state_forward_synchronously(monkeypatch):
    model = make_model()
    past, valid, mask = scene()
    seen = []

    def known_acceleration(state, **kwargs):
        seen.append(state)
        return torch.ones_like(state.position) * torch.tensor([0.5, 0.0])

    monkeypatch.setattr(model, "_sample_step", known_acceleration)
    output = model.sample(past, valid, mask, horizon=3, num_samples=2, sampling_steps=2)
    assert len(seen) == 3
    torch.testing.assert_close(seen[1].position.reshape(1, 2, 3, 2), output[:, :, :, 0])
    torch.testing.assert_close(seen[2].position.reshape(1, 2, 3, 2), output[:, :, :, 1])
    torch.testing.assert_close(seen[2].velocity, seen[0].velocity + torch.tensor([0.4, 0.0]))
    torch.testing.assert_close(seen[1].intent_velocity, seen[0].intent_velocity)


def test_invalid_future_values_have_no_effect_on_loss_or_gradients():
    model = make_model()
    past, valid, mask = scene()
    future = past[:, :, -1:, :].expand(-1, -1, 4, -1).clone()
    future[:, 0, :, 0] += torch.arange(1, 5) * 0.24
    observed = torch.ones((1, 3, 4), dtype=torch.bool)
    observed[:, 0, 2:] = False
    observed[:, 2] = False
    first = model.training_loss(past, valid, mask, future, observed,
                                generator=torch.Generator().manual_seed(42))
    first["loss"].backward()
    gradients = {name: parameter.grad.clone() for name, parameter in model.named_parameters() if parameter.grad is not None}
    model.zero_grad(set_to_none=True)
    poisoned = future.clone()
    poisoned[~observed] = float("nan")
    second = model.training_loss(past, valid, mask, poisoned, observed,
                                 generator=torch.Generator().manual_seed(42))
    second["loss"].backward()
    for key in ("loss", "denoise_loss", "rollout_loss", "num_valid"):
        torch.testing.assert_close(first[key], second[key], atol=0, rtol=0)
    for name, parameter in model.named_parameters():
        if name in gradients:
            torch.testing.assert_close(parameter.grad, gradients[name], atol=0, rtol=0)


def test_free_sampler_preserves_gradients_and_ignores_invalid_past_gradients():
    model = make_model()
    past, valid, mask = scene()
    past = past.requires_grad_()
    predicted = model.sample(past, valid, mask, horizon=3, num_samples=2, sampling_steps=2)
    predicted.square().mean().backward()
    assert torch.isfinite(past.grad).all()
    assert torch.count_nonzero(past.grad[~valid]) == 0
    assert model.output[-1].weight.grad.norm() > 0
    assert model.social_scale.grad.abs() > 0


def test_targetless_scene_has_connected_zero_loss_and_isolated_agent_is_finite():
    model = make_model()
    past, valid, mask = scene()
    future = torch.full((1, 3, 3, 2), float("nan"))
    observed = torch.zeros((1, 3, 3), dtype=torch.bool)
    loss = model.training_loss(past, valid, mask, future, observed)
    assert loss["num_valid"] == 0
    assert loss["loss"] == 0
    loss["loss"].backward()
    isolated = model.sample(past[:, :1], valid[:, :1], mask[:, :1], horizon=3,
                            num_samples=1, sampling_steps=2)
    assert isolated.shape == (1, 1, 1, 3, 2)
    assert torch.isfinite(isolated).all()


def test_diffusion_schedule_and_ddpm_contract():
    model = make_model()
    assert model.alpha_bar[-1] < 1e-3
    assert torch.all(model.alpha_bar[1:] < model.alpha_bar[:-1])
    with pytest.raises(ValueError, match="full trained"):
        model.sample(*scene(), horizon=1, num_samples=1, sampler="ddpm", sampling_steps=2)
    ddpm = model.sample(*scene(), horizon=2, num_samples=2, sampler="ddpm")
    assert torch.isfinite(ddpm).all()
    with pytest.raises(ValueError, match="valid anchor"):
        past, valid, mask = scene()
        valid[:, :, -1] = False
        model.sample(past, valid, mask, horizon=1)


def test_checkpointing_preserves_full_training_gradients():
    checked = make_model(gradient_checkpointing=True)
    direct = make_model(gradient_checkpointing=False)
    direct.load_state_dict(checked.state_dict())
    past, valid, mask = scene()
    future = past[:, :, -1:, :].expand(-1, -1, 3, -1).clone()
    future[:, 0, :, 0] += torch.arange(1, 4) * 0.24
    observed = torch.ones((1, 3, 3), dtype=torch.bool)
    for model in (checked, direct):
        result = model.training_loss(past, valid, mask, future, observed,
                                     generator=torch.Generator().manual_seed(123))
        result["loss"].backward()
    for (left_name, left), (right_name, right) in zip(checked.named_parameters(), direct.named_parameters()):
        assert left_name == right_name
        assert (left.grad is None) == (right.grad is None)
        if left.grad is not None:
            torch.testing.assert_close(left.grad, right.grad, atol=1e-6, rtol=1e-5)


def test_no_social_control_removes_neighbor_influence():
    social = make_model().eval()
    independent = make_model(use_social=False).eval()
    past, valid, mask = scene()
    noise = torch.randn((1, 2, 2, 3, 2))
    moved = past.clone()
    moved[:, 1, :, 0] += 20
    for model, expected_same in ((social, False), (independent, True)):
        first = model.sample(past, valid, mask, horizon=2, num_samples=2,
                              initial_noise=noise, sampling_steps=2)
        second = model.sample(moved, valid, mask, horizon=2, num_samples=2,
                               initial_noise=noise, sampling_steps=2)
        assert torch.equal(first[:, :, 0], second[:, :, 0]) == expected_same


def test_absolute_position_is_an_explicit_switch():
    """Without the position input the network is blind to where in the scene a person is."""
    past, valid, mask = scene()
    noise = torch.randn((1, 2, 2, 3, 2))
    shift = torch.tensor([4.0, -2.0])
    for use_absolute_position in (False, True):
        model = make_model(use_absolute_position=use_absolute_position).eval()
        torch.nn.init.normal_(model.output[-1].weight, std=0.5)  # output starts at zero otherwise
        base = model.sample(past, valid, mask, horizon=2, num_samples=2, initial_noise=noise, sampling_steps=2)
        moved = model.sample(past + shift, valid, mask, horizon=2, num_samples=2,
                             initial_noise=noise, sampling_steps=2)
        invariant = torch.allclose(moved, base + shift, atol=1e-5)
        assert invariant == (not use_absolute_position)


def test_motion_is_learned_by_default_and_fixed_force_is_only_an_ablation():
    time = torch.arange(8) * 0.4
    past = torch.zeros((1, 2, 8, 2))
    past[0, 0, :, 0] = 0.5 * 1.0 * time.square()          # accelerating: last velocity > mean velocity
    past[0, 1, :, 1] = 1.0 + time * 0.3
    valid = torch.ones((1, 2, 8), dtype=torch.bool)
    mask = torch.ones((1, 2), dtype=torch.bool)
    assert SPDiffConfig().fixed_traction is False and SPDiffConfig().use_absolute_position is True
    for fixed in (False, True):
        model = make_model(fixed_traction=fixed, use_social=False).eval()
        state = model.encode_history(past, valid, mask)
        prediction = model.denoise(torch.zeros(1, 2, 2), torch.tensor([3]), state)
        force = (state.intent_velocity - state.velocity) / model.config.intent_relaxation_s
        assert force.abs().max() > 0.1
        if fixed:
            torch.testing.assert_close(prediction, force / model.config.acceleration_scale_mps2)
        else:
            assert prediction.abs().max() == 0   # zero-initialised head: nothing is pre-defined
