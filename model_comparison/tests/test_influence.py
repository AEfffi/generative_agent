"""Pairing, gate semantics and source-preserving influence diagnostics."""

import pytest
import torch

from model_comparison.influence import (
    fixed_sample_noise, gru_direct_effects, spdiff_direct_effects, spdiff_edge_gate,
)
from simple_social_step.model import SocialGRU, SocialGRUConfig
from spdiff_baseline.model import SPDiff, SPDiffConfig


NORMALIZATION = {
    "position_min": [-5., -2.], "position_max": [5., 2.],
    "velocity_min": [-2., -2.], "velocity_max": [2., 2.],
}


def scene():
    past = torch.zeros((1, 3, 4, 2))
    past[0, 0, :, 0] = torch.arange(4) * .2
    past[0, 1, :, 0] = 1.5 - torch.arange(4) * .1
    past[0, 1, :, 1] = .5
    past[0, 2, :, 1] = 1.
    return past, torch.ones((1, 3, 4), dtype=torch.bool), torch.ones((1, 3), dtype=torch.bool)


def model(social=True):
    torch.manual_seed(12)
    return SPDiff(SPDiffConfig(hidden_dim=8, history_dim=8, egnn_layers=2,
                             diffusion_steps=5, train_sampling_steps=2,
                             gradient_checkpointing=False, use_social=social), NORMALIZATION).eval()


def test_spdiff_bank_noise_and_baseline_match_original_sampling():
    network = model()
    past, valid, mask = scene()
    expected = network.sample(past, valid, mask, horizon=3, num_samples=4, seed=82,
                              sampling_steps=3)[:, 2]
    result = spdiff_direct_effects(network, past, valid, mask, horizon=3, target_index=0,
                                  sender_indices=[1, 2], seed=82, sampling_steps=3,
                                  num_samples=4, fixed_index=2)
    torch.testing.assert_close(torch.from_numpy(result["baseline_positions"]), expected[0], atol=0, rtol=0)
    assert result["max_single_vs_bank_error_m"] < 2e-5
    assert result["measured_mask"][:, 1:].all()
    assert not result["measured_mask"][:, 0].any()
    assert torch.isnan(torch.from_numpy(result["effect_m"][:, 0])).all()
    assert (result["effect_m"][:, 1:] >= 0).all()
    selected = fixed_sample_noise(network, past, horizon=3, num_samples=4, seed=82, fixed_index=2)
    assert selected.shape == (3, 3, 2)


def test_gate_removes_messages_and_coefficient_bias_then_cleans_up_on_error():
    network = model()
    layer = network.social_layers[0]
    before = {name: tensor.clone() for name, tensor in network.state_dict().items()}
    hidden = torch.randn((1, 3, 8))
    past, valid, mask = scene()
    state = network.encode_history(past, valid, mask)
    noisy = torch.randn((1, 3, 2))
    captured = []
    observer = layer.force_coefficients.register_forward_hook(lambda _m, _a, output: captured.append(output.detach().clone()))
    try:
        with spdiff_edge_gate(network, 0, 1):
            # Register observer after our diagnostic hook, so it sees the gate.
            observer.remove()
            observer = layer.force_coefficients.register_forward_hook(
                lambda _m, _a, output: captured.append(output.detach().clone()))
            layer(hidden, state.position, state.velocity, noisy, mask, 1.5, network.velocity_scale)
            assert torch.count_nonzero(captured[-1][0, 0, 1]) == 0
            raise RuntimeError("test cleanup")
    except RuntimeError as error:
        assert str(error) == "test cleanup"
    finally:
        observer.remove()
    assert all(not entry.messages._forward_hooks and not entry.force_coefficients._forward_hooks
               for entry in network.social_layers)
    for name, tensor in network.state_dict().items():
        torch.testing.assert_close(tensor, before[name], atol=0, rtol=0)


def test_spdiff_no_social_has_zero_effect_and_preserves_global_rng():
    network = model(social=False)
    rng = torch.random.get_rng_state().clone()
    result = spdiff_direct_effects(network, *scene(), horizon=2, target_index=0,
                                  sender_indices=[1], num_samples=3, sampling_steps=2)
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert (result["effect_m"][:, 1] == 0).all()
    with pytest.raises(ValueError, match="DDIM only"):
        spdiff_direct_effects(network, *scene(), horizon=2, target_index=0,
                             sender_indices=[1], sampler="ddpm")


def test_gru_baseline_matches_free_rollout_and_no_social_effect_is_zero():
    torch.manual_seed(1)
    network = SocialGRU(SocialGRUConfig(hidden_dim=8, pair_hidden_dim=8, message_dim=4,
                                     use_social=False), NORMALIZATION).eval()
    with torch.no_grad():
        network.head[-1].weight.normal_(std=.1)
    past, valid, mask = scene()
    expected = network.rollout(past, valid, mask, horizon=3).positions[0]
    result = gru_direct_effects(network, past, valid, mask, horizon=3, target_index=0,
                               sender_indices=[1, 2])
    torch.testing.assert_close(torch.from_numpy(result["baseline_positions"]), expected, atol=0, rtol=0)
    assert (result["effect_m"][:, 1:] == 0).all()


def test_gate_preserves_other_receivers_and_fixed_denominator():
    network = model()
    layer = network.social_layers[0]
    hidden = torch.randn((1, 3, 8))
    state = network.encode_history(*scene())
    noisy = torch.randn((1, 3, 2))
    args = (hidden, state.position, state.velocity, noisy, state.agent_mask, 1.5, network.velocity_scale)
    baseline_h, baseline_f = layer(*args)
    # Explicitly compute the removed pair's vector numerator and normalization.
    relative_p = state.position[:, None] - state.position[:, :, None]
    relative_v = (state.velocity[:, None] - state.velocity[:, :, None]) / network.velocity_scale
    relative_n = noisy[:, None] - noisy[:, :, None]
    distance2 = relative_p.square().sum(-1, keepdim=True)
    geometry = torch.cat((distance2 / 1.5**2, relative_v.square().sum(-1, keepdim=True),
                          (relative_p * relative_v).sum(-1, keepdim=True) / 1.5,
                          relative_n.square().sum(-1, keepdim=True)), -1)
    pairs = torch.cat((hidden[:, :, None].expand(-1, -1, 3, -1),
                       hidden[:, None].expand(-1, 3, -1, -1), geometry), -1)
    message = layer.messages(pairs)
    coefficients = layer.force_coefficients(message).tanh()
    force = (coefficients[..., :1] * relative_p / 1.5 + coefficients[..., 1:2] * relative_v
             + coefficients[..., 2:] * relative_n)
    weights = torch.exp(-.5 * distance2[..., 0] / 1.5**2) * ~torch.eye(3, dtype=torch.bool)[None]
    removed = force[0, 0, 1] * weights[0, 0, 1] / (1 + weights[0, 0].sum())
    with spdiff_edge_gate(network, 0, 1):
        gated_h, gated_f = layer(*args)
    torch.testing.assert_close(gated_f[0, 0], baseline_f[0, 0] - removed)
    torch.testing.assert_close(gated_h[:, 1:], baseline_h[:, 1:], atol=0, rtol=0)
    torch.testing.assert_close(gated_f[:, 1:], baseline_f[:, 1:], atol=0, rtol=0)


def test_invalid_sender_or_target_is_rejected_before_sampling():
    network = model()
    with pytest.raises(ValueError, match="other real"):
        spdiff_direct_effects(network, *scene(), horizon=2, target_index=0, sender_indices=[0])
    with pytest.raises(ValueError, match="unique"):
        spdiff_direct_effects(network, *scene(), horizon=2, target_index=0, sender_indices=[1, 1])
