"""v1t: v1 plus kernel 4 m, learned pair gate and two mirror-invariant direction features.

The checks follow Gemini's list F8 of 29.11.: all switch combinations, mirror and rotation
symmetry of the pair layer, padding with extreme values, the history position scale, the
configuration against v1 and the old checkpoints.
"""
import math
from dataclasses import replace

import pytest
import torch

from simple_social_step import ROOT
from spdiff_baseline import common, train
from spdiff_baseline.model import SocialForceLayer, SPDiff, SPDiffConfig
from spdiff_baseline.tests.test_v2 import NORMALIZATION, V1_CHECKPOINT, future_of, pair_tensors, scene, small

V1T = dict(bandwidth_m=4.0, position_scale_m=1.5, use_pair_gate=True, use_direction_features=True)
V2B_CHECKPOINT = (ROOT / "downloads" / "spdiff_baseline" / "20261129T144514_v2b_full_seed42.EptwJwTw"
                  / "checkpoint_best.pt")
WIDTH = 12


def mirror(vectors):
    """Mirror image at the x axis (y -> -y)."""
    return vectors * torch.tensor([1.0, -1.0])


def rotate(vectors, angle):
    c, s = math.cos(angle), math.sin(angle)
    return vectors @ torch.tensor([[c, s], [-s, c]])


def layer_inputs(seed=7, agents=5):
    torch.manual_seed(seed)
    hidden, position, velocity, mask = pair_tensors(agents, WIDTH)
    return hidden, position, velocity, torch.randn(1, agents, 2), mask


# --- switches and old checkpoints ------------------------------------------------------------

@pytest.mark.parametrize("lateral, direction, geometry, coefficients", [
    (False, False, 4, 3),   # v1
    (False, True, 6, 3),    # v1t
    (True, False, 8, 5),    # v2a / v2b
])
def test_switch_combinations_set_the_pair_feature_width(lateral, direction, geometry, coefficients):
    layer = SocialForceLayer(WIDTH, use_pair_gate=True, use_lateral_force=lateral, use_direction_features=direction)
    assert layer.messages[0].in_features == 2 * WIDTH + geometry
    assert layer.force_coefficients.out_features == coefficients
    _, force = layer(*layer_inputs()[:4], torch.ones(1, 5, dtype=torch.bool), 4.0, 2.0)
    assert torch.isfinite(force).all()


def test_direction_features_with_lateral_force_are_rejected():
    with pytest.raises(ValueError, match="already contained"):
        SocialForceLayer(WIDTH, use_lateral_force=True, use_direction_features=True)
    with pytest.raises(ValueError, match="already contained"):
        small(use_lateral_force=True, use_direction_features=True)


def test_default_is_off_and_v1t_adds_only_gate_parameters():
    assert SPDiffConfig().use_direction_features is False
    v1, v1t = small(), small(**V1T)
    extra = set(v1t.state_dict()) - set(v1.state_dict())
    assert extra == {f"social_layers.{i}.gate.{name}" for i in range(2) for name in ("weight", "bias")}
    for name, value in v1.state_dict().items():
        expected = value.shape
        if name.endswith("messages.0.weight"):
            expected = (value.shape[0], value.shape[1] + 2)  # two more pair features
        assert v1t.state_dict()[name].shape == expected, name


@pytest.mark.skipif(not V1_CHECKPOINT.is_file(), reason="the v1 checkpoint exists only locally")
def test_real_v1_checkpoint_still_loads_strictly_and_bit_identically():
    model, payload = common.load_checkpoint(V1_CHECKPOINT)
    assert "use_direction_features" not in payload["model_config"]
    assert model.config.use_direction_features is False
    assert set(model.state_dict()) == set(payload["model"])
    for name, value in payload["model"].items():
        assert torch.equal(model.state_dict()[name], value)


@pytest.mark.skipif(not V2B_CHECKPOINT.is_file(), reason="the v2b checkpoint exists only locally")
def test_real_v2b_checkpoint_still_loads_strictly():
    model, payload = common.load_checkpoint(V2B_CHECKPOINT)
    assert model.config.use_lateral_force and not model.config.use_direction_features
    for name, value in payload["model"].items():
        assert torch.equal(model.state_dict()[name], value)


def test_v1t_checkpoint_roundtrip_keeps_the_switch_and_predictions(tmp_path):
    model = small(**V1T).eval()
    path = tmp_path / "v1t.pt"
    common.save_checkpoint(path, model)
    restored, _ = common.load_checkpoint(path)
    assert restored.config == model.config and restored.config.use_direction_features
    past, valid, mask = scene()
    noise = torch.randn(1, 2, 3, 4, 2)
    first = model.sample(past, valid, mask, horizon=3, num_samples=2, sampling_steps=3, initial_noise=noise)
    second = restored.sample(past, valid, mask, horizon=3, num_samples=2, sampling_steps=3, initial_noise=noise)
    assert torch.equal(first, second)


# --- what the direction features do -------------------------------------------------------------

def test_v1t_layer_is_mirror_and_rotation_equivariant_but_v2_is_not_mirror_invariant():
    hidden, position, velocity, noisy, mask = layer_inputs()
    torch.manual_seed(8)
    v1t = SocialForceLayer(WIDTH, use_pair_gate=True, use_direction_features=True)
    torch.manual_seed(8)
    v2 = SocialForceLayer(WIDTH, use_pair_gate=True, use_lateral_force=True)
    arguments = (mask, 4.0, 2.0)
    updated, force = v1t(hidden, position, velocity, noisy, *arguments)
    mirrored, mirrored_force = v1t(hidden, mirror(position), mirror(velocity), mirror(noisy), *arguments)
    torch.testing.assert_close(mirrored, updated, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(mirrored_force, mirror(force), atol=1e-6, rtol=1e-6)
    angle = 0.65
    turned, turned_force = v1t(hidden, rotate(position, angle), rotate(velocity, angle), rotate(noisy, angle), *arguments)
    torch.testing.assert_close(turned, updated, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(turned_force, rotate(force, angle), atol=1e-5, rtol=1e-5)
    # The left/right invariants of v2 change sign under a mirror image.
    plain, _ = v2(hidden, position, velocity, noisy, *arguments)
    flipped, _ = v2(hidden, mirror(position), mirror(velocity), mirror(noisy), *arguments)
    assert float((plain - flipped).detach().abs().max()) > 1e-4


def test_direction_features_tell_a_neighbour_ahead_from_one_behind():
    """Same distance, same velocity: v1 cannot tell ahead from behind, v1t can."""
    hidden = torch.randn(1, 1, WIDTH).expand(1, 2, WIDTH).clone()
    velocity = torch.tensor([[[1.2, 0.0], [1.2, 0.0]]])
    noisy = torch.zeros(1, 2, 2)
    mask = torch.ones(1, 2, dtype=torch.bool)
    ahead = torch.tensor([[[0.0, 0.0], [1.0, 0.0]]])
    behind = torch.tensor([[[0.0, 0.0], [-1.0, 0.0]]])
    for direction, differs in ((False, False), (True, True)):
        torch.manual_seed(9)
        layer = SocialForceLayer(WIDTH, use_pair_gate=True, use_direction_features=direction)
        first, _ = layer(hidden, ahead, velocity, noisy, mask, 4.0, 2.0)
        second, _ = layer(hidden, behind, velocity, noisy, mask, 4.0, 2.0)
        gap = float((first[0, 0] - second[0, 0]).detach().abs().max())
        assert (gap > 1e-5) == differs, (direction, gap)


def test_padding_with_extreme_values_does_not_reach_real_persons():
    hidden, position, velocity, noisy, _ = layer_inputs(agents=5)
    mask = torch.tensor([[True, True, True, False, False]])
    torch.manual_seed(10)
    layer = SocialForceLayer(WIDTH, use_pair_gate=True, use_direction_features=True)
    reference = layer(hidden, position, velocity, noisy, mask, 4.0, 2.0)
    extreme = [tensor.clone() for tensor in (hidden, position, velocity, noisy)]
    for tensor, value in zip(extreme, (1e3, 1e4, -1e3, 1e3)):
        tensor[:, 3:] = value
    updated, force = layer(*extreme, mask, 4.0, 2.0)
    torch.testing.assert_close(updated[:, :3], reference[0][:, :3], atol=0, rtol=0)
    torch.testing.assert_close(force[:, :3], reference[1][:, :3], atol=0, rtol=0)
    assert torch.count_nonzero(updated[:, 3:]) == 0 and torch.count_nonzero(force[:, 3:]) == 0
    # The same for the whole model with a padded slot far outside the scene.
    model = small(**V1T).eval()
    past, valid, mask = scene()
    noise = torch.randn(1, 2, 3, 4, 2)
    clean = model.sample(past, valid, mask, horizon=3, num_samples=2, sampling_steps=3, initial_noise=noise)
    far = past.clone()
    far[:, 3] = 1e4
    shifted = model.sample(far, valid, mask, horizon=3, num_samples=2, sampling_steps=3, initial_noise=noise)
    torch.testing.assert_close(shifted, clean, atol=0, rtol=0)


def test_position_scale_keeps_the_history_inputs_of_v1():
    past, valid, mask = scene()
    v1 = small()
    wide = small(bandwidth_m=4.0, position_scale_m=1.5)
    unscaled = small(bandwidth_m=4.0)
    assert float(wide.position_scale) == 1.5 and float(unscaled.position_scale) == 4.0
    reference = v1.history_embedding(v1.encode_history(past, valid, mask))
    torch.testing.assert_close(wide.history_embedding(wide.encode_history(past, valid, mask)), reference,
                               atol=0, rtol=0)
    other = unscaled.history_embedding(unscaled.encode_history(past, valid, mask))
    assert float((other - reference).detach().abs().max()) > 1e-5


def test_v1t_is_permutation_equivariant_and_trains_the_gate():
    model = small(**V1T).eval()
    past, valid, mask = scene()
    noise = torch.randn(1, 2, 3, 4, 2)
    original = model.sample(past, valid, mask, horizon=3, num_samples=2, sampling_steps=3, initial_noise=noise)
    order = torch.tensor([2, 0, 3, 1])
    permuted = model.sample(past[:, order], valid[:, order], mask[:, order], horizon=3, num_samples=2,
                            sampling_steps=3, initial_noise=noise[:, :, :, order])
    torch.testing.assert_close(permuted, original[:, :, order], atol=2e-6, rtol=2e-6)
    model.train()
    future, observed = future_of(past)
    result = model.training_loss(past, valid, mask, future, observed, generator=torch.Generator().manual_seed(1))
    result["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    for layer in model.social_layers:
        assert float(layer.gate.weight.grad.abs().sum()) > 0
        assert float(layer.messages[0].weight.grad[:, -2:].abs().sum()) > 0  # direction features learn


# --- configuration -----------------------------------------------------------------------------

def test_v1t_configuration_differs_from_v1_only_in_the_neighbourhood():
    v1 = common.load_settings(profile="full")
    v1t = common.load_settings(ROOT / "spdiff_baseline" / "config_v1t.yaml", "full")
    train._validate_settings(v1t, 4, None)
    changed = {key for key in v1t["model"] if v1t["model"][key] != v1["model"].get(key)}
    assert changed == {"bandwidth_m", "position_scale_m", "use_pair_gate", "use_direction_features"}
    assert set(v1["model"]) <= set(v1t["model"])
    assert (v1t["model"]["bandwidth_m"], v1t["model"]["position_scale_m"]) == (4.0, 1.5)
    assert v1t["model"]["use_pair_gate"] and v1t["model"]["use_direction_features"]
    assert "use_lateral_force" not in v1t["model"] and "per_axis_acceleration_scale" not in v1t["model"]
    for part in ("training", "evaluation", "data"):
        assert v1t[part] == v1[part], part
    config = {**v1t["model"], "acceleration_scale_mps2": 0.5}
    model = SPDiff(SPDiffConfig(**config), NORMALIZATION)
    assert model.social_layers[0].messages[0].in_features == 2 * 64 + 6
    assert replace(model.config, bandwidth_m=1.5, position_scale_m=None, use_pair_gate=False,
                   use_direction_features=False) == SPDiffConfig(**{**v1["model"], "acceleration_scale_mps2": 0.5})
