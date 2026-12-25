"""Opt-in v2 switches: v1 stays exactly v1, and each v2 lever does what it claims."""
from dataclasses import replace

import pytest
import torch
from torch import nn

from simple_social_step import ROOT
from simple_social_step.data import SceneBatch, SceneInputs, SceneMeta, SceneTargets
from spdiff_baseline import common, train
from spdiff_baseline.model import SocialForceLayer, SPDiff, SPDiffConfig
from spdiff_baseline.tests.test_training import fake_environment, invoke_train

NORMALIZATION = {
    "position_min": [-5.0, -2.0], "position_max": [5.0, 2.0],
    "velocity_min": [-2.0, -2.0], "velocity_max": [2.0, 2.0],
}
V2 = dict(use_pair_gate=True, use_lateral_force=True, dropout=0.1, social_scale_init=0.25,
          per_axis_acceleration_scale=True, acceleration_scale_xy_mps2=(0.35, 0.65),
          bandwidth_m=4.0, position_scale_m=1.5)
V2_FIELDS = ("use_pair_gate", "use_lateral_force", "dropout", "social_scale_init",
             "per_axis_acceleration_scale", "acceleration_scale_xy_mps2", "position_scale_m")
V1_CHECKPOINT = ROOT / "outputs" / "spdiff_baseline" / "full_seed42_server_20261027" / "checkpoint_best.pt"


def small(**options):
    config = SPDiffConfig(hidden_dim=12, history_dim=10, egnn_layers=2, diffusion_steps=8, train_sampling_steps=2)
    torch.manual_seed(5)
    return SPDiff(replace(config, **options), NORMALIZATION)


def scene():
    time = torch.arange(8) * 0.4
    past = torch.zeros((1, 4, 8, 2))
    past[0, 0, :, 0] = time * 0.6
    past[0, 1, :, 0] = 3.0 - time * 0.4
    past[0, 1, :, 1] = 0.5
    past[0, 2, :, 0] = 1.0
    past[0, 2, :, 1] = 1.5 - time * 0.1
    valid = torch.ones((1, 4, 8), dtype=torch.bool)
    valid[0, 2, :5] = False
    mask = torch.tensor([[True, True, True, False]])  # last slot is padding
    return past, valid, mask


def future_of(past):
    future = past[:, :, -1:, :].expand(-1, -1, 3, -1).clone()
    future[:, 0, :, 0] += torch.arange(1, 4) * 0.24
    future[:, 1, :, 1] += torch.arange(1, 4) * 0.05
    return future, torch.ones(future.shape[:3], dtype=torch.bool)


def pair_tensors(agents=4, width=12):
    position = torch.randn(1, agents, 2) * 1.5
    velocity = torch.randn(1, agents, 2)
    mask = torch.ones(1, agents, dtype=torch.bool)
    return torch.randn(1, agents, width), position, velocity, mask


# --- v1 stays v1 -------------------------------------------------------------------------

def test_defaults_are_exactly_the_v1_architecture():
    config = SPDiffConfig()
    assert tuple(getattr(config, name) for name in V2_FIELDS) == (False, False, 0.0, 0.05, False, None, None)
    model = small()
    assert not any(isinstance(module, nn.Dropout) for module in model.modules())
    layer = model.social_layers[0]
    assert not hasattr(layer, "gate")
    assert layer.messages[0].in_features == 2 * 12 + 4 and layer.force_coefficients.out_features == 3
    assert "acc_scale" not in model.state_dict() and model._axis_scale() is None
    torch.testing.assert_close(model.acc_scale, torch.full((2,), 2.0))
    assert float(model.position_scale) == 1.5 and float(model.social_scale.detach()) == pytest.approx(0.05)
    gated = small(use_pair_gate=True)
    extra = set(gated.state_dict()) - set(model.state_dict())
    assert extra == {f"social_layers.{i}.gate.{name}" for i in range(2) for name in ("weight", "bias")}
    assert set(model.state_dict()) <= set(gated.state_dict())


@pytest.mark.skipif(not V1_CHECKPOINT.is_file(), reason="the v1 checkpoint exists only locally, not on the server")
def test_real_v1_checkpoint_loads_strictly_with_v1_defaults():
    model, payload = common.load_checkpoint(V1_CHECKPOINT)
    assert not set(V2_FIELDS) & set(payload["model_config"])  # saved before the switches existed
    assert set(model.state_dict()) == set(payload["model"])
    for name, value in payload["model"].items():
        assert torch.equal(model.state_dict()[name], value)
    assert tuple(getattr(model.config, name) for name in V2_FIELDS) == (False, False, 0.0, 0.05, False, None, None)
    torch.testing.assert_close(model.acc_scale, torch.full((2,), 0.5029))
    assert float(model.position_scale) == 1.5 and model._axis_scale() is None


def test_checkpoints_without_v2_fields_load_with_the_dataclass_defaults(tmp_path):
    model = small().eval()
    path = tmp_path / "before_v2.pt"
    common.save_checkpoint(path, model)
    payload = torch.load(path, weights_only=False)
    for name in V2_FIELDS:
        del payload["model_config"][name]
    torch.save(payload, path)
    restored, _ = common.load_checkpoint(path)
    assert restored.config == model.config
    for name, value in model.state_dict().items():
        assert torch.equal(restored.state_dict()[name], value)


def test_v2_checkpoint_roundtrip_keeps_switches_and_predictions(tmp_path):
    model = small(**V2).eval()
    path = tmp_path / "v2.pt"
    common.save_checkpoint(path, model)
    restored, _ = common.load_checkpoint(path)
    assert restored.config == model.config
    torch.testing.assert_close(restored.acc_scale, torch.tensor([0.35, 0.65]))
    past, valid, mask = scene()
    noise = torch.randn(1, 2, 3, 4, 2)
    first = model.sample(past, valid, mask, horizon=3, num_samples=2, sampling_steps=3, initial_noise=noise)
    second = restored.sample(past, valid, mask, horizon=3, num_samples=2, sampling_steps=3, initial_noise=noise)
    assert torch.equal(first, second)


# --- lateral force, gate, per-axis scales ----------------------------------------------------

def test_head_on_force_is_longitudinal_in_v1_and_can_turn_sideways_in_v2():
    """Two persons on the x axis walking at each other; zero noisy acceleration."""
    torch.manual_seed(3)
    position = torch.tensor([[[-1.0, 0.0], [1.0, 0.0]]])
    velocity = torch.tensor([[[1.2, 0.0], [-1.2, 0.0]]])
    noisy = torch.zeros(1, 2, 2)
    mask = torch.ones(1, 2, dtype=torch.bool)
    hidden = torch.randn(1, 1, 12).expand(1, 2, 12).clone()  # identical states: a mirror-symmetric pair
    _, force = SocialForceLayer(12)(hidden, position, velocity, noisy, mask, 1.5, 2.0)
    assert torch.count_nonzero(force[..., 1]) == 0  # r and dv both lie on the x axis
    lateral = SocialForceLayer(12, use_pair_gate=True, use_lateral_force=True)
    _, force = lateral(hidden, position, velocity, noisy, mask, 4.0, 2.0)
    assert float(force[..., 1].detach().abs().min()) > 1e-5
    # Identical pair messages give opposite forces: both turn to the same side of their
    # own heading, so they pass each other instead of only braking.
    torch.testing.assert_close(force[0, 0], -force[0, 1], atol=1e-7, rtol=0)


def test_open_gate_reproduces_the_ungated_layer_and_a_closed_gate_removes_pairs():
    torch.manual_seed(4)
    hidden, position, velocity, mask = pair_tensors()
    noisy = torch.randn(1, 4, 2)
    plain = SocialForceLayer(12)
    gated = SocialForceLayer(12, use_pair_gate=True)
    gated.load_state_dict({**gated.state_dict(), **plain.state_dict()})
    with torch.no_grad():
        gated.gate.weight.zero_()
        gated.gate.bias.fill_(40.0)  # sigmoid = 1 in float32
    arguments = (hidden, position, velocity, noisy, mask, 1.5, 2.0)
    torch.testing.assert_close(gated(*arguments), plain(*arguments), atol=0, rtol=0)
    with torch.no_grad():
        gated.gate.bias.fill_(-40.0)
    updated, force = gated(*arguments)
    assert float(force.detach().abs().max()) < 1e-12
    expected = hidden + gated.update(torch.cat((hidden, torch.zeros_like(hidden)), dim=-1))
    torch.testing.assert_close(updated, expected, atol=1e-6, rtol=1e-6)


def test_per_axis_scales_keep_all_five_force_terms_in_physical_directions():
    """Normalized noise with axis_scale gives the same pair features and force as physical noise."""
    torch.manual_seed(6)
    hidden, position, velocity, mask = pair_tensors()
    physical_noise = torch.randn(1, 4, 2)
    axis = torch.tensor([0.6, 1.3])
    layer = SocialForceLayer(12, use_pair_gate=True, use_lateral_force=True)
    reference_hidden, reference_force = layer(hidden, position, velocity, physical_noise, mask, 4.0, 2.0)
    scaled_hidden, scaled_force = layer(hidden, position, velocity, physical_noise / axis, mask, 4.0, 2.0,
                                        axis_scale=axis)
    torch.testing.assert_close(scaled_hidden, reference_hidden, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(scaled_force * axis, reference_force, atol=1e-6, rtol=1e-5)


def test_per_axis_target_scale_is_used_and_inverted_per_component():
    model = small(**V2).eval()
    scale = torch.tensor([0.35, 0.65])
    assert model.acc_scale.shape == (2,) and "acc_scale" not in model.state_dict()
    torch.testing.assert_close(model._axis_scale(), scale / scale.square().mean().sqrt())
    past, valid, mask = scene()
    state = model.encode_history(past, valid, mask)
    acceleration = torch.tensor([[[0.5, -0.25], [-1.0, 0.0], [0.0, 0.5], [0.0, 0.0]]])
    advanced = model.advance(state, acceleration)
    torch.testing.assert_close(model.acceleration_target(state, advanced.position), acceleration,
                               atol=1e-6, rtol=1e-5)
    noise = torch.randn(1, 4, 2) * mask[..., None]
    with torch.no_grad():
        sampled = model._sample_step(state, sampling_steps=1, sampler="ddim", generator=None, initial_noise=noise)
        clean = model.denoise(noise, torch.tensor([7]), state)
    torch.testing.assert_close(sampled, clean * scale, atol=1e-7, rtol=1e-6)


def test_denoising_target_is_divided_per_axis(monkeypatch):
    """With a zero denoiser the loss is the mean squared, per-axis normalized teacher target."""
    model = small(**V2, rollout_weight=0.0).eval()
    past, valid, mask = scene()
    future, observed = future_of(past)
    monkeypatch.setattr(model, "_predict_clean", lambda noisy, *args, **kwargs: torch.zeros_like(noisy))
    result = model.training_loss(past, valid, mask, future, observed, generator=torch.Generator().manual_seed(1))
    teacher = model.teacher_accelerations(past, valid, mask, future, observed)
    assert float(teacher[:, 0].abs().max()) > 0.5 and float(teacher[:, 1].abs().max()) > 0.2
    per_axis = (teacher / torch.tensor([0.35, 0.65])).square().sum(-1).mean()
    torch.testing.assert_close(result["denoise_loss"], per_axis)
    scalar = (teacher / (0.5 * (0.35**2 + 0.65**2)) ** 0.5).square().sum(-1).mean()
    assert not torch.isclose(per_axis, scalar)


def test_equal_per_axis_scales_reproduce_the_scalar_scale():
    scalar = small(acceleration_scale_mps2=0.5).eval()
    axes = small(acceleration_scale_mps2=0.5, per_axis_acceleration_scale=True,
                 acceleration_scale_xy_mps2=(0.5, 0.5)).eval()
    assert set(scalar.state_dict()) == set(axes.state_dict())
    torch.testing.assert_close(axes._axis_scale(), torch.ones(2), atol=0, rtol=0)
    past, valid, mask = scene()
    options = dict(horizon=3, num_samples=2, sampling_steps=3, initial_noise=torch.randn(1, 2, 3, 4, 2))
    torch.testing.assert_close(axes.sample(past, valid, mask, **options), scalar.sample(past, valid, mask, **options))
    future, observed = future_of(past)
    losses = [network.training_loss(past, valid, mask, future, observed,
                                    generator=torch.Generator().manual_seed(2))["loss"] for network in (scalar, axes)]
    torch.testing.assert_close(losses[1], losses[0])


def test_v2_is_permutation_equivariant_keeps_padding_empty_and_trains_the_gate():
    model = small(**V2).eval()
    past, valid, mask = scene()
    noise = torch.randn(1, 2, 3, 4, 2)
    original = model.sample(past, valid, mask, horizon=3, num_samples=2, sampling_steps=3, initial_noise=noise)
    order = torch.tensor([2, 0, 3, 1])
    permuted = model.sample(past[:, order], valid[:, order], mask[:, order], horizon=3, num_samples=2,
                            sampling_steps=3, initial_noise=noise[:, :, :, order])
    torch.testing.assert_close(permuted, original[:, :, order], atol=2e-6, rtol=2e-6)
    assert torch.count_nonzero(original[:, :, 3]) == 0
    model.train()
    future, observed = future_of(past)
    result = model.training_loss(past, valid, mask, future, observed, generator=torch.Generator().manual_seed(1))
    result["loss"].backward()
    assert float(result["rollout_loss"].detach()) > 0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    for layer in model.social_layers:
        assert float(layer.gate.weight.grad.abs().sum()) > 0
        assert float(layer.force_coefficients.weight.grad[3:].abs().sum()) > 0  # lateral coefficients learn


def test_dropout_acts_only_in_training_mode_and_is_reproduced_by_checkpointing():
    model = small(**V2)
    assert sum(isinstance(module, nn.Dropout) for module in model.modules()) == 2 + 2 * 2
    past, valid, mask = scene()
    state = model.encode_history(past, valid, mask)
    noisy, step = torch.randn(1, 4, 2), torch.tensor([3])
    with torch.no_grad():
        model.eval()
        assert torch.equal(model.denoise(noisy, step, state), model.denoise(noisy, step, state))
        model.train()
        assert not torch.equal(model.denoise(noisy, step, state), model.denoise(noisy, step, state))
    future, observed = future_of(past)
    gradients = []
    for checkpointing in (True, False):
        network = small(**V2, gradient_checkpointing=checkpointing).train()
        torch.manual_seed(11)  # the dropout masks come from the ambient RNG
        result = network.training_loss(past, valid, mask, future, observed,
                                       generator=torch.Generator().manual_seed(12))
        result["loss"].backward()
        gradients.append([parameter.grad for parameter in network.parameters()])
    for checked, direct in zip(*gradients):
        assert (checked is None) == (direct is None)
        if checked is not None:
            torch.testing.assert_close(checked, direct, atol=1e-6, rtol=1e-5)


# --- settings, configurations and training -----------------------------------------------------

@pytest.mark.parametrize("model, training, message", [
    ({"acceleration_scale_xy_mps2": [0.3, 0.6]}, {}, "requires per_axis"),
    ({"per_axis_acceleration_scale": True}, {}, "two positive"),
    ({"per_axis_acceleration_scale": True, "acceleration_scale_xy_mps2": [0.3]}, {}, "two positive"),
    ({"per_axis_acceleration_scale": True, "acceleration_scale_xy_mps2": [0.3, -1.0]}, {}, "two positive"),
    ({}, {"ema_decay": 1.0}, "ema_decay"),
    ({}, {"ema_decay": 0}, "ema_decay"),
    ({}, {"validate_every_epochs": 0}, "validate_every_epochs"),
])
def test_invalid_v2_settings_are_rejected(model, training, message):
    settings = common.load_settings(profile="smoke")
    settings["model"].update(model)
    settings["training"].update(training)
    with pytest.raises(ValueError, match=message):
        train._validate_settings(settings, 1, None)


def test_v2_configurations_are_valid_and_differ_only_in_the_rollout_recipe():
    v1 = common.load_settings(profile="full")
    assert not set(V2_FIELDS) & set(v1["model"])
    assert "ema_decay" not in v1["training"] and "validate_every_epochs" not in v1["training"]
    a = common.load_settings(ROOT / "spdiff_baseline" / "config_v2.yaml", "full")
    b = common.load_settings(ROOT / "spdiff_baseline" / "config_v2_r005.yaml", "full")
    for settings in (a, b):
        train._validate_settings(settings, 4, None)
        model, training, evaluation = settings["model"], settings["training"], settings["evaluation"]
        assert model["use_pair_gate"] and model["use_lateral_force"] and model["per_axis_acceleration_scale"]
        assert (model["bandwidth_m"], model["position_scale_m"], model["dropout"]) == (4.0, 1.5, 0.1)
        assert not model["fixed_traction"] and model["use_absolute_position"]
        assert (training["ema_decay"], training["epochs"], training["validate_every_epochs"]) == (0.995, 80, 2)
        assert evaluation["sampling_steps"] == evaluation["final_sampling_steps"] == 20
    assert {key for key in a["model"] if a["model"][key] != b["model"][key]} == {"rollout_weight"}
    assert {key for key in a["training"] if a["training"][key] != b["training"][key]} == {"batch_size", "curriculum"}
    assert a["evaluation"] == b["evaluation"] and a["data"] == b["data"]
    assert (a["model"]["rollout_weight"], b["model"]["rollout_weight"], b["model"]["train_sampling_steps"]) == (0.0, 0.05, 5)


def test_scale_estimate_reports_the_rms_of_each_axis():
    time = torch.arange(11) * 0.4
    positions = torch.stack((0.5 * 0.3 * time.square(), 0.5 * 0.9 * time.square()), dim=-1)[None, None]
    batch = SceneBatch(
        SceneInputs(positions[:, :, :4], torch.ones(1, 1, 4, dtype=torch.bool), torch.ones(1, 1, dtype=torch.bool)),
        SceneTargets(positions[:, :, 4:], torch.ones(1, 1, 7, dtype=torch.bool),
                     torch.ones(1, 1, dtype=torch.bool), torch.ones(1, 1, dtype=torch.bool)),
        SceneMeta([0], [0], [0], ["fixture"], torch.zeros(1, 1, dtype=torch.long)),
    )
    config = {**SPDiffConfig(hidden_dim=8, history_dim=8, egnn_layers=1, diffusion_steps=4,
                             train_sampling_steps=1).to_dict(),
              "acceleration_scale_mps2": "auto", "per_axis_acceleration_scale": True,
              "acceleration_scale_xy_mps2": "auto", "use_pair_gate": True, "use_lateral_force": True}
    info = train.estimate_acceleration_scale([batch], config, NORMALIZATION)
    assert info["rms_per_component_mps2"] == pytest.approx([0.3, 0.9], abs=1e-3)
    assert info["scale_mps2"] == pytest.approx(((0.3**2 + 0.9**2) / 2) ** 0.5, abs=1e-3)


def v2_environment(monkeypatch, tmp_path):
    settings = fake_environment(monkeypatch, tmp_path)
    settings["model"].update(use_pair_gate=True, use_lateral_force=True, dropout=0.1, social_scale_init=0.25,
                             bandwidth_m=4.0, position_scale_m=1.5, acceleration_scale_mps2="auto",
                             per_axis_acceleration_scale=True, acceleration_scale_xy_mps2=[0.3, 0.6])
    settings["training"].update(ema_decay=0.9)
    return settings


def test_ema_training_resumes_exactly_and_selects_the_ema_weights(monkeypatch, tmp_path):
    v2_environment(monkeypatch, tmp_path)
    invoke_train(monkeypatch, "whole")
    invoke_train(monkeypatch, "split", "--stop-after-updates", "1")
    partial_path = tmp_path / "runs" / "split" / "checkpoint_last.pt"
    invoke_train(monkeypatch, "split", "--resume", str(partial_path))
    whole_model, whole = common.load_checkpoint(tmp_path / "runs" / "whole" / "checkpoint_last.pt")
    split_model, split = common.load_checkpoint(partial_path)
    assert whole["update"] == split["update"] == 4 and split["best_score"] == whole["best_score"]
    for key, value in whole_model.state_dict().items():
        assert torch.equal(split_model.state_dict()[key], value)
    for key, value in whole["ema_model"].items():
        assert torch.equal(split["ema_model"][key], value)
    assert any(not torch.equal(whole["ema_model"][key], value) for key, value in whole_model.state_dict().items())
    best_model, best = common.load_checkpoint(tmp_path / "runs" / "whole" / "checkpoint_best.pt")
    assert best["weights"] == "ema" and best["ema_decay"] == 0.9 and "ema_model" not in best
    assert best_model.config.acceleration_scale_xy_mps2 == (0.3, 0.6)
    assert whole["acceleration_scale_info"]["per_axis_mps2"] == [0.3, 0.6]
    if best["update"] == whole["update"]:
        for key, value in whole["ema_model"].items():
            assert torch.equal(best_model.state_dict()[key], value)


def test_single_update_best_checkpoint_equals_the_ema_state(monkeypatch, tmp_path):
    v2_environment(monkeypatch, tmp_path)
    invoke_train(monkeypatch, "one", "--max-updates", "1")
    best_model, best = common.load_checkpoint(tmp_path / "runs" / "one" / "checkpoint_best.pt")
    raw_model, last = common.load_checkpoint(tmp_path / "runs" / "one" / "checkpoint_last.pt")
    assert best["update"] == last["update"] == 1
    for key, value in last["ema_model"].items():
        assert torch.equal(best_model.state_dict()[key], value)
    assert any(not torch.equal(best_model.state_dict()[key], value) for key, value in raw_model.state_dict().items())


def test_automatic_per_axis_scale_is_resolved_and_stored(monkeypatch, tmp_path):
    settings = v2_environment(monkeypatch, tmp_path)
    settings["model"]["acceleration_scale_xy_mps2"] = "auto"
    estimate = {"scale_mps2": 0.5, "num_targets": 9, "std_per_component_mps2": [0.3, 0.6],
                "rms_per_component_mps2": [0.31, 0.62], "source": "fixture"}
    monkeypatch.setattr(train, "estimate_acceleration_scale", lambda *args: dict(estimate))
    invoke_train(monkeypatch, "auto_axes", "--stop-after-updates", "1")
    path = tmp_path / "runs" / "auto_axes" / "checkpoint_last.pt"
    model, payload = common.load_checkpoint(path)
    assert model.config.acceleration_scale_mps2 == 0.5
    assert model.config.acceleration_scale_xy_mps2 == (0.31, 0.62)
    torch.testing.assert_close(model.acc_scale, torch.tensor([0.31, 0.62]))
    invoke_train(monkeypatch, "auto_axes", "--resume", str(path))
    resumed, final = common.load_checkpoint(path)
    assert resumed.config.acceleration_scale_xy_mps2 == (0.31, 0.62) and final["update"] == 4
    assert final["acceleration_scale_info"] == payload["acceleration_scale_info"]


def test_validation_every_second_epoch_and_at_the_end(monkeypatch, tmp_path):
    settings = v2_environment(monkeypatch, tmp_path)
    settings["training"].update(epochs=3, max_updates=None, validate_every_updates=None, validate_every_epochs=2)
    invoke_train(monkeypatch, "sparse")
    _, last = common.load_checkpoint(tmp_path / "runs" / "sparse" / "checkpoint_last.pt")
    assert [entry["epoch"] for entry in last["history"] if entry["kind"] == "val"] == [2, 3]
    assert last["update"] == 6
