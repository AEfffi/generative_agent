"""All-sender step influence: batching equals the reference, gates really cut the edges, figures render."""
import numpy as np
import pytest
import torch

from model_comparison import step_influence, step_render
from model_comparison.influence import spdiff_direct_effects
from model_comparison.step_run import load_bundle, save_bundle
from spdiff_baseline.model import SPDiff, SPDiffConfig

NORMALIZATION = {"position_min": [-5.0, -2.0], "position_max": [5.0, 2.0],
                 "velocity_min": [-2.0, -2.0], "velocity_max": [2.0, 2.0]}


def tiny_scene(agents=6):
    generator = torch.Generator().manual_seed(3)
    time = torch.arange(8) * 0.4
    past = torch.zeros(1, agents, 8, 2)
    past[0, :, :, 0] = torch.rand(agents, 1, generator=generator) * 3 + time * (torch.rand(agents, 1, generator=generator) - 0.5)
    past[0, :, :, 1] = torch.rand(agents, 1, generator=generator) * 2
    return past, torch.ones(1, agents, 8, dtype=torch.bool), torch.ones(1, agents, dtype=torch.bool)


def trained_like_model():
    torch.manual_seed(1)
    model = SPDiff(SPDiffConfig(hidden_dim=16, history_dim=8, egnn_layers=2, diffusion_steps=8,
                                train_sampling_steps=2), NORMALIZATION).eval()
    for parameter in model.parameters():
        if parameter.ndim > 1:
            torch.nn.init.normal_(parameter, std=0.3)   # untrained heads would make every effect zero
    return model


def test_batched_all_sender_effects_equal_the_single_sender_reference():
    model, (past, valid, mask) = trained_like_model(), tiny_scene()
    options = {"horizon": 3, "seed": 5, "num_samples": 3, "fixed_index": 1, "sampling_steps": 4}
    batched = step_influence.spdiff_all_sender_effects(model, past, valid, mask, target=2, chunk=2, **options)
    senders = [index for index in range(6) if index != 2]
    reference = spdiff_direct_effects(model, past, valid, mask, horizon=3, target_index=2, sender_indices=senders,
                                      seed=5, num_samples=3, fixed_index=1, sampling_steps=4)
    assert batched["measured"][:, senders].all() and not batched["measured"][:, 2].any()
    np.testing.assert_allclose(batched["effect_vector_m"][:, senders], reference["effect_vector_m"][:, senders], atol=2e-6)
    np.testing.assert_allclose(batched["predictions"], reference["baseline_positions"], atol=2e-6)
    assert np.nanmax(np.abs(batched["effect_vector_m"])) > 1e-3
    assert np.isfinite(batched["share"]).all() and (batched["share"][:, 2] == 0).all()


def test_gating_all_senders_makes_the_target_blind_to_other_agents():
    model, (past, valid, mask) = trained_like_model(), tiny_scene()
    state = model.encode_history(past, valid, mask)
    noise = torch.randn(1, 6, 2, generator=torch.Generator().manual_seed(2))
    moved = past.clone()
    moved[0, [0, 1, 3, 4, 5]] += torch.tensor([2.0, -1.0])
    other = model.encode_history(moved, valid, mask)
    kwargs = {"sampling_steps": 3, "sampler": "ddim", "generator": None, "initial_noise": noise}
    open_a, open_b = (model._sample_step(item, **kwargs)[0, 2] for item in (state, other))
    assert not torch.allclose(open_a, open_b, atol=1e-5)
    with step_influence.spdiff_edge_gates(model, 2, [[0, 1, 3, 4, 5]]):
        gated_a, gated_b = (model._sample_step(item, **kwargs)[0, 2] for item in (state, other))
    torch.testing.assert_close(gated_a, gated_b, atol=1e-6, rtol=1e-6)
    assert not model.social_layers[0].messages._forward_hooks   # hooks are removed again


def test_gates_are_removed_even_when_sampling_fails():
    model = trained_like_model()
    with pytest.raises(RuntimeError, match="boom"):
        with step_influence.spdiff_edge_gates(model, 0, [[1]]):
            raise RuntimeError("boom")
    assert not model.social_layers[0].messages._forward_hooks
    assert not model.social_layers[0].force_coefficients._forward_hooks
    with pytest.raises(ValueError, match="no social graph"):
        step_influence.spdiff_edge_gates(SPDiff(SPDiffConfig(hidden_dim=8, history_dim=8, egnn_layers=1,
                                                            diffusion_steps=4, train_sampling_steps=1,
                                                            use_social=False), NORMALIZATION), 0, [[1]]).__enter__()


def synthetic(agents=7, steps=3, target=0):
    rng = np.random.default_rng(0)
    past = np.cumsum(rng.normal(0.2, 0.05, (agents, 4, 2)), axis=1)
    predictions = past[:, -1:, :] + np.cumsum(rng.normal(0.2, 0.05, (agents, steps, 2)), axis=1)
    effect = np.abs(rng.normal(0.004, 0.003, (steps, agents, 2)))
    measured = np.ones((steps, agents), dtype=bool)
    measured[:, target] = False
    raw = {"predictions": predictions, "effect_vector_m": np.where(measured[..., None], effect, np.nan),
           "measured": measured, "share": np.full((steps, agents), 0.1),
           "collective_vector_m": np.abs(rng.normal(0.01, 0.003, (steps, 2)))}
    return past, raw


def test_physical_analysis_and_top_senders_change_between_steps():
    past, raw = synthetic()
    analysis = step_influence.physical_analysis(raw, past, 0, 0.4)
    assert not analysis["direct"][:, 0].any() and analysis["direct"][:, 1:].all()
    tops = [[entry["agent"] for entry in step_influence.top_senders(analysis, step, 4)] for step in range(3)]
    assert all(0 not in top for top in tops) and len({tuple(top) for top in tops}) > 1
    values = [entry["effect_m"] for entry in step_influence.top_senders(analysis, 0, 4)]
    assert values == sorted(values, reverse=True)
    assert {entry["status"] for step in range(3) for entry in step_influence.top_senders(analysis, step, 6)} <= {
        "relevant", "rejected", "below_threshold"}


def test_figures_and_bundle_roundtrip(tmp_path):
    past, raw = synthetic()
    results = {}
    for key in step_influence.MODEL_KEYS:
        analysis = step_influence.physical_analysis(raw, past, 0, 0.4)
        results[key] = {"predictions": raw["predictions"], "share": raw["share"], "label": f"label {key}", "note": "",
                        **{name: analysis[name] for name in ("effects_m", "direct", "masks", "geometry", "collective_m")}}
    scene = {"past": past, "future": raw["predictions"] + 0.01, "future_valid": np.ones((7, 3), dtype=bool),
             "agent_ids": np.arange(100, 107), "context": np.ones(7, dtype=bool), "target": 0, "dt": 0.4,
             "horizon": 3, "title": "Test · synthetic"}
    scale = step_render.scale_for(results)
    for log_axis in (False, True):
        bars = step_render._bar_scale(results, 5, log_axis)
        frame = step_render.render_step(tmp_path / f"s{int(log_axis)}.png", 1, scene, results, scale_m=scale,
                                        top_k=5, log_axis=log_axis, banner="x", dpi=40, bar_scale=bars)
        assert frame.ndim == 3 and (tmp_path / f"s{int(log_axis)}.png").is_file()
    step_render.render_overview(tmp_path / "overview.png", scene, results, scale_m=scale)
    assert (tmp_path / "overview.png").is_file()
    save_bundle(tmp_path / "step_influence.npz", scene, results, {"preview": True})
    loaded_scene, loaded, manifest = load_bundle(tmp_path / "step_influence.npz")
    assert manifest == {"preview": True} and loaded_scene["target"] == 0
    np.testing.assert_allclose(loaded["gru"]["effects_m"], results["gru"]["effects_m"], equal_nan=True)
    assert loaded["moflow"]["masks"].keys() == results["moflow"]["masks"].keys()
