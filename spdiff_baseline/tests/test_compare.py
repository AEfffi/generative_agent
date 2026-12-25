"""Scientific comparison contracts and scene-stable sampling."""
import copy
from types import SimpleNamespace

import pytest
import torch

from simple_social_step.data import DataSettings, SceneTargets
from spdiff_baseline import compare, evaluate


NORM = {"position_min": [-2., -2.], "position_max": [2., 2.],
        "velocity_min": [-1., -1.], "velocity_max": [1., 1.]}


def payload():
    return {"settings": {"data": {"directory": "/tmp/shared", "past_frames": 3,
                                  "future_frames": 3, "dt": .4, "subset": "bi2009"}},
            "model_config": {"dt": .4}, "normalization": copy.deepcopy(NORM)}


def test_comparison_rejects_different_data_or_units():
    reference = payload()
    for key, value in (("dt", .2), ("past_frames", 4), ("future_frames", 6), ("subset", "other")):
        changed = copy.deepcopy(reference)
        changed["settings"]["data"][key] = value
        with pytest.raises(ValueError, match="Data contract differs"):
            compare.validate_pair(reference, changed)
    changed = copy.deepcopy(reference)
    changed["normalization"]["position_max"][0] = 20.
    with pytest.raises(ValueError, match="normalization differs"):
        compare.validate_pair(reference, changed)
    changed = copy.deepcopy(reference)
    changed["settings"]["data"]["directory"] = "/tmp/relocated"
    with pytest.raises(ValueError, match="directories differ"):
        compare.validate_pair(reference, changed)
    assert compare.validate_pair(reference, changed, "/tmp/shared").directory == "/tmp/shared"


def test_moflow_config_rejects_rotation_horizon_and_unequal_k():
    class Config(dict):
        def __getattr__(self, key):
            try:
                return self[key]
            except KeyError:
                raise AttributeError(key) from None

    cfg = Config(past_frames=3, future_frames=3, target_dt=.4, rotate=False,
                 rotate_aug=False, data_norm="min_max", denoising_head_preds=20)
    settings = DataSettings(past_frames=3, future_frames=3)
    compare.validate_moflow_config(cfg, settings, 20)
    for key, value in (("rotate", True), ("future_frames", 12), ("target_dt", 1.),
                       ("denoising_head_preds", 10)):
        altered = Config(cfg, **{key: value})
        with pytest.raises(ValueError):
            compare.validate_moflow_config(altered, settings, 20)


def test_causal_moflow_batch_omits_all_future_information():
    source = {key: torch.zeros(1) for key in (
        "past_traj_original_scale", "past_traj", "context_mask", "prediction_mask",
        "past_valid_mask", "agent_ids", "fut_traj", "fut_traj_original_scale",
        "fut_traj_vel", "target_mask", "future_valid_mask")}
    causal = compare.causal_moflow_batch(source, torch.device("cpu"))
    assert {"past_traj_original_scale", "context_mask", "prediction_mask"} <= causal.keys()
    assert not {"fut_traj", "fut_traj_original_scale", "fut_traj_vel", "target_mask", "future_valid_mask"} & causal.keys()


def test_fixed_sample_mean_and_oracle_are_distinct():
    mask = torch.ones((1, 1), dtype=torch.bool)
    targets = SceneTargets(torch.zeros((1, 1, 3, 2)), torch.ones((1, 1, 3), dtype=torch.bool), mask, mask)
    samples = torch.zeros((1, 2, 1, 3, 2))
    samples[:, 0, ..., 0] = 2.
    values = evaluate.SampleMetrics(3, .4, fixed_index=0)
    values.add(samples, targets)
    result = values.summary("fixture")
    assert result["fixed_index"]["ADE"] == [2.]
    assert result["mean_trajectory"]["ADE"] == [1.]
    assert result["all_samples"]["ADE_min"] == [0.]
    assert result["all_samples"]["ADE_avg"] == [1.]
    assert "ORACLE" in result["all_samples"]["note"]
    report = {"split": "val", "num_scenes": 1, "subset_evaluation": True,
              "models": {"fixture": {"protocols": result}}}
    text = evaluate.markdown_report(report)
    assert "Best-of-2 ORACLE" in text
    assert "subset evaluation: True" in text


class TinyScenes:
    def __init__(self):
        self.scenes = [{"recording_name": "fixture", "scene_id": i} for i in range(3)]

    def __len__(self):
        return len(self.scenes)

    def __getitem__(self, index):
        agents = index + 1
        past = torch.zeros((agents, 3, 6))
        past[..., 0] = torch.arange(3) * .1
        future = torch.zeros((agents, 3, 2))
        future[..., 0] = torch.arange(1, 4) * .1
        mask = torch.ones(agents, dtype=torch.bool)
        return {
            "past_traj": past, "past_traj_original_scale": past,
            "fut_traj": future, "fut_traj_original_scale": future,
            "fut_traj_vel": torch.zeros_like(future),
            "past_valid_mask": torch.ones((agents, 3), dtype=torch.bool),
            "future_valid_mask": torch.ones((agents, 3), dtype=torch.bool),
            "context_mask": mask, "prediction_mask": mask, "target_mask": mask,
            "indexes": torch.tensor([index]), "agent_ids": torch.arange(agents),
            "scene_id": torch.tensor(index), "start_frame": torch.tensor(index * 10),
        }


class FixedNoiseModel:
    config = SimpleNamespace(diffusion_steps=5)

    def __init__(self):
        self.seeds = []

    def eval(self):
        return self

    def sample(self, past, valid, mask, *, horizon, num_samples, seed, **kwargs):
        self.seeds.append(seed)
        generator = torch.Generator().manual_seed(seed)
        return past[:, None, :, -1:, :].expand(-1, num_samples, -1, horizon, -1) + torch.rand(
            1, num_samples, mask.shape[1], horizon, 2, generator=generator)


def test_scene_seeds_and_metrics_do_not_depend_on_loader_batch_size():
    dataset = TinyScenes()
    model = FixedNoiseModel()
    settings = DataSettings(past_frames=3, future_frames=3)
    a = evaluate.evaluate_model(model, dataset, settings, num_samples=2, sampling_steps=2,
                                seed=90, batch_size=1)
    assert model.seeds == [90, 91, 92]
    model.seeds.clear()
    b = evaluate.evaluate_model(model, dataset, settings, num_samples=2, sampling_steps=2,
                                seed=90, batch_size=3)
    assert model.seeds == [90, 91, 92]
    assert a["protocols"] == b["protocols"]
    assert a["cohort_and_data_sha256"] == b["cohort_and_data_sha256"]


def test_all_three_models_use_same_single_dataset_and_targets(monkeypatch):
    dataset = TinyScenes()
    spdiff = FixedNoiseModel()

    class GRU(torch.nn.Module):
        def rollout(self, past, valid, mask, *, horizon):
            return SimpleNamespace(positions=past[:, :, -1:, :].expand(-1, -1, horizon, -1))

    class Config(dict):
        def __getattr__(self, key):
            try:
                return self[key]
            except KeyError:
                raise AttributeError(key) from None

    cfg = Config(past_frames=3, future_frames=3, target_dt=.4, rotate=False,
                 rotate_aug=False, data_norm="min_max", denoising_head_preds=2,
                 fut_traj_min=[0., 0.], fut_traj_max=[1., 1.])
    runtime = SimpleNamespace(cfg=cfg, checkpoint="fixture_moflow.pt", model_config="fixture.yml",
                              model=GRU(), device=torch.device("cpu"))
    spdiff.parameters = lambda: iter(())
    monkeypatch.setattr(compare, "load_checkpoint", lambda *args: (spdiff, payload()))
    monkeypatch.setattr(compare, "load_gru_checkpoint", lambda *args: (GRU(), payload(), "social_gru"))
    monkeypatch.setattr(compare, "load_moflow_runtime", lambda *args: runtime)
    monkeypatch.setattr(compare, "train_normalization", lambda cfg: NORM)
    monkeypatch.setattr(compare, "validate_data_hashes", lambda *args: {})
    built = []
    monkeypatch.setattr(compare, "build_split", lambda settings, split, cfg: built.append(split) or dataset)
    seen = []

    def moflow(runtime, kind, raw, seed):
        seen.append((int(raw["scene_id"][0]), seed))
        anchor = raw["past_traj_original_scale"][:, :, -1:, :2]
        return anchor[:, None].expand(-1, 2, -1, 3, -1)

    monkeypatch.setattr(compare, "predict_moflow", moflow)
    report = compare.compare_checkpoints("spdiff.pt", "gru.pt", "moflow.pt", num_samples=2,
                                         sampling_steps=2, max_scenes=2, seed=11)
    assert built == ["val"]
    assert seen == [(0, 11), (1, 12)]
    assert report["subset_evaluation"]
    assert report["num_scenes"] == 2
    target_counts = [group["protocols"][next(iter(group["protocols"]))]["num_target_slots"]
                     for group in report["models"].values()]
    assert target_counts == [3, 3, 3, 3]


def test_outputs_do_not_overwrite_existing_directory(tmp_path):
    marker = tmp_path / "keep.txt"
    marker.write_text("existing")
    with pytest.raises(FileExistsError):
        evaluate.write_outputs(tmp_path, {})
    assert marker.read_text() == "existing"


def test_sample_spread_and_its_ratio_to_the_mean_trajectory_error():
    mask = torch.ones((1, 1), dtype=torch.bool)
    future = torch.zeros((1, 1, 3, 2))
    future[..., 0] = 0.5
    targets = SceneTargets(future, torch.ones((1, 1, 3), dtype=torch.bool), mask, mask)
    samples = torch.zeros((1, 3, 1, 3, 2))
    samples[:, 0, ..., 0] = 1.0
    samples[:, 1, ..., 0] = -1.0                        # samples +1, -1, 0 around a mean of 0
    values = evaluate.SampleMetrics(3, .4)
    values.add(samples, targets)
    result = values.summary("fixture")["all_samples"]
    assert result["sample_spread_per_step_m"] == pytest.approx([1.0, 1.0, 1.0])   # unbiased over K
    assert result["spread_to_mean_error_ratio_per_step"] == pytest.approx([2.0, 2.0, 2.0])
    single = evaluate.SampleMetrics(3, .4)
    single.add(samples[:, :1], targets)
    assert single.summary("fixture")["all_samples"]["sample_spread_per_step_m"] == [0.0, 0.0, 0.0]
    report = {"split": "val", "num_scenes": 1, "subset_evaluation": True,
              "models": {"fixture": {"protocols": values.summary("fixture")}}}
    assert "Sample spread" in evaluate.markdown_report(report)


def test_reports_use_the_long_sampling_chain_unless_overridden():
    payload = {"settings": {"evaluation": {"sampling_steps": 5, "final_sampling_steps": 50, "num_samples": 4,
                                           "seed": 9, "sampler": "ddim"}},
               "model_config": {"diffusion_steps": 50}}
    assert evaluate.sampling_options(payload)["sampling_steps"] == 50
    assert evaluate.sampling_options(payload, sampling_steps=5)["sampling_steps"] == 5
    assert evaluate.sampling_options(payload, sampler="ddpm")["sampling_steps"] == 50
    del payload["settings"]["evaluation"]["final_sampling_steps"]
    assert evaluate.sampling_options(payload)["sampling_steps"] == 5
