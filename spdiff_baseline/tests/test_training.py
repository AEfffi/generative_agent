"""Isolation and exact deterministic continuation of real optimization steps."""
import copy
import sys

import pytest
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from simple_social_step.data import SceneBatch, SceneInputs, SceneMeta, SceneTargets
from spdiff_baseline import common, train
from spdiff_baseline.model import SPDiff, SPDiffConfig

NORMALIZATION = {
    "position_min": [-7.0, -1.5], "position_max": [7.2, 4.9],
    "velocity_min": [-2.2, -1.6], "velocity_max": [2.4, 1.8],
}


def test_checkpoint_identity_roundtrip_and_rejects_other_models(tmp_path):
    model = SPDiff(SPDiffConfig(hidden_dim=8, history_dim=8, egnn_layers=1, diffusion_steps=4,
                               train_sampling_steps=1), NORMALIZATION).eval()
    path = tmp_path / "checkpoint.pt"
    common.save_checkpoint(path, model, update=3, format="wrong", model_id="wrong")
    restored, payload = common.load_checkpoint(path)
    assert (payload["format"], payload["model_id"], payload["update"]) == (
        "spdiff_baseline/v1", "spdiff_causal_juelich_v1", 3,
    )
    for name, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value, atol=0, rtol=0)
    assert not path.with_suffix(".pt.tmp").exists()
    wrong = tmp_path / "gru.pt"
    torch.save({"format": "simple_social_step/v1", "model": {}}, wrong)
    with pytest.raises(ValueError, match="spdiff_baseline/v1"):
        common.load_checkpoint(wrong)


def test_existing_run_cannot_be_reused_even_when_empty(tmp_path):
    path = common.fresh_directory(tmp_path / "run")
    with pytest.raises(FileExistsError):
        common.fresh_directory(path)
    marker = path / "checkpoint_best.pt"
    marker.write_bytes(b"preserve")
    with pytest.raises(FileExistsError):
        common.fresh_directory(path)
    assert marker.read_bytes() == b"preserve"


def test_resume_contract_freezes_training_evaluation_and_data():
    settings = common.load_settings(profile="smoke")
    allowed = copy.deepcopy(settings)
    allowed["config_path"] = "/relocated/config.yaml"
    allowed["training"]["max_minutes"] = 2
    assert train.resume_contract(allowed) == train.resume_contract(settings)
    for section, key, value in (
        ("training", "epochs", 9), ("model", "use_social", False),
        ("evaluation", "num_samples", 9), ("evaluation", "seed", 123),
        ("data", "directory", "another_dataset"),
    ):
        changed = copy.deepcopy(settings)
        changed[section][key] = value
        assert train.resume_contract(changed) != train.resume_contract(settings)


class TinyScenes(Dataset):
    """Synthetic optimization fixture, not alternative experiment data."""

    def __init__(self, split):
        self.split = split

    def __len__(self):
        return 4 if self.split == "train" else 2

    def __getitem__(self, index):
        return index


def tiny_batch(indices):
    size = len(indices)
    past = torch.zeros(size, 2, 3, 2)
    future = torch.zeros(size, 2, 3, 2)
    for b, index in enumerate(indices):
        for agent in range(2):
            sign = 1 if agent == 0 else -1
            past[b, agent, :, 0] = sign * (torch.arange(3) * 0.1 + index * 0.03)
            past[b, agent, :, 1] = agent * 0.6
            future[b, agent] = past[b, agent, -1]
            future[b, agent, :, 0] += sign * (torch.arange(1, 4) * 0.1 + 0.01 * torch.arange(1, 4).square())
    valid = torch.ones(size, 2, 3, dtype=torch.bool)
    agents = torch.ones(size, 2, dtype=torch.bool)
    return SceneBatch(
        SceneInputs(past, valid, agents),
        SceneTargets(future, valid.clone(), agents, agents),
        SceneMeta(list(indices), list(indices), [0] * size, ["fixture"] * size,
                  torch.arange(2).expand(size, -1)),
    )


def fake_environment(monkeypatch, tmp_path):
    settings = common.load_settings(profile="smoke")
    settings["output_root"] = str(tmp_path / "runs")
    settings["config_path"] = str(tmp_path / "fixture.yaml")
    settings["data"].update(past_frames=3, future_frames=3)
    settings["model"].update(hidden_dim=8, history_dim=8, egnn_layers=1,
                              diffusion_steps=4, train_sampling_steps=1)
    settings["evaluation"].update(num_samples=2, sampling_steps=2, final_sampling_steps=3, batch_size=2)
    settings["training"].update(epochs=2, max_updates=4, max_minutes=None, batch_size=2,
                                max_train_scenes=None, max_val_scenes=None,
                                curriculum=[[0.0, 3]], validate_every_updates=1)
    monkeypatch.setattr(train, "load_settings", lambda *args: copy.deepcopy(settings))
    monkeypatch.setattr(train, "build_split", lambda data, split, cfg: TinyScenes(split))
    monkeypatch.setattr(train, "train_normalization", lambda cfg: copy.deepcopy(NORMALIZATION))
    monkeypatch.setattr(train, "describe_split", lambda data: {"recordings": [data.split]})
    monkeypatch.setattr(train, "file_sha256", lambda path: path.name)
    monkeypatch.setattr(train, "source_hashes", lambda: {"synthetic_fixture": "unchanged"})

    def loader(dataset, batch_size, shuffle, indices=None, **kwargs):
        data = dataset if indices is None else Subset(dataset, indices)
        return DataLoader(data, batch_size=batch_size, shuffle=shuffle, collate_fn=tiny_batch,
                          generator=torch.Generator().manual_seed(0))

    monkeypatch.setattr(train, "make_loader", loader)
    return settings


def invoke_train(monkeypatch, name, *extra):
    monkeypatch.setattr(sys, "argv", ["train", "--profile", "smoke", "--device", "cpu",
                                     "--num-threads", "1", "--run-name", name, *extra])
    train.main()


def test_optimization_and_mid_epoch_resume_match_exactly(monkeypatch, tmp_path):
    fake_environment(monkeypatch, tmp_path)
    invoke_train(monkeypatch, "whole")
    invoke_train(monkeypatch, "split", "--stop-after-updates", "1")
    partial_path = tmp_path / "runs" / "split" / "checkpoint_last.pt"
    _, partial = common.load_checkpoint(partial_path)
    assert (partial["update"], partial["epoch"], partial["next_batch"]) == (1, 0, 1)
    invoke_train(monkeypatch, "split", "--resume", str(partial_path))
    whole_model, whole = common.load_checkpoint(tmp_path / "runs" / "whole" / "checkpoint_last.pt")
    split_model, split = common.load_checkpoint(partial_path)
    assert (split["update"], split["epoch"], split["next_batch"]) == (4, 2, 0)
    assert split["selection_metric"] == "JADE_avg"
    assert split["best_score"] == whole["best_score"]
    for key, value in whole_model.state_dict().items():
        torch.testing.assert_close(split_model.state_dict()[key], value, atol=0, rtol=0)
    for index, state in whole["optimizer"]["state"].items():
        for key, value in state.items():
            torch.testing.assert_close(split["optimizer"]["state"][index][key], value, atol=0, rtol=0)


def test_validation_sampling_preserves_training_rng_and_batch_size_independence():
    model = SPDiff(SPDiffConfig(hidden_dim=8, history_dim=8, egnn_layers=1, diffusion_steps=4,
                               train_sampling_steps=1), NORMALIZATION).eval()
    evaluation = {"num_samples": 2, "sampling_steps": 2, "sampler": "ddim", "seed": 700}
    loaders = [DataLoader(TinyScenes("val"), batch_size=size, collate_fn=tiny_batch,
                          generator=torch.Generator().manual_seed(0)) for size in (1, 2)]
    before = torch.get_rng_state().clone()
    first, second = [train.evaluate_loader(model, loader, "cpu", 3, 0.4, evaluation) for loader in loaders]
    assert torch.equal(before, torch.get_rng_state())
    for key in ("JADE_avg", "JFDE_avg", "num_target_slots", "num_target_scenes"):
        assert first[key] == second[key]


def test_refuses_existing_run_before_data_access(monkeypatch, tmp_path):
    fake_environment(monkeypatch, tmp_path)
    run = tmp_path / "runs" / "keep"
    run.mkdir(parents=True)
    marker = run / "checkpoint_best.pt"
    marker.write_bytes(b"preserve existing run")
    monkeypatch.setattr(train, "build_split", lambda *args: pytest.fail("Must reject before data access"))
    with pytest.raises(FileExistsError, match="Run already exists"):
        invoke_train(monkeypatch, "keep")
    assert marker.read_bytes() == b"preserve existing run"


def test_refuses_changed_resume_without_overwriting_checkpoint(monkeypatch, tmp_path):
    settings = fake_environment(monkeypatch, tmp_path)
    invoke_train(monkeypatch, "freeze", "--stop-after-updates", "1")
    path = tmp_path / "runs" / "freeze" / "checkpoint_last.pt"
    previous = path.read_bytes()
    settings["evaluation"]["num_samples"] = 3
    with pytest.raises(ValueError, match="Resume settings differ"):
        invoke_train(monkeypatch, "freeze", "--resume", str(path))
    assert path.read_bytes() == previous


def test_legacy_checkpoint_keeps_fixed_force_and_translation_invariance(tmp_path):
    """Checkpoints without the new switches were trained with the fixed force and no position input."""
    legacy = SPDiffConfig(hidden_dim=8, history_dim=8, egnn_layers=1, diffusion_steps=4,
                          train_sampling_steps=1, fixed_traction=True, use_absolute_position=False)
    model = SPDiff(legacy, NORMALIZATION).eval()
    path = tmp_path / "legacy.pt"
    common.save_checkpoint(path, model)
    payload = torch.load(path, weights_only=False)
    for key in ("fixed_traction", "use_absolute_position"):
        del payload["model_config"][key]
    torch.save(payload, path)
    restored, _ = common.load_checkpoint(path)
    assert restored.config.fixed_traction and not restored.config.use_absolute_position
    for name, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value, atol=0, rtol=0)


def test_acceleration_scale_is_estimated_from_training_scenes_only():
    # Quadratic motion x = 0.5 a t^2 in both axes: every teacher-forced acceleration equals a.
    time = torch.arange(11) * 0.4
    track = 0.5 * 0.6 * time.square()
    positions = torch.stack((track, track), dim=-1)[None, None]            # [1,1,11,2]
    batch = SceneBatch(
        SceneInputs(positions[:, :, :4], torch.ones(1, 1, 4, dtype=torch.bool), torch.ones(1, 1, dtype=torch.bool)),
        SceneTargets(positions[:, :, 4:], torch.ones(1, 1, 7, dtype=torch.bool),
                     torch.ones(1, 1, dtype=torch.bool), torch.ones(1, 1, dtype=torch.bool)),
        SceneMeta([0], [0], [0], ["fixture"], torch.zeros(1, 1, dtype=torch.long)),
    )
    config = SPDiffConfig(hidden_dim=8, history_dim=8, egnn_layers=1, diffusion_steps=4,
                          train_sampling_steps=1, dt=0.4).to_dict()
    state = torch.get_rng_state().clone()
    info = train.estimate_acceleration_scale([batch], config, NORMALIZATION)
    assert torch.equal(state, torch.get_rng_state())
    assert info["scale_mps2"] == pytest.approx(0.6, abs=1e-3)
    assert info["num_targets"] == 7
    with pytest.raises(ValueError, match="No supervised"):
        train.estimate_acceleration_scale([], config, NORMALIZATION)


def test_auto_scale_is_resolved_stored_and_survives_resume(monkeypatch, tmp_path):
    settings = fake_environment(monkeypatch, tmp_path)
    settings["model"]["acceleration_scale_mps2"] = "auto"
    invoke_train(monkeypatch, "auto", "--stop-after-updates", "1")
    path = tmp_path / "runs" / "auto" / "checkpoint_last.pt"
    model, partial = common.load_checkpoint(path)
    scale = partial["acceleration_scale_info"]["scale_mps2"]
    assert scale > 0 and model.config.acceleration_scale_mps2 == scale
    invoke_train(monkeypatch, "auto", "--resume", str(path))
    resumed, final = common.load_checkpoint(path)
    assert resumed.config.acceleration_scale_mps2 == scale
    assert final["acceleration_scale_info"] == partial["acceleration_scale_info"]
    assert final["update"] == 4
