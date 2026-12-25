"""Manifest eines MoFlow-Laufs: bauen, pruefen, Checkpoint-Wahl und Trainer-Kriterium."""

from __future__ import annotations

import ast
import copy
import inspect
import textwrap

import pytest
import torch
import yaml

import simple_social_step  # noqa: F401  (richtet moflow_official-Pfad ein)
from saliency import run_manifest as rm
from saliency.runtime import _build_split_datasets, _prepare_model_config, _verify_manifest
from trainer.denoising_model_trainers import Trainer, strict_jade_avg_checkpoint_value
from trainer.imle_trainers import IMLETrainer

# --------------------------------------------------------------------------- #
# Hilfen: ein kleiner Student-Lauf auf dem synthetischen Datensatz
# --------------------------------------------------------------------------- #

CONFIG = {
    "MODEL": {"CONTEXT_ENCODER": {"NAME": "SocialTransformer"}},
    "past_frames": 8, "future_frames": 12, "target_dt": 0.4, "denoising_head_preds": 20,
    "data_norm": "min_max", "train_batch_size": 2,
}


def _write_history(run_dir, values):
    """TensorBoard-Skalare wie im Training: ``eval_val/<Name>_4.8s`` je Epoche."""
    from tensorboardX import SummaryWriter

    writer = SummaryWriter(str(run_dir / "tb"))
    for epoch, (jade_min, jade_avg) in values.items():
        writer.add_scalar("eval_val/JADE_min_4.8s", jade_min, epoch)
        writer.add_scalar("eval_val/JADE_avg_4.8s", jade_avg, epoch)
    writer.close()


@pytest.fixture
def run(synthetic_interim, tmp_path):
    run_dir = tmp_path / "imle_tiny" / "lauf"
    (run_dir / "models").mkdir(parents=True)
    (run_dir / "imle_tiny_updated.yml").write_text(yaml.safe_dump(CONFIG), encoding="utf-8")
    # Der Trainingssplit hat 39 Szenen bei Batchgroesse 2: 20 Schritte je Epoche.
    for name, step in (("checkpoint_epoch_1.pt", 29), ("checkpoint_epoch_3.pt", 69),
                       ("checkpoint_best.pt", 69), ("checkpoint_last.pt", 100)):
        torch.save({"step": step, "model": {"w": torch.zeros(2)}}, run_dir / "models" / name)
    _write_history(run_dir, {1: (0.50, 0.70), 3: (0.40, 0.65), 5: (0.45, 0.55)})
    return run_dir, synthetic_interim / "moflow_tiny"


def _live(run_dir, data_dir, split="train"):
    config_path = run_dir / "imle_tiny_updated.yml"
    cfg = _prepare_model_config(config_path, torch.device("cpu"))
    dataset = _build_split_datasets(cfg, data_dir, "tiny", "train" if split == "train" else "test")
    return config_path, cfg, dataset


# --------------------------------------------------------------------------- #
# Validierungsverlauf und Auswahl
# --------------------------------------------------------------------------- #


def test_tensorboard_scalars_roundtrip(run):
    run_dir, _ = run
    history = rm.validation_history(run_dir, future_frames=12, dt=0.4)
    assert [row["epoch"] for row in history] == [1, 3, 5]
    assert history[1]["JADE_min"] == pytest.approx(0.40) and history[1]["JADE_avg"] == pytest.approx(0.65)
    assert rm.read_tensorboard_scalars(run_dir / "gibt_es_nicht") == {}


def _records(*items):
    return [{"name": name, "epoch": epoch} for name, epoch in items]


def test_choice_follows_expected_error_not_best_of_k():
    history = [
        {"epoch": 41, "JADE_min": 0.37, "JADE_avg": 0.67},
        {"epoch": 45, "JADE_min": 0.364, "JADE_avg": 0.646},
        {"epoch": 49, "JADE_min": 0.3625, "JADE_avg": 0.6418},
        {"epoch": 37, "JADE_min": 0.3744, "JADE_avg": 0.607},
    ]
    records = _records(("checkpoint_epoch_41.pt", 41), ("checkpoint_epoch_45.pt", 45),
                       ("checkpoint_epoch_49.pt", 49), ("checkpoint_best.pt", 49))
    choice = rm.choose_checkpoint(history, records)
    assert choice["recommended"]["file"] == "checkpoint_best.pt"  # gleicher Wert wie Epoche 49, bevorzugter Name
    assert choice["trainer_choice"]["epoch"] == 49 and choice["difference_to_trainer_choice"] == 0
    # Epoche 37 war besser, ihr Checkpoint existiert nicht mehr.
    assert choice["better_epochs_without_checkpoint"] == [{"epoch": 37, "JADE_avg": 0.607}]


def test_choice_can_differ_from_the_trainers_pick():
    history = [{"epoch": 41, "JADE_min": 0.3615, "JADE_avg": 0.5865},
               {"epoch": 43, "JADE_min": 0.3614, "JADE_avg": 0.5884}]
    records = _records(("checkpoint_epoch_41.pt", 41), ("checkpoint_best.pt", 43), ("checkpoint_epoch_43.pt", 43))
    choice = rm.choose_checkpoint(history, records)
    assert choice["recommended"]["file"] == "checkpoint_epoch_41.pt"
    assert choice["trainer_choice"]["file"] == "checkpoint_best.pt"
    assert choice["difference_to_trainer_choice"] == pytest.approx(-0.0019)


def test_choice_without_history_says_so():
    choice = rm.choose_checkpoint([], _records(("checkpoint_best.pt", 3)))
    assert choice["recommended"] is None and "Validierungsverlauf" in choice["note"]


def test_expected_error_criterion_value_and_guards():
    performance = {"JADE_avg": [9.0, 8.0, 6.0], "JADE_min": [1.0, 1.0, 1.0], "num_target_scenes": 3}
    assert strict_jade_avg_checkpoint_value(performance) == pytest.approx(2.0)
    with pytest.raises(ValueError, match="target scenes"):
        strict_jade_avg_checkpoint_value({"JADE_avg": [1.0], "num_target_scenes": 0})
    with pytest.raises(ValueError, match="JADE_avg"):
        strict_jade_avg_checkpoint_value({"JADE_min": [1.0], "num_target_scenes": 1})


@pytest.mark.parametrize("trainer_class", [Trainer, IMLETrainer])
def test_both_trainers_save_the_expected_error_checkpoint(trainer_class):
    tree = ast.parse(textwrap.dedent(inspect.getsource(trainer_class.train)))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    criterion = [c for c in calls if getattr(c.func, "id", None) == "strict_jade_avg_checkpoint_value"]
    assert len(criterion) == 1
    assert ast.literal_eval(next(k.value for k in criterion[0].keywords if k.arg == "horizon_index")) == -1
    saved = [ast.literal_eval(c.args[0]) for c in calls
             if getattr(c.func, "attr", None) == "save_ckpt" and c.args and isinstance(c.args[0], ast.Constant)]
    assert "checkpoint_best" in saved and "checkpoint_best_avg" in saved


# --------------------------------------------------------------------------- #
# Daten
# --------------------------------------------------------------------------- #


def test_summary_tolerates_float_noise_but_not_other_data(run):
    _, data_dir = run
    _, _, dataset = _live(*run, split="train")
    reference = rm.data_summary(dataset)
    assert rm.summary_differences(reference, rm.data_summary(dataset)) == []
    noisy = copy.deepcopy(reference)
    noisy["past_position_sum"] = [v * (1 + 1e-9) for v in noisy["past_position_sum"]]
    assert rm.summary_differences(reference, noisy) == []
    other = copy.deepcopy(reference)
    other["num_scenes"] += 1
    other["past_position_square_sum"] *= 1.01
    assert sorted(rm.summary_differences(reference, other)) == ["num_scenes", "past_position_square_sum"]


# --------------------------------------------------------------------------- #
# Manifest bauen und beim Laden pruefen
# --------------------------------------------------------------------------- #


def test_manifest_describes_the_run(run):
    run_dir, data_dir = run
    manifest = rm.build_manifest(run_dir, data_dir, "tiny")
    assert manifest["kind"] == "student" and manifest["data"]["subset"] == "tiny"
    assert manifest["training"]["iterations_per_epoch"] == 20
    assert manifest["training"]["epoch_rule_checked_against_files"] is True
    epochs = {r["name"]: r["epoch"] for r in manifest["checkpoints"]}
    assert epochs == {"checkpoint_epoch_1.pt": 1, "checkpoint_epoch_3.pt": 3, "checkpoint_best.pt": 3,
                      "checkpoint_last.pt": 5}
    assert set(manifest["normalization"]) == set(rm.NORMALIZATION_KEYS)
    assert set(manifest["data"]["splits"]) == {"train", "val", "test"}
    # Nach dem erwarteten Fehler ist Epoche 5 am besten; der Trainer-Pick (Epoche 3) bleibt als Vergleich.
    selection = manifest["selection"]
    assert selection["trainer_choice"]["file"] == "checkpoint_best.pt"
    assert selection["recommended"]["file"] == "checkpoint_last.pt" and selection["recommended"]["epoch"] == 5
    assert selection["difference_to_trainer_choice"] == pytest.approx(0.55 - 0.65)


def test_manifest_is_not_overwritten_without_force(run):
    run_dir, data_dir = run
    manifest = rm.build_manifest(run_dir, data_dir, "tiny")
    path = rm.write_manifest(run_dir, manifest)
    assert path.name == rm.MANIFEST_NAME
    with pytest.raises(FileExistsError, match="--force"):
        rm.write_manifest(run_dir, manifest)
    rm.write_manifest(run_dir, manifest, force=True)


def test_verification_accepts_the_training_data_and_checks_the_test_split(run):
    run_dir, data_dir = run
    rm.write_manifest(run_dir, rm.build_manifest(run_dir, data_dir, "tiny"))
    config_path, cfg, dataset = _live(run_dir, data_dir, "train")
    checkpoint = run_dir / "models" / "checkpoint_best.pt"
    assert rm.verify_run_manifest(checkpoint, config_path, cfg, "tiny", dataset, "train")["split"] == "train"
    _, cfg, test_dataset = _live(run_dir, data_dir, "test")
    assert rm.verify_run_manifest(checkpoint, config_path, cfg, "tiny", test_dataset, "test")["split"] == "test"


def test_verification_without_manifest_does_nothing(run):
    run_dir, data_dir = run
    config_path, cfg, dataset = _live(run_dir, data_dir)
    assert rm.verify_run_manifest(run_dir / "models" / "checkpoint_best.pt", config_path, cfg, "tiny", dataset, "train") is None


@pytest.fixture
def manifest_run(run):
    run_dir, data_dir = run
    rm.write_manifest(run_dir, rm.build_manifest(run_dir, data_dir, "tiny"))
    return run_dir, data_dir


def test_verification_rejects_other_normalization(manifest_run):
    run_dir, data_dir = manifest_run
    config_path, cfg, dataset = _live(run_dir, data_dir)
    cfg.past_traj_max[0] += 1.0
    with pytest.raises(rm.ManifestMismatch, match="past_traj_max"):
        rm.verify_run_manifest(run_dir / "models" / "checkpoint_best.pt", config_path, cfg, "tiny", dataset, "train")


def test_verification_rejects_other_data(manifest_run):
    run_dir, data_dir = manifest_run
    config_path, cfg, dataset = _live(run_dir, data_dir)
    dataset.scenes[0]["past_traj_original_scale"][..., :2] += 0.5
    with pytest.raises(rm.ManifestMismatch, match="past_position_sum"):
        rm.verify_run_manifest(run_dir / "models" / "checkpoint_best.pt", config_path, cfg, "tiny", dataset, "train")


def test_verification_rejects_other_subset_config_and_checkpoint(manifest_run):
    run_dir, data_dir = manifest_run
    config_path, cfg, dataset = _live(run_dir, data_dir)
    checkpoint = run_dir / "models" / "checkpoint_best.pt"
    with pytest.raises(rm.ManifestMismatch, match="Subset 'anders'"):
        rm.verify_run_manifest(checkpoint, config_path, cfg, "anders", dataset, "train")
    torch.save({"step": 69, "model": {"w": torch.ones(2)}}, checkpoint)
    with pytest.raises(rm.ManifestMismatch, match="nicht mehr der Stand"):
        rm.verify_run_manifest(checkpoint, config_path, cfg, "tiny", dataset, "train")
    config_path.write_text(yaml.safe_dump({**CONFIG, "denoising_head_preds": 8}), encoding="utf-8")
    with pytest.raises(rm.ManifestMismatch, match="Konfiguration"):
        rm.verify_run_manifest(run_dir / "models" / "checkpoint_epoch_1.pt", config_path, cfg, "tiny", dataset, "train")


def test_runtime_hook_can_be_switched_off(manifest_run):
    run_dir, data_dir = manifest_run
    config_path, cfg, dataset = _live(run_dir, data_dir)
    cfg.past_traj_max[0] += 1.0
    checkpoint = run_dir / "models" / "checkpoint_best.pt"
    with pytest.raises(rm.ManifestMismatch):
        _verify_manifest({}, checkpoint, config_path, cfg, "tiny", dataset, "train")
    _verify_manifest({"manifest_check": "off"}, checkpoint, config_path, cfg, "tiny", dataset, "train")


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #


def test_pipeline_writes_manifest_only_when_needed(tmp_path, monkeypatch):
    import run_experiment

    commands = []

    class Done:
        returncode = 0

    monkeypatch.setattr(run_experiment.subprocess, "run", lambda cmd, **kw: commands.append(cmd) or Done())
    run_dir = tmp_path / "lauf"
    run_dir.mkdir()
    run_experiment.write_run_manifest(run_dir, tmp_path / "daten", "tiny", trained=True)
    assert len(commands) == 1 and "saliency.run_manifest" in commands[0] and "--force" not in commands[0]
    (run_dir / "moflow_manifest.json").write_text("{}", encoding="utf-8")
    run_experiment.write_run_manifest(run_dir, tmp_path / "daten", "tiny", trained=False)
    assert len(commands) == 1  # nur ausgewertet: vorhandenes Manifest bleibt
    run_experiment.write_run_manifest(run_dir, tmp_path / "daten", "tiny", trained=True)
    assert len(commands) == 2 and "--force" in commands[1]


def test_pipeline_survives_a_failing_manifest(tmp_path, monkeypatch, capsys):
    import run_experiment

    class Failed:
        returncode = 3

    monkeypatch.setattr(run_experiment.subprocess, "run", lambda cmd, **kw: Failed())
    run_dir = tmp_path / "lauf"
    run_dir.mkdir()
    run_experiment.write_run_manifest(run_dir, tmp_path, "tiny", trained=True)  # darf nicht werfen
    assert "WARNUNG" in capsys.readouterr().out
