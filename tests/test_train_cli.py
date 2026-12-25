"""Trainings-CLIs: Datensatzwahl per ``--subset``, Daten-Hashes und Schutz vor Ueberschreiben."""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch
import yaml

import simple_social_step  # noqa: F401  (richtet moflow_official-Pfad ein)
from simple_social_step import ROOT
from simple_social_step import train as gru_train
from simple_social_step.common import file_sha256


def _config(tmp_path, interim, subset="tiny"):
    """Standardkonfiguration, nur mit anderem Datensatz und Ausgabeordner."""
    settings = yaml.safe_load((ROOT / "simple_social_step" / "config.yaml").read_text(encoding="utf-8"))
    settings["data"]["directory"] = str(interim / "moflow_tiny")
    settings["data"]["subset"] = "wrong_subset_overridden_by_cli"
    settings["output_root"] = str(tmp_path / "runs")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    return path


def _train(monkeypatch, config, *extra):
    argv = ["train", "--config", str(config), "--profile", "smoke", "--device", "cpu",
            "--max-updates", "2", "--subset", "tiny", *extra]
    monkeypatch.setattr(sys, "argv", argv)
    gru_train.main()


def test_gru_trains_on_another_subset_and_records_data_hashes(synthetic_interim, tmp_path, monkeypatch):
    config = _config(tmp_path, synthetic_interim)
    _train(monkeypatch, config, "--run-name", "first")
    run = tmp_path / "runs" / "first"
    checkpoint = torch.load(run / "checkpoint_best.pt", map_location="cpu", weights_only=False)
    assert checkpoint["settings"]["data"]["subset"] == "tiny"
    pickles = synthetic_interim / "moflow_tiny" / "original" / "tiny"
    assert checkpoint["data_hashes"] == {
        split: file_sha256(pickles / f"tiny_{split}.pkl") for split in ("train", "val")
    }


def test_existing_run_is_not_overwritten_without_flag(synthetic_interim, tmp_path, monkeypatch):
    config = _config(tmp_path, synthetic_interim)
    _train(monkeypatch, config, "--run-name", "keep")
    best = tmp_path / "runs" / "keep" / "checkpoint_best.pt"
    before = best.read_bytes()
    with pytest.raises(FileExistsError, match="--overwrite"):
        _train(monkeypatch, config, "--run-name", "keep")
    assert best.read_bytes() == before
    _train(monkeypatch, config, "--run-name", "keep", "--overwrite")  # bewusst erlaubt


def test_resume_refuses_changed_data(synthetic_interim, tmp_path, monkeypatch):
    config = _config(tmp_path, synthetic_interim)
    _train(monkeypatch, config, "--run-name", "resumable")
    last = tmp_path / "runs" / "resumable" / "checkpoint_last.pt"
    val_pickle = synthetic_interim / "moflow_tiny" / "original" / "tiny" / "tiny_val.pkl"
    val_pickle.write_bytes(val_pickle.read_bytes() + b"\0")  # Pickle ignoriert Anhang, Hash aendert sich
    with pytest.raises(ValueError, match="Daten weichen"):
        _train(monkeypatch, config, "--run-name", "resumable", "--resume", str(last))


@pytest.mark.parametrize("script", ["spdiff_baseline/cluster.job", "spdiff_baseline/submit_server.sh"])
def test_cluster_scripts_have_valid_bash_syntax(script):
    result = subprocess.run(["bash", "-n", str(ROOT / script)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
