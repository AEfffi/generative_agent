"""Agenten-Policy im Weltbaukasten: Namen, Wände, Prüfung gegen das Training, gleiche Vorhersage wie im Training."""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import simple_social_step  # noqa: F401  Importpfad für den Jülich-Loader
from agent_based_pedestrians.config import ModelConfig
from agent_based_pedestrians.model import EgoPolicy
from agent_based_pedestrians.scenes import file_sha256, walls_for
from model_comparison.worldbuilder.agent_model import (
    agent_key, check_training_data, corridor_walls, describe_training, predict_agent,
)
from model_comparison.worldbuilder.server import parse_extra_teachers
from moflow_objectives.walls import WallBand
from simple_social_step import ROOT
from simple_social_step.data import DataSettings

BAND = WallBand(width_m=3.6, x_min=-4.25, x_max=4.25, edge_low=0.12, edge_high=3.47, points=10,
                recordings=("bot-360-050-050",))
DATA = DataSettings(directory="data/interim/moflow_bi2009", subset="bi2009")
CHECKPOINT = ROOT / "outputs/agent_based_pedestrians/schritt_20261114/ego_first_distance_track_fill_seed42/checkpoints/best.pt"


def test_agent_names_become_separate_keys():
    assert agent_key() == "agent"
    assert agent_key("Rel") == "agent_rel"
    with pytest.raises(ValueError):
        agent_key("a-b")
    assert parse_extra_teachers(["rel=a.pt", "bw3=b.pt"], "--agent-extra") == {"rel": "a.pt", "bw3": "b.pt"}
    with pytest.raises(ValueError, match="doppelt"):
        parse_extra_teachers(["rel=a.pt", "REL=b.pt"], "--agent-extra")
    with pytest.raises(ValueError, match="--agent-extra"):
        parse_extra_teachers(["rel"], "--agent-extra")


def test_corridor_walls_are_the_training_walls_of_that_width():
    walls = corridor_walls(BAND, 0.0, torch.device("cpu"))
    trained = walls_for(["bot-360-050-050"], {"3.6": BAND})
    for name in ("segments", "normals", "valid"):
        assert torch.equal(getattr(walls, name), getattr(trained, name)), name
    assert not corridor_walls(None, 0.0, torch.device("cpu")).valid.any()  # Karte ohne Wände: wie unbekannte Aufnahme


def test_training_data_check_compares_content_not_only_the_file(tmp_path):
    data = tmp_path / "bi2009_train.pkl"
    data.write_bytes(b"szenen")
    config = ModelConfig(position_scale_m=2.67, velocity_scale_mps=0.669)
    fingerprint = {"scenes": 1389, "position_scale_m": 2.67, "velocity_scale_mps": 0.669}
    manifest = {"geometry": {"bands": {"3.6": BAND.to_dict()}}, "data_sha256": {"train": file_sha256(data)},
                "scenes": {"train": 1389}}
    assert check_training_data(config, manifest, BAND, data, fingerprint) == ([], "dieselbe Trainingsdatei wie im Lauf")
    copied = copy.deepcopy(manifest)  # Cluster-Kopie: andere Bytes, gleicher Inhalt
    copied["data_sha256"]["train"] = "0" * 64
    notes, status = check_training_data(config, copied, BAND, data, fingerprint)
    assert notes == [] and status.startswith("gleicher Inhalt")
    assert "keine manifest.json" in check_training_data(config, None, BAND, data, fingerprint)[0][0]
    shifted = copy.deepcopy(manifest)
    shifted["geometry"]["bands"]["3.6"]["x_max"] = 5.0
    with pytest.raises(ValueError, match="Wandbereich"):
        check_training_data(config, shifted, BAND, data, fingerprint)
    with pytest.raises(ValueError, match="Szenen"):
        check_training_data(config, manifest, BAND, data, {**fingerprint, "scenes": 1000})
    with pytest.raises(ValueError, match="position_scale_m"):
        check_training_data(config, None, BAND, data, {**fingerprint, "position_scale_m": 2.5})


def test_training_description_names_the_run_and_warns_about_controls():
    summary, warnings = describe_training({
        "train_config": {"mode": "ego_one_step", "anchors": "first", "epochs": 96, "exit_speed_mps": 0.0},
        "model_config": {"neighbor_track": True, "fill_history": True, "use_walls": False, "bandwidth_m": 3.0},
        "epoch": 95, "best_JADE_m": 0.327})
    assert "nur nächster Schritt" in summary and "Kernweite 3 m" in summary and "Epoche 96 von 96" in summary
    assert "Versuch mit Austrittsziel 0 m/s" in warnings and "Kontrolle ohne Wände" in warnings
    assert "bester JADE auf val 0,327 m" in summary
    _, plain = describe_training({"train_config": {"mode": "ego_one_step"}, "model_config": {}})
    assert plain == []


def test_prediction_has_the_worldbuilder_shape_and_ignores_padding():
    torch.manual_seed(0)
    model = EgoPolicy(ModelConfig()).eval()
    history = torch.stack([torch.stack([torch.linspace(-4, -1.2, 8), torch.full((8,), 1.8)], -1),
                           torch.stack([torch.linspace(4, 1.2, 8), torch.full((8,), 1.8)], -1)])[None]
    inputs = SimpleNamespace(past_position=history, past_valid=torch.ones(1, 2, 8, dtype=torch.bool),
                             agent_mask=torch.ones(1, 2, dtype=torch.bool))
    walls = corridor_walls(BAND, 0.0, torch.device("cpu"))
    output = predict_agent(model, walls, inputs, 12)
    assert output.shape == (1, 1, 2, 12, 2) and torch.isfinite(output).all()
    padded = SimpleNamespace(past_position=torch.cat([history, torch.zeros(1, 1, 8, 2)], 1),
                             past_valid=torch.cat([inputs.past_valid, torch.zeros(1, 1, 8, dtype=torch.bool)], 1),
                             agent_mask=torch.tensor([[True, True, False]]))
    torch.testing.assert_close(predict_agent(model, walls, padded, 12)[:, :, :2], output)


# ---------------------------------------------------------------- echte Daten und echter Lauf (lokal)


@pytest.fixture(scope="module")
def agent_suite():
    from model_comparison.worldbuilder.suite import ModelSuite

    if not (DATA.path / "original" / DATA.subset / f"{DATA.subset}_train.pkl").exists():
        pytest.skip(f"Jülich-Daten {DATA.subset} fehlen lokal ({DATA.directory})")
    if not CHECKPOINT.exists():
        pytest.skip(f"Lauf der Agenten-Policy fehlt lokal: {CHECKPOINT}")
    return ModelSuite(DATA, torch.device("cpu"), agent=CHECKPOINT)


def test_suite_loads_the_policy_with_the_corridor_walls(agent_suite):
    model = agent_suite.models["agent"]
    assert (model.samples, model.deterministic, model.kind) == (1, True, "agent")
    assert "Gangwände als Eingabe" in model.info["training_summary"]
    assert model.warnings == [], model.warnings  # manifest.json vorhanden, Wandbereich und Daten wie im Training
    assert model.info["daten"].startswith(("dieselbe", "gleicher Inhalt"))
    walls = agent_suite.agent_walls
    assert walls.valid.all() and float(walls.segments[0, 1, 0, 1]) == pytest.approx(3.6)


def test_real_val_scene_gives_the_same_prediction_as_in_training(agent_suite):
    """Echte val-Szene über den Weltbaukasten (Roh-Dict, Wände der Karte) und über den Lader des Trainings."""
    from agent_based_pedestrians.data import Observation
    from agent_based_pedestrians.rollout import rollout
    from agent_based_pedestrians.scenes import Settings, _Scenes, build_split, collate

    val = build_split(Settings(directory=DATA.directory, subset=DATA.subset), "val")
    index, scene = next((i, item) for i, item in enumerate(val.scenes)
                        if item["recording_name"].startswith("bot-360") and item["past_valid_mask"].all()
                        and len(item["agent_ids"]) > 2)
    past = scene["past_traj_original_scale"][..., :2]
    raw = {
        "obs_traj": past.numpy(), "fut_traj": (scene["fut_traj_original_scale"] + past[:, -1:]).numpy(),
        **{key: scene[key].numpy() for key in ("context_mask", "prediction_mask", "target_mask", "past_valid_mask",
                                               "future_valid_mask", "agent_ids")},
        "scene_id": int(scene["scene_id"]), "start_frame": int(scene["start_frame"]),
        "recording_name": scene["recording_name"],
    }
    mine = agent_suite._predict("agent", agent_suite.batches_from_raw(raw, {"base"}), seed=0)

    manifest = json.loads((CHECKPOINT.parents[1] / "manifest.json").read_text(encoding="utf-8"))
    bands = {key: WallBand(**{**value, "recordings": tuple(value["recordings"])})
             for key, value in manifest["geometry"]["bands"].items()}
    batch = collate([_Scenes(val, [index])[0]])
    obs = Observation(batch.inputs.past_position, batch.inputs.past_valid, batch.inputs.agent_mask,
                      walls_for(batch.meta.recording_name, bands))
    expected = rollout(agent_suite.models["agent"].handle, obs, DATA.future_frames).positions[0].detach().numpy()
    assert mine.shape == (1, *expected.shape)
    np.testing.assert_allclose(mine[0], expected, atol=1e-5)


def test_frontal_encounter_runs_and_reuses_the_deterministic_answer(agent_suite):
    from model_comparison.worldbuilder.scene import PRESETS

    scene = PRESETS["frontal"].make(agent_suite.context)
    outputs, anchors, seconds = agent_suite.run(scene, ["agent", "cvm"], seed=0, repetitions=2)
    assert outputs["agent"].shape == (2, 1, 2, DATA.future_frames, 2)
    assert np.array_equal(outputs["agent"][0], outputs["agent"][1])  # ohne Rauschen einmal gerechnet
    first = outputs["agent"][0, 0, :, 0]
    assert np.linalg.norm(first - anchors[0], axis=-1).max() < 1.0  # erster Schritt nahe am Anker
    alone, _, _ = agent_suite.run(scene, ["agent"], seed=0, repetitions=1, keep=[0])
    assert alone["agent"].shape == (1, 1, 1, DATA.future_frames, 2)
