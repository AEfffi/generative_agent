import numpy as np
import torch

from pedestrian_fm.data import (
    NormStats,
    build_datasets,
    make_dataloader,
)
from pedestrian_fm.data.collate import collate_scenes
from pedestrian_fm.data.preprocessing import (
    FEATURE_DIM,
    build_observation_features,
    future_relative,
)


def test_feature_shapes_and_semantics():
    # Zwei Agenten, T=5, obs_len=3. Geradlinige Bewegung fuer einfache Checks.
    xy = np.zeros((2, 5, 2))
    xy[0, :, 0] = np.arange(5)  # Agent 0 bewegt sich +x um 1/Schritt
    xy[1, :, 1] = 2 * np.arange(5)  # Agent 1 bewegt sich +y um 2/Schritt
    feat = build_observation_features(xy, obs_len=3)
    assert feat.shape == (2, 3, FEATURE_DIM)
    # abs-Kanaele entsprechen den Positionen.
    np.testing.assert_allclose(feat[..., 0:2], xy[:, :3])
    # rel ist relativ zum letzten beob. Frame (Index 2) -> rel bei Index 2 ist Null.
    np.testing.assert_allclose(feat[:, 2, 2:4], 0.0)
    # Geschwindigkeit von Agent 0 in x ist ueberall 1 (erster aufgefuellt).
    np.testing.assert_allclose(feat[0, :, 4], 1.0)


def test_future_relative():
    xy = np.zeros((1, 5, 2))
    xy[0, :, 0] = np.arange(5)  # 0,1,2,3,4
    fr = future_relative(xy, obs_len=3)  # Zukunfts-Frames 3,4 minus Frame 2
    assert fr.shape == (1, 2, 2)
    np.testing.assert_allclose(fr[0, :, 0], [1.0, 2.0])


def test_normstats_roundtrip():
    fr = [np.array([[[-2.0, 1.0], [4.0, -3.0]]])]
    stats = NormStats.fit(fr)
    x = np.array([[[-2.0, 1.0], [4.0, -3.0]]])
    norm = stats.transform(x)
    assert norm.min() >= -1.0 - 1e-9 and norm.max() <= 1.0 + 1e-9
    np.testing.assert_allclose(stats.inverse(norm), x, atol=1e-9)


def _build(tmp_recording_dir):
    return build_datasets(
        raw_dir=tmp_recording_dir,
        obs_len=4,
        pred_len=6,
        frame_skip=1,
        stride=1,
        min_agents=1,
        splits={"train": ["tiny_01"]},
    )


def test_end_to_end_dataset_and_collate(tiny_txt):
    datasets = _build(tiny_txt.parent)
    train = datasets["train"]
    assert len(train) == 1

    sample = train[0]
    assert sample["obs_feat"].shape == (2, 4, FEATURE_DIM)
    assert sample["fut_xy"].shape == (2, 6, 2)
    assert sample["target"].shape == (2, 6, 2)
    # cm -> m Umrechnung: Agent 1 startet bei x=100cm = 1.0 m.
    assert torch.isclose(sample["obs_xy"][0, 0, 0], torch.tensor(1.0))

    batch = collate_scenes([sample, sample])
    assert batch["obs_feat"].shape == (2, 2, 4, FEATURE_DIM)
    assert batch["mask"].shape == (2, 2)
    assert batch["mask"].all()  # beide Szenen haben dieselben 2 Agenten


def test_collate_pads_variable_agents():
    # Zwei fingierte Szenen mit unterschiedlicher Agentenzahl.
    def fake(n):
        return {
            "obs_feat": torch.zeros(n, 4, FEATURE_DIM),
            "obs_xy": torch.zeros(n, 4, 2),
            "fut_xy": torch.zeros(n, 6, 2),
            "fut_rel": torch.zeros(n, 6, 2),
            "target": torch.zeros(n, 6, 2),
            "num_agents": n,
            "agent_ids": torch.arange(n),
            "recording": "x",
            "start_frame": 0,
            "dt": 0.4,
        }

    batch = collate_scenes([fake(3), fake(1)])
    assert batch["obs_feat"].shape == (2, 3, 4, FEATURE_DIM)
    assert batch["mask"][0].tolist() == [True, True, True]
    assert batch["mask"][1].tolist() == [True, False, False]
    assert batch["num_agents"].tolist() == [3, 1]
    assert batch["agent_ids"][1].tolist() == [0, -1, -1]


def test_dataloader_smoke(tiny_txt):
    datasets = _build(tiny_txt.parent)
    loader = make_dataloader(datasets["train"], batch_size=2, shuffle=False)
    batch = next(iter(loader))
    assert batch["target"].shape[-1] == 2
    assert batch["dt"] == 1.0 / 25.0  # dt = frame_skip / fps_raw = 1 / 25
