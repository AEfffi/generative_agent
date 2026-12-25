"""Verify synchronization, masks and numerical meaning of figure exports."""
import csv
import json

import numpy as np
from PIL import Image
import pytest

from model_comparison.render import _viewport, comparison_metrics, render_comparison


def fixture(horizon=3):
    past = np.zeros((3, 3, 2))
    past[:, :, 0] = np.arange(3) * .4
    past[:, :, 1] = np.arange(3)[:, None]
    valid = np.ones((3, 3), dtype=bool)
    valid[1, :2] = False
    past[~valid] = np.nan
    future = np.zeros((3, horizon, 2))
    future[:, :, 0] = .8 + np.arange(1, horizon + 1) * .4
    future[:, :, 1] = np.arange(3)[:, None]
    future_valid = np.ones((3, horizon), dtype=bool)
    if horizon > 1:
        future_valid[1, 1] = False
    future_valid[1, -1] = False
    future[~future_valid] = np.nan
    scene = {"past": past, "past_valid": valid, "future": future,
             "future_valid": future_valid, "agent_ids": np.array([10, 20, 30]),
             "target_mask": np.array([True, False, True]), "target_index": 1, "dt": .4}
    perfect = np.zeros((3, horizon, 2))
    perfect[:, :, 0] = .8 + np.arange(1, horizon + 1) * .4
    perfect[:, :, 1] = np.arange(3)[:, None]
    predictions = {"moflow": np.stack((perfect + [0, .2], perfect + [0, -.2])),
                   "gru": perfect[None], "spdiff": np.stack((perfect + [0, .1], perfect + [0, -.1]))}
    metadata = {"scene_index": 9, "recording_name": "fixture", "start_frame": 42,
                "split": "val", "seed": 1, "fixed_index": 0, "preview": True,
                "run_labels": {"moflow": "Fixture", "gru": "Fixture", "spdiff": "SMOKE fixture"}}
    return scene, predictions, metadata


def test_masks_and_kinematics_are_not_fabricated():
    scene, predictions, _ = fixture()
    report = comparison_metrics(scene, predictions, {key: 0 for key in predictions})
    gru = report["models"]["gru"]
    assert gru["target_ADE_observed_m"] == 0
    assert gru["target_FDE_m"] is None
    assert np.isnan(gru["target_error_m"][1:]).all()
    assert gru["strict_num_agents"] == 2
    np.testing.assert_allclose(gru["target_speed_mps"], 1)
    # The selected target has only one observed point, so initial acceleration
    # is unknown. Later predicted velocity differences remain measurable.
    assert np.isnan(gru["target_acceleration_mps2"][0])
    np.testing.assert_allclose(gru["target_acceleration_mps2"][1:], 0, atol=1e-12)
    np.testing.assert_allclose(report["models"]["moflow"]["target_sample_spread_rms_m"], .2)
    np.testing.assert_allclose(report["models"]["moflow"]["strict_cohort_error_m"], .2)


def test_synchronized_gifs_and_safe_metrics_export(tmp_path):
    scene, predictions, metadata = fixture()
    output = tmp_path / "rendered"
    artifacts = render_comparison(scene, predictions, metadata, output, duration_ms=120, dpi=40)
    durations = []
    for key in ("moflow", "gru", "spdiff", "comparison"):
        with Image.open(artifacts[key]) as image:
            assert image.n_frames == 3
            values = []
            for frame in range(image.n_frames):
                image.seek(frame)
                values.append(image.info["duration"])
            durations.append(values)
    assert durations == [[120] * 3] * 4
    report = json.loads((output / "metrics.json").read_text())
    assert report["preview"]
    assert report["shared_axes"]
    assert report["models"]["gru"]["target_FDE_m"] is None
    assert report["models"]["gru"]["target_error_m"] == [0., None, None]
    assert report["models"]["gru"]["target_acceleration_mps2"][0] is None
    assert len(list((output / "schritte").glob("schritt_*.png"))) == 3
    assert all((output / name).is_file() for name in ("trajectories.png", "fehler_je_schritt.png", "kinematik.png", "streuung.png"))
    rows = list(csv.DictReader((output / "per_step.csv").open()))
    assert len(rows) == 9
    assert rows[3]["target_acceleration_mps2"] == ""
    with pytest.raises(FileExistsError):
        render_comparison(scene, predictions, metadata, output, dpi=40)


def test_full_twelve_step_render_and_shared_influence_scale(tmp_path):
    scene, predictions, metadata = fixture(12)
    metadata["influence"] = {}
    for key, value in (("moflow", .01), ("gru", .02), ("spdiff", .005)):
        measured = np.zeros((12, 3), dtype=bool)
        measured[:, 0] = True
        effects = np.full((12, 3), np.nan)
        effects[:, 0] = value
        metadata["influence"][key] = {"effect_m": effects, "measured_mask": measured}
    artifacts = render_comparison(scene, predictions, metadata, tmp_path / "twelve", duration_ms=100, dpi=35)
    with Image.open(artifacts["comparison"]) as image:
        assert image.n_frames == 12
    report = json.loads((tmp_path / "twelve" / "metrics.json").read_text())
    assert report["influence_common_scale_max_cm"] == 2
    assert (tmp_path / "twelve" / "nachbareinfluss.png").is_file()


def test_incomplete_strict_cohort_or_invalid_sample_fails_before_writing(tmp_path):
    scene, predictions, metadata = fixture()
    scene["target_mask"][1] = True
    with pytest.raises(ValueError, match="Strict"):
        render_comparison(scene, predictions, metadata, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
    scene["target_mask"][1] = False
    predictions["spdiff"][0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        render_comparison(scene, predictions, metadata, tmp_path / "bad2")
    assert not (tmp_path / "bad2").exists()


def test_distant_neighbour_extrapolations_do_not_shrink_target_view():
    scene, predictions, metadata = fixture()
    selected = {key: 0 for key in predictions}
    reference = _viewport(scene, predictions, selected, metadata)
    for prediction in predictions.values():
        prediction[:, 0, :, :] = 1e6
    # A different agent's predicted tail cannot change the common target zoom.
    assert _viewport(scene, predictions, selected, metadata) == reference
    assert reference[1] - reference[0] >= 5
    assert reference[3] - reference[2] >= 4
    metadata["view_bounds"] = [-10., 10., -5., 5.]
    assert _viewport(scene, predictions, selected, metadata) == metadata["view_bounds"]
