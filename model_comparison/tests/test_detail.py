"""Detailed visuals preserve tiny, zero and unmeasured edge effects."""
import copy
import csv
import json

import numpy as np
from PIL import Image
import pytest

from model_comparison.detail import amplification_factor, effect_percent, effect_text, render_influence_details
from model_comparison.tests.test_render import fixture


def detailed_fixture(horizon=3):
    scene, predictions, metadata = fixture(horizon)
    metadata["influence"] = {}
    for key, effect in (("moflow", .004), ("gru", .014), ("spdiff", 1.2e-5)):
        mask = np.zeros((horizon, 3), dtype=bool)
        mask[:, 0] = True
        mask[0, 2] = True
        values = np.full((horizon, 3), np.nan)
        values[:, 0] = effect
        values[0, 2] = 0
        value = {"effect_m": values, "measured_mask": mask}
        if key != "moflow":
            vector = np.full((horizon, 3, 2), np.nan)
            vector[mask] = np.stack((values[mask], np.zeros(mask.sum())), axis=-1)
            value["effect_vector_m"] = vector
        metadata["influence"][key] = value
    return scene, predictions, metadata


def test_units_and_global_vector_scaling_are_explicit():
    assert effect_text(.0141) == "1.41 cm"
    assert effect_text(.00449) == "4.49 mm"
    assert effect_text(1.26e-5) == "12.6 µm"
    assert effect_text(0) == "0"
    assert effect_text(np.nan) == "nicht gemessen"
    assert effect_percent(.01, .4) == 2.5
    assert effect_percent(.01, 0) is None
    assert amplification_factor(.0141) == 10
    assert amplification_factor(0) == 1


def test_detail_export_retains_zero_missing_and_source_data(tmp_path):
    scene, predictions, metadata = detailed_fixture()
    original = copy.deepcopy(metadata)
    result = render_influence_details(scene, predictions, metadata, tmp_path / "detail", dpi=35, duration_ms=120)
    with Image.open(result["detail_gif"]) as image:
        assert image.n_frames == 3
        for step in range(3):
            image.seek(step)
            assert image.info["duration"] == 120
    manifest = json.loads(open(result["detail_manifest"]).read())
    assert manifest["max_effect_m"]["spdiff"] == 1.2e-5
    assert not manifest["direction_available"]["moflow"]
    assert manifest["global_vector_display_factor"] == 10
    assert all(bounds == manifest["common_camera_each_step"][0]
               for bounds in manifest["common_camera_each_step"])
    rows = list(csv.DictReader(open(result["per_edge"])))
    assert len(rows) == 18
    zero = next(row for row in rows if row["sender_id"] == "30" and row["step"] == "1")
    missing = next(row for row in rows if row["sender_id"] == "30" and row["step"] == "2")
    assert zero["measured"] == "True" and zero["effect_m"] == "0.0"
    assert missing["measured"] == "False" and missing["effect_m"] == ""
    for key in metadata["influence"]:
        np.testing.assert_array_equal(metadata["influence"][key]["effect_m"], original["influence"][key]["effect_m"])
    with pytest.raises(FileExistsError):
        render_influence_details(scene, predictions, metadata, tmp_path / "detail", dpi=35)


def test_twelve_step_detail_and_missing_influence(tmp_path):
    scene, predictions, metadata = detailed_fixture(12)
    result = render_influence_details(scene, predictions, metadata, tmp_path / "twelve", dpi=30)
    with Image.open(result["detail_gif"]) as image:
        assert image.n_frames == 12
    assert len(list((tmp_path / "twelve" / "schritte").glob("detail_*.png"))) == 12
    metadata.pop("influence")
    with pytest.raises(ValueError, match="require measured"):
        render_influence_details(scene, predictions, metadata, tmp_path / "absent", dpi=30)
    assert not (tmp_path / "absent").exists()
