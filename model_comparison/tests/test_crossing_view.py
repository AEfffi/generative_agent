import matplotlib.pyplot as plt
import numpy as np
import pytest

from model_comparison import step_influence, step_render
from model_comparison.tests.test_step_influence import synthetic


def test_crossing_scene_uses_world_bounds_without_clipping_to_old_corridor():
    past, raw = synthetic()
    # Move a valid scene outside the original corridor viewport.
    past += [12., -8.]
    raw["predictions"] += [12., -8.]
    analysis = step_influence.physical_analysis(raw, past, 0, .4)
    result = {**analysis, "predictions": raw["predictions"]}
    scene = {"past": past, "future": raw["predictions"], "future_valid": np.ones((7, 3), bool),
             "context": np.ones(7, bool), "target": 0, "agent_ids": np.arange(7),
             "view_bounds": [10., 16., -10., -4.]}
    figure, axis = plt.subplots()
    try:
        step_render._draw_map(axis, scene, result, 0, .01, "blue")
        np.testing.assert_allclose(axis.get_xlim(), [10., 16.])
        np.testing.assert_allclose(axis.get_ylim(), [-10., -4.])
    finally:
        plt.close(figure)


def test_legacy_bounds_preserved_and_invalid_cameras_rejected():
    assert step_render.scene_view_bounds({}) == (*step_influence.X_LIMITS, *step_influence.Y_LIMITS)
    for invalid in ([1., 0., -2., 2.], [0., 1., 2., 2.], [0., 1., np.nan, 3.], [0., 1.]):
        with pytest.raises(ValueError, match="view_bounds"):
            step_render.scene_view_bounds({"view_bounds": invalid})
