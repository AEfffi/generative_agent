from pathlib import Path

import numpy as np
from PIL import Image

from saliency.run_student_dense_saliency import (
    _direct_target_sender_mask,
    _forecast_step_geometry,
    _physical_sender_masks,
    _plot_step_influence_gif,
    _target_pair_step_geometry,
)


def test_direct_sender_mask_excludes_target_and_zero_attention():
    attention = np.array(
        [
            [0.4, 0.6, 0.0],
            [0.3, 0.2, 0.5],
        ],
        dtype=np.float64,
    )

    direct = _direct_target_sender_mask(attention, target_index=0)

    assert direct.tolist() == [[False, True, False], [False, True, True]]


def test_forecast_step_geometry_keeps_prefix_out_of_current_segment():
    anchor = np.array([0.0, 0.0])
    trajectory = np.array([[1.0, 0.0], [2.0, 0.2], [3.0, 0.4]])

    prefix, current = _forecast_step_geometry(anchor, trajectory, step=2)

    assert prefix.tolist() == [[0.0, 0.0], [1.0, 0.0], [2.0, 0.2]]
    assert current.tolist() == [[2.0, 0.2], [3.0, 0.4]]


def test_pair_geometry_distinguishes_approaching_and_receding_senders():
    past = np.array(
        [
            [[-0.4, 0.0], [0.0, 0.0]],
            [[2.4, 0.0], [2.0, 0.0]],
            [[-1.6, 0.0], [-2.0, 0.0]],
        ]
    )
    trajectory = np.array(
        [
            [[0.4, 0.0], [0.8, 0.0]],
            [[1.6, 0.0], [1.2, 0.0]],
            [[-2.4, 0.0], [-2.8, 0.0]],
        ]
    )

    geometry = _target_pair_step_geometry(
        past, trajectory, target_index=0, dt_seconds=0.4
    )

    assert geometry["closing_speed_mps"][0, 1] > 0
    assert geometry["closing_speed_mps"][0, 2] < 0
    assert np.isfinite(geometry["ttc_s"][0, 1])
    assert np.isnan(geometry["ttc_s"][0, 2])


def test_physical_sender_masks_keep_close_or_approaching_meaningful_edges():
    direct = np.array([[False, True, True, True]])
    effects = np.array([[np.nan, 0.003, 0.002, 0.0002]])
    geometry = {
        "distance_m": np.array([[0.0, 1.5, 0.5, 2.0]]),
        "closing_speed_mps": np.array([[0.0, -1.0, -0.5, 1.0]]),
        "ttc_s": np.array([[np.nan, np.nan, np.nan, 0.8]]),
        "closest_distance_m": np.array([[0.0, 1.5, 0.5, 0.3]]),
        "target_step_distance_m": np.array([0.2]),
    }

    masks = _physical_sender_masks(direct, effects, geometry)

    assert masks["physically_plausible"].tolist() == [
        [False, False, True, True]
    ]
    assert masks["relevant"].tolist() == [[False, False, True, False]]
    assert masks["rejected"].tolist() == [[False, True, False, False]]


def test_target_motion_influence_gif_uses_one_frame_per_step(tmp_path: Path):
    steps = 3
    past = np.array(
        [
            [[-0.4, 0.0], [0.0, 0.0]],
            [[1.4, 0.4], [1.0, 0.4]],
            [[-1.2, -0.3], [-0.8, -0.3]],
        ],
        dtype=np.float64,
    )
    future = np.array(
        [
            [[0.4, 0.0], [0.8, 0.05], [1.2, 0.1]],
            [[0.6, 0.4], [0.2, 0.4], [-0.2, 0.4]],
            [[-0.4, -0.3], [0.0, -0.2], [0.4, -0.1]],
        ],
        dtype=np.float64,
    )
    predictions = np.stack((future, future + np.array([0.0, 0.1])), axis=0)
    result = {
        "past": past,
        "future": future,
        "predictions": predictions,
        "agent_index": 0,
    }
    attention = np.array(
        [
            [0.5, 0.35, 0.15],
            [0.5, 0.00, 0.50],
            [0.4, 0.25, 0.35],
        ],
        dtype=np.float64,
    )
    effects = np.array(
        [
            [np.nan, 0.02, 0.01],
            [np.nan, np.nan, 0.03],
            [np.nan, 0.01, 0.04],
        ],
        dtype=np.float64,
    )
    output = tmp_path / "target_motion.gif"

    _plot_step_influence_gif(
        result,
        np.array([101, 202, 303]),
        0,
        effects,
        attention,
        output,
        partner_agent_id=202,
        dpi=45,
    )

    with Image.open(output) as gif:
        assert gif.n_frames == steps
        assert gif.info["duration"] == 700
