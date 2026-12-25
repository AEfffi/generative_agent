from pathlib import Path

import numpy as np
from PIL import Image

from saliency.mode_field_diagnosis import plot_temporal_scene_gif
from saliency.vector_field import ContextVectorField, FieldFrame


def _field_frame(index: int) -> FieldFrame:
    grid_x, grid_y = np.meshgrid(
        np.linspace(-1.0, 2.0, 4),
        np.linspace(-1.0, 1.0, 3),
    )
    field = ContextVectorField(
        x=grid_x,
        y=grid_y,
        u=np.full_like(grid_x, 0.5 + 0.1 * index),
        v=np.zeros_like(grid_y),
        weight=np.ones_like(grid_x),
        mask=np.ones_like(grid_x, dtype=bool),
        source_positions=np.zeros((2, 2)),
        source_velocities=np.zeros((2, 2)),
        other_observations=np.zeros((2, 2, 2)),
        bandwidth_m=0.8,
        min_weight=0.15,
    )
    return FieldFrame(
        index=index,
        frame_start=index,
        frame_end=index + 1,
        time_seconds=0.2 + 0.4 * index,
        field=field,
    )


def test_temporal_scene_gif_uses_one_frame_per_future_step(tmp_path: Path):
    steps = 3
    past = np.array(
        [
            [[-0.4, 0.0], [0.0, 0.0]],
            [[1.4, 0.4], [1.0, 0.4]],
        ],
        dtype=np.float64,
    )
    future = np.array(
        [
            [[0.4, 0.0], [0.8, 0.05], [1.2, 0.1]],
            [[0.6, 0.4], [0.2, 0.4], [-0.2, 0.4]],
        ],
        dtype=np.float64,
    )
    predictions = np.stack(
        (
            future,
            future + np.array([0.0, 0.1]),
        ),
        axis=0,
    )
    sequence = [_field_frame(index) for index in range(steps)]
    summary = {
        "selection": {
            "scene_index": 7,
            "target_agent_id": 101,
            "partner_agent_id": 202,
        },
        "selected_joint_mode": 0,
        "dt_seconds": 0.4,
        "_arrays": {
            "past": past,
            "future": future,
            "predictions": predictions,
            "target": 0,
            "bounds": (-1.0, 2.0, -1.0, 1.0),
            "mode_sequences": [sequence, sequence],
        },
    }
    output = tmp_path / "timeline.gif"

    assert plot_temporal_scene_gif(summary, output, dpi=45) == output
    with Image.open(output) as gif:
        assert gif.n_frames == steps
        assert gif.info["duration"] == 750
