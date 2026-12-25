"""Regression tests for train-statistic broadcasting in the MoFlow path."""

from __future__ import annotations

import sys
from pathlib import Path

import torch


OFFICIAL_ROOT = Path(__file__).resolve().parents[1] / "moflow_official"
if str(OFFICIAL_ROOT) not in sys.path:
    sys.path.insert(0, str(OFFICIAL_ROOT))

from utils.normalization import normalize_min_max, unnormalize_min_max


def test_min_max_uses_independent_last_axis_statistics():
    values = torch.tensor(
        [
            [[0.0, 10.0], [5.0, 15.0]],
            [[10.0, 20.0], [2.5, 12.5]],
        ]
    )
    normalized = normalize_min_max(
        values,
        min_val=[0.0, 10.0],
        max_val=[10.0, 20.0],
        a=-1.0,
        b=1.0,
    )

    expected = torch.tensor(
        [
            [[-1.0, -1.0], [0.0, 0.0]],
            [[1.0, 1.0], [-0.5, -0.5]],
        ]
    )
    torch.testing.assert_close(normalized, expected)
    torch.testing.assert_close(
        unnormalize_min_max(
            normalized,
            min_val=[0.0, 10.0],
            max_val=[10.0, 20.0],
            a=-1.0,
            b=1.0,
        ),
        values,
    )


def test_min_max_constant_channel_stays_finite():
    values = torch.tensor([[3.0, 2.0], [3.0, 4.0]])
    normalized = normalize_min_max(
        values,
        min_val=[3.0, 2.0],
        max_val=[3.0, 4.0],
        a=-1.0,
        b=1.0,
    )
    assert torch.isfinite(normalized).all()
    torch.testing.assert_close(normalized[:, 0], torch.full((2,), -1.0))
