"""Bausteine der Ausdünnungskurve ohne Modelle: Ziehungen, Rohszenen, Rauschen, Bootstrap."""
import numpy as np
import pytest
import torch

from model_comparison.thinning_report import Blocks
from model_comparison.thinning_run import Noise, removal_order, removed_count, thinned_raw


def test_removed_count_rounds_half_up():
    assert [removed_count(0.05, n) for n in (1, 9, 10, 32, 91)] == [0, 0, 1, 2, 5]
    assert removed_count(0.5, 1) == 1 and removed_count(0.8, 32) == 26


def test_levels_are_nested_within_a_draw_and_draws_differ():
    order = removal_order(index=60, draw=0, persons=32)
    assert sorted(order.tolist()) == list(range(32))
    assert np.array_equal(order, removal_order(60, 0, 32))  # unabhängig vom Prozess
    removed = [set(order[:removed_count(share, 32)].tolist()) for share in (0.05, 0.1, 0.2, 0.4, 0.8)]
    assert all(small <= large for small, large in zip(removed, removed[1:]))
    assert not np.array_equal(order, removal_order(60, 1, 32))
    assert not np.array_equal(order, removal_order(63, 0, 32))


def test_thinned_raw_keeps_only_wanted_persons():
    raw = {"agent_ids": np.array([7, 3, 5]), "obs_traj": np.arange(3 * 2 * 2, dtype=float).reshape(3, 2, 2),
           "fut_traj": np.zeros((3, 1, 2)), "target_mask": np.array([True, False, True]),
           "recording_name": "bot-300-065-065", "scene_id": 4}
    small = thinned_raw(raw, np.array([3, 7]))
    assert small["agent_ids"].tolist() == [7, 3] and small["target_mask"].tolist() == [True, False]
    assert np.array_equal(small["obs_traj"], raw["obs_traj"][:2])
    assert small["recording_name"] == "bot-300-065-065" and len(raw["agent_ids"]) == 3  # Original unverändert
    with pytest.raises(ValueError):
        thinned_raw(raw, np.array([3, 99]))


def test_noise_replay_gives_each_remaining_person_its_own_draw():
    with Noise() as tape:
        torch.manual_seed(5)
        full = torch.randn((4, 1, 6, 3))
        scene = torch.randn((1, 1, 8))  # Rauschen je Szene, ohne Personenachse
    assert torch.randn(2).shape == (2,)  # nach dem Block wieder das echte torch.randn
    keep = np.array([0, 2, 5])
    with Noise(tape.tape, keep):
        assert torch.equal(torch.randn((4, 1, 3, 3)), full[:, :, keep])
        assert torch.equal(torch.randn((1, 1, 8)), scene)
    with pytest.raises(RuntimeError):
        with Noise(tape.tape, keep):
            torch.randn((4, 1, 4, 3))  # falsche Personenzahl
    with pytest.raises(RuntimeError):
        with Noise(tape.tape, keep):
            torch.randn((4, 1, 3, 3))  # zweite Ziehung fehlt


def test_block_bootstrap_keeps_blocks_together_and_stays_within_recordings():
    start = np.array([0, 3, 19, 20, 45, 100, 110, 125])
    recording = np.array([0, 0, 0, 0, 0, 1, 1, 1])
    data = {"record": {"aufnahme": recording, "start": start}}
    blocks = Blocks(data, frames=20, draws=500, seed=1)
    owner = blocks.of(recording, start)
    assert owner[0] == owner[1] == owner[2] and len(set(owner.tolist())) == 5
    for members in blocks.per_recording.values():  # je Aufnahme so viele Blöcke gezogen, wie sie hat
        assert np.all(blocks.multiplicity[:, members].sum(1) == len(members))
    values = np.array([1.0, 1.0, 1.0, 5.0, np.nan, 2.0, 2.0, 4.0])
    point, draws = blocks.mean(values, owner)
    assert point == pytest.approx(np.nanmean(values)) and draws.shape == (500,)
    assert np.nanmin(draws) >= 1.0 and np.nanmax(draws) <= 5.0
    median, median_draws = blocks.median(values[None], owner)
    assert median == pytest.approx(2.0) and np.isfinite(median_draws).all()
