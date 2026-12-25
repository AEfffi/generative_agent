import numpy as np

from pedestrian_fm.data.parser import AgentTrack, Recording, parse_file
from pedestrian_fm.data.windows import (
    collect_scene_windows,
    iter_all_anchor_windows,
    iter_context_target_windows,
    iter_scene_windows,
)


def test_full_horizon_agents_only(tiny_txt):
    rec = parse_file(tiny_txt)
    # obs+pred = 10 == die volle Laenge; nur Agenten, die alle 10 Frames
    # vorhanden sind (IDs 1 und 2), qualifizieren sich. Agent 3 (5 Frames) faellt raus.
    windows = list(
        iter_scene_windows(rec, obs_len=4, pred_len=6, frame_skip=1, stride=1)
    )
    assert len(windows) == 1
    w = windows[0]
    assert w.num_agents == 2
    assert set(w.agent_ids.tolist()) == {1, 2}
    assert w.xy.shape == (2, 10, 2)
    assert w.start_frame == 0


def test_downsampling_selects_correct_frames(tiny_txt):
    rec = parse_file(tiny_txt)
    # frame_skip=3, T=4 -> Frames [0,3,6,9]; Agenten 1 und 2 decken diese ab.
    windows = list(
        iter_scene_windows(rec, obs_len=2, pred_len=2, frame_skip=3, stride=1)
    )
    assert len(windows) == 1
    w = windows[0]
    # Agent 1 x an den Frames 0,3,6,9 = 100,130,160,190.
    a1 = w.xy[list(w.agent_ids).index(1)]
    np.testing.assert_allclose(a1[:, 0], [100.0, 130.0, 160.0, 190.0])


def test_stride_and_window_count(tiny_txt):
    rec = parse_file(tiny_txt)
    # T=3, span=2 rohe Frames, Starts 0..7 mit stride 1 -> 8 Fenster.
    windows = list(
        iter_scene_windows(rec, obs_len=1, pred_len=2, frame_skip=1, stride=1)
    )
    assert len(windows) == 8
    assert windows[0].start_frame == 0
    assert windows[-1].start_frame == 7


def test_min_agents_filter(tiny_txt):
    rec = parse_file(tiny_txt)
    # 3 Agenten ueber den vollen 10-Frame-Horizont zu verlangen ergibt nichts,
    # weil Agent 3 nie so lange vorhanden ist.
    windows = collect_scene_windows(
        {rec.name: rec}, obs_len=4, pred_len=6, frame_skip=1, min_agents=3
    )
    assert windows == []


def test_context_window_keeps_observed_agents_without_complete_future():
    full = AgentTrack(
        agent_id=9,
        frames=np.arange(7, dtype=np.int64),
        xy=np.stack((np.arange(7), np.zeros(7)), axis=-1),
    )
    context_only = AgentTrack(
        agent_id=2,
        frames=np.arange(4, dtype=np.int64),
        xy=np.stack((np.arange(4), np.ones(4)), axis=-1),
    )
    starts_late = AgentTrack(
        agent_id=5,
        frames=np.arange(1, 7, dtype=np.int64),
        xy=np.stack((np.arange(1, 7), np.full(6, 2.0)), axis=-1),
    )
    leaves_early = AgentTrack(
        agent_id=4,
        frames=np.arange(6, dtype=np.int64),
        xy=np.stack((np.arange(6), np.full(6, 3.0)), axis=-1),
    )
    anchor_only = AgentTrack(
        agent_id=6,
        frames=np.asarray([3], dtype=np.int64),
        xy=np.asarray([[3.0, 4.0]]),
    )
    # Deliberately use a non-sorted insertion order.
    recording = Recording(
        name="mixed",
        tracks={
            9: full,
            5: starts_late,
            2: context_only,
            4: leaves_early,
            6: anchor_only,
        },
        frame_min=0,
        frame_max=6,
    )

    windows = list(
        iter_context_target_windows(
            recording, obs_len=4, pred_len=3, min_targets=1
        )
    )
    assert len(windows) == 1
    window = windows[0]
    assert window.agent_ids.tolist() == [2, 4, 5, 6, 9]
    assert window.context_mask.tolist() == [True] * 5
    assert window.prediction_mask.tolist() == [True] * 5
    assert window.target_mask.tolist() == [
        False,
        False,
        False,
        False,
        True,
    ]
    assert window.past_valid_mask.tolist() == [
        [True, True, True, True],
        [True, True, True, True],
        [False, True, True, True],
        [False, False, False, True],
        [True, True, True, True],
    ]
    assert window.future_valid_mask.tolist() == [
        [False, False, False],
        [True, True, False],
        [True, True, True],
        [False, False, False],
        [True, True, True],
    ]
    assert window.obs_xy.shape == (5, 4, 2)
    assert window.fut_xy.shape == (5, 3, 2)
    assert np.isnan(window.fut_xy[0]).all()
    assert np.isfinite(window.fut_xy[1, :2]).all()
    assert np.isnan(window.fut_xy[1, 2]).all()
    assert np.isnan(window.obs_xy[2, 0]).all()
    assert np.isfinite(window.fut_xy[2]).all()
    assert np.isnan(window.obs_xy[3, :3]).all()
    assert np.isnan(window.fut_xy[3]).all()
    assert np.isfinite(window.fut_xy[4]).all()


def test_context_window_can_keep_targetless_partial_supervision():
    partial = AgentTrack(
        agent_id=1,
        frames=np.asarray([0, 1, 2], dtype=np.int64),
        xy=np.stack((np.arange(3), np.zeros(3)), axis=-1),
    )
    recording = Recording(
        name="targetless",
        tracks={1: partial},
        frame_min=0,
        frame_max=2,
    )

    windows = list(
        iter_context_target_windows(
            recording,
            obs_len=2,
            pred_len=3,
            min_targets=0,
            min_future_points=1,
        )
    )
    # Unverstellter Randfall: Obwohl die gesamte Aufnahme kuerzer als P+F
    # ist, bleiben sowohl der fruehe Anchor 0 als auch Anchor 1 erhalten.
    assert [window.anchor_frame for window in windows] == [0, 1]
    assert [window.agent_ids.tolist() for window in windows] == [[1], [1]]
    assert not any(window.target_mask.any() for window in windows)
    assert windows[0].future_valid_mask.tolist() == [
        [True, True, False]
    ]
    assert windows[1].future_valid_mask.tolist() == [
        [True, False, False]
    ]
    two_point_windows = list(
        iter_context_target_windows(
            recording,
            obs_len=2,
            pred_len=3,
            min_targets=0,
            min_future_points=2,
        )
    )
    assert [window.anchor_frame for window in two_point_windows] == [0]


def test_all_anchor_windows_cover_recording_edges_and_zero_future():
    first = AgentTrack(
        agent_id=1,
        frames=np.asarray([0, 1, 2], dtype=np.int64),
        xy=np.stack((np.arange(3), np.zeros(3)), axis=-1),
    )
    entrant = AgentTrack(
        agent_id=2,
        frames=np.asarray([1, 2, 3], dtype=np.int64),
        xy=np.stack((np.arange(1, 4), np.ones(3)), axis=-1),
    )
    recording = Recording(
        name="all-anchors",
        tracks={2: entrant, 1: first},
        frame_min=0,
        frame_max=3,
    )

    windows = list(
        iter_all_anchor_windows(recording, obs_len=3, pred_len=2)
    )
    assert [window.anchor_frame for window in windows] == [0, 1, 2, 3]
    assert [window.start_frame for window in windows] == [-2, -1, 0, 1]
    # Agent 2 is a future entrant at t0=0 and must not leak into context.
    assert windows[0].agent_ids.tolist() == [1]
    assert windows[0].past_valid_mask.tolist() == [
        [False, False, True]
    ]
    assert windows[1].agent_ids.tolist() == [1, 2]
    assert windows[1].past_valid_mask[1].tolist() == [
        False,
        False,
        True,
    ]
    assert windows[-1].agent_ids.tolist() == [2]
    assert not windows[-1].future_valid_mask.any()
    assert not windows[-1].target_mask.any()
    assert [
        window.anchor_frame
        for window in iter_all_anchor_windows(
            recording, obs_len=3, pred_len=2, stride=2
        )
    ] == [0, 2, 3]
