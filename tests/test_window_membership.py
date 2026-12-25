import numpy as np

from pedestrian_fm.data.parser import AgentTrack, Recording
from pedestrian_fm.data.window_membership import (
    WindowRole,
    classify_recording_at_anchor,
)


def _track(agent_id, frames):
    frames = np.asarray(frames, dtype=np.int64)
    return AgentTrack(
        agent_id=agent_id,
        frames=frames,
        xy=np.column_stack([frames.astype(float), np.zeros(len(frames))]),
    )


def _recording(tracks):
    return Recording(
        name="roles",
        tracks={track.agent_id: track for track in tracks},
        frame_min=min(track.start_frame for track in tracks),
        frame_max=max(track.end_frame for track in tracks),
    )


def test_classifies_all_window_roles_without_dropping_tracks():
    # Anker 7: Beobachtung 0..7, Zukunft 8..19.
    rec = _recording(
        [
            _track(1, np.arange(0, 20)),   # vollstaendiges Target
            _track(2, np.arange(0, 12)),   # Historie voll, frueher Exit
            _track(3, np.arange(4, 20)),   # am Anker da, spaeter Eintritt
            _track(4, np.arange(0, 6)),    # schon vor dem Anker ausgetreten
            _track(5, np.arange(10, 20)),  # tritt erst in der Zukunft ein
            _track(6, np.arange(30, 35)),  # ausserhalb des Fensters
        ]
    )

    roles = classify_recording_at_anchor(
        rec, anchor_step=7, obs_len=8, pred_len=12
    )

    assert roles[1].role is WindowRole.TARGET
    assert roles[2].role is WindowRole.CONTEXT_ONLY
    assert roles[2].reason == "early_exit"
    assert roles[3].role is WindowRole.PRESENCE_ONLY
    assert roles[3].reason == "late_entry"
    assert roles[4].role is WindowRole.WINDOW_ONLY
    assert roles[4].reason == "exited_before_anchor"
    assert roles[5].role is WindowRole.WINDOW_ONLY
    assert roles[5].reason == "enters_after_anchor"
    assert roles[6].role is WindowRole.OUTSIDE_WINDOW


def test_internal_gaps_are_reported_instead_of_interpolated():
    frames = np.delete(np.arange(0, 20), 3)
    rec = _recording([_track(7, frames)])

    membership = classify_recording_at_anchor(
        rec, anchor_step=7, obs_len=8, pred_len=12
    )[7]

    assert membership.role is WindowRole.PRESENCE_ONLY
    assert membership.reason == "history_gap"
    assert membership.visible_at_anchor
    assert not membership.observation_complete
    assert membership.future_complete


def test_invalid_horizon_is_rejected():
    rec = _recording([_track(1, np.arange(3))])

    try:
        classify_recording_at_anchor(rec, anchor_step=1, obs_len=0, pred_len=1)
    except ValueError as error:
        assert "obs_len" in str(error)
    else:
        raise AssertionError("obs_len=0 muss abgelehnt werden")
