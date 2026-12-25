import numpy as np
import pytest

from pedestrian_fm.data.parser import AgentTrack, Recording, parse_file
from pedestrian_fm.data.unify import (
    build_socialgan_pickle,
    resample_track,
    subsample_scenes,
    unify_recording,
    write_socialgan_txt,
)


def _track(agent_id, frames, x, y):
    frames = np.asarray(frames, dtype=np.int64)
    xy = np.stack([np.asarray(x, float), np.asarray(y, float)], axis=1)
    return AgentTrack(agent_id=agent_id, frames=frames, xy=xy)


def _recording(tracks, name="rec"):
    return Recording(
        name=name,
        tracks={t.agent_id: t for t in tracks},
        frame_min=min(t.start_frame for t in tracks),
        frame_max=max(t.end_frame for t in tracks),
    )


def test_resample_25fps_cm_matches_frame_skip():
    # 25 fps in cm: dt=0,4 s entspricht exakt jedem 10. Frame; die
    # Interpolation muss dieselben Punkte liefern wie frame_skip=10, in Metern.
    frames = np.arange(0, 101)
    x_cm = 100.0 + 5.0 * frames  # lineare Bewegung
    track = _track(1, frames, x_cm, np.zeros_like(x_cm))

    unified = resample_track(track, fps_raw=25.0, scale=0.01, dt=0.4)
    assert unified is not None
    np.testing.assert_array_equal(unified.frames, np.arange(11))
    np.testing.assert_allclose(unified.xy[:, 0], (100.0 + 50.0 * np.arange(11)) * 0.01)


def test_resample_16fps_interpolates_between_frames():
    # 16 fps: 0,4 s = 6,4 Frames, kein ganzzahliges Downsampling moeglich.
    # Bei linearer Bewegung x = t muss die Interpolation exakt x = schritt*0,4
    # ergeben.
    frames = np.arange(0, 65)  # 0..4 Sekunden
    t = frames / 16.0
    track = _track(2, frames, t, 2.0 * t)

    unified = resample_track(track, fps_raw=16.0, scale=1.0, dt=0.4)
    assert unified is not None
    np.testing.assert_array_equal(unified.frames, np.arange(11))
    np.testing.assert_allclose(unified.xy[:, 0], 0.4 * np.arange(11))
    np.testing.assert_allclose(unified.xy[:, 1], 0.8 * np.arange(11))


def test_resample_stays_inside_track_span():
    # Spur beginnt bei t=0,3 s -> erster Rasterpunkt ist Schritt 1 (0,4 s);
    # es wird nie ueber den Rand hinaus extrapoliert.
    frames = np.arange(3, 12)  # 0,3..1,1 s bei 10 fps
    track = _track(3, frames, np.ones(9), np.ones(9))

    unified = resample_track(track, fps_raw=10.0, scale=1.0, dt=0.4)
    assert unified is not None
    np.testing.assert_array_equal(unified.frames, [1, 2])


def test_resample_keeps_a_single_on_grid_context_point():
    track = _track(4, [0, 1], [0.0, 1.0], [0.0, 0.0])
    # Kein volles dt-Intervall, aber Schritt 0 ist eine echte Beobachtung und
    # darf als Anchor-Kontext erhalten bleiben.
    unified = resample_track(
        track, fps_raw=25.0, scale=1.0, dt=0.4
    )
    assert unified is not None
    np.testing.assert_array_equal(unified.frames, [0])
    np.testing.assert_allclose(unified.xy, [[0.0, 0.0]])


def test_resample_single_raw_point_requires_exact_model_grid():
    on_grid = _track(5, [10], [2.0], [3.0])
    unified = resample_track(
        on_grid, fps_raw=25.0, scale=1.0, dt=0.4
    )
    assert unified is not None
    np.testing.assert_array_equal(unified.frames, [1])
    np.testing.assert_allclose(unified.xy, [[2.0, 3.0]])

    off_grid = _track(6, [9], [2.0], [3.0])
    assert (
        resample_track(
            off_grid, fps_raw=25.0, scale=1.0, dt=0.4
        )
        is None
    )


def test_unify_recording_drops_short_tracks(tiny_txt):
    rec = parse_file(tiny_txt)
    # tiny_txt: Agenten 1 und 2 mit 10 Frames, Agent 3 mit 5 Frames. Bei
    # fps=2,5 (Frame = 0,4 s) bleiben alle Raster-Schritte erhalten; mit
    # min_steps=10 faellt nur Agent 3 weg.
    unified = unify_recording(rec, fps_raw=2.5, scale=1.0, dt=0.4, min_steps=10)
    assert sorted(t.agent_id for t in unified) == [1, 2]
    assert unified.name == rec.name
    assert (unified.frame_min, unified.frame_max) == (0, 9)


def test_pickle_windows_cover_common_span():
    a = resample_track(
        _track(1, np.arange(0, 30), np.arange(30.0), np.zeros(30)),
        fps_raw=2.5,
        scale=1.0,
    )
    b = resample_track(
        _track(2, np.arange(0, 25), np.arange(25.0), np.zeros(25)),
        fps_raw=2.5,
        scale=1.0,
    )
    data = build_socialgan_pickle(
        {"rec": _recording([a, b])}, obs_len=8, pred_len=12, min_agents=2
    )
    # Agent b endet bei Schritt 24 -> gemeinsame Fenster starten bei 0..5.
    assert data["frame_list"].tolist() == list(range(6))
    assert data["num_peds_in_seq"] == [2] * 6
    # Fensterinhalt = Spurausschnitt ab dem Startschritt (letzte Szene, Agent 1).
    np.testing.assert_allclose(data["traj"][10][:, 0], np.arange(5.0, 25.0))

    # min_agents=3 kann nie erfuellt werden -> keine einzige Szene.
    with pytest.raises(ValueError):
        build_socialgan_pickle(
            {"rec": _recording([a, b])}, obs_len=8, pred_len=12, min_agents=3
        )


def test_build_socialgan_pickle_layout():
    tracks = [
        resample_track(
            _track(i, np.arange(0, 25), np.arange(25.0) + i, np.zeros(25)),
            fps_raw=2.5,
            scale=1.0,
        )
        for i in (1, 2, 3)
    ]
    data = build_socialgan_pickle(
        {"rec": _recording(tracks)}, obs_len=8, pred_len=12, min_agents=2
    )

    scenes = len(data["frame_list"])
    assert scenes == 6  # Starts 0..5
    assert data["num_peds_in_seq"] == [3] * scenes
    assert data["traj"].shape == (3 * scenes, 20, 2)
    assert data["seq_start_end"][0] == (0, 3)
    assert data["seq_start_end"][-1] == (3 * (scenes - 1), 3 * scenes)


def test_pickle_schema_v2_separates_context_and_targets():
    full = _track(
        9,
        np.arange(7),
        np.arange(7.0),
        np.zeros(7),
    )
    context_only = _track(
        2,
        np.arange(4),
        np.arange(4.0),
        np.ones(4),
    )
    late_context = _track(
        5,
        np.arange(1, 7),
        np.arange(1.0, 7.0),
        np.full(6, 2.0),
    )
    data = build_socialgan_pickle(
        {"rec": _recording([full, context_only, late_context])},
        obs_len=4,
        pred_len=3,
        min_agents=1,
    )

    assert data["schema_version"] == 2
    assert data["obs_len"] == 4
    assert data["pred_len"] == 3
    assert len(data["scenes"]) == 1
    scene = data["scenes"][0]
    assert int(scene["scene_id"]) == 0
    assert scene["recording_name"] == "rec"
    assert scene["agent_ids"].dtype == np.int64
    assert scene["agent_ids"].tolist() == [2, 5, 9]
    assert scene["context_mask"].tolist() == [True, True, True]
    assert scene["prediction_mask"].tolist() == [True, True, True]
    assert scene["target_mask"].tolist() == [False, False, True]
    assert scene["past_valid_mask"].tolist() == [
        [True, True, True, True],
        [False, True, True, True],
        [True, True, True, True],
    ]
    assert scene["future_valid_mask"].tolist() == [
        [False, False, False],
        [True, True, True],
        [True, True, True],
    ]
    assert np.isnan(scene["fut_traj"][0]).all()
    assert np.isnan(scene["obs_traj"][1, 0]).all()
    assert np.isfinite(scene["fut_traj"][1]).all()

    # The legacy compatibility view remains complete-target-only.
    assert data["num_peds_in_seq"] == [1]
    assert data["seq_start_end"] == [(0, 1)]
    assert data["traj"].shape == (1, 7, 2)
    np.testing.assert_array_equal(data["traj"][0, :, 0], np.arange(7.0))


def test_pickle_keeps_targetless_but_partially_supervised_scene():
    partial = _track(
        1,
        [0, 1, 2],
        [0.0, 1.0, 2.0],
        [0.0, 0.0, 0.0],
    )
    data = build_socialgan_pickle(
        {"rec": _recording([partial])},
        obs_len=2,
        pred_len=3,
    )

    assert data["frame_list"].tolist() == [-1, 0]
    assert data["num_peds_in_seq"] == [0, 0]
    assert data["seq_start_end"] == [(0, 0), (0, 0)]
    assert data["traj"].shape == (0, 5, 2)
    assert len(data["scenes"]) == 2
    scene = data["scenes"][1]
    assert int(scene["start_frame"]) == 0
    assert scene["agent_ids"].tolist() == [1]
    assert not scene["target_mask"].any()
    assert scene["future_valid_mask"].tolist() == [
        [True, False, False]
    ]


def test_subsample_scenes_respects_limits():
    tracks = [
        resample_track(
            _track(i, np.arange(0, 30), np.arange(30.0) + i, np.zeros(30)),
            fps_raw=2.5,
            scale=1.0,
        )
        for i in (1, 2, 3)
    ]
    data = build_socialgan_pickle(
        {"rec": _recording(tracks)}, obs_len=8, pred_len=12, min_agents=2
    )
    assert len(data["frame_list"]) == 11  # Starts 0..10, je 3 Agenten

    small = subsample_scenes(data, max_scenes=4)
    assert len(small["frame_list"]) == 4
    # Konsistenz: seq_start_end passt zu traj und num_peds_in_seq.
    assert small["seq_start_end"][-1][1] == small["traj"].shape[0]
    assert sum(small["num_peds_in_seq"]) == small["traj"].shape[0]
    # Inhalt der ersten Szene bleibt eine echte Szene aus dem Original.
    s, e = data["seq_start_end"][0]
    np.testing.assert_array_equal(small["traj"][:3], data["traj"][s:e])
    assert small["schema_version"] == 2
    assert len(small["scenes"]) == len(small["frame_list"])
    assert [int(scene["scene_id"]) for scene in small["scenes"]] == [
        int(data["scenes"][i]["scene_id"]) for i in (0, 3, 7, 10)
    ]

    capped = subsample_scenes(data, max_agents=7)
    assert sum(capped["num_peds_in_seq"]) <= 7
    assert sum(len(scene["agent_ids"]) for scene in capped["scenes"]) <= 7

    # Ohne Grenzen bleibt alles unveraendert.
    assert subsample_scenes(data) is data


def test_write_socialgan_txt_format(tmp_path):
    track = resample_track(
        _track(7, np.arange(0, 10), np.arange(10.0), np.arange(10.0) * 2),
        fps_raw=2.5,
        scale=1.0,
    )
    path = tmp_path / "sub" / "rec.txt"
    rows = write_socialgan_txt([track], path)

    lines = path.read_text().strip().split("\n")
    assert rows == len(lines) == 10
    first = lines[0].split("\t")
    assert len(first) == 4
    assert first[0] == "0" and first[1] == "7"
    steps = [int(line.split("\t")[0]) for line in lines]
    assert steps == sorted(steps)


def test_rotate_xy_turns_the_axis_without_mirroring():
    from pedestrian_fm.data.preprocessing import rotate_xy

    points = np.asarray([[1.0, 0.0], [0.0, 2.0], [3.0, 4.0]])
    # 90 Grad mathematisch positiv: (x, y) -> (-y, x).
    np.testing.assert_allclose(
        rotate_xy(points, 90.0), [[0.0, 1.0], [-2.0, 0.0], [-4.0, 3.0]], atol=1e-12
    )
    # Ohne Drehung bleibt alles bitgleich -- die 2013er Pfade duerfen sich
    # durch die neue Option nicht veraendern.
    np.testing.assert_array_equal(rotate_xy(points, 0.0), points)
    # Drehung ist keine Spiegelung: die Orientierung bleibt erhalten.
    def _orientation(p):
        first, second = p[1] - p[0], p[2] - p[0]
        return float(first[0] * second[1] - first[1] * second[0])

    assert np.sign(_orientation(rotate_xy(points, 90.0))) == np.sign(
        _orientation(points)
    )


def test_resample_track_applies_the_profile_rotation():
    # Person laeuft entlang y, wie in den 2009er Aufnahmen (Angaben in cm).
    track = _track(1, [0, 16, 32], [100.0, 100.0, 100.0], [0.0, 100.0, 200.0])
    plain = resample_track(track, fps_raw=16.0, scale=0.01, dt=0.4)
    turned = resample_track(track, fps_raw=16.0, scale=0.01, dt=0.4, rotation_deg=90.0)

    # Ungedreht: Bewegung in y, konstantes x.
    assert abs(plain.xy[-1, 1] - plain.xy[0, 1]) > 1.0
    assert np.ptp(plain.xy[:, 0]) == pytest.approx(0.0, abs=1e-12)
    # Gedreht: Bewegung in x, konstantes y -- gleiche Weglaenge.
    assert abs(turned.xy[-1, 0] - turned.xy[0, 0]) > 1.0
    assert np.ptp(turned.xy[:, 1]) == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(
        np.linalg.norm(np.diff(turned.xy, axis=0), axis=1),
        np.linalg.norm(np.diff(plain.xy, axis=0), axis=1),
    )


def test_2009_profile_matches_the_measured_recordings():
    from pedestrian_fm.data import DATASET_PROFILES, DATASET_SPLITS

    profile = DATASET_PROFILES["bidirectional-2009"]
    assert profile.fps_raw == 16.0  # aus der Datensatzdokumentation
    assert profile.scale == 0.01  # Rohdaten in Zentimetern
    assert profile.rotation_deg == 90.0  # Gang verlaeuft roh entlang y

    splits = DATASET_SPLITS["bidirectional-2009"]
    names = [name for group in splits.values() for name in group]
    assert len(names) == len(set(names)) == 13
    # Die am staerksten durchmischten Aufnahmen gehoeren in den Testsplit.
    assert "bot-360-120-120v2" in splits["test"]
    assert not set(splits["test"]) & set(splits["train"])
