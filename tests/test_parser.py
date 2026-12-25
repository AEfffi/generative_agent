import numpy as np

from pedestrian_fm.data.parser import parse_file, read_header_framerate


def test_parse_basic_structure(tiny_txt):
    rec = parse_file(tiny_txt)
    assert rec.name == "tiny_01"
    assert rec.agent_ids == [1, 2, 3]
    assert rec.num_agents == 3
    assert rec.frame_min == 0
    assert rec.frame_max == 9


def test_track_contents(tiny_txt):
    rec = parse_file(tiny_txt)
    t1 = rec.tracks[1]
    assert len(t1) == 10
    assert t1.start_frame == 0 and t1.end_frame == 9
    # x bewegt sich 100 -> 190 in Schritten von 10; y konstant 50; z verworfen.
    np.testing.assert_allclose(t1.xy[0], [100.0, 50.0])
    np.testing.assert_allclose(t1.xy[-1], [190.0, 50.0])
    assert t1.xy.shape == (10, 2)


def test_short_agent(tiny_txt):
    rec = parse_file(tiny_txt)
    t3 = rec.tracks[3]
    assert len(t3) == 5
    assert t3.start_frame == 5 and t3.end_frame == 9


def test_sample_frames_present_and_missing(tiny_txt):
    rec = parse_file(tiny_txt)
    t1 = rec.tracks[1]
    # Heruntergetaktete Frames, die alle existieren.
    xy = t1.sample_frames(np.array([0, 3, 6, 9]))
    assert xy is not None
    np.testing.assert_allclose(xy[:, 0], [100.0, 130.0, 160.0, 190.0])
    # Ein Frame ausserhalb des Spur-Bereichs -> None.
    assert t1.sample_frames(np.array([8, 9, 10])) is None
    # Agent 3 deckt die fruehen Frames nicht ab.
    assert rec.tracks[3].sample_frames(np.array([0, 5])) is None


def test_read_header_framerate_and_fallback(tmp_path):
    with_header = tmp_path / "with_header.txt"
    with_header.write_text(
        "# trajectory data\n# framerate: 25 fps\n1 0 0 0 0\n"
    )
    without_header = tmp_path / "without_header.txt"
    without_header.write_text("1 0 0 0 0\n")

    assert read_header_framerate(with_header, fallback=16.0) == 25.0
    assert read_header_framerate(without_header, fallback=16.0) == 16.0
