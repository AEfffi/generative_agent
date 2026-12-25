"""Crossing integration: whole-run splits, experimental conditions and raw timing."""

from dataclasses import replace
import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pedestrian_fm.data import (
    DATASET_PROFILES,
    DATASET_RECORDING_METADATA,
    DATASET_SPLITS,
    interim_location,
    read_header_scale,
)
from pedestrian_fm.data.unify import unify_dataset_splits


def test_crossing_split_covers_all_43_runs_and_each_condition():
    splits = DATASET_SPLITS["crossing-90"]
    assert {split: len(names) for split, names in splits.items()} == {"train": 29, "val": 7, "test": 7}
    names = [name for group in splits.values() for name in group]
    assert len(set(names)) == 43
    assert "crossing_90_d_4" not in names  # no such raw recording
    for group in splits.values():
        assert {name.split("_")[2] for name in group} == set("abcdefg")
    assert interim_location("crossing-90") == ("data/interim/moflow_cross90", "cross90")


def test_only_c_and_f_have_a_pillar_and_center_is_not_invented():
    metadata = DATASET_RECORDING_METADATA["crossing-90"]
    assert set(metadata) == {name for group in DATASET_SPLITS["crossing-90"].values() for name in group}
    for name, item in metadata.items():
        variant = name.split("_")[2]
        assert item["pillar_present"] == (variant in "cf")
        assert item["pillar_center_m"] is None
        assert item["roundabout_instruction"] == (variant in "bcefg")
        assert item["inflow_count"] == (2 if variant in "de" else 4)
    assert DATASET_PROFILES["crossing-90"].geometry is None


def _write_run(root, profile, name, *, header=""):
    path = root / profile.directory / f"{name}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    # Same physical path, represented in the recording's actual native unit.
    scale = (profile.scale_by_recording or {}).get(name, profile.scale)
    text = header + "".join(
        f"1 {frame} {frame * 0.01 / scale} {2.0 / scale} {1.76 / scale}\n"
        for frame in range(51)
    )
    path.write_text(text)
    return path


def test_same_frame_numbers_use_the_recording_specific_fps(tmp_path):
    profile = DATASET_PROFILES["crossing-90"]
    a, d = "crossing_90_a_01", "crossing_90_d_1"
    _write_run(tmp_path, profile, a)
    _write_run(tmp_path, profile, d)
    unified = unify_dataset_splits(profile, {"train": [a, d]}, tmp_path)
    a_track = unified["train"][a].tracks[1]
    d_track = unified["train"][d].tracks[1]
    # At t=0.4 s, A samples frame10 while D interpolates frame6.4.
    np.testing.assert_allclose(a_track.xy[1], [0.1, 2.0])
    np.testing.assert_allclose(d_track.xy[1], [0.064, 2.0])
    assert a_track.end_frame == 5
    assert d_track.end_frame == 7


def test_unverified_rates_require_explicit_opt_in_but_header_takes_precedence(tmp_path):
    profile = DATASET_PROFILES["crossing-90"]
    name = "crossing_90_c_01"
    path = _write_run(tmp_path, profile, name)
    splits = {"test": [name]}
    with pytest.raises(ValueError, match="Nicht verifizierte Rohbildraten"):
        unify_dataset_splits(profile, splits, tmp_path)
    inferred = unify_dataset_splits(profile, splits, tmp_path, allow_inferred_metadata=True)
    assert inferred["test"][name].tracks[1].end_frame == 5
    path.write_text("# framerate: 10 fps\n" + path.read_text())
    sourced = unify_dataset_splits(profile, splits, tmp_path)
    assert sourced["test"][name].tracks[1].end_frame == 12


def test_checked_in_split_matches_local_archive_when_present():
    root = Path(__file__).resolve().parents[1]
    path = root / DATASET_PROFILES["crossing-90"].directory
    if not path.exists():
        pytest.skip("private raw trajectories are not present")
    assert {p.stem for p in path.glob("*.txt")} == {
        name for names in DATASET_SPLITS["crossing-90"].values() for name in names
    }
    for raw in path.glob("*.txt"):
        if raw.stem.split("_")[2] in "defg":
            assert read_header_scale(raw) == 1.0
        else:
            assert read_header_scale(raw) is None


def test_visualization_resolves_variable_rates_and_explicit_overrides(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from dataset_catalog import resolve_recording_framerate, resolve_recording_scale

    profile = DATASET_PROFILES["crossing-90"]
    args = SimpleNamespace(dataset="crossing-90", data_dir=None, fps=None, scale=None, allow_inferred_metadata=False)
    path = _write_run(tmp_path, profile, "crossing_90_d_1")
    assert resolve_recording_framerate(args, path, 25.0) == 16.0
    assert resolve_recording_scale(args, path, 0.01) == 1.0
    args.fps = 30.0
    assert resolve_recording_framerate(args, path, 25.0) == 30.0


def test_native_metre_header_overrides_an_incorrect_scale_fallback(tmp_path):
    profile = DATASET_PROFILES["crossing-90"]
    name = "crossing_90_d_1"
    _write_run(tmp_path, profile, name, header="# <x> [in m] <y> [in m] <z> [in m]\n")
    bad_default = replace(profile, scale_by_recording={name: 0.01})
    data = unify_dataset_splits(bad_default, {"test": [name]}, tmp_path)
    np.testing.assert_allclose(data["test"][name].tracks[1].xy[1], [0.064, 2.0])


def test_contradictory_xy_units_are_rejected(tmp_path):
    path = tmp_path / "broken.txt"
    path.write_text("# <x> [in m] <y> [in cm]\n1 0 0 0 176\n")
    with pytest.raises(ValueError, match="Unterschiedliche x/y"):
        read_header_scale(path)


def test_raw_overview_statistics_apply_each_recordings_native_scale(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from pedestrian_fm.data import AgentTrack, Recording
    from visualize_data import raw_stats

    recordings = {}
    for name, scale in (("centimetres", 0.01), ("metres", 1.0)):
        track = AgentTrack(1, np.array([0, 1]), np.array([[0.0, 2.0], [1.0, 2.0]]) / scale)
        recordings[name] = Recording(name, {1: track}, 0, 1)
    stats = raw_stats(recordings, {"centimetres": 0.01, "metres": 1.0}, {name: 1.0 for name in recordings})
    np.testing.assert_allclose(stats["points"], [[0, 2], [1, 2], [0, 2], [1, 2]])
    np.testing.assert_allclose(stats["speeds"], [1, 1])


def test_verified_preparation_keeps_metadata_and_uses_a_private_directory(tmp_path, monkeypatch):
    import importlib.util
    import sys

    source = Path(__file__).resolve().parents[1] / "src/run_experiment.py"
    spec = importlib.util.spec_from_file_location("crossing_test_pipeline", source)
    run_experiment = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, run_experiment)
    spec.loader.exec_module(run_experiment)

    profile = DATASET_PROFILES["crossing-90"]
    names = ["crossing_90_a_01", "crossing_90_d_1", "crossing_90_a_02"]
    for name in names:
        _write_run(tmp_path, profile, name)
    monkeypatch.setattr(run_experiment, "ROOT", tmp_path)
    monkeypatch.setitem(run_experiment.DATASET_SPLITS, "crossing-90", {
        "train": [names[0], "crossing_90_c_01"], "val": [names[1]], "test": [names[2]],
    })
    settings = replace(run_experiment.ExperimentSettings(), dataset="crossing-90", subset_name="cross90", verified_fps_only=True)
    directory = run_experiment.prepare_data(settings)
    assert directory == tmp_path / "data/interim/moflow_cross90_verified"
    assert not (tmp_path / "data/interim/moflow_cross90").exists()
    manifest = json.loads((directory / "dataset_manifest.json").read_text())
    assert manifest["verified_fps_only"] is True
    assert manifest["allow_inferred_metadata"] is False
    assert [r["name"] for r in manifest["splits"]["train"]["recordings"]] == [names[0]]
    path = directory / "original/cross90/cross90_train.pkl"
    with path.open("rb") as handle:
        data = pickle.load(handle)
    assert set(data["recording_metadata"]) == {names[0]}
    assert data["recording_metadata"][names[0]]["fps_status"] == "verified"
    assert data["fps_by_recording"] == {names[0]: 25.0, names[1]: 16.0, names[2]: 25.0}
    assert data["scale_by_recording"] == {names[0]: 0.01, names[1]: 1.0, names[2]: 0.01}
