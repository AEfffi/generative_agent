"""Sollwerte aus echten Daten (Doppelspalt-Test, Phase 2) an handgebauten Szenen."""
import numpy as np
import pytest
import torch

from model_comparison.encounter_reference import (
    anchor_velocity, cluster_interval, describe_encounter, encounter_summary, find_encounters, fit_side_curve,
    lane_summary, observed_tracks, scene_positions, walking_points, wilson,
)

P, F, DT = 8, 12, 0.4


def loader_scene(tracks, ids, start_frame=0, recording="bot-360-050-050", valid=None):
    """Szene im Format des Jülich-Loaders: Vergangenheit absolut, Zukunft relativ zum Anker."""
    tracks = np.asarray(tracks, dtype=np.float32)
    valid = np.ones(tracks.shape[:2], dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    past = np.zeros((len(tracks), P, 6), dtype=np.float32)
    past[..., :2] = tracks[:, :P]
    return {
        "past_traj_original_scale": torch.tensor(past),
        "fut_traj_original_scale": torch.tensor(tracks[:, P:] - tracks[:, P - 1:P]),
        "past_valid_mask": torch.tensor(valid[:, :P]), "future_valid_mask": torch.tensor(valid[:, P:]),
        "context_mask": torch.tensor(valid[:, P - 1]), "agent_ids": torch.tensor(ids),
        "start_frame": torch.tensor(start_frame), "recording_name": recording,
    }


def meeting_windows(starts=(2, 3, 4)):
    """B (ID 3) läuft in -x bei y = 1,95, A (ID 7) in +x bei y = 1,65; Begegnung in Bild 15 bei x = 0.

    C (ID 9) steht bei (0, 3,4). Die Fenster beginnen in den Bildern ``starts``.
    """
    frames = np.arange(40)
    a = np.stack([-6 + 0.4 * frames, np.full(40, 1.65)], axis=1)
    b = np.stack([6 - 0.4 * frames, np.full(40, 1.95)], axis=1)
    c = np.tile([0.0, 3.4], (40, 1))
    return [loader_scene([b[s:s + P + F], a[s:s + P + F], c[s:s + P + F]], [3, 7, 9], start_frame=s) for s in starts]


def test_scene_positions_makes_future_absolute_and_needs_anchor():
    track = np.stack([np.linspace(0, 1.9, P + F), np.full(P + F, 1.0)], axis=1)
    valid = np.ones((2, P + F), dtype=bool)
    valid[1, P - 1] = False
    positions, mask, ids = scene_positions(loader_scene([track, track + 1], [5, 6], valid=valid))
    assert np.allclose(positions[0], track, atol=1e-6)
    assert mask[0].all() and not mask[1, P:].any()
    assert ids.tolist() == [5, 6]


def test_anchor_velocity_fit_is_exact_on_lines_and_calmer_with_noise():
    rng = np.random.default_rng(0)
    velocity = np.array([1.1, -0.2])
    line = np.arange(P)[:, None] * DT * velocity
    assert np.allclose(anchor_velocity(line[None], DT, "fit"), velocity)
    assert np.allclose(anchor_velocity(line[None], DT, "last"), velocity)
    noisy = line[None] + rng.normal(0, 0.05, size=(2000, P, 2))
    fit_error = np.linalg.norm(anchor_velocity(noisy, DT, "fit") - velocity, axis=1).std()
    last_error = np.linalg.norm(anchor_velocity(noisy, DT, "last") - velocity, axis=1).std()
    assert fit_error < last_error / 3


def test_observed_tracks_counts_overlapping_windows_once():
    tracks = observed_tracks(meeting_windows())
    assert sorted(tracks) == [("bot-360-050-050", 3), ("bot-360-050-050", 7), ("bot-360-050-050", 9)]
    assert sorted(tracks[("bot-360-050-050", 7)]) == list(range(2, 2 + P + 2))


@pytest.mark.parametrize("plus_y, minus_y, expected", [(1.2, 2.4, 1.0), (2.4, 1.2, 0.0)])
def test_lane_summary_detects_right_and_left_hand_lanes(plus_y, minus_y, expected):
    frames = range(15)
    tracks = {}
    for agent in range(4):
        tracks[("bot-360-050-050", agent)] = {f: np.array([-3 + 0.4 * f, plus_y + 0.01 * agent]) for f in frames}
        tracks[("bot-360-050-050", 10 + agent)] = {f: np.array([3 - 0.4 * f, minus_y - 0.01 * agent]) for f in frames}
    summary, offsets = lane_summary(walking_points(tracks, DT))
    item = summary["aufnahmen"]["bot-360-050-050"]
    assert item["korridormitte_y_m"] == pytest.approx(1.8, abs=0.02)
    assert item["breite_laut_name_m"] == pytest.approx(3.6)
    assert summary["personen_rechts"]["anteil"] == expected
    assert summary["personen_rechts"]["n"] == 8
    assert (np.sign(offsets[1]) == (1 if expected else -1)).all()


def test_find_encounters_keeps_one_window_per_pair_and_orders_a_by_direction():
    scenes = meeting_windows()
    found = find_encounters(scenes, DT, P, F)
    assert len(found) == 1
    assert found[0]["ttc_s"] == pytest.approx(2.0, abs=1e-4)
    assert found[0]["scene_index"] == 1 and found[0]["rows"] == (1, 0)


def test_describe_encounter_measures_offset_side_and_neighbours():
    scenes = meeting_windows()
    item = find_encounters(scenes, DT, P, F)[0]
    record = describe_encounter(scenes[item["scene_index"]], item["rows"], DT, P)
    assert (record["id_a"], record["id_b"]) == (7, 3)
    assert record["b_m"] == pytest.approx(0.3, abs=1e-4)
    assert record["seite"] == 1.0 and record["vorbei"]
    assert record["d_min_m"] == pytest.approx(0.3, abs=1e-4)
    assert record["t_c_s"] == pytest.approx(2.0, abs=1e-3)
    assert record["ausweichen_a_m"] == pytest.approx(0.0, abs=1e-4)
    assert record["tempo_a"] == pytest.approx(0.0, abs=1e-4)
    assert record["dritter_m"] == pytest.approx(1.45, abs=1e-3)


def test_describe_encounter_without_extras_keeps_the_core():
    scenes = meeting_windows()
    item = find_encounters(scenes, DT, P, F)[0]
    full = describe_encounter(scenes[item["scene_index"]], item["rows"], DT, P)
    core = describe_encounter(scenes[item["scene_index"]], item["rows"], DT, P, extras=False)
    assert core == {key: full[key] for key in core}
    assert {"b_m", "seite", "vorbei", "d_min_m", "ttc_s"} <= set(core) and "dritter_m" not in core


def record(b, side, d_min=0.6, passed=True, third=0.8, recording="r1"):
    return {"aufnahme": recording, "start_frame": 0, "id_a": 1, "id_b": 2, "ttc_s": 2.0, "b_m": b, "seite": side,
            "vorbei": passed, "d_min_m": d_min, "t_c_s": 2.0, "ausweichen_a_m": 0.1, "ausweichen_b_m": 0.1,
            "tempo_a": -0.1, "tempo_b": -0.1, "dritter_m": third}


def test_encounter_summary_counts_outcomes_like_the_worldbuilder():
    records = [record(0.05, 1.0), record(-0.05, -1.0), record(0.3, 1.0, third=2.0), record(-0.3, 1.0, d_min=0.1),
               record(0.05, 1.0, passed=False)]
    summary = encounter_summary(records, [0.2, 0.28], 0.28)
    assert summary["begegnungen"] == 5 and summary["frontal"] == 3
    assert summary["ausgang"]["alle"] == {"rechts": 0.4, "links": 0.2, "zusammenstoss": 0.2, "nicht_vorbei": 0.2}
    assert summary["rechts_vorbei"]["frontal"]["anteil"] == 0.5
    assert summary["rechts_vorbei"]["alle"]["n"] == 4
    assert summary["unterschreitung"][0] == {"schwelle_m": 0.2, "alle": 0.2, "frontal": 0.0}
    assert summary["isoliert"][0] == {"radius_m": 1.5, "begegnungen": 1}
    assert sum(item["n"] for item in summary["klassen"]) == 4


def test_fit_side_curve_recovers_preference_and_width():
    rng = np.random.default_rng(1)
    offset = rng.uniform(-0.6, 0.6, 20000)
    right = rng.random(20000) < 1 / (1 + np.exp(-(offset - 0.05) / 0.08))
    fit = fit_side_curve(offset, right)
    assert fit["b0_m"] == pytest.approx(0.05, abs=0.01)
    assert fit["w_m"] == pytest.approx(0.08, abs=0.01)
    assert fit_side_curve(offset, np.ones_like(right)) is None


def test_wilson_and_cluster_interval():
    low, high = wilson(50, 100)
    assert low == pytest.approx(0.404, abs=0.002) and high == pytest.approx(0.596, abs=0.002)
    assert wilson(0, 10)[0] == pytest.approx(0.0, abs=1e-12)
    rng = np.random.default_rng(2)
    assert cluster_interval([np.ones(5), np.ones(3)], rng) is None
    assert cluster_interval([np.ones(5), np.ones(3), np.ones(4)], rng) == [1.0, 1.0]
