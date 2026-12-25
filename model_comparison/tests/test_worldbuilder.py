"""Weltbaukasten: Vorlagen, Begegnungsgrößen und Schnittstelle ohne trainierte Modelle."""
import http.client
import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import simple_social_step  # noqa: F401  Importpfad für den Jülich-Loader
from data.dataloader_juelich import _validated_scenes
from model_comparison.worldbuilder.metrics import (
    closest_approach, coordination, evaluate, repetition_spread, screen_crossing, summarize,
)
from model_comparison.worldbuilder.scene import (
    PRESETS, WALL_MARGIN_M, Person, Scene, WorldContext, raw_scene, scene_from_dict, scene_to_dict,
    scene_warnings, wall_positions,
)
from model_comparison.worldbuilder.reference import EncounterReference, scene_encounter
from model_comparison.worldbuilder.server import WorldbuilderApp, make_server, parse_extra_teachers, parse_guidance
from model_comparison.worldbuilder.suite import (
    checkpoint_training_summary, checkpoint_warnings, extra_teacher_key, guided_key, track_noise_sigma,
)

CONTEXT = WorldContext(
    subset="test", label="Testkorridor", dt=0.4, past_frames=8, future_frames=12,
    bounds=(-7.0, 7.2, -0.5, 4.1), walls=(-7.0, 7.2, 0.0, 3.6), speed_median=0.8, speed_p25=0.5,
    speed_p95=1.5, nn_p1=0.28, nn_p5=0.34, nn_median=0.57, share_standing=0.001, track_noise_sigma=0.05,
)


def test_frontal_preset_is_point_symmetric_around_meeting_point():
    scene = PRESETS["frontal"].make(CONTEXT)
    first, second = scene.persons
    center = np.array(CONTEXT.center)
    assert np.allclose([first.x + second.x, first.y + second.y], 2 * center)
    assert np.allclose([first.vx, first.vy], [-second.vx, -second.vy])
    assert first.speed == pytest.approx(round(CONTEXT.speed_median, 2))
    assert (scene.target, scene.partner) == (0, 1)
    shifted = PRESETS["frontal"].make(CONTEXT, {"b": 0.4})
    assert shifted.persons[1].y - shifted.persons[0].y == pytest.approx(0.4)


def test_preset_values_are_range_checked():
    with pytest.raises(ValueError, match="außerhalb"):
        PRESETS["frontal"].make(CONTEXT, {"v": 9.0})
    with pytest.raises(ValueError, match="schneller"):
        PRESETS["ueberholen"].make(CONTEXT, {"v": 0.5, "v_c": 0.8})


def test_raw_scene_passes_loader_validation_and_ends_at_anchor():
    scene = PRESETS["stehend"].make(CONTEXT)
    raw = raw_scene(scene, 8, 12, 0.4)
    validated = _validated_scenes({"schema_version": 2, "scenes": [raw]}, 8, 12)
    assert len(validated) == 1
    assert np.allclose(raw["obs_traj"][:, -1], [[p.x, p.y] for p in scene.persons])
    assert np.allclose(raw["obs_traj"][1], raw["obs_traj"][1, -1])  # die stehende Person bewegt sich nicht
    alone = raw_scene(scene, 8, 12, 0.4, keep=[0], past_noise=np.zeros((2, 8, 2)))
    assert alone["obs_traj"].shape == (1, 8, 2) and alone["agent_ids"].tolist() == [0]
    with pytest.raises(ValueError, match="past_noise"):
        raw_scene(scene, 8, 12, 0.4, past_noise=np.zeros((1, 8, 2)))


def test_scene_round_trip_and_validation():
    scene = PRESETS["wand"].make(CONTEXT)
    assert scene_from_dict(json.loads(json.dumps(scene_to_dict(scene)))) == scene
    with pytest.raises(ValueError, match="andere Person"):
        Scene(persons=(Person("A", 0, 1, 1, 0), Person("B", 1, 1)), target=0, partner=0)
    with pytest.raises(ValueError, match="nicht plausibel"):
        Scene(persons=(Person("A", 0, 1, 9, 0),))


def test_wall_gaps_have_requested_width_and_wall_is_symmetric():
    positions = np.array(wall_positions(0.0, 3.6, (2.7, 0.9), 1.0, 0.57))
    # 0,2 m zwischen Wandabstand und Lückenkante: nur eine Person an der Kante, kein Paar im Abstand 0,2 m.
    assert positions[0] == pytest.approx(0.4) and positions[-1] == pytest.approx(3.2)
    assert np.diff(positions).min() >= 0.57 / 2
    assert np.allclose(np.sort(3.6 - positions), positions)
    gaps = np.diff(positions)
    assert np.isclose(gaps, 1.0).sum() == 2
    assert (gaps[~np.isclose(gaps, 1.0)] <= 0.57 + 1e-9).all()
    for center in (0.9, 2.7):  # keine Person steht in einer Lücke
        assert not ((positions > center - 0.5 + 1e-9) & (positions < center + 0.5 - 1e-9)).any()
    middle = np.array(wall_positions(0.0, 3.6, (1.8,), 0.8, 0.5))
    assert np.isclose(np.diff(middle), 0.8).sum() == 1
    assert middle[0] == pytest.approx(WALL_MARGIN_M) and middle[-1] == pytest.approx(3.6 - WALL_MARGIN_M)


def test_wall_preset_partner_is_post_next_to_walker_line():
    scene = PRESETS["wand"].make(CONTEXT, {"gaps": "beide"})
    walker, partner = scene.persons[0], scene.persons[scene.partner]
    posts = [person.y for person in scene.persons[1:]]
    assert partner.standing and abs(partner.y - walker.y) == pytest.approx(min(abs(y - walker.y) for y in posts))
    assert PRESETS["wand"].make(CONTEXT, {"gaps": "mitte"}).partner is None


def frontal_tracks(dodge_target, dodge_partner, steps=12):
    """A läuft +x, B läuft -x auf derselben Linie; seitliches Ausweichen als Rampe [m]."""
    time = np.arange(steps + 1) * 0.4
    ramp = np.minimum(time / 2.0, 1.0)
    first = np.stack([-2.4 + 1.0 * time, 1.8 + dodge_target * ramp], axis=-1)
    second = np.stack([2.4 - 1.0 * time, 1.8 + dodge_partner * ramp], axis=-1)
    return np.stack([first, second])[None]


def frontal_scene():
    return Scene(persons=(Person("A", -2.4, 1.8, 1.0, 0.0), Person("B", 2.4, 1.8, -1.0, 0.0)), target=0, partner=1)


def test_side_and_coordination_on_handmade_encounters():
    scene = frontal_scene()
    # A weicht nach rechts (-y) aus, B aus seiner Sicht auch nach rechts (+y): Rechtsverkehr.
    tracks = frontal_tracks(-0.3, 0.3)
    result = evaluate(tracks[:, :, 1:], tracks[:, :, 0], scene, 0.4, screen_distance=2.4)
    assert result["side"][0] == 1 and result["passed"][0]
    assert result["coordination"][0] == 0
    assert result["d_min"][0] == pytest.approx(0.6, abs=1e-6)
    assert result["t_c"][0] == pytest.approx(2.4)
    assert result["screen_lateral"][0] == pytest.approx(-0.3)
    mirrored = frontal_tracks(0.3, -0.3)
    result = evaluate(mirrored[:, :, 1:], mirrored[:, :, 0], scene, 0.4, screen_distance=2.4)
    assert result["side"][0] == -1 and result["coordination"][0] == 1
    straight = frontal_tracks(0.0, 0.0)
    result = evaluate(straight[:, :, 1:], straight[:, :, 0], scene, 0.4, screen_distance=2.4)
    assert result["side"][0] == 0 and result["coordination"][0] == 4 and result["d_min"][0] == pytest.approx(0)
    stopped = frontal_tracks(-0.3, 0.3)
    stopped[0, 0, 4:] = stopped[0, 0, 4]  # A bleibt nach 1,6 s stehen, B dreht vor A ab
    stopped[0, 1, 4:, 0] = stopped[0, 1, 4, 0]
    result = evaluate(stopped[:, :, 1:], stopped[:, :, 0], scene, 0.4, screen_distance=2.4)
    assert not result["passed"][0] and np.isnan(result["screen_lateral"][0])


def test_collision_counts_with_anyone_not_only_the_partner():
    scene = Scene(persons=(Person("A", -2.0, 1.8, 1.0, 0.0), Person("W1", 0.0, 1.8), Person("W2", 0.0, 1.4)),
                  target=0, partner=1)
    time = np.arange(13) * 0.4
    walker = np.stack([-2.0 + time, 1.8 - 0.2 * np.minimum(time / 2.0, 1.0)], axis=-1)  # zwischen W1 und W2
    tracks = np.stack([walker, np.tile([0.0, 1.8], (13, 1)), np.tile([0.0, 1.4], (13, 1))])[None]
    result = evaluate(tracks[:, :, 1:], tracks[:, :, 0], scene, 0.4, screen_distance=2.5)
    # Kontinuierlich gemessen liegt der kleinste Abstand knapp unter 0,2 m (kurz vor x = 0 noch im Seitschritt).
    assert result["d_min"][0] == pytest.approx(0.2, abs=0.005)
    assert result["d_min_any"][0] == pytest.approx(0.2, abs=0.005)
    summary = summarize(result, 1, 1, [0.28], threshold=0.28)
    assert summary["ausgang"]["zusammenstoss"]["anzahl"] == 1


def test_coordination_classes():
    target = np.array([-0.2, 0.2, 0.0, -0.2, 0.01])
    partner = np.array([-0.2, 0.2, 0.3, 0.2, -0.02])
    assert coordination(target, partner, 0.05).tolist() == [0, 1, 2, 3, 4]


def test_closest_approach_matches_dense_sampling():
    rng = np.random.default_rng(3)
    first, second = rng.normal(size=(2, 6, 9, 2))
    distance, position = closest_approach(first, second)
    fine = np.linspace(0, 8, 8 * 2000 + 1)
    for row in range(6):
        dense = np.stack([np.interp(fine, np.arange(9), (second - first)[row, :, axis]) for axis in range(2)], axis=-1)
        norms = np.linalg.norm(dense, axis=-1)
        assert distance[row] == pytest.approx(norms.min(), abs=1e-5)
        assert position[row] == pytest.approx(fine[norms.argmin()], abs=1e-3)


def test_screen_crossing_interpolates_and_marks_unreached():
    along = np.array([[0.0, 0.5, 1.0, 1.5], [0.0, 0.2, 0.4, 0.6]])
    side = np.array([[0.0, 0.1, 0.3, 0.3], [0.0, 0.0, 0.0, 0.0]])
    crossing = screen_crossing(along, side, 0.75)
    assert crossing[0] == pytest.approx(0.2) and np.isnan(crossing[1])


def test_summary_counts_and_dispersion():
    side = np.array([1, 1, -1, -1] * 3, dtype=float)  # jede Wiederholung genau halb rechts
    summary = summarize({"side": side}, repetitions=3, samples=4, thresholds=[0.3])
    assert summary["seite"]["rechts"]["anteil"] == pytest.approx(0.5) and summary["seite"]["mitte"]["anteil"] == 0
    assert "ausgang" not in summary
    assert summary["streuungsindex"] == pytest.approx(0.0)
    assert summary["index0"] == {"rechts": 3, "von": 3, "bereich_bei_50_50": [0, 3]}
    blocks = np.repeat([1.0, -1.0, 1.0, -1.0], 4)  # ganze Wiederholungen entscheiden gemeinsam
    assert summarize({"side": blocks}, 4, 4, [0.3])["streuungsindex"] > 1


def test_outcome_counts_near_misses_as_collisions_and_unpassed_separately():
    evaluation = {"side": np.array([1.0, 1.0, -1.0, 0.0, -1.0]), "d_min": np.array([0.5, 0.1, 0.4, 0.0, 0.6]),
                  "d_min_any": np.array([0.5, 0.1, 0.2, 0.0, 0.6]),
                  "passed": np.array([True, True, True, True, False])}
    summary = summarize(evaluation, repetitions=1, samples=5, thresholds=[0.28], threshold=0.28)
    assert summary["seite"]["rechts"]["anteil"] == pytest.approx(0.4)
    shares = summary["ausgang"]
    # Zukunft 3 hält 0,4 m zum Gegenüber, kommt aber einer anderen Person auf 0,2 m nahe.
    assert [shares[name]["anzahl"] for name in ("rechts", "links", "zusammenstoss", "nicht_vorbei")] == [1, 0, 3, 1]
    assert summary["kollision"]["0.28"]["anzahl"] == 3


def test_repetition_spread_separates_seed_jitter_from_mode_spread():
    modes = np.array([[0.0, 1.0], [0.0, -1.0], [1.0, 0.0], [-1.0, 0.0]])
    same = repetition_spread(np.broadcast_to(modes, (5, 4, 2)))
    assert same["zwischen_wiederholungen"] == pytest.approx(0.0)
    assert same["zwischen_zukuenften"] == pytest.approx(1.0)
    assert repetition_spread(modes[None])["zwischen_wiederholungen"] is None


def test_scene_warnings_flag_unusual_inputs():
    scene = Scene(persons=(Person("A", 0.0, 1.8, 1.9, 0.0), Person("C", 0.1, 1.8)), target=0, partner=1)
    text = " ".join(scene_warnings(scene, CONTEXT))
    assert "schneller als 95 %" in text and "selten" in text and "näher als" in text


def test_extra_teacher_names_become_separate_model_keys():
    assert extra_teacher_key("V3") == "moflow_teacher_v3"
    assert extra_teacher_key("F1_lang") == "moflow_teacher_f1_lang"
    for bad in ("", "V 3", "V-3", "../x", "Vä"):
        with pytest.raises(ValueError):
            extra_teacher_key(bad)


def test_parse_extra_teachers_keeps_order_and_rejects_bad_input():
    extras = parse_extra_teachers(["V1=a/*.pt", " V3 = b.pt ", "V2=c=d.pt"])
    assert list(extras.items()) == [("V1", "a/*.pt"), ("V3", "b.pt"), ("V2", "c=d.pt")]
    assert parse_extra_teachers([]) == {}
    for bad in (["V1"], ["V1="], ["=a.pt"], ["V1=a.pt", "v1=b.pt"]):
        with pytest.raises(ValueError):
            parse_extra_teachers(bad)


def test_parse_guidance_names_teacher_and_mode():
    from moflow_objectives.guidance import MODES

    assert parse_guidance(["ende", "V3=ende", "zwischen"]) == [(None, "ende"), ("V3", "ende"), (None, "zwischen")]
    for mode in MODES:  # dieselben Arten wie im Guidance-Modul
        assert parse_guidance([mode]) == [(None, mode)]
    assert guided_key(extra_teacher_key("V3"), "ende") == "moflow_teacher_v3_g_ende"
    for bad in (["stark"], ["=ende"], ["V 3=ende"], ["ende", "ende"], ["V3=ende", "v3=ende"]):
        with pytest.raises(ValueError):
            parse_guidance(bad)


def test_track_noise_sigma_recovers_known_noise():
    rng = np.random.default_rng(0)
    scenes = []
    for _ in range(200):
        time = np.arange(8) * 0.4
        straight = np.stack([np.stack([0.9 * time, np.full(8, 1.0)], -1), np.stack([-0.8 * time, np.full(8, 2.0)], -1)])
        noisy = straight + rng.normal(0.0, 0.04, size=straight.shape)
        scenes.append({"past_traj_original_scale": torch.as_tensor(np.concatenate([noisy, noisy], -1)),
                       "past_valid_mask": torch.ones(2, 8, dtype=torch.bool),
                       "context_mask": torch.ones(2, dtype=torch.bool)})
    assert track_noise_sigma(scenes, 0.4) == pytest.approx(0.04, rel=0.1)


def test_checkpoint_warnings_name_unfinished_runs(tmp_path):
    assert checkpoint_warnings(tmp_path / "pilot_run" / "checkpoint_best.pt", None)
    assert "untrainiert" in checkpoint_warnings(tmp_path / "full.pt", {"update": 0, "planned_updates": 10})[0]
    assert checkpoint_warnings(tmp_path / "full.pt", {"update": 10, "planned_updates": 10}) == []


@pytest.fixture
def completed_best_checkpoint(tmp_path):
    path = tmp_path / 'checkpoint_best.pt'
    payload = {'update': 15985, 'planned_updates': 69500,
               'settings': {'data': {'subset': 'bi2009'}},
               'source_hashes': {'model.py': 'source'}, 'data_hashes': {'train': 'train-data'}}
    manifest = {**payload, 'updates_done': 69500, 'best_update': 15985,
                'stop_reason': 'planned training completed'}
    path.with_name('run_manifest.json').write_text(json.dumps(manifest))
    return path, payload, manifest


def test_completed_run_can_select_an_earlier_best_checkpoint(completed_best_checkpoint):
    path, payload, _ = completed_best_checkpoint
    assert checkpoint_warnings(path, payload) == []
    summary = checkpoint_training_summary(path, payload)
    assert 'abgeschlossen: 69.500/69.500' in summary
    assert 'Validierungscheckpoint: Update 15.985' in summary


@pytest.mark.parametrize(('key', 'value'), [
    ('updates_done', 20000), ('planned_updates', 100000), ('best_update', 20000),
    ('stop_reason', 'invocation time limit (resumable)'),
    ('data_hashes', {'train': 'other-data'}), ('source_hashes', {'model.py': 'other-source'}),
    ('settings', {'data': {'subset': 'cross90'}}),
])
def test_unrelated_or_incomplete_receipt_keeps_warning(completed_best_checkpoint, key, value):
    path, payload, manifest = completed_best_checkpoint
    manifest[key] = value
    path.with_name('run_manifest.json').write_text(json.dumps(manifest))
    assert 'Zwischenstand' in checkpoint_warnings(path, payload)[0]
    assert checkpoint_training_summary(path, payload) is None


def test_corrupt_receipt_keeps_partial_checkpoint_warning(completed_best_checkpoint):
    path, payload, _ = completed_best_checkpoint
    path.with_name('run_manifest.json').write_text('{')
    assert 'Zwischenstand' in checkpoint_warnings(path, payload)[0]


class FakeSuite:
    """Konstante Geschwindigkeit; Zukunft k der Zielperson weicht abwechselnd nach links/rechts aus."""

    context = CONTEXT

    def __init__(self):
        self.models = {"fake": SimpleNamespace(label="Fake", samples=4, deterministic=False)}
        self.calls = []

    def describe(self):
        return [{"key": "fake", "label": "Fake", "samples": 4, "deterministic": False, "info": {}, "warnings": []}]

    def run(self, scene, keys, *, seed, repetitions, noise_sigma=0.0, keep=None):
        self.calls.append({"keep": keep, "seed": seed, "noise_sigma": noise_sigma})
        indices = list(range(len(scene.persons))) if keep is None else sorted(set(keep))
        anchors = np.array([[scene.persons[index].x, scene.persons[index].y] for index in indices])
        velocity = np.array([[scene.persons[index].vx, scene.persons[index].vy] for index in indices])
        time = np.arange(1, 13) * 0.4
        base = anchors[:, None] + time[None, :, None] * velocity[:, None]
        futures = np.broadcast_to(base, (repetitions, 4, len(indices), 12, 2)).copy()
        if scene.target in indices:
            row = indices.index(scene.target)
            sign = np.array([1.0, -1.0, 1.0, -1.0])
            futures[:, :, row, :, 1] += sign[None, :, None] * 0.4 * np.minimum(time / 2.0, 1.0)
        return ({key: futures for key in keys}, np.broadcast_to(anchors, (repetitions, len(indices), 2)).copy(),
                {key: 0.01 for key in keys})


def test_app_predict_summarizes_and_runs_null_measurement():
    suite = FakeSuite()
    app = WorldbuilderApp(suite)
    scene = app.preset({"name": "frontal", "values": {}})["scene"]
    response = app.predict({"scene": scene, "models": ["fake"], "seed": 7, "repetitions": 3,
                            "null_measurement": True, "display_repetitions": 2})
    json.dumps(response, allow_nan=False)
    result = response["results"][0]
    summary = result["summary"]
    assert summary["ausgang"]["rechts"]["anteil"] == pytest.approx(0.5)
    assert summary["ausgang"]["links"]["anteil"] == pytest.approx(0.5)
    assert summary["ausgang"]["zusammenstoss"]["anteil"] == 0  # 0,4 m Abstand liegt über der Schwelle
    assert summary["index0"]["rechts"] == 0  # Zukunft 0 weicht nach links aus, A geht links vorbei
    assert summary["streuung"]["zwischen_wiederholungen"] == pytest.approx(0.0)
    assert np.asarray(result["display"]["futures"]).shape == (2, 4, 2, 12, 2)
    assert len(result["per_future"]["side"]) == 12 and set(result["per_future"]["outcome"]) == {1, -1}
    assert "null" in result and np.asarray(result["null"]["display"]["futures"]).shape == (2, 4, 1, 12, 2)
    assert [call["keep"] for call in suite.calls] == [None, [0]]
    assert response["threshold_key"] in summary["kollision"]
    standing = app.preset({"name": "stehend"})["scene"]
    moved = app.predict({"scene": standing, "models": ["fake"], "repetitions": 1})["results"][0]["summary"]
    assert moved["stehende_bewegung"]["median"] == pytest.approx(0.0)  # die Ersatz-Zukunft lässt C stehen


def test_app_predict_adds_findings_only_with_a_baseline():
    from model_comparison.worldbuilder.findings import RealBaseline

    suite = FakeSuite()
    scene = WorldbuilderApp(suite).preset({"name": "frontal", "values": {}})["scene"]
    assert WorldbuilderApp(suite).predict({"scene": scene, "models": ["fake"], "repetitions": 2})["results"][0][
        "befunde"] == []  # ohne Maßstab aus echten Bahnen keine Befunde
    suite.baseline = RealBaseline(persons=10, wall_y=(0.0, 3.6), wall_span=(-4.0, 4.0), wall_clearance_m=0.13,
                                  accel_median=0.6, accel_limit=1.5, reversal_rate=0.0, stop_rate=0.0, walkers=10,
                                  standing=0, start_rate=None)
    app = WorldbuilderApp(suite)
    assert app.config()["baseline"]["wall_span"] == [-4.0, 4.0]
    response = app.predict({"scene": scene, "models": ["fake"], "repetitions": 2})
    rows = {row["id"]: row for row in response["results"][0]["befunde"]}
    assert {"wand", "umkehr", "stehen", "ruckeln"} <= set(rows)
    assert rows["umkehr"]["anteil"] == 0 and rows["wand"]["status"] == "ok"
    assert "loslaufen" not in rows  # keine Stehenden in der Frontalszene
    json.dumps(response, allow_nan=False)


def real_encounters(offsets, sides, passed=None, d_min=None):
    """Echte Begegnungen von Hand, reihum aus drei Aufnahmen, alle mit TTC 2 s."""
    count = len(offsets)
    return EncounterReference(
        "Test, Trainingssplit", np.asarray(offsets, dtype=float), np.asarray(sides, dtype=float),
        np.ones(count, dtype=bool) if passed is None else np.asarray(passed, dtype=bool),
        np.full(count, 0.5) if d_min is None else np.asarray(d_min, dtype=float), np.full(count, 2.0),
        np.array([f"r{index % 3}" for index in range(count)]))


def test_reference_counts_real_encounters_with_similar_offset():
    scene = PRESETS["frontal"].make(CONTEXT, {"b": 0.3})
    assert scene_encounter(scene, 4.8) == pytest.approx({"b_m": 0.3, "ttc_s": 2.0})
    real = real_encounters([0.28, 0.30, 0.33, 0.31, 0.0, -0.3], [1, 1, -1, 1, -1, -1],
                           passed=[True, True, True, False, True, True], d_min=[0.5, 0.2, 0.5, 0.5, 0.5, 0.5])
    result = real.compare(scene, 0.28, 4.8)
    assert result["anwendbar"] and result["begegnungen"] == 4 and result["aufnahmen"] == 3
    shares = {name: entry["anteil"] for name, entry in result["ausgang"].items() if name != "schwelle"}
    assert shares == {"rechts": 0.25, "links": 0.25, "zusammenstoss": 0.25, "nicht_vorbei": 0.25}
    assert result["seite"]["rechts"]["anteil"] == 0.75  # Seite allein: auch der Zusammenstoß hat eine Seite
    assert result["kleinster_abstand"]["min"] == pytest.approx(0.2)
    assert len(result["ausgang"]["rechts"]["intervall"]) == 2 and result["hinweise"] == []
    late = real.compare(PRESETS["frontal"].make(CONTEXT, {"b": 0.3, "t_star": 4.0}), 0.28, 4.8)
    assert "4.0 s" in late["hinweise"][0]
    assert real.compare(PRESETS["frontal"].make(CONTEXT, {"b": -0.15}), 0.28, 4.8)["anwendbar"] is False


@pytest.mark.parametrize("persons, partner, reason", [
    ((Person("A", 0, 0, 1, 0),), None, "kein Gegenüber"),
    ((Person("A", 0, 0, 1, 0), Person("C", 2, 0)), 1, "C steht"),
    ((Person("A", 0, 0, 1, 0), Person("B", 2, 0, 1.2, 0)), 1, "von vorn"),
    ((Person("A", 2, 0, 1, 0), Person("B", -2, 0, -1, 0)), 1, "auseinander"),
    ((Person("A", 0, 0, 1, 0), Person("B", 10, 0, -1, 0)), 1, "Vorhersagehorizont"),
    ((Person("A", 0, 0, 1, 0), Person("B", 3, 0.9, -1, 0)), 1, "0.90 m"),
])
def test_reference_names_the_reason_when_there_is_no_comparison(persons, partner, reason):
    result = real_encounters([0.0], [1]).compare(Scene(persons=persons, target=0, partner=partner), 0.28, 4.8)
    assert result["anwendbar"] is False and reason in result["grund"]


def test_app_predict_adds_reference_only_when_the_suite_has_one():
    suite = FakeSuite()
    suite.reference = real_encounters([0.0, 0.02, -0.01, 0.4], [1, -1, 1, 1])
    app = WorldbuilderApp(suite)
    scene = app.preset({"name": "frontal", "values": {}})["scene"]
    response = app.predict({"scene": scene, "models": ["fake"], "repetitions": 2})
    json.dumps(response, allow_nan=False)
    assert response["reference"]["anwendbar"] and response["reference"]["begegnungen"] == 3
    assert response["reference"]["ausgang"]["schwelle"] == response["settings"]["threshold"]
    assert WorldbuilderApp(FakeSuite()).predict({"scene": scene, "models": ["fake"]})["reference"] is None


def test_app_rejects_invalid_requests():
    app = WorldbuilderApp(FakeSuite())
    scene = app.preset({"name": "frontal"})["scene"]
    for body, message in (
        ({"scene": scene, "models": ["unbekannt"]}, "Unbekannte"),
        ({"scene": scene, "models": []}, "Mindestens ein Modell"),
        ({"scene": scene, "models": ["fake"], "repetitions": 0}, "Wiederholungen"),
        ({"scene": scene, "models": ["fake"], "noise_sigma": -1}, "Eingangsrauschen"),
        ({"scene": {"persons": []}, "models": ["fake"]}, "1 bis"),
    ):
        with pytest.raises(ValueError, match=message):
            app.predict(body)
    with pytest.raises(ValueError, match="Vorlage"):
        app.preset({"name": "gibt-es-nicht"})


def test_http_server_serves_api_static_and_refuses_foreign_hosts():
    server = make_server(WorldbuilderApp(FakeSuite()), 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=30)

    def request(method, path, body=None, headers=None):
        connection.request(method, path, body=None if body is None else json.dumps(body), headers=headers or {})
        response = connection.getresponse()
        return response.status, response.read()

    try:
        status, payload = request("GET", "/api/config")
        config = json.loads(payload)
        assert status == 200 and {preset["name"] for preset in config["presets"]} >= {"frontal", "wand"}
        status, payload = request("GET", "/")
        assert status == 200 and b"Weltbaukasten" in payload
        assert request("GET", "/static/app.js")[0] == 200
        assert request("GET", "/static/../server.py")[0] == 404
        assert request("GET", "/api/config", headers={"Host": "evil.example"})[0] == 403
        scene = PRESETS["frontal"].make(CONTEXT)
        status, payload = request("POST", "/api/predict", {"scene": scene_to_dict(scene), "models": ["fake"],
                                                          "repetitions": 2}, {"Content-Type": "application/json"})
        assert status == 200 and json.loads(payload)["results"][0]["key"] == "fake"
        status, payload = request("POST", "/api/predict", {"scene": scene_to_dict(scene), "models": ["x"]},
                                  {"Content-Type": "application/json"})
        assert status == 400 and "Unbekannte" in json.loads(payload)["error"]
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
