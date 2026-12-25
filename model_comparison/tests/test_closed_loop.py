"""Geschlossener Kreis (Auftrag 4): Vorschieben, Kreis-Logik, und die Prüfungen T1–T8 der Bauanleitung.

Die Prüfungen mit Modellen laufen mit dem Student, der Agenten-Policy (Seed 42) und der konstanten
Geschwindigkeit; der Teacher wird zu Beginn jedes Laufs geprüft (``closed_loop_run --pruefen``).
"""
import pickle

import numpy as np
import pytest
import torch

import simple_social_step  # noqa: F401  richtet den Importpfad auf moflow_official ein
from data.dataloader_juelich import _validated_scenes
from model_comparison.closed_loop import (FRESH_SEED_STEP, SuitePredictor, advance_raw, fixed_seed, fresh_seed,
                                          replan_change, rollout, run_closed)
from simple_social_step.data import DataSettings

PAST, FUTURE = 8, 12


def small_raw():
    """Drei Personen: zwei mit voller Vergangenheit, eine mit nur drei Punkten; eine ohne volle Zukunft."""
    obs = np.zeros((3, PAST, 2), dtype=np.float32)
    obs[0, :, 0] = np.arange(PAST) * 0.5
    obs[1, :, 1] = -np.arange(PAST) * 0.4
    obs[2, -3:, 0] = 2.0 + np.arange(3) * 0.3
    valid = np.ones((3, PAST), dtype=bool)
    valid[2, :-3] = False
    obs[2, :-3] = np.nan
    future = np.cumsum(np.full((3, FUTURE, 2), 0.1, dtype=np.float32), axis=1) + obs[:, -1:]
    future_valid = np.ones((3, FUTURE), dtype=bool)
    future_valid[1, 6:] = False
    future[1, 6:] = np.nan
    return {"obs_traj": obs, "fut_traj": future, "past_valid_mask": valid, "future_valid_mask": future_valid,
            "context_mask": np.ones(3, dtype=bool), "prediction_mask": np.ones(3, dtype=bool),
            "target_mask": valid.all(1) & future_valid.all(1), "agent_ids": np.array([4, 7, 9]),
            "scene_id": 3, "start_frame": 100, "recording_name": "bot-300-065-065"}


def test_advance_raw_shifts_window_and_follows_the_loader_rules():
    raw = small_raw()
    before = {key: np.array(value, copy=True) if isinstance(value, np.ndarray) else value for key, value in raw.items()}
    executed = np.stack([raw["obs_traj"][:, -1] + step * np.array([0.1, 0.05]) for step in (1, 2)], axis=1)
    moved = advance_raw(raw, executed)
    assert np.array_equal(moved["obs_traj"][:, :-2], raw["obs_traj"][:, 2:], equal_nan=True)
    assert np.allclose(moved["obs_traj"][:, -2:], executed)
    assert moved["obs_traj"].dtype == raw["obs_traj"].dtype
    assert moved["past_valid_mask"][2].tolist() == [False] * 3 + [True] * 5  # lückenloses Ende, wächst nach vorn
    assert moved["target_mask"].tolist() == [True, True, False]  # volle Vergangenheit; Zukunft ist Platzhalter
    assert moved["future_valid_mask"].all() and np.isfinite(moved["fut_traj"]).all()
    step = moved["obs_traj"][:, -1] - moved["obs_traj"][:, -2]
    assert np.allclose(moved["fut_traj"][:, 0], moved["obs_traj"][:, -1] + step, atol=1e-6)
    assert moved["start_frame"] == 102 and moved["agent_ids"].tolist() == [4, 7, 9]
    for key, value in before.items():  # Eingabe bleibt unverändert
        assert np.array_equal(raw[key], value, equal_nan=True) if isinstance(value, np.ndarray) else raw[key] == value
    validated = _validated_scenes({"schema_version": 2, "scenes": [moved]}, PAST, FUTURE)
    assert len(validated) == 1
    for _ in range(5):  # nach weiteren Schritten hat auch Person 2 eine volle Vergangenheit
        moved = advance_raw(moved, moved["obs_traj"][:, -1:] + 0.1)
    assert moved["target_mask"].all() and moved["past_valid_mask"].all()
    _validated_scenes({"schema_version": 2, "scenes": [moved]}, PAST, FUTURE)


def test_advance_raw_rejects_bad_steps():
    raw = small_raw()
    with pytest.raises(ValueError):
        advance_raw(raw, np.zeros((3, 0, 2)))
    with pytest.raises(ValueError):
        advance_raw(raw, np.zeros((3, PAST + 1, 2)))
    with pytest.raises(ValueError):
        advance_raw(raw, np.zeros((2, 1, 2)))
    with pytest.raises(ValueError):
        advance_raw(raw, np.full((3, 1, 2), np.nan))


class Recorder:
    """Falsches Modell: K Zukünfte, die mit konstanter Geschwindigkeit plus Welt-Versatz vom Anker weggehen."""

    def __init__(self, samples=3):
        self.samples, self.seeds, self.anchors = samples, [], []

    def __call__(self, raw, seed):
        self.seeds.append(seed)
        obs = np.asarray(raw["obs_traj"], dtype=np.float64)
        anchor = obs[:, -1]
        self.anchors.append(anchor.copy())
        step = np.array([0.4, 0.0]) + 0.01 * np.arange(self.samples)[:, None, None] + 0.001 * len(self.seeds)
        ahead = np.arange(1, FUTURE + 1)[None, None, :, None]
        return anchor[None, :, None] + step[:, :, None, :] * ahead + np.zeros((self.samples, len(obs), FUTURE, 2))


def test_rollout_k12_is_open_and_k1_replans_eleven_times_per_world():
    raw = small_raw()
    model = Recorder()
    first = model(raw, 5)
    tracks, plans = rollout(raw, model, k=FUTURE, worlds=[0, 2], seed_of_round=fixed_seed(5), horizon=FUTURE,
                            first=first)
    assert np.array_equal(tracks, first[[0, 2]]) and len(model.seeds) == 1 and len(plans[0]) == 1
    tracks, plans = rollout(raw, model, k=1, worlds=[1], seed_of_round=fresh_seed(5), horizon=FUTURE, first=first)
    assert len(model.seeds) == 1 + 11 and len(plans[0]) == 12
    assert model.seeds[1:] == [5 + FRESH_SEED_STEP * r for r in range(1, 12)]
    assert np.allclose(tracks[0, :, 0], first[1, :, 0])  # erster Schritt wie offen
    assert np.allclose(model.anchors[2], tracks[0, :, 1])  # neu geplant ab dem gegangenen Punkt
    before = len(model.seeds)
    rollout(raw, model, k=4, worlds=[0, 1], seed_of_round=fixed_seed(9), horizon=FUTURE, first=first)
    assert len(model.seeds) - before == 2 * 2 and set(model.seeds[before:]) == {9}
    with pytest.raises(ValueError):
        rollout(raw, model, k=0, worlds=[0], seed_of_round=fixed_seed(1), horizon=FUTURE, first=first)
    with pytest.raises(ValueError):
        rollout(raw, model, k=1, worlds=[3], seed_of_round=fixed_seed(1), horizon=FUTURE, first=first)


def test_replan_change_compares_the_same_moment():
    old = np.zeros((2, FUTURE, 2))
    old[:, :, 0] = np.arange(1, FUTURE + 1)
    new = old.copy()
    new[0, :, 1] = 0.3  # Person 0: neuer Plan 30 cm daneben
    assert np.allclose(replan_change([old, new], 0), [0.3, 0.0])
    assert np.allclose(replan_change([old, new[:, ::-1]], 0)[1], FUTURE - 1.0)
    assert np.isnan(replan_change([old], 1)).all()


# Echte Daten ------------------------------------------------------------------------------------

def val_raw():
    settings = DataSettings()
    path = settings.path / "original" / settings.subset / f"{settings.subset}_val.pkl"
    if not path.exists():
        pytest.skip("val-Rohdaten fehlen")
    with open(path, "rb") as handle:
        return pickle.load(handle)["scenes"]


def test_jumps_match_measure_tracks():
    """Die Sprungmaße des Läufers rechnen genau wie ``behavior.measure_tracks`` (dort nicht weitergegeben)."""
    from model_comparison.closed_loop_run import jumps
    from moflow_objectives.behavior import measure_tracks

    rng = np.random.default_rng(0)
    persons, dt = 4, 0.4
    tracks = np.cumsum(rng.normal(0.0, 0.3, (3, persons, FUTURE + 1, 2)), axis=2)
    forward = rng.normal(size=(persons, 2))
    forward /= np.linalg.norm(forward, axis=-1, keepdims=True)
    normal = np.stack([-forward[:, 1], forward[:, 0]], axis=-1)
    normal[3] = np.nan  # ohne Laufrichtung
    values, _ = measure_tracks(tracks, tracks[0, :, 1:], forward, normal, np.ones(persons), np.zeros((0, 2), int),
                               np.full(FUTURE + 1, 0.1), 0.3, 0.1, dt)
    mine = jumps(tracks, normal, dt)
    for key in ("rest_cm", "a_seitlich_rms"):
        np.testing.assert_allclose(mine[key], values[key], rtol=1e-6, atol=0)  # dort float32
        assert np.isnan(mine[key][:, 3]).all() and np.isfinite(mine[key][:, :3]).all()


def test_advance_with_real_future_gives_the_real_next_scene():
    """T2 (C): Vorschieben mit dem ersten echten Zukunftspunkt ergibt die echte Folgeszene."""
    scenes, checked = val_raw(), 0
    for index in range(0, len(scenes) - 1, 9):
        now, then = scenes[index], scenes[index + 1]
        if now["recording_name"] != then["recording_name"]:
            continue
        moved = advance_raw(now, np.nan_to_num(np.asarray(now["fut_traj"])[:, :1]))
        ids_now, ids_then = np.asarray(now["agent_ids"]), np.asarray(then["agent_ids"])
        usable = np.asarray(now["future_valid_mask"], dtype=bool)[:, 0] & np.isin(ids_now, ids_then)
        for row in np.flatnonzero(usable):
            other = int(np.flatnonzero(ids_then == ids_now[row])[0])
            valid = np.asarray(then["past_valid_mask"], dtype=bool)[other]
            assert np.array_equal(np.asarray(moved["past_valid_mask"], dtype=bool)[row], valid)
            assert np.array_equal(moved["obs_traj"][row][valid], np.asarray(then["obs_traj"])[other][valid])
            checked += 1
    assert checked > 1000


# Mit Modellen -------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def suite():
    from model_comparison.run import checkpoint_path
    from model_comparison.thinning_run import CHECKPOINTS
    from model_comparison.worldbuilder.suite import ModelSuite

    try:
        student, agent = checkpoint_path(CHECKPOINTS["student"]), checkpoint_path(CHECKPOINTS["agent_s42"])
    except (FileNotFoundError, SystemExit, ValueError):
        pytest.skip("Checkpoints fehlen")
    torch.set_num_threads(1)
    return ModelSuite(DataSettings(), torch.device("cpu"), moflow_student=student, extra_agents={"s42": agent})


@pytest.fixture(scope="module")
def scene27():
    return val_raw()[27]  # 32 Personen, 8 davon mit kurzer Vergangenheit


def test_cv_and_policy_are_unchanged_by_the_frame(suite, scene27):
    """T3 (F) und T7 (A): Wer schon Schritt für Schritt rechnet, ergibt im Rahmen dieselbe Bahn."""
    for key in ("cvm", "agent_s42"):
        predict = SuitePredictor(suite, key)
        native = predict(scene27, 69)
        tracks, _ = rollout(scene27, predict, k=1, worlds=[0], seed_of_round=fixed_seed(69), horizon=FUTURE,
                            first=native)
        assert np.abs(tracks[0] - native[0]).max() < 1e-4, key
        assert predict.calls == 12  # Runde 0 aus ``first``, dann 11-mal neu geplant


def test_student_ignores_the_future_and_k12_is_open(suite, scene27):
    """T4 (D) und T5 (B) mit dem Student."""
    predict = SuitePredictor(suite, "moflow_student")
    reference = predict(scene27, 69)
    garbage = dict(scene27)
    garbage["fut_traj"] = np.random.default_rng(0).normal(0, 5, np.asarray(scene27["fut_traj"]).shape)
    garbage["future_valid_mask"] = np.ones(np.asarray(scene27["future_valid_mask"]).shape, dtype=bool)
    garbage["target_mask"] = np.asarray(scene27["past_valid_mask"], dtype=bool).all(1)
    assert int(garbage["target_mask"].sum()) > int(np.asarray(scene27["target_mask"]).sum())
    assert np.array_equal(predict(garbage, 69), reference)
    tracks, _ = rollout(scene27, predict, k=FUTURE, worlds=[0, 7], seed_of_round=fixed_seed(69), horizon=FUTURE)
    assert np.array_equal(tracks, reference[[0, 7]])


def test_fixed_noise_repeats_and_fresh_noise_differs(suite, scene27):
    """T6 (E): festes Rauschen gibt in jeder Runde dasselbe Band, frisches ein anderes."""
    predict = SuitePredictor(suite, "moflow_student", record=True)
    first = predict(scene27, 69)
    tape0 = predict.last_tape
    moved = advance_raw(scene27, first[0][:, :1])
    predict(moved, fixed_seed(69)(1))
    assert len(tape0) == len(predict.last_tape) >= 1
    assert all(torch.equal(a, b) for a, b in zip(tape0, predict.last_tape))
    predict(moved, fresh_seed(69)(1))
    assert not torch.equal(tape0[0], predict.last_tape[0])


def test_worldbuilder_k12_matches_run_and_alone_keeps_its_noise(suite):
    """T8: ``run_closed`` mit k = 12 ist ``ModelSuite.run``; Alleinläufe bekommen das Band der gemeinsamen Szene."""
    from model_comparison.worldbuilder.scene import PRESETS

    scene = PRESETS["frontal"].make(suite.context)
    sigma, key = suite.context.track_noise_sigma, "moflow_student"
    both, anchors, _ = suite.run(scene, [key], seed=0, repetitions=3, noise_sigma=sigma)
    closed, closed_anchors, tapes = run_closed(suite, scene, key, seed=0, repetitions=3, noise_sigma=sigma, k=FUTURE,
                                               record=True)
    assert np.array_equal(closed_anchors, anchors)
    for repetition in range(3):
        assert np.array_equal(closed[repetition], both[key][repetition, repetition % 20])
    alone, _, _ = suite.run(scene, [key], seed=0, repetitions=3, noise_sigma=sigma, keep=[0])
    closed_alone, _, _ = run_closed(suite, scene, key, seed=0, repetitions=3, noise_sigma=sigma, keep=[0], k=FUTURE,
                                    tapes=tapes)
    for repetition in range(3):  # Student: ein Rauschen je Szene, also gleich dem gewöhnlichen Alleinlauf
        assert np.array_equal(closed_alone[repetition], alone[key][repetition, repetition % 20])
    walked, _, _ = run_closed(suite, scene, key, seed=0, repetitions=1, noise_sigma=sigma, k=1)
    assert walked.shape == (1, 2, FUTURE, 2) and np.allclose(walked[0, :, 0], both[key][0, 0, :, 0])
