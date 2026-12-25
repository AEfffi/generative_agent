"""Befunde: Maßstäbe aus echten Bahnen und Fehlerbilder einer Vorhersage, an handgebauten Fällen."""
import numpy as np
import pytest
import torch

import simple_social_step  # noqa: F401  Importpfad für den Jülich-Loader
from model_comparison.worldbuilder.findings import (
    JERK_QUANTILE, RealBaseline, acceleration_rms, assess, encounter_findings, measure_baseline,
    measure_wall_span, person_flags, status_for,
)
from model_comparison.worldbuilder.scene import Person, Scene

DT = 0.4
WALLS = (-7.0, 7.2, 0.0, 3.6)
BASELINE = RealBaseline(
    persons=1000, wall_y=(0.0, 3.6), wall_span=(-4.0, 4.0), wall_clearance_m=0.13, accel_median=0.65,
    accel_limit=1.5, reversal_rate=0.0001, stop_rate=0.0001, walkers=990, standing=10, start_rate=0.1,
)


def straight(x0=-2.0, y0=1.8, vx=1.0, steps=12, vy=0.0):
    """Gerade Bahn ab dem Anker [steps+1, 2]; der Anker ist der erste Punkt."""
    time = np.arange(steps + 1)[:, None] * DT
    return np.array([x0, y0]) + time * np.array([vx, vy])


def prediction(*tracks):
    """``tracks`` je Person [steps+1, 2] -> (futures [1,A,steps,2], anchors [1,A,2])."""
    stack = np.stack(tracks)
    return stack[None, :, 1:], stack[None, :, 0]


def one_walker():
    return Scene(persons=(Person("A", -2.0, 1.8, 1.0, 0.0),), target=0, partner=None, screen_distance=None)


def synthetic_scenes(people=1500, seed=0):
    """Gehende in x-Richtung; innerhalb |x| < 5 immer zwischen den Wänden, weiter außen beliebig (offene Enden)."""
    rng = np.random.default_rng(seed)
    scenes = []
    for _ in range(people // 5):
        x0 = rng.uniform(-9, 5, 5)
        y0 = rng.uniform(0.3, 3.3, 5)
        points = x0[:, None] + 1.0 * DT * np.arange(20)[None]
        wander = np.where(np.abs(points) > 5.0, rng.uniform(-1.0, 1.0, points.shape), 0.0)
        track = np.stack([points, np.clip(y0[:, None] + wander, -1.2, 4.8)], axis=-1)
        past, future = track[:, :8], track[:, 8:]
        scenes.append({
            "past_traj_original_scale": torch.tensor(np.concatenate([past, np.zeros((5, 8, 4))], axis=-1)),
            "fut_traj_original_scale": torch.tensor(future - past[:, -1:, :]),
            "context_mask": torch.ones(5, dtype=torch.bool),
            "past_valid_mask": torch.ones(5, 8, dtype=torch.bool),
            "future_valid_mask": torch.ones(5, 12, dtype=torch.bool),
        })
    return scenes


def test_wall_span_covers_only_the_walled_part_of_the_corridor():
    scenes = synthetic_scenes()
    baseline = measure_baseline(scenes, DT, 8, WALLS)
    low, high = baseline.wall_span
    assert -5.5 <= low <= -4.0 and 4.0 <= high <= 5.5  # Wand bis etwa |x| = 5, auf das Raster gerundet
    assert baseline.wall_y == (0.0, 3.6)
    assert baseline.wall_clearance_m is not None and baseline.wall_clearance_m < 0.4
    assert baseline.reversal_rate == 0.0 and baseline.stop_rate == 0.0
    assert baseline.standing == 0 and baseline.start_rate is None
    assert baseline.persons == 1500


def test_wall_span_is_none_if_the_corridor_centre_already_leaks():
    paths = np.zeros((400, 20, 2))
    paths[..., 1] = 5.0  # alle Punkte hinter der Wand
    paths[..., 0] = np.linspace(-1, 1, 20)
    assert measure_wall_span(paths, (0.0, 3.6)) is None


def test_acceleration_rms_of_known_tracks():
    assert acceleration_rms(straight(), DT) == pytest.approx(0.0, abs=1e-9)
    zigzag = straight()
    zigzag[::2, 1] += 0.1  # abwechselnd 10 cm daneben: zweite Differenz 0,4 m / 0,16 s²
    assert acceleration_rms(zigzag, DT) > 1.0


def test_flags_wall_only_inside_the_measured_span():
    scene = one_walker()
    inside = straight(vy=-0.45)  # schräg nach unten: ab t = 4 s bei x = 2 hinter der unteren Wand, am Ende 0,36 m
    outside = straight(x0=6.0, vy=-0.45)  # gleiche Neigung, aber bei x > 6: offenes Ende
    flags = person_flags(*prediction(inside), scene, BASELINE, DT)
    assert flags["wand"][0, 0] and flags["wand_tiefe"][0, 0] == pytest.approx(0.36)
    flags = person_flags(*prediction(outside), scene, BASELINE, DT)
    assert not flags["wand"][0, 0]


def test_flags_reversal_stop_and_jerk():
    scene = one_walker()
    back = straight(vx=-1.0)
    stop = straight()
    stop[7:] = stop[7]  # läuft 7 Schritte, steht dann still
    jerk = straight()
    jerk[::2, 1] += 0.4
    ordinary = straight()
    for track, name in ((back, "umkehr"), (stop, "stehen"), (jerk, "ruckeln")):
        flags = person_flags(*prediction(track), scene, BASELINE, DT)
        assert flags[name][0, 0], name
        assert sum(bool(flags[other][0, 0]) for other in ("umkehr", "stehen", "ruckeln")) == 1, name
    flags = person_flags(*prediction(ordinary), scene, BASELINE, DT)
    assert not any(flags[name][0, 0] for name in ("wand", "umkehr", "stehen", "ruckeln"))


def test_standing_person_is_not_a_walker_and_may_start_walking():
    scene = Scene(persons=(Person("A", -2.0, 1.8, 1.0, 0.0), Person("C", 0.0, 1.8)), target=0, partner=1,
                  screen_distance=None)
    still = np.tile([0.0, 1.8], (13, 1))
    moving = straight(x0=0.0, vx=0.3)  # 0,3 m/s: nach 4,8 s fast 1,4 m weg
    quiet = person_flags(*prediction(straight(), still), scene, BASELINE, DT)
    assert not quiet["loslaufen"].any() and not quiet["stehen"][0, 1]  # Stehende zählt nie als „bleibt stehen“
    pushed = person_flags(*prediction(straight(), moving), scene, BASELINE, DT)
    assert pushed["loslaufen"][0, 1] and not pushed["loslaufen"][0, 0]


def test_assess_reports_shares_for_target_and_anyone():
    scene = Scene(persons=(Person("A", -2.0, 1.8, 1.0, 0.0), Person("C", 0.0, 1.8)), target=0, partner=1,
                  screen_distance=None)
    ordinary, still = straight(), np.tile([0.0, 1.8], (13, 1))
    wall = straight(vy=-0.45)
    futures = np.concatenate([prediction(ordinary, still)[0]] * 3 + [prediction(wall, still)[0]])
    anchors = np.concatenate([prediction(ordinary, still)[1]] * 4)
    rows = {row["id"]: row for row in assess(futures, anchors, scene, BASELINE, DT)}
    assert rows["wand"]["anteil"] == pytest.approx(0.25) and rows["wand"]["irgendwer"] == pytest.approx(0.25)
    assert rows["wand"]["status"] == "fail" and rows["wand"]["tiefe_median_m"] == pytest.approx(0.36)
    assert rows["umkehr"]["status"] == rows["stehen"]["status"] == rows["ruckeln"]["status"] == "ok"
    assert rows["loslaufen"]["anteil"] is None and rows["loslaufen"]["irgendwer"] == 0.0
    assert rows["ruckeln"]["echt"] == pytest.approx(1 - JERK_QUANTILE)


def test_assess_skips_checks_without_matching_person_and_wall_less_datasets():
    rows = assess(*prediction(straight()), one_walker(), BASELINE, DT)
    assert "loslaufen" not in {row["id"] for row in rows}  # keine Stehenden in der Szene
    no_wall = RealBaseline(**{**BASELINE.__dict__, "wall_y": None, "wall_span": None, "wall_clearance_m": None})
    wall_row = next(row for row in assess(*prediction(straight()), one_walker(), no_wall, DT) if row["id"] == "wand")
    assert wall_row["status"] == "info" and wall_row["anteil"] is None


def test_status_scale():
    assert status_for(None, 0.0) == "info"
    assert status_for(0.0, 0.0) == status_for(0.01, 0.0) == "ok"
    assert status_for(0.02, 0.0) == "warn" and status_for(0.10, 0.0) == "fail"
    assert status_for(0.05, 0.08) == "ok"  # echte Bahnen tun es selbst so oft


def encounter_inputs(collision=0.68, right=0.28, left=0.03, distance=0.15):
    share = lambda value: {"anteil": value, "anzahl": 0, "von": 0, "intervall": None}  # noqa: E731
    summary = {"ausgang": {"rechts": share(right), "links": share(left), "zusammenstoss": share(collision),
                           "nicht_vorbei": share(0.0)},
               "kleinster_abstand": {"median": distance, "q10": 0.0, "min": 0.0}}
    reference = {"anwendbar": True,
                 "ausgang": {"rechts": {"anteil": 0.45, "intervall": [0.4, 0.5]},
                             "links": {"anteil": 0.52, "intervall": [0.4, 0.5]},
                             "zusammenstoss": {"anteil": 0.01, "intervall": [0.0, 0.03]},
                             "nicht_vorbei": {"anteil": 0.02, "intervall": None}},
                 "kleinster_abstand": {"median": 0.52}}
    return summary, reference


def test_encounter_findings_compare_with_real_encounters():
    rows = {row["id"]: row for row in encounter_findings(*encounter_inputs())}
    assert rows["kollision"]["status"] == "fail" and rows["kollision"]["echt"] == 0.01
    assert rows["seitenwahl"]["anteil"] == pytest.approx(0.28 / 0.31)  # fast immer rechts, echt etwa 46 %
    assert rows["seitenwahl"]["status"] == "fail"
    assert rows["abstand"]["status"] == "warn" and rows["abstand"]["echt"] == 0.52
    good = {row["id"]: row for row in encounter_findings(*encounter_inputs(0.01, 0.45, 0.50, 0.5))}
    assert {row["status"] for row in good.values()} == {"ok"}


def test_encounter_findings_need_a_partner_and_an_applicable_reference():
    summary, reference = encounter_inputs()
    assert encounter_findings({"wiederholungen": 3}, reference) == []
    assert encounter_findings(summary, None) == []
    assert encounter_findings(summary, {"anwendbar": False, "grund": "x"}) == []
