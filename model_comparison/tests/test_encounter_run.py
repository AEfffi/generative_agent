"""Doppelspalt-Test, Batch-Auswertung (Phase 1): Kennzahlen, Ablauf mit Ersatzmodellen, echte Daten und Checkpoints.

Die Nummern in den Docstrings beziehen sich auf die Testliste in ``DOPPELSPALT_TEST.md`` (Abschnitt 8).
Tests mit echten Daten oder Checkpoints werden übersprungen, wenn diese lokal fehlen.
"""
import copy
import csv
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.stats import binomtest

from model_comparison.encounter_metrics import (
    COORDINATION_CLASSES,
    PAIRING_MIN_HITS,
    deflection_angle,
    evasion_threshold,
    future_table,
    index_zero,
    pairing_check,
    per_index,
    speed_change,
    summarize_block,
)
from model_comparison.encounter_run import (
    T_STAR_S,
    check_inside_training_area,
    compute,
    load_bundle,
    main,
    make_ensembles,
    phase_scenarios,
    save_bundle,
    write_outputs,
)
from model_comparison.worldbuilder.metrics import FIXED_THRESHOLDS_M
from model_comparison.worldbuilder.reference import EncounterReference
from model_comparison.worldbuilder.scene import PRESETS, Person, Scene, WorldContext, raw_scene
from simple_social_step.data import DataSettings, build_split

CONTEXT = WorldContext(
    subset="test", label="Testkorridor", dt=0.4, past_frames=8, future_frames=12,
    bounds=(-7.0, 7.2, -0.5, 4.1), walls=(-7.0, 7.2, 0.0, 3.6), speed_median=0.8, speed_p25=0.5,
    speed_p95=1.5, nn_p1=0.28, nn_p5=0.34, nn_median=0.57, share_standing=0.001, track_noise_sigma=0.05,
)
WIDE = {"position_min": [-7.0, -0.5], "position_max": [7.2, 4.1]}
DATA = DataSettings(directory="data/interim/moflow_bi2009", subset="bi2009")
CHECKPOINTS = {
    "moflow_student": "test_outputs/bi2009_ar_hier_v2_12g_m8/imle_bi2009/*/models/checkpoint_best.pt",
    "moflow_teacher": "test_outputs/bi2009_ar_hier_v2_12g_m8/cor_fm_bi2009/*/models/checkpoint_best.pt",
    "spdiff": "outputs/spdiff_baseline/full_seed42/checkpoint_last.pt",
    "gru": "outputs/simple_social_step/pilot_pairgate_seed42/checkpoint_best.pt",
}


def head_on(dodges, steps=12):
    """A läuft +x, B läuft −x auf derselben Linie; je Zukunft ein seitliches Ausweichen (A, B) in y als Rampe.

    Gibt Zukünfte [1,K,2,H,2] und Anker [1,2,2] zurück (eine Wiederholung, K = Zahl der Paare).
    """
    time = np.arange(steps + 1) * 0.4
    ramp = np.minimum(time / 2.0, 1.0)
    tracks = np.stack([np.stack([np.stack([-2.4 + time, 1.8 + dodge_a * ramp], axis=-1),
                                 np.stack([2.4 - time, 1.8 + dodge_b * ramp], axis=-1)])
                       for dodge_a, dodge_b in dodges])
    return tracks[None, :, :, 1:], tracks[:1, :, 0]


HEAD_ON_SCENE = Scene(persons=(Person("A", -2.4, 1.8, 1.0, 0.0), Person("B", 2.4, 1.8, -1.0, 0.0)), target=0, partner=1)


def test_coordination_side_and_closest_approach_on_handmade_tracks():
    """Test 4: rechts heißt aus eigener Sicht; für A ist das −y, für B (läuft −x) +y."""
    dodges = [(-0.4, 0.4), (0.4, -0.4), (-0.4, 0.0), (0.0, 0.4), (-0.4, -0.4), (0.0, 0.0)]
    futures, anchors = head_on(dodges)
    table = future_table(futures, anchors, HEAD_ON_SCENE, 0.4, 2.4, 0.28)
    assert [COORDINATION_CLASSES[index] for index in table["koordination"]] == list(COORDINATION_CLASSES)
    assert table["seite"].tolist() == [1, -1, 1, 1, 0, 0]
    assert table["ausgang"][4] == table["ausgang"][5] == 0  # auf derselben Linie: Zusammenstoß
    tracks = np.concatenate([anchors[:, None, :, None].repeat(len(dodges), 1), futures], axis=3)[0]
    fine = np.linspace(0, tracks.shape[2] - 1, 12001)
    for row, distance in enumerate(table["d_min_m"]):
        first = np.stack([np.interp(fine, np.arange(tracks.shape[2]), tracks[row, 0, :, axis]) for axis in range(2)], -1)
        second = np.stack([np.interp(fine, np.arange(tracks.shape[2]), tracks[row, 1, :, axis]) for axis in range(2)], -1)
        assert distance == pytest.approx(np.linalg.norm(first - second, axis=-1).min(), abs=1e-3)


def test_side_needs_at_least_one_millimetre():
    """Unter 1 mm seitlichem Abstand beim kleinsten Abstand entscheidet Rechenrauschen; dann gibt es keine Seite."""
    futures, anchors = head_on([(-0.00025, 0.00025), (-0.001, 0.001), (0.001, -0.001)])
    table = future_table(futures, anchors, HEAD_ON_SCENE, 0.4, 2.4, 0.28)
    assert table["seite"].tolist() == [0, 1, -1]
    assert (table["ausgang"] == 0).all()  # alle drei sind trotzdem Zusammenstöße


def test_intervals_do_not_depend_on_how_many_quantities_come_first():
    """Alle Anteile eines Blocks nutzen dieselben Bootstrap-Stichproben über die Wiederholungen."""
    rng = np.random.default_rng(1)
    parts = [head_on([tuple(pair) for pair in rng.normal(0.0, 0.3, (4, 2))]) for _ in range(12)]
    futures = np.concatenate([part[0] for part in parts])
    anchors = np.concatenate([part[1] for part in parts])
    table = future_table(futures, anchors, HEAD_ON_SCENE, 0.4, 2.4, 0.28)
    few = summarize_block(table, 12, 4, [0.28])
    many = summarize_block(table, 12, 4, [0.1, 0.2, 0.28, 0.4])  # drei Kollisionsschwellen mehr davor
    assert len({label for label, value in few["koordination"].items() if value["anzahl"]}) >= 3
    assert few["koordination"] == many["koordination"]
    assert few["kollision"]["0.280"] == many["kollision"]["0.280"]


def test_mirroring_twice_is_identity_and_reverses_the_side():
    """Test 6 (Geometrie): y -> (y_min + y_max) - y."""
    futures, anchors = head_on([(-0.4, 0.4), (0.3, -0.1), (0.1, 0.25)])

    def mirror(values):
        values = np.array(values, dtype=np.float64)
        values[..., 1] = CONTEXT.walls[2] + CONTEXT.walls[3] - values[..., 1]
        return values

    assert np.allclose(mirror(mirror(futures)), futures)
    original = future_table(futures, anchors, HEAD_ON_SCENE, 0.4, 2.4, 0.28)
    mirrored = future_table(mirror(futures), mirror(anchors), HEAD_ON_SCENE, 0.4, 2.4, 0.28)
    assert (mirrored["seite"] == -original["seite"]).all() and (original["seite"] != 0).all()
    assert np.allclose(mirrored["schirm_m"], -original["schirm_m"])


def test_evasion_threshold_interpolates_the_null_spread_and_keeps_the_floor():
    null = np.array([[0.0, 0.1, 0.2], [0.0, -0.1, -0.2]])  # Streuung je Schritt: 0, 0,1 und 0,2 m
    eps = evasion_threshold(null, np.array([0.0, 0.2, 0.4, 0.6, 0.8]), 0.4)
    assert np.allclose(eps, [0.05, 0.1, 0.2, 0.3, 0.4])


def test_speed_change_and_deflection_angle():
    time = np.arange(13) * 0.4
    straight = np.stack([time, np.zeros(13)], axis=-1)[None]
    heading = np.array([1.0, 0.0])
    assert speed_change(straight, np.array([2.0]), 1.0, 0.4)[0] == pytest.approx(0.0)
    assert deflection_angle(straight, heading)[0] == pytest.approx(0.0)
    turned = straight.copy()
    turned[0, -1] = turned[0, -2] + 0.4 * np.array([np.cos(np.radians(10)), np.sin(np.radians(10))])
    assert deflection_angle(turned, heading)[0] == pytest.approx(10.0)
    steps = np.full(12, 0.4)
    steps[4:6] = 0.2  # von 1,6 bis 2,4 s halbes Tempo
    slow = np.stack([np.concatenate([[0.0], np.cumsum(steps)]), np.zeros(13)], axis=-1)[None]
    assert speed_change(slow, np.array([2.0]), 1.0, 0.4)[0] == pytest.approx(-0.5)


def test_index_zero_matches_scipy_and_per_index_finds_specialised_indices():
    first = np.where(np.arange(100) < 60, 1, -1)
    result = index_zero(first, 0.47)
    test = binomtest(60, 100, 0.5)
    interval = test.proportion_ci(method="wilson")
    assert (result["rechts"], result["von"]) == (60, 100)
    assert result["wilson95"] == pytest.approx([interval.low, interval.high])
    assert result["p_gegen_50"] == pytest.approx(test.pvalue)
    assert result["p_gegen_daten"] == pytest.approx(binomtest(60, 100, 0.47).pvalue)
    partly = index_zero(np.array([1, 1, -1, 0]))  # ohne Seite zählt nicht mit
    assert (partly["rechts"], partly["von"], partly["ohne_seite"]) == (2, 3, 1)
    assert index_zero(np.zeros(5)) is None
    repetitions = np.arange(40)[:, None]
    balanced = np.where((repetitions + np.arange(4)[None]) % 2 == 0, 1, -1)  # jeder Index genau halb rechts
    assert per_index(balanced)["p"] == pytest.approx(1.0)
    special = np.tile([1, -1, 1, -1], (40, 1))  # Index 0 und 2 immer rechts, 1 und 3 immer links
    assert per_index(special)["p"] < 1e-6 and per_index(special)["rechts_anteil"] == [1.0, 0.0, 1.0, 0.0]


def test_screens_stand_still_when_the_anchor_is_noisy():
    """Schirme hängen am Sollanker: Ein um 5 cm nach links verrauschter Anker kreuzt sie 5 cm links."""
    futures, anchors = head_on([(0.0, 0.0)])
    futures, anchors = futures.copy(), anchors.copy()
    futures[:, :, 0, :, :] += [0.03, 0.05]  # A: gestörter Anker, danach geradeaus
    anchors[:, 0] += [0.03, 0.05]
    table = future_table(futures, anchors, HEAD_ON_SCENE, 0.4, 2.4, 0.28, screens=[1.0, 2.4, 9.0])
    assert table["schirm_m"][0] == pytest.approx(0.05)
    assert table["schirme_m"][0, :2] == pytest.approx([0.05, 0.05])
    assert np.isnan(table["schirme_m"][0, 2])  # liegt hinter dem Horizont
    assert table["entlang_m"][0, 0] == pytest.approx(0.03)
    summary = summarize_block(table, 1, 1, [0.28], screens=[1.0, 2.4, 9.0])
    assert [entry["erreicht"] for entry in summary["schirme"]] == [1.0, 1.0, 0.0]


def test_standing_partner_never_dodges_and_shows_how_far_it_is_moved():
    scene = Scene(persons=(Person("A", -2.4, 1.8, 1.0, 0.0), Person("C", 0.0, 1.8)), target=0, partner=1)
    time = np.arange(1, 13) * 0.4
    ramp = np.minimum(time / 2.0, 1.0)
    futures = np.zeros((1, 2, 2, 12, 2))
    futures[:, :, 0, :, 0] = -2.4 + time
    futures[:, :, 0, :, 1] = 1.8 + np.array([-0.5, 0.0])[:, None] * ramp  # Zukunft 0 weicht rechts aus
    futures[:, :, 1] = [0.0, 1.8]
    futures[:, 1, 1, :, 0] += 0.02 * time  # Zukunft 1: das Modell schiebt C langsam weiter
    anchors = np.array([[[-2.4, 1.8], [0.0, 1.8]]])
    table = future_table(futures, anchors, scene, 0.4, 2.4, 0.28)
    assert np.isnan(table["abweichung_b_m"]).all() and np.isnan(table["tempo_b"]).all()
    assert [COORDINATION_CLASSES[index] for index in table["koordination"]] == ["nur A", "keiner"]
    assert table["weg_b_m"] == pytest.approx([0.0, 0.02 * 4.8])
    summary = summarize_block(table, 1, 2, [0.28])
    assert summary["tempo_b"] is None and summary["weg_b"]["median"] == pytest.approx(0.048)


def test_pairing_check_ignores_a_common_shift_and_finds_mixed_up_indices():
    rng = np.random.default_rng(0)
    alone = rng.normal(0.0, 0.05, (30, 20, 1, 12, 2))
    with_partner = np.concatenate([alone, np.zeros_like(alone)], axis=2)
    same = pairing_check(with_partner, alone, 0, 0)
    assert same["treffer"] == 1.0 and same["gleich_m"] == 0.0 and same["gepaart"]
    shifted = with_partner.copy()
    shifted[:, :, 0] += [0.0, 0.3]  # das Gegenüber schiebt alle Zukünfte gleich weit: weiter gepaart
    moved = pairing_check(shifted, alone, 0, 0)
    assert moved["treffer"] == 1.0 and moved["versatz_m"] == pytest.approx(0.3) and moved["gepaart"]
    mixed = pairing_check(np.roll(with_partner, 1, axis=1), alone, 0, 0)  # Zukunft k gehört zu k − 1
    assert mixed["treffer"] == 0.0 and not mixed["gepaart"] and mixed["zufall"] == pytest.approx(0.05)
    assert mixed["gleich_m"] > mixed["andere_m"] / 2
    one = pairing_check(with_partner[:, :1], alone[:, :1], 0, 0)
    assert one["gepaart"] and one["grund"] == "eine Zukunft je Aufruf"
    equal = np.repeat(alone[:, :1], 20, axis=1)
    copies = pairing_check(np.concatenate([equal + 0.1, equal], axis=2), equal, 0, 0)
    assert copies["gepaart"] and copies["grund"] == "K gleiche Zukünfte" and copies["versatz_m"] > 0.1
    assert pairing_check(with_partner[:, :5], alone, 0, 0) is None
    assert 0 < PAIRING_MIN_HITS <= 1


def test_check_inside_training_area():
    """Test 9: Szene außerhalb der Trainings-Min-Max -> klare Fehlermeldung."""
    scene = PRESETS["frontal"].make(CONTEXT, {})
    check_inside_training_area(scene, WIDE, 8, 0.4)
    with pytest.raises(ValueError, match="außerhalb des Bereichs der Trainingsdaten"):
        check_inside_training_area(scene, {"position_min": [-1.0, -0.5], "position_max": [1.0, 4.1]}, 8, 0.4)


def test_ensembles_and_scenarios_of_phase_one():
    ensembles = make_ensembles(0.0508)
    assert [ensemble.key for ensemble in ensembles] == ["M", "E", "E_1cm", "E_3cm"]
    assert ensembles[0].sigma_m == 0 and not ensembles[0].fixed_model_seed
    assert all(ensemble.fixed_model_seed for ensemble in ensembles[1:])
    assert [ensemble.sigma_m for ensemble in ensembles[1:]] == [pytest.approx(0.0508), 0.01, 0.03]
    solo, frontal, standing = phase_scenarios("grundfall", CONTEXT)
    assert (solo.visible, solo.null, frontal.visible, frontal.null) == ([0], None, None, "solo")
    assert (standing.name, standing.visible, standing.null) == ("stehend", None, "solo")
    first, second = frontal.scene.persons
    assert first.y == second.y == CONTEXT.center[1]
    assert first.vx == -second.vx == CONTEXT.speed_median
    assert second.x - first.x == pytest.approx(2 * CONTEXT.speed_median * T_STAR_S)
    walker, obstacle = standing.scene.persons
    assert (walker.x, walker.y, walker.vx) == (first.x, first.y, first.vx)  # A wie in frontal
    assert obstacle.standing and (obstacle.x, obstacle.y) == pytest.approx(CONTEXT.center)
    with pytest.raises(ValueError, match="Unbekannte Phase"):
        phase_scenarios("durchmusterung", CONTEXT)


class BatchSuite:
    """Ersatz für ModelSuite ohne trainierte Modelle.

    ``zufall`` (K = 4): Mit Gegenüber weichen A und B in Zukunft 0 und 2 beide nach rechts aus, in 1 und 3
    beide nach links; jede Wiederholung ist also genau halb rechts. Allein schwankt A um ±10 cm. Eine
    stehende Person rückt dabei seitlich mit (0,4 m), wie ein Modell, das sie trotzdem bewegt.
    ``cvm`` (deterministisch): geradeaus; stehende Personen bleiben stehen.
    """

    context = CONTEXT
    normalization = WIDE

    def __init__(self):
        self.models = {"zufall": SimpleNamespace(label="Zufall", samples=4, deterministic=False),
                       "cvm": SimpleNamespace(label="Konstante Geschwindigkeit", samples=1, deterministic=True)}
        records = [{"b_m": 0.01 * (index % 3 - 1), "seite": 1 if index % 2 else -1, "vorbei": True, "d_min_m": 0.5,
                    "ttc_s": 2.0, "aufnahme": f"R{index % 3}"} for index in range(12)]
        self.reference = EncounterReference.from_records(records, "Testbegegnungen")
        self.calls = []

    def describe(self):
        return [{"key": key, "label": model.label, "samples": model.samples, "deterministic": model.deterministic,
                 "info": {}, "warnings": []} for key, model in self.models.items()]

    def run(self, scene, keys, *, seed, repetitions, noise_sigma=0.0, keep=None, fixed_model_seed=False):
        self.calls.append({"keys": list(keys), "repetitions": repetitions, "noise_sigma": noise_sigma, "keep": keep,
                           "fixed": fixed_model_seed})
        indices = list(range(len(scene.persons))) if keep is None else sorted(set(keep))
        anchors = np.array([[scene.persons[index].x, scene.persons[index].y] for index in indices])
        velocity = np.array([[scene.persons[index].vx, scene.persons[index].vy] for index in indices])
        time = np.arange(1, 13) * 0.4
        ramp = np.minimum(time / 2.0, 1.0)
        outputs = {}
        for key in keys:
            samples = self.models[key].samples
            futures = np.broadcast_to(anchors[:, None] + time[None, :, None] * velocity[:, None],
                                      (repetitions, samples, len(indices), 12, 2)).copy()
            if key == "zufall":
                pattern = np.array([1.0, -1.0, 1.0, -1.0])  # +1: beide weichen nach rechts aus
                if len(indices) == 1:
                    futures[:, :, 0, :, 1] -= 0.1 * pattern[None, :, None] * ramp
                else:
                    futures[:, :, 0, :, 1] -= 0.4 * pattern[None, :, None] * ramp
                    futures[:, :, 1, :, 1] += 0.4 * pattern[None, :, None] * ramp
            outputs[key] = futures
        return outputs, np.broadcast_to(anchors, (repetitions, len(indices), 2)).copy(), {key: 0.01 for key in keys}


def test_batch_run_writes_all_outputs_and_rerenders_identically(tmp_path, monkeypatch):
    suite = BatchSuite()
    arrays, meta = compute(suite, "grundfall", 6, 3, log=lambda message: None)
    model_noise = [call for call in suite.calls if call["noise_sigma"] == 0]
    assert [(call["keys"], call["repetitions"], call["fixed"]) for call in model_noise[:2]] == [
        (["zufall"], 6, False), (["cvm"], 1, False)]  # in M rechnen deterministische Modelle einmal
    input_noise = [call for call in suite.calls if call["noise_sigma"] > 0]
    assert all(call["fixed"] and call["repetitions"] == 6 for call in input_noise)
    assert sorted({call["noise_sigma"] for call in input_noise}) == [0.01, 0.03, 0.05]
    assert sorted({tuple(call["keep"] or ()) for call in suite.calls}) == [(), (0,)]
    assert arrays["frontal__M__cvm__futures"].shape == (1, 1, 2, 12, 2)
    assert arrays["solo__E__zufall__futures"].shape == (6, 4, 1, 12, 2)
    assert arrays["stehend__E__zufall__futures"].shape == (6, 4, 2, 12, 2)
    screen = meta["szenen"]["frontal"]["schirm_m"]
    assert meta["schirme_m"] == pytest.approx([screen, 1.5 * screen, 2 * screen], abs=1e-3)
    assert meta["szenen"]["stehend"]["kurz"] == "mit stehender Person"
    assert any("selten" in hint for hint in meta["szenen"]["stehend"]["hinweise"])

    folder = tmp_path / "lauf"
    folder.mkdir()
    save_bundle(folder / "zukuenfte.npz", arrays, meta)
    arrays, meta = load_bundle(folder / "zukuenfte.npz")
    blocks = write_outputs(folder, arrays, meta)
    assert {"summary.json", "summary.csv", "futures.csv", "BERICHT.md", "bahnen_solo.png", "bahnen_frontal.png",
            "bahnen_stehend.png", "schirm_solo.png", "schirm_frontal.png", "schirm_stehend.png", "anteile_frontal.png",
            "anteile_stehend.png", "zaehlung_binomial.png", "streuung_wiederholungen.png",
            *(f"intensitaet_{stem}_{key}.png" for stem in ("karte", "schirme", "differenz") for key in ("E", "M"))
            } <= {path.name for path in folder.iterdir()}

    summary = blocks[("frontal", "E", "zufall")]["summary"]
    assert summary["seite"]["rechts"]["anteil"] == pytest.approx(0.5)
    assert summary["streuungsindex"] == pytest.approx(0.0)  # jede Wiederholung genau halb rechts
    assert summary["index0"]["rechts"] == 6 and summary["index0"]["datenwert"] == pytest.approx(0.5)
    assert summary["je_index"]["p"] < 0.001
    assert summary["koordination"]["beide rechts"]["anteil"] == pytest.approx(0.5)
    assert summary["koordination"]["beide links"]["anteil"] == pytest.approx(0.5)
    table = blocks[("frontal", "E", "zufall")]["table"]
    # Ausweichgrenze aus der Nullmessung: A allein streut um 10 cm × Rampe, also eps = 2 × 0,1 m × Rampe(t_c)
    assert np.allclose(table["ausweichgrenze_m"], np.maximum(0.05, 0.2 * np.minimum(table["t_c_s"] / 2, 1)))
    cvm = blocks[("frontal", "M", "cvm")]["summary"]
    assert cvm["kleinster_abstand"]["median"] < 1e-6
    assert all(entry["anteil"] == 1 for entry in cvm["kollision"].values())
    # Paarung: Zufall mischt die Zukünfte schon im ersten Schritt, geradeaus ist über die Wiederholung gepaart.
    assert not summary["paarung"]["gepaart"] and summary["verschiebung"] is None
    assert cvm["paarung"]["grund"] == "eine Zukunft je Aufruf"
    assert [entry["median"] for entry in cvm["verschiebung"]] == pytest.approx([0.0, 0.0, 0.0])
    assert [entry["erreicht"] for entry in cvm["schirme"]] == [1.0, 1.0, 1.0]
    assert "paarung" not in blocks[("solo", "E", "cvm")]["summary"]
    standing = blocks[("stehend", "E", "zufall")]["summary"]
    assert standing["weg_b"]["median"] == pytest.approx(0.4) and standing["tempo_b"] is None
    assert set(standing["koordination"]) == set(COORDINATION_CLASSES)
    assert standing["koordination"]["nur A"]["anteil"] == pytest.approx(1.0)
    assert blocks[("stehend", "E", "cvm")]["summary"]["weg_b"]["median"] == pytest.approx(0.0)

    with (folder / "futures.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == sum(block["futures"].shape[0] * block["futures"].shape[1] for block in blocks.values())
    assert {row["koordination"] for row in rows if row["szenario"] == "frontal" and row["modell"] == "zufall"} == {
        "beide rechts", "beide links"}
    assert f"schirm_{meta['schirme_m'][-1]:.2f}m" in rows[0]
    with (folder / "summary.csv").open(encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == len(blocks) == 24
    report = (folder / "BERICHT.md").read_text(encoding="utf-8")
    assert "## Ergebnis: frontal" in report and "**echte Begegnungen**" in report and "## Grenzen" in report
    assert "## Ergebnis: stehend" in report and "## Intensität an den Schirmen" in report
    assert "### Paarung" in report and "### Verschiebung durch das Gegenüber" in report
    assert "Szene `stehend`: Stehende Personen sind in den Trainingsdaten selten" in report

    monkeypatch.setattr(sys, "argv", ["encounter_run", "--render-bundle", str(folder / "zukuenfte.npz"),
                                      "--output-dir", str(tmp_path / "neu")])
    main()
    first = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    second = json.loads((tmp_path / "neu" / "summary.json").read_text(encoding="utf-8"))
    assert first["bloecke"] == second["bloecke"]
    assert json.loads((tmp_path / "neu" / "manifest.json").read_text(encoding="utf-8"))["neu_ausgewertet_aus"]

    monkeypatch.setattr(sys, "argv", ["encounter_run", "--render-bundle", str(folder / "zukuenfte.npz"),
                                      "--screen-distances", "1.2", "3.5", "--output-dir", str(tmp_path / "verschoben")])
    main()
    moved = json.loads((tmp_path / "verschoben" / "summary.json").read_text(encoding="utf-8"))
    assert moved["schirme_m"] == [1.2, 3.5]
    assert [entry["abstand_m"] for entry in moved["bloecke"][0]["schirme"]] == [1.2, 3.5]
    manifest = json.loads((tmp_path / "verschoben" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schirme_m"]["herkunft"] == "Aufruf (--screen-distances)"


def test_main_refuses_an_existing_output_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["encounter_run", "--output-dir", str(tmp_path)])
    with pytest.raises(SystemExit):
        main()


def _require_data() -> None:
    if not (DATA.path / "original" / DATA.subset / f"{DATA.subset}_train.pkl").exists():
        pytest.skip(f"Jülich-Daten {DATA.subset} fehlen lokal ({DATA.directory})")


@pytest.fixture(scope="module")
def data_suite():
    from model_comparison.worldbuilder.suite import ModelSuite

    _require_data()
    return ModelSuite(DATA, torch.device("cpu"))


@pytest.fixture(scope="module")
def model_suite():
    from model_comparison.run import checkpoint_path
    from model_comparison.worldbuilder.suite import ModelSuite

    _require_data()
    paths = {}
    for key, pattern in CHECKPOINTS.items():
        try:
            paths[key] = checkpoint_path(pattern)
        except ValueError:
            pytest.skip(f"Checkpoint fehlt lokal: {pattern}")
    return ModelSuite(DATA, torch.device("cpu"), num_samples=4, **paths)


def test_real_val_scene_survives_the_synthetic_pipeline(data_suite):
    """Test 1: echte val-Szene zurück ins Roh-Dict -> gleiche aufbereitete und normierte Szene."""
    val = build_split(DATA, "val", copy.deepcopy(data_suite.cfgs["base"]))
    scene = next(item for item in val.scenes if item["past_valid_mask"].all() and len(item["agent_ids"]) > 2)
    past = scene["past_traj_original_scale"][..., :2]
    raw = {
        "obs_traj": past.numpy(), "fut_traj": (scene["fut_traj_original_scale"] + past[:, -1:]).numpy(),
        **{key: scene[key].numpy() for key in ("context_mask", "prediction_mask", "target_mask", "past_valid_mask",
                                               "future_valid_mask", "agent_ids")},
        "scene_id": int(scene["scene_id"]), "start_frame": int(scene["start_frame"]),
        "recording_name": scene["recording_name"],
    }
    rebuilt = data_suite.prepared_scenes(raw)[0]
    for key in ("past_traj", "past_traj_original_scale", "fut_traj_original_scale", "past_valid_mask",
                "context_mask", "agent_ids"):
        assert torch.allclose(rebuilt[key].double(), scene[key].double(), atol=1e-5), key


def test_constant_velocity_collides_head_on_and_scene_is_inside_training_area(data_suite):
    """Test 5: konstante Geschwindigkeit bei b = 0 -> kleinster Abstand fast null, Zusammenstoß bei jeder Schwelle."""
    context = data_suite.context
    scene = phase_scenarios("grundfall", context)[1].scene
    check_inside_training_area(scene, data_suite.normalization, context.past_frames, context.dt)
    futures, anchors, _ = data_suite.run(scene, ["cvm"], seed=0, repetitions=1)
    table = future_table(futures["cvm"], anchors, scene, context.dt, None, context.nn_p1)
    assert table["d_min_m"][0] < 1e-4
    assert all(table["d_min_alle_m"][0] < value for value in (context.nn_p1, context.nn_p5, *FIXED_THRESHOLDS_M))


def test_placeholder_future_does_not_reach_the_models(model_suite):
    """Test 2: andere Platzhalter-Zukunft -> bei gleichem Seed bitgleiche Vorhersagen."""
    settings = model_suite.settings
    scene = phase_scenarios("grundfall", model_suite.context)[1].scene
    raw = raw_scene(scene, settings.past_frames, settings.future_frames, settings.dt)
    noise = np.random.default_rng(0).normal(0.0, 0.5, raw["fut_traj"].shape)
    changed = {**raw, "fut_traj": (raw["fut_traj"] + noise).astype(np.float32)}
    keys = list(model_suite.models)
    cfg_keys = {key if key.startswith("moflow_") else "base" for key in keys}
    first, second = model_suite.batches_from_raw(raw, cfg_keys), model_suite.batches_from_raw(changed, cfg_keys)
    for key in keys:
        assert np.array_equal(model_suite._predict(key, first, 5), model_suite._predict(key, second, 5)), key


def test_same_seed_gives_the_same_futures(model_suite):
    """Test 3: gleicher Seed (und gleiches Eingangsrauschen) -> gleiche Ausgabe für alle Modelle."""
    scene = phase_scenarios("grundfall", model_suite.context)[1].scene
    keys = list(model_suite.models)
    first, anchors, _ = model_suite.run(scene, keys, seed=11, repetitions=2, noise_sigma=0.02)
    second, again, _ = model_suite.run(scene, keys, seed=11, repetitions=2, noise_sigma=0.02)
    assert np.array_equal(anchors, again)
    for key in keys:
        assert np.array_equal(first[key], second[key]), key
