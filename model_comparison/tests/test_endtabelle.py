"""Bausteine der Endtabelle ohne Modelle: feste Zukunft, Stempelprüfung, K = 1/20, Seeds, Bericht aus Kunstdaten."""
import json

import numpy as np
import pytest
import torch

from model_comparison import endtabelle_report as report
from model_comparison.endtabelle_run import H6_SEED, h6_future, verify_reference


def test_fixed_future_follows_the_h6_rule():
    from model_comparison import explain_run

    assert H6_SEED == explain_run.SEED
    anchor = np.random.default_rng(0).normal(size=(6, 2))
    for index in (0, 3, 12, 282, 372):
        future, _, _ = explain_run.choose(index, np.arange(6), anchor, {}, samples=20, max_targets=4, nearest=6)
        assert h6_future(index) == future


def _stamp(**changes):
    stamp = {"checkpoints": {"student": {"pfad": "a/models/checkpoint_last.pt", "sha256": "1" * 64}},
             "kontakt_m": 0.2750649154186249, "passage_m": 0.14, "daten_sha256": {"val": "v", "train": "t"},
             "model_seed": 42, "spdiff": None}
    stamp.update(changes)
    return stamp


def test_reference_check_refuses_other_checkpoints_and_settings():
    verify_reference(_stamp(), _stamp())
    with pytest.raises(SystemExit, match="Checkpoint weicht ab"):
        verify_reference(_stamp(checkpoints={"student": {"pfad": "a/models/checkpoint_last.pt", "sha256": "2" * 64}}), _stamp())
    with pytest.raises(SystemExit, match="nicht im Referenzstempel"):
        verify_reference(_stamp(checkpoints={"gru": {"pfad": "g.pt", "sha256": "3" * 64}}), _stamp())
    with pytest.raises(SystemExit, match="kontakt_m"):
        verify_reference(_stamp(kontakt_m=0.3), _stamp())
    with pytest.raises(SystemExit, match="SPDiff"):
        verify_reference(_stamp(spdiff={"num_samples": 1}), _stamp(spdiff={"num_samples": 20}))


def test_k1_is_the_mean_k20_the_best_future_and_h6_one_future():
    ade = np.array([[1.0, 4.0, 2.0], [3.0, 2.0, 2.0], [2.0, 0.0, 5.0]])  # [K=3, R=3]
    entry = {"ade_m": ade, "fde_m": 2 * ade}
    future = np.array([0, 2, 1])
    assert np.allclose(report.series(entry, "ade_k1", future), [2.0, 2.0, 3.0])
    assert np.allclose(report.series(entry, "ade_k20", future), [1.0, 0.0, 2.0])
    assert np.allclose(report.series(entry, "fde_k20", future), [2.0, 0.0, 4.0])
    assert np.allclose(report.series(entry, "ade_h6", future), [1.0, 0.0, 2.0])
    single = {"ade_m": ade[:1], "fde_m": ade[:1]}
    assert np.allclose(report.series(single, "ade_k1", future), ade[0])
    assert report.series(single, "ade_k20", future) is None and report.series(single, "fde_h6", future) is None


def test_family_entry_averages_seeds_and_keeps_their_span():
    draws = np.linspace(0, 1, 101)
    entry = report.family_entry([(1.0, draws), (3.0, draws + 2)])
    assert entry["wert"] == 2.0 and entry["seeds"] == [1.0, 3.0] and entry["spanne"] == [1.0, 3.0]
    assert entry["bereich"] == pytest.approx([1.025, 1.975])  # Bereich des Seed-Mittels (Ziehungen gemittelt)
    assert report.family_entry([(1.0, draws), (None, None)]) is None
    assert "spanne" not in report.family_entry([(1.0, draws)])


def _scene(index, recording, start, persons, rng):
    """Kunstszene mit den Feldern von endtabelle_run: echt, cvm, gru (je 1 Zukunft) und student (3 Zukünfte)."""
    pairs = np.array([[0, 1]]) if persons >= 2 else np.zeros((0, 2), dtype=int)
    output = {"r_person": np.arange(persons) + 100 * index, "r_zeile": np.arange(persons),
              "r_streng": np.arange(persons) % 2 == 0, "p_a": pairs[:, 0] + 100 * index, "p_b": pairs[:, 1] + 100 * index,
              "p_art": np.ones(len(pairs), dtype=np.int8)}
    for model, samples in (("echt", 1), ("cvm", 1), ("gru", 1), ("student", 3)):
        error = 0.0 if model == "echt" else rng.uniform(0.1, 1.0, size=(samples, persons))
        output[f"{model}|ade_m"] = np.broadcast_to(error, (samples, persons)).astype(np.float32)
        output[f"{model}|fde_m"] = (2 * output[f"{model}|ade_m"]).astype(np.float32)
        output[f"{model}|kontakt"] = (rng.uniform(size=(samples, persons)) < 0.2).astype(np.float32)
        output[f"{model}|tempo_rel"] = rng.uniform(0.8, 1.2, size=(samples, persons)).astype(np.float32)
        output[f"{model}|endstillstand"] = np.zeros((samples, persons), dtype=np.float32)
        output[f"{model}|wand"] = np.zeros((samples, persons), dtype=np.float32)
        output[f"{model}|ausgang"] = rng.integers(0, 3, size=(samples, len(pairs))).astype(np.int8)
        output[f"{model}|sekunden"] = np.array(0.01)
    output["meta"] = np.array(json.dumps({"stamp": "s1", "index": index, "aufnahme": recording, "start_frame": start,
                                          "personen": persons, "kohorte": persons, "zukunft_h6": index % 3,
                                          "leer": False, "streng_ausserhalb": 0}))
    return output


def test_report_runs_on_artificial_scenes(tmp_path):
    rng = np.random.default_rng(3)
    stamp = {"stamp_id": "s1", "format": "endtabelle_run/v1", "gruppe": "schnell", "modelle": ["echt", "cvm", "gru", "student"],
             "stride": 1, "model_seed": 42, "kontakt_m": 0.2750649154186249, "passage_m": 0.14, "szenen": "f",
             "indizes": [0, 1, 2, 3, 4, 5], "h6_seed": H6_SEED, "spdiff": None,
             "checkpoints": {"student": {"pfad": "gibt/es/nicht/models/checkpoint_last.pt", "sha256": "1" * 64},
                             "gru": {"pfad": "gibt/es/nicht/checkpoint_best.pt", "sha256": "2" * 64}},
             "daten_sha256": {"val": "v" * 64, "train": "t" * 64}, "referenz": {"datei": "x", "stamp_id": "y"}}
    (tmp_path / "lauf_schnell.json").write_text(json.dumps(stamp), encoding="utf-8")
    folder = tmp_path / "teile" / "schnell"
    folder.mkdir(parents=True)
    for index, (recording, start, persons) in enumerate([("a", 0, 3), ("a", 25, 2), ("a", 50, 4),
                                                          ("b", 0, 3), ("b", 30, 5), ("b", 61, 2)]):
        np.savez_compressed(folder / f"szene_{index:04d}.npz", **_scene(index, recording, start, persons, rng))
    timing = {"gruppe": "schnell", "indizes": [0, 3], "faeden": 1, "interop_faeden": 1, "aufwaermen": 2, "wiederholungen": 3,
              "last_vorher": [1.0, 1.0, 1.0], "last_nachher": [1.2, 1.0, 1.0],
              "rechner": {"cpu": "Kunst", "kerne": 8, "torch": "x"},
              "modelle": {model: {"szenen": [{"index": 0, "personen": 3, "sekunden": [0.1, 0.2, 0.3], "prozess_sekunden": [0.1] * 3},
                                             {"index": 3, "personen": 30, "sekunden": [1.0, 1.0, 1.1], "prozess_sekunden": [1.0] * 3},
                                             {"index": 4, "personen": 60, "sekunden": [4.0, 4.0, 4.1], "prozess_sekunden": [4.0] * 3}]}
                          for model in ("cvm", "gru", "student")}}
    (tmp_path / "zeit_schnell.json").write_text(json.dumps(timing), encoding="utf-8")
    (tmp_path / "notiz.md").write_text("Kunstdaten.", encoding="utf-8")
    report.main(["--output-dir", str(tmp_path), "--referenz", str(tmp_path / "fehlt"), "--kein-pdf", "--draws", "50"])
    result = json.loads((tmp_path / "endtabelle.json").read_text(encoding="utf-8"))
    assert result["vorlaeufig"] is None and result["umfang"]["szenen"] == 6 and result["umfang"]["personen"] == 19
    data = report.load(tmp_path)
    student = data["values"]["student"]
    assert result["masse"]["student"]["ade_k1"]["wert"] == pytest.approx(student["ade_m"].astype(float).mean())
    assert result["masse"]["student"]["ade_k20"]["wert"] == pytest.approx(student["ade_m"].astype(float).min(0).mean())
    assert result["masse"]["gru"]["ade_k20"] is None and result["masse"]["echt"]["ade_k1"] is None
    contact = 100 * (student["ausgang"] == 0).mean(0).mean()
    assert result["masse"]["student"]["paar_kontakt"]["wert"] == pytest.approx(contact)
    streng = data["record"]["streng"]
    assert result["streng"]["gru"]["ade_k1"]["wert"] == pytest.approx(data["values"]["gru"]["ade_m"][0, streng].astype(float).mean())
    assert set(result["aufnahmen"]) == {"a", "b"}
    # direkter Tempovergleich: Person für Person durch die echte Bahn; ohne echt und für echt selbst entfällt er
    real = data["values"]["echt"]["tempo_rel"].astype(float)
    assert result["masse"]["student"]["tempo_direkt"]["wert"] == pytest.approx(np.median(student["tempo_rel"] / real))
    assert result["masse"]["echt"]["tempo_direkt"] is None and result["umfang"]["mit_tempo"] == 19
    without = {**data, "values": {key: value for key, value in data["values"].items() if key != "echt"}}
    everyone, every_pair = np.ones(19, dtype=bool), np.ones(len(data["pair"]["art"]), dtype=bool)
    assert report.Summary(without, report.Blocks(data, 20, 10, 42)).compute(
        "student", "tempo_direkt", everyone, every_pair) == (None, None)
    assert result["zeit"]["familien"]["student"]["exponent"] == pytest.approx(np.polyfit(np.log([3, 30, 60]), np.log([0.2, 1.0, 4.0]), 1)[0])
    text = (tmp_path / "ERGEBNIS.md").read_text(encoding="utf-8")
    assert "Kunstdaten." in text and "minADE, K = 20" in text and (tmp_path / "zeit.png").exists()
    assert "Tempo relativ zum echten (Median)" in text and "19 von 19 Personeneinträgen" in text


def test_direct_tempo_is_predicted_over_real_speed_of_the_same_person():
    """Von den Bahnen aus: Quotient der beiden relativen Tempi = Weglänge der Vorhersage durch echte Weglänge."""
    from moflow_objectives.behavior import frames, measure_tracks

    rng = np.random.default_rng(29)
    samples, persons = 3, 4
    anchor = 5.0 * np.arange(persons)[:, None] * np.ones(2)
    steps = rng.normal([0.5, 0.0], 0.05, size=(samples + 1, persons, 12, 2))
    steps[0, 3] = 0.0  # Person 3 steht in Wirklichkeit still: kein Quotient statt unendlich
    tracks = np.concatenate([np.zeros((samples + 1, persons, 1, 2)), steps.cumsum(2)], axis=2) + anchor[None, :, None]
    real, predicted = tracks[:1], tracks[1:]
    velocity = rng.normal([1.2, 0.0], 0.1, size=(persons, 2))
    velocity[2] = np.nan  # Person 2: weniger als vier lückenlose Beobachtungen
    forward, normal, speed = frames(velocity)

    def entry(source):
        values, _ = measure_tracks(source, real[0, :, 1:], forward, normal, speed, np.zeros((0, 2), dtype=int),
                                   np.full(13, 0.1), 0.275, 0.14, 0.4)
        return {"tempo_rel": values["tempo_rel"].astype(np.float32)}

    def length(source):
        return np.linalg.norm(np.diff(source, axis=2), axis=-1).sum(-1)

    direct = report.direct_tempo(entry(predicted), entry(real))
    assert np.allclose(direct[:, :2], length(predicted)[:, :2] / length(real)[:, :2], rtol=1e-6)
    assert np.isnan(direct[:, 2:]).all()


def test_nearly_standing_person_does_not_shift_the_interval_of_the_direct_tempo():
    count, none = 40, np.zeros(0, dtype=int)
    predicted = np.random.default_rng(31).uniform(0.9, 1.1, size=(1, count))
    real = np.ones((1, count))
    real[0, 0] = 1e-4  # bewegt sich in Wirklichkeit fast nicht, Quotient etwa 10 000
    data = {"record": {"aufnahme": np.zeros(count, dtype=int), "start": 25 * np.arange(count),
                       "zukunft": np.zeros(count, dtype=int)},
            "pair": {"aufnahme": none, "start": none, "art": none},
            "values": {"echt": {"tempo_rel": real}, "gru": {"tempo_rel": predicted}}}
    point, draws = report.Summary(data, report.Blocks(data, 20, 200, 42)).compute(
        "gru", "tempo_direkt", np.ones(count, dtype=bool), none.astype(bool))
    assert point == pytest.approx(np.median(predicted / real))
    assert 0.9 < np.quantile(draws, 0.025) <= point <= np.quantile(draws, 0.975) < 1.1


# Seitenwahl (E-3), Verhältnis-Bootstrap, Abgleich der Zählmaße (E-2) und test-Sperre (E-4) ----------------------

def _encounter(offset_a: float, offset_b: float, stop_at: float | None = None, steps: int = 12, dt: float = 0.4):
    """A läuft von (0, offset_a) nach +x, B von (6, offset_b) nach -x, je 1,2 m/s; ``stop_at``: beide bleiben dort
    stehen (x-Abstand zum Start), dann kommt es zu keiner Passage."""
    time = np.arange(steps + 1) * dt
    walk = 1.2 * time if stop_at is None else np.minimum(1.2 * time, stop_at)
    track_a = np.stack([walk, np.full_like(time, offset_a)], axis=-1)
    track_b = np.stack([6.0 - walk, np.full_like(time, offset_b)], axis=-1)
    return np.stack([track_a, track_b])[None]  # [K=1,n=2,T+1,2]


def _codes(tracks, pairs, kinds, forward=None, contact_m=0.2750649154186249, pass_m=0.14375254814135943):
    from model_comparison.endtabelle_run import side_codes
    from moflow_objectives.behavior import measure_tracks

    persons = tracks.shape[1]
    forward = np.array([[1.0, 0.0], [-1.0, 0.0]]) if forward is None else forward
    normal = np.stack([-forward[:, 1], forward[:, 0]], axis=-1)
    _, outcome = measure_tracks(tracks, tracks[0, :, 1:], forward, normal, np.full(persons, 1.2), pairs,
                                np.zeros(tracks.shape[2]), contact_m, pass_m, 0.4)
    codes, right_a, right_b = side_codes(tracks, forward, pairs, np.asarray(kinds), outcome)
    return codes, outcome, right_a, right_b


def test_side_codes_frontal_right_left_contact_and_no_passage():
    pair, swapped = np.array([[0, 1]]), np.array([[1, 0]])
    # beide halten sich rechts: A (nach +x) unten, B (nach -x) oben -> B links von A -> rechts vorbei
    codes, outcome, right_a, right_b = _codes(_encounter(-0.2, 0.2), pair, [1])
    assert codes.tolist() == [[2]] and outcome.tolist() == [[1]]
    assert right_a[0, 0] == pytest.approx(0.0) and right_b[0, 0] == pytest.approx(0.0)  # geradeaus, kein Ausweichen
    assert _codes(_encounter(-0.2, 0.2), swapped, [1])[0].tolist() == [[2]]  # A und B vertauscht: gleiche Seite
    assert _codes(_encounter(0.2, -0.2), pair, [1])[0].tolist() == [[3]]  # links vorbei
    assert _codes(_encounter(0.2, -0.2), swapped, [1])[0].tolist() == [[3]]
    assert _codes(_encounter(0.0, 0.1), pair, [1])[0].tolist() == [[0]]  # Kontakt (10 cm)
    assert _codes(_encounter(-0.2, 0.2, stop_at=2.0), pair, [1])[0].tolist() == [[1]]  # bleiben stehen, keine Passage
    assert _codes(_encounter(-0.2, 0.2), pair, [0])[0].tolist() == [[-1]]  # kreuzend: keine Seitenwahl
    assert _codes(_encounter(0.0, 0.1), pair, [2])[0].tolist() == [[0]]  # Kontakt zählt bei jeder Art


def test_side_codes_measure_the_own_deviation_to_the_right():
    tracks = _encounter(-0.2, 0.2)
    tracks[0, 0, :, 1] -= np.linspace(0.0, 0.3, tracks.shape[2])  # A weicht nach rechts (-y) aus
    _, _, right_a, right_b = _codes(tracks, np.array([[0, 1]]), [1])
    assert right_a[0, 0] > 0.1 and right_b[0, 0] == pytest.approx(0.0)


def test_side_codes_are_symmetric_and_code_zero_is_contact():
    rng = np.random.default_rng(7)
    for _ in range(30):
        persons, samples = 4, 5
        start = rng.uniform(0, 6, size=(persons, 2))
        angle = rng.uniform(0, 2 * np.pi, size=persons)
        forward = np.stack([np.cos(angle), np.sin(angle)], axis=-1)
        steps = rng.normal(scale=0.15, size=(samples, persons, 12, 2)) + 0.45 * forward[None, :, None]
        tracks = np.concatenate([np.broadcast_to(start, (samples, persons, 2))[:, :, None],
                                 start[None, :, None] + np.cumsum(steps, axis=2)], axis=2)
        pairs = np.array([[0, 1], [0, 2], [1, 3], [2, 3]])
        kinds = np.where((forward[pairs[:, 0]] * forward[pairs[:, 1]]).sum(-1) < -np.cos(np.pi / 4), 1, 0)
        codes, outcome, right_a, right_b = _codes(tracks, pairs, kinds, forward)
        assert np.array_equal(codes == 0, outcome == 0)
        assert set(np.unique(codes[:, kinds == 1])) <= {0, 1, 2, 3}
        assert set(np.unique(codes[:, kinds != 1])) <= {-1, 0}
        swapped_codes, _, swapped_a, swapped_b = _codes(tracks, pairs[:, ::-1], kinds, forward)
        assert np.array_equal(codes, swapped_codes)
        assert np.allclose(np.nan_to_num(right_a), np.nan_to_num(swapped_b))
        if (kinds == 1).any():
            shares = np.stack([(codes[:, kinds == 1] == code).mean() for code in range(4)])
            assert shares.sum() == pytest.approx(1.0)


def test_blocks_ratio_is_a_ratio_of_block_sums():
    from model_comparison.thinning_report import Blocks

    record = {"aufnahme": np.array([0, 0, 0, 1, 1]), "start": np.array([0, 20, 40, 0, 20])}
    blocks = Blocks({"record": record}, 20, 200, 3)
    block = blocks.of(record["aufnahme"], record["start"])
    numerator, denominator = np.array([1.0, 0.0, 2.0, 3.0, 0.0]), np.array([1.0, 9.0, 2.0, 4.0, 0.0])
    point, draws = blocks.ratio(numerator, denominator, block)
    assert point == pytest.approx(6.0 / 16.0)  # nicht das Mittel der Quoten (0,6)
    top = blocks.multiplicity @ np.bincount(block, weights=numerator, minlength=blocks.count)
    bottom = blocks.multiplicity @ np.bincount(block, weights=denominator, minlength=blocks.count)
    usable = bottom > 0
    assert np.allclose(draws[usable], top[usable] / bottom[usable]) and np.isnan(draws[~usable]).all()
    assert blocks.ratio(numerator, np.zeros(5), block) == (None, None)


def test_single_windows_keep_the_window_nearest_to_two_seconds():
    pair = {"aufnahme": np.array([0, 0, 0, 1, 0]), "a": np.array([5, 7, 5, 5, 5]), "b": np.array([7, 5, 7, 7, 8]),
            "ttc": np.array([3.0, 2.2, 1.0, 2.0, 0.5])}
    opposing = np.array([True, True, True, True, False])
    chosen = report.single_windows(pair, opposing)
    assert chosen.tolist() == [False, True, False, True, False]  # (5,7) in Aufnahme 0: TTC 2,2 s; Aufnahme 1 eigenes Paar


def _thinning_pair(folder, shift_contact=0.0):
    """Ein Szenenpaar: Endtabelle (je Zukunft) und Ausdünnung bei Stufe 0 (über die Zukünfte gemittelt)."""
    rng = np.random.default_rng(11)
    samples, persons = 4, 3
    ade = rng.uniform(0.1, 1, size=(samples, persons)).astype(np.float32)
    contact = (rng.uniform(size=(samples, persons)) < 0.5).astype(np.float32)
    tempo = rng.uniform(0.8, 1.2, size=(samples, persons)).astype(np.float32)
    outcome = rng.integers(0, 3, size=(samples, 1)).astype(np.int8)
    mine = {"r_person": np.arange(persons), "meta": np.array(json.dumps({"leer": False})),
            "student|ade_m": ade, "student|fde_m": 2 * ade, "student|kontakt": contact,
            "student|wand": np.zeros_like(ade), "student|ausgang": outcome, "student|tempo_rel": tempo}
    theirs = {"r_stufe": np.zeros(persons, dtype=int), "r_person": np.arange(persons), "p_stufe": np.zeros(1, dtype=int),
              "student|ade_m": ade.astype(np.float64).mean(0), "student|fde_m": 2 * ade.astype(np.float64).mean(0),
              "student|ade_min_m": ade.min(0), "student|fde_min_m": 2 * ade.min(0),
              "student|kontakt": contact.mean(0) + shift_contact, "student|wand": np.zeros(persons),
              "student|ausgang": np.stack([(outcome == code).mean(0) for code in range(3)]),
              "student|k_tempo_rel": tempo}
    for base, content in (("end", mine), ("ref", theirs)):
        target = folder / base / "teile" / "schnell"
        target.mkdir(parents=True, exist_ok=True)
        np.savez(target / "szene_0000.npz", **content)
    (folder / "ref" / "lauf_schnell.json").write_text(json.dumps({"indizes": [0]}), encoding="utf-8")
    return {"stamps": {"schnell": {"modelle": ["student"], "stamp_id": "s"}}, "indices": [0]}


def test_compare_thinning_judges_the_counts(tmp_path):
    data = _thinning_pair(tmp_path / "gleich")
    entry = report.compare_thinning(tmp_path / "gleich" / "end", data,
                                    {"schnell": (tmp_path / "gleich" / "ref", "schnell")})["modelle"]["student"]
    assert entry["gleich"] is True and entry["zaehlung_mittel"] == 0.0
    data = _thinning_pair(tmp_path / "kontakt", shift_contact=0.1)
    entry = report.compare_thinning(tmp_path / "kontakt" / "end", data,
                                    {"schnell": (tmp_path / "kontakt" / "ref", "schnell")})["modelle"]["student"]
    assert entry["fehler_m"] <= report.MATCH_M and entry["tempo"] <= 1e-4  # Fehler und Tempo gleich …
    assert entry["zaehlung_mittel"] > report.COUNT_MEAN_OTHER_DEVICE and entry["gleich"] is False  # … Kontakt nicht


def test_test_split_needs_both_flags_and_the_full_run():
    from model_comparison.endtabelle_run import parse_args

    for argv in (["--split", "test"], ["--split", "test", "--bestaetige-einmaligen-test"],
                 ["--split", "test", "--bestaetige-einmaligen-test", "--endstand-manifest", "m.json", "--max-szenen", "2"],
                 ["--split", "test", "--bestaetige-einmaligen-test", "--endstand-manifest", "m.json", "--zeit"],
                 ["--bestaetige-einmaligen-test"], ["--endstand-manifest", "m.json"]):
        with pytest.raises(SystemExit):
            parse_args(["--gruppe", "schnell", *argv])
    args = parse_args(["--gruppe", "vergleich", "--split", "test", "--bestaetige-einmaligen-test",
                       "--endstand-manifest", "m.json"])
    assert args.output_dir.endswith("endtabelle_test") and parse_args(["--gruppe", "spdiff"]).output_dir.endswith("endtabelle")


def test_test_lock_and_manifest(tmp_path):
    from model_comparison.endtabelle_run import LOCK_FILE, claim_test, verify_manifest

    stamp = _stamp(split="test", daten_sha256={"train": "t", "test": "x"})
    verify_reference(stamp, _stamp(), "test")  # auf test zählt nur train
    with pytest.raises(SystemExit, match="daten_sha256"):
        verify_reference(stamp, _stamp(), "val")
    frozen = {"checkpoints": {"student": {"pfad": "a/models/checkpoint_last.pt", "sha256": "1" * 64, "eingefroren": True}}}
    verify_manifest(stamp, frozen)
    with pytest.raises(SystemExit, match="nicht als eingefroren"):
        verify_manifest(stamp, {"checkpoints": {"student": {**frozen["checkpoints"]["student"], "eingefroren": False}}})
    with pytest.raises(SystemExit, match="weicht von der Endstand-Liste ab"):
        verify_manifest(stamp, {"checkpoints": {"student": {**frozen["checkpoints"]["student"], "sha256": "2" * 64}}})
    with pytest.raises(SystemExit, match="nicht in der Endstand-Liste"):
        verify_manifest(stamp, {"checkpoints": {}})
    expected = ["student", "teacher_d2a", "spdiff"]
    claim_test(tmp_path, "schnell", "s1", stamp, expected)
    claim_test(tmp_path, "schnell", "s1", stamp, expected[::-1])  # zweiter Teilprozess, Reihenfolge egal
    claim_test(tmp_path, "vergleich", "v1", stamp, expected)
    with pytest.raises(SystemExit, match="schon mit Stempel"):
        claim_test(tmp_path, "schnell", "s2", stamp, expected)
    with pytest.raises(SystemExit, match="anderen Endstand-Liste"):
        claim_test(tmp_path, "schnell", "s1", stamp, expected[:2])
    content = json.loads((tmp_path / LOCK_FILE).read_text(encoding="utf-8"))
    assert set(content["gruppen"]) == {"schnell", "vergleich"} and content["abgeschlossen"] is False
    # Alle begonnenen Gruppen sind fertig, SPDiff hat aber noch gar nicht angefangen: Die Sperre bleibt offen.
    data = {"groups": ["schnell", "vergleich"], "models": ["echt", "student", "teacher_d2a"], "indices": [0, 1],
            "stamps": {"schnell": {"stamp_id": "s1"}, "vergleich": {"stamp_id": "v1"}}}
    assert report.missing_models(tmp_path, data) == ["spdiff"]
    with pytest.raises(SystemExit, match="bleibt offen, es fehlen noch spdiff"):
        report.close_test(tmp_path, data)
    assert json.loads((tmp_path / LOCK_FILE).read_text(encoding="utf-8"))["abgeschlossen"] is False
    claim_test(tmp_path, "spdiff", "p1", stamp, expected)  # lässt sich weiter rechnen
    data.update(groups=[*data["groups"], "spdiff"], models=[*data["models"], "spdiff"],
                stamps={**data["stamps"], "spdiff": {"stamp_id": "p1"}})
    assert report.missing_models(tmp_path, data) == []
    report.close_test(tmp_path, data)
    assert json.loads((tmp_path / LOCK_FILE).read_text(encoding="utf-8"))["abgeschlossen"] is True
    with pytest.raises(SystemExit, match="abgeschlossen"):
        claim_test(tmp_path, "schnell", "s1", stamp, expected)


def test_early_report_on_test_is_preliminary_and_keeps_the_lock_open(tmp_path):
    """Der ganze Bericht auf Kunstdaten mit split test: erst fehlt ein Modell, dann ist alles da."""
    from model_comparison.endtabelle_run import LOCK_FILE, claim_test

    _ego_report(tmp_path)
    stamp_file = tmp_path / "lauf_ego.json"
    stamp = {**json.loads(stamp_file.read_text(encoding="utf-8")), "split": "test",
             "daten_sha256": {"test": "x" * 64, "train": "t" * 64}}
    stamp_file.write_text(json.dumps(stamp), encoding="utf-8")
    call = ["--output-dir", str(tmp_path), "--referenz", str(tmp_path / "fehlt"), "--kein-pdf", "--draws", "50"]

    def state():
        return (json.loads((tmp_path / LOCK_FILE).read_text(encoding="utf-8"))["abgeschlossen"],
                json.loads((tmp_path / "endtabelle.json").read_text(encoding="utf-8"))["vorlaeufig"])

    names = [name for name in stamp["modelle"] if name != "echt"]
    claim_test(tmp_path, "ego", "s3", stamp, [*names, "spdiff"])
    report.main(call)
    closed, preliminary = state()
    assert closed is False and any("Modelle fehlen: spdiff" in text for text in preliminary)
    assert "Vorläufig" in (tmp_path / "ERGEBNIS.md").read_text(encoding="utf-8")
    (tmp_path / LOCK_FILE).unlink()
    claim_test(tmp_path, "ego", "s3", stamp, names)
    report.main(call)
    assert state() == (True, None)


def _side_scene(index, rng, models=(("echt", 1), ("student", 3))):
    """Kunstszene im Format v2: drei Personen, zwei Gegenbegegnungen und ein kreuzendes Paar."""
    persons, pairs = 3, np.array([[0, 1], [0, 2], [1, 2]])
    output = {"r_person": np.arange(persons) + 100 * index, "r_zeile": np.arange(persons),
              "r_streng": np.ones(persons, dtype=bool), "p_a": pairs[:, 0] + 100 * index, "p_b": pairs[:, 1] + 100 * index,
              "p_art": np.array([1, 1, 0], dtype=np.int8), "p_ttc": rng.uniform(0.5, 4, size=3).astype(np.float32),
              "p_strom": np.array([[1, -1], [1, -1], [-1, -1]], dtype=np.int8)}
    for model, samples in models:
        outcome = rng.integers(0, 3, size=(samples, len(pairs))).astype(np.int8)
        side = np.where(outcome == 0, 0, rng.integers(1, 4, size=outcome.shape)).astype(np.int8)
        side[:, 2] = np.where(outcome[:, 2] == 0, 0, -1)
        error = np.zeros((samples, persons)) if model == "echt" else rng.uniform(0.1, 1, size=(samples, persons))
        output.update({f"{model}|ade_m": error.astype(np.float32), f"{model}|fde_m": (2 * error).astype(np.float32),
                       f"{model}|kontakt": np.zeros((samples, persons), dtype=np.float32),
                       f"{model}|tempo_rel": np.ones((samples, persons), dtype=np.float32),
                       f"{model}|endstillstand": np.zeros((samples, persons), dtype=np.float32),
                       f"{model}|wand": np.zeros((samples, persons), dtype=np.float32),
                       f"{model}|ausgang": outcome, f"{model}|seite": side,
                       f"{model}|abw_a": rng.normal(scale=0.1, size=outcome.shape).astype(np.float32),
                       f"{model}|abw_b": rng.normal(scale=0.1, size=outcome.shape).astype(np.float32),
                       f"{model}|sekunden": np.array(0.01)})
    output["meta"] = np.array(json.dumps({"stamp": "s2", "index": index, "aufnahme": "a", "start_frame": 25 * index,
                                          "personen": persons, "kohorte": persons, "zukunft_h6": 0, "leer": False,
                                          "streng_ausserhalb": 0}))
    return output


def test_report_side_tables_on_artificial_scenes(tmp_path):
    rng = np.random.default_rng(5)
    stamp = {"stamp_id": "s2", "format": "endtabelle_run/v2", "split": "val", "gruppe": "schnell",
             "modelle": ["echt", "student"], "stride": 1, "model_seed": 42, "kontakt_m": 0.2750649154186249,
             "passage_m": 0.14, "szenen": "f", "indizes": [0, 1, 2, 3], "h6_seed": H6_SEED, "spdiff": None,
             "checkpoints": {"student": {"pfad": "gibt/es/nicht/models/checkpoint_last.pt", "sha256": "1" * 64}},
             "daten_sha256": {"val": "v" * 64, "train": "t" * 64}, "referenz": {"datei": "x", "stamp_id": "y"}}
    (tmp_path / "lauf_schnell.json").write_text(json.dumps(stamp), encoding="utf-8")
    folder = tmp_path / "teile" / "schnell"
    folder.mkdir(parents=True)
    for index in range(4):
        np.savez_compressed(folder / f"szene_{index:04d}.npz", **_side_scene(index, rng))
    report.main(["--output-dir", str(tmp_path), "--referenz", str(tmp_path / "fehlt"), "--kein-pdf", "--draws", "50"])
    result = json.loads((tmp_path / "endtabelle.json").read_text(encoding="utf-8"))
    data = report.load(tmp_path)
    codes = data["values"]["student"]["seite"][:, data["pair"]["art"] == 1]
    masse = result["masse"]["student"]
    assert masse["rechts_quote"]["wert"] == pytest.approx(100 * (codes == 2).sum() / np.isin(codes, (2, 3)).sum())
    assert masse["seite_kontakt"]["wert"] == pytest.approx(masse["paar_kontakt"]["wert"])
    assert sum(masse[key]["wert"] for key in ("seite_kontakt", "seite_offen", "seite_rechts", "seite_links")) == pytest.approx(100)
    real = data["values"]["echt"]["seite"][0, data["pair"]["art"] == 1]
    chosen = np.isin(real, (2, 3))
    passage = np.isin(codes[:, chosen], (2, 3))
    expected = 100 * (passage & (codes[:, chosen] == real[chosen])).sum() / passage.sum()
    assert masse["gleiche_seite"]["wert"] == pytest.approx(expected) and result["masse"]["echt"]["gleiche_seite"] is None
    assert result["umfang"]["gegenbegegnungen"] == 8 and result["umfang"]["gegenbegegnungen_einzeln"] == 8
    text = (tmp_path / "ERGEBNIS.md").read_text(encoding="utf-8")
    assert "Gegenbegegnungen und Seitenwahl" in text and "Endtabelle auf val" in text


# Energy Score (ab endtabelle_run/v3, 18.12.2026) ----------------------------------------------------------------

def test_future_spread_is_the_fair_pair_mean_per_time_point():
    from model_comparison.endtabelle_run import future_spread

    rng = np.random.default_rng(13)
    future = rng.normal(size=(4, 3, 12, 2))  # [K,n,T,2]
    expected = np.zeros(3)
    for i in range(3):
        pairs = [np.linalg.norm(future[k, i] - future[l, i], axis=-1).mean()
                 for k in range(4) for l in range(4) if k != l]
        expected[i] = np.mean(pairs)
    assert np.allclose(future_spread(future), expected, rtol=1e-6)
    assert np.isnan(future_spread(future[:1])).all()  # eine Zukunft: keine Streuung
    same = np.broadcast_to(future[:1], future.shape)
    assert np.allclose(future_spread(same), 0.0)


def test_energy_score_is_ade_minus_half_spread_and_ade_for_one_future():
    ade = np.array([[1.0, 4.0], [3.0, 2.0]])  # [K=2, R=2]
    entry = {"ade_m": ade, "fde_m": ade, "streuung_m": np.array([0.4, 1.0])}
    future = np.zeros(2, dtype=int)
    assert np.allclose(report.series(entry, "es_k1", future), [2.0 - 0.2, 3.0 - 0.5])
    assert np.allclose(report.series(entry, "streuung", future), [0.4, 1.0])
    single = {"ade_m": ade[:1], "fde_m": ade[:1], "streuung_m": np.full(2, np.nan)}
    assert np.allclose(report.series(single, "es_k1", future), ade[0])
    assert report.series(single, "streuung", future) is None
    assert report.series({"ade_m": ade, "fde_m": ade}, "es_k1", future) is None  # Lauf vor v3


def test_energy_score_by_direct_formula():
    """ES aus ADE und Streuung gleich der Formel mit allen Zukünften (Gneiting & Raftery, fair, β = 1)."""
    from model_comparison.endtabelle_run import future_spread

    rng = np.random.default_rng(17)
    samples, persons = 5, 4
    truth = rng.normal(size=(persons, 12, 2))
    future = truth[None] + rng.normal(scale=0.3, size=(samples, persons, 12, 2))
    ade = np.linalg.norm(future - truth[None], axis=-1).mean(-1)  # [K,n]
    entry = {"ade_m": ade, "fde_m": ade, "streuung_m": future_spread(future).astype(np.float64)}
    direct = np.zeros(persons)
    for i in range(persons):
        for t in range(12):
            first = np.mean([np.linalg.norm(future[k, i, t] - truth[i, t]) for k in range(samples)])
            second = np.sum([np.linalg.norm(future[k, i, t] - future[l, i, t])
                             for k in range(samples) for l in range(samples) if k != l])
            direct[i] += (first - second / (2 * samples * (samples - 1))) / 12
    assert np.allclose(report.series(entry, "es_k1", np.zeros(persons, dtype=int)), direct, rtol=1e-6)


def test_report_shows_the_energy_score_from_v3(tmp_path):
    rng = np.random.default_rng(19)
    stamp = {"stamp_id": "s3", "format": "endtabelle_run/v3", "split": "val", "gruppe": "schnell",
             "modelle": ["echt", "student"], "stride": 1, "model_seed": 42, "kontakt_m": 0.2750649154186249,
             "passage_m": 0.14, "szenen": "f", "indizes": [0, 1, 2, 3], "h6_seed": H6_SEED, "spdiff": None,
             "checkpoints": {"student": {"pfad": "gibt/es/nicht/models/checkpoint_last.pt", "sha256": "1" * 64}},
             "daten_sha256": {"val": "v" * 64, "train": "t" * 64}, "referenz": {"datei": "x", "stamp_id": "y"}}
    (tmp_path / "lauf_schnell.json").write_text(json.dumps(stamp), encoding="utf-8")
    folder = tmp_path / "teile" / "schnell"
    folder.mkdir(parents=True)
    for index in range(4):
        scene = _side_scene(index, rng)
        scene["meta"] = np.array(json.dumps({**json.loads(str(scene["meta"])), "stamp": "s3"}))
        scene["echt|streuung_m"] = np.full(3, np.nan, dtype=np.float32)
        scene["student|streuung_m"] = rng.uniform(0.05, 0.5, size=3).astype(np.float32)
        np.savez_compressed(folder / f"szene_{index:04d}.npz", **scene)
    report.main(["--output-dir", str(tmp_path), "--referenz", str(tmp_path / "fehlt"), "--kein-pdf", "--draws", "50"])
    result = json.loads((tmp_path / "endtabelle.json").read_text(encoding="utf-8"))
    data = report.load(tmp_path)
    student = data["values"]["student"]
    ade = student["ade_m"].astype(float).mean(0)
    spread = student["streuung_m"].astype(float)
    masse = result["masse"]["student"]
    assert masse["es_k1"]["wert"] == pytest.approx((ade - 0.5 * spread).mean())
    assert masse["streuung"]["wert"] == pytest.approx(spread.mean())
    assert masse["streuung_ade"]["wert"] == pytest.approx(spread.sum() / ade.sum())
    assert result["masse"]["echt"]["es_k1"] is None
    text = (tmp_path / "ERGEBNIS.md").read_text(encoding="utf-8")
    assert "Bandbreite: Energy Score" in text and "### Bandbreite" in text
    # ohne Zeitmessung (seit dem 22.12.2026 gestrichen): nicht vorläufig, keine Zeitspalte
    assert result["vorlaeufig"] is None and "Zeit je Szene" not in text and "Nicht gemessen" in text
    assert result["gepaart"] == [] and "†" not in text  # ohne Ego-MoFlow bleibt der Bericht wie bisher


def test_reports_before_v3_have_no_energy_score(tmp_path):
    stamp = {"format": "endtabelle_run/v2"}
    assert stamp["format"] in report.OLD_FORMATS
    entry = {"ade_m": np.ones((3, 2)), "fde_m": np.ones((3, 2))}
    assert report.series(entry, "streuung", np.zeros(2, dtype=int)) is None


def test_compare_thinning_checks_the_spread(tmp_path):
    for name, shift in (("gleich", 0.0), ("anders", 0.01)):
        data = _thinning_pair(tmp_path / name)
        rng = np.random.default_rng(23)
        spread = rng.uniform(0.1, 0.5, size=3).astype(np.float32)
        for base, value in (("end", spread), ("ref", spread + shift)):
            path = tmp_path / name / base / "teile" / "schnell" / "szene_0000.npz"
            with np.load(path) as handle:
                content = {key: handle[key] for key in handle.files}
            content["student|streuung_m"] = value
            np.savez(path, **content)
        entry = report.compare_thinning(tmp_path / name / "end", data,
                                        {"schnell": (tmp_path / name / "ref", "schnell")})["modelle"]["student"]
        assert entry["streuung_geprueft"] is True
        assert entry["gleich"] is (shift == 0.0)


# Ego-MoFlow in der Endtabelle (Festlegung vom 21.12.2026, eingebaut am 23.12.2026) -------------------------------

EGO_MANY, EGO_PLAIN = "egomf_w6b_a_o2z_top15", "egomf_w6b_a_top15"  # 20 Welten mit und ohne Vorausschau


def test_ego_groups_use_the_frozen_runners():
    from model_comparison import thinning_run
    from model_comparison.endtabelle_run import EGO_GROUPS, EGO_RUNNERS, REFERENCES, runner_class

    for group, models in EGO_GROUPS.items():
        found = runner_class(group)
        assert issubclass(found, thinning_run.Runner) and (found is thinning_run.Runner) == (group not in EGO_RUNNERS)
        assert thinning_run.GROUPS[group] == models and group in REFERENCES
        assert all(model in thinning_run.CHECKPOINTS and model in thinning_run.EGO_MOFLOW for model in models)
    assert runner_class("schnell") is thinning_run.Runner
    named = [model for _, _, members in report.EGO_FAMILIES for model in members]
    assert sorted(named) == sorted(model for models in EGO_GROUPS.values() for model in models)  # jede Zeile, einmal


def test_ego_rows_follow_the_written_rule(monkeypatch):
    from model_comparison import ego_moflow_orakel, ego_moflow_orakel_welten, ego_moflow_welten, endtabelle_run

    (one,), (many,) = endtabelle_run.EGO_GROUPS["ego_voraus"], endtabelle_run.EGO_GROUPS["ego_voraus_welten"]
    assert ego_moflow_orakel.MODELS[one] == ("egomf_w6b_a", "schonend", 5, 15)  # 5 Schritte = 2 s, Top-15
    assert many == EGO_MANY and ego_moflow_orakel_welten.MODELS[many] == ("egomf_w6b_a", 15, None)
    assert {ego_moflow_welten.MODELS[name] for name in endtabelle_run.EGO_GROUPS["ego_welten"]} == {
        ("egomf_w6b_a", 15), ("egomf_w6b_b", 15), ("egomf_student", 15)}
    assert set(endtabelle_run.verify_ego_code()) == set(endtabelle_run.EGO_CODE)  # Code wie eingefroren
    monkeypatch.setitem(endtabelle_run.EGO_CODE, "ego_moflow/decide.py", "0" * 16)
    with pytest.raises(SystemExit, match="decide.py"):
        endtabelle_run.verify_ego_code()


def test_reference_check_covers_the_choice_rule():
    rule = {"orakel": {"a": {"regel": "schonend", "menge": 15}}, "orakel_regel": "Text"}
    known = _stamp(orakel={"a": {"regel": "schonend", "menge": 15}, "b": {"regel": "argmax", "menge": 20}},
                   orakel_regel="Text")
    verify_reference(_stamp(schrittwahl=rule), known)
    verify_reference(_stamp(schrittwahl={}), _stamp())  # Medoid: keine Regel im Stempel
    for changed in ({"orakel": {"a": {"regel": "schonend", "menge": 20}}}, {"orakel": {"c": {}}}, {"orakel_regel": "anders"}):
        with pytest.raises(SystemExit, match="Schrittwahl"):
            verify_reference(_stamp(schrittwahl={**rule, **changed}), known)
    with pytest.raises(SystemExit, match="Schrittwahl"):
        verify_reference(_stamp(schrittwahl=rule), _stamp())


def test_precheck_before_test_knows_the_ego_rows(tmp_path):
    """Die Namen werden erst zur Laufzeit eingetragen; ohne sie bliebe die Liste leer und die Prüfung liefe durch."""
    from types import SimpleNamespace

    from model_comparison.endtabelle_run import EGO_GROUPS, precheck_test
    from model_comparison.thinning_run import CHECKPOINTS
    from simple_social_step import ROOT

    if not (ROOT / CHECKPOINTS["egomf_w6b_a"]).exists():
        pytest.skip("Checkpoint von Ego-MoFlow liegt hier nicht")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"checkpoints": {}}), encoding="utf-8")
    for group in ("ego_voraus", "ego_voraus_welten"):
        with pytest.raises(SystemExit, match=f"{EGO_GROUPS[group][0]}: nicht in der Endstand-Liste"):
            precheck_test(SimpleNamespace(gruppe=group, endstand_manifest=str(manifest)), tmp_path)


def _ego_report(folder):
    """Bericht aus Kunstdaten mit Ego-MoFlow mit und ohne Vorausschau."""
    rng = np.random.default_rng(37)
    models = (("echt", 1), (EGO_MANY, 3), (EGO_PLAIN, 3))
    stamp = {"stamp_id": "s3", "format": "endtabelle_run/v3", "split": "val", "gruppe": "ego",
             "modelle": [name for name, _ in models], "stride": 1, "model_seed": 42, "kontakt_m": 0.2750649154186249,
             "passage_m": 0.14, "szenen": "f", "indizes": [0, 1, 2, 3, 4], "h6_seed": H6_SEED, "spdiff": None,
             "checkpoints": {EGO_MANY: {"pfad": "gibt/es/nicht/last.pt", "sha256": "1" * 64}}, "code_sha256": {"x": "y"},
             "daten_sha256": {"val": "v" * 64, "train": "t" * 64}, "referenz": {"datei": "x", "stamp_id": "y"}}
    (folder / "lauf_ego.json").write_text(json.dumps(stamp), encoding="utf-8")
    (folder / "teile" / "ego").mkdir(parents=True)
    for index in range(5):
        scene = _side_scene(index, rng, models)
        scene["meta"] = np.array(json.dumps({**json.loads(str(scene["meta"])), "stamp": "s3"}))
        for name, samples in models:
            scene[f"{name}|streuung_m"] = (np.full(3, np.nan) if samples == 1 else rng.uniform(0.05, 0.5, 3)).astype(np.float32)
            scene[f"{name}|wand"] = (rng.uniform(size=(samples, 3)) < 0.3).astype(np.float32)
        np.savez_compressed(folder / "teile" / "ego" / f"szene_{index:04d}.npz", **scene)
    report.main(["--output-dir", str(folder), "--referenz", str(folder / "fehlt"), "--kein-pdf", "--draws", "200"])
    return json.loads((folder / "endtabelle.json").read_text(encoding="utf-8")), report.load(folder)


def test_paired_difference_is_the_bootstrap_of_the_difference_per_person(tmp_path):
    result, data = _ego_report(tmp_path)
    (paired,) = result["gepaart"]
    assert (paired["a"], paired["b"]) == ("ego_voraus_k20", "ego_a_k20")
    blocks = report.Blocks(data, 20, 200, 42)
    block = report.Summary(data, blocks).block
    first, second = data["values"][EGO_MANY], data["values"][EGO_PLAIN]

    def per_person(entry, measure):
        ade, spread = entry["ade_m"].astype(float).mean(0), entry["streuung_m"].astype(float)
        return {"ade_k1": 100 * ade, "es_k1": 100 * (ade - 0.5 * spread), "streuung": 100 * spread,
                "wand": 100 * entry["wand"].astype(float).mean(0)}[measure]

    for measure in ("ade_k1", "es_k1", "streuung", "wand"):
        point, draws = blocks.mean(per_person(first, measure) - per_person(second, measure), block)
        assert paired["masse"][measure]["wert"] == pytest.approx(point)
        assert paired["masse"][measure]["bereich"] == pytest.approx(list(np.quantile(draws, [0.025, 0.975])))
    side = result["masse"]
    assert paired["masse"]["paar_kontakt"]["wert"] == pytest.approx(
        side["ego_voraus_k20"]["paar_kontakt"]["wert"] - side["ego_a_k20"]["paar_kontakt"]["wert"])


def test_contact_is_marked_only_where_the_rule_aims_at_it(tmp_path):
    _ego_report(tmp_path)
    lines = (tmp_path / "ERGEBNIS.md").read_text(encoding="utf-8").splitlines()
    behaviour = lines[lines.index("## Verhalten"):lines.index("## Gegenbegegnungen und Seitenwahl")]
    marked, plain = ([line.count("†") for line in behaviour if line.startswith(f"| {name} |")] for name in
                     ("Ego-MoFlow (20 Welten)", "CAT-K A ohne Vorausschau (20 Welten)"))
    assert marked == [2] and plain == [0]  # Kontakt und Gegenbegegnungen mit Kontakt
    assert any(line.startswith("† Ziel der Regel, kein unabhängiges Prüfmaß") for line in behaviour)
    assert any("Gepaarte Unterschiede" in line for line in lines)


def test_reading_uses_the_thresholds_fixed_beforehand():
    def entry(value, low, high):
        return {"wert": value, "bereich": [low, high]}

    # Werte der 20 Welten auf den 125 Szenen (welten/ergebnis.md, 11.12.2026)
    paired = {"es_k1": entry(0.2, -0.3, 0.8), "ade_k1": entry(-2.8, -3.4, -1.9), "wand": entry(1.79, 1.27, 2.28)}
    assert report.reading(paired, 4.36) == {"energy_score": "gleich gut", "ade": "nicht auffällig", "wand": "auffällig",
                                            "wand_11_12": "auffällig", "wand_21_12": "nicht auffällig"}
    # Marke vom 24.12. am Wert bis 4,00 m, die beiden älteren am früheren Bereich bis 4,25 m
    assert report.reading(paired, 0.9, (entry(2.1, 1.0, 3.0), 1.3)) == {
        "energy_score": "gleich gut", "ade": "nicht auffällig", "wand": "nicht auffällig",
        "wand_11_12": "nicht auffällig", "wand_21_12": "auffällig"}
    assert report.reading(paired, 1.0)["wand"] == "nicht auffällig"  # auffällig erst über 1 %
    paired.update(es_k1=entry(1.4, 0.2, 2.6), ade_k1=entry(3.0, 2.0, 4.0), wand=entry(2.0, 1.0, 3.0))
    assert report.reading(paired, 1.9) == {"energy_score": "schlechter", "ade": "auffällig", "wand": "auffällig",
                                           "wand_11_12": "nicht auffällig", "wand_21_12": "auffällig"}
    paired["es_k1"] = entry(-1.4, -2.9, 0.1)
    assert report.reading(paired, None)["energy_score"] == "unklar"
    assert report.signed(entry(0.2, -0.3, 0.8), 1) == "+0,2 (−0,3 bis +0,8)" and report.signed(None, 1) == "–"
    assert report.signed(entry(-0.02, -0.04, 0.03), 1) == "0,0 (0,0 bis 0,0)"


def test_wall_counts_only_up_to_the_end_of_the_walls():
    """Bis |x| = 4,00 m: Wer erst im Streifen dahinter seitlich ausschert, zählt nicht, bei 4,25 m dagegen schon."""
    from model_comparison.endtabelle_run import WALL_LIMIT_M, shorten
    from moflow_objectives.losses import wall_crossing

    boxes = torch.tensor([[-4.25, 4.25, 0.0, 0.2, 2.8, 3.0]])
    short = shorten(boxes, WALL_LIMIT_M)
    assert short.tolist()[0][:2] == [-4.0, 4.0] and torch.equal(short[:, 2:], boxes[:, 2:])
    assert boxes[0, 0] == -4.25  # die Vorlage bleibt
    assert torch.isnan(shorten(torch.full((1, 6), float("nan")), WALL_LIMIT_M)).all()
    # Personen: im Gang hinter der Wand, nur im Streifen, genau am Wandende, immer im Gang
    anchor = torch.tensor([[[3.0, 0.5], [3.0, 0.5], [3.0, 0.5], [-3.0, 1.5]]])
    target = torch.tensor([[[3.5, -0.1], [4.1, -0.1], [4.0, -0.1], [-4.1, 1.5]]])
    relative = (target - anchor)[:, None, :, None]
    cohort = torch.ones(1, 4, dtype=torch.bool)
    assert wall_crossing(relative, anchor, cohort, short)[0, 0].tolist() == [True, False, True, False]
    assert wall_crossing(relative, anchor, cohort, boxes)[0, 0].tolist() == [True, True, True, False]


def test_wall_supplement_replaces_the_old_range_and_keeps_it_as_a_control(tmp_path):
    _ego_report(tmp_path)
    before = report.load(tmp_path)
    assert before["wand_m"] == 4.25 and "wand_425" not in before["values"][EGO_MANY]
    assert "wandmarke" not in json.loads((tmp_path / "endtabelle.json").read_text(encoding="utf-8"))
    target = tmp_path / report.WALL_EXTRA / "ego"
    target.mkdir(parents=True)
    names = list(before["values"])
    for index in range(5):
        with np.load(tmp_path / "teile" / "ego" / f"szene_{index:04d}.npz") as handle:
            fewer = {f"{name}|wand": handle[f"{name}|wand"] * (np.arange(3) > 0) for name in names}
            np.savez_compressed(target / f"szene_{index:04d}.npz", stamp=np.array("s3"), r_person=handle["r_person"], **fewer)
    after = report.load(tmp_path)
    assert after["wand_m"] == 4.0 and after["wand_nachtrag"]
    for name in names:
        old, new = after["values"][name]["wand_425"], after["values"][name]["wand"]
        assert np.array_equal(old, before["values"][name]["wand"])
        assert (new <= old).all() and np.array_equal(new, old * (np.arange(old.shape[1]) % 3 > 0))
    report.main(["--output-dir", str(tmp_path), "--referenz", str(tmp_path / "fehlt"), "--kein-pdf", "--draws", "50"])
    result = json.loads((tmp_path / "endtabelle.json").read_text(encoding="utf-8"))
    mark = result["wandmarke"]
    assert mark["marke_prozent"] == 1.0 and mark["bis_m"] == 4.0
    assert set(mark["ueber"]) | set(mark["unter"]) == set(result["masse"]) - {"echt"}
    assert "**Orientierungsmarke Wand:**" in (tmp_path / "ERGEBNIS.md").read_text(encoding="utf-8")
    np.savez_compressed(target / "szene_0002.npz", stamp=np.array("anders"), r_person=np.arange(3))
    with pytest.raises(SystemExit, match="anderen Lauf"):
        report.load(tmp_path)
    (target / "szene_0002.npz").unlink()
    with pytest.raises(SystemExit, match="fehlt"):
        report.load(tmp_path)


def test_wall_groups_name_the_unsecured_sources():
    def entry(value, low, high):
        return {"wand": {"wert": value, "bereich": [low, high]}}

    groups = report.wall_groups({"echt": entry(0.0, 0.0, 0.0), "a": entry(1.73, 1.46, 2.04), "b": entry(0.81, 0.53, 1.22),
                                 "c": entry(0.45, 0.16, 0.83), "d": {"wand": None}})
    assert groups == {"ueber": ["a"], "unter": ["b", "c"], "offen": ["b"]}


# Modellvergleiche, vor dem test-Lauf festgelegt (25.12.2026) --------------------------------------------------------

SINGLE = {"echt", "cvm", "gru", "agent", "ego_voraus_k1", "ego_a_k1", "ego_alt_k1"}  # Familien mit einer Zukunft


def test_comparisons_are_the_fixed_list():
    """Zahl und Regeln wie in docs/Modellvergleiche_Festlegung_2026-12-25.md; Änderungen gehören zuerst dorthin."""
    known = {key for key, *_ in report.TABLE_FAMILIES}
    single = [(role, first, second, measure) for role, _, first, second, measures in report.COMPARISONS for measure in measures]
    assert [sum(entry[0] == role for entry in single) for role in (report.MAIN, report.EXTRA)] == [25, 22]
    assert len({entry[1:] for entry in single}) == len(single)  # kein Vergleich doppelt
    assert not {(first, second) for _, first, second, _ in single} & set(report.PAIRS)
    for _, first, second, measure in single:
        assert first in known and second in known and first != second and measure in report.COMPARISON_UNITS
        if measure == "ade_k1":  # Kapitel 3.1: ADE nur zwischen Modellen mit gleich vielen Zukünften
            assert (first in SINGLE) == (second in SINGLE)
        if measure == "es_k1":  # bei zwei Modellen mit einer Zukunft wäre er noch einmal der ADE
            assert not (first in SINGLE and second in SINGLE)


def _comparison_report(folder):
    rng = np.random.default_rng(41)
    models = (("echt", 1), ("cvm", 1), ("gru", 1), ("spdiff", 3))
    stamp = {"stamp_id": "s3", "format": "endtabelle_run/v3", "split": "val", "gruppe": "schnell",
             "modelle": [name for name, _ in models], "stride": 1, "model_seed": 42, "kontakt_m": 0.2750649154186249,
             "passage_m": 0.14, "szenen": "f", "indizes": list(range(8)), "h6_seed": H6_SEED, "spdiff": None,
             "checkpoints": {}, "daten_sha256": {"val": "v" * 64, "train": "t" * 64},
             "referenz": {"datei": "x", "stamp_id": "y"}}
    (folder / "lauf_schnell.json").write_text(json.dumps(stamp), encoding="utf-8")
    (folder / "teile" / "schnell").mkdir(parents=True)
    for index in range(8):
        scene = _side_scene(index, rng, models)
        scene["meta"] = np.array(json.dumps({**json.loads(str(scene["meta"])), "stamp": "s3", "aufnahme": "ab"[index % 2]}))
        for name, samples in models:
            scene[f"{name}|streuung_m"] = (np.full(3, np.nan) if samples == 1 else rng.uniform(0.05, 0.5, 3)).astype(np.float32)
        scene["echt|tempo_rel"] = np.array([[1.0, 0.0 if index == 0 else 1.0, np.nan]], dtype=np.float32)
        scene["gru|tempo_rel"] = np.array([[20.0 if index == 1 else 1.0, 1.0, np.nan]], dtype=np.float32)
        np.savez_compressed(folder / "teile" / "schnell" / f"szene_{index:04d}.npz", **scene)
    report.main(["--output-dir", str(folder), "--referenz", str(folder / "fehlt"), "--kein-pdf", "--draws", "200"])
    return json.loads((folder / "endtabelle.json").read_text(encoding="utf-8")), report.load(folder)


def test_model_comparisons_are_paired_per_person_and_recording(tmp_path):
    result, data = _comparison_report(tmp_path)
    found = {(entry["a"], entry["b"], entry["mass"]): entry for entry in result["vergleiche"]}
    assert set(found) == {("gru", "spdiff", "es_k1"), ("cvm", "spdiff", "es_k1"), ("cvm", "gru", "ade_k1")}
    assert found["gru", "spdiff", "es_k1"]["rolle"] == "haupt" and found["cvm", "gru", "ade_k1"]["rolle"] == "ergaenzend"
    blocks = report.Blocks(data, 20, 200, 42)
    block, recording = report.Summary(data, blocks).block, data["record"]["aufnahme"]

    def score(name):  # je Person in cm; bei einer Zukunft gleich dem ADE
        entry = data["values"][name]
        spread = entry["streuung_m"].astype(float)
        return 100 * (entry["ade_m"].astype(float).mean(0) - 0.5 * (0 if len(entry["ade_m"]) == 1 else spread))

    for (first, second, _), entry in found.items():
        gap = score(first) - score(second)
        point, draws = blocks.mean(gap, block)
        assert entry["wert"] == pytest.approx(point) and entry["einheit"] == "cm"
        assert entry["bereich"] == pytest.approx(list(np.quantile(draws, [0.025, 0.975])))
        assert entry["ohne_null"] == (entry["bereich"][0] > 0 or entry["bereich"][1] < 0)
        assert entry["aufnahmen"] == pytest.approx([gap[recording == number].mean() for number in range(2)])
    missing = result["vergleiche_fehlen"]  # fehlende Modelle werden genannt
    assert "agent − spdiff (Energy Score)" in missing and len(missing) + len(found) == 47
    text = (tmp_path / "ERGEBNIS.md").read_text(encoding="utf-8")
    assert "### Hauptvergleiche" in text and "### Ergänzende Vergleiche" in text and "**Noch ohne Werte:**" in text


def test_report_counts_persons_the_direct_tempo_leaves_out(tmp_path):
    result, _ = _comparison_report(tmp_path)
    assert result["umfang"]["tempo_echt_null"] == 1 and result["umfang"]["tempo_gekappt"] == 1
    assert result["umfang"]["mit_tempo"] == 16
    assert "### Direkter Tempovergleich" in (tmp_path / "ERGEBNIS.md").read_text(encoding="utf-8")
