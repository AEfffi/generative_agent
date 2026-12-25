import json
import struct

import numpy as np
import pytest
import yaml

# behavior.py braucht model_comparison (Weltbaukasten, Messung A). Das gibt es nur lokal; auf dem Server
# laufen vor jedem Training dieselben Tests, dort wird diese Datei übersprungen statt den Job abzubrechen.
try:
    from moflow_objectives.behavior import (
        METRICS,
        OUTCOMES,
        Bootstrap,
        Layout,
        choose_alone,
        fitted_velocity,
        frames,
        histogram_median,
        measure_tracks,
        read_scalars,
        reference_pairs,
        settings_diff,
        statistic,
        summarize,
    )
except ImportError as error:
    pytest.skip(f"behavior braucht model_comparison: {error}", allow_module_level=True)

DT = 0.4
STEPS = 12
EPS = np.full(STEPS + 1, 0.05)


def straight(start, velocity, steps=STEPS):
    time = np.arange(steps + 1)[:, None] * DT
    return np.asarray(start, dtype=float) + time * np.asarray(velocity, dtype=float)


def measure(tracks, observed, pairs=np.zeros((0, 2), dtype=int)):
    """``tracks`` [n,T+1,2] als eine Zukunft; Rahmen aus der beobachteten Geschwindigkeit [n,2]."""
    forward, normal, speed = frames(np.asarray(observed, dtype=float))
    tracks = np.asarray(tracks, dtype=float)[None]
    return measure_tracks(tracks, tracks[0, :, 1:], forward, normal, speed, np.asarray(pairs), EPS, 0.2, 0.137, DT)


def test_velocity_uses_only_the_valid_stretch_up_to_the_anchor():
    past = straight([0.0, 0.0], [0.4, 0.0], steps=7)
    past[:3] = [[9.0, 9.0]] * 3  # Unsinn vor einer Lücke darf nicht zählen
    valid = np.ones((1, 8), dtype=bool)
    valid[0, 2] = False
    velocity = fitted_velocity(past[None], valid, DT)
    assert np.allclose(velocity, [[0.4, 0.0]])
    valid[0, 4] = False  # nur noch 3 Punkte bis zum Anker
    assert np.isnan(fitted_velocity(past[None], valid, DT)).all()


def test_straight_walk_standing_and_missing_direction():
    walker = straight([0, 0], [1.0, 0.0])
    stopper = np.repeat([[5.0, 5.0]], STEPS + 1, axis=0)
    values, _ = measure([walker, stopper, walker + [0, 9]], [[1.0, 0.0], [0.5, 0.0], [0.05, 0.0]])

    def value(name, row):
        return float(values[name][0, row])

    assert value("netto_m", 0) == pytest.approx(4.8) and value("weg_m", 0) == pytest.approx(4.8)
    assert value("tempo_rel", 0) == pytest.approx(1.0) and value("seitlich_max_m", 0) == pytest.approx(0.0, abs=1e-6)
    assert value("stillstand_s", 0) == 0.0 and value("endstillstand", 0) == 0.0
    # Bleibt stehen, obwohl sie vorher ging: kein Fortschritt, 4,8 s Stillstand, steht am Ende.
    assert value("netto_m", 1) == 0.0 and value("stillstand_s", 1) == pytest.approx(4.8)
    assert value("endstillstand", 1) == 1.0 and value("tempo_rel", 1) == 0.0
    # Beobachtet unter 0,1 m/s: keine Richtung, also keine Richtungsgrößen, aber Weg und Stillstand zählen.
    assert np.isnan(value("netto_m", 2)) and np.isnan(value("seitlich_max_m", 2)) and np.isnan(value("weicht_aus", 2))
    assert value("weg_m", 2) == pytest.approx(4.8) and np.isnan(value("tempo_rel", 2))


def test_smooth_arc_and_zigzag_are_reported_separately():
    time = np.arange(STEPS + 1)
    arc = straight([0, 0], [1.0, 0.0])
    arc[:, 1] = 0.5 * (time / STEPS) ** 2  # glatter Bogen nach links
    zigzag = straight([0, 0], [1.0, 0.0])
    zigzag[1:, 1] = np.where(time[1:] % 2, 0.04, -0.04)
    values, _ = measure([arc, zigzag], [[1.0, 0.0], [1.0, 0.0]])
    assert values["bogen_m"][0, 0] == pytest.approx(0.5, abs=1e-4) and values["rest_cm"][0, 0] < 0.01
    assert values["rest_cm"][0, 1] > 3.0 and values["bogen_m"][0, 1] < 0.03
    # 0,5 · (4/12)² = 0,056 m liegt als erster Punkt über der Grenze von 5 cm.
    assert values["weicht_aus"][0, 0] == 1.0 and values["ausweichbeginn_s"][0, 0] == pytest.approx(4 * DT)
    assert values["weicht_aus"][0, 1] == 0.0 and np.isnan(values["ausweichbeginn_s"][0, 1])


def test_pair_outcomes_contact_passed_and_open():
    first = straight([-2.4, 0.0], [1.0, 0.0])  # kreuzt den Ursprung bei 2,4 s
    late = straight([0.0, -3.4], [0.0, 1.0])  # 1 s später: vorbei, ohne Kontakt
    same = straight([0.0, -2.4], [0.0, 1.0])  # gleichzeitig: Kontakt
    far = straight([0.0, -9.0], [0.0, 1.0])  # kommt erst nach dem Horizont an: offen
    tracks = [first, late, same, far]
    observed = [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]
    _, outcome = measure(tracks, observed, pairs=[[0, 1], [0, 2], [0, 3]])
    assert [OUTCOMES[code] for code in outcome[0]] == ["abgeschlossen", "kontakt", "offen"]


def test_histogram_median_and_bootstrap_without_resampling():
    rng = np.random.default_rng(0)
    values = rng.normal(1.0, 0.3, size=5000)
    edges = np.linspace(-1, 3, 2001)
    histogram = np.histogram(values, edges)[0][None].astype(float)
    assert histogram_median(histogram, edges)[0] == pytest.approx(np.median(values), abs=2e-3)
    recording = np.arange(len(values)) % 4
    same = Bootstrap(np.ones((3, 4)))  # jede Aufnahme genau einmal: alle Ziehungen gleich der Schätzung
    for kind in ("median", "mean"):
        estimate, draws, per, defined = statistic(kind, values, recording, same, edges)
        assert defined == len(values) and per.shape == (4,)
        assert np.allclose(draws, estimate, atol=2e-3)


def _varint(value):
    out = bytearray()
    while True:
        byte, value = value & 0x7F, value >> 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def _field(number, wire, payload):
    key = _varint(number << 3 | wire)
    return key + (_varint(len(payload)) + payload if wire == 2 else payload)


def test_read_scalars_without_tensorboard(tmp_path):
    def event(step, tag, value):
        inner = _field(1, 2, tag.encode()) + _field(2, 5, struct.pack("<f", value))
        record = _field(1, 1, struct.pack("<d", 1.0)) + _field(2, 0, _varint(step)) + _field(5, 2, _field(1, 2, inner))
        return struct.pack("<Q", len(record)) + b"\0" * 4 + record + b"\0" * 4

    path = tmp_path / "events.out.tfevents.test"
    path.write_bytes(event(3, "train/loss_reg", 0.5) + event(7, "train/objective_kinematic", 0.25))
    assert read_scalars(path) == {"train/loss_reg": [(3, 0.5)], "train/objective_kinematic": [(7, 0.25)]}


def test_settings_diff_ignores_paths_and_names(tmp_path):
    def run(name, kinematic):
        folder = tmp_path / name
        folder.mkdir()
        info = {"variant": {"name": name}, "objective": {"kinematic_weight": kinematic}, "loss_weights": {"reg": 1.0},
                "epochs": 16, "lr": 3e-5, "seed": 42, "batch_size": 2, "data": {"sha256": {"train": "a"}},
                "calibration": {"sha256": "c"}, "init_checkpoint": {"sha256": "i", "step": 1},
                "fm_juelich_arguments": ["--cfg", f"/x/{name}.yml", "--exp", name, "--epochs", "16", "--tied_noise"]}
        (folder / "objective_run.json").write_text(json.dumps(info), encoding="utf-8")
        config = {"OBJECTIVE": {"kinematic_weight": kinematic}, "cfg_dir": f"/x/{name}", "tag": name}
        (folder / f"teacher_{name}_updated.yml").write_text(yaml.safe_dump(config), encoding="utf-8")
        return folder

    diff = settings_diff(run("F3", 0.07), run("F4", 0.21))
    assert {entry["schluessel"] for entry in diff["laufprotokoll"]} == {"variante.name", "ziel.kinematic_weight"}
    assert [entry["schluessel"] for entry in diff["konfiguration"]] == ["OBJECTIVE.kinematic_weight"]


def test_reference_pairs_same_checkpoint_or_fixed_reference():
    sources = [{"name": f"{variant}:{checkpoint}", "variante": variant, "checkpoint": checkpoint}
               for variant in ("F3", "F4") for checkpoint in ("checkpoint_best_avg", "checkpoint_last")]
    assert reference_pairs(None, sources) == {}
    assert reference_pairs("F3", sources) == {"F4:checkpoint_best_avg": "F3:checkpoint_best_avg",
                                              "F4:checkpoint_last": "F3:checkpoint_last"}
    assert reference_pairs("F3:checkpoint_last", sources) == {"F3:checkpoint_best_avg": "F3:checkpoint_last",
                                                              "F4:checkpoint_best_avg": "F3:checkpoint_last",
                                                              "F4:checkpoint_last": "F3:checkpoint_last"}
    with pytest.raises(SystemExit):
        reference_pairs("F3:checkpoint_best", sources)
    with pytest.raises(SystemExit):
        reference_pairs("V3", sources[2:])


def tiny_layout(recordings=3, per=4):
    persons = recordings * per
    owner = np.repeat(np.arange(recordings), per)
    person = {"aufnahme": owner, "szene": owner.copy(), "vorwaerts": np.tile([1.0, 0.0], (persons, 1)),
              "links": np.tile([0.0, 1.0], (persons, 1)), "tempo_beobachtet_mps": np.linspace(0.5, 1.5, persons),
              "naechster_m": np.linspace(0.5, 3.0, persons), "konflikte": np.tile([1, 1, 0, 0], recordings)}
    first = np.arange(recordings) * per
    pair = {"aufnahme": np.arange(recordings), "szene": np.arange(recordings), "art": np.zeros(recordings, np.int8),
            "a": first, "b": first + 1, "ttc_s": np.full(recordings, 2.0)}
    layout = Layout(scenes=[{"index": 10 + r} for r in range(recordings)], recordings=[f"r{r}" for r in range(recordings)],
                    rows=[np.arange(2, 2 + per) for _ in range(recordings)], offsets=np.arange(recordings + 1) * per,
                    pairs=[np.array([[0, 1]]) for _ in range(recordings)], person=person, pair=pair, truth=[],
                    anchors=[], pasts=[], context=[], eps=EPS, eps_source="", plots=[])
    layout.alone = choose_alone(layout)
    return layout


def test_reaction_to_b_and_closer_to_real():
    layout = tiny_layout()
    assert layout.alone["a"].tolist() == [0, 4, 8]
    assert layout.alone["b_zeile"].tolist() == [3, 3, 3]  # Agentenzeile von B, nicht Kohortenindex

    def source(samples, bogen, alone=None):
        values = {f"werte_{name}": np.full((samples, 12), 0.5) for name in METRICS}
        values["werte_bogen_m"] = np.full((samples, 12), bogen)
        values["ausgang"] = np.ones((samples, 3), dtype=np.int8)
        if alone is not None:
            values |= {f"allein_{name}": np.full((samples, 3), 0.5) for name in ("seitlich_max_m", "netto_m",
                                                                                  "stillstand_s", "tempo_rel")}
            values["allein_bogen_m"] = np.full((samples, 3), alone)
        return values

    data = {"echt": source(1, 0.3), "F3": source(2, 0.1, alone=0.1), "F4": source(2, 0.2, alone=0.05)}
    summary = summarize(data, layout, Bootstrap(np.ones((1, 3))), {"F4": "F3"})
    rows = {(row["gruppe"], row["kennzahl"], row["quelle"]): row for row in summary["zeilen"]}
    diffs = {(row["gruppe"], row["kennzahl"]): row for row in summary["differenzen"]}
    walking = diffs[("gehend", "bogen_m")]
    assert walking["differenz"] == pytest.approx(0.1)
    assert walking["naeher_an_echt"]["differenz"] == pytest.approx(-0.1)  # 0,2 liegt näher an 0,3 als 0,1
    assert walking["naeher_an_echt"]["aufnahmen_naeher"] == 3
    assert rows[("reaktion_auf_b", "bogen_m", "F3")]["schaetzung"] == pytest.approx(0.0, abs=1e-6)
    assert rows[("reaktion_auf_b", "bogen_m", "F4")]["schaetzung"] == pytest.approx(0.15, abs=1e-6)
    assert diffs[("reaktion_auf_b", "bogen_m")]["differenz"] == pytest.approx(0.15, abs=1e-6)
    assert "naeher_an_echt" not in diffs[("reaktion_auf_b", "bogen_m")]  # kein echtes Gegenstück
    assert ("reaktion_auf_b", "bogen_m", "echt") not in rows
    assert summary["gruppen"]["gegenprobe_paare"] == 3
