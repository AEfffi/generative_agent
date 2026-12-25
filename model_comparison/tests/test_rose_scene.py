"""Nachbarrosen über mehrere Zeitschritte: Rechenbausteine, Zielpersonensuche und Zeichnen (ohne große Modelle)."""
import csv
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from model_comparison import rose_scene_draw as draw
from model_comparison.explain_t1_run import interventions
from model_comparison.rose_scene_run import (directions, frozen_noise, gradients_path, inside, main as run_roses,
                                             suggestions, window)
from model_comparison.tests.test_explain import HORIZON, fixture

BAND = SimpleNamespace(x_min=-4.25, x_max=4.25, width_m=3.0)
RECORDING = "bot-300-065-065"  # 3,0 m breiter Gang


def test_directions_start_at_plus_x_and_are_evenly_spaced_unit_vectors():
    grid = directions(24)
    assert grid.shape == (24, 2) and np.allclose(np.linalg.norm(grid, axis=1), 1.0)
    assert grid[0].tolist() == [1.0, 0.0] and grid[6].tolist() == [0.0, 1.0] and grid[12].tolist() == [-1.0, 0.0]
    angles = np.degrees(np.arctan2(grid[:, 1], grid[:, 0])) % 360
    assert np.allclose(np.diff(angles), 15.0)


@pytest.mark.parametrize("option", [["--verschiebungen", "nan"], ["--verschiebungen", "-0.1"],
                                    ["--verschiebungen", "0.1", "0.1"], ["--richtungen", "0"]])
def test_invalid_push_grid_is_rejected_before_loading_models(option, capsys):
    with pytest.raises(SystemExit) as error:
        run_roses(["--modelle", "gru", "--szene", "103", *option])
    assert error.value.code == 2
    assert option[0] in capsys.readouterr().err


def test_frozen_noise_follows_the_person_not_the_row():
    reference = torch.randn((2, 1, 2, 4))  # Bezugsszene: Personen 10 und 11
    rows = {10: reference[:, :, 0].clone(), 11: reference[:, :, 1].clone()}
    first = frozen_noise(torch.zeros((2, 1, 3, 4)), np.array([10, 11, 12]), rows, (42, 7))
    assert torch.equal(first[:, :, :2], reference) and set(rows) == {10, 11, 12}
    assert float(first[:, :, 2].abs().sum()) > 0  # die neue Person 12 bekommt eine eigene feste Zeile
    # andere Reihenfolge, dazu noch eine neue Person: jede behält ihre Zeile
    again = frozen_noise(torch.zeros((2, 1, 3, 4)), np.array([12, 99, 10]), rows, (42, 7))
    assert torch.equal(again[:, :, 0], first[:, :, 2]) and torch.equal(again[:, :, 2], reference[:, :, 0])
    once_more = frozen_noise(torch.zeros((2, 1, 1, 4)), np.array([99]), {}, (42, 7))
    assert torch.equal(again[:, :, 1], once_more[:, :, 0])  # hängt nur an Salz und Personennummer
    assert not torch.equal(once_more, frozen_noise(torch.zeros((2, 1, 1, 4)), np.array([99]), {}, (42, 8)))
    with pytest.raises(ValueError):
        frozen_noise(torch.zeros((2, 1, 2, 4)), np.array([1, 2, 3]), rows, (42, 7))


def test_jacobian_of_the_whole_path_predicts_tiny_pushes_at_every_step():
    adapter, batches, noise = fixture("gru")
    position0 = adapter.setup(batches, noise, 0, 0, "aufnahme")
    target, senders, shift = 0, np.array([1, 2]), 1e-6
    base, weights, jacobian = gradients_path(adapter, position0, target)  # J: [Schritt, Δx/Δy, Person, Punkt, x/y]
    assert jacobian.shape[0] == HORIZON and weights.shape[0] == HORIZON
    grid = directions(8)
    result = interventions(adapter, position0, base, np.array([target]), senders, grid, (shift,))
    rigid = jacobian.sum(axis=3)  # starre Verschiebung: Summe über die Punkte
    for slot, sender in enumerate(senders):
        for step in range(HORIZON):
            measured = result["schub"][0, slot, :, 0, step] / shift  # [Richtung, Δx/Δy]
            expected = grid @ rigid[step, :, sender].T
            assert measured == pytest.approx(expected, rel=2e-3, abs=2e-6)


def scene(start: int, people: dict[int, callable], recording: str = RECORDING) -> dict:
    """Rohszene wie in bi2009: 8 beobachtete Punkte je Person, Anker im Bild ``start + 7``."""
    ids = np.array(sorted(people))
    track = np.stack([[people[person](start + k) for k in range(8)] for person in ids]).astype(np.float64)
    return {"recording_name": recording, "agent_ids": ids, "past_valid_mask": np.ones((len(ids), 8), dtype=bool),
            "obs_traj": track}


def walker(x0: float, y: float, step: float):
    return lambda frame: (x0 + step * frame, y)


def test_window_and_suggestions_keep_only_targets_that_stay_inside_the_corridor():
    crowd = {person: walker(-1.0 + 0.6 * (person - 20), 0.8 + 0.3 * (person % 2), 0.0) for person in range(20, 25)}
    people = {7: walker(-3.5, 1.5, 0.4),  # geht 1 m/s mitten durch den Gang
              8: walker(1.0, 1.5, 0.4),  # ist schon zu nah am Gangende
              9: walker(4.0, 2.6, -0.4),  # kommt Person 7 entgegen
              10: walker(-2.0, 1.2, 0.4), **crowd}  # geht 1,5 m vor Person 7 her
    scenes = [scene(start, people) for start in range(6)]
    assert window(scenes, 2, 7, 10) == (0, 5) and window(scenes, 2, 7, 3) == (0, 2)
    found = suggestions(scenes, {"3.0": BAND}, frames=4, margin=0.5, dt=0.4)
    persons = [entry["person"] for entry in found]
    assert 7 in persons and 8 not in persons and not any(person in crowd for person in persons)  # Stehende gehen nicht
    best = found[persons.index(7)]
    assert best["tempo_mps"] == pytest.approx(1.0) and 4 <= best["nah"] <= 10 and best["entgegen"] > 0
    sparse = suggestions([scene(start, {7: people[7], 9: people[9]}) for start in range(6)], {"3.0": BAND},
                         frames=4, margin=0.5, dt=0.4)
    assert sparse == []  # zu wenige Personen um Z
    assert inside(np.array([[3.7, 1.0], [3.8, 1.0], [1.0, -0.1]]), BAND, 0.5).tolist() == [True, False, False]


# Zeichnen -------------------------------------------------------------------------------------

def test_linear_response_gives_a_rose_equal_to_the_gradient():
    grid = directions(24)
    matrix = np.array([[0.04, 0.01], [-0.02, 0.03]])
    shift, axis = 0.3, 0.4
    rose = draw.make_rose(grid @ matrix.T * shift, grid, matrix, shift, axis, removal=0.01)
    assert rose.r == pytest.approx(rose.gradient, abs=1e-12)
    assert rose.hits("plus") and rose.hits("minus") and rose.line_ratio == pytest.approx(1.0)
    assert rose.plus[1] == pytest.approx(rose.minus[1]) == pytest.approx(rose.gradient_arrow[1], rel=1e-4)
    assert np.cos(rose.plus[0] - axis) > 0 > np.cos(rose.minus[0] - axis)
    assert rose.strength("schub") == rose.peak and rose.strength("weg") == 0.01
    assert rose.strength("gradient") == pytest.approx(shift * np.linalg.svd(matrix, compute_uv=False)[0])


@pytest.mark.parametrize("count", [6, 12])
def test_sparse_directions_recover_resolvable_harmonics(count):
    grid = directions(count)
    angles = np.arctan2(grid[:, 1], grid[:, 0])
    harmonic = (count - 1) // 2
    vectors = np.column_stack([np.cos(harmonic * angles), np.zeros(count)])
    rose = draw.make_rose(vectors, grid, np.eye(2), shift=0.1, axis=0.0, removal=0.0)
    assert rose.r == pytest.approx(np.abs(np.cos(harmonic * rose.theta)), abs=1e-12)


def test_rose_size_grows_with_the_square_root_and_is_capped():
    style = draw.Stil(rose_m=0.2, rose_max_m=0.5)
    assert draw.radius_of(0.005, 0.005, style) == pytest.approx(0.2)
    assert draw.radius_of(0.02, 0.005, style) == pytest.approx(0.4)  # 4-mal so stark = doppelt so groß
    assert draw.radius_of(1.0, 0.005, style) == pytest.approx(0.5)  # Deckel
    linear = draw.Stil(rose_m=0.2, groesse="linear")
    assert draw.radius_of(0.02, 0.005, linear) == pytest.approx(0.8)
    assert [draw.nice(value) for value in (0.0069, 0.0123, 0.0016, 0.03)] == pytest.approx([0.005, 0.01, 0.002, 0.02])


def write_run(folder, frames=(5, 6)):
    """Kleiner Lauf im Format von ``rose_scene_run`` (ein Modell, 4 Personen, Ziel 0) zum Zeichnen."""
    grid, shifts = directions(24), np.array([0.1, 0.3])
    rng = np.random.default_rng(3)
    matrices = rng.normal(scale=0.02, size=(3, 2, 2))
    (folder / "teile" / "gru").mkdir(parents=True)
    (folder / "lauf.json").write_text(json.dumps({"von": frames[0], "bis": frames[-1], "bezug": frames[0]}))
    for number in frames:
        past = np.stack([np.stack([[-2.0 + 0.4 * (k + number), 1.5] for k in range(8)]),
                         np.stack([[-0.5 + 0.4 * (k + number), 1.0] for k in range(8)]),
                         np.stack([[2.5 - 0.4 * (k + number), 2.0] for k in range(8)]),
                         np.stack([[9.0, 1.0]] * 8)])  # weit weg, außerhalb des Bildes
        anchor = past[:, -1]
        steps = np.arange(1, 13)[None, :, None] * np.array([0.4, 0.0])
        push = np.einsum("sij,dj,l->sdli", matrices, grid, shifts)[:, :, :, None, :] * (1 + np.arange(12) / 12)[:, None]
        push = push + 0.2 * np.abs(push)  # etwas Nichtlinearität: näher und weiter nicht gleich
        data = {"ids": np.array([40, 41, 42, 43]), "ziel": np.array(0), "ziel_id": np.array(40),
                "sender": np.array([1, 2, 3]), "sender_id": np.array([41, 42, 43]),
                "abstand_m": np.linalg.norm(anchor[1:] - anchor[0], axis=1), "rang": np.arange(3),
                "begegnung": np.array([-1, 1, -1], dtype=np.int8), "h6": np.array([True, True, False]),
                "beobachtet": past.astype(np.float32), "gueltig": np.ones((4, 8), dtype=bool),
                "zukunft_echt": (anchor[:, None] + steps).astype(np.float32), "zukunft_gueltig": np.ones((4, 12), bool),
                "vorhersage": (anchor[:, None] + steps * 0.95).astype(np.float32),
                "weg": rng.normal(scale=0.01, size=(3, 12, 2)).astype(np.float32), "schub": push.astype(np.float32),
                "jacobi": np.broadcast_to(np.transpose(matrices, (1, 0, 2))[None], (12, 2, 3, 2)).astype(np.float32),
                "gewicht": np.arange(36, dtype=np.float32).reshape(12, 3) / 100, "richtungen": grid, "verschiebungen_m": shifts,
                "waende": np.array([[[-4.25, 0.0], [4.25, 0.0]], [[-4.25, 3.0], [4.25, 3.0]]], np.float32),
                "waende_gueltig": np.array([True, True]),
                "meta": np.array(json.dumps({"index": number, "aufnahme": RECORDING}))}
        np.savez_compressed(folder / "teile" / "gru" / f"bild_{number:04d}.npz", **data)


def test_frame_loads_weights_and_missing_weights_remain_unknown(tmp_path):
    write_run(tmp_path, frames=(5,))
    path = tmp_path / "teile" / "gru" / "bild_0005.npz"
    with np.load(path) as file:
        data = dict(file)
    assert np.array_equal(draw.Frame.load(path, "gru").weights, data.pop("gewicht"))
    np.savez(path, **data)
    frame = draw.Frame.load(path, "gru")
    assert frame.weights.shape == (12, 3) and np.isnan(frame.weights).all()
    for invalid in (0, 13):
        with pytest.raises(ValueError, match="Vorhersageschritt"):
            frame.roses("linie", 0.1, invalid, 8)


def test_top_selection_and_all_outputs_are_drawn(tmp_path, capsys):
    write_run(tmp_path)
    _, run = draw.load_run(tmp_path, None)
    frame = run["gru"][5]
    roses = frame.roses("linie", 0.3, 1, 8)
    order = frame.top(roses, draw.Stil(top=2))
    peaks = [rose.peak for rose in roses]
    assert order == list(np.argsort(peaks)[::-1][:2])
    assert frame.top(roses, draw.Stil(messgrenze_m=1.0)) == []  # nichts über einer hohen Messgrenze
    draw.main([str(tmp_path), "--bild", "5", "--gif", "--gif-weiten", "6", "--einzeln", "5", "--zahlen", "--fps", "2"])
    made = sorted(path.name for path in (tmp_path / "bilder").iterdir())
    assert made == ["einzeln_szene_0005_linie_30cm_t1.png", "szene_0005_linie_30cm_t1.png", "weiten_szene_0006_linie_t1.gif",
                    "zahlen_linie_t1.csv", "zeit_linie_30cm_t1.gif"]
    with (tmp_path / "bilder" / "zahlen_linie_t1.csv").open(encoding="utf-8", newline="") as table:
        rows = list(csv.DictReader(table, delimiter=";"))
    assert len(rows) == 2 * 2 * 3  # Bilder × Weiten × Personen
    measured = np.linalg.norm(frame.push[0, :, 0, 0], axis=-1).max()
    assert float(rows[0]["maximum_messpunkte_mm"]) == pytest.approx(1000 * measured, abs=0.00005)
    assert "Bezugsstärke" in capsys.readouterr().out


def test_arrows_take_the_strongest_valid_direction_per_half():
    theta = np.array([0.0, np.pi / 2, np.pi, -np.pi / 2])  # Achse 0: nur 0° ist „näher“, 90° zählt zu „weiter“
    arrows = draw.Arrows(axis=0.0, theta=theta, r=np.array([4.0, 1.0, 2.0, 1.5]) / 1000,
                         gradient=np.array([3.0, 0.5, 3.0, 0.5]) / 1000, valid=np.ones(4, bool), removal=0.0, shift=0.3)
    assert arrows.real("plus") == pytest.approx((0.0, 0.004)) and arrows.real("minus") == pytest.approx((np.pi, 0.002))
    assert arrows.hits("plus") and arrows.hits("minus") and arrows.line_ratio == pytest.approx(2.0)
    assert arrows.mean("minus") == pytest.approx((0.0015, 0.0013333333))
    blocked = replace_valid(arrows, [True, True, False, True])  # die stärkste Weiter-Richtung fällt weg
    assert blocked.real("minus") == pytest.approx((-np.pi / 2, 0.0015)) and blocked.line_ratio == pytest.approx(4.0 / 1.5)
    # Der Gradient wird abgelesen und weicht nicht aus (Regel R1): Er zeigt weiter nach 180°, ist dort aber ungültig,
    # also wird die Hälfte nicht bewertet, statt ihn auf eine Ersatzrichtung zu legen
    assert blocked.grad("minus") == pytest.approx((np.pi, 0.003)) and not blocked.grad_valid("minus")
    assert not blocked.judged("minus") and not blocked.hits("minus") and blocked.judged("plus")
    assert blocked.longest == pytest.approx(0.004)
    nothing = replace_valid(arrows, [False, True, True, True])
    assert nothing.real("plus") is None and not nothing.complete and not nothing.hits("plus")


def replace_valid(arrows, valid):
    return replace(arrows, valid=np.array(valid))


def test_valid_directions_block_pushes_into_people_and_walls_only_where_it_gets_tighter(tmp_path):
    write_run(tmp_path, frames=(5,))
    frame = draw.Frame.load(tmp_path / "teile" / "gru" / "bild_0005.npz", "gru")
    frame.past = np.stack([np.tile(point, (8, 1)) for point in
                           ([0.0, 1.5], [-0.5, 1.5], [2.0, 2.9], [9.0, 0.1])])  # Z, dann die drei Sender, alle stehend
    frame.cache.clear()
    people, wall = frame.blocked(0.3)
    degrees = np.round(np.degrees(np.arctan2(frame.directions[:, 1], frame.directions[:, 0]))).astype(int) % 360
    # Sender 0 steht 0,5 m hinter Z: nur 0° und ±15° bringen ihn näher als 0,275 m an Z (30° landet bei 0,283 m)
    assert sorted(degrees[people[0]]) == [0, 15, 345] and not wall[0].any()
    # Sender 1 steht schon 10 cm vor der Wand: verboten ist nur, was enger wird (jeder Schub mit Anteil nach oben)
    assert sorted(degrees[wall[1]]) == list(range(15, 180, 15)) and not people[1].any()
    # Sender 2 steht hinter dem Gangende (keine Wand in x): alles gültig, auch der Schub unter y = 0
    assert frame.valid_directions(0.3)[2].all()
    arrows = frame.arrows("linie", 0.3, 1)[0]
    near = draw.wrap(arrows.theta[arrows.pick("plus")] - arrows.axis)
    assert len(near) == 11 - 3 and np.all(np.abs(near) >= np.radians(30) - 1e-9)  # näher-Hälfte ohne die drei
    assert arrows.real("plus")[1] == pytest.approx(np.linalg.norm(frame.push[0, arrows.pick("plus"), 1, 0], axis=-1).max())


def test_arrow_mode_draws_scene_and_time_gif_under_own_names(tmp_path, capsys):
    write_run(tmp_path)
    draw.main([str(tmp_path), "--bild", "5", "--gif", "--nur-pfeile", "--fps", "2"])
    made = sorted(path.name for path in (tmp_path / "bilder").iterdir())
    assert made == ["szene_0005_linie_30cm_t1_pfeile.png", "zeit_linie_30cm_t1_pfeile.gif"]
    assert "Bezugsstärke der Pfeile" in capsys.readouterr().out
    draw.main([str(tmp_path), "--bild", "6", "--nur-pfeile", "--gewicht"])  # Skizze mit Gewicht/Attention als Linie
    assert (tmp_path / "bilder" / "szene_0006_linie_30cm_t1_pfeile_gewicht.png").is_file()
