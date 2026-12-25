"""Nachbarränge bei festem Schub, gemeinsamer Richtungsmenge und Messgrenze."""
import csv

import numpy as np
import pytest

from model_comparison.rose_scene_draw import Frame
from model_comparison.rose_scene_rank import compare_scores, frame_scores, main
from model_comparison.tests.test_rose_scene import write_run


def test_frame_scores_use_same_measured_directions_step_and_radius(tmp_path):
    write_run(tmp_path, frames=(5,))
    path = tmp_path / "teile" / "gru" / "bild_0005.npz"
    with np.load(path) as file:
        data = dict(file)
    # Vier Achsrichtungen. Für Sender 0 liegt das kontinuierliche Maximum bei 45°.
    data["richtungen"] = data["richtungen"][::6]
    push = np.zeros_like(data["schub"][:, ::6])
    push[:, :, 0, 1] = 100  # anderer Radius
    push[:, :, 1, 0] = 200  # anderer Zeitpunkt
    push[0, 3, 1, 1] = [0.3, 0.4]
    push[1, 1, 1, 1] = [0.12, 0]
    data["schub"] = push
    data["jacobi"][:] = 0
    data["jacobi"][1, 0, 0] = [1, 1]
    data["jacobi"][1, 1, 1] = [0, 2]
    data["weg"][:, 1] = [[0.06, 0.08], [0, 0.03], [0, 0]]
    data["gewicht"][:] = 0.8
    data["gewicht"][0] = [0.1, 0.2, 0.5]
    data["gewicht"][1] = [0.3, 0.4, 0.1]
    np.savez_compressed(path, **data)
    frame = Frame.load(path, "gru")

    scores = frame_scores(frame, step=2, shift=0.3)

    assert scores["rose"] == pytest.approx([0.5, 0.12, 0.0])
    assert scores["gradient"] == pytest.approx([0.3, 0.6, 0.0])
    assert scores["gewicht"] == pytest.approx([0.2, 0.3, 0.3])
    assert scores["weg"] == pytest.approx([0.1, 0.03, 0.0])
    assert scores["naehe"] == pytest.approx(-frame.distance)


def test_false_positive_below_reference_floor_still_counts_in_ranking():
    predicted = np.array([5.0, 3.0, 2.0, 1.0])
    reference = np.array([0.0, 4.0, 3.0, 2.0])
    result = compare_scores(predicted, reference, floor=1.0)
    assert result["messbar"] == 3
    assert result["top1"] == 0
    assert result["spearman"] == pytest.approx(-0.2)


def test_exact_ties_use_average_ranks_and_independent_top_selection():
    predicted = np.array([3.0, 3.0, 1.0, 0.0])
    reference = np.array([1.0, 3.0, 3.0, 0.0])
    for order in (np.arange(4), np.array([1, 0, 3, 2])):
        result = compare_scores(predicted[order], reference[order], floor=0.5)
        assert result["spearman"] == pytest.approx(0.5)
        assert result["top1"] == pytest.approx(0.25)


def test_measurement_floor_ties_small_responses_and_includes_the_boundary():
    predicted = np.array([3.0, 2.0, 1.0])
    reference = np.array([0.1, 0.9, 1.0])
    result = compare_scores(predicted, reference, floor=1.0)
    assert result["messbar"] == 1
    assert result["spearman"] == pytest.approx(-np.sqrt(3) / 2)
    assert result["top1"] == 0

    unmeasurable = compare_scores(predicted, reference / 2, floor=1.0)
    assert unmeasurable["messbar"] == 0
    assert np.isnan(unmeasurable["top1"])
    assert np.isnan(unmeasurable["spearman"])


def test_missing_model_weights_leave_comparison_undefined():
    result = compare_scores(np.full(3, np.nan), np.array([1.0, 2.0, 3.0]), floor=0.01)
    assert np.isnan(result["spearman"])
    assert np.isnan(result["top1"])


def test_cli_reports_removal_once_per_frame_and_keeps_other_methods_without_weights(tmp_path):
    write_run(tmp_path)
    (tmp_path / "teile" / "student").mkdir()  # ein paralleler Modelllauf hat noch kein Fenster fertig
    path = tmp_path / "teile" / "gru" / "bild_0006.npz"
    with np.load(path) as file:
        data = {key: file[key] for key in file.files if key != "gewicht"}
    np.savez_compressed(path, **data)

    main([str(tmp_path)])

    output = tmp_path / "rangvergleich"
    with (output / "fenster_t1.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter=";"))
    for index in ("5", "6"):
        for method in ("gradient", "gewicht", "naehe"):
            group = [row for row in rows if row["szene"] == index and row["verfahren"] == method]
            removal = [row for row in group if row["referenz"] == "weg"]
            roses = [row for row in group if row["referenz"] == "rose"]
            assert len(removal) == 1 and removal[0]["schub_cm"] == ""
            assert sorted(float(row["schub_cm"]) for row in roses) == [10.0, 30.0]
            if method != "gewicht":
                assert all(np.isfinite(float(row["spearman"])) for row in group)
            elif index == "6":
                assert all(row["spearman"] == row["top1"] == "" for row in group)

    with (output / "nachbarn_t1.csv").open(encoding="utf-8", newline="") as handle:
        people = list(csv.DictReader(handle, delimiter=";"))
    assert len(people) == 2 * 2 * 3  # zwei Fenster, zwei Radien, drei Personen
    assert all(row["gewicht"] == "" and row["rang_gewicht"] == "" for row in people if row["szene"] == "6")
    with (output / "uebersicht_t1.csv").open(encoding="utf-8", newline="") as handle:
        summary = list(csv.DictReader(handle, delimiter=";"))
    assert all(row["fenster"] == "2" for row in summary)
    assert all(row["n_top1"] == ("1" if row["verfahren"] == "gewicht" else "2") for row in summary)
