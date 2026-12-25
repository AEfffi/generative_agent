import numpy as np

from model_comparison.real_distances import (
    closest_approach,
    cluster_rate,
    density_classes,
    nearest,
    pair_kinds,
    person_hits,
)


def test_crossing_between_points_counts_as_contact():
    # Zwei Personen tauschen in einem Zeitschritt die Plätze: an den Punkten 2 m Abstand, dazwischen 0.
    paths = np.array([[[-1.0, 0.0], [1.0, 0.0]], [[1.0, 0.0], [-1.0, 0.0]]])
    minimum = closest_approach(paths)
    assert np.isclose(minimum[0, 1], 0.0) and np.isclose(minimum[1, 0], 0.0)


def test_parallel_walkers_keep_their_offset():
    line = np.stack([np.linspace(0, 4, 13), np.zeros(13)], axis=-1)
    paths = np.stack([line, line + [0.0, 0.7]])
    assert np.isclose(closest_approach(paths)[0, 1], 0.7)


def test_passing_side_by_side_uses_true_minimum():
    # Gegenläufig mit 0,3 m Versatz, Begegnung mitten im Abschnitt.
    paths = np.array([[[-1.0, 0.0], [1.0, 0.0]], [[1.0, 0.3], [-1.0, 0.3]]])
    assert np.isclose(closest_approach(paths)[0, 1], 0.3)


def test_standing_pair_has_constant_distance():
    paths = np.array([[[0.0, 0.0]] * 4, [[0.5, 0.0]] * 4])
    assert np.isclose(closest_approach(paths)[0, 1], 0.5)


def test_pair_kinds():
    velocity = np.array([[1.0, 0.0], [-1.0, 0.0], [0.9, 0.1], [0.0, 0.0]])
    kinds = pair_kinds(velocity)
    assert kinds[0, 1] == "gegenläufig" and kinds[0, 2] == "gleichläufig"
    assert kinds[0, 3] == "stehend" and kinds[3, 1] == "stehend"


def test_person_hits_ignores_preexisting_contact_and_disallowed_pairs():
    start = np.array([[0.0, 1.0, 0.2], [1.0, 0.0, 1.0], [0.2, 1.0, 0.0]])
    minimum = np.array([[0.0, 0.1, 0.1], [0.1, 0.0, 1.0], [0.1, 1.0, 0.0]])
    allowed = np.ones((3, 3), dtype=bool)
    # 0 und 1 starten 1 m entfernt und kommen auf 0,1 m: Treffer. 0 und 2 waren schon 0,2 m nah: kein Treffer.
    assert person_hits(minimum, start, 0.3, allowed).tolist() == [True, True, False]
    allowed[0, 1] = allowed[1, 0] = False
    assert person_hits(minimum, start, 0.3, allowed).tolist() == [False, False, False]


def test_nearest_skips_self_and_reports_inf_without_partner():
    minimum = np.array([[0.0, 0.4], [0.4, 0.0]])
    assert nearest(minimum, np.ones((2, 2), dtype=bool)).tolist() == [0.4, 0.4]
    assert np.isinf(nearest(minimum, np.zeros((2, 2), dtype=bool))).all()


def test_density_classes_split_rest_at_median():
    labels, names = density_classes(np.array([2, 5, 10, 20, 30, 40]))
    assert labels.tolist() == ["dünn", "dünn", "mittel", "mittel", "dicht", "dicht"]
    assert "25" in names["mittel"]


def test_cluster_rate_pools_counts():
    rate, interval = cluster_rate(np.array([1.0, 0.0, 3.0]), np.array([10.0, 10.0, 10.0]),
                                  np.array(["a", "b", "c"]), np.random.default_rng(0))
    assert np.isclose(rate, 4 / 30)
    assert interval is not None and interval[0] <= rate <= interval[1]
