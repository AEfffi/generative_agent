"""Bausteine von H6 bei t+1 ohne die großen Modelle: Gradient gegen Schub, ganze Bahn, Abgleich, Verteilung."""
import json

import numpy as np
import pytest

from model_comparison import explain_run
from model_comparison.explain_t1_run import DIRECTIONS, assign, gradients_t1, interventions, reference_gaps
from model_comparison.tests.test_explain import HORIZON, fixture


@pytest.mark.parametrize("kind", ["gru", "spdiff"])
def test_gradient_at_t1_predicts_a_tiny_push_in_every_direction(kind):
    adapter, batches, noise = fixture(kind)
    position0 = adapter.setup(batches, noise, 0, 1, "aufnahme")
    targets, senders, shift = np.array([0, 1]), np.array([0, 1, 2]), 1e-6
    base, _, jacobian = gradients_t1(adapter, position0, targets)  # J: [Ziel, Δx/Δy, Person, Punkt, x/y]
    result = interventions(adapter, position0, base, targets, senders, DIRECTIONS[6], (shift,))
    assert float(result["null_m"]) < 1e-12 and result["schub"].shape == (2, 3, 6, 1, HORIZON, 2)
    whole_track = jacobian.sum(axis=3)  # starre Verschiebung der ganzen Bahn: Summe über die Punkte
    for slot, target in enumerate(targets):
        for sender in senders:
            measured = result["schub"][slot, sender, :, 0, 0] / shift  # [Richtung, Δx/Δy] bei t+1
            if sender == target:
                assert np.isnan(measured).all() and np.isnan(result["weg"][slot, sender]).all()
                continue
            expected = DIRECTIONS[6] @ whole_track[slot, :, sender].T  # [Richtung, Δx/Δy]
            assert np.abs(expected).max() > 1e-6  # der Nachbar wirkt schon im nächsten Schritt
            assert measured == pytest.approx(expected, rel=2e-3, abs=2e-6)
    assert np.abs(jacobian[:, :, 2, :2]).max() == 0.0  # ungültige Punkte haben keinen Gradienten


def test_whole_path_agrees_with_the_old_run_at_the_end_and_in_the_mean():
    adapter, batches, noise = fixture("spdiff")
    position0 = adapter.setup(batches, noise, 0, 1, "aufnahme")
    targets, senders, shifts = np.array([0, 2]), np.array([0, 1, 2]), (0.01, 0.1)
    base, _, _ = gradients_t1(adapter, position0, targets)
    new = interventions(adapter, position0, base, targets, senders, DIRECTIONS[5], shifts)
    old = explain_run.interventions(adapter, position0, base, targets, senders, shifts)
    bahn = explain_run.SHIFT_KINDS.index("bahn")
    for new_direction, old_direction in ((0, 0), (2, 1)):  # +x und +y
        for level in range(len(shifts)):
            moved = new["schub"][:, :, new_direction, level]
            assert np.allclose(moved[..., -1, :], old["schub_ende"][:, :, bahn, old_direction, level], atol=1e-7,
                               equal_nan=True)
            assert np.allclose(moved.mean(-2), old["schub_mittel"][:, :, bahn, old_direction, level], atol=1e-7,
                               equal_nan=True)
    assert np.allclose(new["weg"][..., -1, :], old["weg_ende"], atol=1e-7, equal_nan=True)
    assert np.allclose(new["weg"].mean(-2), old["weg_mittel"], atol=1e-7, equal_nan=True)
    assert np.nanmax(np.abs(new["schub"][:, :, 1])) > 1e-6  # −x wirkt anders als +x
    assert not np.allclose(new["schub"][:, :, 0], -new["schub"][:, :, 1], equal_nan=True)


def test_reference_check_catches_other_values_and_other_people(tmp_path):
    adapter, batches, noise = fixture("gru")
    position0 = adapter.setup(batches, noise, 0, 0, "aufnahme")
    targets, senders, shifts = np.array([0, 1]), np.array([0, 1, 2]), (0.01, 0.1)
    base, _, _ = gradients_t1(adapter, position0, targets)
    new = interventions(adapter, position0, base, targets, senders, DIRECTIONS[5], shifts)
    old = explain_run.interventions(adapter, position0, base, targets, senders, (0.001, 0.01, 0.1))
    meta = {"index": 7, "leer": False, "zukunft": 3, "modell_seed": 49}
    new.update({"ziel_id": np.array([10, 11]), "sender_id": np.array([10, 11, 12]),
                "bahn": base.numpy()[targets].astype(np.float32), "abstand_m": np.array([[np.nan, 1, 2], [1, np.nan, 3]])})
    stamp = {"verschiebungsarten": list(explain_run.SHIFT_KINDS), "richtungen": [[1.0, 0.0], [0.0, 1.0]],
             "verschiebungen_m": [0.001, 0.01, 0.1]}

    def write(**changes):
        data = {**{key: value.astype(np.float32) for key, value in old.items()}, "ziel_id": new["ziel_id"],
                "sender_id": new["sender_id"], "bahn": new["bahn"], "meta": np.array(json.dumps(meta)), **changes}
        np.savez(tmp_path / "alt.npz", **data)
        return reference_gaps(new, meta, DIRECTIONS[5], shifts, tmp_path / "alt.npz", stamp)

    same = write()
    assert same["schuebe"] == 4 and same["paare"] == 4  # ±x/+y mal 1 und 10 cm; −x, −y, schräg gibt es alt nicht
    assert max(same["bahn_m"], same["weg_m"], same["schub_m"]) < 1e-7
    assert write(bahn=new["bahn"] + 1e-3)["bahn_m"] == pytest.approx(1e-3, rel=1e-3)
    moved = old["schub_ende"].astype(np.float32).copy()
    moved[0, 1, 0, 1, 2] += 0.002  # Schub +y um 10 cm, Ziel 0, Sender 1, Endpunkt
    assert write(schub_ende=moved)["schub_m"] == pytest.approx(0.002, rel=1e-3)
    with pytest.raises(ValueError, match="sender_id"):
        write(sender_id=np.array([10, 11, 13]))
    with pytest.raises(ValueError, match="zukunft"):
        write(meta=np.array(json.dumps({**meta, "zukunft": 4})))


def test_parts_deal_scenes_by_size_and_cover_each_once():
    persons = [5, 50, 10, 40, 30, 20, 30]
    parts = [assign(persons, part, 3) for part in range(3)]
    assert parts == [[1, 6, 0], [3, 5], [4, 2]]  # größte zuerst, reihum; gleich groß: kleinere Nummer zuerst
    assert sorted(sum(parts, [])) == list(range(len(persons)))
    assert assign(persons, 0, 1) == [1, 3, 4, 6, 5, 2, 0]


def test_directions_are_unit_pushes_with_opposite_pairs():
    five, six = DIRECTIONS[5], DIRECTIONS[6]
    assert np.allclose(np.linalg.norm(six, axis=1), 1.0) and np.array_equal(six[:5], five)
    assert np.allclose(five[0], -five[1]) and np.allclose(five[2], -five[3])
    assert np.allclose(five[4], [2 ** -0.5, 2 ** -0.5]) and np.allclose(six[5], [-(2 ** -0.5), 2 ** -0.5])


def test_rose_directions_every_15_degrees_include_the_old_five():
    rose = DIRECTIONS[24]
    assert rose.shape == (24, 2) and np.allclose(np.linalg.norm(rose, axis=1), 1.0, atol=1e-11)
    angles = np.degrees(np.arctan2(rose[:, 1], rose[:, 0])) % 360
    assert np.allclose(angles, 15.0 * np.arange(24), atol=1e-9)
    assert np.allclose(rose[:12], -rose[12:], atol=1e-11)  # jede Richtung hat ihre Gegenrichtung
    for old in DIRECTIONS[5]:  # damit der Abgleich mit dem alten Lauf (+x, +y) dieselben Schübe findet
        assert np.all(np.isclose(rose, old), axis=1).sum() == 1
    assert not np.signbit(rose[np.isclose(rose, 0.0)]).any()


@pytest.mark.parametrize("kind", ["gru", "spdiff"])
def test_last_point_push_follows_the_gradient_of_the_last_point_only(kind):
    """27.11.: „punkt“ verschiebt nur den Anker; passend dazu die Spalte des letzten Punkts, nicht die Summe."""
    adapter, batches, noise = fixture(kind)
    position0 = adapter.setup(batches, noise, 0, 1, "aufnahme")
    targets, senders, shift = np.array([0, 1]), np.array([0, 1, 2]), 1e-6
    base, _, jacobian = gradients_t1(adapter, position0, targets)
    point = interventions(adapter, position0, base, targets, senders, DIRECTIONS[6], (shift,), "punkt")
    track = interventions(adapter, position0, base, targets, senders, DIRECTIONS[6], (shift,), "bahn")
    assert float(point["null_m"]) < 1e-12
    assert np.allclose(point["weg"], track["weg"], atol=1e-12, equal_nan=True)  # Weglassen hängt nicht an der Art
    for slot, target in enumerate(targets):
        for sender in senders:
            if sender == target:
                assert np.isnan(point["schub"][slot, sender]).all()
                continue
            measured = point["schub"][slot, sender, :, 0, 0] / shift  # [Richtung, Δx/Δy] bei t+1
            expected = DIRECTIONS[6] @ jacobian[slot, :, sender, -1].T
            assert np.abs(expected).max() > 1e-6
            assert measured == pytest.approx(expected, rel=2e-3, abs=2e-6)
            assert not np.allclose(measured, track["schub"][slot, sender, :, 0, 0] / shift, rtol=1e-2, atol=1e-6)


def test_last_point_agrees_with_the_point_push_of_the_old_run():
    adapter, batches, noise = fixture("spdiff")
    position0 = adapter.setup(batches, noise, 0, 1, "aufnahme")
    targets, senders, shifts = np.array([0, 2]), np.array([0, 1, 2]), (0.01, 0.1)
    base, _, _ = gradients_t1(adapter, position0, targets)
    new = interventions(adapter, position0, base, targets, senders, DIRECTIONS[5], shifts, "punkt")
    old = explain_run.interventions(adapter, position0, base, targets, senders, shifts)
    punkt = explain_run.SHIFT_KINDS.index("punkt")
    for new_direction, old_direction in ((0, 0), (2, 1)):  # +x und +y
        for level in range(len(shifts)):
            moved = new["schub"][:, :, new_direction, level]
            assert np.allclose(moved[..., -1, :], old["schub_ende"][:, :, punkt, old_direction, level], atol=1e-7,
                               equal_nan=True)
            assert np.allclose(moved.mean(-2), old["schub_mittel"][:, :, punkt, old_direction, level], atol=1e-7,
                               equal_nan=True)


def test_reference_check_compares_the_same_kind_of_push(tmp_path):
    adapter, batches, noise = fixture("gru")
    position0 = adapter.setup(batches, noise, 0, 0, "aufnahme")
    targets, senders, shifts = np.array([0, 1]), np.array([0, 1, 2]), (0.01, 0.1)
    base, _, _ = gradients_t1(adapter, position0, targets)
    new = interventions(adapter, position0, base, targets, senders, DIRECTIONS[5], shifts, "punkt")
    old = explain_run.interventions(adapter, position0, base, targets, senders, (0.001, 0.01, 0.1))
    meta = {"index": 7, "leer": False, "zukunft": 3, "modell_seed": 49}
    new.update({"ziel_id": np.array([10, 11]), "sender_id": np.array([10, 11, 12]),
                "bahn": base.numpy()[targets].astype(np.float32), "abstand_m": np.array([[np.nan, 1, 2], [1, np.nan, 3]])})
    stamp = {"verschiebungsarten": list(explain_run.SHIFT_KINDS), "richtungen": [[1.0, 0.0], [0.0, 1.0]],
             "verschiebungen_m": [0.001, 0.01, 0.1]}
    data = {**{key: value.astype(np.float32) for key, value in old.items()}, "ziel_id": new["ziel_id"],
            "sender_id": new["sender_id"], "bahn": new["bahn"], "meta": np.array(json.dumps(meta))}
    np.savez(tmp_path / "alt.npz", **data)
    same = reference_gaps(new, meta, DIRECTIONS[5], shifts, tmp_path / "alt.npz", stamp, "punkt")
    assert same["schuebe"] == 4 and max(same["bahn_m"], same["weg_m"], same["schub_m"]) < 1e-7
    other = reference_gaps(new, meta, DIRECTIONS[5], shifts, tmp_path / "alt.npz", stamp, "bahn")
    assert other["schub_m"] > 1e-4  # gegen die starren Schübe verglichen fiele der Unterschied auf


def test_unknown_kind_of_push_is_refused():
    adapter, batches, noise = fixture("gru")
    position0 = adapter.setup(batches, noise, 0, 0, "aufnahme")
    base, _, _ = gradients_t1(adapter, position0, np.array([0]))
    with pytest.raises(ValueError, match="Verschiebungsart"):
        interventions(adapter, position0, base, np.array([0]), np.array([1]), DIRECTIONS[5], (0.01,), "allmählich")
