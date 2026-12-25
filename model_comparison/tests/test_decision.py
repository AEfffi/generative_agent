"""Entscheidungskurve: Seitenzählung, echte Kurve und Lauf über viele Versätze an künstlichen Modellen."""
import json

import numpy as np
import pytest

from model_comparison.tests.test_worldbuilder import CONTEXT, FakeSuite, real_encounters
from model_comparison.worldbuilder import decision as dec
from model_comparison.worldbuilder.server import WorldbuilderApp


def test_side_counts_only_after_passing_and_with_a_side():
    evaluation = {"passed": np.array([True, True, False, True]), "side": np.array([1.0, -1.0, 1.0, 0.0])}
    counted, right = dec.side_flags(evaluation)
    assert counted.tolist() == [True, True, False, False] and right.tolist() == [True, False, True, False]


def logistic_encounters(b0=0.05, width=0.1, count=900, seed=0):
    """Echte Begegnungen von Hand: Seite rechts mit Wahrscheinlichkeit 1 / (1 + exp(-(b - b0) / w))."""
    rng = np.random.default_rng(seed)
    offsets = rng.uniform(-0.6, 0.6, count)
    right = rng.random(count) < 1 / (1 + np.exp(-(offsets - b0) / width))
    return real_encounters(offsets, np.where(right, 1.0, -1.0))


def test_real_curve_recovers_the_known_logistic_curve():
    offsets = (-0.3, -0.1, 0.0, 0.1, 0.3, 0.9)
    result = dec.real_curve(logistic_encounters(), offsets)
    assert result["kurve"]["b0_m"] == pytest.approx(0.05, abs=0.05) and result["kurve"]["w_m"] == pytest.approx(0.1, abs=0.05)
    assert result["rechts"][0] < 0.2 and result["rechts"][-2] > 0.8
    assert result["rechts"][-1] is None and result["intervall"][-1] is None  # kein echter Fall bei b = 0,9
    assert result["begegnungen"][-1] == 0 and result["begegnungen"][2] > 20
    low, high = result["intervall"][2]
    assert low <= result["rechts"][2] <= high


def test_real_curve_ignores_encounters_that_did_not_pass():
    real = real_encounters([0.1] * 6, [1, 1, 1, -1, -1, -1], passed=[True, True, False, False, False, False])
    assert dec.real_curve(real, (0.1,))["rechts"] == [1.0]  # nur die zwei, die vorbei sind, zählen


def test_run_decision_gives_a_curve_per_model_and_the_real_one():
    suite, offsets = FakeSuite(), (-0.2, 0.0, 0.2)
    result = dec.run_decision(suite, logistic_encounters(), ["fake"], repetitions=3, seed=1, noise_sigma=0.0,
                              threshold=0.28, offsets=offsets)
    json.dumps(result, allow_nan=False)
    model = result["modelle"][0]
    assert result["versatz_m"] == list(offsets) and len(model["rechts"]) == len(model["zaehlt"]) == 3
    assert model["rechts"] == [0.5, 0.5, 0.5]  # die künstliche Zukunft weicht abwechselnd nach links und rechts aus
    assert model["kurve"] is None  # flache Kurve: keine Anpassung
    assert result["echt"]["kurve"] is not None and result["echt"]["quelle"] == "Test, Trainingssplit"
    assert dec.run_decision(suite, None, ["fake"], repetitions=3, seed=1, noise_sigma=0.0, threshold=0.28,
                            offsets=offsets)["echt"] is None


def test_app_endpoint_validates_and_uses_the_reference():
    suite = FakeSuite()
    suite.reference = logistic_encounters()
    app = WorldbuilderApp(suite)
    result = app.decision({"models": ["fake"], "repetitions": 3})
    assert result["versatz_m"] == list(dec.OFFSETS_M) and result["echt"]["kurve"]["w_m"] > 0
    assert result["einstellungen"]["schwelle_m"] == round(CONTEXT.nn_p1, 2)
    for bad in ({"models": []}, {"models": ["unbekannt"]}, {"models": ["fake"], "repetitions": 1},
                {"models": ["fake"], "repetitions": 500}, {"models": ["fake"], "threshold": 9}):
        with pytest.raises(ValueError):
            app.decision(bad)


def test_reading_names_bias_flat_and_missing_curves():
    assert dec.reading(None).startswith("keine Anpassung")
    assert dec.reading({"b0_m": -0.2, "w_m": 0.1}) == "bevorzugt rechts"
    assert dec.reading({"b0_m": 0.2, "w_m": 0.1}) == "bevorzugt links"
    assert dec.reading({"b0_m": 0.0, "w_m": 0.14}) == "ausgewogen"
    assert dec.reading({"b0_m": -0.2, "w_m": 0.9}).startswith("flach")  # flach schlägt Vorliebe
