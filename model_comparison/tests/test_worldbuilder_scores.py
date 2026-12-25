"""Kennzeichnung der Auswahlgewichte im Weltbaukasten (13.11.): feste Köpfe gegen gleich gewichtete Ziehungen."""

import numpy as np

from model_comparison.tests.test_worldbuilder import FakeSuite
from model_comparison.worldbuilder.metrics import score_label
from model_comparison.worldbuilder.server import WorldbuilderApp


def test_score_label_distinguishes_draws_from_heads():
    draws = score_label(np.full((3, 20), 0.05))
    assert draws == {"art": "equal_draws", "gewicht_beste": None, "wirksame_zukuenfte": None}
    heads = score_label(np.array([[0.97, 0.01, 0.01, 0.01], [0.01, 0.97, 0.01, 0.01]]))
    assert heads["art"] == "selection_weights" and abs(heads["gewicht_beste"] - 0.97) < 1e-12
    assert 1.0 < heads["wirksame_zukuenfte"] < 1.3
    assert abs(score_label(np.array([[0.4, 0.3, 0.2, 0.1]]))["wirksame_zukuenfte"] - np.exp(1.2798542)) < 1e-4


class ScoredSuite(FakeSuite):
    """Wie ``FakeSuite``, gibt aber Gewichte je Zukunft zurück (oder ``None`` wie ein Modell ohne Bewertung)."""

    def __init__(self, weights):
        super().__init__()
        self.weights = weights

    def run_scored(self, scene, keys, *, seed, repetitions, noise_sigma=0.0, keep=None):
        futures, anchors, seconds = self.run(scene, keys, seed=seed, repetitions=repetitions,
                                             noise_sigma=noise_sigma, keep=keep)
        weights = None if self.weights is None else np.tile(np.asarray(self.weights, dtype=float), (repetitions, 1))
        return futures, anchors, seconds, {key: weights for key in keys}


def predict(suite):
    app = WorldbuilderApp(suite)
    scene = app.preset({"name": "frontal", "values": {}})["scene"]
    return app.predict({"scene": scene, "models": ["fake"], "seed": 7, "repetitions": 3})["results"][0]["summary"]


def test_app_labels_heads_and_draws_and_leaves_the_counts_alone():
    plain = predict(FakeSuite())
    assert "bewertung" not in plain
    heads = predict(ScoredSuite([0.97, 0.01, 0.01, 0.01]))
    assert heads["bewertung"]["art"] == "selection_weights" and abs(heads["bewertung"]["gewicht_beste"] - 0.97) < 1e-9
    draws = predict(ScoredSuite([0.25, 0.25, 0.25, 0.25]))
    assert draws["bewertung"] == {"art": "equal_draws", "gewicht_beste": None, "wirksame_zukuenfte": None}
    assert "bewertung" not in predict(ScoredSuite(None))
    # Die Zählung selbst bleibt, wie sie war: alle Zukünfte gleich.
    assert heads["ausgang"] == plain["ausgang"] == draws["ausgang"]
