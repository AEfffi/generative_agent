"""Prüfung „Auf wen hört die Social-GRU?“ am kleinen Modell: Gewicht = Gauß · Tor, Bericht ohne Lücken."""
import numpy as np
import pytest
import torch

from model_comparison.gru_gate_check import pairs_of, report
from model_comparison.tests.test_explain import HORIZON, fixture


def test_gate_check_splits_the_pair_weight_into_distance_and_gate():
    adapter, batches, _ = fixture("gru")
    model, inputs = adapter.model, batches["base"][0].inputs
    steps = pairs_of(model, inputs, HORIZON)
    assert len(steps) == HORIZON
    first = steps[0]
    bandwidth = float(model.config.bandwidth_m)
    assert len(first) > 0 and first[:, 3] == pytest.approx(np.exp(-0.5 * first[:, 0] ** 2 / bandwidth ** 2))
    # Tor = Gewicht ÷ Gauß ist eine Sigmoid-Zahl: das Modell gewichtet nie stärker als der Gauß allein
    assert np.all((first[:, 4] > 0.0) & (first[:, 4] < 1.0))
    with torch.no_grad():
        out = model.rollout(inputs.past_position, inputs.past_valid, inputs.agent_mask, horizon=1, return_trace=True,
                            trace_pairs=True)
    weights = out.trace[0]["pair_weight"][0].numpy()
    assert np.isin(np.round(first[:, 3] * first[:, 4], 12), np.round(weights, 12)).all()
    text = report(steps)
    assert "Schritt  3" in text and "vorn" in text and "keine Paare" in text  # leere Abstandsklassen ohne Fehler
