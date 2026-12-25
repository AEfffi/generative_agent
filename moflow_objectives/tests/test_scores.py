import types

import pytest
import torch

import moflow_objectives  # noqa: F401  (setzt den Suchpfad für moflow_official)
from moflow_objectives.scores import (
    READINGS, ScoreProbe, effective_modes, mode_probabilities, predict_teacher_scored, readings,
)
from moflow_objectives.tests.test_guidance import needs_teacher, untrained_teacher  # noqa: F401


def test_probabilities_ignore_masked_persons_and_sum_to_one():
    score = torch.tensor([[[2.0, 50.0], [0.0, -50.0]]])  # [1,2,2]: Person 2 ist maskiert
    mask = torch.tensor([[True, False]])
    probability = mode_probabilities(score, mask)
    assert torch.allclose(probability, torch.softmax(torch.tensor([[2.0, 0.0]]), dim=1))
    assert torch.allclose(probability.sum(-1), torch.ones(1))
    both = mode_probabilities(score, torch.tensor([[True, True]]))
    assert torch.allclose(both, torch.softmax(torch.tensor([[26.0, -25.0]]), dim=1))
    with pytest.raises(ValueError):
        mode_probabilities(score, torch.ones(1, 3, dtype=torch.bool))


def test_effective_modes_between_one_and_k():
    assert torch.allclose(effective_modes(torch.tensor([[1.0, 0.0, 0.0, 0.0]])), torch.ones(1))
    assert torch.allclose(effective_modes(torch.full((1, 4), 0.25)), torch.full((1,), 4.0))


def test_readings_equal_weighted_top():
    values = torch.tensor([[[1.0, 10.0], [3.0, 30.0], [5.0, 50.0]]])  # [1,3,2]
    probability = torch.tensor([[0.2, 0.7, 0.1]])
    result = readings(values, probability)
    assert set(result) == set(READINGS)
    assert torch.allclose(result["equal"], torch.tensor([[3.0, 30.0]]))
    assert torch.allclose(result["weighted"], torch.tensor([[2.8, 28.0]]))
    assert torch.allclose(result["top"], torch.tensor([[3.0, 30.0]]))
    flat = readings(values[..., 0], probability)  # [B,K] ohne Personenachse
    assert torch.allclose(flat["top"], torch.tensor([3.0])) and torch.allclose(flat["weighted"], torch.tensor([2.8]))
    with pytest.raises(ValueError):
        readings(values, torch.ones(1, 2))


def encounter_batch():
    """A und B gehen 1 m versetzt aneinander vorbei (echt); Zukunft 1 lässt sie zusammenstoßen."""
    time = torch.arange(1, 13, dtype=torch.float32)[:, None] * 0.4
    real = torch.stack([torch.tensor([1.0, 0.0]) * time, torch.tensor([-1.0, 0.0]) * time])  # [A,F,2] relativ
    crash = real.clone()
    crash[1, :, 1] = -time[:, 0] / 2.4  # B zieht zur Seite und steht nach 2,4 s genau in der Bahn von A
    past = torch.zeros(1, 2, 8, 6)
    past[0, 0, :, :2] = torch.tensor([-2.4, 0.0])
    past[0, 1, :, :2] = torch.tensor([2.4, 1.0])
    data = {"fut_traj_original_scale": real[None], "past_traj_original_scale": past,
            "prediction_mask": torch.ones(1, 2, dtype=torch.bool), "target_mask": torch.ones(1, 2, dtype=torch.bool),
            "future_valid_mask": torch.ones(1, 2, 12, dtype=torch.bool),
            "past_valid_mask": torch.ones(1, 2, 8, dtype=torch.bool)}
    return torch.stack([real, crash])[None], data  # Vorhersage [1,2,A,F,2]


def test_probe_separates_the_three_readings():
    prediction, data = encounter_batch()
    probe = ScoreProbe(0.275)
    probe.update(prediction, torch.tensor([[0.9, 0.1]]), data)
    result = probe.summary()
    error = float((prediction[0, 1] - prediction[0, 0]).norm(dim=-1).mean())  # Fehler der Zusammenstoß-Zukunft
    assert result["contact_share_real_scored"] == 0.0
    assert result["contact_share_top"] == 0.0
    assert result["contact_share_equal"] == pytest.approx(0.5)
    assert result["contact_share_weighted"] == pytest.approx(0.1)
    assert result["JADE_top"] == pytest.approx(0.0, abs=1e-9) and result["JADE_min_scored"] == pytest.approx(0.0, abs=1e-9)
    assert result["JADE_equal"] == pytest.approx(error / 2)
    assert result["JADE_weighted"] == pytest.approx(0.1 * error)
    assert result["top_probability"] == pytest.approx(0.9)
    assert (result["dominant_mode"], result["dominant_mode_share"], result["top_is_closest_share"]) == (0, 1.0, 1.0)
    assert result["net_path_m_real"] == pytest.approx(4.8) and result["net_path_m_top"] == pytest.approx(4.8)

    # Umgekehrte Bewertung: jetzt ist die Zusammenstoß-Zukunft die „beste“
    flipped = ScoreProbe(0.275)
    flipped.update(prediction, torch.tensor([[0.1, 0.9]]), data)
    other = flipped.summary()
    assert other["contact_share_top"] == 1.0 and other["top_is_closest_share"] == 0.0
    assert other["contact_share_equal"] == pytest.approx(0.5)


def test_equal_reading_is_the_trainers_jade_avg():
    from trainer.denoising_model_trainers import compute_masked_jade_jfde

    torch.manual_seed(0)
    prediction, data = encounter_batch()
    prediction = prediction[:, :1] + 0.3 * torch.randn(1, 5, 2, 12, 2)  # fünf verrauschte Zukünfte
    data["target_mask"] = torch.tensor([[True, False]])  # nur A ist strikte Zielperson
    probe = ScoreProbe(0.275)
    probe.update(prediction, torch.full((1, 5), 0.2), data)
    distances = (prediction - data["fut_traj_original_scale"][:, None]).norm(dim=-1)
    best, _, average, _ = compute_masked_jade_jfde(distances, 12, data["target_mask"])
    result = probe.summary()
    assert result["JADE_equal"] == pytest.approx(float(average), rel=1e-6)
    assert result["JADE_weighted"] == pytest.approx(float(average), rel=1e-6)  # gleiche Gewichte
    assert result["JADE_min_scored"] == pytest.approx(float(best), rel=1e-6)


@needs_teacher
def test_scored_prediction_matches_the_shared_predictor(untrained_teacher):  # noqa: F811
    # spdiff_baseline gibt es nur lokal; auf dem Server liegt nur dieses Paket.
    predict_moflow = pytest.importorskip("spdiff_baseline.compare").predict_moflow

    model, batch = untrained_teacher
    runtime = types.SimpleNamespace(model=model, cfg=model.cfg, device=torch.device("cpu"))
    expected = predict_moflow(runtime, "teacher", batch, 11)
    predicted, probability = predict_teacher_scored(runtime, batch, 11)
    assert torch.equal(predicted, expected)
    assert probability.shape == (expected.shape[0], expected.shape[1])
    assert torch.allclose(probability.sum(-1), torch.ones(expected.shape[0]))


def test_equal_draws_have_no_top_and_weighted_is_exactly_equal():
    """Unabhängige Ziehungen (D1): Logits null, alle Gewichte gleich. ``argmax`` wählte sonst Index 0."""
    from moflow_objectives.scores import uniform_scores

    torch.manual_seed(1)
    values = torch.randn(2, 20, 3, dtype=torch.float64)
    weights = mode_probabilities(torch.zeros(2, 20, 3), torch.ones(2, 3, dtype=torch.bool)).double()
    assert bool(uniform_scores(weights).all())
    result = readings(values, weights)
    assert torch.equal(result["weighted"], result["equal"])  # numerisch gleich, nicht nur ungefähr
    assert bool(torch.isnan(result["top"]).all())
    mixed = weights.clone()
    mixed[1] = torch.softmax(torch.arange(20, dtype=torch.float64), dim=0)
    assert uniform_scores(mixed).tolist() == [True, False]
    partly = readings(values, mixed)
    assert bool(torch.isnan(partly["top"][0]).all()) and bool(torch.isfinite(partly["top"][1]).all())
    assert torch.equal(partly["top"][1], values[1, 19])


def test_probe_marks_equal_draws_as_not_applicable():
    prediction, data = encounter_batch()
    probe = ScoreProbe(0.275)
    probe.update(prediction, torch.full((1, 2), 0.5), data)
    result = probe.summary()
    assert result["score_kind"] == "equal_draws"
    for name in ("top_probability", "effective_modes", "dominant_mode", "dominant_mode_share", "top_is_closest_share",
                 "JADE_top", "contact_share_top", "net_path_m_top"):
        assert result[name] is None, name
    assert result["JADE_weighted"] == result["JADE_equal"]
    assert result["contact_share_weighted"] == result["contact_share_equal"] == pytest.approx(0.5)
    assert result["net_path_m_weighted"] == result["net_path_m_equal"]
    assert (result["score_target_scenes"], result["score_persons"]) == (1, 2)
    with pytest.raises(ValueError):  # dasselbe Modell kann nicht teils wählen, teils gleich gewichten
        probe.update(prediction, torch.tensor([[0.9, 0.1]]), data)

    learned = ScoreProbe(0.275)
    learned.update(prediction, torch.tensor([[0.9, 0.1]]), data)
    assert learned.summary()["score_kind"] == "selection_weights" and learned.summary()["dominant_mode"] == 0
