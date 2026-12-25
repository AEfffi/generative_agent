import os

import numpy as np
import pytest
import torch

import moflow_objectives  # noqa: F401  richtet den Importpfad auf moflow_official ein
from models.trajectory_losses import collision_avoidance_loss
from moflow_objectives.losses import (
    anchor_nearest_neighbour,
    kinematic_energy_score,
    kinematic_series,
    person_collision_penalty,
    person_contact,
    scene_energy_score,
)


def straight(start, velocity, steps=12, dt=0.4):
    """Bahn relativ zum Anker: konstante Geschwindigkeit ab dem Anker."""
    time = torch.arange(1, steps + 1, dtype=torch.float64)[:, None] * dt
    return torch.as_tensor(velocity, dtype=torch.float64) * time, torch.as_tensor(start, dtype=torch.float64)


def scene(*people):
    relative = torch.stack([path for path, _ in people])[None, None]  # [1,1,A,T,2]
    anchor = torch.stack([start for _, start in people])[None]  # [1,A,2]
    return relative, anchor


def local_tool(name):
    """Vergleich mit den Werkzeugen aus ``model_comparison``, nur gegen die Projekt-Kopie von moflow_official."""
    if os.environ.get("MOFLOW_OFFICIAL_DIR"):
        pytest.skip("eingefrorene moflow_official-Kopie aktiv: Vergleich mit model_comparison nur lokal")
    return pytest.importorskip(name)


def penalty(relative, anchor, mask=None, hard=0.275, soft=0.4, soft_weight=0.25):
    mask = torch.ones(anchor.shape[:2], dtype=torch.bool) if mask is None else mask
    return person_collision_penalty(relative, anchor, mask, hard_radius_m=hard, soft_radius_m=soft,
                                    soft_weight=soft_weight)


def test_contact_matches_messung_a():
    real_distances = local_tool("model_comparison.real_distances")
    rng = np.random.default_rng(3)
    anchor = rng.uniform(0, 3, size=(6, 2))
    future = anchor[:, None] + np.cumsum(rng.normal(0, 0.3, size=(5, 6, 12, 2)), axis=2)  # [K,A,T,2]
    start = np.linalg.norm(anchor[:, None] - anchor[None], axis=-1)
    allowed = np.ones((6, 6), dtype=bool)
    expected = np.stack([
        real_distances.person_hits(real_distances.closest_approach(np.concatenate([anchor[:, None], path], 1)),
                                   start, 0.3, allowed) for path in future])
    relative = torch.as_tensor(future - anchor[None, :, None])[None]
    hits = person_contact(relative, torch.as_tensor(anchor)[None], torch.ones(1, 6, dtype=torch.bool), 0.3)
    assert hits[0].numpy().tolist() == expected.tolist()


def test_penalty_equals_old_loss_without_dilution():
    # Gleiche Grenze, keine weiche Zusatzgrenze: jede Verletzung zählt für beide Personen,
    # der alte Term teilt dieselbe Summe durch die Zahl aller Paar-Abschnitte.
    torch.manual_seed(0)
    relative = torch.cumsum(torch.randn(2, 3, 5, 12, 2, dtype=torch.float64) * 0.2, dim=3)
    anchor = torch.rand(2, 5, 2, dtype=torch.float64) * 1.5
    mask = torch.tensor([[True, True, True, False, True], [True] * 5])
    new = penalty(relative, anchor, mask, hard=0.4, soft=0.4, soft_weight=0.0)
    old = collision_avoidance_loss(relative, anchor, mask, collision_radius_m=0.4)
    pairs = sum(int(m.sum()) * (int(m.sum()) - 1) // 2 for m in mask)
    assert old > 0
    assert torch.isclose(new.sum(), 2 * old * pairs * relative.shape[1] * relative.shape[3])


def test_penalty_counts_both_people_and_ignores_distant_pairs():
    relative, anchor = scene(straight([0.0, 0.0], [1.0, 0.0]), straight([4.8, 0.05], [-1.0, 0.0]),
                             straight([0.0, 3.0], [1.0, 0.0]))
    result = penalty(relative, anchor)[0, 0]
    assert result[0] > 0 and torch.isclose(result[0], result[1])
    assert result[2] == 0


def test_penalty_ignores_preexisting_contact_and_masked_people():
    # Starten 0,2 m nebeneinander und bleiben so: keine weitere Annäherung, keine Strafe.
    relative, anchor = scene(straight([0.0, 0.0], [1.0, 0.0]), straight([0.0, 0.2], [1.0, 0.0]))
    assert penalty(relative, anchor).abs().max() == 0
    relative, anchor = scene(straight([0.0, 0.0], [1.0, 0.0]), straight([4.8, 0.0], [-1.0, 0.0]))
    assert penalty(relative, anchor, mask=torch.tensor([[True, False]])).abs().max() == 0


def test_penalty_gradient_is_finite_for_head_on_swap():
    relative, anchor = scene(straight([0.0, 0.0], [1.0, 0.0]), straight([4.8, 0.0], [-1.0, 0.0]))
    relative = relative.clone().requires_grad_(True)
    penalty(relative, anchor).sum().backward()
    assert torch.isfinite(relative.grad).all() and relative.grad.abs().sum() > 0


def test_energy_score_simple_cases():
    target = torch.zeros(1, 2, 3, 2, dtype=torch.float64)
    mask = torch.ones(1, 2, 3, dtype=torch.bool)
    shift = torch.tensor([0.3, 0.4], dtype=torch.float64)
    one = (target + shift)[:, None]
    assert torch.isclose(scene_energy_score(one, target, mask, eps=0.0), torch.tensor([0.5], dtype=torch.float64))
    pair = torch.stack([target + shift, target - shift], dim=1)
    assert scene_energy_score(pair, target, mask, eps=0.0).abs().max() < 1e-12
    # Ungültige Punkte zählen nicht.
    masked = mask.clone()
    masked[0, 1] = False
    noisy = one.clone()
    noisy[:, :, 1] += 10.0
    assert torch.isclose(scene_energy_score(noisy, target, masked, eps=0.0), torch.tensor([0.5], dtype=torch.float64))


def test_energy_score_prefers_true_spread():
    generator = torch.Generator().manual_seed(0)
    scores = {}
    for width in (0.3, 1.0, 3.0):
        values = []
        for _ in range(400):
            target = torch.randn(1, 1, 1, 2, generator=generator)
            prediction = torch.randn(1, 20, 1, 1, 2, generator=generator) * width
            values.append(float(scene_energy_score(prediction, target, torch.ones(1, 1, 1, dtype=torch.bool))))
        scores[width] = np.mean(values)
    assert scores[1.0] < scores[0.3] and scores[1.0] < scores[3.0]


def test_kinematic_series_of_straight_walk():
    path, _ = straight([0.0, 0.0], [1.0, 0.5])
    previous = torch.tensor([-0.4, -0.2], dtype=torch.float64)
    assert torch.allclose(kinematic_series(path, previous, 0.4, 1), torch.tensor([1.0, 0.5], dtype=torch.float64))
    assert kinematic_series(path, previous, 0.4, 2).abs().max() < 1e-12


def test_kinematic_energy_score_vanishes_for_true_modes():
    path, _ = straight([0.0, 0.0], [1.0, 0.0])
    path = path + 0.05 * torch.sin(torch.arange(12, dtype=torch.float64))[:, None]
    target = path[None, None]  # [1,1,T,2]
    prediction = target[:, None].expand(1, 4, 1, 12, 2)
    previous = torch.tensor([[[-0.4, 0.0]]], dtype=torch.float64)
    person = torch.ones(1, 1, dtype=torch.bool)
    exact = kinematic_energy_score(prediction, target, previous, person, dt=0.4, eps=0.0)
    smooth = kinematic_energy_score(prediction - 0.05 * torch.sin(torch.arange(12.0, dtype=torch.float64))[:, None],
                                    target, previous, person, dt=0.4, eps=0.0)
    assert exact.abs() < 1e-12 and smooth > 0.1


def test_anchor_nearest_neighbour_matches_dataset_card():
    dataset_card = local_tool("model_comparison.dataset_card")
    generator = torch.Generator().manual_seed(1)
    scenes = []
    for people in (1, 3, 7):
        past = torch.rand(people, 8, 6, generator=generator) * 4
        scenes.append({"past_traj_original_scale": past, "context_mask": torch.rand(people, generator=generator) > 0.2})
    assert torch.equal(anchor_nearest_neighbour(scenes), dataset_card.nearest_neighbour_distances(scenes))
