"""Tests der Orakel-Wahl (model_comparison/ego_moflow_orakel.py, Vorabfestlegung 11.12.2026)."""
from types import SimpleNamespace

import pytest
import torch

from agent_based_pedestrians.data import Observation
from agent_based_pedestrians.geometry import Walls
from ego_moflow.decide import gather_mode, medoid_index
from ego_moflow.finetune import rank_order
from model_comparison import ego_moflow_orakel as orakel

DT = 0.4
CONTACT = 0.2751


def walls(batch: int = 1) -> Walls:
    return Walls(torch.zeros(batch, 2, 2, 2), torch.tensor([[0.0, 1.0], [0.0, -1.0]]).expand(batch, 2, 2).clone(),
                 torch.zeros(batch, 2, dtype=torch.bool))


def observation(anchor, step, agents=None) -> Observation:
    """Acht Punkte je Person mit konstantem Schritt ``step`` bis zum Anker ``anchor`` ([A,2] je)."""
    anchor, step = torch.as_tensor(anchor, dtype=torch.float32), torch.as_tensor(step, dtype=torch.float32)
    back = torch.arange(7, -1, -1, dtype=torch.float32)[None, :, None]
    history = (anchor[:, None] - back * step[:, None])[None]               # [1,A,8,2]
    count = anchor.shape[0]
    agents = torch.ones(1, count, dtype=torch.bool) if agents is None else torch.as_tensor(agents)[None]
    return Observation(history, torch.ones(1, count, 8, dtype=torch.bool), agents, walls())


def brute_force(candidates, obs, horizon_s, points=100001):
    """d auf einem feinen Raster über [0, H] (Paare schon unter der Grenze ab Δt)."""
    anchor = obs.history[0, :, -1].double()
    velocity = (obs.history[0, :, -1] - obs.history[0, :, -2]).double() / DT
    count, agents = candidates.shape[1], anchor.shape[0]
    tau = torch.linspace(0.0, horizon_s, points, dtype=torch.float64)
    result = torch.full((count, agents), float("inf"), dtype=torch.float64)
    for k in range(count):
        for i in range(agents):
            for j in range(agents):
                if i == j or not obs.agents[0, j]:
                    continue
                own = anchor[i] + candidates[0, k, i].double() / DT * tau[:, None]
                other = anchor[j] + velocity[j] * tau[:, None]
                gap = (own - other).norm(dim=-1)
                if (anchor[i] - anchor[j]).norm() < CONTACT:
                    gap = gap[tau >= DT - 1e-12]
                result[k, i] = min(result[k, i], float(gap.min()))
    return result


def test_closest_distance_matches_fine_grid():
    generator = torch.Generator().manual_seed(3)
    anchor = torch.tensor([[0.0, 0.0], [2.0, 0.3], [0.2, 0.1], [-1.5, 1.0]])  # Person 0 und 2 jetzt schon zu nah
    step = torch.tensor([[0.5, 0.0], [-0.5, 0.0], [0.4, 0.1], [0.0, -0.3]])
    obs = observation(anchor, step)
    candidates = step[None, None] + 0.2 * torch.randn((1, 6, 4, 2), generator=generator)
    for horizon in (DT, 2.0):
        actual = orakel.closest_distance(candidates, obs, DT, horizon, CONTACT)[0].double()
        torch.testing.assert_close(actual, brute_force(candidates, obs, horizon), atol=3e-4, rtol=0)


def test_alone_or_with_non_agents_is_infinite():
    obs = observation([[0.0, 0.0], [0.3, 0.0]], [[0.4, 0.0], [-0.4, 0.0]], agents=[True, False])
    candidates = torch.zeros(1, 3, 2, 2)
    distance = orakel.closest_distance(candidates, obs, DT, 2.0, CONTACT)
    assert torch.isinf(distance[0, :, 0]).all()


def crafted(order_gaps: list[float], count: int = 20):
    """Ein Fächer auf einer Linie (Platz = Abstand von der Mitte) und d je Platz in der Rangfolge."""
    positions = torch.tensor([(-1) ** k * ((k + 1) // 2) * 0.01 for k in range(count)])
    candidates = torch.stack((positions, torch.zeros(count)), -1)[None, :, None]      # [1,K,1,2]
    order = rank_order(candidates.permute(0, 2, 1, 3).reshape(1, count, 2))[0]
    distance = torch.empty(1, count, 1)
    distance[0, order, 0] = torch.tensor(order_gaps + [0.0] * (count - len(order_gaps)))
    return candidates, distance, order


def test_schonend_takes_most_central_safe_argmax_takes_widest():
    candidates, distance, order = crafted([0.10, 0.30, 0.90, 0.20])
    index, medoid, info = orakel.oracle_choice(candidates, distance, "schonend", 15, CONTACT)
    assert int(index) == int(order[1]) and int(medoid) == int(order[0])
    assert bool(info["eingriff"]) and bool(info["medoid_unsicher"]) and not bool(info["kein_sicherer"])
    index, _, _ = orakel.oracle_choice(candidates, distance, "argmax", 15, CONTACT)
    assert int(index) == int(order[2])


def test_safe_medoid_stays_and_fallback_is_widest_with_central_tie():
    candidates, distance, order = crafted([0.50, 0.90])
    index, _, info = orakel.oracle_choice(candidates, distance, "schonend", 15, CONTACT)
    assert int(index) == int(order[0]) and not bool(info["eingriff"])
    candidates, distance, order = crafted([0.10, 0.20, 0.25, 0.25])                   # niemand sicher, Gleichstand
    index, _, info = orakel.oracle_choice(candidates, distance, "schonend", 15, CONTACT)
    assert int(index) == int(order[2]) and bool(info["kein_sicherer"])


def test_top15_never_leaves_the_central_set():
    candidates, distance, order = crafted([0.1] * 15 + [5.0])                         # nur Platz 16 wäre sicher
    for rule in ("schonend", "argmax"):
        index, _, info = orakel.oracle_choice(candidates, distance, rule, 15, CONTACT)
        assert int(index) in set(order[:15].tolist()) and bool(info["kein_sicherer"])
        index, _, _ = orakel.oracle_choice(candidates, distance, rule, 20, CONTACT)
        assert int(index) == int(order[15])


def test_medoid_rule_is_medoid_index_with_ties():
    generator = torch.Generator().manual_seed(5)
    for _ in range(5):
        candidates = torch.randn((2, 20, 4, 2), generator=generator)
        candidates[:, 3] = candidates[:, 7]
        distance = torch.rand((2, 20, 4), generator=generator)
        index, medoid, _ = orakel.oracle_choice(candidates, distance, "medoid", 1, CONTACT)
        assert torch.equal(index, medoid_index(candidates)) and torch.equal(medoid, index)


def test_head_on_sidestep_wins_and_stays_in_lane_without_conflict():
    """Zwei gehen aufeinander zu: der gerade Schritt (Medoid) führt in den Kontakt, ein Seitenschritt nicht."""
    obs = observation([[0.0, 0.0], [2.0, 0.0]], [[0.5, 0.0], [-0.5, 0.0]])
    fan = torch.tensor([[0.5, 0.0], [0.5, 0.02], [0.5, -0.02], [0.45, 0.25], [0.45, -0.35]])
    candidates = torch.stack((fan, -fan), 1)[None]                                    # [1,5,2,2], Person 1 gespiegelt
    chooser = orakel.OracleChooser(SimpleNamespace(rule="medoid", score_head=None, student=None, scales=None, z=None,
                                                   dt=DT), "schonend", orakel.HORIZON_STEPS, 5, CONTACT)
    chooser.candidates = lambda obs, differentiable=False: (candidates, None, None)
    step, index = chooser.decide(obs)
    assert int(index[0, 0]) in (3, 4) and int(index[0, 1]) in (3, 4)
    assert bool(chooser.log[-1]["eingriff"][0, 0]) and bool(chooser.log[-1]["medoid_unsicher"][0, 0])
    torch.testing.assert_close(step, gather_mode(candidates, index))
    far = observation([[0.0, 0.0], [30.0, 5.0]], [[0.5, 0.0], [-0.5, 0.0]])
    _, index = chooser.decide(far)
    assert torch.equal(index, medoid_index(candidates))


def test_non_agents_step_zero_and_log_nan():
    obs = observation([[0.0, 0.0], [1.0, 0.0]], [[0.4, 0.0], [0.4, 0.0]], agents=[True, False])
    candidates = torch.randn((1, 20, 2, 2), generator=torch.Generator().manual_seed(1))
    chooser = orakel.OracleChooser(SimpleNamespace(rule="medoid", score_head=None, student=None, scales=None, z=None,
                                                   dt=DT), "argmax", orakel.HORIZON_STEPS, 20, CONTACT)
    chooser.candidates = lambda obs, differentiable=False: (candidates, None, None)
    step, _ = chooser.decide(obs)
    assert torch.equal(step[0, 1], torch.zeros(2))
    assert all(torch.isnan(chooser.log[-1][key][0, 1]) for key in orakel.LOG_KEYS)
    with pytest.raises(ValueError):
        chooser.decide(obs, differentiable=True)


def test_fan_shape_along_and_across():
    along = torch.tensor([[0.40, 0.0], [0.50, 0.0], [0.60, 0.0], [0.50, 0.01], [0.50, -0.01]])
    candidates = along[None, :, None]                                                  # Gehrichtung +x
    medoid = medoid_index(candidates)
    shorter = torch.tensor([[0]])
    shape = orakel.fan_shape(candidates, shorter, medoid, DT)
    assert float(shape["faecher_laengs_m"]) > 5 * float(shape["faecher_quer_m"])
    assert float(shape["wahl_laengs_m"]) == pytest.approx(-0.10, abs=1e-6)
    assert float(shape["wahl_quer_m"]) == pytest.approx(0.0, abs=1e-6)
    standing = orakel.fan_shape(0.001 * candidates, shorter, medoid, DT)
    assert all(torch.isnan(value).all() for value in standing.values())


def test_models_and_groups():
    assert len(orakel.GROUPS["orakel"]) == 12 and len(orakel.GROUPS["orakel_probe"]) == 2
    assert orakel.MODELS["egomf_w6b_a_o2s_top15"] == ("egomf_w6b_a", "schonend", 5, 15)
    assert orakel.MODELS["egomf_student_o1s_alle20"] == ("egomf_student", "schonend", 1, 20)
    assert orakel.MODELS["egomf_w6b_a_orakel_medoid"] == ("egomf_w6b_a", "medoid", 5, 1)
    assert orakel.label("egomf_w6b_a_o2max_alle20") == "CAT-K A, O2-argmax, alle 20"
