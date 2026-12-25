"""Korrektheitstests fuer die Social-GRU (simple_social_step)."""

from __future__ import annotations

import math

import numpy as np
import torch

import simple_social_step  # noqa: F401  (richtet moflow_official-Pfad ein)
from simple_social_step.data import collate_scenes
from simple_social_step.intervention import (
    direct_effect_matrix,
    gate_effect,
    local_position_jacobian,
    past_position_gradient,
    state_before_step,
)
from simple_social_step.metrics import MetricAccumulator, masked_position_loss
from simple_social_step.model import (
    SocialGRU,
    SocialGRUConfig,
    constant_velocity,
    edge_gate,
)

NORMALIZATION = {
    "position_min": [-7.0, -1.5],
    "position_max": [7.2, 4.9],
    "velocity_min": [-2.2, -1.6],
    "velocity_max": [2.4, 1.8],
}


def make_model(seed: int = 0, use_social: bool = True, dtype=torch.float64) -> SocialGRU:
    torch.manual_seed(seed)
    model = SocialGRU(
        SocialGRUConfig(hidden_dim=16, pair_hidden_dim=16, message_dim=8, bandwidth_m=1.5,
                        use_social=use_social),
        NORMALIZATION,
    )
    # Ungelernt ist der Kopf null (= Constant Velocity). Fuer nichttriviale
    # Tests die letzte Schicht zufaellig belegen.
    torch.nn.init.normal_(model.head[-1].weight, std=0.3)
    torch.nn.init.normal_(model.head[-1].bias, std=0.05)
    return model.to(dtype).eval()


def make_scene(batch=2, agents=5, past=8, seed=1, dtype=torch.float64):
    generator = torch.Generator().manual_seed(seed)
    start = torch.rand((batch, agents, 1, 2), generator=generator, dtype=dtype) * torch.tensor(
        [6.0, 3.0], dtype=dtype
    )
    velocity = (torch.rand((batch, agents, 1, 2), generator=generator, dtype=dtype) - 0.5) * 2.0
    steps = torch.arange(past, dtype=dtype)[None, None, :, None] * 0.4
    noise = torch.randn((batch, agents, past, 2), generator=generator, dtype=dtype) * 0.02
    past_position = start + steps * velocity + noise
    past_valid = torch.ones((batch, agents, past), dtype=torch.bool)
    past_valid[0, 1, :5] = False  # teilweise Vergangenheit
    past_valid[1, 2, :7] = False  # nur der Ankerpunkt
    past_position = torch.where(past_valid[..., None], past_position, torch.zeros_like(past_position))
    agent_mask = torch.ones((batch, agents), dtype=torch.bool)
    return past_position, past_valid, agent_mask


def test_permutation_equivariance():
    model = make_model()
    past, valid, mask = make_scene()
    permutation = torch.tensor([3, 0, 4, 2, 1])
    out = model.rollout(past, valid, mask).positions
    out_perm = model.rollout(past[:, permutation], valid[:, permutation], mask[:, permutation]).positions
    torch.testing.assert_close(out_perm, out[:, permutation])


def test_padding_has_no_effect():
    model = make_model()
    past, valid, mask = make_scene()
    extra = 3
    garbage = torch.randn((past.shape[0], extra, past.shape[2], 2), dtype=past.dtype) * 50
    padded_past = torch.cat((past, garbage), dim=1)
    padded_valid = torch.cat((valid, torch.ones((past.shape[0], extra, past.shape[2]), dtype=torch.bool)), dim=1)
    padded_mask = torch.cat((mask, torch.zeros((past.shape[0], extra), dtype=torch.bool)), dim=1)
    out = model.rollout(past, valid, mask).positions
    out_padded = model.rollout(padded_past, padded_valid, padded_mask).positions
    torch.testing.assert_close(out_padded[:, : past.shape[1]], out)
    assert torch.all(out_padded[:, past.shape[1]:] == 0)


def test_missing_past_points_are_never_read():
    model = make_model()
    past, valid, mask = make_scene()
    altered = past.clone()
    altered[~valid] = torch.randn_like(altered[~valid]) * 100 + 7
    altered[0, 1, :5] = float("nan")  # auch NaN darf nicht durchschlagen
    out = model.rollout(past, valid, mask).positions
    out_altered = model.rollout(altered, valid, mask).positions
    torch.testing.assert_close(out_altered, out)


def test_single_point_means_unknown_velocity_and_untouched_hidden():
    model = make_model()
    past, valid, mask = make_scene()
    state = model.encode_history(past, valid, mask)
    assert not bool(state.velocity_known[1, 2])  # nur Ankerpunkt
    assert bool(state.velocity_known[0, 0])
    assert torch.all(state.velocity[1, 2] == 0)
    # Hidden State nach nur einem gueltigen Punkt = ein einziges Zellupdate.
    single = model.history_cell(
        model.agent_features(past[1, 2, -1][None], torch.zeros((1, 2), dtype=past.dtype),
                             torch.zeros(1, dtype=torch.bool)),
        model.initial_hidden[None],
    )[0]
    torch.testing.assert_close(state.hidden[1, 2], single)


def test_simultaneous_update():
    model = make_model()
    past, valid, mask = make_scene()
    state0 = model.encode_history(past, valid, mask)
    rollout = model.rollout(past, valid, mask, horizon=2)
    step1 = model.step(state0, mask)
    torch.testing.assert_close(rollout.displacements[:, :, 0], step1.displacement)
    step2 = model.step(step1.state, mask)
    torch.testing.assert_close(rollout.displacements[:, :, 1], step2.displacement)
    # Kontrolle der Testschaerfe: ein sequentielles Update (Person 0 zuerst
    # bewegt) haette fuer Person 1 ein anderes Ergebnis geliefert.
    moved = state0.clone()
    moved.position[:, 0] = step1.state.position[:, 0]
    sequential = model.step(moved, mask).displacement[:, 1]
    assert not torch.allclose(sequential, step1.displacement[:, 1])


def test_no_future_tensors_needed_and_no_leakage():
    def item(future_scale: float, future_valid_value: bool):
        agents, past, future = 3, 8, 12
        past_abs = torch.stack(
            [torch.stack((torch.linspace(0, 2.8, past) + a, torch.full((past,), 1.0 + a)), -1)
             for a in range(agents)]
        )
        past_rel = past_abs - past_abs[:, -1:]
        vel = torch.zeros_like(past_abs)
        vel[:, 1:] = (past_abs[:, 1:] - past_abs[:, :-1]) / 0.4
        features = torch.cat((past_abs, past_rel, vel), -1)
        fut = torch.randn((agents, future, 2)) * future_scale
        future_valid = torch.full((agents, future), future_valid_value)
        future_valid[0] = True
        return {
            "indexes": torch.tensor([0], dtype=torch.int32),
            "past_traj": features, "fut_traj": fut,
            "past_traj_original_scale": features, "fut_traj_original_scale": fut,
            "fut_traj_vel": torch.zeros_like(fut),
            "context_mask": torch.ones(agents, dtype=torch.bool),
            "prediction_mask": torch.ones(agents, dtype=torch.bool),
            "target_mask": future_valid.all(dim=1),
            "past_valid_mask": torch.ones((agents, past), dtype=torch.bool),
            "future_valid_mask": future_valid,
            "agent_ids": torch.arange(agents), "scene_id": torch.tensor(0),
            "start_frame": torch.tensor(0), "recording_name": "synthetic", "dataset_index": 0,
        }

    model = make_model(dtype=torch.float32)
    first = collate_scenes([item(1.0, True)])
    second = collate_scenes([item(500.0, False)])
    for key in ("past_position", "past_valid", "agent_mask"):
        torch.testing.assert_close(getattr(first.inputs, key), getattr(second.inputs, key))
    assert not hasattr(first.inputs, "future_position")
    a = model.rollout(first.inputs.past_position, first.inputs.past_valid, first.inputs.agent_mask)
    b = model.rollout(second.inputs.past_position, second.inputs.past_valid, second.inputs.agent_mask)
    torch.testing.assert_close(a.positions, b.positions)


def test_loss_ignores_filled_tails():
    predicted = torch.randn((2, 3, 12, 2), requires_grad=True)
    future = torch.randn((2, 3, 12, 2))
    valid = torch.ones((2, 3, 12), dtype=torch.bool)
    valid[0, 1, 6:] = False
    valid[1, 2, :] = False
    corrupted = future.clone()
    corrupted[~valid] = float("nan")  # aufgefuellte Werte sind keine Ground Truth
    loss_clean, count = masked_position_loss(predicted, future, valid)
    loss_corrupt, _ = masked_position_loss(predicted, corrupted, valid)
    assert int(count) == int(valid.sum())
    torch.testing.assert_close(loss_clean, loss_corrupt)
    loss_corrupt.backward()
    assert torch.isfinite(predicted.grad).all()
    assert torch.all(predicted.grad[~valid] == 0)
    manual = (predicted - future).norm(dim=-1)[valid].mean()
    torch.testing.assert_close(loss_clean, manual, atol=1e-5, rtol=1e-5)


def test_snapshot_clone_without_mutation_and_consistent_continuation():
    model = make_model()
    past, valid, mask = make_scene()
    inputs = type("Inputs", (), {"past_position": past, "past_valid": valid, "agent_mask": mask})
    snapshot = state_before_step(model, inputs, step_h=4)
    reference = snapshot.clone()
    effect = gate_effect(model, inputs, 0, receiver=0, sender=2, step_h=4, snapshot=snapshot)
    for name in ("position", "velocity", "velocity_known", "hidden"):
        assert torch.equal(getattr(snapshot, name), getattr(reference, name))
    with torch.no_grad():
        full = model.rollout(past, valid, mask).positions
    np.testing.assert_allclose(effect.original_positions, full[0, :, 3:].numpy(), atol=1e-10)


def test_gate_direction_and_step_restriction():
    model = make_model()
    past, valid, mask = make_scene()
    batch_size, agents = mask.shape
    receiver, sender, step_h = 0, 2, 4
    gate = edge_gate(batch_size, agents, 0, receiver, sender, dtype=past.dtype)
    original = model.rollout(past, valid, mask)
    intervened = model.rollout(past, valid, mask, gates={step_h: gate})
    # Vor h identisch.
    torch.testing.assert_close(
        intervened.positions[:, :, : step_h - 1], original.positions[:, :, : step_h - 1]
    )
    difference = (intervened.displacements[:, :, step_h - 1] - original.displacements[:, :, step_h - 1]).norm(dim=-1)
    assert difference[0, receiver] > 1e-8  # j->i wirkt auf i
    others = torch.ones_like(difference, dtype=torch.bool)
    others[0, receiver] = False
    assert torch.all(difference[others] < 1e-12)  # nicht auf j, nicht auf andere, nicht auf Szene 1
    # Umgekehrte Richtung i->j veraendert stattdessen j.
    reverse = edge_gate(batch_size, agents, 0, sender, receiver, dtype=past.dtype)
    reversed_out = model.rollout(past, valid, mask, gates={step_h: reverse})
    reverse_difference = (reversed_out.displacements[:, :, step_h - 1] - original.displacements[:, :, step_h - 1]).norm(dim=-1)
    assert reverse_difference[0, sender] > 1e-8
    assert reverse_difference[0, receiver] < 1e-12
    # Nur Schritt h ist gegated: ab h+1 laeuft der Rest frei weiter, aber die
    # Gates selbst gelten nur in h (gleiche Folge wie Gate nur in h).
    later = model.rollout(past, valid, mask, gates={step_h: gate, step_h + 1: torch.ones_like(gate)})
    torch.testing.assert_close(later.positions, intervened.positions)


def test_gate_keeps_denominator_fixed():
    model = make_model()
    past, valid, mask = make_scene()
    state = model.encode_history(past, valid, mask)
    receiver, sender = 1, 3
    message, weight, pair_message = model.social_message(state, mask, return_pairs=True)
    gate = edge_gate(*mask.shape, 0, receiver, sender, dtype=past.dtype)
    gated, _, _ = model.social_message(state, mask, gate=gate)
    denominator = 1.0 + weight[0, receiver].sum()
    expected = message[0, receiver] - weight[0, receiver, sender] * pair_message[0, receiver, sender] / denominator
    torch.testing.assert_close(gated[0, receiver], expected)
    untouched = torch.ones(mask.shape, dtype=torch.bool)
    untouched[0, receiver] = False
    torch.testing.assert_close(gated[untouched], message[untouched])


def test_direct_effect_matrix_matches_single_edge_gates():
    model = make_model()
    past, valid, mask = make_scene()
    state = model.encode_history(past, valid, mask)
    matrix = direct_effect_matrix(model, state, mask, batch_index=0)
    base = model.step(state, mask).displacement[0]
    for receiver, sender in ((0, 1), (3, 4), (2, 0)):
        gate = edge_gate(*mask.shape, 0, receiver, sender, dtype=past.dtype)
        single = model.step(state, mask, gate=gate).displacement[0, receiver] - base[receiver]
        torch.testing.assert_close(matrix[receiver, sender].to(single.dtype), single, atol=1e-6, rtol=1e-6)


def test_control_without_social_path_has_zero_gate_effect():
    model = make_model(use_social=False)
    past, valid, mask = make_scene()
    state = model.encode_history(past, valid, mask)
    assert torch.all(direct_effect_matrix(model, state, mask, 0) == 0)
    inputs = type("Inputs", (), {"past_position": past, "past_valid": valid, "agent_mask": mask})
    effect = gate_effect(model, inputs, 0, receiver=0, sender=1, step_h=2)
    assert effect.direct_cm == 0.0
    assert np.all(effect.receiver_divergence_m == 0)
    jacobian = local_position_jacobian(model, state, mask, 0, receiver=0)
    assert torch.all(jacobian[1:] == 0)  # nur die eigene Position wirkt


def test_local_jacobian_matches_finite_differences():
    model = make_model()
    past, valid, mask = make_scene()
    state = model.encode_history(past, valid, mask)
    receiver = 0
    jacobian = local_position_jacobian(model, state, mask, 0, receiver)
    eps = 1e-6
    for sender in (1, 2):
        for coordinate in range(2):
            plus, minus = state.clone(), state.clone()
            plus.position[0, sender, coordinate] += eps
            minus.position[0, sender, coordinate] -= eps
            numeric = (
                model.step(plus, mask).displacement[0, receiver]
                - model.step(minus, mask).displacement[0, receiver]
            ) / (2 * eps)
            torch.testing.assert_close(jacobian[sender, :, coordinate], numeric, atol=1e-7, rtol=1e-5)
    assert jacobian[1:].abs().sum() > 0  # nichtdegeneriert: Nachbarn wirken


def test_past_position_gradient_matches_finite_differences():
    model = make_model()
    past, valid, mask = make_scene()
    inputs = type("Inputs", (), {"past_position": past, "past_valid": valid, "agent_mask": mask})
    receiver, step_h, component = 0, 3, 1
    gradient = past_position_gradient(model, inputs, 0, receiver, step_h, component)
    eps = 1e-6
    for agent, time, coordinate in ((2, 7, 0), (2, 5, 1), (0, 6, 0), (1, 6, 1)):
        plus, minus = past.clone(), past.clone()
        plus[0, agent, time, coordinate] += eps
        minus[0, agent, time, coordinate] -= eps
        value = lambda tensor: model.rollout(tensor, valid, mask, horizon=step_h).displacements[  # noqa: E731
            0, receiver, step_h - 1, component
        ]
        with torch.no_grad():
            numeric = (value(plus) - value(minus)) / (2 * eps)
        assert math.isclose(float(gradient[agent, time, coordinate].detach()), float(numeric), rel_tol=1e-4, abs_tol=1e-8)
    # Unbeobachtete Punkte (Person 1, t<5) erhalten exakt 0.
    assert torch.all(gradient[1, :5] == 0)


def test_untrained_velocity_residual_equals_constant_velocity():
    torch.manual_seed(0)
    model = SocialGRU(SocialGRUConfig(hidden_dim=8, pair_hidden_dim=8, message_dim=4), NORMALIZATION).double()
    past, valid, mask = make_scene()
    predicted = model.rollout(past, valid, mask).positions
    reference = constant_velocity(past, valid, mask)
    torch.testing.assert_close(predicted, reference)


def test_metric_accumulator_k1_matches_manual_mean():
    accumulator = MetricAccumulator(num_steps=12, dt=0.4)
    distances = torch.rand((3, 1, 4, 12), dtype=torch.float64)
    target = torch.tensor([[1, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]], dtype=torch.bool)
    valid = torch.ones((3, 4, 12), dtype=torch.bool)
    accumulator.add(distances, target, valid, torch.ones((3, 4), dtype=torch.bool))
    summary = accumulator.summary("test")
    manual_ade = distances[:, 0][target].mean().item()
    manual_fde = distances[:, 0, :, -1][target].mean().item()
    assert math.isclose(summary["ADE"][-1], manual_ade, rel_tol=1e-9)
    assert math.isclose(summary["FDE"][-1], manual_fde, rel_tol=1e-9)
    assert summary["num_target_slots"] == 3 and summary["num_target_scenes"] == 2
    scene_means = [distances[0, 0, :2].mean().item(), distances[1, 0, :1].mean().item()]
    assert math.isclose(summary["JADE"][-1], float(np.mean(scene_means)), rel_tol=1e-9)
    np.testing.assert_allclose(
        summary["per_step_error_m"], distances[:, 0][target].mean(dim=0).numpy(), rtol=1e-9
    )


def test_gradients_flow_through_free_rollout_without_detach():
    model = make_model(dtype=torch.float32)
    past, valid, mask = make_scene(dtype=torch.float32)
    output = model.rollout(past, valid, mask, horizon=12)
    output.positions[:, :, -1].sum().backward()
    # Der letzte Schritt muss Gradienten bis in die History-GRU tragen.
    assert model.history_cell.weight_ih.grad.abs().sum() > 0
    assert model.pair_geometry.weight.grad.abs().sum() > 0


def test_curriculum_and_learning_rate_schedule():
    from simple_social_step.train import curriculum_horizon, learning_rate_at

    curriculum = [[0.0, 1], [0.03, 4], [0.08, 8], [0.15, 12]]
    assert curriculum_horizon(curriculum, 0.0, 12) == 1
    assert curriculum_horizon(curriculum, 0.05, 12) == 4
    assert curriculum_horizon(curriculum, 0.10, 12) == 8
    assert curriculum_horizon(curriculum, 0.99, 12) == 12
    training = {"learning_rate": 1e-3, "lr_schedule": "cosine", "lr_min_ratio": 0.05}
    assert math.isclose(learning_rate_at(training, 0.0), 1e-3)
    assert math.isclose(learning_rate_at(training, 1.0), 5e-5)
    assert learning_rate_at(training, 0.5) < 1e-3
    assert learning_rate_at({"learning_rate": 1e-3}, 0.7) == 1e-3


def make_gated_model(seed: int = 3) -> SocialGRU:
    torch.manual_seed(seed)
    model = SocialGRU(
        SocialGRUConfig(hidden_dim=16, pair_hidden_dim=16, message_dim=8, pair_gate=True),
        NORMALIZATION,
    )
    torch.nn.init.normal_(model.head[-1].weight, std=0.3)
    torch.nn.init.normal_(model.pair_score.weight, std=0.5)
    return model.double().eval()


def test_pair_gate_keeps_equivariance_padding_and_fixed_denominator():
    model = make_gated_model()
    past, valid, mask = make_scene()
    permutation = torch.tensor([4, 2, 0, 1, 3])
    out = model.rollout(past, valid, mask).positions
    permuted = model.rollout(past[:, permutation], valid[:, permutation], mask[:, permutation]).positions
    torch.testing.assert_close(permuted, out[:, permutation])
    padded = model.rollout(
        torch.cat((past, torch.randn((2, 2, 8, 2), dtype=past.dtype) * 9), dim=1),
        torch.cat((valid, torch.ones((2, 2, 8), dtype=torch.bool)), dim=1),
        torch.cat((mask, torch.zeros((2, 2), dtype=torch.bool)), dim=1),
    ).positions
    torch.testing.assert_close(padded[:, :5], out)
    state = model.encode_history(past, valid, mask)
    message, weight, pair_message = model.social_message(state, mask, return_pairs=True)
    plain = torch.exp(-0.5 * ((state.position[:, None] - state.position[:, :, None]) ** 2).sum(-1) / 1.5**2)
    assert torch.all(weight[0, 0, 1:] < plain[0, 0, 1:])  # gelerntes Gewicht < 1 * Distanzgewicht
    gate = edge_gate(*mask.shape, 0, 2, 4, dtype=past.dtype)
    gated, _, _ = model.social_message(state, mask, gate=gate)
    expected = message[0, 2] - weight[0, 2, 4] * pair_message[0, 2, 4] / (1.0 + weight[0, 2].sum())
    torch.testing.assert_close(gated[0, 2], expected)


def test_pair_gate_jacobian_matches_finite_differences():
    model = make_gated_model()
    past, valid, mask = make_scene()
    state = model.encode_history(past, valid, mask)
    jacobian = local_position_jacobian(model, state, mask, 0, receiver=1)
    eps = 1e-6
    for sender in (0, 3):
        for coordinate in range(2):
            plus, minus = state.clone(), state.clone()
            plus.position[0, sender, coordinate] += eps
            minus.position[0, sender, coordinate] -= eps
            numeric = (model.step(plus, mask).displacement[0, 1] - model.step(minus, mask).displacement[0, 1]) / (2 * eps)
            torch.testing.assert_close(jacobian[sender, :, coordinate], numeric, atol=1e-7, rtol=1e-5)


def test_person_step_effects_match_single_edge_gates():
    from simple_social_step.person_influence import step_edge_effects

    for model in (make_model(), make_gated_model()):
        past, valid, mask = make_scene()
        inputs = type("Inputs", (), {"past_position": past[:1], "past_valid": valid[:1], "agent_mask": mask[:1]})
        target, horizon = 0, 5
        result = step_edge_effects(model, inputs, target, horizon)
        assert result["predictions"].shape == (5, horizon, 2)
        with torch.no_grad():
            full = model.rollout(past[:1], valid[:1], mask[:1], horizon=horizon)
        np.testing.assert_allclose(result["predictions"], full.positions[0].numpy(), atol=1e-10)
        for step_h, sender in ((1, 2), (4, 3)):
            gate = edge_gate(1, 5, 0, target, sender, dtype=past.dtype)
            with torch.no_grad():
                changed = model.rollout(past[:1], valid[:1], mask[:1], horizon=step_h, gates={step_h: gate})
            expected = changed.displacements[0, target, step_h - 1] - full.displacements[0, target, step_h - 1]
            np.testing.assert_allclose(result["effect_vector_m"][step_h - 1, sender], expected.numpy(), atol=1e-6)
        assert np.all(result["effect_vector_m"][:, target] == 0)
        shares = result["weight_share"]
        assert np.all(shares.sum(axis=1) < 1.0)
        # Gemeinsamer Effekt = alle Nachrichten an das Ziel in diesem Schritt aus.
        silent = torch.ones((1, 5, 5), dtype=past.dtype)
        silent[0, target] = 0
        with torch.no_grad():
            alone = model.rollout(past[:1], valid[:1], mask[:1], horizon=2, gates={2: silent})
        expected = alone.displacements[0, target, 1] - full.displacements[0, target, 1]
        np.testing.assert_allclose(result["collective_effect_vector_m"][1], expected.numpy(), atol=1e-6)


def test_best_run_selection_uses_validation_only(tmp_path):
    import json

    from simple_social_step.compare_gif import select_best_run

    def make_run(name, val_ade, test_ade):
        run = tmp_path / name
        (run / "eval_val").mkdir(parents=True)
        (run / "eval_test").mkdir()
        manifest = {"seed": 1, "settings": {"model": {"bandwidth_m": 1.5}}, "best": {"update": 5}}
        (run / "run_manifest.json").write_text(json.dumps(manifest))
        for split, value in (("val", val_ade), ("test", test_ade)):
            payload = {"protocols": {"social_gru": {"ADE": [value], "FDE": [2 * value]}}}
            (run / f"eval_{split}" / f"metrics_{split}.json").write_text(json.dumps(payload))

    make_run("full_seed1", 0.34, 0.20)  # auf Test besser, auf val schlechter
    make_run("full_seed2", 0.33, 0.40)
    make_run("full_nosocial_seed1", 0.10, 0.10)  # Ablation zaehlt nicht
    best, rows = select_best_run(tmp_path)
    assert best.name == "full_seed2"
    assert [row["run"] for row in rows] == ["full_seed2", "full_seed1"]


def test_edge_stability_ranks_strongest_sender_and_reference_distance():
    from simple_social_step.edge_stability import average_ranks, pick_per_receiver, spearman, stability_report

    np.testing.assert_allclose(average_ranks(np.array([3.0, 1.0, 3.0, 2.0])), [3.5, 1.0, 3.5, 2.0])
    values = np.array([0.1, 0.4, 0.2, 0.9])
    assert math.isclose(spearman(values, 2 * values + 1), 1.0)
    assert math.isclose(spearman(values, -values), -1.0)
    # Gleichstand: die erste Zeile in Dateireihenfolge gewinnt
    key = np.array([0, 0, 0, 1, 1])
    effect = np.array([0.5, 0.7, 0.7, 0.2, 0.1])
    assert pick_per_receiver(key, effect, largest=True) == {0: 1, 1: 3}
    assert pick_per_receiver(key, effect, largest=False) == {0: 0, 1: 4}

    def edges(effects, distances):
        return {
            "dataset_index": np.zeros(4, dtype=np.int64), "receiver": np.array([0, 0, 1, 1]),
            "sender": np.array([1, 2, 0, 2]), "receiver_is_target": np.ones(4, dtype=np.int64),
            "distance_m": np.array(distances, dtype=float), "direct_cm": np.array(effects, dtype=float),
        }

    # Kante 1->2 liegt nur im Referenzlauf a ueber 3 m und faellt fuer beide aus der Rangkorrelation
    runs = {"a": edges([1.0, 2.0, 3.0, 9.0], [0.5, 1.5, 0.5, 4.0]),
            "b": edges([2.0, 1.0, 3.0, 5.0], [0.5, 1.5, 0.5, 0.5])}
    report = stability_report(runs, {"a": "X", "b": "X"}, reference="a")
    pair = report["pairs"][0]
    assert report["num_target_receivers"] == 2 and report["num_edges_compared"] == 3
    assert math.isclose(pair["spearman"], spearman(np.array([1.0, 2.0, 3.0]), np.array([2.0, 1.0, 3.0])))
    assert math.isclose(pair["same_strongest_sender"], 0.5)  # Empfaenger 0: 2 gegen 1, Empfaenger 1: 2 gegen 2
    assert math.isclose(report["runs"]["a"]["strongest_is_nearest"], 0.0)
    assert math.isclose(report["runs"]["b"]["strongest_is_nearest"], 0.5)
    assert report["groups"][0]["num_pairs"] == 1

    misaligned = edges([1.0, 2.0, 3.0, 9.0], [0.5, 1.5, 0.5, 4.0])
    misaligned["sender"] = np.array([2, 1, 0, 2])
    try:
        stability_report({"a": runs["a"], "c": misaligned}, {"a": "X", "c": "X"}, reference="a")
    except ValueError:
        pass
    else:
        raise AssertionError("verschobene Kanten muessen abgelehnt werden")
