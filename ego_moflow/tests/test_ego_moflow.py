"""Prüfungen des Ego-MoFlow (Bauplan B8 und Pflicht-Fixes vom 05.12.).

Gleichheit mit dem Original je Person (Teacher und Student), Compact-Masking, Füllplätze, Permutationsäquivarianz
mit geteiltem Startrauschen, p_losses mit fehlendem Ziel (0,0 statt NaN), Ankergruppen = gleicher Gradient wie
ein Durchlauf über alle Fenster, Euler-Weg = FlowMatcher.sample, feste Wahl, differenzierbarer Weg, Medoid und K_eff,
Attention-Auslesung, Gewichte aus dem Teacher, Zuordnung der Teacher-Tabellen, kleiner Lerntest und Fortsetzen
(CPU, sonst GPU), dazu der Merkmalsabgleich mit dem MoFlow-Loader aus agent_flow.
"""
from __future__ import annotations

import contextlib
import json
import math
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from agent_based_pedestrians.data import Observation, Targets
from agent_based_pedestrians.smoke import example
from agent_flow.tests.test_agent_flow import test_features_match_the_moflow_loader  # noqa: F401  (läuft hier mit)

from ego_moflow.attention import read_attention
from ego_moflow.config import Scales, StudentConfig, TeacherConfig, student_cfg, teacher_cfg
from ego_moflow.data import select, training_windows, trim_agents, unnormalize_delta, window_count
from ego_moflow.decide import (
    StudentChooser, TeacherChooser, effective_modes, euler_candidates, fixed_z, medoid_index, mode_switches, rollout,
    start_noise,
)
from ego_moflow.model import (
    LOGGER, EgoMotionTransformer, ScoreHead, _encode, build_student, build_teacher, transfer_teacher_weights,
)
from ego_moflow import train_student, train_teacher

CPU = torch.device("cpu")
SCALES = Scales(feature_min=(-5.0, -1.0, -3.0, -1.0, -2.0, -1.0), feature_max=(15.0, 4.0, 3.0, 1.0, 2.0, 1.0),
                fut_min=(-0.8, -0.4), fut_max=(0.8, 0.4), sigma_data=0.5, normierung="min_max")
QUIET = lambda *_: None  # noqa: E731


@contextlib.contextmanager
def default_dtype(dtype):
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


def walls(count: int):
    obs, _ = example()
    return type(obs.walls)(obs.walls.segments.repeat(count, 1, 1, 1), obs.walls.normals.repeat(count, 1, 1),
                           obs.walls.valid.repeat(count, 1))


def track(persons: int, seed: int):
    """Gerade Bahnen mit etwas Rauschen über 20 Punkte (8 Vergangenheit, 12 Zukunft); einige Punkte fehlen."""
    generator = torch.Generator().manual_seed(seed)
    start = torch.rand(persons, 2, generator=generator) * torch.tensor([10.0, 3.0])
    velocity = (torch.rand(persons, 2, generator=generator) - 0.5) * torch.tensor([2.6, 0.4])
    velocity[:, 0] += torch.sign(velocity[:, 0]) * 0.6
    times = torch.arange(20) * 0.4
    path = start[:, None] + velocity[:, None] * times[None, :, None]
    path = path + 0.02 * torch.randn(persons, 20, 2, generator=generator)
    valid = torch.ones(persons, 20, dtype=torch.bool)
    if persons > 1:
        valid[1, :2] = False          # früher Punkt fehlt
    valid[0, 13:] = False             # Person 0 ab Zukunftsschritt 5 nicht mehr gemessen
    return path, valid


def batch(*specs, pad_to: int | None = None):
    """Szenen ``(Personen, Seed)`` als ein Batch, hinten aufgefüllt (wie der Loader)."""
    count, slots = len(specs), pad_to or max(persons for persons, _ in specs)
    history = torch.zeros(count, slots, 8, 2)
    past_valid = torch.zeros(count, slots, 8, dtype=torch.bool)
    position = torch.zeros(count, slots, 12, 2)
    future_valid = torch.zeros(count, slots, 12, dtype=torch.bool)
    agents = torch.zeros(count, slots, dtype=torch.bool)
    for b, (persons, seed) in enumerate(specs):
        path, valid = track(persons, seed)
        history[b, :persons] = torch.where(valid[:, :8, None], path[:, :8], 0.0)
        past_valid[b, :persons] = valid[:, :8]
        position[b, :persons] = path[:, 8:]
        future_valid[b, :persons] = valid[:, 8:]
        agents[b, :persons] = True
    obs = Observation(history, past_valid, agents, walls(count))
    return obs, Targets(position, future_valid, agents & future_valid.all(-1))


class Source:
    """Künstliche Szenen wie ``RealSource``: Batches zu ``batch_size`` Szenen, feste Teilmenge, Mischen mit Seed."""

    def __init__(self, specs=((3, 1), (4, 2), (3, 3))):
        self.specs = list(specs)

    def size(self, split):
        return len(self.specs)

    def batches(self, split, batch_size, shuffle=False, seed=0, limit=None):
        order = list(range(len(self.specs)))[:limit]
        if shuffle:
            order = [order[index] for index in torch.randperm(len(order),
                                                              generator=torch.Generator().manual_seed(seed)).tolist()]
        for begin in range(0, len(order), batch_size):
            chunk = order[begin:begin + batch_size]
            obs, targets = batch(*(self.specs[index] for index in chunk))
            yield obs, targets, SimpleNamespace(dataset_index=chunk, recording_name=["test"] * len(chunk))


def teacher(seed: int = 0, **changes):
    torch.manual_seed(seed)
    return build_teacher(teacher_cfg(TeacherConfig(**changes), SCALES, CPU))


def student(seed: int = 0, **changes):
    torch.manual_seed(seed)
    return build_student(student_cfg(StudentConfig(**changes), SCALES, CPU))


def random_inputs(batch_size=2, slots=5, real=(5, 3), seed=0, dtype=torch.float64):
    generator = torch.Generator().manual_seed(seed)
    past = (torch.rand(batch_size, slots, 8, 6, generator=generator, dtype=dtype) * 2 - 1)
    context = torch.zeros(batch_size, slots, dtype=torch.bool)
    for b, count in enumerate(real):
        context[b, :count] = True
    valid = context[..., None].expand(batch_size, slots, 8).clone()
    valid[0, 1, :3] = False
    return {"past_traj": past, "context_mask": context, "prediction_mask": context.clone(), "past_valid_mask": valid}


def gradients(module) -> dict:
    return {name: parameter.grad.detach().clone() for name, parameter in module.named_parameters()
            if parameter.grad is not None}


# --- Gleichheit mit dem Original -------------------------------------------------------------------------------

def test_teacher_equals_the_original_called_per_person():
    """Ego-Decoder = Original mit ``prediction_mask`` nur dieser Person (Encoder über alle)."""
    from models.backbone_juelich import JuelichMotionTransformer

    with default_dtype(torch.float64):
        cfg = teacher_cfg(TeacherConfig(), SCALES, CPU)
        torch.manual_seed(0)
        ego = build_teacher(cfg).model.double().eval()
        original = JuelichMotionTransformer(cfg.MODEL, LOGGER, cfg).double().eval()
        original.load_state_dict(ego.state_dict())
        x_data = random_inputs()
        y = torch.randn(2, 20, 5, 2)
        time = torch.rand(2)
        with torch.no_grad():
            out, score = ego(y, time, x_data)
            for b, a in x_data["prediction_mask"].nonzero().tolist():
                one = torch.zeros_like(x_data["prediction_mask"])
                one[b, a] = True
                reference, reference_score = original(y, time, {**x_data, "prediction_mask": one})
                assert torch.allclose(out[b, :, a], reference[b, :, a], atol=1e-12)
                assert torch.allclose(score[b, :, a], reference_score[b, :, a], atol=1e-12)
            assert torch.equal(out[1, :, 3:], torch.zeros_like(out[1, :, 3:]))


def test_student_equals_the_original_called_per_person():
    from models.backbone_juelich import JuelichIMLETransformer

    with default_dtype(torch.float64):
        cfg = student_cfg(StudentConfig(), SCALES, CPU)
        torch.manual_seed(0)
        ego = build_student(cfg).double().eval()
        original = JuelichIMLETransformer(cfg.MODEL, LOGGER, cfg).double().eval()
        original.load_state_dict(ego.state_dict())
        x_data = random_inputs()
        with torch.no_grad():
            torch.manual_seed(5)
            out = ego(x_data, 3)
            for b, a in x_data["prediction_mask"].nonzero().tolist():
                one = torch.zeros_like(x_data["prediction_mask"])
                one[b, a] = True
                torch.manual_seed(5)
                reference = original({**x_data, "prediction_mask": one}, 3)
                assert torch.allclose(out[b, :, :, a], reference[b, :, :, a], atol=1e-12)


def test_agent_order_embedding_is_refused():
    cfg = teacher_cfg(TeacherConfig(), SCALES, CPU)
    cfg.MODEL.USE_AGENT_ORDER_EMBEDDING = True
    with pytest.raises(AssertionError):
        EgoMotionTransformer(cfg.MODEL, LOGGER, cfg)


# --- Compact-Masking, Füllplätze, Permutation -------------------------------------------------------------------

def test_decoder_sees_only_real_persons():
    matcher, model = teacher(), student()
    shapes = []
    hooks = [module.motion_decoder.register_forward_pre_hook(lambda _, args: shapes.append(tuple(args[0].shape)))
             for module in (matcher.model, model)]
    x_data = random_inputs(dtype=torch.float32)
    with torch.no_grad():
        matcher.eval().model(torch.zeros(2, 20, 5, 2), torch.full((2,), 0.3), x_data)
        model.eval().compact(x_data, noise=fixed_z(0))
    for hook in hooks:
        hook.remove()
    assert shapes == [(8, 20, 1, 128), (8, 20, 1, 128)]  # 5 + 3 echte Personen, Student mit M = 1


def test_decoder_in_pieces_gives_the_same_result():
    """Gegen die Grenze der CUDA-Attention (65 535 Zeilen) wird der Decoder gestückelt: gleiche Rechnung."""
    from ego_moflow import model as ego_model

    with default_dtype(torch.float64):
        matcher, network = teacher().double().eval(), student(num_to_gen=4).double().eval()
        x_data = random_inputs()
        y, time = torch.randn(2, 20, 5, 2, generator=torch.Generator().manual_seed(1)), torch.full((2,), 0.3)
        z = torch.randn(2, 4, 128, generator=torch.Generator().manual_seed(2))
        results = []
        for rows in (ego_model.ATTENTION_ROWS, 3 * 20):          # ein Aufruf / Stücke zu 3 Szenen
            with mock.patch.object(ego_model, "ATTENTION_ROWS", rows), torch.no_grad():
                results.append((matcher.model(y, time, x_data), network.compact(x_data, noise=z)[:2]))
    (whole_t, whole_s), (parts_t, parts_s) = results
    for left, right in zip((*whole_t, *whole_s), (*parts_t, *parts_s)):
        assert torch.allclose(left, right, rtol=0, atol=1e-12)


def test_padding_and_other_windows_change_nothing():
    with default_dtype(torch.float64):
        matcher, model = teacher().double().eval(), student().double().eval()
        both = random_inputs(slots=7, real=(4, 3))
        alone = {key: value[1:, :3] for key, value in both.items()}
        start = start_noise(0, torch.float64)
        z = fixed_z(0, dtype=torch.float64)
        with torch.no_grad():
            joint, joint_score = euler_candidates(matcher, both, start)
            single, single_score = euler_candidates(matcher, alone, start)
            assert torch.allclose(joint[1:, :, :3], single, atol=1e-10)
            assert torch.allclose(joint_score[1:, :, :3], single_score, atol=1e-10)
            student_joint, student_single = model(both, noise=z), model(alone, noise=z)
            assert torch.allclose(student_joint[1:, :, :, :3], student_single, atol=1e-10)


def test_shared_start_noise_makes_the_choice_permutation_equivariant():
    """Mit einem gemeinsamen Startrauschen hängt der Schritt einer Person nicht von ihrem Listenplatz ab (F6/W4)."""
    with default_dtype(torch.float64):
        matcher, model = teacher().double().eval(), student().double().eval()
        x_data = random_inputs(batch_size=1, slots=4, real=(4,))
        order = torch.tensor([2, 0, 3, 1])
        permuted = {key: value[:, order] for key, value in x_data.items()}
        start, z = start_noise(0, torch.float64), fixed_z(0, dtype=torch.float64)
        with torch.no_grad():
            values, score = euler_candidates(matcher, x_data, start)
            values_p, score_p = euler_candidates(matcher, permuted, start)
            assert torch.allclose(values_p, values[:, :, order], atol=1e-10)
            assert torch.allclose(score_p, score[:, :, order], atol=1e-10)
            assert torch.equal(score_p.argmax(1), score.argmax(1)[:, order])
            out, out_p = model(x_data, noise=z), model(permuted, noise=z)
            assert torch.allclose(out_p, out[:, :, :, order], atol=1e-10)


# --- Verlust ---------------------------------------------------------------------------------------------------

def test_missing_next_point_is_zero_and_has_no_influence():
    """W3: Fehlt der nächste Punkt, steht 0,0 im Ziel; ein anderer Füllwert ändert keinen Verlust, NaN wird abgelehnt."""
    obs, targets = batch((3, 1), (4, 2))
    x_data, delta, valid = training_windows(obs, targets, SCALES, 0.4)
    missing = x_data["prediction_mask"] & ~valid
    assert bool(missing.any()) and torch.isfinite(x_data["fut_traj"]).all()
    assert torch.equal(x_data["fut_traj"][missing], torch.zeros_like(x_data["fut_traj"][missing]))
    keep = window_count(valid)
    (x_data,) = trim_agents(select(x_data, keep))
    matcher = teacher().eval()

    def loss(inputs):
        with torch.random.fork_rng():
            torch.manual_seed(0)
            return [float(value) for value in matcher(inputs, {"cur_epoch": 0})]

    other = {**x_data, "fut_traj": x_data["fut_traj"].clone()}
    hole = x_data["prediction_mask"] & ~x_data["future_valid_mask"][..., 0]
    assert bool(hole.any())
    other["fut_traj"][hole] = 0.7
    assert loss(x_data) == loss(other)
    other["fut_traj"][hole] = float("nan")
    with pytest.raises(ValueError):
        loss(other)


@pytest.mark.parametrize("groups", [2, 3, 12])
def test_teacher_anchor_groups_weight_like_p_losses(groups):
    """Gruppe g mit n_g / n: derselbe Gradient wie ein ``p_losses`` über alle Fenster (feste Zeit, Rauschen 0)."""
    with default_dtype(torch.float64):
        matcher = teacher(t_schedule="==0.3").double().eval()
        obs, targets = batch((3, 1), (4, 2))
        obs = Observation(obs.history.double(), obs.valid, obs.agents, obs.walls)
        targets = Targets(targets.position.double(), targets.valid, targets.strict)
        results = {}
        with mock.patch.object(torch, "randn_like", torch.zeros_like):
            for count in (1, groups):
                matcher.zero_grad(set_to_none=True)
                info = train_teacher.teacher_step(matcher, obs, targets, SCALES, 0.4, count, 0)
                results[count] = (gradients(matcher), info)
    reference, grouped = results[1][0], results[groups][0]
    assert results[1][1]["windows"] == results[groups][1]["windows"]
    assert reference.keys() == grouped.keys() and len(reference) > 0
    for name in reference:
        assert torch.allclose(reference[name], grouped[name], rtol=1e-8, atol=1e-12), name


def test_student_anchor_groups_give_the_same_gradient():
    with default_dtype(torch.float64):
        model = student().double().eval()
        obs, targets = batch((3, 1), (4, 2))
        obs = Observation(obs.history.double(), obs.valid, obs.agents, obs.walls)
        generator = torch.Generator().manual_seed(3)
        tables = [torch.randn(12, 20, persons, 2, generator=generator, dtype=torch.float64) * 0.3
                  for persons in (3, 4)]
        zeros = lambda *size, **options: torch.zeros(*size, dtype=options.get("dtype"), device=options.get("device"))  # noqa: E731,E501
        results = {}
        with mock.patch.object(torch, "randn", zeros):
            for count in (1, 3):
                model.zero_grad(set_to_none=True)
                train_student.student_step(model, obs, targets, tables, SCALES, 0.4, count)
                results[count] = gradients(model)
    for name in results[1]:
        assert torch.allclose(results[1][name], results[3][name], rtol=1e-8, atol=1e-12), name


def test_group_choice_and_resume_on_a_smaller_card():
    """Gruppenwahl ohne GPU nachgestellt: Spitze 12 GiB geteilt durch die Gruppenzahl.

    Frisch gewinnt die kleinste passende Zahl. Beim Fortsetzen bleibt die gespeicherte Zahl, solange sie passt, auch
    wenn eine kleinere passen würde. Auf einer kleineren Karte wird die nächstgrößere passende genommen.
    """
    from ego_moflow import training

    peak = {"bytes": 0.0}
    tried: list[int] = []

    def run_step(groups: int) -> None:
        tried.append(groups)
        peak["bytes"] = 12 / groups * training.GIB

    def choose(limit, choices=training.GROUP_CHOICES):
        tried.clear()
        return training.choose_groups(run_step, torch.device("cuda"), limit, QUIET, choices)[0]

    cuda = training.torch.cuda
    with mock.patch.object(cuda, "synchronize", QUIET), mock.patch.object(cuda, "empty_cache", QUIET), \
            mock.patch.object(cuda, "reset_peak_memory_stats", QUIET), \
            mock.patch.object(cuda, "max_memory_reserved", lambda *_: peak["bytes"]), \
            mock.patch.object(cuda, "max_memory_allocated", lambda *_: peak["bytes"]), \
            mock.patch.object(training.torch.random, "fork_rng", lambda **_: contextlib.nullcontext()):
        assert choose(5.0) == 3 and tried == [1, 2, 3]                                  # 12, 6, 4 GiB
        assert choose(5.0, training.resume_choices(4)) == 4 and tried == [4]            # passt: bleibt (nicht 3)
        assert choose(3.5, training.resume_choices(3)) == 4 and tried == [3, 4]         # kleinere Karte: 4 statt 3
        with pytest.raises(RuntimeError):
            choose(0.5, training.resume_choices(6))                                     # nichts passt: Abbruch
    assert training.resume_choices(5) == (5, 6, 12)
    assert training.resume_choices(1) == training.GROUP_CHOICES


# --- Ziehen und Wahl ---------------------------------------------------------------------------------------------

def test_euler_candidates_match_flow_matcher_sample():
    matcher = teacher().eval()
    obs, targets = batch((3, 1), (4, 2))
    x_data, _, _ = training_windows(obs, targets, SCALES, 0.4)
    (x_data,) = trim_agents(x_data)
    windows, slots = x_data["context_mask"].shape
    torch.manual_seed(7)
    final, _, _, _, score = matcher.sample(x_data, 20)
    torch.manual_seed(7)
    noise = torch.randn((windows, 20, slots, 2))
    values, own_score = euler_candidates(matcher, x_data, noise[:, :1])
    assert torch.allclose(values, final, atol=1e-6)
    assert torch.allclose(own_score, score, atol=1e-6)


def test_fixed_choice_is_repeatable_and_the_circle_runs():
    obs, _ = batch((3, 1), (4, 2))
    model = student().eval()
    choosers = [TeacherChooser(teacher().eval(), SCALES, start_noise(0), 0.4),
                StudentChooser(model, SCALES, fixed_z(0), 0.4),
                StudentChooser(model, SCALES, fixed_z(0), 0.4, rule="score", score_head=ScoreHead(model.model_cfg))]
    for chooser in choosers:
        first, index = chooser.decide(obs)
        again, index_again = chooser.decide(obs)
        assert torch.equal(first, again) and torch.equal(index, index_again)
        assert torch.equal(first[~obs.agents], torch.zeros_like(first[~obs.agents]))
        positions, chosen = rollout(chooser, obs, horizon=3)
        assert positions.shape == (2, 4, 3, 2) and chosen.shape == (2, 4, 3)
        assert torch.isfinite(positions[obs.agents]).all()
    with pytest.raises(ValueError):
        StudentChooser(model, SCALES, fixed_z(0), 0.4, rule="score")


def test_differentiable_path_reaches_the_positions():
    """W5: Gradient vom gewählten Schritt bis zu den beobachteten Punkten, ohne ``no_grad``/``inference_mode``."""
    obs, _ = batch((3, 1))
    history = obs.history.clone().requires_grad_(True)
    obs = Observation(history, obs.valid, obs.agents, obs.walls)
    chooser = TeacherChooser(teacher().eval(), SCALES, start_noise(0), 0.4)
    candidates, score, _ = chooser.candidates(obs, differentiable=True)
    index = score.argmax(1)
    chosen = candidates.gather(1, index[:, None, :, None].expand(-1, 1, -1, 2))[:, 0]
    chosen[0, 0].sum().backward()
    assert history.grad is not None and torch.isfinite(history.grad).all()
    assert float(history.grad[0, 1:].abs().sum()) > 0  # Nachbarn wirken über den Encoder
    frozen, _, _ = chooser.candidates(obs)
    assert not frozen.requires_grad


def test_medoid_effective_modes_and_switches():
    points = torch.tensor([[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [10.0, 10.0]])
    assert medoid_index(points[None, :, None]).tolist() == [[0]]
    assert effective_modes(torch.tensor([3, 3, 3, 3])) == pytest.approx(1.0)
    assert effective_modes(torch.tensor([0, 1, 2, 3])) == pytest.approx(4.0)
    assert math.isnan(effective_modes(torch.tensor([], dtype=torch.long)))
    base, pushed = torch.tensor([[0, 1, 2]]), torch.tensor([[0, 2, 5]])
    assert mode_switches(base, pushed, torch.tensor([[True, True, False]])) == pytest.approx(0.5)


# --- Attention, Gewichte, Tabellen -------------------------------------------------------------------------------

def test_attention_readout_matches_the_encoder():
    matcher = teacher().eval()
    x_data = random_inputs(batch_size=3, slots=7, real=(7, 4, 2), dtype=torch.float32)
    with torch.no_grad():
        reference, _ = _encode(matcher.model, x_data)
    weights = read_attention(matcher, x_data)
    context = x_data["context_mask"]
    assert torch.allclose(weights["encoder_out"], reference, atol=1e-5)
    assert weights["layers"].shape == (6, 3, 7, 7)
    for name in ("first", "rollout"):
        rows = weights[name][context].sum(-1)
        assert torch.allclose(rows, torch.ones_like(rows), atol=1e-5)
        assert float(weights[name][1, :, 4:].abs().max()) == 0.0 and float(weights[name][1, 4:].abs().max()) == 0.0


def test_student_takes_encoder_and_decoder_from_the_teacher():
    matcher, model = teacher(seed=1), student(seed=2)
    report = transfer_teacher_weights(model, matcher.state_dict())
    teacher_state, student_state = matcher.model.state_dict(), model.state_dict()
    assert report["geladen"]["context_encoder"] > 0 and report["geladen"]["motion_decoder"] > 0
    for key, value in student_state.items():
        if key.startswith("context_encoder") or (key.startswith("motion_decoder") and "adaLN" not in key
                                                 and key in teacher_state
                                                 and teacher_state[key].shape == value.shape):
            assert torch.equal(value, teacher_state[key]), key
    heads = [key for key in student_state if key.startswith("reg_head.") and key in teacher_state]
    assert heads and not all(torch.equal(student_state[key], teacher_state[key]) for key in heads)  # Kopf bleibt neu


def test_teacher_tables_line_up_with_the_windows():
    """Kandidaten je Szene [12,K,n,2] und ihre Zuordnung zu Fenstern und Plätzen eines aufgefüllten Batches."""
    matcher = teacher().eval()
    source = Source()
    start = start_noise(0)
    tables = train_student.teacher_tables(matcher, source, "train", SCALES, 0.4, 2, None, CPU, start=start)
    for index, spec in enumerate(source.specs):
        obs, targets = batch(spec)
        x_data, _, _ = training_windows(obs, targets, SCALES, 0.4)
        with torch.no_grad():
            values, score = euler_candidates(matcher, x_data, start)
        mask = x_data["prediction_mask"]
        own = unnormalize_delta(values, SCALES).permute(0, 2, 1, 3)[mask]
        assert torch.allclose(tables["candidates"][index].permute(0, 2, 1, 3)[mask], own, atol=1e-5)
        assert torch.equal(tables["chosen"][index][mask], score.argmax(1)[mask])
    obs, targets = batch(source.specs[0], source.specs[1])
    pair = [tables["candidates"][0], tables["candidates"][1]]
    x_data, _, _, target = train_student.aligned(obs, targets, SCALES, 0.4, range(3, 7), False, pair)
    for window in range(x_data["context_mask"].shape[0]):
        offset, scene = 3 + window // 2, window % 2
        for slot in x_data["prediction_mask"][window].nonzero().flatten().tolist():
            assert torch.equal(target[window, slot], pair[scene][offset, :, slot])


# --- Lernen und Fortsetzen ---------------------------------------------------------------------------------------

def test_teacher_learns_a_fixed_batch():
    matcher = teacher(t_schedule="==0.5").eval()  # ohne Dropout, feste Zeit
    obs, targets = batch((3, 1), (4, 2))
    x_data, _, valid = training_windows(obs, targets, SCALES, 0.4)
    (x_data,) = trim_agents(select(x_data, window_count(valid)))
    optimizer = torch.optim.AdamW(matcher.parameters(), lr=1e-3)
    losses = []
    with mock.patch.object(torch, "randn_like", torch.zeros_like):
        for _ in range(25):
            optimizer.zero_grad()
            loss, loss_reg, _, _ = matcher(x_data, {"cur_epoch": 0})
            loss.backward()
            optimizer.step()
            losses.append(float(loss_reg))
    assert losses[-1] < 0.5 * losses[0]


def run_teacher(path, resume=False, stop_after=None, device=CPU, **changes):
    config = TeacherConfig(**{"epochs": 2, "batch_size": 2, "val_every": 1, "checkpoint_every": 1, **changes})
    return train_teacher.train(config, path, None, device=device, resume=resume, stop_after=stop_after, log=QUIET,
                               source=Source(), scales=SCALES)


def test_teacher_training_resumes_bit_identically(tmp_path):
    run_teacher(tmp_path / "straight")
    run_teacher(tmp_path / "resumed", stop_after=1)
    run_teacher(tmp_path / "resumed", resume=True)
    straight = torch.load(tmp_path / "straight/checkpoints/last.pt", weights_only=False)
    resumed = torch.load(tmp_path / "resumed/checkpoints/last.pt", weights_only=False)
    for key, value in straight["model"].items():
        assert torch.equal(value, resumed["model"][key]), key
    assert torch.equal(straight["start_noise"], start_noise(0))
    rows = [json.loads(line) for line in (tmp_path / "resumed/metrics.jsonl").read_text().splitlines()]
    assert [row["epoch"] for row in rows] == [1, 2] and all(row["val"]["zielpunkte"] > 0 for row in rows)
    for key in ("top1_cm", "min_of_20_cm", "medoid_cm", "loss_reg_m", "loss_cls", "k_eff_gewaehlt", "k_eff_gewinner"):
        assert math.isfinite(rows[-1]["val"][key]), key
    assert rows[-1]["val"]["min_of_20_cm"] <= rows[-1]["val"]["top1_cm"] + 1e-9
    assert (tmp_path / "resumed/checkpoints/epoch_001.pt").is_file()
    assert (tmp_path / "resumed/checkpoints/epoch_002.pt").is_file()
    loaded, scales, start, _ = train_teacher.load_teacher(tmp_path / "straight/checkpoints/epoch_002.pt")
    assert scales == SCALES and torch.equal(start, start_noise(0)) and not loaded.training
    with pytest.raises(FileExistsError):
        run_teacher(tmp_path / "straight")


# Nur CUDA: Auf MPS fehlt ``aten::_nested_tensor_from_mask_left_aligned``, das der Encoder des Originals
# (``nn.TransformerEncoder``) im Auswertungsmodus aufruft; MPS ist für diesen Lauf nicht vorgesehen.
ACCELERATORS = ["cuda"] if torch.cuda.is_available() else []


@pytest.mark.parametrize("device", ACCELERATORS or [pytest.param("keins", marks=pytest.mark.skip(
    reason="kein CUDA"))])
def test_teacher_resumes_on_the_accelerator(tmp_path, device):
    """W8: Checkpoints werden auf die CPU geladen, die Zufallszustände bleiben CPU-Tensoren."""
    target = torch.device(device)
    run_teacher(tmp_path / "resumed", stop_after=1, device=target, epochs=2)
    run_teacher(tmp_path / "resumed", resume=True, device=target, epochs=2)
    resumed = torch.load(tmp_path / "resumed/checkpoints/last.pt", map_location="cpu", weights_only=False)
    assert resumed["epoch"] == 1 and resumed["torch_rng"].device.type == "cpu"


@pytest.fixture(scope="module")
def teacher_checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("teacher")
    run_teacher(path, epochs=1)
    return path / "checkpoints" / "last.pt"


def run_student(teacher_path, path, resume=False, stop_after=None):
    config = StudentConfig(epochs=2, batch_size=2, val_every=1, checkpoint_every=1, score_epochs=1, z_probe_seeds=(1,))
    return train_student.train(config, teacher_path, path, None, resume=resume, stop_after=stop_after, log=QUIET,
                               source=Source())


def test_student_job_runs_all_stages_and_resumes(tmp_path, teacher_checkpoint):
    run_student(teacher_checkpoint, tmp_path / "straight")
    run_student(teacher_checkpoint, tmp_path / "resumed", stop_after=1)
    run_student(teacher_checkpoint, tmp_path / "resumed", resume=True)
    for name in ("last.pt", "score_last.pt"):
        straight = torch.load(tmp_path / "straight/checkpoints" / name, weights_only=False)
        resumed = torch.load(tmp_path / "resumed/checkpoints" / name, weights_only=False)
        for key, value in straight["model"].items():
            # Lokal bitgleich; auf Rechnern mit vielen Kernen (Cluster) summieren manche CPU-Operationen in wechselnder
            # Reihenfolge, daher Rundungstoleranz. Falscher Zufall oder Zustand beim Fortsetzen läge weit darüber.
            assert torch.allclose(value, resumed["model"][key], rtol=1e-4, atol=1e-6), (name, key)
    rows = [json.loads(line) for line in (tmp_path / "resumed/metrics.jsonl").read_text().splitlines()]
    assert [(row["stufe"], row["epoch"]) for row in rows] == [("student", 1), ("student", 2), ("kopf", 1)]
    assert rows[-1]["val"]["wahl"] == "kopf" and rows[0]["val"]["wahl"] == "medoid"
    probe = json.loads((tmp_path / "resumed/z_probe.json").read_text())
    assert [row["z_seed"] for row in probe["proben"]] == [1]
    assert math.isfinite(probe["proben"][0]["abstand_zur_wahl_mit_z0_cm"])
    model, scales, z, payload = train_student.load_student(tmp_path / "straight/checkpoints/last.pt")
    assert torch.equal(z, fixed_z(0)) and payload["teacher"]["sha256"]
    head = train_student.load_score_head(tmp_path / "straight/checkpoints/score_last.pt", model)
    obs, _ = batch((3, 1))
    step, _ = StudentChooser(model, scales, z, 0.4, rule="score", score_head=head).decide(obs)
    assert torch.isfinite(step).all()
    with pytest.raises(FileExistsError):
        run_student(teacher_checkpoint, tmp_path / "straight")
