"""D3 (28.11.): Paar-Relativvektor-Verlust auf kausalen CVM-Paaren und t-Gewichtung im Fluss.

Pflicht-Tests T1–T6 aus dem Bauplan ``docs/gemini_einarbeitung_2026-11-25/vorschlaege/
2026-11-28_bauplan_moflow_d3_fuer_claude.md`` (Baustein 6). Die alten Wege (D1, D2, D2a und älter)
prüfen die übrigen Tests und der bitgenaue Vergleich mit gespeicherten Vorhersagen und Verlusten.
"""

import copy
import glob
import json
import logging
import math

import pytest
import torch
import torch.nn as nn
import yaml
from easydict import EasyDict

import moflow_objectives
import moflow_objectives.flow_matcher as flow_matcher_module
from moflow_objectives.flow_matcher import ObjectiveFlowMatcher, ObjectiveSettings, flow_time_weight_norm
from moflow_objectives.losses import causal_pair_weights, weighted_relative_error
from moflow_objectives.variants import (D3_FLOW_TIME_EPS, D3_PAIR_REL_BANDWIDTH_M, D3_PAIR_REL_RADIUS_M,
                                        D3_PAIR_REL_WEIGHT, DECODER_V2, VARIANTS, variant_config)

from models.flow_matching import FlowMatcher
from utils.normalization import normalize_min_max

ROOT = moflow_objectives.ROOT
DT = 0.4
NEW_KEYS = ("pair_rel_weight", "pair_rel_bandwidth_m", "pair_rel_radius_m", "flow_time_eps")
D3_OBJECTIVE = {"pair_rel_weight": D3_PAIR_REL_WEIGHT, "pair_rel_bandwidth_m": D3_PAIR_REL_BANDWIDTH_M,
                "pair_rel_radius_m": D3_PAIR_REL_RADIUS_M, "flow_time_eps": D3_FLOW_TIME_EPS}


def past_from(anchor, velocity, frames=8):
    """``[B,A,P,6]`` wie ``past_traj_original_scale``: Lage 0:2, Lage zum Anker 2:4, Geschwindigkeit 4:6."""
    anchor = torch.as_tensor(anchor, dtype=torch.float32)
    velocity = torch.as_tensor(velocity, dtype=torch.float32)
    back = torch.arange(frames - 1, -1, -1, dtype=torch.float32) * DT  # Zeit vor dem Anker
    position = anchor[:, :, None] - back[None, None, :, None] * velocity[:, :, None]
    relative = position - anchor[:, :, None]
    speed = velocity[:, :, None].expand_as(position).clone()
    speed[:, :, 0] = 0.0  # wie _velocity im DataLoader: der erste Punkt hat keinen Vorgänger
    return torch.cat((position, relative, speed), dim=-1)


def random_scene(seed=0, batch=2, agents=7, steps=5):
    generator = torch.Generator().manual_seed(seed)
    anchor = torch.rand(batch, agents, 2, generator=generator) * torch.tensor([6.0, 3.0])
    velocity = torch.randn(batch, agents, 2, generator=generator) * 0.8
    valid = torch.ones(batch, agents, steps, dtype=torch.bool)
    valid[0, 2, 3:] = False  # Teilzukunft
    valid[1, 4, :2] = False
    valid[1, 6] = False  # Polsterplatz
    return past_from(anchor, velocity), valid, generator


def explicit_relative_error(diff, weights):
    """Doppelsumme Σ_f Σ_i,j W·‖e_i − e_j‖² / Σ W, ohne Laplace-Trick."""
    pairwise = (diff[:, :, :, None] - diff[:, :, None, :]).square().sum(-1)  # [B,D,A,A,F]
    w = weights.permute(0, 2, 3, 1)[:, None]  # [B,1,A,A,F]
    return (w * pairwise).sum(dim=(2, 3, 4)) / weights.sum(dim=(1, 2, 3))[:, None]


# T1 ------------------------------------------------------------------------------------------------

def test_t1_laplacian_equals_double_sum_value_gradient_and_ignores_common_drift():
    past, valid, generator = random_scene()
    weights = causal_pair_weights(past, valid, dt=DT, bandwidth_m=1.5, radius_m=4.0)
    assert (weights.sum(dim=(1, 2, 3)) > 0).all()  # die Probe hat wirklich Paare
    raw = torch.randn(2, 4, 7, 5, 2, generator=generator)
    raw = torch.where(valid[:, None, :, :, None], raw, torch.zeros_like(raw))

    fast_in = raw.clone().requires_grad_(True)
    slow_in = raw.clone().requires_grad_(True)
    fast = weighted_relative_error(fast_in, weights)
    slow = explicit_relative_error(slow_in, weights)
    assert fast.shape == (2, 4)
    assert torch.allclose(fast, slow, atol=1e-5, rtol=1e-5)
    fast.sum().backward()
    slow.sum().backward()
    assert torch.allclose(fast_in.grad, slow_in.grad, atol=1e-5, rtol=1e-5)

    drift_in = (raw + torch.tensor([50.0, -30.0])).requires_grad_(True)  # gleicher Versatz aller Personen
    drifted = weighted_relative_error(drift_in, weights)
    drifted.sum().backward()
    assert torch.allclose(drifted, fast.detach(), atol=1e-4, rtol=1e-4)
    assert torch.allclose(drift_in.grad, fast_in.grad, atol=1e-4, rtol=1e-4)


# T2 ------------------------------------------------------------------------------------------------

def test_t2_weights_symmetric_causal_and_permutation_equivariant():
    past, valid, generator = random_scene(seed=1)
    weights = causal_pair_weights(past, valid, dt=DT, bandwidth_m=1.5, radius_m=4.0)
    assert weights.shape == (2, 5, 7, 7)
    assert torch.equal(weights, weights.transpose(-1, -2))
    assert torch.equal(torch.diagonal(weights, dim1=-2, dim2=-1), torch.zeros(2, 5, 7))
    assert (weights >= 0).all()
    # Unbekannte Punkte koppeln nicht, Polsterplätze nie.
    assert (weights[1, :, 6] == 0).all() and (weights[0, 3:, 2] == 0).all()

    perm = torch.tensor([3, 0, 6, 1, 5, 2, 4])
    permuted = causal_pair_weights(past[:, perm], valid[:, perm], dt=DT, bandwidth_m=1.5, radius_m=4.0)
    assert torch.allclose(permuted, weights[:, :, perm][:, :, :, perm], atol=1e-6)
    diff = torch.where(valid[:, None, :, :, None], torch.randn(2, 3, 7, 5, 2, generator=generator), torch.zeros(1))
    assert torch.allclose(weighted_relative_error(diff[:, :, perm], permuted), weighted_relative_error(diff, weights),
                          atol=1e-5, rtol=1e-5)


def test_t2_weights_follow_the_constant_velocity_encounter():
    valid = torch.ones(1, 2, 12, dtype=torch.bool)
    towards = causal_pair_weights(past_from([[[0.0, 0.0], [6.0, 0.0]]], [[[1.2, 0.0], [-1.2, 0.0]]]), valid,
                                  dt=DT, bandwidth_m=1.5, radius_m=4.0)
    assert towards[0, 0, 0, 1] == 0.0  # 0,4 s: noch 5,04 m auseinander
    assert towards[0, 5, 0, 1] > 0.9  # 2,4 s: 0,24 m auseinander (Begegnung bei 2,5 s)
    apart = causal_pair_weights(past_from([[[0.0, 0.0], [3.0, 0.0]]], [[[-1.2, 0.0], [1.2, 0.0]]]), valid,
                                dt=DT, bandwidth_m=1.5, radius_m=4.0)
    assert apart[0, 0, 0, 1] > 0.0  # 3,96 m
    assert (apart[0, 1:, 0, 1] == 0.0).all()  # danach weiter als 4 m


def test_t2_no_pairs_give_exact_zero_and_finite_zero_gradient():
    for anchor, velocity in (([[[0.0, 0.0]]], [[[1.0, 0.0]]]),  # nur eine Person
                             ([[[0.0, 0.0], [10.0, 0.0]]], [[[0.0, 0.0], [0.0, 0.0]]])):  # 10 m auseinander
        agents = len(anchor[0])
        valid = torch.ones(1, agents, 4, dtype=torch.bool)
        weights = causal_pair_weights(past_from(anchor, velocity), valid, dt=DT, bandwidth_m=1.5, radius_m=4.0)
        diff = torch.randn(1, 3, agents, 4, 2).requires_grad_(True)
        value = weighted_relative_error(diff, weights)
        assert torch.equal(value, torch.zeros(1, 3))
        value.sum().backward()
        assert torch.isfinite(diff.grad).all() and (diff.grad == 0).all()


def test_t2_missing_previous_point_sets_velocity_to_zero():
    past = past_from([[[0.0, 0.0], [3.0, 0.0]]], [[[1.2, 0.0], [-1.2, 0.0]]])
    past[0, 0, -1, 4:6] = torch.tensor([40.0, -40.0])  # unsinniger Wert, der ohne Vorpunkt nicht zählen darf
    past_valid = torch.ones(1, 2, 8, dtype=torch.bool)
    past_valid[0, 0, -2] = False
    valid = torch.ones(1, 2, 6, dtype=torch.bool)
    masked = causal_pair_weights(past, valid, dt=DT, bandwidth_m=1.5, radius_m=4.0, past_valid=past_valid)
    expected_past = past.clone()
    expected_past[0, 0, -1, 4:6] = 0.0
    expected = causal_pair_weights(expected_past, valid, dt=DT, bandwidth_m=1.5, radius_m=4.0)
    assert torch.equal(masked, expected)


# T3 ------------------------------------------------------------------------------------------------

def test_t3_opposite_errors_cost_four_times_a_single_shift_and_common_drift_nothing():
    valid = torch.ones(1, 2, 12, dtype=torch.bool)
    weights = causal_pair_weights(past_from([[[0.0, 0.0], [6.0, 0.0]]], [[[1.2, 0.0], [-1.2, 0.0]]]), valid,
                                  dt=DT, bandwidth_m=1.5, radius_m=4.0)
    v = torch.tensor([0.1, 0.3])
    zero = torch.zeros(2)

    def value(e0, e1):
        diff = torch.stack((e0, e1))[None, None, :, None].expand(1, 1, 2, 12, 2)
        return float(weighted_relative_error(diff, weights))

    single, opposite, drift = value(v, zero), value(v, -v), value(v, v)
    assert single > 0
    assert opposite == pytest.approx(4.0 * single, rel=1e-5)
    assert drift == 0.0


# T4 ------------------------------------------------------------------------------------------------

def test_t4_time_weight_has_mean_one_and_is_bounded_and_increasing():
    mean, std, eps = 1.65, 1.5, 0.2
    norm = flow_time_weight_norm("logit_normal", eps, mean=mean, std=std)
    generator = torch.Generator().manual_seed(3)
    t = torch.sigmoid(torch.randn(200_000, generator=generator, dtype=torch.float64) * std + mean)
    assert float((1.0 / (1.0 - t + eps).square()).mean() / norm) == pytest.approx(1.0, abs=1e-2)

    uniform = flow_time_weight_norm("uniform", eps)
    grid = (torch.arange(400_000, dtype=torch.float64) + 0.5) / 400_000
    assert uniform == pytest.approx(float((1.0 / (1.0 - grid + eps).square()).mean()), rel=1e-4)
    assert flow_time_weight_norm("==0.5", eps) == pytest.approx(1.0 / 0.7 ** 2)
    with pytest.raises(ValueError):
        flow_time_weight_norm("t0.5_p0.3", eps)
    with pytest.raises(ValueError):
        flow_time_weight_norm("uniform", 0.0)

    times = torch.linspace(0.0, 1.0, 1001, dtype=torch.float64)
    weight = 1.0 / (1.0 - times + eps).square()
    assert (weight[1:] > weight[:-1]).all()
    assert float(weight[-1]) == pytest.approx(1.0 / eps ** 2) and float(weight.max()) <= 1.0 / eps ** 2


@pytest.mark.parametrize("objective", [
    {"train_draws": 2, "pair_rel_weight": -0.1},
    {"train_draws": 2, "flow_time_eps": -0.1},
    {"train_draws": 2, "pair_rel_weight": float("nan")},
    {"train_draws": 2, "flow_time_eps": float("inf")},
    {"train_draws": 2, "pair_rel_weight": 0.5, "pair_rel_bandwidth_m": 0.0},
    {"train_draws": 2, "pair_rel_weight": 0.5, "pair_rel_radius_m": -1.0},
    {"pair_rel_weight": 0.5},
    {"flow_time_eps": 0.2},
])
def test_t4_invalid_settings_raise(objective):
    with pytest.raises(ValueError):
        ObjectiveSettings.from_cfg(EasyDict(OBJECTIVE=objective))


# T5 ------------------------------------------------------------------------------------------------

def base_and_calibration():
    base = yaml.safe_load((ROOT / "moflow_objectives/configs/teacher_bi2009_base.yml").read_text(encoding="utf-8"))
    calibration = json.loads((ROOT / "moflow_objectives/configs/calibration_bi2009.json").read_text(encoding="utf-8"))
    wall = json.loads((ROOT / "moflow_objectives/configs/calibration_bi2009_wall.json").read_text(encoding="utf-8"))
    return base, calibration, wall


def test_t5_d3_variants_are_rule_free_d2a_with_only_their_new_entries():
    base, calibration, _ = base_and_calibration()
    expected = {"D3": D3_OBJECTIVE,
                "D3r": {key: D3_OBJECTIVE[key] for key in NEW_KEYS[:3]},
                "D3t": {"flow_time_eps": D3_FLOW_TIME_EPS}}
    d2a = variant_config(base, VARIANTS["D2a"], calibration, epochs=80, lr=2e-4, results_root="x")
    for name, new_entries in expected.items():
        variant = VARIANTS[name]
        assert (variant.epochs, variant.lr, variant.single_draw, variant.per_step_flow) == (80, 2e-4, True, False)
        config = variant_config(base, variant, calibration, epochs=80, lr=2e-4, results_root="x")
        objective = config["OBJECTIVE"]
        assert all(objective[name] == 0.0 for name in ("collision_weight", "energy_weight", "kinematic_weight",
                                                        "wall_weight"))  # Festlegung 12.11.: keine Regeln
        assert config["OPTIMIZATION"]["LOSS_WEIGHTS"]["diversity"] == 0.0
        assert config["OPTIMIZATION"]["LOSS_WEIGHTS"]["collision"] == 0.0
        assert "flow_step_std" not in objective
        assert config["gradient_accumulate_every"] == 4 and config["use_ema_eval"] is True
        assert all(config["MODEL"]["MOTION_DECODER"][key] == value for key, value in DECODER_V2.items())
        settings = ObjectiveSettings.from_cfg(EasyDict(config))
        assert settings.active == ()
        assert {key: objective[key] for key in NEW_KEYS if key in objective} == new_entries
        assert {key: value for key, value in settings.to_dict().items() if key in NEW_KEYS} == new_entries
        # Sonst genau D2a: gleiches Netz, gleicher Fluss, gleiche Optimierung.
        stripped = copy.deepcopy(config)
        for key in NEW_KEYS:
            stripped["OBJECTIVE"].pop(key, None)
        stripped["description"] = d2a["description"]
        assert stripped == d2a


def test_t5_old_variants_get_no_new_entries():
    base, calibration, wall = base_and_calibration()
    steps = [[0.1 * (index + 1), 0.05 * (index + 1)] for index in range(int(base["future_frames"]))]
    for name, variant in VARIANTS.items():
        if name.startswith("D3"):
            continue
        config = variant_config(base, variant, calibration, epochs=variant.epochs, lr=variant.lr, results_root="x",
                                wall_calibration=wall if variant.wall else None,
                                flow_step_std=steps if variant.per_step_flow else None)
        assert not set(NEW_KEYS) & set(config["OBJECTIVE"]), name
        assert not set(NEW_KEYS) & set(ObjectiveSettings.from_cfg(EasyDict(config)).to_dict()), name


FUT_MIN = [-4.0, -2.0]
FUT_MAX = [4.0, 2.0]


class ToyNet(nn.Module):
    """Gibt ein festes Ziel plus Gewicht mal Eingabe aus (wie in ``test_moflow_v2``)."""

    def __init__(self, target):
        super().__init__()
        self.register_buffer("target", target)
        self.weight = nn.Parameter(torch.zeros(()))

    def forward(self, y, t, x_data=None):
        return self.target.expand_as(y) + self.weight * y, torch.zeros(y.shape[:3])


def toy_cfg(objective, t_schedule="logit_normal"):
    return EasyDict(agents=3, MODEL={"MODEL_OUT_DIM": 6}, objective="pred_data", sampling_steps=4,
                    data_norm="min_max", t_schedule=t_schedule, logit_norm_mean=1.6465, logit_norm_std=1.5,
                    sigma_data=1.0, fm_wrapper="direct", fm_rew_sqrt=False, fm_in_scaling=True, tied_noise=False,
                    future_frames=3, fut_traj_min=FUT_MIN, fut_traj_max=FUT_MAX, denoising_head_preds=2,
                    target_dt=DT, device="cpu", OBJECTIVE={"train_draws": 4, **objective})


def toy_net():
    return ToyNet(torch.linspace(-0.5, 0.5, 6).view(1, 1, 1, 6).expand(1, 1, 3, 6).clone() + 0.05)


def toy_batch(seed=7):
    generator = torch.Generator().manual_seed(seed)
    mask = torch.tensor([[True, True, True], [True, True, False]])
    future = torch.randn(2, 3, 3, 2, generator=generator) * torch.tensor([1.5, 0.4])
    future = future.masked_fill(~mask[..., None, None], 0)
    valid = mask[..., None].expand(2, 3, 3).clone()
    valid[0, 1, 2] = False
    past = past_from([[[0.0, 0.0], [1.0, 0.5], [2.5, -0.5]], [[0.0, 0.0], [2.0, 0.0], [0.0, 0.0]]],
                     [[[1.2, 0.0], [-1.0, 0.0], [0.0, 1.0]], [[1.0, 0.2], [-1.0, 0.0], [0.0, 0.0]]])
    past = past.masked_fill(~mask[..., None, None], 0)
    return {"past_traj": torch.zeros(2, 3, 8, 6), "past_traj_original_scale": past,
            "past_valid_mask": mask[..., None].expand(2, 3, 8).clone(), "prediction_mask": mask,
            "context_mask": mask, "future_valid_mask": valid, "fut_traj_original_scale": future,
            "fut_traj": normalize_min_max(future, FUT_MIN, FUT_MAX, -1, 1)}


def toy_matcher(objective, t_schedule="logit_normal"):
    matcher = ObjectiveFlowMatcher(toy_cfg(objective, t_schedule), toy_net(), logging.getLogger("test_moflow_d3"))
    times = []
    original = matcher.get_loss_input

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        times.append(result[0].detach())
        return result

    matcher.get_loss_input = capture
    return matcher.train(), times


def test_t5_state_dict_keys_like_the_flow_matcher():
    cfg = toy_cfg(D3_OBJECTIVE)
    parent = FlowMatcher(cfg, toy_net(), logging.getLogger("test_moflow_d3"))
    new = ObjectiveFlowMatcher(cfg, toy_net(), logging.getLogger("test_moflow_d3"))
    assert parent.state_dict().keys() == new.state_dict().keys()
    assert isinstance(new.flow_time_norm, float)
    assert new.flow_time_norm == pytest.approx(flow_time_weight_norm("logit_normal", 0.2, mean=1.6465, std=1.5))
    assert ObjectiveFlowMatcher(toy_cfg({}), toy_net(), logging.getLogger("x")).flow_time_norm == 1.0


def test_t5_d3_loss_is_the_documented_combination_and_reaches_the_model():
    batch = toy_batch()
    for objective in (D3_OBJECTIVE, {key: D3_OBJECTIVE[key] for key in NEW_KEYS[:3]},
                      {"flow_time_eps": D3_FLOW_TIME_EPS}):
        matcher, times = toy_matcher(objective)
        torch.manual_seed(0)
        loss = matcher(batch, {"cur_epoch": 0})[0]
        terms = matcher.last_objective_terms
        has_pairs = "pair_rel_weight" in objective
        assert set(terms) == ({"flow_pos", "flow_total", "flow_pair_rel"} if has_pairs else {"flow_pos", "flow_total"})
        assert all(torch.isfinite(value) for value in terms.values()) and torch.isfinite(loss)
        assert torch.equal(terms["flow_total"], loss.detach())
        if has_pairs:
            assert float(terms["flow_pair_rel"]) > 0
        if "flow_time_eps" not in objective:
            assert float(loss.detach()) == pytest.approx(float(terms["flow_pos"] + D3_PAIR_REL_WEIGHT * terms["flow_pair_rel"]),
                                                rel=1e-5)
        else:
            t = times[-1]
            weight = (1.0 / (1.0 - t + D3_FLOW_TIME_EPS).square()) / matcher.flow_time_norm
            assert weight.shape == (2 * 4,)  # eine Flusszeit je Szene und Ziehung
        loss.backward()
        grad = matcher.model.weight.grad
        assert grad is not None and torch.isfinite(grad) and float(grad.abs()) > 0


def test_t5_time_weight_is_one_at_a_fixed_flow_time():
    # Bei fester Flusszeit ist w(t)/Z genau 1: Der Verlust ist dann Positions- plus Paaranteil.
    batch = toy_batch()
    for objective in (D3_OBJECTIVE, {"flow_time_eps": D3_FLOW_TIME_EPS}):
        matcher, times = toy_matcher(objective, t_schedule="==0.5")
        torch.manual_seed(0)
        loss = matcher(batch, {"cur_epoch": 0})[0]
        terms = matcher.last_objective_terms
        assert torch.equal(times[-1], torch.full((8,), 0.5))
        expected = terms["flow_pos"] + D3_PAIR_REL_WEIGHT * terms.get("flow_pair_rel", torch.zeros(()))
        assert float(loss.detach()) == pytest.approx(float(expected), rel=1e-5)


def test_t5_pair_weights_ignore_the_future_and_old_path_ignores_the_past():
    seen = []
    original = flow_matcher_module.causal_pair_weights

    def spy(*args, **kwargs):
        weights = original(*args, **kwargs)
        seen.append(weights)
        return weights

    flow_matcher_module.causal_pair_weights = spy
    try:
        for seed in (7, 8):  # andere echte Zukunft, gleiche Vergangenheit
            matcher, _ = toy_matcher(D3_OBJECTIVE)
            torch.manual_seed(0)
            matcher(toy_batch(seed), {"cur_epoch": 0})
    finally:
        flow_matcher_module.causal_pair_weights = original
    assert len(seen) == 2 and torch.equal(seen[0], seen[1]) and float(seen[0].sum()) > 0

    # D2a-Weg: ohne Vergangenheit im Batch weiter lauffähig, nichts protokolliert.
    batch = toy_batch()
    batch.pop("past_traj_original_scale")
    matcher, _ = toy_matcher({})
    torch.manual_seed(0)
    loss = matcher(batch, {"cur_epoch": 0})[0]
    assert torch.isfinite(loss) and matcher.last_objective_terms == {}


TEACHER_D2A = glob.glob(str(ROOT / "outputs/moflow_objectives/bi2009_d2_20261126/teacher_D2a/*/teacher_D2a_updated.yml"))
DATA = ROOT / "data/interim/moflow_bi2009"


@pytest.mark.skipif(len(TEACHER_D2A) != 1 or not (DATA / "original/bi2009/bi2009_train.pkl").is_file(),
                    reason="Konfiguration von D2a oder bi2009-Daten fehlen (nur lokal)")
def test_t5_real_d3_model_gives_finite_gradients_into_noise_embedding_and_decoder():
    from data.dataloader_juelich import JuelichDataset, seq_collate_juelich
    from models.backbone_juelich import JuelichMotionTransformer

    cfg = EasyDict(yaml.safe_load(open(TEACHER_D2A[0], encoding="utf-8")))
    cfg.device = "cpu"
    cfg.OBJECTIVE = {**cfg.OBJECTIVE, **D3_OBJECTIVE}
    train = JuelichDataset(cfg=cfg, training=True, split="train", data_dir=str(DATA), subset="bi2009")
    small = [index for index, scene in enumerate(train.scenes) if 4 <= int(scene["context_mask"].sum()) <= 10][:2]
    batch = seq_collate_juelich([train[index] for index in small])
    logger = logging.getLogger("test_moflow_d3")
    torch.manual_seed(0)
    matcher = ObjectiveFlowMatcher(cfg, JuelichMotionTransformer(model_config=cfg.MODEL, logger=logger, config=cfg),
                                   logger=logger)
    # Fertige D2a-Gewichte (roh, wie im Training): Frisch gestartet sind die Ausgabeschichten null und lassen
    # noch keinen Gradienten bis zur Rauscheinbettung durch. Lädt streng: D3 hat dasselbe state_dict wie D2a.
    checkpoint = torch.load(TEACHER_D2A[0].replace("teacher_D2a_updated.yml", "models/checkpoint_last.pt"),
                            map_location="cpu", weights_only=False)
    matcher.load_state_dict(checkpoint["raw_model"], strict=True)
    matcher.train()
    torch.manual_seed(1)
    loss = matcher(batch, {"cur_epoch": 0})[0]
    terms = matcher.last_objective_terms
    assert set(terms) == {"flow_pos", "flow_pair_rel", "flow_total"}
    assert all(torch.isfinite(value) for value in terms.values()) and float(terms["flow_pair_rel"]) > 0
    loss.backward()
    named = dict(matcher.model.named_parameters())
    for part in ("noisy_y_mlp", "motion_decoder"):
        grads = [p.grad for name, p in named.items() if name.startswith(part) and p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads), part
        assert sum(float(g.abs().sum()) for g in grads) > 0, part


# T6 ------------------------------------------------------------------------------------------------

def test_t6_dense_scene_143_persons_stays_small():
    batch, draws, agents, steps = 2, 20, 143, 12
    generator = torch.Generator().manual_seed(5)
    anchor = torch.rand(batch, agents, 2, generator=generator) * torch.tensor([20.0, 5.0])
    velocity = torch.randn(batch, agents, 2, generator=generator)
    valid = torch.ones(batch, agents, steps, dtype=torch.bool)
    weights = causal_pair_weights(past_from(anchor, velocity), valid, dt=DT, bandwidth_m=1.5, radius_m=4.0)
    diff = (torch.randn(batch, draws, agents, steps, 2, generator=generator) * 0.3).requires_grad_(True)

    saved = {}

    def pack(tensor):
        saved[(tensor.data_ptr(), tensor.dtype, tuple(tensor.shape))] = tensor.numel() * tensor.element_size()
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        value = weighted_relative_error(diff, weights)
    value.sum().backward()
    assert torch.isfinite(value).all() and torch.isfinite(diff.grad).all()
    naive = batch * draws * agents * agents * steps * 2 * 4  # [N,A,A,F,2] in float32: rund 79 MB
    assert sum(saved.values()) < 50 * 2**20 and sum(saved.values()) < naive / 4
    assert weights.numel() * weights.element_size() < 3 * 2**20  # [2,12,143,143]: 1,96 MB
