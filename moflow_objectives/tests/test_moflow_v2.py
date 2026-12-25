"""MoFlow v2 (26.11.): Decoder v2, Fluss je Schritt (D2), Lernschritte bei Akkumulation, EMA.

Alles ist nur auf Wunsch eingeschaltet; die alten Wege prüfen die übrigen Tests und der bitgenaue
Vergleich mit den gespeicherten Vorhersagen der alten Modelle.
"""

import copy
import logging
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import yaml
from easydict import EasyDict

import moflow_objectives  # noqa: F401  (setzt den Suchpfad für moflow_official)
from moflow_objectives.flow_matcher import ObjectiveFlowMatcher, ObjectiveSettings, fold_draws
from moflow_objectives.variants import DECODER_V2, VARIANTS, variant_config

from models.motion_decoder import build_decoder
from models.motion_decoder.joint_autoregressive_decoder import PAIR_FEATURES
from trainer.denoising_model_trainers import Trainer, checkpoint_file_for_mode, optimizer_steps_per_epoch
from utils.normalization import normalize_min_max

PAST_MIN = [-10.0, -5.0, -1.0, -1.0, -2.0, -2.0]  # Testwerte: die ersten zwei Kanäle sind die absolute Lage
PAST_MAX = [10.0, 5.0, 1.0, 1.0, 2.0, 2.0]
SMALL_V2 = {"USE_SCENE_CENTER": False, "USE_SCENE_HIDDEN": False, "LOCAL_PAIR_ATTENTION": True,
            "NUM_SOCIAL_HEADS": 2, "PAIR_MLP_DIM": 8, "PAIR_VALUE_DIM": 4}


class AttrDict(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


class Identity(nn.Module):
    """Ersatz der Planstufe: Sie koppelt alle Personen einmal; hier geht es nur ums Ausrollen."""

    def forward(self, query, time_emb=None, prediction_mask=None):
        return query


def make_decoder(v2=True, steps=4, seed=0, **overrides):
    config = AttrDict(NAME="JointAutoregressiveDecoder", D_MODEL=8, NUM_DECODER_BLOCKS=1, NUM_PLAN_BLOCKS=1,
                      NUM_ATTN_HEAD=2, DROPOUT_OF_ATTN=0.0, MAX_ACCELERATION_MPS2=4.0, SOCIAL_RADIUS_M=4.0,
                      HIERARCHICAL_LOCAL_RESIDUAL=True, TTC_PAIR_FEATURES=True, LOCAL_RESIDUAL_MAX_MPS2=2.0)
    if v2:
        config.update(SMALL_V2)
    config.update(overrides)
    torch.manual_seed(seed)
    decoder = build_decoder(config, False, use_adaln=False, future_frames=steps, target_dt=0.4,
                            data_norm="original", past_traj_min=PAST_MIN, past_traj_max=PAST_MAX)
    # Die Ausgabeschichten starten mit Nullen (konstante Geschwindigkeit): zufällige Gewichte, damit jeder Weg zählt.
    with torch.no_grad():
        for parameter in decoder.parameters():
            parameter.normal_(0.0, 0.3)
    return decoder.eval()


def roll(decoder, query, anchor, velocity, mask):
    trajectory, _, trace = decoder(query, prediction_mask=mask, anchor_abs=anchor, initial_velocity=velocity,
                                   return_interactions=True)
    return trajectory, trace


# Decoder v2 -----------------------------------------------------------------------------------------------

def test_v1_default_keeps_the_module_tree_and_v2_replaces_the_pair_bias():
    v1 = make_decoder(v2=False)
    keys = set(v1.state_dict())
    assert {"pair_bias.weight", "ttc_pair_bias.weight"} <= keys
    assert not any(key.startswith(("pair_mlp", "pair_linear_bias", "pair_value", "null_logit")) for key in keys)
    assert v1.state_encoder[0].in_features == 4 and not hasattr(v1, "position_min")

    v2 = make_decoder()
    keys = set(v2.state_dict())
    assert not any(key.startswith(("pair_bias.", "ttc_pair_bias.")) for key in keys)
    assert {"pair_mlp.0.weight", "pair_bias_head.weight", "pair_linear_bias.weight", "null_logit",
            "pair_value_head.weight", "pair_value_out.weight"} <= keys
    assert v2.pair_mlp[0].in_features == PAIR_FEATURES == 12 and v2.state_encoder[0].in_features == 6
    # Die Lageskala kommt aus der Konfiguration (train), nicht aus dem Checkpoint.
    assert "position_min" in dict(v2.named_buffers()) and "position_min" not in keys

    with pytest.raises(ValueError, match="past_traj_min"):
        build_decoder(AttrDict(make_config_v2()), False, use_adaln=False, future_frames=4, target_dt=0.4)
    with pytest.raises(ValueError, match="NUM_SOCIAL_HEADS"):
        make_decoder(v2=False, NUM_SOCIAL_HEADS=2)


def make_config_v2():
    return {"NAME": "JointAutoregressiveDecoder", "D_MODEL": 8, "NUM_DECODER_BLOCKS": 1, "NUM_PLAN_BLOCKS": 1,
            "NUM_ATTN_HEAD": 2, "DROPOUT_OF_ATTN": 0.0, **SMALL_V2}


def test_v2_start_prior_matches_v1():
    """Vor dem Lernen: dieselbe Vorliebe für nahe und näherkommende Personen wie v1, je Kopf."""
    decoder = make_decoder()
    nn.init.zeros_(decoder.pair_linear_bias.weight)
    decoder2 = build_decoder(AttrDict(make_config_v2(), SOCIAL_RADIUS_M=4.0), False, use_adaln=False,
                             future_frames=4, target_dt=0.4, past_traj_min=PAST_MIN, past_traj_max=PAST_MAX)
    weight = decoder2.pair_linear_bias.weight
    assert torch.equal(weight[:, :8], torch.zeros_like(weight[:, :8]))
    assert torch.allclose(weight[:, 8:], torch.tensor([-4.0, 0.5, -0.25, -2.0]).expand(2, 4))
    assert not decoder2.pair_bias_head.weight.any() and not decoder2.null_logit.any()


def test_no_coupling_beyond_the_social_radius():
    """Personen über 4 m Abstand wirken beim Ausrollen gar nicht aufeinander; v1 koppelt über die Szenenmitte."""
    query = torch.randn(1, 2, 2, 8, generator=torch.Generator().manual_seed(3))
    mask = torch.ones(1, 2, dtype=torch.bool)
    anchor = torch.tensor([[[0.0, 0.0], [10.0, 0.5]]])
    velocity = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])
    moved_anchor = torch.tensor([[[0.0, 0.0], [11.0, -0.5]]])
    moved_velocity = torch.tensor([[[1.0, 0.0], [0.8, 0.2]]])
    moved_query = query.clone()
    moved_query[:, :, 1] = -query[:, :, 1]
    small = {"MAX_ACCELERATION_MPS2": 0.05, "LOCAL_RESIDUAL_MAX_MPS2": 0.05}  # bleiben während 1,6 s weit weg

    decoder = make_decoder(**small)
    decoder.plan_encoder = Identity()
    base, trace = roll(decoder, query, anchor, velocity, mask)
    moved, _ = roll(decoder, moved_query, moved_anchor, moved_velocity, mask)
    assert torch.equal(base[:, :, 0], moved[:, :, 0])
    assert not trace["attention"][..., 0, 1].any() and torch.equal(trace["null_attention"][..., 0],
                                                                    torch.ones_like(trace["null_attention"][..., 0]))

    legacy = make_decoder(v2=False, **small)
    legacy.plan_encoder = Identity()
    base, _ = roll(legacy, query, anchor, velocity, mask)
    moved, _ = roll(legacy, moved_query, moved_anchor, moved_velocity, mask)
    assert not torch.allclose(base[:, :, 0], moved[:, :, 0])  # Gegenprobe: v1 sieht die ferne Person

    near = anchor.clone()
    near[0, 1] = torch.tensor([2.0, 0.5])
    near_moved = near.clone()
    near_moved[0, 1, 1] = -0.5
    base, trace = roll(decoder, query, near, velocity, mask)
    moved, _ = roll(decoder, query, near_moved, velocity, mask)
    assert trace["attention"][..., 0, 1].gt(0).all() and not torch.allclose(base[:, :, 0], moved[:, :, 0])


def test_lone_agent_attends_to_nobody_and_padding_changes_nothing():
    decoder = make_decoder()
    decoder.plan_encoder = Identity()
    query = torch.randn(1, 2, 3, 8, generator=torch.Generator().manual_seed(4))
    anchor = torch.tensor([[[1.0, 2.0], [1.2, 2.1], [50.0, -40.0]]])
    velocity = torch.tensor([[[0.0, 0.0], [5.0, 5.0], [-9.0, 9.0]]], requires_grad=True)  # Person 0 steht
    padded = torch.tensor([[True, False, False]])
    alone, trace = roll(decoder, query, anchor, velocity, padded)
    single, _ = roll(decoder, query[:, :, :1], anchor[:, :1], velocity[:, :1], padded[:, :1])
    assert torch.allclose(alone[:, :, :1], single, atol=1e-6, rtol=0)
    assert not alone[:, :, 1:].any() and torch.isfinite(alone).all()
    assert not trace["attention"].any() and torch.equal(trace["null_attention"][..., 0],
                                                        torch.ones_like(trace["null_attention"][..., 0]))
    alone.sum().backward()
    assert torch.isfinite(velocity.grad).all()  # stehend: gleitender Übergang, kein Sprung in der Gehrichtung


def test_pair_features_follow_the_walking_direction():
    decoder = make_decoder()
    position = torch.tensor([[[[0.0, 0.0], [1.0, 0.5], [-2.0, 1.0]]]])
    velocity = torch.tensor([[[[1.2, 0.0], [-1.0, 0.1], [0.0, 0.0]]]])  # gehend, gehend, stehend
    features, distance, _ = decoder._pair_features(position, velocity)
    radius = decoder.pair_feature_radius
    # Empfänger 0 geht in +x: Person 1 liegt 1 m vor und 0,5 m links von ihm.
    assert torch.allclose(features[0, 0, 0, 1, :2], torch.tensor([1.0, 0.5]) / radius)
    assert not features[0, 0, 0, :, 4:8].any()  # schnell genug: nur das Gehrichtungs-Bild
    assert torch.allclose(distance[0, 0, 0, 1], torch.tensor(math.hypot(1.0, 0.5)))

    angle = torch.tensor(2.1)
    rotation = torch.tensor([[torch.cos(angle), -torch.sin(angle)], [torch.sin(angle), torch.cos(angle)]])
    turned, _, _ = decoder._pair_features(position @ rotation.T, velocity @ rotation.T)
    walking = [0, 1]
    assert torch.allclose(turned[0, 0, walking], features[0, 0, walking], atol=1e-5)  # drehgleich für Gehende
    standing = features[0, 0, 2]
    assert not standing[:, :4].any()  # wer steht, hat keine Gehrichtung: nur das Raumbild, das sich mitdreht
    assert torch.allclose(turned[0, 0, 2, :, 4:6], standing[:, 4:6] @ rotation.T, atol=1e-5)

    slow = velocity.clone()
    slow[..., 0, :] = torch.tensor([-0.1, 0.0])  # langsam gegen x: beide Bilder halb, keines verschwindet
    slowed, _, _ = decoder._pair_features(position, slow)
    assert slowed[0, 0, 0, 1, :2].abs().sum() > 0.1 and slowed[0, 0, 0, 1, 4:6].abs().sum() > 0.1


def test_permuting_agents_permutes_the_rollout():
    decoder = make_decoder()
    generator = torch.Generator().manual_seed(5)
    query = torch.randn(1, 2, 4, 8, generator=generator)
    anchor = torch.randn(1, 4, 2, generator=generator) * 2.0
    velocity = torch.randn(1, 4, 2, generator=generator)
    mask = torch.tensor([[True, True, True, False]])
    order = torch.tensor([2, 0, 3, 1])
    base, _ = roll(decoder, query, anchor, velocity, mask)
    permuted, _ = roll(decoder, query[:, :, order], anchor[:, order], velocity[:, order], mask[:, order])
    assert torch.allclose(permuted, base[:, :, order], atol=1e-5)


def test_social_checkpoint_gives_the_same_gradients_and_is_off_in_eval():
    generator = torch.Generator().manual_seed(6)
    query = torch.randn(1, 2, 3, 8, generator=generator)
    anchor = torch.tensor([[[0.0, 0.0], [1.0, 0.3], [2.5, -0.5]]])
    velocity = torch.tensor([[[1.0, 0.0], [-1.0, 0.0], [0.0, 0.05]]])
    mask = torch.ones(1, 3, dtype=torch.bool)
    plain = make_decoder().train()
    checkpointed = make_decoder(SOCIAL_CHECKPOINT=True).train()
    checkpointed.load_state_dict(plain.state_dict())
    calls = []
    original = checkpointed._social_message_only
    checkpointed._social_message_only = lambda *args: calls.append(1) or original(*args)

    outputs = []
    for decoder in (plain, checkpointed):
        trajectory, _ = decoder(query, prediction_mask=mask, anchor_abs=anchor, initial_velocity=velocity)
        trajectory.square().sum().backward()
        outputs.append(trajectory)
    assert len(calls) == 2 * 4  # vier Schritte vorwärts, dieselben vier beim Rückwärtsschritt neu gerechnet
    assert torch.allclose(outputs[0], outputs[1], atol=1e-6)
    for (name, first), (_, second) in zip(plain.named_parameters(), checkpointed.named_parameters()):
        assert (first.grad is None) == (second.grad is None), name
        if first.grad is not None:
            assert torch.allclose(first.grad, second.grad, atol=1e-5), name

    calls.clear()
    checkpointed.eval()
    _, trace = roll(checkpointed, query, anchor, velocity, mask)
    assert not calls and trace["attention"].shape == (1, 2, 4, 3, 3)


# Fluss je Schritt (D2) ---------------------------------------------------------------------------------

STEP_STD = [[0.3, 0.1], [0.6, 0.2], [0.9, 0.3]]
FUT_MIN, FUT_MAX = [-4.0, -2.0], [8.0, 6.0]


class ToyNet(nn.Module):
    """Gibt ein festes min_max-Ziel plus ``weight`` · Eingabe aus; Bewertung null."""

    def __init__(self, target):
        super().__init__()
        self.register_buffer("target", target)
        self.weight = nn.Parameter(torch.zeros(()))
        self.inputs = []

    def forward(self, y, t, x_data=None):
        self.inputs.append(y.detach())
        out = self.target.expand_as(y) + self.weight * y
        return out, torch.zeros(y.shape[:3])


def toy_batch():
    generator = torch.Generator().manual_seed(7)
    mask = torch.tensor([[True, True, False], [True, False, False]])
    future = torch.randn(2, 3, 3, 2, generator=generator) * torch.tensor([1.5, 0.4])
    future = future.masked_fill(~mask[..., None, None], 0)
    valid = mask[..., None].expand(2, 3, 3).clone()
    valid[0, 1, 2] = False
    return {"past_traj": torch.zeros(2, 3, 2, 6), "prediction_mask": mask, "context_mask": mask,
            "future_valid_mask": valid, "fut_traj_original_scale": future,
            "fut_traj": normalize_min_max(future, FUT_MIN, FUT_MAX, -1, 1)}


def toy_matcher(step_std=STEP_STD, offset=0.05, **cfg_overrides):
    cfg = EasyDict(agents=3, MODEL={"MODEL_OUT_DIM": 6}, objective="pred_data", sampling_steps=4,
                   data_norm="min_max", t_schedule="logit_normal", logit_norm_mean=0.0, logit_norm_std=1.5,
                   sigma_data=1.0, fm_wrapper="direct", fm_rew_sqrt=False, fm_in_scaling=True, tied_noise=False,
                   future_frames=3, fut_traj_min=FUT_MIN, fut_traj_max=FUT_MAX, denoising_head_preds=2,
                   device="cpu", OBJECTIVE={"train_draws": 2, **({} if step_std is None else
                                                                {"flow_step_std": step_std})})
    cfg.update(cfg_overrides)
    target = torch.linspace(-0.5, 0.5, 6).view(1, 1, 1, 6).expand(1, 1, 3, 6).clone() + offset
    return ObjectiveFlowMatcher(cfg, ToyNet(target), logging.getLogger("test_moflow_v2"))


def test_step_settings_are_checked_and_only_written_for_d2():
    assert "flow_step_std" not in ObjectiveSettings(train_draws=2).to_dict()  # D1: Eintrag wie bisher nicht da
    settings = ObjectiveSettings.from_cfg(EasyDict(OBJECTIVE={"train_draws": 2, "flow_step_std": STEP_STD}))
    assert settings.flow_step_std == tuple(tuple(row) for row in STEP_STD)
    assert settings.to_dict()["flow_step_std"] == STEP_STD
    for bad in ({"flow_step_std": STEP_STD}, {"train_draws": 2, "flow_step_std": [[0.3]]},
                {"train_draws": 2, "flow_step_std": [[0.3, 0.0]]}):
        with pytest.raises(ValueError):
            ObjectiveSettings.from_cfg(EasyDict(OBJECTIVE=bad))
    with pytest.raises(ValueError):
        toy_matcher(step_std=STEP_STD[:2])
    with pytest.raises(ValueError):
        toy_matcher(fm_wrapper="precond")
    matcher = toy_matcher()
    assert "flow_step_std" in dict(matcher.named_buffers()) and "flow_step_std" not in matcher.state_dict()


def test_step_scaling_round_trip_and_values():
    matcher = toy_matcher()
    batch = toy_batch()
    flat = batch["fut_traj"].reshape(2, 1, 3, 6)
    scaled = matcher._minmax_to_step_scaled(flat)
    expected = batch["fut_traj_original_scale"] / torch.tensor(STEP_STD)
    assert torch.allclose(scaled.reshape(2, 3, 3, 2), expected, atol=1e-5)
    assert torch.allclose(matcher._step_scaled_to_minmax(scaled), flat, atol=1e-6)


def test_d2_loss_is_the_d1_loss_in_metres():
    """Netz und Verlust wie D1: Gleiche Netzausgabe gibt denselben Verlust, nur der Fluss läuft anders skaliert."""
    batch = toy_batch()
    losses, inputs = [], []
    for step_std in (None, STEP_STD):
        matcher = toy_matcher(step_std=step_std).train()
        torch.manual_seed(11)
        loss, regression, _, _ = matcher.flow_losses(batch)
        losses.append(float(loss.detach()))
        inputs.append(matcher.model.inputs[-1])
    assert losses[0] == pytest.approx(losses[1], rel=1e-6) and losses[0] > 0
    assert not torch.allclose(inputs[0], inputs[1])  # das Netz sieht einen anderen verrauschten Zustand


def test_d2_sampler_draws_once_returns_min_max_and_can_be_differentiated(monkeypatch):
    matcher = toy_matcher().eval()
    batch = toy_batch()
    original, calls = torch.randn, []

    def counting(*size, **kwargs):
        calls.append(tuple(size[0]) if len(size) == 1 and not isinstance(size[0], int) else tuple(size))
        return original(*size, **kwargs)

    monkeypatch.setattr(torch, "randn", counting)
    state, estimates, times, states, score = matcher.sample(batch, num_trajs=2, return_all_states=True)
    monkeypatch.setattr(torch, "randn", original)
    assert calls == [(4, 1, 3, 6)]  # genau eine Ziehung wie bei D1 (FixedNoise in explain_run.py)
    assert state.shape == (2, 2, 3, 6) and estimates.shape == (2, 4, 2, 3, 6) and times.shape == (4,)
    assert states.shape == (2, 4, 2, 3, 6) and not score.any()
    mask = batch["prediction_mask"]
    assert not state[~mask[:, None].expand(2, 2, 3)].any()
    # Netz mit festem Ziel: der letzte Euler-Schritt landet im Ziel, zurückgerechnet auf min_max.
    target = matcher.model.target.expand(2, 2, 3, 6)
    assert torch.allclose(state[mask[:, None].expand(2, 2, 3)], target[mask[:, None].expand(2, 2, 3)], atol=1e-5)

    with torch.no_grad():
        matcher.model.weight.fill_(0.1)
    sampler = type(matcher).sample.__wrapped__  # wie explain_run.py: ohne die no_grad-Hülle
    final = sampler(matcher, batch, 1)[0]
    final.sum().backward()
    assert matcher.model.weight.grad is not None and float(matcher.model.weight.grad.abs()) > 0


def test_d2_draws_are_independent_rows():
    matcher = toy_matcher().eval()
    with torch.no_grad():
        matcher.model.weight.fill_(0.2)
    batch = toy_batch()
    torch.manual_seed(9)
    together = matcher.sample(batch, num_trajs=3)[0]
    torch.manual_seed(9)
    separate = matcher.sample(fold_draws(batch, 2, 3), num_trajs=1)[0]
    assert torch.allclose(together.reshape(6, 1, 3, 6), separate, atol=1e-6)


# Varianten, Lernschritte, EMA ---------------------------------------------------------------------------

def base_and_calibration():
    base = yaml.safe_load((Path(moflow_objectives.__file__).parent / "configs/teacher_bi2009_base.yml").read_text())
    calibration = {"weights": {"collision": 1.0, "energy": 1.0, "kinematic": 1.0}, "contact_radius_m": 0.275,
                   "soft_radius_m": 0.4, "soft_weight": 0.25, "t_power": 0.0, "kinematic_order": 2}
    return base, calibration


def test_d2_variants_have_no_rules_and_old_variants_stay_unchanged():
    base, calibration = base_and_calibration()
    steps = [[0.1 * (index + 1), 0.05 * (index + 1)] for index in range(int(base["future_frames"]))]
    d2 = variant_config(base, VARIANTS["D2"], calibration, epochs=80, lr=2e-4, results_root="x", flow_step_std=steps)
    d2a = variant_config(base, VARIANTS["D2a"], calibration, epochs=80, lr=2e-4, results_root="x")
    for config in (d2, d2a):
        objective = config["OBJECTIVE"]
        assert all(objective[name] == 0.0 for name in ("collision_weight", "energy_weight", "kinematic_weight",
                                                        "wall_weight"))  # Festlegung 12.11.: keine Regeln
        assert config["OPTIMIZATION"]["LOSS_WEIGHTS"]["diversity"] == 0.0
        assert config["OPTIMIZATION"]["LOSS_WEIGHTS"]["collision"] == 0.0
        assert objective["train_draws"] == base["denoising_head_preds"]
        assert config["gradient_accumulate_every"] == 4 and config["use_ema_eval"] is True
        assert all(config["MODEL"]["MOTION_DECODER"][key] == value for key, value in DECODER_V2.items())
        assert not ObjectiveSettings.from_cfg(EasyDict(config)).active
    assert d2["OBJECTIVE"]["flow_step_std"] == steps and "flow_step_std" not in d2a["OBJECTIVE"]
    assert (VARIANTS["D2"].epochs, VARIANTS["D2"].lr) == (80, 2e-4)

    d1 = variant_config(base, VARIANTS["D1"], calibration, epochs=50, lr=1e-4, results_root="x")
    assert "gradient_accumulate_every" not in d1 and "use_ema_eval" not in d1
    assert d1["MODEL"]["MOTION_DECODER"] == base["MODEL"]["MOTION_DECODER"]
    assert "flow_step_std" not in d1["OBJECTIVE"]
    with pytest.raises(ValueError):
        variant_config(base, VARIANTS["D1"], calibration, epochs=50, lr=1e-4, results_root="x", flow_step_std=steps)
    with pytest.raises(ValueError):
        variant_config(base, VARIANTS["D2"], calibration, epochs=80, lr=2e-4, results_root="x")


def test_epochs_count_optimizer_steps():
    assert optimizer_steps_per_epoch(695, 1) == 695  # wie bisher
    assert optimizer_steps_per_epoch(695, 4) == 174  # 80 Epochen = 13 920 Lernschritte, nicht 55 600
    assert optimizer_steps_per_epoch(3, 4) == 1
    with pytest.raises(ValueError):
        optimizer_steps_per_epoch(10, 0)
    assert [checkpoint_file_for_mode(mode) for mode in ("last", "best", "best_avg", "anything")] == [
        "checkpoint_last.pt", "checkpoint_best.pt", "checkpoint_best_avg.pt", "checkpoint_best.pt"]


class FakeAccelerator:
    is_local_main_process = is_main_process = True
    scaler = None

    def get_state_dict(self, model):
        return model.state_dict()

    def unwrap_model(self, model):
        return model


def fake_trainer(tmp_path, use_ema_eval):
    from ema_pytorch import EMA

    trainer = object.__new__(Trainer)
    online = nn.Linear(2, 2)
    trainer.cfg = EasyDict(model_dir=str(tmp_path), device="cpu", denoising_head_preds=2, future_frames=3,
                           data_norm="original")
    trainer.accelerator = FakeAccelerator()
    trainer.denoiser = online
    trainer.ema = EMA(online, beta=0.5, update_after_step=0, update_every=1)
    trainer.opt = torch.optim.SGD(online.parameters(), lr=0.1)
    trainer.scheduler = torch.optim.lr_scheduler.LambdaLR(trainer.opt, lambda step: 1.0)
    trainer.step = 7
    trainer.use_ema_eval = use_ema_eval
    trainer.save_samples = False
    for _ in range(3):  # Gewichte verschieben, damit EMA und rohe Gewichte sich unterscheiden
        with torch.no_grad():
            online.weight.add_(1.0)
        trainer.ema.update()
    return trainer


def test_ema_weights_are_saved_as_model_and_raw_weights_resume(tmp_path):
    trainer = fake_trainer(tmp_path, use_ema_eval=True)
    online = copy.deepcopy(trainer.denoiser.state_dict())
    smooth = copy.deepcopy(trainer.ema.ema_model.state_dict())
    assert not torch.allclose(online["weight"], smooth["weight"])
    trainer.save_ckpt("checkpoint_best_avg")
    trainer.save_last_ckpt()
    for name in ("checkpoint_best_avg", "checkpoint_last"):
        data = torch.load(tmp_path / f"{name}.pt", weights_only=True)
        assert torch.equal(data["model"]["weight"], smooth["weight"])  # ausgewertet wird EMA
        assert torch.equal(data["raw_model"]["weight"], online["weight"])
    with torch.no_grad():
        trainer.denoiser.weight.zero_()
    trainer.load("checkpoint_last")  # Fortsetzen mit den rohen Gewichten
    assert torch.equal(trainer.denoiser.weight, online["weight"])

    legacy = fake_trainer(tmp_path / "v1", use_ema_eval=False)
    (tmp_path / "v1").mkdir()
    legacy.save_last_ckpt()
    data = torch.load(tmp_path / "v1" / "checkpoint_last.pt", weights_only=True)
    assert "raw_model" not in data and torch.equal(data["model"]["weight"], legacy.denoiser.weight)


def test_sampling_uses_the_ema_copy_only_when_asked(tmp_path):
    def stub(value):
        def sample(data, num_trajs, return_all_states=False):
            prediction = torch.full((1, num_trajs, 2, 6), value)
            return prediction, prediction[:, None], torch.zeros(1), [], torch.zeros(1, num_trajs, 2)
        return SimpleNamespace(sample=sample)

    data = {"past_traj": torch.zeros(1, 2, 8, 6)}
    for use_ema, expected in ((False, 1.0), (True, 2.0)):
        trainer = fake_trainer(tmp_path, use_ema_eval=use_ema)
        trainer.denoiser = stub(1.0)
        trainer.ema = SimpleNamespace(ema_model=stub(2.0))
        prediction = trainer.sample_from_denoising_model(data)[0]
        assert torch.equal(prediction, torch.full((1, 2, 2, 3, 2), expected))
