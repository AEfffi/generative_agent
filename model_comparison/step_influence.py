"""All-neighbour, step-by-step influence on one target person: MoFlow, Social-GRU, SPDiff.

This restores the earlier MoFlow diagnostic (``saliency/run_student_dense_saliency.py``,
``simple_social_step/person_influence.py``) for all three models: in every physical step
h = 1..12 *every* sender j -> target is switched off in that step only, the change of the
target's next movement is measured, and the same physical filter and focus window are
applied. The measured senders therefore differ between steps and models; nothing is
restricted to the nearest anchor neighbours. Each step is drawn as the familiar scene
map (top-5 plausible edges, rejected raw edges) plus a bar chart of the strongest senders.

Sampling rule: generative models use the fixed sample index chosen before looking at the
future (default 0), identical paired noise with and without the intervention. The earlier
MoFlow picture used the best-ADE mode against the real future (an oracle choice); it can
still be reproduced with ``--moflow-npz`` and is then labelled as such.

Effects measure local model dependencies, not human causality.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import torch

from .influence import _arguments, _noise_bank, _select_state

MODEL_KEYS = ("moflow", "gru", "spdiff")
MODEL_NAMES = {"moflow": "MoFlow", "gru": "Social-GRU", "spdiff": "SPDiff"}
MODEL_COLORS = {"moflow": "#d96a21", "gru": "#2577b5", "spdiff": "#8c4bac"}
X_LIMITS = (-5.0, 5.0)
Y_LIMITS = (-0.5, 4.0)
DIRECT_MINIMUM_SHARE = 1e-8


# --------------------------------------------------------------------------- SPDiff
@contextmanager
def spdiff_edge_gates(model, receiver: int, senders_by_batch):
    """Remove directed pair numerators receiver <- sender, separately for every batch row.

    Message and vector coefficients are removed in every social layer (zeroing only the
    message would leave the bias of ``force_coefficients``). The kernel denominator is not
    touched. The hooks are temporary and removed even if sampling fails.
    """
    layers = list(getattr(model, "social_layers", []))
    if not layers or not model.config.use_social:
        raise ValueError("This SPDiff model has no social graph to intervene on")
    rows = [list(map(int, senders)) for senders in senders_by_batch]
    handles = []

    def remove_pairs(_module, _inputs, output):
        if output.ndim != 4 or output.shape[0] != len(rows) or receiver >= output.shape[1]:
            raise ValueError("Unsupported SPDiff social-layer pair tensor")
        value = output.clone()
        for row, senders in enumerate(rows):
            if senders:
                value[row, receiver, senders] = 0
        return value

    try:
        for layer in layers:
            handles.append(layer.messages.register_forward_hook(remove_pairs))
            handles.append(layer.force_coefficients.register_forward_hook(remove_pairs))
        yield
    finally:
        for handle in handles:
            handle.remove()


def _repeat_state(state, rows: int):
    return replace(state, **{
        item.name: getattr(state, item.name).expand(rows, *getattr(state, item.name).shape[1:]).clone()
        for item in fields(state)
    })


def spdiff_target_weights(model, state, target: int):
    """Kernel weights w_ij and shares w_ij / (1 + sum_k w_ik) of the edges into the target."""
    position, mask = state.position[0], state.agent_mask[0]
    squared = ((position - position[target]) ** 2).sum(-1)
    weight = torch.exp(-0.5 * squared / model.config.bandwidth_m ** 2) * mask.to(position.dtype)
    weight[target] = 0
    return weight.cpu().numpy().astype(np.float64), (weight / (1.0 + weight.sum())).cpu().numpy().astype(np.float64)


@torch.no_grad()
def spdiff_all_sender_effects(
    model, past_position, past_valid, agent_mask, *, horizon: int, target: int, seed: int,
    num_samples: int = 20, fixed_index: int = 0, sampling_steps: int | None = None,
    max_sender_distance_m: float | None = None, chunk: int = 16, progress=None,
):
    """Every direct sender, every physical step, paired fixed DDIM noise.

    Baseline: the K-sample bank of ``SPDiff.sample`` (so the plotted path is the real
    fixed sample). At every pre-step state the selected sample is evaluated alone, and
    again with each sender edge removed (rows batched for speed); effects are gated minus
    ungated next target position. Senders are measured when their kernel share exceeds
    1e-8 (the earlier "direct" criterion) and, optionally, lie within a distance.
    """
    agents, _ = _arguments(past_position, agent_mask, horizon, target, [])
    if not 0 <= fixed_index < num_samples:
        raise ValueError("fixed_index must index the complete scene sample bank")
    model._schedule(sampling_steps, "ddim")
    positions, valid, mask = model._check_past(past_position, past_valid, agent_mask)

    def repeat(tensor):
        return tensor[:, None].expand(-1, num_samples, *tensor.shape[1:]).reshape(num_samples, *tensor.shape[1:])

    state = model.encode_history(repeat(positions), repeat(valid), repeat(mask))
    noise = _noise_bank(positions, horizon=horizon, num_samples=num_samples, seed=seed)
    vectors = np.full((horizon, agents, 2), np.nan)
    measured = np.zeros((horizon, agents), dtype=bool)
    share = np.zeros((horizon, agents))
    raw = np.zeros((horizon, agents))
    collective = np.zeros((horizon, 2))
    predictions, drift = [], 0.0
    options = {"sampling_steps": sampling_steps, "sampler": "ddim", "generator": None}
    for step in range(horizon):
        bank_next = model.advance(state, model._sample_step(state, initial_noise=noise[step], **options))
        predictions.append(bank_next.position[fixed_index].cpu().numpy())
        single = _select_state(state, fixed_index)
        selected = noise[step, fixed_index:fixed_index + 1]
        single_next = model.advance(single, model._sample_step(single, initial_noise=selected, **options))
        drift = max(drift, float((single_next.position - bank_next.position[fixed_index:fixed_index + 1]).norm(dim=-1).max()))
        if not torch.allclose(single_next.position, bank_next.position[fixed_index:fixed_index + 1], atol=5e-5, rtol=5e-5):
            raise RuntimeError("The selected SPDiff sample changes when it is evaluated alone")
        raw[step], share[step] = spdiff_target_weights(model, single, target)
        reference = single_next.position[0, target]
        candidates = [j for j in range(agents) if j != target and bool(mask[0, j]) and share[step, j] > DIRECT_MINIMUM_SHARE]
        if max_sender_distance_m is not None:
            distance = (single.position[0] - single.position[0, target]).norm(dim=-1).cpu().numpy()
            candidates = [j for j in candidates if distance[j] <= max_sender_distance_m]
        for begin in range(0, len(candidates), chunk):
            senders = candidates[begin:begin + chunk]
            rows = _repeat_state(single, len(senders))
            with spdiff_edge_gates(model, target, [[sender] for sender in senders]):
                gated = model._sample_step(rows, initial_noise=selected.expand(len(senders), -1, -1), **options)
            effect = model.advance(rows, gated).position[:, target] - reference
            vectors[step, senders] = effect.cpu().numpy()
            measured[step, senders] = True
        everyone = [j for j in range(agents) if j != target and bool(mask[0, j])]
        with spdiff_edge_gates(model, target, [everyone]):
            gated = model._sample_step(single, initial_noise=selected, **options)
        collective[step] = (model.advance(single, gated).position[0, target] - reference).cpu().numpy()
        state = bank_next
        if progress:
            progress(f"SPDiff Schritt {step + 1}/{horizon}: {len(candidates)} Sender gemessen")
    return {"predictions": np.stack(predictions, axis=1), "effect_vector_m": vectors, "measured": measured,
            "share": share, "raw_weight": raw, "collective_vector_m": collective,
            "max_single_vs_bank_error_m": drift}


# --------------------------------------------------------------------------- Social-GRU
@torch.no_grad()
def gru_all_sender_effects(model, inputs, *, horizon: int, target: int):
    from simple_social_step.model import SocialGRU
    from simple_social_step.person_influence import step_edge_effects

    if not isinstance(model, SocialGRU):
        raise ValueError("Only the simple_social_step Social-GRU is supported for all-sender effects")
    result = step_edge_effects(model, inputs, target, horizon)
    mask = inputs.agent_mask[0].cpu().numpy().astype(bool)
    measured = np.broadcast_to(mask, result["effect_vector_m"].shape[:2]).copy()
    measured[:, target] = False
    return {"predictions": result["predictions"].astype(np.float64),
            "effect_vector_m": np.where(measured[..., None], result["effect_vector_m"], np.nan),
            "measured": measured, "share": result["weight_share"].astype(np.float64),
            "raw_weight": result["raw_weight"].astype(np.float64),
            "collective_vector_m": result["collective_effect_vector_m"].astype(np.float64)}


# --------------------------------------------------------------------------- MoFlow
@torch.no_grad()
def moflow_all_sender_effects(runtime, raw, predicted, *, target: int, mode: int, seed: int, chunk_note=None):
    """Student edge interventions for all senders (edge off in one step), fixed scene plan and noise."""
    from saliency.predict import _predict_relative

    from spdiff_baseline.compare import causal_moflow_batch

    from .run import moflow_direct_effects

    mask = raw["context_mask"][0].cpu().numpy().astype(bool)
    agents, horizon = predicted.shape[2], predicted.shape[3]
    senders = [j for j in range(agents) if j != target and mask[j]]
    result = moflow_direct_effects(runtime, raw, predicted, target=target, senders=senders, mode=mode, seed=seed)
    causal = causal_moflow_batch(raw, runtime.device)
    anchor = causal["past_traj_original_scale"][:, :, -1, :2]
    baseline = (predicted - anchor[:, None, :, None])[0, mode, target]
    collective = np.zeros((horizon, 2))
    devices = list(range(torch.cuda.device_count())) if runtime.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        for step in range(horizon):
            edge = torch.ones((1, horizon, agents, agents), dtype=torch.bool, device=runtime.device)
            edge[0, step, target, :] = False
            edge[0, step, target, target] = True
            alternative = _predict_relative(runtime, {**causal, "social_edge_mask": edge},
                                            causal["past_traj_original_scale"], seed)[0, mode, target]
            previous_base = torch.zeros_like(baseline[step]) if step == 0 else baseline[step - 1]
            previous_alt = torch.zeros_like(alternative[step]) if step == 0 else alternative[step - 1]
            collective[step] = ((alternative[step] - previous_alt) - (baseline[step] - previous_base)).cpu().numpy()
    measured = np.asarray(result["measured_mask"], dtype=bool)
    return {"predictions": predicted[0, mode].cpu().numpy().astype(np.float64),
            "effect_vector_m": np.asarray(result["effect_vector_m"], dtype=np.float64), "measured": measured,
            "share": np.full(measured.shape, np.nan), "raw_weight": np.full(measured.shape, np.nan),
            "collective_vector_m": collective}


def moflow_from_npz(path: Path, agent_ids: np.ndarray, target_id: int):
    """Stored student diagnostic (best-ADE scene mode = an oracle choice) for the same scene."""
    data = np.load(path, allow_pickle=False)
    ids = np.asarray(data["agent_ids"])
    if ids.shape != agent_ids.shape or not np.array_equal(ids, agent_ids):
        raise ValueError("The MoFlow NPZ belongs to another scene")
    mode = int(data["selected_scene_mode"])
    effect = np.asarray(data["target_step_effect_m"], dtype=np.float64)
    attention = np.asarray(data["decoder_attention"], dtype=np.float64)
    horizon, agents = effect.shape
    target = int(np.flatnonzero(ids == target_id)[0])
    measured = np.isfinite(effect) & (attention > DIRECT_MINIMUM_SHARE)
    measured[:, target] = False
    vectors = np.where(measured, effect, np.nan)[..., None] * np.array([1.0, 0.0])   # magnitude only
    return {"predictions": np.asarray(data["predictions"], dtype=np.float64)[mode], "effect_vector_m": vectors,
            "measured": measured, "share": attention, "raw_weight": attention,
            "collective_vector_m": np.full((horizon, 2), np.nan), "oracle_mode": mode}


# --------------------------------------------------------------------------- filter
def physical_analysis(raw_result: dict, past: np.ndarray, target: int, dt: float) -> dict:
    """Direct mask, pair geometry and the earlier physical filter along the model's own rollout."""
    from simple_social_step.person_influence import PHYSICAL_DEFAULTS, _moflow_helpers

    helpers = _moflow_helpers()
    effects = np.linalg.norm(raw_result["effect_vector_m"], axis=-1)
    direct = np.asarray(raw_result["measured"], dtype=bool).copy()
    share = np.asarray(raw_result["share"], dtype=np.float64)
    with np.errstate(invalid="ignore"):
        direct &= ~np.isfinite(share) | (share > DIRECT_MINIMUM_SHARE)
    direct[:, target] = False
    effects = np.where(direct, effects, np.nan)
    geometry = helpers.pair_geometry(past, raw_result["predictions"], target, dt_seconds=dt,
                                     ttc_horizon_s=PHYSICAL_DEFAULTS["ttc_horizon_s"])
    masks = helpers.physical_masks(direct, effects, geometry, **PHYSICAL_DEFAULTS)
    return {"effects_m": effects, "direct": direct, "masks": {k: np.asarray(v) for k, v in masks.items()},
            "geometry": {k: np.asarray(v) for k, v in geometry.items()},
            "collective_m": np.linalg.norm(raw_result["collective_vector_m"], axis=-1)}


def top_senders(result: dict, step: int, count: int) -> list[dict]:
    """Strongest direct senders of one step with their physical status."""
    effects = result["effects_m"][step]
    masks = result["masks"]
    order = [j for j in np.argsort(np.where(np.isfinite(effects), effects, -1.0))[::-1] if np.isfinite(effects[j])]
    entries = []
    for agent in order[:count]:
        status = ("relevant" if masks["relevant"][step, agent] else
                  "rejected" if masks["rejected"][step, agent] else "below_threshold")
        entries.append({"agent": int(agent), "effect_m": float(effects[agent]), "status": status})
    return entries
