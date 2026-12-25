"""Directed next-movement effects without changing trained model sources.

The interventions remove a sender's local message into the target only in one
physical step. The existing aggregation denominator stays fixed. They measure
model dependencies, not human causality; prior information about that sender
and indirect routes through other agents remain present.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import fields, replace
from typing import Iterable

import numpy as np
import torch


def _arguments(past_position, agent_mask, horizon, target_index, sender_indices):
    if past_position.ndim != 4 or past_position.shape[0] != 1 or past_position.shape[-1] != 2:
        raise ValueError("Influence requires one scene [1,A,P,2]")
    agents = past_position.shape[1]
    if agent_mask.shape != (1, agents) or horizon < 1:
        raise ValueError("Invalid agent mask or horizon")
    if not 0 <= target_index < agents or not bool(agent_mask[0, target_index]):
        raise ValueError("Target must be a real start-anchor agent")
    senders = [int(sender) for sender in sender_indices]
    if len(set(senders)) != len(senders):
        raise ValueError("Sender indices must be unique")
    for sender in senders:
        if sender == target_index or not 0 <= sender < agents or not bool(agent_mask[0, sender]):
            raise ValueError("Senders must be other real start-anchor agents")
    return agents, senders


@contextmanager
def spdiff_edge_gate(model, receiver: int, sender: int, *, batch_index: int = 0):
    """Remove one directed pair numerator in every social graph layer.

    Both message and vector coefficients are gated: merely zeroing the message
    would leave the bias of ``force_coefficients`` active. Hooks are temporary
    and removed even when sampling fails. Geometry and its denominator do not
    change. This context must not overlap concurrent inference on this model.
    """
    if receiver == sender or min(receiver, sender, batch_index) < 0:
        raise ValueError("The intervention requires a directed non-self edge")
    handles = []

    def remove_pair(_module, _inputs, output):
        if output.ndim != 4 or max(receiver, sender) >= output.shape[1] or batch_index >= output.shape[0]:
            raise ValueError("Unsupported SPDiff social-layer pair tensor")
        value = output.clone()
        value[batch_index, receiver, sender] = 0
        return value

    try:
        for layer in model.social_layers:
            handles.append(layer.messages.register_forward_hook(remove_pair))
            handles.append(layer.force_coefficients.register_forward_hook(remove_pair))
        yield
    finally:
        for handle in handles:
            handle.remove()


def _noise_bank(past_position, *, horizon, num_samples, seed):
    if past_position.ndim != 4 or past_position.shape[0] != 1:
        raise ValueError("Noise reconstruction requires a single scene")
    if horizon < 1 or num_samples < 1:
        raise ValueError("horizon and num_samples must be positive")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    shape = (num_samples, past_position.shape[1], 2)
    # Separate draws reproduce sample()'s per-physical-step RNG consumption.
    return torch.stack([
        torch.randn(shape, generator=generator, dtype=past_position.dtype)
        for _ in range(horizon)
    ]).to(past_position.device)


def fixed_sample_noise(model, past_position, *, horizon, num_samples, seed, fixed_index=0):
    """DDIM initial noise [H,A,2] for the selected sample of a K-sample call."""
    if not 0 <= fixed_index < num_samples:
        raise ValueError("fixed_index must index the complete scene sample bank")
    # model is intentionally accepted to make call sites explicit about which
    # sampler is being diagnosed. DDIM's initial draws depend on tensor shape.
    model._schedule(None, "ddim")
    return _noise_bank(past_position, horizon=horizon, num_samples=num_samples, seed=seed)[:, fixed_index]


def _select_state(state, index):
    return replace(state, **{
        item.name: getattr(state, item.name)[index:index + 1].clone()
        for item in fields(state)
        if torch.is_tensor(getattr(state, item.name))
    })


def _result(vectors, measured, predictions, senders, **metadata):
    effect = np.linalg.norm(vectors, axis=-1)
    return {
        "effect_m": effect, "effect_vector_m": vectors,
        "measured_mask": measured, "baseline_positions": predictions,
        "sender_indices": list(senders),
        "effect_sign": "gated minus ungated next target movement",
        "scope": "direct next movement, local edge removed only in the current physical step",
        "limitations": [
            "Local model dependency, not human causality.",
            "Sender information in the history and indirect paths through other agents remain.",
            "Only explicitly listed sender edges were measured; unmeasured values are NaN.",
        ],
        **metadata,
    }


@torch.no_grad()
def spdiff_direct_effects(
    model, past_position, past_valid, agent_mask, *, horizon: int,
    target_index: int, sender_indices: Iterable[int], seed: int = 42,
    sampling_steps: int | None = None, sampler: str = "ddim",
    num_samples: int = 20, fixed_index: int = 0,
):
    """One physical-step edge interventions with paired, fixed DDIM noise.

    Baseline rollout reproduces the original K-sample call exactly. At each
    saved pre-step state the selected sample is evaluated alone, both ungated
    and gated, to reduce counterfactual cost. Its ungated next state must agree
    with the K-bank state within 2e-5 absolute/relative floating-point tolerance.
    Effects subtract the same-shape ungated result, cancelling batching drift.
    DDPM is deliberately rejected because its posterior noise would require a
    separate paired replay mechanism.
    """
    agents, senders = _arguments(past_position, agent_mask, horizon, target_index, sender_indices)
    if sampler != "ddim":
        raise ValueError("SPDiff influence supports paired DDIM only; use DDIM for all influence GIFs")
    if not 0 <= fixed_index < num_samples:
        raise ValueError("fixed_index must index the complete scene sample bank")
    model._schedule(sampling_steps, sampler)
    positions, valid, mask = model._check_past(past_position, past_valid, agent_mask)

    def repeat(tensor):
        return tensor[:, None].expand(-1, num_samples, *tensor.shape[1:]).reshape(
            num_samples, *tensor.shape[1:])

    state = model.encode_history(repeat(positions), repeat(valid), repeat(mask))
    noise = _noise_bank(positions, horizon=horizon, num_samples=num_samples, seed=seed)
    vectors = np.full((horizon, agents, 2), np.nan, dtype=np.float64)
    measured = np.zeros((horizon, agents), dtype=bool)
    predictions = []
    maximum_drift = 0.0
    for step in range(horizon):
        baseline_acceleration = model._sample_step(
            state, sampling_steps=sampling_steps, sampler="ddim", generator=None,
            initial_noise=noise[step],
        )
        next_state = model.advance(state, baseline_acceleration)
        predictions.append(next_state.position[fixed_index].cpu().numpy())
        single = _select_state(state, fixed_index)
        selected_noise = noise[step, fixed_index:fixed_index + 1]
        single_acceleration = model._sample_step(
            single, sampling_steps=sampling_steps, sampler="ddim", generator=None,
            initial_noise=selected_noise,
        )
        single_next = model.advance(single, single_acceleration)
        expected = next_state.position[fixed_index:fixed_index + 1]
        maximum_drift = max(maximum_drift, float((single_next.position - expected).norm(dim=-1).max()))
        if not torch.allclose(single_next.position, expected, atol=2e-5, rtol=2e-5):
            raise RuntimeError("Selected SPDiff sample changes materially when evaluated alone")
        for sender in senders:
            with spdiff_edge_gate(model, target_index, sender):
                gated_acceleration = model._sample_step(
                    single, sampling_steps=sampling_steps, sampler="ddim", generator=None,
                    initial_noise=selected_noise,
                )
                gated_next = model.advance(single, gated_acceleration)
            effect = gated_next.position[0, target_index] - single_next.position[0, target_index]
            vectors[step, sender] = effect.cpu().numpy()
            measured[step, sender] = True
        state = next_state
    return _result(
        vectors, measured, np.stack(predictions, axis=1), senders,
        sampler="ddim", sampling_steps=sampling_steps or model.config.diffusion_steps,
        num_samples=num_samples, fixed_index=fixed_index, seed=int(seed),
        max_single_vs_bank_error_m=maximum_drift,
        gate_scope="all social layers and all diffusion evaluations of this one physical step; denominator fixed",
    )


@torch.no_grad()
def gru_direct_effects(
    model, past_position, past_valid, agent_mask, *, horizon: int,
    target_index: int, sender_indices: Iterable[int], **_sampling_options,
):
    """Same next-movement intervention for either supported Social-GRU."""
    agents, senders = _arguments(past_position, agent_mask, horizon, target_index, sender_indices)
    state = model.encode_history(past_position, past_valid, agent_mask)
    vectors = np.full((horizon, agents, 2), np.nan, dtype=np.float64)
    measured = np.zeros((horizon, agents), dtype=bool)
    predictions = []
    for step in range(horizon):
        output = model.step(state, agent_mask)
        predictions.append(output.state.position[0].cpu().numpy())
        for sender in senders:
            gate = past_position.new_ones((1, agents, agents))
            gate[0, target_index, sender] = 0
            alternative = model.step(state.clone(), agent_mask, gate=gate)
            vectors[step, sender] = (
                alternative.displacement[0, target_index] - output.displacement[0, target_index]
            ).cpu().numpy()
            measured[step, sender] = True
        state = output.state
    return _result(
        vectors, measured, np.stack(predictions, axis=1), senders,
        num_samples=1, fixed_index=0,
        gate_scope="one local social message step; original aggregation denominator fixed",
    )
