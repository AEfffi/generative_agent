"""Directed, once-only message interventions, with a fixed denominator."""
import torch

from .rollout import rollout


@torch.no_grad()
def edge_effect(model, obs, receiver, senders, step=0, horizon=12, batch_index=0):
    """Supports individual senders and groups; effects in metres, not percentages."""
    b, a = obs.agents.shape
    if not 0 <= batch_index < b or not 0 <= receiver < a:
        raise ValueError("Invalid receiver")
    if not obs.agents[batch_index, receiver]:
        raise ValueError("Receiver is padding")
    gate = obs.history.new_ones(b, a, a)
    for sender in senders:
        if not 0 <= sender < a or sender == receiver or not obs.agents[batch_index, sender]:
            raise ValueError("Invalid sender")
        gate[batch_index, receiver, sender] = 0
    base = rollout(model, obs, horizon)
    changed = rollout(model, obs, horizon, {step: gate})
    return {
        "direct_vector_m": (changed.displacements - base.displacements)[batch_index, receiver, step],
        "trajectory_delta_m": (changed.positions - base.positions)[batch_index, receiver],
    }
