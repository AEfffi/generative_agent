from dataclasses import dataclass

import torch
from torch import Tensor

from .data import Observation
from .model import Decision, EgoPolicy


@dataclass
class Rollout:
    positions: Tensor       # [B,A,F,2]
    displacements: Tensor   # [B,A,F,2]
    decisions: list[Decision]


def advance(obs: Observation, displacement: Tensor) -> Observation:
    """Simultaneous update; no mutation, no detach, no future observations."""
    anchor = torch.where(obs.agents[..., None], obs.history[:, :, -1], 0.0)
    position = anchor + displacement
    history = torch.cat((obs.history[:, :, 1:], position[:, :, None]), 2)
    valid = torch.cat((obs.valid[:, :, 1:], obs.agents[..., None]), 2)
    return Observation(history, valid, obs.agents, obs.walls)


def rollout(model: EgoPolicy, obs: Observation, horizon: int = 12,
            gates: dict[int, Tensor] | None = None) -> Rollout:
    """Gate keys are zero-based physical steps. Gradients traverse all agents."""
    if horizon < 1:
        raise ValueError("Horizon must be positive")
    gates = {} if gates is None else gates
    if any(s < 0 or s >= horizon for s in gates):
        raise ValueError("Gate step outside horizon")
    positions, displacements, decisions = [], [], []
    for step in range(horizon):
        decision = model(obs, gates.get(step))
        obs = advance(obs, decision.displacement)
        positions.append(obs.history[:, :, -1])
        displacements.append(decision.displacement)
        decisions.append(decision)
    return Rollout(torch.stack(positions, 2), torch.stack(displacements, 2), decisions)
