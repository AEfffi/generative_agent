"""Vorhersage im geschlossenen Kreis (Bauplan B6): K Welten, in jedem Schritt zieht jede Person neu.

Alle Personen der Startkohorte entscheiden aus demselben Szenenzustand und rücken gleichzeitig vor; das Fenster
rückt eins weiter (``agent_based_pedestrians.rollout.advance``, unverändert importiert). Jede Welt ist eine
eigene Zukunft der ganzen Szene.

Rauschen: je Szene ein eigener Generator (Seed der Szene), daraus ``[K, F, A_Szene, 2]``. Damit hängt die
Zukunft einer Szene nur von ihrem Seed und ihren Personen ab, nicht davon, welche Szenen im selben Batch liegen.
Für den festen Kopf (V2) gibt es kein Rauschen; dann ist K = 1 sinnvoll.
"""
from __future__ import annotations

import torch
from torch import Tensor

from agent_based_pedestrians.data import Observation, Targets
from agent_based_pedestrians.geometry import Walls
from agent_based_pedestrians.rollout import advance

from .flow import decide, time_grid


def repeat_worlds(obs: Observation, worlds: int) -> Observation:
    """Jede Szene ``worlds``-mal hintereinander: ``[B·K, ...]``."""
    def rep(value):
        return value.repeat_interleave(worlds, 0)
    walls = Walls(rep(obs.walls.segments), rep(obs.walls.normals), rep(obs.walls.valid))
    return Observation(rep(obs.history), rep(obs.valid), rep(obs.agents), walls)


def scene_noise(agents: Tensor, worlds: int, horizon: int, seeds: list[int]) -> Tensor:
    """``[B·K, F, A, 2]`` Standardnormal; Szene b zieht ``[K, F, n_b, 2]`` aus ihrem eigenen Seed."""
    batch, slots = agents.shape
    noise = torch.zeros(batch, worlds, horizon, slots, 2)
    for index in range(batch):
        present = torch.nonzero(agents[index].cpu()).flatten()
        generator = torch.Generator().manual_seed(int(seeds[index]))
        noise[index][:, :, present] = torch.randn((worlds, horizon, len(present), 2), generator=generator)
    return noise.flatten(0, 1)


@torch.no_grad()
def sample_futures(model, obs: Observation, horizon: int = 12, worlds: int = 20, seeds: list[int] | None = None,
                   grid: Tensor | None = None, initial_noise: Tensor | None = None) -> Tensor:
    """Positionen ``[B,K,A,F,2]`` in Metern. ``seeds`` je Szene; ohne Angabe 0, 1, 2, … in Batch-Reihenfolge.

    ``initial_noise`` ``[B·K,F,A,2]`` gibt das Rauschen vor (statt es aus den Seeds zu ziehen), etwa das der vollen
    Szene, auf die verbleibenden Personen zugeschnitten: So behält bei der Ausdünnung jede Person ihr Rauschen.
    """
    batch = obs.history.shape[0]
    seeds = list(range(batch)) if seeds is None else list(seeds)
    if len(seeds) != batch:
        raise ValueError("Ein Seed je Szene")
    flow = model.config.head == "flow"
    if flow and grid is None:
        raise ValueError("Der Flow-Kopf braucht das Zeitgitter")
    state = repeat_worlds(obs, worlds)
    noise = None
    if flow:
        noise = scene_noise(obs.agents, worlds, horizon, seeds) if initial_noise is None else initial_noise
        if tuple(noise.shape) != (batch * worlds, horizon, obs.agents.shape[1], 2):
            raise ValueError("Das vorgegebene Rauschen passt nicht zu Szenen, Welten, Schritten und Personen")
        noise = noise.to(obs.history)
    positions = []
    for step in range(horizon):
        displacement, _ = decide(model, state, None if noise is None else noise[:, step], grid)
        state = advance(state, displacement)
        positions.append(state.history[:, :, -1])
    return torch.stack(positions, 2).view(batch, worlds, *positions[0].shape[1:2], horizon, 2)


def world_errors(positions: Tensor, targets: Targets, agents: Tensor) -> dict:
    """Szenenfehler je Welt auf der strengen Kohorte (wie ``evaluate.metric_sums``), summiert über Szenen.

    JADE einer Szene in einer Welt: Mittel über ihre Personen der mittleren Abweichung über 12 Schritte.
    ``JADE_avg`` mittelt über die Welten, ``minJADE`` nimmt die beste Welt; JFDE entsprechend am letzten Schritt.
    """
    horizon = positions.shape[3]
    strict = targets.strict & agents
    if (strict & ~targets.valid[:, :, :horizon].all(-1)).any():
        raise ValueError("Die strenge Kohorte enthält fehlende Zielpunkte")
    reference = torch.where(strict[..., None, None], targets.position[:, :, :horizon], 0.0)
    distance = (positions - reference[:, None]).norm(dim=-1)                    # [B,K,A,F]
    distance = torch.where(strict[:, None, :, None], distance, torch.zeros_like(distance))
    if not torch.isfinite(distance).all():
        raise ValueError("Nicht endliche Vorhersage")
    counts = strict.sum(-1).clamp_min(1)[:, None]                                # [B,1]
    present = strict.any(-1)
    jade = distance.mean(-1).sum(-1) / counts                                     # [B,K]
    jfde = distance[..., -1].sum(-1) / counts
    return {"JADE_avg_sum": float(jade.mean(1)[present].sum()), "minJADE_sum": float(jade.min(1).values[present].sum()),
            "JFDE_avg_sum": float(jfde.mean(1)[present].sum()), "minJFDE_sum": float(jfde.min(1).values[present].sum()),
            "scenes": int(present.sum()), "persons": int(strict.sum())}


__all__ = ["repeat_worlds", "scene_noise", "sample_futures", "world_errors", "time_grid"]
