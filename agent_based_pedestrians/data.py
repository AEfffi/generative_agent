from dataclasses import dataclass

import torch
from torch import Tensor

from .geometry import Walls


@dataclass(frozen=True)
class Observation:
    history: Tensor       # [B,A,P,2], metres; fixed time raster
    valid: Tensor         # [B,A,P], actual observation / generated-state availability
    agents: Tensor        # [B,A], fixed causal start cohort
    walls: Walls

    def __post_init__(self):
        if self.history.ndim != 4 or self.history.shape[-1] != 2:
            raise ValueError("History must be [B,A,P,2]")
        if self.valid.shape != self.history.shape[:-1] or self.agents.shape != self.history.shape[:2]:
            raise ValueError("Incompatible observation masks")
        if self.valid.dtype != torch.bool or self.agents.dtype != torch.bool:
            raise ValueError("Observation masks must be bool")
        if (self.agents & ~self.valid[..., -1]).any():
            raise ValueError("Active agents require a valid anchor")
        if self.walls.segments.shape[0] != self.history.shape[0]:
            raise ValueError("Geometry batch mismatch")
        mask = self.valid & self.agents[..., None]
        if not torch.isfinite(self.history[mask]).all():
            raise ValueError("Valid history must be finite")

    def to(self, device):
        return Observation(self.history.to(device), self.valid.to(device), self.agents.to(device), self.walls.to(device))


@dataclass(frozen=True)
class Targets:
    position: Tensor      # [B,A,F,2], absolute metres
    valid: Tensor         # [B,A,F], actual measured future only
    strict: Tensor        # [B,A], evaluation cohort only

    def __post_init__(self):
        if self.position.ndim != 4 or self.position.shape[-1] != 2 or self.position.shape[2] < 1:
            raise ValueError("Targets must be [B,A,F,2] with F >= 1")
        if self.valid.shape != self.position.shape[:-1] or self.strict.shape != self.position.shape[:2]:
            raise ValueError("Incompatible target masks")
        if self.valid.dtype != torch.bool or self.strict.dtype != torch.bool:
            raise ValueError("Target masks must be bool")

    def to(self, device):
        return Targets(self.position.to(device), self.valid.to(device), self.strict.to(device))


def fill_history(history: Tensor, valid: Tensor) -> Tensor:
    """Fehlende frühere Punkte mit der nächsten beobachteten Position füllen: ``[B,A,P,2]`` ohne Lücken.

    War eine Person zu Beginn des Fensters noch nicht zu sehen, steht sie in den aufgefüllten Punkten an der
    Stelle, an der sie zuerst beobachtet wurde. Die Schritte dazwischen sind damit null, auch der Schritt in
    den ersten beobachteten Punkt hinein: Die Person „ist noch nicht losgegangen“. ``valid`` bleibt die
    Auskunft, welche Punkte wirklich gemessen (oder im Rollout erzeugt) sind. Der letzte Punkt, der Anker,
    muss gültig sein; ohne ihn bleibt die Zeile null (Füllplätze).
    """
    base = torch.where(valid[..., None], history, torch.zeros_like(history))
    columns = [base[:, :, -1]]
    for index in range(history.shape[2] - 2, -1, -1):
        columns.append(torch.where(valid[:, :, index, None], base[:, :, index], columns[-1]))
    return torch.stack(columns[::-1], 2)


def step_velocities(filled: Tensor, dt: float) -> Tensor:
    """Geschwindigkeit je Rasterpunkt ``[B,A,P,2]`` aus der aufgefüllten Bahn; der erste Punkt hat null."""
    velocity = torch.zeros_like(filled)
    velocity[:, :, 1:] = (filled[:, :, 1:] - filled[:, :, :-1]) / dt
    return velocity


def from_scene_batch(batch, walls: Walls) -> tuple[Observation, Targets]:
    """Adapter for simple_social_step.data.SceneBatch; never infers geometry from targets."""
    obs = Observation(batch.inputs.past_position, batch.inputs.past_valid,
                      batch.inputs.agent_mask, walls)
    targets = Targets(batch.targets.future_position, batch.targets.future_valid,
                      batch.targets.target_mask)
    return obs, targets
