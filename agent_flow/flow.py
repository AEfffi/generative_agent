"""Flow Matching für den nächsten Schritt einer Person (Bauplan B4) und der feste Kopf zum Vergleich (V2).

Ziel x₁ = r / s mit r = Δp − v·Δt (Abweichung von konstanter Geschwindigkeit, Meter) und s der Streuung (RMS) von
r je Achse in train. Pfad x_t = (1 − t)·x₀ + t·x₁ mit x₀ ~ N(0, I). Das Netz schätzt x̂₁ wie D1; der Verlust ist
der quadrierte Abstand in Metern, ‖(x̂₁ − x₁)·s‖², gemittelt über alle gültigen Zielpunkte und je ``draws`` Paare
aus Rauschen und Zeit. Die Zeit t ist im Training gleichverteilt auf [0, 1]; gezogen wird mit Euler in gleichen
Schritten t_k = k/10 (wahlweise logit-normal mit Euler an den Quantilen derselben Verteilung,
``moflow_objectives.flow_matcher.quantile_time_grid``, wie D1). Der letzte Schritt endet genau bei x̂₁.

Zufall: Rauschen und Zeiten kommen aus einem ``torch.Generator`` auf der CPU und werden dann aufs Gerät gelegt.
So hängen sie nur vom Seed ab, nicht vom Gerät, und ein fortgesetzter Lauf zieht dasselbe.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import Tensor

from agent_based_pedestrians.data import Observation

from .model import Context, EgoAgentFlow

SCHEDULES = ("logit_normal", "uniform")


@dataclass(frozen=True)
class FlowSettings:
    schedule: str = "uniform"
    mean: float = 0.0     # nur logit_normal: logit(t) ~ N(mean, std²); Standard in flow_matcher.py
    std: float = 1.0
    draws: int = 8        # Paare aus Rauschen und Zeit je Zielpunkt im Training
    steps: int = 10       # Euler-Schritte beim Ziehen, wie D1

    def __post_init__(self):
        if self.schedule not in SCHEDULES:
            raise ValueError(f"schedule muss {SCHEDULES} sein")
        if self.std <= 0 or self.draws < 1 or self.steps < 1:
            raise ValueError("std, draws und steps müssen positiv sein")

    def to_dict(self) -> dict:
        return asdict(self)


def sample_times(shape, settings: FlowSettings, generator: torch.Generator) -> Tensor:
    if settings.schedule == "uniform":
        return torch.rand(shape, generator=generator)
    return torch.sigmoid(settings.mean + settings.std * torch.randn(shape, generator=generator))


def time_grid(settings: FlowSettings) -> Tensor:
    """t_0 = 0 … t_S = 1; logit-normal an den Quantilen (wie D1), gleichverteilt in gleichen Schritten."""
    if settings.schedule == "uniform":
        return torch.linspace(0.0, 1.0, settings.steps + 1, dtype=torch.float64)
    import moflow_objectives  # noqa: F401
    from moflow_objectives.flow_matcher import quantile_time_grid

    return quantile_time_grid(settings.steps, settings.mean, settings.std)


def draw_pairs(count: int, settings: FlowSettings, generator: torch.Generator) -> tuple[Tensor, Tensor]:
    """Rauschen ``[V,M,2]`` und Zeiten ``[V,M]`` für ``count`` Zielpunkte, in dieser Reihenfolge gezogen."""
    noise = torch.randn((count, settings.draws, 2), generator=generator)
    return noise, sample_times((count, settings.draws), settings, generator)


def flow_loss(model: EgoAgentFlow, context: Context, residual: Tensor, valid: Tensor, settings: FlowSettings,
              generator: torch.Generator | None, pairs: tuple[Tensor, Tensor] | None = None) -> tuple[Tensor, int]:
    """Mittlerer quadrierter Abstand in m² zwischen x̂₁ und dem echten Schritt; Rückgabe (Verlust, Zielpunkte).

    ``pairs`` sind vorab gezogenes Rauschen und Zeiten (``draw_pairs``) für genau diese Zielpunkte; ohne Angabe
    zieht die Funktion selbst aus ``generator``.
    """
    count = int(valid.sum())
    if count == 0:
        raise ValueError("Kein gültiger Zielpunkt")
    scale = model.residual_rms
    condition = context.condition[valid]                     # [V,c]
    target = residual[valid] / scale                          # [V,2]
    noise, t = draw_pairs(count, settings, generator) if pairs is None else pairs
    if noise.shape != (count, settings.draws, 2) or t.shape != (count, settings.draws):
        raise ValueError("Vorab gezogene Paare passen nicht zu den Zielpunkten")
    noise, t = noise.to(target), t.to(target)
    x_t = (1 - t[..., None]) * noise + t[..., None] * target[:, None]
    estimate = model.estimate(condition, x_t, t)
    error = ((estimate - target[:, None]) * scale).square().sum(-1)
    return error.mean(), count


def fixed_loss(model: EgoAgentFlow, context: Context, residual: Tensor, valid: Tensor) -> tuple[Tensor, int]:
    """Verlust der Policy: √(Δx² + Δy² + 10⁻⁶) zwischen vorhergesagtem und echtem Punkt, gemittelt."""
    count = int(valid.sum())
    if count == 0:
        raise ValueError("Kein gültiger Zielpunkt")
    difference = model.fixed_residual(context.condition[valid]) - residual[valid]
    return torch.sqrt(difference.square().sum(-1) + 1e-6).mean(), count


def sample_residual(model: EgoAgentFlow, context: Context, noise: Tensor, grid: Tensor) -> Tensor:
    """Euler von t = 0 bis 1 je Person; ``noise`` ``[B,A,2]`` ist x₀. Rückgabe r in Metern ``[B,A,2]``.

    Ohne eigenes ``no_grad``: Die Erklärverfahren können so später durch den ersten Schritt ableiten.
    """
    x = noise
    shape = noise.shape[:-1]
    for index in range(len(grid) - 1):
        t, following = float(grid[index]), float(grid[index + 1])
        time = torch.full((*shape, 1), t, dtype=noise.dtype, device=noise.device)
        estimate = model.estimate(context.condition, x[..., None, :], time)[..., 0, :]
        x = x + (following - t) / (1.0 - t) * (estimate - x)
    return x * model.residual_rms


def residual_target(context: Context, position: Tensor, anchor: Tensor, dt: float) -> Tensor:
    """r = Δp − v·Δt in Metern, ``[B,A,2]``; nur an gültigen Zielpunkten sinnvoll."""
    return position - anchor - context.velocity * dt


def decide(model: EgoAgentFlow, obs: Observation, noise: Tensor | None = None, grid: Tensor | None = None):
    """Nächster Schritt aller Personen ``[B,A,2]`` (Meter); jede Person mit eigenem Rauschen ``noise[b, a]``."""
    context = model.context(obs)
    if model.config.head == "fixed":
        residual = model.fixed_residual(context.condition)
    else:
        if noise is None or grid is None:
            raise ValueError("Der Flow-Kopf braucht Rauschen und Zeitgitter")
        residual = sample_residual(model, context, noise, grid)
    step = context.velocity * model.config.dt + residual
    return torch.where(obs.agents[..., None], step, torch.zeros_like(step)), context
