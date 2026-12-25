"""Feste Wahl eines Schritts je Person und der geschlossene Kreis (Bauplan B7, Entscheidungen 05.12.).

* Teacher: Euler wie ``FlowMatcher.sample`` (t_k = k/10), aber mit **einem** gespeicherten 2D-Startrauschen
  ``[1,1,1,2]`` für alle Personen und Kandidaten (``tied_noise``; Gemini F6/W4: so hängt der Schritt nicht vom
  Listenplatz ab). Gewählt wird argmax des ``cls_head`` aus dem letzten Euler-Schritt.
* Student: fester Rauschvektor z ``[128]`` (Seed 0) für alle Fenster, M = 1; gewählt wird der Medoid der 20
  Kandidaten (Original-Student) oder argmax des Bewertungskopfs (zweite Variante).
* ``differentiable=True`` rechnet ohne ``no_grad``/``inference_mode`` (Gemini W5): Gradienten nach der Eingabe
  fließen durch den gewählten Kandidaten. Ein Wechsel des gewählten Kandidaten (k* geändert) ist nicht
  differenzierbar; ``mode_switches`` zählt ihn bei der Nachbarrose je Schubweite mit.
* Kreis: Alle Personen der Kohorte entscheiden aus demselben Zustand und gehen gleichzeitig
  (``agent_based_pedestrians.rollout.advance``, unverändert); 12 Schritte, eine Welt.
"""
from __future__ import annotations

import contextlib
import math

import numpy as np
import torch
from torch import Tensor

from agent_based_pedestrians.data import Observation
from agent_based_pedestrians.rollout import advance

from .config import Scales
from .data import observation_inputs, unnormalize_delta

RULES = ("cls", "medoid", "score", "mean")


def start_noise(seed: int, dtype=torch.float32) -> Tensor:
    """Festes Startrauschen des Teachers ``[1,1,1,2]``, einmal gezogen und mit dem Checkpoint gespeichert."""
    return torch.randn((1, 1, 1, 2), generator=torch.Generator().manual_seed(int(seed)), dtype=dtype)


def fixed_z(seed: int, dim: int = 128, dtype=torch.float32) -> Tensor:
    """Fester Rauschvektor des Students ``[D]`` (Länge etwa √D, typisch für das Training; Gemini F6)."""
    return torch.randn((dim,), generator=torch.Generator().manual_seed(int(seed)), dtype=dtype)


def euler_candidates(matcher, x_data: dict, start: Tensor, differentiable: bool = False) -> tuple[Tensor, Tensor]:
    """Kandidaten ``[B,K,A,2]`` (normiert) und Bewertung ``[B,K,A]`` nach ``sampling_steps`` Euler-Schritten.

    Rechnet genau wie ``FlowMatcher.sample``/``bwd_sample_t`` (``model_predictions`` des Originals), nur mit dem
    vorgegebenen Startrauschen ``start`` (``[1,1,1,2]``, ``[B,1,A,2]`` oder ``[B,K,A,2]``).
    """
    from models.flow_matching import _mask_agent_axis, _prediction_mask_from_batch

    cfg = matcher.cfg
    batch, slots = x_data["context_mask"].shape
    device = x_data["past_traj"].device
    dtype = x_data["past_traj"].dtype
    modes, steps = int(cfg.denoising_head_preds), int(cfg.sampling_steps)
    prediction_mask = _prediction_mask_from_batch(x_data, batch, slots, device)
    y = start.to(device=device, dtype=dtype).expand(batch, modes, slots, matcher.out_dim)
    y = _mask_agent_axis(y, prediction_mask)
    dt = 1.0 / steps
    grid = dt * np.arange(steps)  # wie im Original
    context = contextlib.nullcontext() if differentiable else torch.no_grad()
    with context:
        for value in grid:
            batched_t = torch.full((batch,), float(value), device=device, dtype=dtype)
            prediction = matcher.model_predictions(y, x_data, batched_t, False)
            y = _mask_agent_axis(y + prediction.pred_vel * dt, prediction_mask)
    return y, prediction.pred_score


def medoid_index(candidates: Tensor) -> Tensor:
    """Medoid je Person: Kandidat mit der kleinsten Summe der Abstände zu den anderen. ``[B,K,A,2]`` -> ``[B,A]``."""
    points = candidates.permute(0, 2, 1, 3)                                  # [B,A,K,2]
    distance = (points[:, :, :, None] - points[:, :, None]).norm(dim=-1)     # [B,A,K,K]
    return distance.sum(-1).argmin(-1)


def nearest_to_mean(candidates: Tensor) -> Tensor:
    """Kandidat, der der Mitte (dem Mittel) der Kandidaten am nächsten liegt. ``[B,K,A,2]`` -> ``[B,A]``."""
    return (candidates - candidates.mean(1, keepdim=True)).norm(dim=-1).argmin(1)


def gather_mode(candidates: Tensor, index: Tensor) -> Tensor:
    """Kandidat ``index`` ``[B,A]`` aus ``[B,K,A,2]`` -> ``[B,A,2]``."""
    return candidates.gather(1, index[:, None, :, None].expand(-1, 1, -1, candidates.shape[-1]))[:, 0]


def effective_modes(index: Tensor, modes: int = 20) -> float:
    """K_eff = exp(H) der Häufigkeiten (1 = immer derselbe Kandidat, ``modes`` = alle gleich oft)."""
    if index.numel() == 0:
        return float("nan")
    counts = torch.bincount(index.flatten().cpu(), minlength=modes).double()
    share = counts / counts.sum()
    share = share[share > 0]
    return float(math.exp(-(share * share.log()).sum()))


class TeacherChooser:
    """Teacher mit festem Startrauschen und argmax des ``cls_head``."""

    rule = "cls"

    def __init__(self, matcher, scales: Scales, start: Tensor, dt: float):
        self.matcher, self.scales, self.start, self.dt = matcher, scales, start, float(dt)

    def candidates(self, obs: Observation, differentiable: bool = False) -> tuple[Tensor, Tensor, dict]:
        x_data, _ = observation_inputs(obs, self.scales, self.dt)
        values, score = euler_candidates(self.matcher, x_data, self.start, differentiable)
        return unnormalize_delta(values, self.scales), score, x_data

    def choose(self, candidates: Tensor, score: Tensor) -> Tensor:
        return score.argmax(1)

    def decide(self, obs: Observation, differentiable: bool = False) -> tuple[Tensor, Tensor]:
        candidates, score, _ = self.candidates(obs, differentiable)
        index = self.choose(candidates, score)
        return _only_agents(gather_mode(candidates, index), obs), index


class StudentChooser:
    """Student mit festem z; Wahl per Medoid (Original), per Bewertungskopf (``score_head``) oder ``mean`` (W7):
    gegangen wird die Mitte (das Mittel) der Kandidaten; als gewählter Kandidat zählt der, der ihr am nächsten liegt
    (nur für K_eff)."""

    def __init__(self, student, scales: Scales, z: Tensor, dt: float, rule: str = "medoid", score_head=None):
        if rule not in ("medoid", "score", "mean") or (rule == "score") != (score_head is not None):
            raise ValueError("Student: Medoid oder Mitte ohne Kopf, score mit Kopf")
        self.student, self.scales, self.z, self.dt = student, scales, z, float(dt)
        self.rule, self.score_head = rule, score_head

    def candidates(self, obs: Observation, differentiable: bool = False) -> tuple[Tensor, Tensor | None, dict]:
        x_data, _ = observation_inputs(obs, self.scales, self.dt)
        context = contextlib.nullcontext() if differentiable else torch.no_grad()
        with context:
            out, readout, b_index, a_index = self.student.compact(x_data, noise=self.z)
            batch, slots = x_data["context_mask"].shape
            full = out.new_zeros((batch, slots, *out.shape[2:]))
            full[b_index, a_index] = out[:, 0]
            values = full.permute(0, 2, 1, 3)                            # [B,K,A,2]
            score = None
            if self.score_head is not None:
                logits = self.score_head(readout[:, 0])                  # [N,K]
                table = logits.new_full((batch, slots, logits.shape[-1]), 0.0)
                table[b_index, a_index] = logits
                score = table.permute(0, 2, 1)
        return unnormalize_delta(values, self.scales), score, x_data

    def choose(self, candidates: Tensor, score: Tensor | None) -> Tensor:
        if self.rule == "mean":
            return nearest_to_mean(candidates)
        return medoid_index(candidates) if self.rule == "medoid" else score.argmax(1)

    def decide(self, obs: Observation, differentiable: bool = False) -> tuple[Tensor, Tensor]:
        candidates, score, _ = self.candidates(obs, differentiable)
        index = self.choose(candidates, score)
        step = candidates.mean(1) if self.rule == "mean" else gather_mode(candidates, index)
        return _only_agents(step, obs), index


def _only_agents(displacement: Tensor, obs: Observation) -> Tensor:
    return torch.where(obs.agents[..., None], displacement, torch.zeros_like(displacement))


def rollout(chooser, obs: Observation, horizon: int = 12, differentiable: bool = False) -> tuple[Tensor, Tensor]:
    """Positionen ``[B,A,F,2]`` und gewählte Kandidaten ``[B,A,F]`` im geschlossenen Kreis (eine Welt)."""
    positions, chosen = [], []
    for _ in range(horizon):
        displacement, index = chooser.decide(obs, differentiable)
        obs = advance(obs, displacement)
        positions.append(obs.history[:, :, -1])
        chosen.append(index)
    return torch.stack(positions, 2), torch.stack(chosen, 2)


def mode_switches(base_index: Tensor, pushed_index: Tensor, mask: Tensor) -> float:
    """Anteil der Personen, deren gewählter Kandidat k* sich durch den Eingriff ändert (Gemini W5)."""
    mask = mask.bool()
    if not mask.any():
        return float("nan")
    return float((base_index != pushed_index)[mask].double().mean())
