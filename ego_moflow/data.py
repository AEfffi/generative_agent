"""Datenweg: Ein-Schritt-Fenster an allen 12 Ankern → ``x_data`` wie beim MoFlow-Loader.

* Fenster: ``agent_flow.run_train.anchor_batch`` (Teacher Forcing wie Policy ``ego_all`` und V1): echte Vergangenheit
  bis zum Anker, Ziel ist der nächste echte Punkt, Kohorte ist die Startkohorte (``scenes.ego_anchor_view``).
* Merkmale: ``agent_flow.features`` (6 Kanäle, Min-Max aus train, −2 für fehlende Punkte), am Szenenanker bitgleich
  zu ``past_traj`` des MoFlow-Loaders.
* Ziel: Δp = p(t+1) − p(t) in Metern, Min-Max auf [−1, 1] je Achse mit den gemessenen Grenzen. Ein fehlender
  nächster Punkt bekommt 0,0 im normierten Raum (Gemini W3: ``p_losses`` bricht sonst bei NaN ab);
  ``future_valid_mask`` blendet ihn im Verlust aus.
* Masken: ``context_mask`` = ``prediction_mask`` = Kohorte am Anker, ``past_valid_mask`` = beobachtete Punkte.

Die Fenster stehen ankerweise hintereinander: Fenster ``offset · B + b`` ist Szene b am Anker ``offset``.
"""
from __future__ import annotations

import math
import time

import torch
from torch import Tensor

from agent_based_pedestrians.data import Observation
from agent_flow.features import anchor_state, fit_stats, normalize
from agent_flow.run_train import RealSource, anchor_batch, anchor_ranges

from .config import STEP_LIMIT_M, Scales

__all__ = ["RealSource", "anchor_ranges", "observation_inputs", "training_windows", "select", "trim_agents",
           "measure_scales", "normalize_delta", "unnormalize_delta", "window_count"]


def normalize_delta(delta: Tensor, scales: Scales) -> Tensor:
    from utils.normalization import normalize_min_max

    return normalize_min_max(delta, list(scales.fut_min), list(scales.fut_max), -1, 1)


def unnormalize_delta(value: Tensor, scales: Scales) -> Tensor:
    from utils.normalization import unnormalize_min_max

    return unnormalize_min_max(value, list(scales.fut_min), list(scales.fut_max), -1, 1)


def observation_inputs(obs: Observation, scales: Scales, dt: float) -> tuple[dict, Tensor]:
    """``x_data`` ohne Ziel aus einem Fenster ``[N,A,8,2]`` und der jetzige Punkt ``[N,A,2]`` (Meter)."""
    raw, position, _ = anchor_state(obs.history, obs.valid, obs.agents, dt)
    minimum = torch.tensor(scales.feature_min, dtype=raw.dtype, device=raw.device)
    maximum = torch.tensor(scales.feature_max, dtype=raw.dtype, device=raw.device)
    past = normalize(raw, obs.valid, obs.agents, minimum, maximum)
    x_data = {"past_traj": past, "past_valid_mask": obs.valid & obs.agents[..., None],
              "context_mask": obs.agents.clone(), "prediction_mask": obs.agents.clone()}
    return x_data, position


def training_windows(obs: Observation, targets, scales: Scales, dt: float, anchors=None) -> tuple[dict, Tensor, Tensor]:
    """Fenster eines Szenen-Batches: ``x_data`` mit ``fut_traj`` ``[N,A,1,2]`` (normiert) und ``future_valid_mask``,
    dazu Δp in Metern ``[N,A,2]`` und gültig ``[N,A]``."""
    stacked, goal, valid = anchor_batch(obs, targets, anchors)
    x_data, position = observation_inputs(stacked, scales, dt)
    zero = torch.zeros_like(goal)
    delta = torch.where(valid[..., None], goal - position, zero)
    future = torch.where(valid[..., None], normalize_delta(delta, scales), zero)
    x_data["fut_traj"] = future[:, :, None]
    x_data["future_valid_mask"] = valid[:, :, None]
    return x_data, delta, valid


def select(x_data: dict, index: Tensor) -> dict:
    """Fenster ``index`` aus jedem Eintrag (erste Achse)."""
    return {key: value[index] for key, value in x_data.items()}


def trim_agents(x_data: dict, *others: Tensor) -> tuple[dict, ...]:
    """Hintere Plätze weglassen, die in keinem Fenster belegt sind (Kohorte am Anker); Platznummern bleiben."""
    present = x_data["context_mask"].any(0)
    slots = int(present.nonzero().max()) + 1 if present.any() else 1
    trimmed = {key: value[:, :slots] for key, value in x_data.items()}
    return (trimmed, *(other[:, :slots] for other in others))


def window_count(valid: Tensor) -> Tensor:
    """Fenster mit mindestens einem bekannten nächsten Punkt (nur diese gehen in ``p_losses``)."""
    return valid.any(-1)


@torch.no_grad()
def measure_scales(data, source: RealSource, limit: int | None = None, log=print) -> Scales:
    """Merkmalsgrenzen wie der Loader und Grenzen/Streuung von Δp über alle gültigen Ein-Schritt-Ziele in train.

    Gemini F2 (übernommen 05.12.): Min, Max und die 0,1-/99,9-%-Quantile werden ausgegeben. Ist die größte
    Schrittlänge über 1,5 m (3,75 m/s), gelten die Quantile als Grenzen; Punkte werden dabei nicht gelöscht.
    ``sigma_data``: Wurzel aus dem Mittel der Varianzen von x und y der normierten Ziele (wie
    ``moflow_objectives.train_teacher.measure_flow_scale``).
    """
    begin = time.perf_counter()
    stats = fit_stats(data.train)
    dt = float(data.settings.dt)
    deltas = []
    for obs, targets, _ in source.batches("train", 64, limit=limit):
        stacked, goal, valid = anchor_batch(obs, targets)
        _, position, _ = anchor_state(stacked.history, stacked.valid, stacked.agents, dt)
        deltas.append((goal - position)[valid].double())
    delta = torch.cat(deltas)
    if not len(delta):
        raise ValueError("Keine Ein-Schritt-Ziele in train")
    minimum, maximum = delta.min(0).values, delta.max(0).values
    low, high = torch.quantile(delta, 0.001, dim=0), torch.quantile(delta, 0.999, dim=0)
    step = delta.norm(dim=-1)
    largest = float(step.max())
    rule = "quantile" if largest > STEP_LIMIT_M else "min_max"
    fut_min, fut_max = (low, high) if rule == "quantile" else (minimum, maximum)
    provisional = Scales(stats.minimum, stats.maximum, tuple(fut_min.tolist()), tuple(fut_max.tolist()), 1.0, rule)
    scaled = normalize_delta(delta, provisional)
    sigma = float(scaled.var(dim=0, unbiased=False).mean().sqrt())
    outside = float(((scaled < -1) | (scaled > 1)).any(-1).double().mean())
    report = {"zielpunkte": int(len(delta)), "min_m": minimum.tolist(), "max_m": maximum.tolist(),
              "quantil_0_1_m": low.tolist(), "quantil_99_9_m": high.tolist(),
              "groesste_schrittlaenge_m": largest, "schrittlaenge_99_9_m": float(torch.quantile(step, 0.999)),
              "grenze_m": STEP_LIMIT_M, "regel": rule, "anteil_ausserhalb_minus1_1": outside,
              "mittel_m": delta.mean(0).tolist(), "streuung_m": delta.std(0, unbiased=False).tolist(),
              "sigma_data": sigma, "sekunden": time.perf_counter() - begin}
    log(f"Δp in train ({report['zielpunkte']} Ziele): min {fmt(minimum)}, max {fmt(maximum)}, 0,1 % {fmt(low)}, "
        f"99,9 % {fmt(high)} m; größte Schrittlänge {largest:.3f} m -> Grenzen: {rule}; sigma_data {sigma:.4f}; "
        f"außerhalb [−1, 1]: {100 * outside:.3f} %")
    return Scales(stats.minimum, stats.maximum, tuple(float(v) for v in fut_min.tolist()),
                  tuple(float(v) for v in fut_max.tolist()), sigma, rule, report)


def fmt(values: Tensor) -> str:
    return "(" + ", ".join(f"{float(value):+.3f}" for value in values) + ")"


def total_updates(scenes: int, batch_size: int, epochs: int) -> int:
    return epochs * math.ceil(scenes / batch_size)
