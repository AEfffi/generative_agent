"""Schritt 1 zum Vergleich: Kollisions-Guidance beim Sampeln eines Teachers, ohne neues Training.

Der Teacher sagt in jedem Euler-Schritt direkt die fertige Zukunft x̂1 voraus. Guidance verschiebt
diese Schätzung in Metern so, dass die Kollisionsstrafe aus dem neuen Trainingsziel
(``person_collision_penalty`` mit harter und weicher Grenze aus der Kalibrierung) kleiner wird.
Der nächste Zustand x_t folgt dann der verschobenen Schätzung.

Arten:

- ``zwischen``: in allen Euler-Schritten außer dem letzten. Das ist die übliche Guidance; ihre
  Wirkung muss über x_t in die nächste Schätzung weitergetragen werden.
- ``ende``: nur im letzten Schritt. Die Ausgabe ist gleich x̂1 des letzten Schritts, das ist also
  eine Nachbearbeitung der fertigen Vorhersage.
- ``alle``: beides.

Befund vom 03.11. (Skript im Scratchpad): Mit ``drop_method: emb`` hört der Teacher kaum auf x_t
(0 % Weitergabe einer Verschiebung). ``zwischen`` wirkt deshalb fast nicht, ``ende`` senkt den
Kontakt fast auf null.

Ohne Treffer (Strafe 0) bleibt jeder Schritt bitgleich mit ``FlowMatcher.sample``; ein Test prüft das.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from einops import rearrange

from . import ROOT

from models.flow_matching import _mask_agent_axis, _past_from_batch, _prediction_mask_from_batch  # noqa: E402
from utils.normalization import normalize_min_max, unnormalize_min_max  # noqa: E402

from .losses import person_collision_penalty  # noqa: E402

MODES = {"zwischen": "Guidance in den Zwischenschritten", "ende": "Endkorrektur",
         "alle": "Guidance in allen Schritten"}
DEFAULT_CALIBRATION = "moflow_objectives/configs/calibration_bi2009.json"
LEARNING_RATE = 0.01  # von Hand gesetzt (Prüfung vom 03.11.): Schrittweite auf der Strafe
MAX_STEP_M = 0.02  # von Hand gesetzt: höchstens 2 cm je Punkt und Iteration, sonst springen Bahnen
ITERATIONS_BETWEEN = 5  # von Hand gesetzt: Iterationen je Zwischenschritt
ITERATIONS_END = 50  # von Hand gesetzt: Iterationen im letzten Schritt (höchstens 1 m je Punkt)


@dataclass(frozen=True)
class GuidanceSettings:
    """Art und Grenzen; die Grenzen stammen aus der Kalibrierung (aus den Daten gemessen)."""

    mode: str
    hard_radius_m: float
    soft_radius_m: float
    soft_weight: float
    calibration: str

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"Unbekannte Guidance {self.mode!r}; möglich: {', '.join(MODES)}")
        if not 0.0 < self.hard_radius_m <= self.soft_radius_m or self.soft_weight < 0:
            raise ValueError("Es muss 0 < harte Grenze <= weiche Grenze und Gewicht >= 0 gelten")

    @classmethod
    def from_calibration(cls, mode: str, path: str | Path | None = None, subset: str | None = None):
        file = Path(path or DEFAULT_CALIBRATION)
        file = file if file.is_absolute() else ROOT / file
        data = json.loads(file.read_text(encoding="utf-8"))
        if subset is not None and data["data"]["subset"] != subset:
            raise ValueError(f"Kalibrierung {file.name} gilt für {data['data']['subset']}, nicht für {subset}")
        shown = str(file.relative_to(ROOT)) if file.is_relative_to(ROOT) else str(file)
        return cls(mode, float(data["contact_radius_m"]), float(data["soft_radius_m"]),
                   float(data["soft_weight"]), shown)

    @property
    def label(self) -> str:
        return MODES[self.mode]

    def iterations(self, step: int, steps: int) -> int:
        """Iterationen im Euler-Schritt ``step`` (0 … steps-1)."""
        if step == steps - 1:
            return ITERATIONS_END if self.mode in ("ende", "alle") else 0
        return ITERATIONS_BETWEEN if self.mode in ("zwischen", "alle") else 0

    def stamp(self) -> dict:
        """Alles, was das Ergebnis bestimmt (für Stempel und Manifeste)."""
        return {**asdict(self), "learning_rate": LEARNING_RATE, "max_step_m": MAX_STEP_M,
                "iterations_between": ITERATIONS_BETWEEN, "iterations_end": ITERATIONS_END}


def repel(relative: torch.Tensor, anchor: torch.Tensor, mask: torch.Tensor, settings: GuidanceSettings,
          iterations: int) -> tuple[torch.Tensor, bool]:
    """Gradientenabstieg auf der Kollisionsstrafe; ``relative`` [B,K,A,F,2] in Metern ab dem Anker.

    Jede Zukunft k ist eine gemeinsame Szene; alle Personen dieser Zukunft weichen zugleich aus.
    Kein Zug zurück zur Vorhersage: Es wird nur so lange geschoben, bis die Strafe 0 ist oder die
    Iterationen aufgebraucht sind. Gibt die Bahnen und ``True`` zurück, wenn sich etwas bewegt hat.
    """
    current, changed = relative.detach(), False
    with torch.enable_grad():
        for _ in range(iterations):
            current = current.clone().requires_grad_(True)
            loss = person_collision_penalty(current, anchor, mask, hard_radius_m=settings.hard_radius_m,
                                            soft_radius_m=settings.soft_radius_m,
                                            soft_weight=settings.soft_weight).sum()
            if not loss.item() > 0:
                break
            (grad,) = torch.autograd.grad(loss, current)
            step = LEARNING_RATE * grad
            scale = (MAX_STEP_M / step.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp(max=1.0)
            current, changed = (current - step * scale).detach(), True
    return current.detach(), changed


def _bounds(model, device):
    cfg = model.cfg
    return (torch.as_tensor(cfg.fut_traj_min, dtype=torch.float32, device=device),
            torch.as_tensor(cfg.fut_traj_max, dtype=torch.float32, device=device))


def guided_sample(model, x_data: dict, settings: GuidanceSettings) -> torch.Tensor:
    """Wie ``FlowMatcher.sample`` (Euler, gleiche Zufallszahlen), mit Guidance auf x̂1.

    Rückgabe wie dort der letzte Zustand ``[B,K,A,F*2]`` in normierten Koordinaten.
    """
    cfg = model.cfg
    if model.solver != "euler":
        raise NotImplementedError(f"Guidance nur für den Euler-Löser, nicht für {model.solver!r}")
    if cfg.get("data_norm", None) != "min_max":
        raise NotImplementedError("Guidance setzt data_norm: min_max voraus")
    modes, frames = int(cfg.denoising_head_preds), int(cfg.future_frames)
    if int(model.out_dim) != frames * 2:
        raise NotImplementedError(f"Guidance erwartet 2 Koordinaten je Schritt, out_dim {model.out_dim}")
    device = model.device
    batch_size, agents = _past_from_batch(x_data).shape[:2]
    mask = _prediction_mask_from_batch(x_data, batch_size, agents, device)
    y_t = torch.randn((batch_size, modes, agents, model.out_dim), device=device)
    if cfg.tied_noise:
        y_t = y_t[:, :1].expand(-1, modes, -1, -1)
    y_t = _mask_agent_axis(y_t, mask)
    anchor = torch.nan_to_num(x_data["past_traj_original_scale"][:, :, -1, :2].to(device=device, dtype=torch.float32))
    low, high = _bounds(model, device)
    dt = 1.0 / model.sampling_steps
    times = dt * np.arange(model.sampling_steps)
    for step, t in enumerate(times):
        batched_t = torch.full((batch_size,), t, device=device, dtype=torch.float)
        with torch.no_grad():
            prediction = model.model_predictions(y_t, x_data, batched_t, False)
        velocity = prediction.pred_vel
        iterations = settings.iterations(step, len(times))
        if iterations:
            trajectory = rearrange(prediction.pred_data, "b k a (f d) -> b k a f d", f=frames)
            relative = unnormalize_min_max(trajectory, low, high, -1, 1)
            moved, changed = repel(relative, anchor, mask, settings, iterations)
            if changed:
                denoised = rearrange(normalize_min_max(moved, low, high, -1, 1), "b k a f d -> b k a (f d)")
                denoised = _mask_agent_axis(denoised, mask)
                velocity = _mask_agent_axis(model.predict_vel_from_data(denoised, y_t, batched_t), mask)
        y_t = _mask_agent_axis(y_t + velocity * dt, mask)
    return y_t


def predict_teacher(runtime, raw: dict, seed: int, settings: GuidanceSettings) -> torch.Tensor:
    """Wie ``spdiff_baseline.compare.predict_moflow`` für einen Teacher, nur mit Guidance.

    Rückgabe absolut in Metern ``[B,K,A,F,2]``.
    """
    from spdiff_baseline.compare import causal_moflow_batch

    causal = causal_moflow_batch(raw, runtime.device)
    devices = list(range(torch.cuda.device_count())) if runtime.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        if runtime.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        state = guided_sample(runtime.model, causal, settings)
    frames = int(runtime.cfg.future_frames)
    low, high = _bounds(runtime.model, state.device)
    relative = unnormalize_min_max(rearrange(state, "b k a (f d) -> b k a f d", f=frames), low, high, -1, 1)
    anchor = causal["past_traj_original_scale"][:, :, -1, :2]
    return relative + anchor[:, None, :, None]


__all__ = ["GuidanceSettings", "MODES", "guided_sample", "predict_teacher", "repel"]
