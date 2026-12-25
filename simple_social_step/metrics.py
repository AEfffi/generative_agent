"""Metriken fuer den Vergleich mit MoFlow auf identischer Kohorte.

ADE/FDE und JADE/JFDE laufen ueber dieselben Funktionen wie die MoFlow-
Auswertung (``compute_masked_ade_fde`` / ``compute_masked_jade_jfde`` aus
``moflow_official/trainer/denoising_model_trainers.py``):

* strikte Kohorte ``target_mask`` (vollstaendige Vergangenheit und Zukunft),
* ADE/FDE personengewichtet (Summe / Zahl der Zielpersonen),
* JADE/JFDE szenengewichtet (je Szene ueber Zielpersonen gemittelt, dann
  Summe / Zahl der Szenen mit mindestens einer Zielperson).

Fuer K=1 sind ``min`` und ``avg`` identisch. Fuer K>1 (MoFlow) ist ``min``
ein Oracle-Wert (Auswahl nach echter Zukunft) und wird so gekennzeichnet.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from trainer.denoising_model_trainers import (  # noqa: E402  (Pfad aus __init__)
    compute_masked_ade_fde,
    compute_masked_jade_jfde,
)

HORIZON_FRAMES = (3, 6, 9, 12)


def masked_position_loss(
    predicted: torch.Tensor,
    future_position: torch.Tensor,
    future_valid: torch.Tensor,
    horizon: int | None = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mittlerer euklidischer Positionsfehler ueber echte Zukunftspunkte.

    Nur ``future_valid`` zaehlt; aufgefuellte Tails gehen nicht ein. Normiert
    durch die tatsaechliche Zahl gueltiger Ziele.
    """
    steps = predicted.shape[2] if horizon is None else int(horizon)
    valid = future_valid[:, :, :steps].bool()
    difference = predicted[:, :, :steps] - future_position[:, :, :steps]
    # Ungueltige Ziele vor der Wurzel neutralisieren (keine NaN-Gradienten).
    difference = torch.where(valid[..., None], difference, torch.zeros_like(difference))
    distance = torch.sqrt((difference**2).sum(dim=-1) + eps)
    count = valid.sum()
    loss = (distance * valid.to(distance.dtype)).sum() / count.clamp_min(1).to(distance.dtype)
    return loss, count


class MetricAccumulator:
    """Summiert Fehler ueber Batches; ``summary`` teilt durch echte Nenner."""

    def __init__(self, num_steps: int = 12, dt: float = 0.4, horizons=HORIZON_FRAMES):
        self.num_steps = int(num_steps)
        self.dt = float(dt)
        self.horizons = [int(h) for h in horizons if int(h) <= self.num_steps]
        self.num_modes: int | None = None
        zeros = lambda: [0.0] * len(self.horizons)  # noqa: E731
        self.sums = {
            key: zeros()
            for key in (
                "ADE_min", "FDE_min", "ADE_avg", "FDE_avg",
                "JADE_min", "JFDE_min", "JADE_avg", "JFDE_avg",
            )
        }
        self.step_sum_avg = np.zeros(self.num_steps)
        self.step_sum_agent_best = np.zeros(self.num_steps)
        self.step_sum_scene_best = np.zeros(self.num_steps)
        self.step_count = np.zeros(self.num_steps, dtype=np.int64)
        self.observed_step_sum = np.zeros(self.num_steps)
        self.observed_step_count = np.zeros(self.num_steps, dtype=np.int64)
        self.num_target_slots = 0
        self.num_target_scenes = 0
        self.num_scenes = 0
        self.num_prediction_slots = 0

    @staticmethod
    def distances(predicted: torch.Tensor, future_position: torch.Tensor) -> torch.Tensor:
        """[B,K,A,T,2] und [B,A,T,2] -> [B,K,A,T]."""
        return (predicted - future_position[:, None]).norm(dim=-1)

    def add(
        self,
        distances: torch.Tensor,
        target_mask: torch.Tensor,
        future_valid: torch.Tensor,
        prediction_mask: torch.Tensor,
    ) -> None:
        if distances.ndim != 4:
            raise ValueError("distances muss [B,K,A,T] sein")
        distances = distances.detach().cpu().double()
        target_mask = target_mask.detach().bool().cpu()
        future_valid = future_valid.detach().bool().cpu()
        prediction_mask = prediction_mask.detach().bool().cpu()
        batch_size, modes, _, steps = distances.shape
        if steps < self.num_steps:
            raise ValueError(f"{steps} Schritte, erwartet {self.num_steps}")
        distances = distances[..., : self.num_steps]
        if self.num_modes is None:
            self.num_modes = modes
        elif self.num_modes != modes:
            raise ValueError("Zahl der Modi aendert sich zwischen Batches")

        for index, end_frame in enumerate(self.horizons):
            ade, fde, ade_avg, fde_avg = compute_masked_ade_fde(distances, end_frame, target_mask)
            jade, jfde, jade_avg, jfde_avg = compute_masked_jade_jfde(
                distances, end_frame, target_mask
            )
            self.sums["ADE_min"][index] += float(ade)
            self.sums["FDE_min"][index] += float(fde)
            self.sums["ADE_avg"][index] += float(ade_avg)
            self.sums["FDE_avg"][index] += float(fde_avg)
            self.sums["JADE_min"][index] += float(jade)
            self.sums["JFDE_min"][index] += float(jfde)
            self.sums["JADE_avg"][index] += float(jade_avg)
            self.sums["JFDE_avg"][index] += float(jfde_avg)

        # Kurve "Mittel ueber Samples" (fuer K=1 die einzige Kurve).
        per_step_avg = distances.mean(dim=1)  # [B,A,T]
        self.step_sum_avg += (per_step_avg * target_mask[..., None]).sum(dim=(0, 1)).numpy()
        # Oracle-Kurven: Modus je Person bzw. je Szene nach 12-Schritt-ADE.
        agent_ade = distances.mean(dim=-1)  # [B,K,A]
        agent_best = agent_ade.argmin(dim=1)  # [B,A]
        gathered = distances.gather(
            1, agent_best[:, None, :, None].expand(-1, 1, -1, self.num_steps)
        )[:, 0]
        self.step_sum_agent_best += (gathered * target_mask[..., None]).sum(dim=(0, 1)).numpy()
        counts = target_mask.sum(dim=-1).clamp_min(1).double()  # [B]
        scene_ade = (agent_ade * target_mask[:, None]).sum(dim=-1) / counts[:, None]  # [B,K]
        scene_best = scene_ade.argmin(dim=1)  # [B]
        scene_selected = distances[torch.arange(batch_size), scene_best]  # [B,A,T]
        self.step_sum_scene_best += (
            (scene_selected * target_mask[..., None]).sum(dim=(0, 1)).numpy()
        )
        self.step_count += int(target_mask.sum())

        observed = future_valid[..., : self.num_steps] & prediction_mask[..., None]
        self.observed_step_sum += (per_step_avg * observed).sum(dim=(0, 1)).numpy()
        self.observed_step_count += observed.sum(dim=(0, 1)).numpy().astype(np.int64)

        self.num_target_slots += int(target_mask.sum())
        self.num_target_scenes += int(target_mask.any(dim=-1).sum())
        self.num_scenes += int(batch_size)
        self.num_prediction_slots += int(prediction_mask.sum())

    def summary(self, protocol: str, note: str = "") -> dict[str, Any]:
        slots = max(self.num_target_slots, 1)
        scenes = max(self.num_target_scenes, 1)
        result: dict[str, Any] = {
            "protocol": protocol,
            "note": note,
            "num_modes": self.num_modes,
            "cohort": "strikte target_mask (vollstaendige Vergangenheit und Zukunft)",
            "horizon_frames": self.horizons,
            "horizons_s": [round(h * self.dt, 3) for h in self.horizons],
            "num_scenes": self.num_scenes,
            "num_target_slots": self.num_target_slots,
            "num_target_scenes": self.num_target_scenes,
            "num_prediction_slots": self.num_prediction_slots,
            "weighting": {
                "ADE/FDE": "personengewichtet: Summe / num_target_slots",
                "JADE/JFDE": "szenengewichtet: Szenenmittel, Summe / num_target_scenes",
            },
        }
        for key, values in self.sums.items():
            denominator = scenes if key.startswith("J") else slots
            result[key] = [value / denominator for value in values]
        if self.num_modes == 1:
            for key in ("ADE", "FDE", "JADE", "JFDE"):
                result[key] = result[f"{key}_min"]
        steps = np.maximum(self.step_count, 1)
        result["per_step_time_s"] = [round((i + 1) * self.dt, 3) for i in range(self.num_steps)]
        result["per_step_error_m"] = (self.step_sum_avg / steps).tolist()
        result["per_step_count"] = self.step_count.tolist()
        if self.num_modes and self.num_modes > 1:
            result["per_step_error_agent_best_oracle_m"] = (
                self.step_sum_agent_best / steps
            ).tolist()
            result["per_step_error_scene_best_oracle_m"] = (
                self.step_sum_scene_best / steps
            ).tolist()
        observed = np.maximum(self.observed_step_count, 1)
        result["observed_per_step_error_m"] = (self.observed_step_sum / observed).tolist()
        result["observed_per_step_count"] = self.observed_step_count.tolist()
        result["observed_note"] = (
            "Zusatzgroesse: alle tatsaechlich beobachteten Zukunftspunkte aller "
            "Vorhersagepersonen (inklusive zensierter Personen), je Schritt gemittelt"
        )
        return result
