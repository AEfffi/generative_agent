"""Strict-cohort K=1 metric sums. Sum numerators/counts across batches."""
import torch

from .train import validate_prediction


@torch.no_grad()
def metric_sums(prediction, targets, agents):
    horizon = prediction.shape[2]
    validate_prediction(prediction, targets, agents)
    strict = targets.strict & agents
    if (strict & ~targets.valid[:, :, :horizon].all(-1)).any():
        raise ValueError("Strict cohort contains missing target points")
    if not torch.isfinite(prediction[strict]).all() or not torch.isfinite(targets.position[:, :, :horizon][strict]).all():
        raise ValueError("Evaluated trajectories must be finite")
    reference = torch.where(strict[..., None, None], targets.position[:, :, :horizon], 0.0)
    distance = torch.where(strict[..., None], (prediction - reference).norm(dim=-1), 0.0)
    ade, fde = distance.mean(-1), distance[..., -1]
    counts = strict.sum(-1)
    present = counts > 0
    return {
        "ADE_sum": float(ade.sum()), "FDE_sum": float(fde.sum()),
        "JADE_sum": float((ade.sum(-1) / counts.clamp_min(1))[present].sum()),
        "JFDE_sum": float((fde.sum(-1) / counts.clamp_min(1))[present].sum()),
        "persons": int(strict.sum()), "scenes": int(present.sum()),
        "horizon_steps": horizon,
    }
