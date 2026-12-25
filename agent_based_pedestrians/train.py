"""Training primitives, NOT a complete dataset/cluster training CLI."""
import torch
from torch import Tensor

from .data import Observation, Targets
from .model import EgoPolicy
from .rollout import rollout


def validate_prediction(prediction: Tensor, targets: Targets, agents: Tensor):
    if prediction.ndim != 4 or prediction.shape[-1] != 2 or prediction.shape[2] < 1:
        raise ValueError("Prediction must be [B,A,F,2] with F >= 1")
    if prediction.shape[:2] != targets.position.shape[:2] or agents.shape != prediction.shape[:2]:
        raise ValueError("Prediction and cohort shapes differ")
    if agents.dtype != torch.bool:
        raise ValueError("Agent mask must be bool")
    if targets.position.shape[2] < prediction.shape[2]:
        raise ValueError("Not enough target steps")


def position_loss(prediction: Tensor, targets: Targets, agents: Tensor):
    validate_prediction(prediction, targets, agents)
    horizon = prediction.shape[2]
    valid = targets.valid[:, :, :horizon] & agents[..., None]
    if not valid.any():
        raise ValueError("No valid training targets")
    reference = torch.where(valid[..., None], targets.position[:, :, :horizon], 0.0)
    if not torch.isfinite(reference).all():
        raise ValueError("Valid targets must be finite")
    if not torch.isfinite(prediction[valid]).all():
        raise ValueError("Evaluated predictions must be finite")
    difference = torch.where(valid[..., None], prediction - reference, 0.0)
    distance = torch.sqrt(difference.square().sum(-1) + 1e-6)
    return distance[valid].mean(), int(valid.sum())


def objective(model: EgoPolicy, obs: Observation, targets: Targets,
              mode: str, horizon: int = 12, ego_mask: Tensor | None = None):
    if mode == "ego_one_step":
        prediction = obs.history[:, :, -1:] + model(obs).displacement[:, :, None]
        selected = obs.agents
        if ego_mask is not None:
            if ego_mask.shape != obs.agents.shape or ego_mask.dtype != torch.bool:
                raise ValueError("Ego mask must be bool [B,A]")
            selected = selected & ego_mask
    elif mode == "joint_rollout":
        if ego_mask is not None:
            raise ValueError("Ego selection is only supported in the one-step mode")
        prediction = rollout(model, obs, horizon).positions
        selected = obs.agents
    else:
        raise ValueError("Unknown training mode")
    return position_loss(prediction, targets, selected)


def train_batch(model, optimizer, obs, targets, mode, horizon=12, ego_mask=None):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss, count = objective(model, obs, targets, mode, horizon, ego_mask)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return {"loss_m": float(loss.detach()), "valid_target_points": count, "mode": mode}
