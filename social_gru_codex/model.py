"""Separate Codex Social-GRU variant with causal motion and anticipation features.

The scene state, rollout protocol, and edge interventions deliberately use the
existing implementation. This module owns the changed model mathematics; no
weights or files in ``simple_social_step`` are modified.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from simple_social_step.model import (
    RolloutOutput,
    SceneState,
    SocialGRU,
    SocialGRUConfig,
    StepOutput,
    edge_gate,
)


MODEL_ID = "social_gru_codex_v1"


@dataclass(frozen=True)
class SocialGRUCodexConfig(SocialGRUConfig):
    """Settings for the new model, with independently switchable refinements.

    ``velocity_window=2``, ``anticipation=False``, ``pair_gate=False`` and
    ``output_mode='velocity_residual'`` recover the original model equations.
    ``acceleration_limit_mps2`` bounds each Cartesian acceleration component,
    rather than the Euclidean acceleration norm.
    """

    pair_gate: bool = True
    output_mode: str = "acceleration_residual"
    velocity_window: int = 3
    anticipation: bool = True
    anticipation_horizon_s: float = 4.8
    anticipation_speed_floor_mps: float = 0.2
    acceleration_limit_mps2: float | None = 2.5
    aggregation: str = "normalized"

    def __post_init__(self) -> None:
        if self.output_mode not in {
            "velocity_residual", "acceleration_residual", "displacement"
        }:
            raise ValueError(f"Unknown output_mode: {self.output_mode}")
        for name in (
            "bandwidth_m", "dt", "anticipation_horizon_s",
            "anticipation_speed_floor_mps",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and > 0")
        for name in ("hidden_dim", "pair_hidden_dim", "message_dim", "velocity_window"):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.velocity_window < 2:
            raise ValueError("velocity_window must be >= 2")
        limit = self.acceleration_limit_mps2
        if limit is not None and (not math.isfinite(float(limit)) or limit <= 0):
            raise ValueError("acceleration_limit_mps2 must be null or finite and > 0")
        if self.aggregation not in {"normalized", "sum"}:
            raise ValueError("aggregation must be 'normalized' or 'sum'")

    @classmethod
    def from_dict(
        cls, values: dict[str, Any], dt: float | None = None
    ) -> "SocialGRUCodexConfig":
        known_names = {item.name for item in fields(cls)}
        unknown = set(values) - known_names
        if unknown:
            raise ValueError(f"Unknown model settings: {sorted(unknown)}")
        known = dict(values)
        if dt is not None:
            known["dt"] = float(dt)
        return cls(**known)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SocialGRUCodex(SocialGRU):
    """Masked history GRU, directed pair messages, simultaneous recurrent steps.

    Inputs and state use meters and seconds. The default head predicts an
    acceleration correction, integrated semi-implicitly as
    ``dx = v * dt + a * dt**2``. It starts at zero, so the untrained model
    exactly extrapolates the causal history velocity estimate.
    """

    MODEL_ID = MODEL_ID

    def __init__(self, config: SocialGRUCodexConfig, normalization: dict[str, Any]):
        # Initialize shared layers through the original implementation; the new
        # acceleration mode is handled exclusively by our step() below.
        original_fields = {item.name for item in fields(SocialGRUConfig)}
        base_values = {name: getattr(config, name) for name in original_fields}
        base_values["output_mode"] = "velocity_residual"
        super().__init__(SocialGRUConfig(**base_values), normalization)
        self.config = config
        if config.anticipation:
            self.pair_geometry = nn.Linear(11, int(config.pair_hidden_dim))

    def _history_velocity(
        self, position: torch.Tensor, valid: torch.Tensor, t: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Masked linear fit on the last W temporal slots, including slot t.

        Actual slot times are retained across missing observations. A current
        observation and at least one other observed point are required. This
        method uses only times <= t and remains differentiable in positions.
        """
        if self.config.velocity_window == 2:
            if t == 0:
                return torch.zeros_like(position[:, :, 0]), torch.zeros_like(valid[:, :, 0])
            known = valid[:, :, t] & valid[:, :, t - 1]
            velocity = (position[:, :, t] - position[:, :, t - 1]) / float(self.config.dt)
            return torch.where(known[..., None], velocity, torch.zeros_like(velocity)), known
        start = max(0, t + 1 - int(self.config.velocity_window))
        sample_valid = valid[:, :, start : t + 1]
        sample_position = position[:, :, start : t + 1]
        weights = sample_valid.to(position.dtype)
        count = weights.sum(dim=-1)
        times = torch.arange(
            start - t, 1, device=position.device, dtype=position.dtype
        ) * float(self.config.dt)
        mean_time = (weights * times).sum(dim=-1) / count.clamp_min(1)
        centered = times - mean_time[..., None]
        denominator = (weights * centered.square()).sum(dim=-1)
        mean_position = (weights[..., None] * sample_position).sum(dim=2) / count.clamp_min(1)[..., None]
        numerator = (
            weights[..., None] * centered[..., None]
            * (sample_position - mean_position[:, :, None])
        ).sum(dim=2)
        known = (count >= 2) & valid[:, :, t]
        velocity = numerator / denominator.clamp_min(1e-8)[..., None]
        return torch.where(known[..., None], velocity, torch.zeros_like(velocity)), known

    def encode_history(
        self,
        past_position: torch.Tensor,
        past_valid: torch.Tensor,
        agent_mask: torch.Tensor,
    ) -> SceneState:
        batch_size, num_agents, past_frames, _ = past_position.shape
        if past_frames < 1:
            raise ValueError("History must contain at least one temporal slot")
        valid = past_valid.bool() & agent_mask.bool()[..., None]
        # Mask before any arithmetic, including the least-squares fit: NaN in
        # an unobserved position must have no forward or gradient contribution.
        position = torch.where(valid[..., None], past_position, torch.zeros_like(past_position))
        hidden = self.initial_hidden.expand(batch_size, num_agents, -1)
        for t in range(past_frames):
            velocity, known = self._history_velocity(position, valid, t)
            features = self.agent_features(position[:, :, t], velocity, known)
            updated = self.history_cell(
                features.reshape(batch_size * num_agents, -1),
                hidden.reshape(batch_size * num_agents, -1),
            ).reshape(batch_size, num_agents, -1)
            hidden = torch.where(valid[:, :, t, None], updated, hidden)
        return SceneState(
            position=position[:, :, -1],
            velocity=velocity,
            velocity_known=known,
            hidden=hidden,
            step=0,
        )

    def pair_features(
        self, state: SceneState, agent_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return geometry [B,receiver,sender,F], distance² and valid pairs.

        The five extra anticipation channels are normalized closest-approach
        time, closest relative vector (x/y), closest distance, and signed
        radial approach. Time uses a regularized denominator plus a smooth
        approximation of clipping to [0, horizon]. Both velocities must be
        known, otherwise these extra channels are zero.
        """
        mask = agent_mask.bool()
        num_agents = state.position.shape[1]
        position = torch.where(mask[..., None], state.position, torch.zeros_like(state.position))
        known = state.velocity_known.bool() & mask
        velocity = torch.where(known[..., None], state.velocity, torch.zeros_like(state.velocity))
        relative_position = position[:, None] - position[:, :, None]
        relative_velocity = velocity[:, None] - velocity[:, :, None]
        distance_sq = relative_position.square().sum(dim=-1)
        pair_valid = mask[:, :, None] & mask[:, None, :]
        pair_valid = pair_valid & ~torch.eye(
            num_agents, dtype=torch.bool, device=position.device
        )
        bandwidth = float(self.config.bandwidth_m)
        known_float = known.to(position.dtype)
        parts = [
            relative_position / bandwidth,
            relative_velocity / self.velocity_half,
            known_float[:, None, :, None].expand(-1, num_agents, -1, -1),
            known_float[:, :, None, None].expand(-1, -1, num_agents, -1),
        ]
        if self.config.anticipation:
            dot = (relative_position * relative_velocity).sum(dim=-1)
            speed_sq = relative_velocity.square().sum(dim=-1)
            floor = float(self.config.anticipation_speed_floor_mps)
            horizon = float(self.config.anticipation_horizon_s)
            raw_time = -dot / (speed_sq + floor**2)
            # Smooth approximation of clip(t, 0, horizon), with a 0.1 s
            # transition. The regularized time avoids dividing by zero when
            # two agents have equal velocity.
            smoothing = 0.1
            positive = F.softplus(-raw_time / smoothing) * smoothing
            upper_positive = F.softplus((raw_time - horizon) / smoothing) * smoothing
            smooth_time = raw_time + positive - upper_positive
            closest = relative_position + smooth_time[..., None] * relative_velocity
            closest_distance = (closest.square().sum(dim=-1) + 1e-4).sqrt()
            velocity_scale = self.velocity_half.mean().clamp_min(1e-3)
            anticipation = torch.cat(
                (
                    (smooth_time / horizon)[..., None],
                    closest / bandwidth,
                    (closest_distance / bandwidth)[..., None],
                    (dot / (bandwidth * velocity_scale))[..., None],
                ),
                dim=-1,
            )
            pair_known = known[:, :, None] & known[:, None, :]
            anticipation = torch.where(
                pair_known[..., None], anticipation, torch.zeros_like(anticipation)
            )
            parts.append(anticipation)
        return torch.cat(parts, dim=-1), distance_sq, pair_valid

    def social_message(
        self,
        state: SceneState,
        agent_mask: torch.Tensor,
        gate: torch.Tensor | None = None,
        return_pairs: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        batch_size, num_agents, _ = state.position.shape
        if not self.config.use_social:
            return state.position.new_zeros(
                (batch_size, num_agents, int(self.config.message_dim))
            ), None, None
        mask = agent_mask.bool()
        geometry, distance_sq, pair_valid = self.pair_features(state, mask)
        hidden = torch.where(mask[..., None], state.hidden, torch.zeros_like(state.hidden))
        activated = self.pair_output[0](
            self.pair_geometry(geometry)
            + self.pair_sender(hidden)[:, None]
            + self.pair_receiver(hidden)[:, :, None]
        )
        pair_message = self.pair_output[1](activated)
        weight = torch.exp(-0.5 * distance_sq / float(self.config.bandwidth_m)**2)
        weight = weight * pair_valid.to(weight.dtype)
        if self.config.pair_gate:
            weight = weight * torch.sigmoid(self.pair_score(activated)[..., 0])
        if self.config.aggregation == "normalized":
            denominator = 1.0 + weight.sum(dim=-1, keepdim=True)
        else:
            denominator = 1.0
        # Intervention affects only this numerator. The denominator retains
        # original weights, so unrelated incoming edges are unchanged.
        effective = weight if gate is None else weight * gate.to(weight.dtype)
        message = (effective[..., None] * pair_message).sum(dim=2) / denominator
        message = torch.where(mask[..., None], message, torch.zeros_like(message))
        if return_pairs:
            return message, weight, pair_message
        return message, None, None

    def step(
        self,
        state: SceneState,
        agent_mask: torch.Tensor,
        gate: torch.Tensor | None = None,
        return_pairs: bool = False,
    ) -> StepOutput:
        batch_size, num_agents, _ = state.position.shape
        mask = agent_mask.bool()
        position = torch.where(mask[..., None], state.position, torch.zeros_like(state.position))
        velocity = torch.where(
            (state.velocity_known.bool() & mask)[..., None],
            state.velocity,
            torch.zeros_like(state.velocity),
        )
        prior_hidden = torch.where(mask[..., None], state.hidden, torch.zeros_like(state.hidden))
        features = self.agent_features(position, velocity, state.velocity_known.bool() & mask)
        message, weight, pair_message = self.social_message(
            state, mask, gate=gate, return_pairs=return_pairs
        )
        updated = self.step_cell(
            torch.cat((features, message), dim=-1).reshape(batch_size * num_agents, -1),
            prior_hidden.reshape(batch_size * num_agents, -1),
        ).reshape(batch_size, num_agents, -1)
        hidden = torch.where(mask[..., None], updated, prior_hidden)
        correction = self.head(hidden)
        dt = float(self.config.dt)
        if self.config.output_mode == "acceleration_residual":
            limit = self.config.acceleration_limit_mps2
            acceleration = correction if limit is None else float(limit) * torch.tanh(correction / float(limit))
            displacement = velocity * dt + acceleration * dt**2
        elif self.config.output_mode == "velocity_residual":
            displacement = velocity * dt + correction
        else:
            displacement = correction
        displacement = torch.where(mask[..., None], displacement, torch.zeros_like(displacement))
        return StepOutput(
            state=SceneState(
                position=position + displacement,
                velocity=displacement / dt,
                velocity_known=mask.clone(),
                hidden=hidden,
                step=int(state.step) + 1,
            ),
            displacement=displacement,
            message=message,
            pair_weight=weight,
            pair_message=pair_message,
        )


def build_model(
    model_settings: dict[str, Any], normalization: dict[str, Any], dt: float
) -> SocialGRUCodex:
    return SocialGRUCodex(SocialGRUCodexConfig.from_dict(model_settings, dt=dt), normalization)


__all__ = [
    "MODEL_ID", "SocialGRUCodexConfig", "SocialGRUCodex", "SceneState",
    "StepOutput", "RolloutOutput", "edge_gate", "build_model",
]
