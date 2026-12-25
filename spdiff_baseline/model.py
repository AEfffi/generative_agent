"""Causal SPDiff-inspired next-acceleration diffusion for pedestrian scenes.

This is a fresh implementation of the next-state/social/history principle in
Chen et al., AAAI 2024 (https://arxiv.org/abs/2402.06680), not a reproduction
of their known-destination crowd simulator. Changes are deliberate: masked
causal histories, past-only intent, synchronous semi-implicit Euler, and an
additional differentiable free-rollout objective. The scalar graph weights
multiply relative vectors; the coordinate-based history encoder means that
the entire network is not claimed to be rotation equivariant.

Motion is learned: by default the denoiser predicts the whole next acceleration
and receives the past-only mean velocity (``intent``) as an input feature, not
as a hand-set force. ``fixed_traction`` restores the former fixed relaxation
force for ablations. ``use_absolute_position`` gives the network the same
min-max-normalized scene position that Social-GRU and MoFlow see; without it
the network is translation invariant and blind to the corridor geometry.

Opt-in v2 switches (all off by default, which reproduces v1 exactly, so v1
checkpoints load strictly and predict bit-identically): a learned pair gate on
the kernel weights, lateral (90-degree rotated) force vectors with four extra
SO(2) pair invariants, hidden-layer dropout, a configurable initial social
scale, per-axis acceleration scales and a history position scale that is
decoupled from the kernel bandwidth. No rule enters the training objective.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class SPDiffConfig:
    hidden_dim: int = 64
    history_dim: int = 64
    egnn_layers: int = 3
    diffusion_steps: int = 50
    dt: float = 0.4
    acceleration_scale_mps2: float = 2.0
    train_sampling_steps: int = 3
    rollout_weight: float = 0.1
    use_social: bool = True
    beta_start: float = 1e-4
    beta_end: float = 0.05
    beta_schedule: str = "cosine"
    bandwidth_m: float = 1.5
    intent_relaxation_s: float = 1.0
    gradient_checkpointing: bool = True
    # Learned motion by default; the fixed relaxation force is an ablation.
    fixed_traction: bool = False
    use_absolute_position: bool = True
    # Opt-in v2 switches; these defaults are exactly v1. Checkpoints saved before
    # the switches existed therefore load with these values automatically.
    use_pair_gate: bool = False
    use_lateral_force: bool = False
    # v1t: only the two mirror-invariant direction features r . v_i (ahead or
    # behind) and v_i . v_j (same or opposite heading) for the pair messages and
    # gate, without lateral force vectors. use_lateral_force already contains them.
    use_direction_features: bool = False
    dropout: float = 0.0
    social_scale_init: float = 0.05
    # Per-axis target scales [x, y] in m/s^2 (training RMS of each component);
    # off keeps the single scalar acceleration_scale_mps2 of v1.
    per_axis_acceleration_scale: bool = False
    acceleration_scale_xy_mps2: tuple[float, float] | None = None
    # Divisor of the relative history positions; None means bandwidth_m (v1), so
    # widening the kernel does not change the history encoder's inputs.
    position_scale_m: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SceneState:
    past_position: torch.Tensor
    past_valid: torch.Tensor
    agent_mask: torch.Tensor
    position: torch.Tensor
    velocity: torch.Tensor
    acceleration: torch.Tensor
    velocity_known: torch.Tensor
    acceleration_known: torch.Tensor
    intent_velocity: torch.Tensor


def _randn(shape, reference: torch.Tensor, generator=None) -> torch.Tensor:
    # A private CPU generator supports repeatable CPU/CUDA/MPS sampling without
    # changing the ambient random state. Training may also pass a device RNG.
    device = reference.device if generator is None else generator.device
    return torch.randn(shape, device=device, dtype=reference.dtype, generator=generator).to(reference.device)


def _left(vector: torch.Tensor) -> torch.Tensor:
    """Rotate 2D vectors by +90 degrees (counter-clockwise, to the left)."""
    return torch.stack((-vector[..., 1], vector[..., 0]), dim=-1)


class SocialForceLayer(nn.Module):
    """Shared directed pair messages and vector forces, with no self edges.

    With all switches off (v1) the pair features are four rotation-invariant
    scalars and the force lies in the span of r_ij, dv_ij and the noisy
    acceleration difference. ``use_pair_gate`` multiplies each kernel weight by
    a learned sigmoid of the pair message before the ``1 + sum(w)``
    normalization, as in Social-GRU. ``use_lateral_force`` adds the invariants
    r x dv, r . v_i, r . left(v_i) and v_i . v_j, and the rotated vectors
    left(r_ij) and left(dv_ij), so that the force term itself can push sideways
    in a head-on encounter; the first three coefficients keep their v1 meaning.
    ``use_direction_features`` (v1t) adds only r . v_i and v_i . v_j, the two of
    those invariants that keep their value under a mirror image, so the layer
    stays rotation and reflection equivariant as in v1.
    ``axis_scale`` (per-axis target scales relative to their RMS) maps the
    normalized noisy acceleration to physical directions and the summed force
    back to normalized units; ``None`` (v1) leaves the arithmetic unchanged.
    """

    def __init__(self, width: int, *, use_pair_gate: bool = False, use_lateral_force: bool = False,
                 use_direction_features: bool = False, dropout: float = 0.0):
        super().__init__()
        if use_lateral_force and use_direction_features:
            raise ValueError("use_direction_features is already contained in use_lateral_force")
        self.use_pair_gate = bool(use_pair_gate)
        self.use_lateral_force = bool(use_lateral_force)
        self.use_direction_features = bool(use_direction_features)

        def hidden_dropout():
            # Absent at 0, so that v1 state_dict keys and module indices are unchanged.
            return [nn.Dropout(dropout)] if dropout > 0 else []

        geometry = 8 if self.use_lateral_force else 6 if self.use_direction_features else 4
        self.messages = nn.Sequential(nn.Linear(2 * width + geometry, width), nn.SiLU(), *hidden_dropout(),
                                      nn.Linear(width, width), nn.SiLU())
        self.force_coefficients = nn.Linear(width, 5 if self.use_lateral_force else 3)
        self.update = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), *hidden_dropout(),
                                    nn.Linear(width, width))
        if self.use_pair_gate:
            self.gate = nn.Linear(width, 1)

    def forward(self, hidden, position, velocity, noisy, mask, bandwidth, velocity_scale, axis_scale=None):
        count = hidden.shape[1]
        # Axis 1 receives a message from axis 2.
        relative_position = position[:, None] - position[:, :, None]
        relative_velocity = (velocity[:, None] - velocity[:, :, None]) / velocity_scale
        relative_noise = noisy[:, None] - noisy[:, :, None]
        if axis_scale is not None:
            # Per-axis normalized noise -> physical directions, like r and dv.
            relative_noise = relative_noise * axis_scale
        distance2 = relative_position.square().sum(-1, keepdim=True)
        features = [distance2 / bandwidth**2,
                    relative_velocity.square().sum(-1, keepdim=True),
                    (relative_position * relative_velocity).sum(-1, keepdim=True) / bandwidth,
                    relative_noise.square().sum(-1, keepdim=True)]
        if self.use_lateral_force or self.use_direction_features:
            scaled = relative_position / bandwidth
            own = (velocity / velocity_scale)[:, :, None]    # receiver i
            other = (velocity / velocity_scale)[:, None]     # sender j
        if self.use_direction_features:
            features += [(scaled * own).sum(-1, keepdim=True),   # ahead (+) or behind (-)
                         (own * other).sum(-1, keepdim=True)]    # same (+) or opposite (-) heading
        if self.use_lateral_force:
            features += [scaled[..., 0:1] * relative_velocity[..., 1:2] - scaled[..., 1:2] * relative_velocity[..., 0:1],
                         (scaled * own).sum(-1, keepdim=True),          # ahead (+) or behind (-)
                         (scaled * _left(own)).sum(-1, keepdim=True),   # left (+) or right (-)
                         (own * other).sum(-1, keepdim=True)]           # same (+) or opposite (-) heading
        geometry = torch.cat(features, dim=-1)
        receivers = hidden[:, :, None].expand(-1, -1, count, -1)
        senders = hidden[:, None].expand(-1, count, -1, -1)
        message = self.messages(torch.cat((receivers, senders, geometry), dim=-1))
        pairs = mask[:, :, None] & mask[:, None, :]
        pairs = pairs & ~torch.eye(count, dtype=torch.bool, device=mask.device)[None]
        weights = torch.exp(-0.5 * distance2[..., 0] / bandwidth**2) * pairs
        if self.use_pair_gate:
            weights = weights * torch.sigmoid(self.gate(message)[..., 0])
        denominator = 1.0 + weights.sum(-1, keepdim=True)
        aggregated = (message * weights[..., None]).sum(2) / denominator
        coefficients = self.force_coefficients(message).tanh()
        force = (coefficients[..., 0:1] * relative_position / bandwidth
                 + coefficients[..., 1:2] * relative_velocity
                 + coefficients[..., 2:3] * relative_noise)
        if self.use_lateral_force:
            force = force + (coefficients[..., 3:4] * _left(relative_position) / bandwidth
                             + coefficients[..., 4:5] * _left(relative_velocity))
        force = (force * weights[..., None]).sum(2) / denominator
        if axis_scale is not None:
            force = force / axis_scale
        updated = hidden + self.update(torch.cat((hidden, aggregated), dim=-1))
        return torch.where(mask[..., None], updated, 0.0), torch.where(mask[..., None], force, 0.0)


class SPDiff(nn.Module):
    """Each physical step samples one next acceleration for the whole scene.

    ``sample`` is differentiable by default; callers performing evaluation
    should use ``torch.no_grad()``. A sample index is retained throughout the
    physical rollout. Neither future validity nor target masks enter sampling.
    """

    def __init__(self, config: SPDiffConfig, normalization: dict[str, Any]):
        super().__init__()
        if min(config.hidden_dim, config.history_dim, config.egnn_layers, config.diffusion_steps) < 1:
            raise ValueError("Network dimensions and diffusion_steps must be positive")
        if not 1 <= config.train_sampling_steps <= config.diffusion_steps:
            raise ValueError("train_sampling_steps must be in 1..diffusion_steps")
        if min(config.dt, config.acceleration_scale_mps2, config.bandwidth_m, config.intent_relaxation_s) <= 0:
            raise ValueError("Physical scales must be positive")
        if not 0 < config.beta_start <= config.beta_end < 1 or config.rollout_weight < 0:
            raise ValueError("Invalid diffusion schedule or rollout_weight")
        if not 0 <= config.dropout < 1 or not math.isfinite(config.social_scale_init):
            raise ValueError("dropout must be in [0, 1) and social_scale_init finite")
        if config.use_lateral_force and config.use_direction_features:
            raise ValueError("use_direction_features is already contained in use_lateral_force")
        if config.position_scale_m is not None and not config.position_scale_m > 0:
            raise ValueError("position_scale_m must be positive or None")
        per_axis = config.acceleration_scale_xy_mps2
        if config.per_axis_acceleration_scale != (per_axis is not None):
            raise ValueError("per_axis_acceleration_scale and acceleration_scale_xy_mps2 go together")
        if per_axis is not None and (len(per_axis) != 2 or not all(
                math.isfinite(float(value)) and float(value) > 0 for value in per_axis)):
            raise ValueError("acceleration_scale_xy_mps2 must be two positive numbers [x, y]")
        self.config = config
        self.normalization = dict(normalization)
        low = torch.as_tensor(normalization["velocity_min"], dtype=torch.float32)
        high = torch.as_tensor(normalization["velocity_max"], dtype=torch.float32)
        # A scalar training-derived scale avoids changing graph vector directions.
        self.register_buffer("velocity_scale", torch.maximum(low.abs(), high.abs()).max().clamp_min(0.1))
        self.register_buffer("position_scale", torch.tensor(float(
            config.bandwidth_m if config.position_scale_m is None else config.position_scale_m)))
        scale = [float(value) for value in per_axis] if per_axis is not None else [float(config.acceleration_scale_mps2)] * 2
        # Derived from the config and not persistent, so v1 state_dicts still load strictly.
        self.register_buffer("acc_scale", torch.tensor(scale, dtype=torch.float32), persistent=False)
        if config.use_absolute_position:
            # Same min-max-to-[-1, 1] mapping as Social-GRU, from training data only.
            p_low = torch.as_tensor(normalization["position_min"], dtype=torch.float32)
            p_high = torch.as_tensor(normalization["position_max"], dtype=torch.float32)
            self.register_buffer("scene_center", 0.5 * (p_high + p_low))
            self.register_buffer("scene_half", (0.5 * (p_high - p_low)).clamp_min(1e-3))
        if config.beta_schedule == "cosine":
            time = torch.linspace(0, 1, config.diffusion_steps + 1, dtype=torch.float64)
            schedule = torch.cos((time + 0.008) / 1.008 * math.pi / 2).square()
            schedule = schedule / schedule[0]
            beta = (1 - schedule[1:] / schedule[:-1]).clamp(1e-8, 0.999).float()
        elif config.beta_schedule == "linear":
            beta = torch.linspace(config.beta_start, config.beta_end, config.diffusion_steps)
        else:
            raise ValueError("beta_schedule must be cosine or linear")
        alpha = 1 - beta
        cumulative = alpha.cumprod(0)
        previous = torch.cat((torch.ones(1), cumulative[:-1]))
        self.register_buffer("beta", beta)
        self.register_buffer("alpha", alpha)
        self.register_buffer("alpha_bar", cumulative)
        self.register_buffer("posterior_variance", beta * (1 - previous) / (1 - cumulative))
        self.register_buffer("posterior_x0", beta * previous.sqrt() / (1 - cumulative))
        self.register_buffer("posterior_xt", alpha.sqrt() * (1 - previous) / (1 - cumulative))
        self.history_cell = nn.LSTMCell(9, config.history_dim)
        # noisy acceleration, current velocity/acceleration, anchor intent, flags,
        # eight time features, the masked history embedding and optionally the
        # normalized absolute position.
        width = config.history_dim + 18 + (2 if config.use_absolute_position else 0)

        def hidden_dropout():
            # Absent at 0, so that v1 state_dict keys and module indices are unchanged.
            return [nn.Dropout(config.dropout)] if config.dropout > 0 else []

        self.input = nn.Sequential(nn.Linear(width, config.hidden_dim), nn.SiLU(), *hidden_dropout())
        self.social_layers = nn.ModuleList(
            SocialForceLayer(config.hidden_dim, use_pair_gate=config.use_pair_gate,
                             use_lateral_force=config.use_lateral_force,
                             use_direction_features=config.use_direction_features, dropout=config.dropout)
            for _ in range(config.egnn_layers))
        self.output = nn.Sequential(nn.Linear(config.hidden_dim, config.hidden_dim), nn.SiLU(), *hidden_dropout(),
                                    nn.Linear(config.hidden_dim, 2))
        self.social_scale = nn.Parameter(torch.tensor(float(config.social_scale_init)))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def _target_scale(self):
        """Divisor of the diffusion target: the v1 scalar, or the per-axis [2] buffer."""
        if self.config.acceleration_scale_xy_mps2 is None:
            return self.config.acceleration_scale_mps2  # v1: unchanged scalar arithmetic
        return self.acc_scale

    def _axis_scale(self):
        """Per-axis target scales relative to their RMS; None for a single scalar scale."""
        if self.config.acceleration_scale_xy_mps2 is None:
            return None
        return self.acc_scale / self.acc_scale.square().mean().sqrt()

    def _check_past(self, past_position, past_valid, agent_mask):
        if past_position.ndim != 4 or past_position.shape[-1] != 2:
            raise ValueError("past_position must be [B,A,P,2]")
        if past_position.shape[2] < 1 or past_position.shape[1] < 1:
            raise ValueError("At least one past timestep and one padded agent slot are required")
        if past_valid.shape != past_position.shape[:-1] or agent_mask.shape != past_position.shape[:2]:
            raise ValueError("Past validity / agent mask shape mismatch")
        mask = agent_mask.bool()
        valid = past_valid.bool() & mask[..., None]
        if bool((mask & ~valid[..., -1]).any()):
            raise ValueError("Every context agent needs a valid anchor")
        clean = torch.where(valid[..., None], past_position, 0.0)
        if not bool(torch.isfinite(clean).all()):
            raise ValueError("Valid observations must be finite")
        return clean, valid, mask

    def _kinematics(self, positions, valid):
        velocity = torch.zeros_like(positions)
        known_v = torch.zeros_like(valid)
        acceleration = torch.zeros_like(positions)
        known_a = torch.zeros_like(valid)
        if positions.shape[2] > 1:
            known_v = torch.cat((known_v[..., :1], valid[..., 1:] & valid[..., :-1]), dim=2)
            delta = (positions[..., 1:, :] - positions[..., :-1, :]) / self.config.dt
            velocity = torch.cat((velocity[..., :1, :], torch.where(known_v[..., 1:, None], delta, 0.0)), dim=2)
        if positions.shape[2] > 2:
            known_a = torch.cat((known_a[..., :1], known_v[..., 1:] & known_v[..., :-1]), dim=2)
            delta = (velocity[..., 1:, :] - velocity[..., :-1, :]) / self.config.dt
            acceleration = torch.cat((acceleration[..., :1, :], torch.where(known_a[..., 1:, None], delta, 0.0)), dim=2)
        return velocity, acceleration, known_v, known_a

    def encode_history(self, past_position, past_valid, agent_mask) -> SceneState:
        positions, valid, mask = self._check_past(past_position, past_valid, agent_mask)
        velocity, acceleration, known_v, known_a = self._kinematics(positions, valid)
        count = known_v.sum(2).clamp_min(1)[..., None]
        intent = velocity.sum(2) / count
        return SceneState(positions, valid, mask, positions[:, :, -1], velocity[:, :, -1],
                          acceleration[:, :, -1], known_v[:, :, -1], known_a[:, :, -1], intent)

    def history_embedding(self, state: SceneState):
        positions, valid = state.past_position, state.past_valid
        velocity, acceleration, known_v, known_a = self._kinematics(positions, valid)
        relative = (positions - state.position[:, :, None]) / self.position_scale
        features = torch.cat((relative, velocity / self.velocity_scale,
                              acceleration / self._target_scale(),
                              known_v[..., None], known_a[..., None], valid[..., None]), dim=-1)
        batch, agents, frames, _ = features.shape
        hidden = features.new_zeros((batch * agents, self.config.history_dim))
        memory = hidden.clone()
        for t in range(frames):
            new_hidden, new_memory = self.history_cell(features[:, :, t].reshape(batch * agents, -1), (hidden, memory))
            active = valid[:, :, t].reshape(batch * agents, 1)
            hidden = torch.where(active, new_hidden, hidden)
            memory = torch.where(active, new_memory, memory)
        return hidden.reshape(batch, agents, -1)

    def denoise(self, noisy: torch.Tensor, timestep: torch.Tensor, state: SceneState, history=None):
        """Predict clean acceleration, normalized by the target scale (scalar or per axis)."""
        if history is None:
            history = self.history_embedding(state)
        if timestep.ndim == 0:
            timestep = timestep.expand(noisy.shape[0])
        phase = timestep.to(noisy.dtype) / max(self.config.diffusion_steps - 1, 1)
        frequencies = noisy.new_tensor([1.0, 2.0, 4.0, 8.0]) * math.pi
        angles = phase[:, None] * frequencies
        time = torch.cat((angles.sin(), angles.cos()), dim=-1)[:, None].expand(-1, noisy.shape[1], -1)
        noisy = torch.where(state.agent_mask[..., None], noisy, 0.0)
        parts = [history, noisy, state.velocity / self.velocity_scale,
                 state.acceleration / self._target_scale(),
                 state.intent_velocity / self.velocity_scale,
                 state.velocity_known[..., None], state.acceleration_known[..., None], time]
        if self.config.use_absolute_position:
            parts.append((state.position - self.scene_center) / self.scene_half)
        hidden = self.input(torch.cat(parts, dim=-1))
        force = torch.zeros_like(noisy)
        if self.config.use_social:
            axis_scale = self._axis_scale()
            for layer in self.social_layers:
                hidden, correction = layer(hidden, state.position, state.velocity, noisy,
                                           state.agent_mask, self.config.bandwidth_m, self.velocity_scale,
                                           axis_scale=axis_scale)
                force = force + correction / len(self.social_layers)
        prediction = self.output(hidden) + self.social_scale * force
        if self.config.fixed_traction:
            traction = (state.intent_velocity - state.velocity) / self.config.intent_relaxation_s
            prediction = prediction + traction / self._target_scale()
        return torch.where(state.agent_mask[..., None], prediction, 0.0)

    def advance(self, state: SceneState, acceleration: torch.Tensor) -> SceneState:
        """Synchronous semi-implicit Euler using the newly sampled acceleration."""
        mask = state.agent_mask
        acceleration = torch.where(mask[..., None], acceleration, 0.0)
        velocity = torch.where(mask[..., None], state.velocity + acceleration * self.config.dt, 0.0)
        position = torch.where(mask[..., None], state.position + velocity * self.config.dt, 0.0)
        positions = torch.cat((state.past_position[:, :, 1:], position[:, :, None]), dim=2)
        valid = torch.cat((state.past_valid[:, :, 1:], mask[..., None]), dim=2)
        return SceneState(positions, valid, mask, position, velocity, acceleration,
                          mask, state.velocity_known & mask, state.intent_velocity)

    def acceleration_target(self, state: SceneState, next_position: torch.Tensor) -> torch.Tensor:
        """Exact inverse of advance's position update; no delayed target shift."""
        return (next_position - state.position - state.velocity * self.config.dt) / self.config.dt**2

    @torch.no_grad()
    def teacher_accelerations(self, past_position, past_valid, agent_mask, future_position, future_valid):
        """Valid teacher-forced next accelerations [N,2] in m/s^2.

        Same prefix rule as ``training_loss``; used only to estimate the target
        scale from training data, never inside the model.
        """
        positions, valid, mask = self._check_past(past_position, past_valid, agent_mask)
        observed = future_valid.bool() & mask[..., None]
        clean = torch.where(observed[..., None], future_position, 0.0)
        state = self.encode_history(positions, valid, mask)
        active, collected = mask.clone(), []
        for h in range(future_position.shape[2]):
            usable = active & observed[:, :, h]
            next_position = torch.where(usable[..., None], clean[:, :, h], state.position)
            target = torch.where(usable[..., None], self.acceleration_target(state, next_position), 0.0)
            collected.append(target[usable])
            active = usable
            state = self.advance(state, target)
        return torch.cat(collected)

    def _predict_clean(self, noisy, timestep, state, history=None):
        if history is None:
            history = self.history_embedding(state)
        if self.config.gradient_checkpointing and torch.is_grad_enabled():
            # Non-reentrant checkpointing also handles parameters when an input
            # noise tensor does not require gradients. Capture this immutable
            # physical state in a fresh closure for every invocation. Recompute
            # large O(A² * hidden_dim) pair activations during backward rather
            # than retaining them across every diffusion and physical step.
            def predict(x, t, h):
                return self.denoise(x, t, state, h)

            return checkpoint(predict, noisy, timestep, history, use_reentrant=False)
        return self.denoise(noisy, timestep, state, history)

    def _schedule(self, sampling_steps, sampler):
        steps = self.config.diffusion_steps if sampling_steps is None else int(sampling_steps)
        if not 1 <= steps <= self.config.diffusion_steps:
            raise ValueError("sampling_steps must be in 1..diffusion_steps")
        if sampler not in {"ddim", "ddpm"}:
            raise ValueError("sampler must be ddim or ddpm")
        if sampler == "ddpm" and steps != self.config.diffusion_steps:
            raise ValueError("DDPM requires the full trained diffusion schedule")
        return torch.linspace(self.config.diffusion_steps - 1, 0, steps).round().long().tolist()

    def _sample_step(self, state, *, sampling_steps, sampler, generator, initial_noise=None):
        schedule = self._schedule(sampling_steps, sampler)
        reference = state.position
        noisy = _randn(reference.shape, reference, generator) if initial_noise is None else initial_noise
        noisy = torch.where(state.agent_mask[..., None], noisy, 0.0)
        history = self.history_embedding(state)
        for index, timestep in enumerate(schedule):
            t = torch.full((reference.shape[0],), timestep, dtype=torch.long, device=reference.device)
            x0 = self._predict_clean(noisy, t, state, history)
            if index == len(schedule) - 1:
                noisy = x0
            elif sampler == "ddpm":
                mean = self.posterior_x0[timestep] * x0 + self.posterior_xt[timestep] * noisy
                noisy = mean + self.posterior_variance[timestep].sqrt() * _randn(noisy.shape, noisy, generator)
            else:
                alpha = self.alpha_bar[timestep]
                previous = self.alpha_bar[schedule[index + 1]]
                epsilon = (noisy - alpha.sqrt() * x0) / (1 - alpha).sqrt()
                noisy = previous.sqrt() * x0 + (1 - previous).sqrt() * epsilon
            noisy = torch.where(state.agent_mask[..., None], noisy, 0.0)
        return noisy * self._target_scale()

    def sample(self, past_position, past_valid, agent_mask, *, horizon: int,
               num_samples: int = 20, seed: int = 42, sampling_steps: int | None = None,
               sampler: str = "ddim", initial_noise: torch.Tensor | None = None):
        """Return [B,K,A,H,2], preserving the start-anchor persons and sample IDs.

        ``initial_noise`` has shape [B,K,H,A,2]. With DDIM, this completely
        determines sampling; permuting agents in inputs and noise permutes the
        result. DDPM additionally uses private generator draws in each chain.
        """
        if horizon < 1 or num_samples < 1:
            raise ValueError("horizon and num_samples must be positive")
        self._schedule(sampling_steps, sampler)
        positions, valid, mask = self._check_past(past_position, past_valid, agent_mask)
        batch, agents, frames, _ = positions.shape
        if initial_noise is not None:
            if initial_noise.shape != (batch, num_samples, horizon, agents, 2):
                raise ValueError("initial_noise must be [B,K,H,A,2]")
            initial_noise = initial_noise.to(device=positions.device, dtype=positions.dtype)
        generator = torch.Generator(device="cpu").manual_seed(int(seed))

        def repeat(tensor):
            return tensor[:, None].expand(-1, num_samples, *tensor.shape[1:]).reshape(batch * num_samples, *tensor.shape[1:])

        state = self.encode_history(repeat(positions), repeat(valid), repeat(mask))
        predictions = []
        for h in range(int(horizon)):
            noise = None if initial_noise is None else initial_noise[:, :, h].reshape(batch * num_samples, agents, 2)
            acceleration = self._sample_step(state, sampling_steps=sampling_steps, sampler=sampler,
                                             generator=generator, initial_noise=noise)
            state = self.advance(state, acceleration)
            predictions.append(state.position)
        output = torch.stack(predictions, dim=2).reshape(batch, num_samples, agents, horizon, 2)
        return output

    def training_loss(self, past_position, past_valid, agent_mask, future_position,
                      future_valid, *, horizon: int | None = None, generator=None):
        """One-step x0 denoising + genuinely free multistep position supervision.

        The denoising branch uses observed GT prefixes as teacher context and
        never conditions step h on GT at h or later. The free branch receives
        only the original past and its own sampled states. Censored targets
        cannot change either the denoising inputs/targets or the loss.
        """
        positions, valid, mask = self._check_past(past_position, past_valid, agent_mask)
        if future_position.ndim != 4 or future_position.shape[:2] != positions.shape[:2] or future_position.shape[-1] != 2:
            raise ValueError("future_position must be [B,A,H,2]")
        if future_valid.shape != future_position.shape[:-1]:
            raise ValueError("future_valid shape mismatch")
        steps = future_position.shape[2] if horizon is None else int(horizon)
        if not 1 <= steps <= future_position.shape[2]:
            raise ValueError("Invalid training horizon")
        observed = future_valid[:, :, :steps].bool() & mask[..., None]
        clean_future = torch.where(observed[..., None], future_position[:, :, :steps], 0.0)
        if not bool(torch.isfinite(clean_future).all()):
            raise ValueError("Valid future targets must be finite")
        count = observed.sum()
        # A differentiable zero avoids touching invalid values and also allows
        # optimizers to skip targetless batches cleanly.
        zero = self.output[-1].weight.sum() * 0.0
        if not bool(count):
            return {"loss": zero, "denoise_loss": zero, "rollout_loss": zero, "num_valid": count}
        state = self.encode_history(positions, valid, mask)
        denoise_sum = zero
        active_prefix = mask.clone()
        supervised_count = count.new_zeros(())
        for h in range(steps):
            usable = active_prefix & observed[:, :, h]
            # The inactive targets are replaced before arithmetic and noising.
            next_position = torch.where(usable[..., None], clean_future[:, :, h], state.position)
            target = self.acceleration_target(state, next_position) / self._target_scale()
            target = torch.where(usable[..., None], target, 0.0)
            batch = positions.shape[0]
            random_device = positions.device if generator is None else generator.device
            timesteps = torch.randint(self.config.diffusion_steps, (batch,), device=random_device, generator=generator).to(positions.device)
            alpha = self.alpha_bar[timesteps][:, None, None]
            noisy = alpha.sqrt() * target + (1 - alpha).sqrt() * _randn(target.shape, target, generator)
            prediction = self._predict_clean(noisy, timesteps, state)
            squared = torch.where(usable[..., None], prediction - target, 0.0).square().sum(-1)
            denoise_sum = denoise_sum + squared.sum()
            supervised_count = supervised_count + usable.sum()
            active_prefix = usable
            # Censored agents remain present with a causal CV continuation. No
            # recorded entrant, future survival bit or filled GT tail enters.
            teacher_acceleration = torch.where(usable[..., None], target * self._target_scale(), 0.0)
            state = self.advance(state, teacher_acceleration)
        denoise_loss = denoise_sum / supervised_count.clamp_min(1)
        rollout_loss = zero
        if self.config.rollout_weight:
            # Draw one private seed from the caller's training stream, then use
            # sample's private generator. Resume restores that training stream.
            random_device = positions.device if generator is None else generator.device
            rollout_seed = int(torch.randint(2**31 - 1, (), device=random_device, generator=generator).item())
            predicted = self.sample(positions, valid, mask, horizon=steps, num_samples=1,
                                    seed=rollout_seed, sampler="ddim", sampling_steps=self.config.train_sampling_steps)[:, 0]
            difference = torch.where(observed[..., None], predicted - clean_future, 0.0)
            rollout_loss = difference.square().sum() / count.clamp_min(1)
        loss = denoise_loss + self.config.rollout_weight * rollout_loss
        return {"loss": loss, "denoise_loss": denoise_loss, "rollout_loss": rollout_loss, "num_valid": count}
