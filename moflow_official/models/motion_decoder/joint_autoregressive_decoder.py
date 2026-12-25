"""Joint, step-wise decoder for physically coherent multi-agent futures.

The outer generative models still choose one global scene mode.  This decoder
keeps that mode fixed and executes it over physical future steps.  At every
step all agents first read the same previous scene snapshot, exchange a social
message, and are then updated synchronously.

MoFlow v2 (Teacher D2, 26.11.2026) adds opt-in switches whose defaults are the
exact v1 behaviour, so every earlier checkpoint keeps its module tree, state
dict and arithmetic:

``USE_SCENE_CENTER: false``      state input is (normalized absolute position,
                                 relative position, velocity) instead of the
                                 position relative to the mean of all agents.
``USE_SCENE_HIDDEN: false``      both acceleration heads read the agent's own
                                 hidden state instead of the scene mean.
``LOCAL_PAIR_ATTENTION: true``   multi-head social attention with receiver-frame
                                 pair features through a small MLP, pair values
                                 and a "nobody" slot instead of a forced
                                 self-pair (an isolated agent attends to nobody).
``SOCIAL_CHECKPOINT: true``      recompute the pairwise social step in the
                                 backward pass during training (memory).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as activation_checkpoint

from utils.normalization import normalize_min_max

from .mtr_decoder import MTRDecoder, _as_prediction_mask

# Pair features of LOCAL_PAIR_ATTENTION, see ``_pair_features``: offset and
# relative velocity in the receiver's walking frame (4), the same in the world
# frame (4), distance, closing speed, time to closest approach, closest
# distance.  Indices 8-11 carry the v1 attention prior.
PAIR_FEATURES = 12


class _ConfigView(dict):
    """Small attribute/dict view independent of EasyDict implementation."""

    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


class JointAutoregressiveDecoder(nn.Module):
    """Execute a fixed joint mode with recurrent social interaction.

    Inputs and recurrent state are metric.  Only the returned relative
    trajectory is converted to the normalization expected by FlowMatcher and
    IMLE.  ``attention`` in the optional trace is indexed as
    ``[batch, mode, step, receiver, sender]``.
    """

    is_autoregressive = True

    def __init__(
        self,
        config,
        use_pre_norm,
        use_adaln=True,
        *,
        future_frames,
        target_dt,
        data_norm="original",
        fut_traj_min=None,
        fut_traj_max=None,
        past_traj_min=None,
        past_traj_max=None,
    ):
        super().__init__()
        self.dim = int(config.D_MODEL)
        self.future_frames = int(future_frames)
        self.target_dt = float(target_dt)
        self.data_norm = str(data_norm or "original")
        self.max_acceleration = float(
            config.get("MAX_ACCELERATION_MPS2", 4.0)
        )
        self.social_radius = float(config.get("SOCIAL_RADIUS_M", 4.0))
        # These switches are deliberately opt-in at config level.  Checkpoints
        # produced before the hierarchical decoder existed do not contain the
        # additional parameters and therefore continue to load unchanged.
        self.hierarchical_local_residual = bool(
            config.get("HIERARCHICAL_LOCAL_RESIDUAL", False)
        )
        self.use_ttc_pair_features = bool(
            config.get("TTC_PAIR_FEATURES", False)
        )
        self.local_residual_max_acceleration = float(
            config.get("LOCAL_RESIDUAL_MAX_MPS2", 2.0)
        )
        self.ttc_horizon = float(
            config.get(
                "TTC_HORIZON_S", self.future_frames * self.target_dt
            )
        )
        self.capture_interactions = False
        self.last_interaction_trace = None
        # Analysis-only hook, never set during training or evaluation: a
        # callable ``(step, relative_position, velocity, anchors) ->
        # (relative_position, velocity)`` that may replace the recurrent state
        # at the start of every rollout step after the first.  The gradient
        # window analysis uses it to make each predicted point a separate
        # input (model_comparison/gradient_window.py).
        self.rollout_state_hook = None
        # MoFlow v2 switches (module docstring); defaults are the v1 decoder.
        self.use_scene_center = bool(config.get("USE_SCENE_CENTER", True))
        self.use_scene_hidden = bool(config.get("USE_SCENE_HIDDEN", True))
        self.local_pair_attention = bool(
            config.get("LOCAL_PAIR_ATTENTION", False)
        )
        self.num_social_heads = int(
            config.get(
                "NUM_SOCIAL_HEADS", 4 if self.local_pair_attention else 1
            )
        )
        self.pair_mlp_dim = int(config.get("PAIR_MLP_DIM", 16))
        self.pair_value_dim = int(config.get("PAIR_VALUE_DIM", 16))
        self.social_checkpoint = bool(config.get("SOCIAL_CHECKPOINT", False))
        # von Hand gesetzt: below this speed the walking direction of a
        # receiver is dominated by tracking jitter (about 0.05 m/s at 0.4 s);
        # its pair frame then blends smoothly into the world frame.
        self.ego_min_speed = float(config.get("EGO_MIN_SPEED_MPS", 0.2))
        self.pair_feature_radius = max(self.social_radius, 1.0)

        if self.future_frames <= 0:
            raise ValueError("future_frames must be positive")
        if not math.isfinite(self.target_dt) or self.target_dt <= 0:
            raise ValueError("target_dt must be a positive finite value")
        if self.max_acceleration <= 0:
            raise ValueError("MAX_ACCELERATION_MPS2 must be positive")
        if self.local_residual_max_acceleration <= 0:
            raise ValueError("LOCAL_RESIDUAL_MAX_MPS2 must be positive")
        if self.ttc_horizon <= 0:
            raise ValueError("TTC_HORIZON_S must be positive")
        if self.data_norm not in {"min_max", "original"}:
            raise ValueError(
                "JointAutoregressiveDecoder supports data_norm 'min_max' "
                f"or 'original', got {self.data_norm!r}"
            )
        if self.data_norm == "min_max" and (
            fut_traj_min is None or fut_traj_max is None
        ):
            raise ValueError(
                "fut_traj_min and fut_traj_max are required for min_max "
                "autoregressive output"
            )
        if not self.local_pair_attention and self.num_social_heads != 1:
            raise ValueError("NUM_SOCIAL_HEADS > 1 requires LOCAL_PAIR_ATTENTION")
        if self.local_pair_attention:
            if self.num_social_heads <= 0 or self.dim % self.num_social_heads:
                raise ValueError(
                    "NUM_SOCIAL_HEADS must be positive and divide D_MODEL"
                )
            if (
                self.pair_mlp_dim <= 0
                or self.pair_value_dim <= 0
                or self.pair_value_dim % self.num_social_heads
            ):
                raise ValueError(
                    "PAIR_MLP_DIM and PAIR_VALUE_DIM must be positive; "
                    "PAIR_VALUE_DIM must be divisible by NUM_SOCIAL_HEADS"
                )
            if not math.isfinite(self.ego_min_speed) or self.ego_min_speed <= 0:
                raise ValueError("EGO_MIN_SPEED_MPS must be positive")
        if not self.use_scene_center:
            # Absolute corridor coordinates, scaled by the train statistics of
            # the past absolute positions (first two context channels).
            if past_traj_min is None or past_traj_max is None:
                raise ValueError(
                    "USE_SCENE_CENTER: false needs past_traj_min/max from the "
                    "training split (build the train dataset before the model)"
                )
            position_min = torch.as_tensor(
                past_traj_min, dtype=torch.float32
            ).detach().cpu().reshape(-1)
            position_max = torch.as_tensor(
                past_traj_max, dtype=torch.float32
            ).detach().cpu().reshape(-1)
            if position_min.numel() < 2 or position_max.numel() < 2:
                raise ValueError("past_traj_min/max must start with x and y")
            position_min, position_max = position_min[:2], position_max[:2]
            if not (
                torch.isfinite(position_min).all()
                and torch.isfinite(position_max).all()
                and (position_max > position_min).all()
            ):
                raise ValueError("past_traj_min/max must be finite with max > min")
            self.register_buffer(
                "position_min", position_min.clone(), persistent=False
            )
            self.register_buffer(
                "position_max", position_max.clone(), persistent=False
            )

        minimum = (
            torch.zeros(2, dtype=torch.float32)
            if fut_traj_min is None
            else torch.as_tensor(fut_traj_min, dtype=torch.float32)
        )
        maximum = (
            torch.ones(2, dtype=torch.float32)
            if fut_traj_max is None
            else torch.as_tensor(fut_traj_max, dtype=torch.float32)
        )
        if minimum.numel() != 2 or maximum.numel() != 2:
            raise ValueError("future trajectory statistics must contain x and y")
        self.register_buffer(
            "fut_traj_min", minimum.reshape(2), persistent=False
        )
        self.register_buffer(
            "fut_traj_max", maximum.reshape(2), persistent=False
        )

        # Planning is deliberately done once.  Repeating the full K-to-K and
        # A-to-A MTR stack at every physical step would make Student training
        # (B x M x K) unnecessarily expensive and would blur the fixed-mode
        # interpretation.
        plan_config = _ConfigView(dict(config))
        plan_config.NUM_DECODER_BLOCKS = int(
            config.get("NUM_PLAN_BLOCKS", 1)
        )
        self.plan_encoder = MTRDecoder(
            config=plan_config,
            use_pre_norm=use_pre_norm,
            use_adaln=use_adaln,
        )

        self.step_embedding = nn.Embedding(self.future_frames, self.dim)
        self.state_encoder = nn.Sequential(
            nn.Linear(4 if self.use_scene_center else 6, self.dim),
            nn.LayerNorm(self.dim),
            nn.SiLU(),
            nn.Linear(self.dim, self.dim),
        )

        # One-head social attention keeps the recurrent B*M*K*A^2 graph
        # tractable.  The pair bias makes relative position, relative velocity,
        # and distance explicit instead of asking token attention to infer all
        # geometry from absolute coordinates.
        self.social_query = nn.Linear(self.dim, self.dim, bias=False)
        self.social_key = nn.Linear(self.dim, self.dim, bias=False)
        self.social_value = nn.Linear(self.dim, self.dim, bias=False)
        if self.local_pair_attention:
            heads = self.num_social_heads
            radius = self.pair_feature_radius
            # A small MLP reads the pair features once per pair and step; it
            # feeds one attention bias per head and a narrow pair value that is
            # projected to D only after the sum over senders.
            self.pair_mlp = nn.Sequential(
                nn.Linear(PAIR_FEATURES, self.pair_mlp_dim),
                nn.SiLU(),
            )
            self.pair_bias_head = nn.Linear(self.pair_mlp_dim, heads)
            nn.init.zeros_(self.pair_bias_head.weight)
            nn.init.zeros_(self.pair_bias_head.bias)
            # Same start as v1: nearer agents and approaching agents receive
            # more attention (-1 per metre distance; closing speed 0.5, time to
            # closest approach -0.25, closest distance -0.5 per metre).
            self.pair_linear_bias = nn.Linear(PAIR_FEATURES, heads, bias=False)
            nn.init.zeros_(self.pair_linear_bias.weight)
            with torch.no_grad():
                self.pair_linear_bias.weight[:, 8] = -1.0 * radius
                self.pair_linear_bias.weight[:, 9] = 0.5
                self.pair_linear_bias.weight[:, 10] = -0.25
                self.pair_linear_bias.weight[:, 11] = -0.5 * radius
            # Logit of the "nobody" slot per head (softmax over 1 + senders).
            self.null_logit = nn.Parameter(torch.zeros(heads))
            self.pair_value_head = nn.Linear(
                self.pair_mlp_dim, self.pair_value_dim
            )
            self.pair_value_out = nn.Linear(
                self.pair_value_dim, self.dim, bias=False
            )
            nn.init.xavier_uniform_(self.pair_value_out.weight, gain=0.1)
        else:
            self.pair_bias = nn.Linear(5, 1)
            nn.init.zeros_(self.pair_bias.weight)
            nn.init.zeros_(self.pair_bias.bias)
            # Before learning, nearby agents receive more attention than
            # distant agents.  A single linear pair bias also avoids
            # materialising a large hidden MLP activation for every B*M*K*A^2
            # pair at every step.
            with torch.no_grad():
                self.pair_bias.weight[0, 4] = -1.0
            if self.use_ttc_pair_features:
                # closing speed, normalized time to closest approach, and
                # closest distance.  Keeping this in a separate layer preserves
                # the state dict of the legacy decoder exactly.
                self.ttc_pair_bias = nn.Linear(3, 1)
                nn.init.zeros_(self.ttc_pair_bias.weight)
                nn.init.zeros_(self.ttc_pair_bias.bias)
                with torch.no_grad():
                    self.ttc_pair_bias.weight[0, 0] = 0.5
                    self.ttc_pair_bias.weight[0, 1] = -0.25
                    self.ttc_pair_bias.weight[0, 2] = -0.5
        self.social_output = nn.Sequential(
            nn.Linear(self.dim, self.dim),
            nn.LayerNorm(self.dim),
        )

        self.rollout_cell = nn.GRUCell(4 * self.dim, self.dim)
        if self.hierarchical_local_residual:
            # The first path is conditioned on the fixed global scene mode and
            # a masked scene summary.  The second path can correct individual
            # agents from their local state and current social message at each
            # physical step.  Thus K remains a coherent scene mode while a
            # crowded scene no longer has to sacrifice one target merely to
            # improve the average of all agents.
            self.global_acceleration_head = nn.Sequential(
                nn.Linear(2 * self.dim, self.dim),
                nn.SiLU(),
                nn.Linear(self.dim, 2),
            )
            self.local_residual_head = nn.Sequential(
                nn.Linear(3 * self.dim, self.dim),
                nn.SiLU(),
                nn.Linear(self.dim, 2),
            )
            output_layers = (
                self.global_acceleration_head[-1],
                self.local_residual_head[-1],
            )
        else:
            self.acceleration_head = nn.Sequential(
                nn.Linear(self.dim, self.dim),
                nn.SiLU(),
                nn.Linear(self.dim, 2),
            )
            output_layers = (self.acceleration_head[-1],)

        # A fresh model starts as an exact constant-velocity extrapolator.
        # Training then learns bounded corrections without an arbitrary jump
        # between the observation star and the first future point.
        for output_layer in output_layers:
            nn.init.zeros_(output_layer.weight)
            nn.init.zeros_(output_layer.bias)

    def _social_message(
        self,
        token,
        absolute_position,
        velocity,
        prediction_mask,
        social_edge_mask,
    ):
        """Return social message and receiver-by-sender attention weights."""
        if self.local_pair_attention:
            return self._local_pair_message(
                token,
                absolute_position,
                velocity,
                prediction_mask,
                social_edge_mask,
            )
        query = self.social_query(token)
        key = self.social_key(token)
        value = self.social_value(token)
        logits = torch.einsum("nkid,nkjd->nkij", query, key)
        logits = logits / math.sqrt(self.dim)

        relative_position = (
            absolute_position[:, :, None]
            - absolute_position[:, :, :, None]
        )
        relative_velocity = (
            velocity[:, :, None] - velocity[:, :, :, None]
        )
        distance = (
            relative_position.square().sum(dim=-1, keepdim=True) + 1e-12
        ).sqrt()
        pair_weight = self.pair_bias.weight[0]
        geometric_bias = (
            (relative_position * pair_weight[:2]).sum(dim=-1)
            + (relative_velocity * pair_weight[2:4]).sum(dim=-1)
            + distance.squeeze(-1) * pair_weight[4]
            + self.pair_bias.bias[0]
        )
        relative_speed_sq = relative_velocity.square().sum(
            dim=-1, keepdim=True
        ).clamp_min(1e-6)
        time_to_closest = -(
            relative_position * relative_velocity
        ).sum(dim=-1, keepdim=True) / relative_speed_sq
        time_to_closest = time_to_closest.clamp(0.0, self.ttc_horizon)
        closest_offset = (
            relative_position + time_to_closest * relative_velocity
        )
        closest_distance = (
            closest_offset.square().sum(dim=-1, keepdim=True) + 1e-12
        ).sqrt()
        closing_speed = -(
            relative_position * relative_velocity
        ).sum(dim=-1, keepdim=True) / distance.clamp_min(1e-6)
        if self.use_ttc_pair_features:
            ttc_features = torch.cat(
                (
                    closing_speed,
                    time_to_closest / self.ttc_horizon,
                    closest_distance,
                ),
                dim=-1,
            )
            geometric_bias = geometric_bias + self.ttc_pair_bias(
                ttc_features
            ).squeeze(-1)
        logits = logits + geometric_bias

        num_agents = token.shape[2]
        receiver_valid = prediction_mask[:, None, :, None]
        sender_valid = prediction_mask[:, None, None, :]
        pair_valid = (
            receiver_valid
            & sender_valid
            & social_edge_mask[:, None]
        )
        if self.social_radius > 0:
            self_pair = torch.eye(
                num_agents, dtype=torch.bool, device=token.device
            )[None, None]
            pair_valid = pair_valid & (
                distance.squeeze(-1) <= self.social_radius
            )
            pair_valid = pair_valid | (
                receiver_valid & sender_valid & self_pair
            )

        # Softmax over an entirely masked receiver would produce NaNs.  The
        # post-softmax masking and renormalization gives that receiver exactly
        # zero weight while preserving normal attention elsewhere.
        logits = logits.masked_fill(~pair_valid, -torch.finfo(logits.dtype).max)
        weights = torch.softmax(logits, dim=-1)
        weights = torch.where(pair_valid, weights, torch.zeros_like(weights))
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        message = torch.einsum("nkij,nkjd->nkid", weights, value)
        message = self.social_output(message)
        message = message.masked_fill(~prediction_mask[:, None, :, None], 0)
        pair_diagnostics = {
            "closing_speed": closing_speed.squeeze(-1),
            "time_to_closest": time_to_closest.squeeze(-1),
            "closest_distance": closest_distance.squeeze(-1),
        }
        return message, weights, pair_diagnostics

    def _pair_features(self, absolute_position, velocity):
        """Pair features of LOCAL_PAIR_ATTENTION, receiver ``i`` on axis 2.

        The offset ``p_j - p_i`` and the relative velocity ``v_j - v_i`` appear
        twice: in the walking frame of receiver ``i`` (forward, left) with
        weight ``alpha_i`` and in the world frame with weight ``1 - alpha_i``.
        ``alpha_i`` rises smoothly from 0 for a standing receiver to 1 at
        ``EGO_MIN_SPEED_MPS``, so the jittering direction of a standing person
        never decides its frame.  Two weighted views instead of one blended
        frame keep the features informative at every speed: a blended frame
        vanishes for a slow receiver walking in -x at ``alpha = 0.5``.
        Distance, closing speed, time to closest approach and closest distance
        do not depend on the frame.
        """
        relative_position = (
            absolute_position[:, :, None]
            - absolute_position[:, :, :, None]
        )
        relative_velocity = (
            velocity[:, :, None] - velocity[:, :, :, None]
        )
        distance = (
            relative_position.square().sum(dim=-1, keepdim=True) + 1e-12
        ).sqrt()
        approach = -(relative_position * relative_velocity).sum(
            dim=-1, keepdim=True
        )
        time_to_closest = (
            approach
            / relative_velocity.square().sum(dim=-1, keepdim=True).clamp_min(
                1e-6
            )
        ).clamp(0.0, self.ttc_horizon)
        closest_offset = (
            relative_position + time_to_closest * relative_velocity
        )
        closest_distance = (
            closest_offset.square().sum(dim=-1, keepdim=True) + 1e-12
        ).sqrt()
        closing_speed = approach / distance.clamp_min(1e-6)

        speed = (velocity.square().sum(dim=-1, keepdim=True) + 1e-12).sqrt()
        forward = (velocity / speed)[:, :, :, None]
        left = torch.stack((-forward[..., 1], forward[..., 0]), dim=-1)
        ratio = (speed / self.ego_min_speed).clamp(0.0, 1.0)
        ego_weight = (ratio * ratio * (3.0 - 2.0 * ratio))[:, :, :, None]
        world_weight = 1.0 - ego_weight

        def receiver_frame(vector):
            return torch.stack(
                (
                    (vector * forward).sum(dim=-1),
                    (vector * left).sum(dim=-1),
                ),
                dim=-1,
            )

        radius = self.pair_feature_radius
        features = torch.cat(
            (
                ego_weight * receiver_frame(relative_position) / radius,
                ego_weight * receiver_frame(relative_velocity),
                world_weight * relative_position / radius,
                world_weight * relative_velocity,
                distance / radius,
                closing_speed,
                time_to_closest / self.ttc_horizon,
                closest_distance / radius,
            ),
            dim=-1,
        )
        diagnostics = {
            "closing_speed": closing_speed.squeeze(-1),
            "time_to_closest": time_to_closest.squeeze(-1),
            "closest_distance": closest_distance.squeeze(-1),
        }
        return features, distance.squeeze(-1), diagnostics

    def _local_pair_message(
        self,
        token,
        absolute_position,
        velocity,
        prediction_mask,
        social_edge_mask,
    ):
        """Multi-head local social attention with a "nobody" slot.

        Senders are the other valid agents within ``SOCIAL_RADIUS_M``; there
        is no self-pair.  Per head the softmax runs over the senders plus one
        learned null logit, so a receiver without neighbours puts all weight on
        nobody and gets no token or pair message.  The returned weights are
        the head mean ``[N,K,A,A]``; their row sum is below one by exactly the
        weight on nobody (``null_attention`` in the diagnostics).
        """
        batch_size, num_modes, num_agents, _ = token.shape
        heads = self.num_social_heads
        head_dim = self.dim // heads
        head_shape = (batch_size, num_modes, num_agents, heads, head_dim)
        query = self.social_query(token).view(head_shape)
        key = self.social_key(token).view(head_shape)
        value = self.social_value(token).view(head_shape)
        logits = torch.einsum("nkihc,nkjhc->nkhij", query, key)
        logits = logits / math.sqrt(head_dim)

        features, distance, diagnostics = self._pair_features(
            absolute_position, velocity
        )
        pair_hidden = self.pair_mlp(features)
        pair_bias = self.pair_bias_head(pair_hidden) + self.pair_linear_bias(
            features
        )
        logits = logits + pair_bias.permute(0, 1, 4, 2, 3)

        self_pair = torch.eye(
            num_agents, dtype=torch.bool, device=token.device
        )[None, None]
        pair_valid = (
            prediction_mask[:, None, :, None]
            & prediction_mask[:, None, None, :]
            & social_edge_mask[:, None]
            & ~self_pair
        )
        if self.social_radius > 0:
            pair_valid = pair_valid & (distance <= self.social_radius)
        head_valid = pair_valid[:, :, None]
        logits = logits.masked_fill(~head_valid, torch.finfo(logits.dtype).min)
        null_logit = self.null_logit.to(logits.dtype).view(
            1, 1, heads, 1, 1
        ).expand(batch_size, num_modes, heads, num_agents, 1)
        weights = torch.softmax(torch.cat((logits, null_logit), dim=-1), dim=-1)
        null_weight = weights[..., -1]
        weights = torch.where(
            head_valid, weights[..., :-1], torch.zeros_like(logits)
        )

        token_message = torch.einsum(
            "nkhij,nkjhc->nkihc", weights, value
        ).reshape(batch_size, num_modes, num_agents, self.dim)
        pair_value = self.pair_value_head(pair_hidden).view(
            batch_size, num_modes, num_agents, num_agents, heads, -1
        )
        pair_message = torch.einsum(
            "nkhij,nkijhc->nkihc", weights, pair_value
        ).reshape(batch_size, num_modes, num_agents, self.pair_value_dim)
        message = self.social_output(
            token_message + self.pair_value_out(pair_message)
        )
        message = message.masked_fill(~prediction_mask[:, None, :, None], 0)
        diagnostics["null_attention"] = null_weight.mean(dim=2)
        return message, weights.mean(dim=2), diagnostics

    def _social_message_only(
        self,
        token,
        absolute_position,
        velocity,
        prediction_mask,
        social_edge_mask,
    ):
        """Message alone, the function recomputed by SOCIAL_CHECKPOINT."""
        return self._social_message(
            token,
            absolute_position,
            velocity,
            prediction_mask,
            social_edge_mask,
        )[0]

    def _normalise_output(self, trajectory_metric):
        if self.data_norm == "original":
            return trajectory_metric
        return normalize_min_max(
            trajectory_metric,
            self.fut_traj_min,
            self.fut_traj_max,
            -1,
            1,
        )

    def forward(
        self,
        query_token,
        time_emb=None,
        prediction_mask=None,
        *,
        anchor_abs=None,
        initial_velocity=None,
        social_edge_mask=None,
        return_interactions=False,
    ):
        """Roll out ``future_frames`` synchronously from the observation anchor.

        Args:
            query_token: Fixed global scene modes ``[N,K,A,D]``.
            time_emb: Flow time embedding for the Teacher, otherwise ``None``.
            prediction_mask: Generated agent slots ``[N,A]``.
            anchor_abs: Last observed absolute positions in metres ``[N,A,2]``.
            initial_velocity: Last observed velocities in m/s ``[N,A,2]``.
            social_edge_mask: Optional receiver-by-sender mask ``[N,A,A]`` or
                step-specific mask ``[N,F,A,A]``. A static mask is applied in
                every rollout step. A step-specific mask changes only the
                selected recurrent social links in the corresponding physical
                step. Both variants deliberately leave the encoded scene plan
                untouched and are used by the target-specific influence
                diagnosis.
            return_interactions: Also return per-step attention/acceleration.
        """
        if query_token.ndim != 4 or query_token.shape[-1] != self.dim:
            raise ValueError(
                f"query_token must have shape [N,K,A,{self.dim}], got "
                f"{tuple(query_token.shape)}"
            )
        batch_size, num_modes, num_agents, _ = query_token.shape
        prediction_mask = _as_prediction_mask(
            prediction_mask, batch_size, num_agents, query_token.device
        )
        if social_edge_mask is None:
            social_edge_mask = torch.ones(
                (batch_size, self.future_frames, num_agents, num_agents),
                dtype=torch.bool,
                device=query_token.device,
            )
        elif tuple(social_edge_mask.shape) == (
            batch_size, num_agents, num_agents
        ):
            social_edge_mask = social_edge_mask.to(
                device=query_token.device, dtype=torch.bool
            )[:, None].expand(
                batch_size, self.future_frames, num_agents, num_agents
            )
        elif tuple(social_edge_mask.shape) == (
            batch_size, self.future_frames, num_agents, num_agents
        ):
            social_edge_mask = social_edge_mask.to(
                device=query_token.device, dtype=torch.bool
            )
        else:
            raise ValueError(
                "social_edge_mask must have shape "
                f"{(batch_size, num_agents, num_agents)} or "
                f"{(batch_size, self.future_frames, num_agents, num_agents)}, got "
                f"{tuple(social_edge_mask.shape)}"
            )
        expected_state_shape = (batch_size, num_agents, 2)
        if anchor_abs is None or tuple(anchor_abs.shape) != expected_state_shape:
            raise ValueError(
                f"anchor_abs must have shape {expected_state_shape}"
            )
        if initial_velocity is None or tuple(initial_velocity.shape) != expected_state_shape:
            raise ValueError(
                f"initial_velocity must have shape {expected_state_shape}"
            )

        dtype = query_token.dtype
        device = query_token.device
        valid_state = prediction_mask[..., None]
        anchor_abs = torch.nan_to_num(
            anchor_abs.to(device=device, dtype=dtype)
        ).masked_fill(~valid_state, 0)
        initial_velocity = torch.nan_to_num(
            initial_velocity.to(device=device, dtype=dtype)
        ).masked_fill(~valid_state, 0)
        query_token = torch.nan_to_num(query_token).masked_fill(
            ~prediction_mask[:, None, :, None], 0
        )

        plan_token = self.plan_encoder(
            query_token,
            time_emb,
            prediction_mask=prediction_mask,
        )
        hidden = plan_token
        relative_position = query_token.new_zeros(
            (batch_size, num_modes, num_agents, 2)
        )
        velocity = initial_velocity[:, None].expand(
            batch_size, num_modes, num_agents, 2
        ).clone()
        anchors = anchor_abs[:, None].expand(
            batch_size, num_modes, num_agents, 2
        )

        capture_trace = return_interactions or self.capture_interactions
        trajectory = []
        attention_trace = []
        acceleration_trace = []
        global_acceleration_trace = []
        local_residual_trace = []
        closing_speed_trace = []
        ttc_trace = []
        closest_distance_trace = []
        null_attention_trace = []
        mask_4d = prediction_mask[:, None, :, None]
        valid_count = prediction_mask.sum(dim=-1).clamp_min(1).to(dtype)
        # Recompute the pairwise step in the backward pass only while
        # training; evaluation and gradient analyses keep the plain graph.
        checkpoint_social = (
            self.social_checkpoint
            and self.training
            and not capture_trace
            and torch.is_grad_enabled()
        )

        for step in range(self.future_frames):
            if self.rollout_state_hook is not None and step > 0:
                relative_position, velocity = self.rollout_state_hook(
                    step, relative_position, velocity, anchors
                )
            absolute_position = anchors + relative_position
            if self.use_scene_center:
                scene_center = (
                    absolute_position
                    * prediction_mask[:, None, :, None].to(dtype)
                ).sum(dim=2) / valid_count[:, None, None]
                centered_position = (
                    absolute_position - scene_center[:, :, None]
                )
                state_input = torch.cat((centered_position, velocity), dim=-1)
            else:
                state_input = torch.cat(
                    (
                        normalize_min_max(
                            absolute_position,
                            self.position_min,
                            self.position_max,
                            -1,
                            1,
                        ),
                        relative_position,
                        velocity,
                    ),
                    dim=-1,
                )
            state_token = self.state_encoder(state_input).masked_fill(
                ~mask_4d, 0
            )
            step_token = self.step_embedding.weight[step].to(dtype)
            step_token = step_token.view(1, 1, 1, self.dim).expand_as(hidden)

            social_input = hidden + state_token + step_token
            if checkpoint_social:
                social_message = activation_checkpoint(
                    self._social_message_only,
                    social_input,
                    absolute_position,
                    velocity,
                    prediction_mask,
                    social_edge_mask[:, step],
                    use_reentrant=False,
                )
                attention = pair_diagnostics = None
            else:
                social_message, attention, pair_diagnostics = (
                    self._social_message(
                        social_input,
                        absolute_position,
                        velocity,
                        prediction_mask,
                        social_edge_mask[:, step],
                    )
                )
            cell_input = torch.cat(
                (plan_token, state_token, social_message, step_token), dim=-1
            )
            hidden = self.rollout_cell(
                cell_input.reshape(-1, 4 * self.dim),
                hidden.reshape(-1, self.dim),
            ).reshape(batch_size, num_modes, num_agents, self.dim)
            hidden = hidden.masked_fill(~mask_4d, 0)

            if self.hierarchical_local_residual:
                if self.use_scene_hidden:
                    scene_hidden = (
                        hidden * mask_4d.to(dtype)
                    ).sum(dim=2) / valid_count[:, None, None]
                    scene_hidden_expanded = scene_hidden[
                        :, :, None
                    ].expand_as(hidden)
                    global_input = torch.cat(
                        (plan_token, scene_hidden_expanded), dim=-1
                    )
                    local_hidden = hidden - scene_hidden_expanded
                else:
                    # Every agent reads only its own recurrent state; agents
                    # couple through the social message alone.
                    global_input = torch.cat((plan_token, hidden), dim=-1)
                    local_hidden = hidden
                global_acceleration = self.max_acceleration * torch.tanh(
                    self.global_acceleration_head(global_input)
                )
                local_residual = (
                    self.local_residual_max_acceleration
                    * torch.tanh(
                        self.local_residual_head(
                            torch.cat(
                                (
                                    local_hidden,
                                    state_token,
                                    social_message,
                                ),
                                dim=-1,
                            )
                        )
                    )
                )
                # Bound the combined physical control even when both paths
                # point in the same direction.
                acceleration = self.max_acceleration * torch.tanh(
                    (global_acceleration + local_residual)
                    / self.max_acceleration
                )
            else:
                global_acceleration = None
                local_residual = None
                acceleration = self.max_acceleration * torch.tanh(
                    self.acceleration_head(hidden)
                )
            acceleration = acceleration.masked_fill(~mask_4d, 0)

            # These assignments happen only after every agent's acceleration
            # has been computed from the same t-1 snapshot.
            velocity = velocity + self.target_dt * acceleration
            relative_position = (
                relative_position + self.target_dt * velocity
            )
            velocity = velocity.masked_fill(~mask_4d, 0)
            relative_position = relative_position.masked_fill(~mask_4d, 0)
            trajectory.append(relative_position)
            if capture_trace:
                attention_trace.append(attention)
                acceleration_trace.append(acceleration)
                closing_speed_trace.append(
                    pair_diagnostics["closing_speed"]
                )
                ttc_trace.append(pair_diagnostics["time_to_closest"])
                closest_distance_trace.append(
                    pair_diagnostics["closest_distance"]
                )
                if self.local_pair_attention:
                    null_attention_trace.append(
                        pair_diagnostics["null_attention"]
                    )
                if self.hierarchical_local_residual:
                    global_acceleration_trace.append(
                        global_acceleration.masked_fill(~mask_4d, 0)
                    )
                    local_residual_trace.append(
                        local_residual.masked_fill(~mask_4d, 0)
                    )

        trajectory_metric = torch.stack(trajectory, dim=-2)
        trajectory_out = self._normalise_output(trajectory_metric)
        trajectory_out = trajectory_out.masked_fill(
            ~prediction_mask[:, None, :, None, None], 0
        )

        if capture_trace:
            trace = {
                "attention": torch.stack(attention_trace, dim=2),
                "acceleration": torch.stack(acceleration_trace, dim=2),
                "closing_speed": torch.stack(closing_speed_trace, dim=2),
                "time_to_closest": torch.stack(ttc_trace, dim=2),
                "closest_distance": torch.stack(
                    closest_distance_trace, dim=2
                ),
            }
            if self.local_pair_attention:
                # [N,K,F,A]: head-mean weight of every receiver on nobody.
                trace["null_attention"] = torch.stack(
                    null_attention_trace, dim=2
                )
            if self.hierarchical_local_residual:
                trace["global_acceleration"] = torch.stack(
                    global_acceleration_trace, dim=2
                )
                trace["local_residual"] = torch.stack(
                    local_residual_trace, dim=2
                )
            if self.capture_interactions:
                self.last_interaction_trace = {
                    key: value.detach() for key, value in trace.items()
                }
            if return_interactions:
                return trajectory_out, hidden, trace
        else:
            self.last_interaction_trace = None
        return trajectory_out, hidden
