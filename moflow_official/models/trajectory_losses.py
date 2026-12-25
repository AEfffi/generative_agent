"""Differentiable physical regularizers for joint scene trajectories."""

from __future__ import annotations

import torch


def joint_mode_diversity_loss(
    relative_trajectory,
    prediction_mask,
    *,
    margin_m=0.35,
    eps=1e-9,
):
    """Repel nearly identical *joint* modes without decoupling agents.

    The distance between two modes is the root mean squared metric displacement
    over every valid agent and future step in the scene.  Consequently this is
    a scene-level regularizer: it never chooses a different mode per agent.
    """
    if relative_trajectory.ndim != 5 or relative_trajectory.shape[-1] != 2:
        raise ValueError(
            "relative_trajectory must have shape [B,K,A,T,2], got "
            f"{tuple(relative_trajectory.shape)}"
        )
    batch_size, num_modes, num_agents, num_steps, _ = (
        relative_trajectory.shape
    )
    if tuple(prediction_mask.shape) != (batch_size, num_agents):
        raise ValueError(
            f"prediction_mask must have shape {(batch_size, num_agents)}, "
            f"got {tuple(prediction_mask.shape)}"
        )
    margin = float(margin_m)
    if margin <= 0:
        raise ValueError("margin_m must be positive")
    if num_modes < 2:
        return relative_trajectory.reshape(-1)[:0].sum()

    prediction_mask = prediction_mask.to(
        device=relative_trajectory.device, dtype=torch.bool
    )
    clean = torch.nan_to_num(relative_trajectory)
    difference = clean[:, :, None] - clean[:, None, :]
    distance_sq = difference.square().sum(dim=-1)
    point_mask = prediction_mask[:, None, None, :, None]
    distance_sq = torch.where(
        point_mask, distance_sq, torch.zeros_like(distance_sq)
    )
    point_count = (
        prediction_mask.sum(dim=-1).to(relative_trajectory.dtype)
        * num_steps
    )
    scene_rms = (
        distance_sq.sum(dim=(-1, -2))
        / point_count[:, None, None].clamp_min(1)
        + eps
    ).sqrt()

    mode_pair = torch.triu(
        torch.ones(
            (num_modes, num_modes),
            dtype=torch.bool,
            device=relative_trajectory.device,
        ),
        diagonal=1,
    )[None]
    valid = mode_pair & prediction_mask.any(dim=-1)[:, None, None]
    violation = torch.relu((margin - scene_rms) / margin).square()
    if not valid.any():
        return relative_trajectory.reshape(-1)[:0].sum()
    return violation[valid].mean()


def collision_avoidance_loss(
    relative_trajectory,
    anchor_abs,
    prediction_mask,
    *,
    collision_radius_m=0.4,
    ignore_preexisting_contact=True,
    eps=1e-9,
):
    """Penalize pairwise segment clearance violations in metric coordinates.

    Args:
        relative_trajectory: ``[B,K,A,T,2]`` positions relative to each
            agent's own observation anchor, in metres.
        anchor_abs: ``[B,A,2]`` absolute observation anchors, in metres.
        prediction_mask: ``[B,A]`` generated agent slots.
        collision_radius_m: Desired centre-to-centre clearance.
        ignore_preexisting_contact: If two agents already start inside the
            clearance radius, penalize only further approach rather than an
            impossible instantaneous separation.

    The minimum distance is calculated along every pair of line segments, not
    only at stored future points.  This catches crossings between two temporal
    samples.
    """
    if relative_trajectory.ndim != 5 or relative_trajectory.shape[-1] != 2:
        raise ValueError(
            "relative_trajectory must have shape [B,K,A,T,2], got "
            f"{tuple(relative_trajectory.shape)}"
        )
    batch_size, num_modes, num_agents, _, _ = relative_trajectory.shape
    if tuple(anchor_abs.shape) != (batch_size, num_agents, 2):
        raise ValueError(
            f"anchor_abs must have shape {(batch_size, num_agents, 2)}, got "
            f"{tuple(anchor_abs.shape)}"
        )
    if tuple(prediction_mask.shape) != (batch_size, num_agents):
        raise ValueError(
            f"prediction_mask must have shape {(batch_size, num_agents)}, got "
            f"{tuple(prediction_mask.shape)}"
        )
    radius = float(collision_radius_m)
    if radius <= 0:
        raise ValueError("collision_radius_m must be positive")

    dtype = relative_trajectory.dtype
    device = relative_trajectory.device
    anchor_abs = torch.nan_to_num(
        anchor_abs.to(device=device, dtype=dtype)
    )
    prediction_mask = prediction_mask.to(device=device, dtype=torch.bool)

    absolute_trajectory = (
        relative_trajectory + anchor_abs[:, None, :, None]
    )
    initial = anchor_abs[:, None, :, None].expand(
        batch_size, num_modes, num_agents, 1, 2
    )
    segment_start = torch.cat(
        (initial, absolute_trajectory[..., :-1, :]), dim=-2
    )
    segment_end = absolute_trajectory

    # [B,K,receiver,sender,T,2].  The sign is irrelevant for distances but the
    # ordered form keeps the calculation permutation-equivariant.
    relative_start = (
        segment_start[:, :, :, None] - segment_start[:, :, None, :]
    )
    relative_end = (
        segment_end[:, :, :, None] - segment_end[:, :, None, :]
    )
    relative_delta = relative_end - relative_start
    delta_norm_sq = relative_delta.square().sum(dim=-1).clamp_min(eps)
    closest_fraction = -(
        relative_start * relative_delta
    ).sum(dim=-1) / delta_norm_sq
    closest_fraction = closest_fraction.clamp(0.0, 1.0)
    closest = (
        relative_start
        + closest_fraction[..., None] * relative_delta
    )
    closest_distance = (
        closest.square().sum(dim=-1) + eps
    ).sqrt()

    # Exactly intersecting segments form a symmetric point where a pure
    # minimum-distance potential can have zero gradient.  Probe immediately
    # before and after the closest approach as well; this supplies a steering
    # or braking gradient while the analytic minimum still catches crossings
    # between stored time points.
    probe_fraction = (
        0.5 * radius / delta_norm_sq.sqrt()
    ).clamp(max=0.1).detach()
    probe_center = closest_fraction.detach()

    def distance_at(fraction):
        relative = relative_start + fraction[..., None] * relative_delta
        return (relative.square().sum(dim=-1) + eps).sqrt()

    distance_before = distance_at(
        (probe_center - probe_fraction).clamp(0.0, 1.0)
    )
    distance_after = distance_at(
        (probe_center + probe_fraction).clamp(0.0, 1.0)
    )

    anchor_delta = anchor_abs[:, :, None] - anchor_abs[:, None, :]
    anchor_distance = (
        anchor_delta.square().sum(dim=-1) + eps
    ).sqrt()
    clearance = torch.full_like(anchor_distance, radius)
    if ignore_preexisting_contact:
        clearance = torch.minimum(clearance, anchor_distance)

    valid_pair = (
        prediction_mask[:, :, None] & prediction_mask[:, None, :]
    )
    upper_triangle = torch.triu(
        torch.ones(
            (num_agents, num_agents), dtype=torch.bool, device=device
        ),
        diagonal=1,
    )
    valid_pair = valid_pair & upper_triangle[None]
    valid_segment = valid_pair[:, None, :, :, None]

    # Dimensionless squared hinge: zero for sufficient clearance and bounded
    # around one for a full overlap from a non-overlapping start.
    violation = torch.relu(
        (clearance[:, None, :, :, None] - closest_distance) / radius
    ).square()
    # Slightly favour the post-encounter probe: if braking and steering are
    # equally valid, retaining clearance after the encounter is the useful
    # direction.  Unequal weights also avoid exact cancellation for a
    # perfectly symmetric head-on swap.
    probe_violation = (
        0.25
        * torch.relu(
            (clearance[:, None, :, :, None] - distance_before) / radius
        ).square()
        + 0.75
        * torch.relu(
            (clearance[:, None, :, :, None] - distance_after) / radius
        ).square()
    )
    violation = violation + 0.25 * probe_violation
    violation = torch.where(
        valid_segment, violation, torch.zeros_like(violation)
    )
    count = valid_segment.expand_as(violation).sum()
    if count == 0:
        return relative_trajectory.reshape(-1)[:0].sum()
    return violation.sum() / count.to(dtype)


__all__ = ["collision_avoidance_loss", "joint_mode_diversity_loss"]
