
import torch
from torch import nn
from utils.normalization import unnormalize_min_max
from .trajectory_losses import (
    collision_avoidance_loss,
    joint_mode_diversity_loss,
)


def _as_agent_mask(value, batch_size, num_agents, device, name):
    if value is None:
        return torch.ones(
            (batch_size, num_agents), dtype=torch.bool, device=device
        )
    value = torch.as_tensor(value, dtype=torch.bool, device=device)
    if tuple(value.shape) != (batch_size, num_agents):
        raise ValueError(
            f"{name} must have shape {(batch_size, num_agents)}, "
            f"got {tuple(value.shape)}"
        )
    return value


def _prediction_mask_from_batch(x_data, batch_size, num_agents, device):
    context_value = x_data.get('context_mask')
    context_mask = _as_agent_mask(
        context_value, batch_size, num_agents, device, 'context_mask'
    )
    prediction_value = x_data.get('prediction_mask')
    if prediction_value is None:
        prediction_value = context_mask
    prediction_mask = _as_agent_mask(
        prediction_value, batch_size, num_agents, device, 'prediction_mask'
    )
    if (prediction_mask & ~context_mask).any():
        raise ValueError("prediction_mask must be a subset of context_mask")

    target_value = x_data.get('target_mask')
    if target_value is not None:
        target_mask = _as_agent_mask(
            target_value, batch_size, num_agents, device, 'target_mask'
        )
        if (target_mask & ~prediction_mask).any():
            raise ValueError("target_mask must be a subset of prediction_mask")
    return prediction_mask


def _future_valid_mask_from_batch(
    x_data,
    batch_size,
    num_agents,
    future_frames,
    device,
    prediction_mask,
):
    value = x_data.get('future_valid_mask')
    if value is None:
        # Old cached batches used target_mask as the complete-future
        # supervision mask.
        target = x_data.get('target_mask')
        valid_agents = (
            prediction_mask
            if target is None
            else _as_agent_mask(
                target, batch_size, num_agents, device, 'target_mask'
            )
        )
        return valid_agents[:, :, None].expand(
            batch_size, num_agents, future_frames
        )
    value = torch.as_tensor(value, dtype=torch.bool, device=device)
    expected = (batch_size, num_agents, future_frames)
    if tuple(value.shape) != expected:
        raise ValueError(
            f"future_valid_mask must have shape {expected}, "
            f"got {tuple(value.shape)}"
        )
    if (value & ~prediction_mask[:, :, None]).any():
        raise ValueError(
            "future_valid_mask may only supervise prediction_mask slots"
        )
    return value


class IMLE(nn.Module):
    def __init__(self, cfg, model, logger):        
        super(IMLE, self).__init__()
        self.cfg = cfg
        self.model = model
        self.logger = logger
        self.last_collision_loss = None
        self.last_diversity_loss = None

    def forward(self, x_data, num_to_gen=1):
        """
        Train the IMLE generator.
        """

        # Get the model's predictions
        imle_gen = self.model(x_data, num_to_gen)  # [B, M, K, A, F * D]
        if imle_gen.ndim == 6:
            # Convenient test/custom-generator form [B,M,K,A,T,D].
            imle_gen_shaped = imle_gen
        elif imle_gen.ndim == 5:
            future_frames = self.cfg.future_frames
            if imle_gen.shape[-1] % future_frames:
                raise ValueError(
                    "IMLE output dimension must be divisible by future_frames, "
                    f"got {imle_gen.shape[-1]} and {future_frames}"
                )
            output_dim = imle_gen.shape[-1] // future_frames
            imle_gen_shaped = imle_gen.reshape(
                *imle_gen.shape[:-1], future_frames, output_dim
            )
        else:
            raise ValueError(
                "IMLE generator must return [B,M,K,A,F*D] or "
                f"[B,M,K,A,F,D], got {tuple(imle_gen.shape)}"
            )
        # Per-coordinate [x,y] statistics broadcast only after the flattened
        # model output has been restored to [..., T, 2].
        imle_gen_metric = unnormalize_min_max(
            imle_gen_shaped,
            self.cfg.fut_traj_min,
            self.cfg.fut_traj_max,
            -1,
            1,
        )

        if self.cfg.objective == 'set':
            pass
        else:
            raise NotImplementedError(f"Objective {self.cfg.objective} not implemented.")

        if self.training:
            # A differentiable zero that remains finite even when ignored padded
            # slots contain NaNs.
            zero_loss = imle_gen.reshape(-1)[:0].sum()

            # Compute the loss
            target = x_data['y_t']              # [B, K, A, T, 2]
            target_metric = unnormalize_min_max(target, self.cfg.fut_traj_min, self.cfg.fut_traj_max, -1, 1)

            if target_metric.ndim != 5:
                raise ValueError(
                    "y_t must have shape [B,K,A,T,D], "
                    f"got {tuple(target_metric.shape)}"
                )
            B, K_teacher, A, T, D = target_metric.shape
            M = imle_gen_metric.shape[1]
            K_gen = imle_gen_metric.shape[2]
            if K_teacher == 0 or M == 0 or K_gen == 0:
                raise ValueError("teacher, M, and generated K mode axes must be non-empty")
            if (
                imle_gen_metric.shape[0] != B
                or imle_gen_metric.shape[3] != A
                or tuple(imle_gen_metric.shape[4:]) != (T, D)
            ):
                raise ValueError(
                    "generated/target scene shape mismatch: "
                    f"generated={tuple(imle_gen_metric.shape)}, "
                    f"target={tuple(target_metric.shape)}"
                )
            prediction_mask = _prediction_mask_from_batch(
                x_data, B, A, target_metric.device
            )
            prediction_count = prediction_mask.sum(dim=-1).clamp_min(1).to(
                target_metric.dtype
            )
            prediction_scenes = prediction_mask.any(dim=-1)
            selected_candidate = torch.zeros(
                B, dtype=torch.long, device=imle_gen_metric.device
            )
            candidate_selected = False

            if self.cfg.objective == 'set':
                # Each K mode is one joint scene [A,T,2].  K must never be
                # matched independently per agent.
                if self.cfg.get('loss_reg_chamfer_weight', 0.0):
                    # [B,M,K_gen,K_teacher,A,T]
                    pairwise_dist = torch.norm(
                        imle_gen_metric[:, :, :, None]
                        - target_metric[:, None, None],
                        dim=-1,
                    )
                    if self.cfg.get('loss_reg_squared', False):
                        pairwise_dist = pairwise_dist.square()

                    if self.cfg.loss_reg_reduction == 'sum':
                        pairwise_dist = pairwise_dist.sum(dim=-1)
                    elif self.cfg.loss_reg_reduction == 'mean':
                        pairwise_dist = pairwise_dist.mean(dim=-1)
                    else:
                        raise ValueError(
                            f"Unknown loss_reg_reduction: {self.cfg.loss_reg_reduction}"
                        )

                    # Teacher distillation is over the complete generated
                    # scene, independent of strict-target/future-valid
                    # supervision metadata.
                    pairwise_dist_per_agent = torch.where(
                        prediction_mask[:, None, None, None],
                        pairwise_dist,
                        torch.zeros_like(pairwise_dist),
                    )
                    pairwise_dist = pairwise_dist_per_agent.sum(
                        dim=-1
                    ) / prediction_count[:, None, None, None]
                    min_gen_to_target = pairwise_dist.min(dim=-1).values.mean(dim=-1)
                    min_target_to_gen = pairwise_dist.min(dim=-2).values.mean(dim=-1)
                    chamfer_dist_m = min_gen_to_target + min_target_to_gen  # [B,M]

                    # A small agent-wise auxiliary term trains the local
                    # residual path.  It does not alter K's global scene-mode
                    # semantics because candidate selection and the dominant
                    # Chamfer term remain joint over the complete scene.
                    agent_aux_weight = float(
                        self.cfg.get('loss_reg_agent_aux_weight', 0.0)
                    )
                    if agent_aux_weight:
                        agent_gen_to_target = pairwise_dist_per_agent.min(
                            dim=3
                        ).values.mean(dim=2)
                        agent_target_to_gen = pairwise_dist_per_agent.min(
                            dim=2
                        ).values.mean(dim=2)
                        agent_chamfer = (
                            agent_gen_to_target + agent_target_to_gen
                        )
                        agent_chamfer = (
                            agent_chamfer
                            * prediction_mask[:, None].to(
                                agent_chamfer.dtype
                            )
                        ).sum(dim=-1) / prediction_count[:, None]
                    else:
                        agent_chamfer = torch.zeros_like(chamfer_dist_m)
                    combined_chamfer = (
                        chamfer_dist_m
                        + agent_aux_weight * agent_chamfer
                    )
                    selected_candidate = combined_chamfer.argmin(dim=-1)
                    candidate_selected = True
                    selected = combined_chamfer.min(dim=-1).values
                    if prediction_scenes.any():
                        loss_chamfer = (
                            selected[prediction_scenes].mean()
                            * self.cfg.loss_reg_chamfer_weight
                        )
                    else:
                        loss_chamfer = zero_loss
                else:
                    loss_chamfer = zero_loss

                # gt supervision
                if self.cfg.get('loss_reg_gt_weight', 0.0):
                    gt_metric = x_data['fut_traj_original_scale']  # [B, A, T, 2]
                    if tuple(gt_metric.shape) != (B, A, T, D):
                        raise ValueError(
                            "fut_traj_original_scale must have shape "
                            f"{(B, A, T, D)}, got {tuple(gt_metric.shape)}"
                        )
                    future_valid_mask = _future_valid_mask_from_batch(
                        x_data,
                        B,
                        A,
                        T,
                        gt_metric.device,
                        prediction_mask,
                    )
                    valid_point_count = future_valid_mask.sum(
                        dim=(-1, -2)
                    ).to(imle_gen_metric.dtype)
                    valid_gt_scenes = valid_point_count > 0
                    clean_gt = torch.where(
                        future_valid_mask[..., None],
                        gt_metric,
                        torch.zeros_like(gt_metric),
                    )
                    imle_gen_to_gt_dist = torch.norm(
                        imle_gen_metric - clean_gt[:, None, None], dim=-1
                    )  # [B,M,K,A,T]
                    if self.cfg.get('loss_reg_squared', False):
                        imle_gen_to_gt_dist = imle_gen_to_gt_dist.square()

                    imle_gen_to_gt_dist = torch.where(
                        future_valid_mask[:, None, None],
                        imle_gen_to_gt_dist,
                        torch.zeros_like(imle_gen_to_gt_dist),
                    )
                    if self.cfg.loss_reg_reduction == 'sum':
                        joint_mode_dist = imle_gen_to_gt_dist.sum(
                            dim=(-1, -2)
                        )
                    elif self.cfg.loss_reg_reduction == 'mean':
                        # Weight every known agent-time point equally.  A short
                        # partial future therefore contributes proportionally
                        # less than a full trajectory.
                        joint_mode_dist = imle_gen_to_gt_dist.sum(
                            dim=(-1, -2)
                        ) / valid_point_count[:, None, None].clamp_min(1)
                    else:
                        raise ValueError(
                            f"Unknown loss_reg_reduction: {self.cfg.loss_reg_reduction}"
                        )

                    imle_gen_nn_gt = joint_mode_dist.min(dim=-1).values  # [B,M]
                    if not candidate_selected:
                        selected_candidate = imle_gen_nn_gt.argmin(dim=-1)
                    selected = imle_gen_nn_gt.min(dim=-1).values
                    if valid_gt_scenes.any():
                        loss_gt = (
                            selected[valid_gt_scenes].mean()
                            * self.cfg.loss_reg_gt_weight
                        )
                    else:
                        loss_gt = zero_loss
                else:
                    loss_gt = zero_loss

                collision_weight = float(
                    self.cfg.get('loss_collision_weight', 0.0)
                )
                if collision_weight:
                    past_metric = x_data.get('past_traj_original_scale')
                    if past_metric is None:
                        raise KeyError(
                            "collision loss requires "
                            "past_traj_original_scale anchors"
                        )
                    anchor_abs = torch.nan_to_num(
                        past_metric[:, :, -1, :2].to(
                            device=imle_gen_metric.device,
                            dtype=imle_gen_metric.dtype,
                        )
                    )
                    batch_index = torch.arange(B, device=anchor_abs.device)
                    selected_trajectory = imle_gen_metric[
                        batch_index, selected_candidate
                    ]  # [B,K,A,T,2]
                    loss_collision = collision_avoidance_loss(
                        selected_trajectory,
                        anchor_abs,
                        prediction_mask,
                        collision_radius_m=float(
                            self.cfg.get('collision_radius_m', 0.4)
                        ),
                        ignore_preexisting_contact=bool(
                            self.cfg.get(
                                'collision_ignore_preexisting', True
                            )
                        ),
                    )
                else:
                    loss_collision = zero_loss
                self.last_collision_loss = loss_collision.detach()

                diversity_weight = float(
                    self.cfg.get('loss_diversity_weight', 0.0)
                )
                if diversity_weight:
                    batch_index = torch.arange(
                        B, device=imle_gen_metric.device
                    )
                    selected_trajectory = imle_gen_metric[
                        batch_index, selected_candidate
                    ]
                    loss_diversity = joint_mode_diversity_loss(
                        selected_trajectory,
                        prediction_mask,
                        margin_m=float(
                            self.cfg.get(
                                'mode_diversity_margin_m', 0.35
                            )
                        ),
                    )
                else:
                    loss_diversity = zero_loss
                self.last_diversity_loss = loss_diversity.detach()
                loss = (
                    loss_chamfer
                    + loss_gt
                    + collision_weight * loss_collision
                    + diversity_weight * loss_diversity
                )
        
            return loss, loss_chamfer, loss_gt
        else:
            return imle_gen
