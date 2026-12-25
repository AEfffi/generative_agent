import numpy as np

import torch
import torch.nn.functional as F
from torch import nn

from collections import namedtuple

from einops import rearrange, repeat

from utils.normalization import unnormalize_min_max, unnormalize_sqrt
from utils.utils import LossBuffer
from .trajectory_losses import (
    collision_avoidance_loss,
    joint_mode_diversity_loss,
)

ModelPrediction = namedtuple('ModelPrediction', ['pred_vel', 'pred_data', 'pred_score'])


# helpers functions

def exists(x):
    return x is not None

def default(val, d):
    if exists(val):
        return val
    return d() if callable(d) else d

def identity(t, *args, **kwargs):
    return t


def extract(a, t, x_shape):
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))


def pad_t_like_x(t, x):
    if isinstance(t, (float, int)):
        return t
    return t.reshape(-1, *([1] * (x.dim() - 1)))


def _past_from_batch(x_data):
    if 'past_traj' in x_data:
        return x_data['past_traj']
    if 'past_traj_original_scale' in x_data:
        return x_data['past_traj_original_scale']
    raise KeyError("x_data must contain 'past_traj' or 'past_traj_original_scale'")


def _prediction_mask_from_batch(x_data, batch_size, num_agents, device):
    """Resolve generated slots without consulting supervision metadata."""
    mask = x_data.get('prediction_mask')
    if mask is None and x_data.get('context_mask') is not None:
        mask = x_data['context_mask']
    if mask is None:
        return torch.ones(
            (batch_size, num_agents), dtype=torch.bool, device=device
        )
    if tuple(mask.shape) != (batch_size, num_agents):
        raise ValueError(
            f"prediction_mask must have shape {(batch_size, num_agents)}, "
            f"got {tuple(mask.shape)}"
        )
    prediction_mask = mask.to(device=device, dtype=torch.bool)
    context_mask = x_data.get('context_mask')
    if context_mask is not None:
        context_mask = torch.as_tensor(
            context_mask, dtype=torch.bool, device=device
        )
        if tuple(context_mask.shape) != (batch_size, num_agents):
            raise ValueError(
                f"context_mask must have shape {(batch_size, num_agents)}, "
                f"got {tuple(context_mask.shape)}"
            )
        if (prediction_mask & ~context_mask).any():
            raise ValueError("prediction_mask must be a subset of context_mask")
    return prediction_mask


def _future_valid_mask_from_batch(
    x_data,
    batch_size,
    num_agents,
    future_frames,
    device,
    prediction_mask,
):
    """Resolve loss-only future validity.

    New scene batches provide point-wise ``future_valid_mask``.  For old
    batches, ``target_mask`` remains a supervision fallback; with neither
    present every predicted agent/time point is valid.
    """
    future_valid = x_data.get('future_valid_mask')
    target = x_data.get('target_mask')
    if target is not None:
        target = torch.as_tensor(target, dtype=torch.bool, device=device)
        if tuple(target.shape) != (batch_size, num_agents):
            raise ValueError(
                f"target_mask must have shape {(batch_size, num_agents)}, "
                f"got {tuple(target.shape)}"
            )
        if (target & ~prediction_mask).any():
            raise ValueError("target_mask must be a subset of prediction_mask")

    if future_valid is None:
        valid_agents = prediction_mask if target is None else target
        return valid_agents[:, :, None].expand(
            batch_size, num_agents, future_frames
        )

    future_valid = torch.as_tensor(
        future_valid, dtype=torch.bool, device=device
    )
    expected = (batch_size, num_agents, future_frames)
    if tuple(future_valid.shape) != expected:
        raise ValueError(
            f"future_valid_mask must have shape {expected}, "
            f"got {tuple(future_valid.shape)}"
        )
    if (future_valid & ~prediction_mask[:, :, None]).any():
        raise ValueError(
            "future_valid_mask may only supervise prediction_mask slots"
        )
    return future_valid


def _mask_agent_axis(tensor, valid_mask):
    """Zero padded agent slots in a tensor shaped [B, K, A, ...]."""
    extra_dims = tensor.ndim - 3
    mask = valid_mask[:, None, :]
    mask = mask.reshape(*mask.shape, *([1] * extra_dims))
    return tensor.masked_fill(~mask, 0)


def _weighted_agent_mean(values, weights):
    """Weighted mean over agents; supports leading mode axes."""
    weights = weights.to(dtype=values.dtype)
    while weights.ndim < values.ndim:
        weights = weights.unsqueeze(1)
    return (values * weights).sum(dim=-1) / weights.sum(dim=-1).clamp_min(1)


class FlowMatcher(nn.Module):
    def __init__(
        self,
        cfg,
        model,
        logger
    ):
        super().__init__()

        # init
        self.cfg = cfg
        self.model = model
        self.logger = logger
        self.last_collision_loss = None
        self.last_diversity_loss = None

        self.num_agents = cfg.agents
        self.out_dim = cfg.MODEL.MODEL_OUT_DIM

        self.objective = cfg.objective
        self.sampling_steps = cfg.sampling_steps
        self.solver = cfg.get('solver', 'euler')

        assert cfg.objective in {'pred_vel', 'pred_data'}, 'objective must be either pred_vel or pred_data'
        assert not self.cfg.get('LOSS_VELOCITY', False), 'Velocity loss is not supported yet.'

        # special normalization params
        if self.cfg.get('data_norm', None) == 'sqrt':
            self.sqrt_a_ = torch.tensor([self.cfg.sqrt_x_a, self.cfg.sqrt_y_a], device=self.device)
            self.sqrt_b_ = torch.tensor([self.cfg.sqrt_x_b, self.cfg.sqrt_y_b], device=self.device)

        # set up the loss buffer
        self.loss_buffer = LossBuffer(t_min=0, t_max=1.0, num_time_steps=100)

        # register_buffer = lambda name, val: self.register_buffer(name, val.to(torch.float32))

        

    @property
    def device(self):
        return self.cfg.device
    
    def get_precond_coef(self, t):
        """
        Get preconditioned wrapper coefficients.
        D_theta = alpha_t * x_t + beta_t * F_theta
        @param t: [B]
        """
        coef_1 = t.pow(2) * self.cfg.sigma_data ** 2 + (1-t).pow(2)
        alpha_t = t * self.cfg.sigma_data ** 2 / coef_1
        beta_t = (1 - t) * self.cfg.sigma_data / coef_1.sqrt()

        return alpha_t, beta_t
    
    def get_input_scaling(self, t):
        """
        Get the input scaling factor.
        """
        var_x_t = self.cfg.sigma_data ** 2 * t.pow(2) + (1 - t).pow(2)
        return 1.0 / var_x_t.sqrt().clip(min=1e-4, max=1e4)

    def fm_wrapper_func(self, x_t, t, model_out):
        """
        Build wrapper for network regression output. We don't modify the classification logits.
        We aim to let the wrapper to match the data prediction (x_1 in the flow model).
        @param x_t: 		[B, K, A, F * D]
        @param t: 			[B]
        @param model_out: 	[B, K, A, F * D]
        """
        if self.cfg.fm_wrapper == 'direct':
            return model_out
        elif self.cfg.fm_wrapper == 'velocity':
            t = pad_t_like_x(t, x_t)
            return x_t + (1 - t) * model_out
        elif self.cfg.fm_wrapper == 'precond':
            t = pad_t_like_x(t, x_t)
            alpha_t, beta_t = self.get_precond_coef(t)
            return alpha_t * x_t + beta_t * model_out


    def predict_vel_from_data(self, x1, xt, t):
        """
        Predict the velocity field from the predicted data.
        """
        t = pad_t_like_x(t, x1)
        v = (x1 - xt) / (1 - t)
        return v

    def predict_data_from_vel(self, v, xt, t):
        """
        Predict the data from the predicted velocity field.
        """
        t = pad_t_like_x(t, xt)
        x1 = xt + v * (1 - t)
        return x1

    def fwd_sample_t(self, x0, x1, t):
        """
        Sample the latent space at time t.
        """
        t = pad_t_like_x(t, x0)
        xt = t * x1 + (1 - t) * x0      # simple linear interpolation
        ut = x1 - x0                    # xt derivative w.r.t. t
        return xt, ut

    def get_reweighting(self, t, wrapper=None):
        wrapper = default(wrapper, self.cfg.fm_wrapper)
        if wrapper == 'direct':
            l_weight = torch.ones_like(t)
        elif wrapper == 'velocity':
            l_weight = 1.0 / (1 - t) ** 2
        elif wrapper == 'precond':
            alpha_t, beta_t = self.get_precond_coef(t)
            l_weight = 1.0 / beta_t ** 2
        if self.cfg.fm_rew_sqrt:
            l_weight = l_weight.sqrt()
        l_weight = l_weight.clamp(min=1e-4, max=1e4)
        return l_weight
    
    def get_loss_input(
        self,
        y_start_k,
        prediction_mask=None,
    ):
        """
        Prepare the input for flow matching.

        ``y_start_k`` must already be a fully finite causal completion.
        Supervision metadata is deliberately not accepted here: changing
        ``future_valid_mask`` may change the loss, never the flow state.
        """

        # random time steps to inject noise
        bs = y_start_k.shape[0]
        if self.cfg.t_schedule == 'uniform':
            t = torch.rand((bs, ), device=self.device)
        elif self.cfg.t_schedule == 'logit_normal':
            # note: this is logit-normal (not log-normal)
            mean_ = self.cfg.logit_norm_mean
            std_ = self.cfg.logit_norm_std
            t_normal_ = torch.randn((bs, ), device=self.device) * std_ + mean_
            t = torch.sigmoid(t_normal_)
        else:
            if '==' in self.cfg.t_schedule:
                # constant_t
                t = float(self.cfg.t_schedule.split('==')[1]) * torch.ones((bs, ), device=self.device)
            else:
                # custom two-stage uniform distribution
                # e.g., 't0.5_p0.3' means with 30% probability, sample from [0, 0.5] uniformly, and with 70% probability, sample from [0.5, 1] uniformly
                cutoff_t = float(self.cfg.t_schedule.split('_')[0][1:])
                prob_1 = float(self.cfg.t_schedule.split('_')[1][1:])

                t_1 = torch.rand((bs, ), device=self.device) * cutoff_t
                t_2 = cutoff_t + torch.rand((bs, ), device=self.device) * (1 - cutoff_t)
                rand_num = torch.rand((bs, ), device=self.device)

                t = t_1 * (rand_num < prob_1) + t_2 * (rand_num >= prob_1)



        assert t.min() >= 0 and t.max() <= 1

        # noise sample
        if self.cfg.tied_noise:
            noise = torch.randn_like(y_start_k[:, 0:1])                                  # [B, 1, T, D]
            noise = noise.expand(-1, self.cfg.denoising_head_preds, -1, -1)              # [B, K, T, D]
        else:
            noise = torch.randn_like(y_start_k)                                          # [B, K, T, D]
        if prediction_mask is not None:
            noise = _mask_agent_axis(noise, prediction_mask)
            y_start_k = _mask_agent_axis(y_start_k, prediction_mask)

        # sample the latent space at time t
        x_t, u_t = self.fwd_sample_t(x0=noise, x1=y_start_k, t=t)                        # [B, K, T, D] * 2

        if self.objective == 'pred_data':
            target = y_start_k
        elif self.objective == 'pred_vel':
            target = u_t
        else:
            raise ValueError(f'unknown objective {self.objective}')

        l_weight = self.get_reweighting(t)

        return t, x_t, u_t, target, l_weight

    def model_predictions(self, y_t, x, t, flag_print):
        B, _, A = y_t.shape[:3]
        prediction_mask = _prediction_mask_from_batch(
            x, B, A, y_t.device
        )
        if self.cfg.fm_in_scaling:
            y_t_in = y_t * pad_t_like_x(self.get_input_scaling(t), y_t)
        else:
            y_t_in = y_t
        y_t_in = _mask_agent_axis(y_t_in, prediction_mask)

        model_out, pred_score = self.model(y_t_in, t, x_data = x)
        y_data_at_t = self.fm_wrapper_func(y_t, t, model_out)            # [B, K, A, F * D]
        y_data_at_t = _mask_agent_axis(y_data_at_t, prediction_mask)
        pred_score = pred_score.masked_fill(
            ~prediction_mask[:, None, :], 0
        )

        if self.objective == 'pred_vel':
            raise NotImplementedError

        elif self.objective == 'pred_data':
            this_t = round(t.unique().item(), 4)

            if flag_print:
                if this_t == 0.0:
                    self.logger.info("{}".format("-" * 50))
                self.logger.info("Sampling time step: {:.3f}".format(this_t))

            pred_vel = self.predict_vel_from_data(y_data_at_t, y_t, t)
            pred_vel = _mask_agent_axis(pred_vel, prediction_mask)

        else:
            raise ValueError(f'unknown objective {self.objective}')

        return ModelPrediction(pred_vel, y_data_at_t, pred_score)

    @torch.inference_mode()
    def bwd_sample_t(self, y_t: torch.tensor, t: int, dt: float, x_data: dict, flag_print: bool=False):
        B, K, T, D = y_t.shape
        prediction_mask = _prediction_mask_from_batch(
            x_data, B, T, y_t.device
        )

        batched_t = torch.full((B,), t, device=self.device, dtype=torch.float)
        model_preds = self.model_predictions(y_t, x_data, batched_t, flag_print)

        y_next = y_t + model_preds.pred_vel * dt
        y_next = _mask_agent_axis(y_next, prediction_mask)
        return y_next, model_preds.pred_data, model_preds

    @torch.no_grad()
    def sample(self, x_data, num_trajs, return_all_states=False):
        """
        Sample from the model.
        """
        # start with y_T ~ N(0,I), reversed MC to conditionally denoise the traj
        assert num_trajs == self.cfg.denoising_head_preds, 'num_trajs must be equal to denoising_head_preds = {}'.format(self.cfg.denoising_head_preds)
        y_data = None

        past_traj = _past_from_batch(x_data)
        batch_size, num_agents = past_traj.shape[:2]
        prediction_mask = _prediction_mask_from_batch(
            x_data, batch_size, num_agents, self.device
        )
        y_t = torch.randn(
            (batch_size, num_trajs, num_agents, self.out_dim),
            device=self.device,
        )
        if self.cfg.tied_noise:
            y_t = y_t[:, :1].expand(-1, self.cfg.denoising_head_preds, -1, -1)
        y_t = _mask_agent_axis(y_t, prediction_mask)

        # sampling loop
        y_data_at_t_ls = []
        t_ls = []
        y_t_ls = []

        if self.solver == 'euler':
            dt = 1.0 / self.sampling_steps
            t_ls = dt * np.arange(self.sampling_steps)
            dt_ls = dt * np.ones(self.sampling_steps)
        elif self.solver == 'lin_poly':
            # linear time growth in the first half with small dt
            # polinomial growth of dt in the second half
            lin_poly_long_step = self.cfg.lin_poly_long_step
            lin_poly_p = self.cfg.lin_poly_p

            n_steps_lin = self.sampling_steps // 2
            n_steps_poly = self.sampling_steps - n_steps_lin

            dt_lin = 1.0 / lin_poly_long_step
            t_lin_ls = dt_lin * np.arange(n_steps_lin)

            def _polynomially_spaced_points(a, b, N, p=2):
                # Generate N points in the interval [a, b] with spacing determined by the power p.
                points = [a + (b - a) * ((i - 1) ** p) / ((N - 1) ** p) for i in range(1, N + 1)]
                return points

            t_poly_start = t_lin_ls[-1] + dt_lin
            t_poly_end = 1.0
            t_poly_ls_ = _polynomially_spaced_points(t_poly_start, t_poly_end, n_steps_poly + 1, p=lin_poly_p)
            dt_poly = np.diff(t_poly_ls_)

            dt_ls = np.concatenate([dt_lin * np.ones(n_steps_lin), dt_poly]).tolist()
            t_ls = np.concatenate([t_lin_ls, t_poly_ls_[:-1]]).tolist()

        else:
            raise NotImplementedError(f"Unknown solver: {self.solver}")

        # define the time steps to print
        num_prints = 10
        if len(t_ls) > num_prints:
            print_times = t_ls[::self.sampling_steps // num_prints]
            if t_ls[-1] not in print_times:
                print_times.append(t_ls[-1])
        else:
            print_times = t_ls

        for idx_step, (cur_t, cur_dt) in enumerate(zip(t_ls, dt_ls)):
            flag_print = cur_t in print_times
            y_t, y_data, model_preds = self.bwd_sample_t(y_t, cur_t, cur_dt, x_data, flag_print)
            y_data_at_t_ls.append(y_data)
            if return_all_states:
                y_t_ls.append(y_t)

        y_data_at_t_ls = torch.stack(y_data_at_t_ls, dim=1)     # [B, S, K, A, F * D]
        # explizit float32: MPS unterstuetzt kein float64 (numpy-Standard)
        t_ls = torch.tensor(t_ls, dtype=torch.float32, device=self.device)   # [S]
        if return_all_states:
            y_t_ls = torch.stack(y_t_ls, dim=1)  # [B, S, K, A, F * D]

        return y_t, y_data_at_t_ls, t_ls, y_t_ls, model_preds.pred_score

    def p_losses(self, x_data, log_dict=None):
        """
        Denoising model training.
        """

        # init
        B, A = x_data['fut_traj'].shape[:2]
        prediction_mask = _prediction_mask_from_batch(
            x_data, B, A, x_data['fut_traj'].device
        )
        K = self.cfg.denoising_head_preds
        T = self.cfg.future_frames
        future_valid_mask = _future_valid_mask_from_batch(
            x_data,
            B,
            A,
            T,
            x_data['fut_traj'].device,
            prediction_mask,
        )
        supervised_agent_mask = future_valid_mask.any(dim=-1)
        if (~supervised_agent_mask.any(dim=-1)).any():
            raise ValueError(
                "every training scene must contain at least one valid future point"
            )
        assert self.objective == 'pred_data', 'only pred_data is supported for now'

        # forward process to create noisy samples
        if tuple(x_data['fut_traj'].shape[2:]) != (T, 2):
            raise ValueError(
                f"fut_traj must have shape [B,A,{T},2], "
                f"got {tuple(x_data['fut_traj'].shape)}"
            )
        if not torch.isfinite(
            x_data['fut_traj'][prediction_mask]
        ).all():
            raise ValueError(
                "fut_traj must contain a finite causal completion for every "
                "prediction slot"
            )
        fut_traj_normalized = repeat(
            x_data['fut_traj'], 'b a f d -> b k a (f d)', k=K
        )
        fut_traj_normalized = _mask_agent_axis(
            fut_traj_normalized, prediction_mask
        )
        t, y_t, u_t, _, l_weight = self.get_loss_input(
            y_start_k=fut_traj_normalized,
            prediction_mask=prediction_mask,
        )

        # model pass
        if self.cfg.fm_in_scaling:
            y_t_in = y_t * pad_t_like_x(self.get_input_scaling(t), y_t)
        else:
            y_t_in = y_t
        y_t_in = _mask_agent_axis(y_t_in, prediction_mask)

        if self.training and self.cfg.get('drop_method', None) == 'input':
            assert self.cfg.get('drop_logi_k', None) is not None and self.cfg.get('drop_logi_m', None) is not None
            m, k = self.cfg.drop_logi_m, self.cfg.drop_logi_k
            p_m = 1 / (1 + torch.exp(-k * (t - m)))
            p_m = p_m[:, None, None, None]
            y_t_in = y_t_in.masked_fill(torch.rand_like(p_m) < p_m, 0.)

        # Target membership and point-wise availability are privileged
        # supervision information and are intentionally unavailable to the
        # denoiser forward.
        conditioning = {
            key: value
            for key, value in x_data.items()
            if key not in {'target_mask', 'future_valid_mask'}
        }
        model_out, denoiser_cls = self.model(
            y_t_in, t, x_data=conditioning
        )  # [B, K, A, T * D] + [B, K, A]
        denoised_y = self.fm_wrapper_func(y_t, t, model_out)
        denoised_y = _mask_agent_axis(denoised_y, prediction_mask)

        # component selection
        denoised_y = rearrange(denoised_y, 'b k a (f d) -> b k a f d', f = self.cfg.future_frames)
        fut_traj_normalized = fut_traj_normalized.view(B, K, A, T, 2)
        if self.cfg.get('data_norm', None) == 'min_max':
            denoised_y_metric = unnormalize_min_max(denoised_y, self.cfg.fut_traj_min, self.cfg.fut_traj_max, -1, 1) 		 # [B, K, A, T, D]
            fut_traj_metric = unnormalize_min_max(fut_traj_normalized, self.cfg.fut_traj_min, self.cfg.fut_traj_max, -1, 1)  # [B, K, A, T, D]
        elif self.cfg.get('data_norm', None) == 'sqrt':
            denoised_y_metric = unnormalize_sqrt(denoised_y, self.sqrt_a_, self.sqrt_b_)            # [B, K, A, T, D]
            fut_traj_metric = unnormalize_sqrt(fut_traj_normalized, self.sqrt_a_, self.sqrt_b_)     # [B, K, A, T, D]
        elif self.cfg.get('data_norm', None) == 'original':
            denoised_y_metric = denoised_y
            fut_traj_metric = fut_traj_normalized
        else:
            raise ValueError(f"Unknown data normalization method: {self.cfg.get('data_norm', None)}")

        if self.cfg.get('LOSS_VELOCITY', False):
            raise NotImplementedError
            denoised_y_metric = rearrange(denoised_y_metric, 'b k a (f d) -> b k a f d', f = self.cfg.future_frames, d = 4)
            denoised_y_metric_xy, denoised_y_metric_v = denoised_y_metric[..., :2], denoised_y_metric[..., 2:4]

            gt_traj_vel = x_data['fut_traj_vel'][:, None].expand(-1, K, -1, -1, -1)  # [B, K, A, T, 2]
            loss_reg_vel = F.l1_loss(denoised_y_metric_v, gt_traj_vel, reduction='none').mean()
        else:
            denoised_y_metric_xy = denoised_y_metric
            loss_reg_vel = torch.zeros(1).to(self.device)

        collision_weight = float(
            self.cfg.OPTIMIZATION.LOSS_WEIGHTS.get(
                'collision', self.cfg.get('LOSS_COLLISION_WEIGHT', 0.0)
            )
        )
        if collision_weight:
            past_metric = x_data.get('past_traj_original_scale')
            if past_metric is None:
                raise KeyError(
                    "collision loss requires past_traj_original_scale anchors"
                )
            anchor_abs = torch.nan_to_num(
                past_metric[:, :, -1, :2].to(
                    device=denoised_y_metric_xy.device,
                    dtype=denoised_y_metric_xy.dtype,
                )
            )
            loss_collision = collision_avoidance_loss(
                denoised_y_metric_xy,
                anchor_abs,
                prediction_mask,
                collision_radius_m=float(
                    self.cfg.get('collision_radius_m', 0.4)
                ),
                ignore_preexisting_contact=bool(
                    self.cfg.get('collision_ignore_preexisting', True)
                ),
            )
        else:
            loss_collision = denoised_y_metric_xy.reshape(-1)[:0].sum()
        self.last_collision_loss = loss_collision.detach()

        diversity_weight = float(
            self.cfg.OPTIMIZATION.LOSS_WEIGHTS.get(
                'diversity', self.cfg.get('LOSS_DIVERSITY_WEIGHT', 0.0)
            )
        )
        if diversity_weight:
            loss_diversity = joint_mode_diversity_loss(
                denoised_y_metric_xy,
                prediction_mask,
                margin_m=float(
                    self.cfg.get('mode_diversity_margin_m', 0.35)
                ),
            )
        else:
            loss_diversity = denoised_y_metric_xy.reshape(-1)[:0].sum()
        self.last_diversity_loss = loss_diversity.detach()

        denoising_error_per_time = (
            denoised_y_metric_xy - fut_traj_metric
        ).view(B, K, A, T, 2).norm(dim=-1)  # [B, K, A, T]

        if self.cfg.get('LOSS_REG_SQUARED', False):
            denoising_error_per_time = denoising_error_per_time ** 2

        denoising_error_per_time = torch.where(
            future_valid_mask[:, None],
            denoising_error_per_time,
            torch.zeros_like(denoising_error_per_time),
        )
        valid_time_count = future_valid_mask.sum(dim=-1).to(
            denoising_error_per_time.dtype
        )  # [B,A]
        error_sum_per_agent = denoising_error_per_time.sum(dim=-1)

        if self.cfg.get('LOSS_REG_REDUCTION', 'mean') == 'mean':
            denoising_error_per_agent = (
                error_sum_per_agent
                / valid_time_count[:, None].clamp_min(1)
            )
            # Compare a scene mode over all known agent-time points.  This
            # prevents a one-step partial future from carrying the same weight
            # as a complete horizon.
            denoising_error_per_scene = (
                error_sum_per_agent.sum(dim=-1)
                / valid_time_count.sum(dim=-1)[:, None].clamp_min(1)
            )
            agent_reg_weights = valid_time_count
        elif self.cfg.get('LOSS_REG_REDUCTION', 'mean') == 'sum':
            denoising_error_per_agent = error_sum_per_agent
            denoising_error_per_scene = error_sum_per_agent.sum(dim=-1)
            # The time dimension has already been summed into each value.
            agent_reg_weights = supervised_agent_mask
        else:
            raise ValueError(f"Unknown reduction method: {self.cfg.get('LOSS_REG_REDUCTION', 'mean')}")

        if self.cfg.LOSS_NN_MODE == 'scene':
            # scene-level selection
            selected_components = denoising_error_per_scene.argmin(dim=1)  # [B]
            loss_reg_b = denoising_error_per_scene.gather(1, selected_components[:, None]).squeeze(1)  		# [B]

            cls_logits = _weighted_agent_mean(
                denoiser_cls, valid_time_count
            )  # [B, K]
            loss_cls_b = F.cross_entropy(input=cls_logits, target=selected_components, reduction='none')	# [B]
        elif self.cfg.LOSS_NN_MODE == 'agent':
            # agent-level selection
            selected_components = denoising_error_per_agent.argmin(dim=1)  # [B, A]
            loss_reg_b = denoising_error_per_agent.gather(1, selected_components[:, None, :]).squeeze(1)  	# [B, A]
            loss_reg_b = _weighted_agent_mean(
                loss_reg_b, agent_reg_weights
            )  # [B]

            cls_logits = rearrange(denoiser_cls, 'b k a -> (b a) k')	# [B * A, K]
            cls_labels = selected_components.view(-1)					# [B * A]
            loss_cls_b = F.cross_entropy(input=cls_logits, target=cls_labels, reduction='none')	 # [B * A]
            loss_cls_b = _weighted_agent_mean(
                loss_cls_b.view(B, A), valid_time_count
            )  # [B]
        elif self.cfg.LOSS_NN_MODE == 'both':
            # scene-level selection
            selected_scene_components = denoising_error_per_scene.argmin(dim=1)  # [B]
            loss_reg_b_scene = denoising_error_per_scene.gather(
                1, selected_scene_components[:, None]
            ).squeeze(1)  # [B]

            # agent-level selection
            selected_agent_components = denoising_error_per_agent.argmin(dim=1)  # [B, A]
            loss_reg_b = denoising_error_per_agent.gather(1, selected_agent_components[:, None, :]).squeeze(1)  	# [B, A]
            loss_reg_b_agent = _weighted_agent_mean(
                loss_reg_b, agent_reg_weights
            )  # [B]
            scene_weight = float(
                self.cfg.OPTIMIZATION.LOSS_WEIGHTS.get('omega', 0.7)
            )
            if not 0.0 <= scene_weight <= 1.0:
                raise ValueError("LOSS_WEIGHTS.omega must be in [0, 1]")
            loss_reg_b = (
                scene_weight * loss_reg_b_scene
                + (1.0 - scene_weight) * loss_reg_b_agent
            )

            # Classification remains a global scene decision.  The auxiliary
            # agent-wise regression only prevents large scenes from drowning
            # out a locally bad trajectory.
            cls_logits = _weighted_agent_mean(
                denoiser_cls, valid_time_count
            )
            loss_cls_b = F.cross_entropy(
                input=cls_logits,
                target=selected_scene_components,
                reduction='none',
            )


        # loss computation
        loss_reg = (loss_reg_b * l_weight).mean()  # scalar

        loss_cls = loss_cls_b.mean()

        weight_reg = self.cfg.OPTIMIZATION.LOSS_WEIGHTS.get('reg', 1.0)
        weight_cls = self.cfg.OPTIMIZATION.LOSS_WEIGHTS.get('cls', 1.0)
        weight_vel = self.cfg.OPTIMIZATION.LOSS_WEIGHTS.get('vel', 0.2)

        loss = (
            weight_reg * loss_reg.mean()
            + weight_cls * loss_cls.mean()
            + weight_vel * loss_reg_vel.mean()
            + collision_weight * loss_collision
            + diversity_weight * loss_diversity
        )

        # record the loss for each denoising level
        flag_reset = self.loss_buffer.record_loss(t, loss_reg_b.detach(), epoch_id=log_dict['cur_epoch'])
        if flag_reset:
            dict_loss_per_level = self.loss_buffer.get_average_loss()
            log_dict.update({
                'denoiser_loss_per_level': dict_loss_per_level
            })

        return loss, loss_reg.mean(), loss_cls.mean(), loss_reg_vel.mean()

    def forward(self, x, log_dict=None):
        return self.p_losses(x, log_dict)
