"""Gradient weights in a moving eight-point window for the MoFlow student, variants A and B.

Variant A (the real rollout): for every physical step of one target person the student's next movement (Δx, Δy from the
point at time s to the point at s+1) is differentiated with respect to the x/y position of
every person at every earlier time, observed or already predicted. Each point is one input;
all other points stay where they are:

* Observed points enter through the six loader channels (absolute position, position relative
  to the own last point, velocity). They are rebuilt here from raw x/y with the loader's own
  formula, so the chain rule adds up all three routes. No retraining, no other inputs.
* Predicted points become separate inputs through ``JointAutoregressiveDecoder.rollout_state_hook``.
  Forward values stay identical; only the gradient route from one point to the points after
  it is cut, so shifting one point does not drag the later points along.

The weight of a point is the diag(JᵀJ), summed over the point's x and y, where J
is the 2 × (2 · persons · times) Jacobian of the movement. "Window" = the eight points before the
movement; "older" = all earlier points, which still act through the plan and the recurrent
memory. The decoder moves by a fixed inertia term (the previous movement) plus a learned
correction (dt² · acceleration); neighbours act only through the correction, the target's own
last two points also through the inertia.

Variant B (re-anchoring): after every step the student restarts with the last eight points of
every person as its observed past and only its first step is kept. The window is then exactly
the model input; the path is the student's own re-anchored path, not the one of variant A.
Both variants share the definitions above. Method and interpretation: GRADIENT_WINDOW.md.
"""
from __future__ import annotations

import numpy as np
import torch

from data.dataloader_juelich import _velocity
from models.backbone_juelich import _metric_initial_state
from utils.normalization import normalize_min_max

CHANNELS = ("x absolut", "y absolut", "x relativ", "y relativ", "vx", "vy")


def past_features(position: torch.Tensor, valid: torch.Tensor, dt: float) -> torch.Tensor:
    """Raw x/y ``[B,A,P,2]`` in metres -> the six loader channels ``[B,A,P,6]``.

    Same formula as ``dataloader_juelich._prepare_scene`` without rotation: relative position
    to the person's own last observed point, velocity from consecutive valid points; invalid
    points are zero in every channel and therefore receive no gradient.
    """
    mask = valid[..., None].to(position.dtype)
    absolute = position * mask
    relative = (position - position[:, :, -1:]) * mask
    velocity = torch.stack([_velocity(relative[b], valid[b], dt) for b in range(position.shape[0])])
    return torch.cat((absolute, relative, velocity), dim=-1) * mask


def normalized_past(features: torch.Tensor, valid: torch.Tensor, minimum, maximum) -> torch.Tensor:
    """Min-max scaling of the loader (``_normalize_scenes``); invalid points stay zero."""
    return normalize_min_max(features, minimum, maximum, -1, 1) * valid[..., None].to(features.dtype)


class RolloutLeaves:
    """``rollout_state_hook``: every predicted point X_t (t = 1 .. F-1) becomes its own input.

    The returned state has the original values. Its gradient follows relative = X_t - anchor and
    velocity = (X_t - X_{t-1}) / dt with X_0 = anchor, exactly the loader's definition for
    observed points. ``replay`` (states of an earlier pass) and ``shifts`` ({t: offset}) force the
    rollout onto that earlier path with single points moved: the finite-difference counterpart
    of the gradient with all other points held fixed.
    """

    def __init__(self, dt: float, *, replay=None, shifts=None):
        self.dt = float(dt)
        self.replay = replay
        self.shifts = shifts or {}
        self.leaves: list[torch.Tensor] = []
        self.states: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def __call__(self, step, relative_position, velocity, anchors):
        if step != len(self.leaves) + 1:
            raise RuntimeError("RolloutLeaves serves exactly one forward pass")
        self.states.append((relative_position.detach().clone(), velocity.detach().clone(),
                            anchors.detach().clone()))
        if self.replay is not None:
            base_relative, base_velocity, base_anchors = self.replay[step - 1]
            anchor_shift = anchors.detach() - base_anchors
            shift = self.shifts.get(step, 0.0)
            previous_shift = anchor_shift if step == 1 else self.shifts.get(step - 1, 0.0)
            relative_position = base_relative + shift - anchor_shift
            velocity = base_velocity + (shift - previous_shift) / self.dt
        leaf = (anchors + relative_position).detach().clone().requires_grad_(True)
        previous = anchors if step == 1 else self.leaves[-1]
        moved = leaf - leaf.detach()
        relative = relative_position.detach() + moved - (anchors - anchors.detach())
        velocity = velocity.detach() + (moved - (previous - previous.detach())) / self.dt
        self.leaves.append(leaf)
        return relative, velocity


def rollout(runtime, batch: dict, position: torch.Tensor, *, seed: int, replay=None, shifts=None) -> dict:
    """One student pass with raw x/y ``position [1,A,P,2]`` as input; all returned tensors keep their graph.

    ``movement[k,a,s]`` is the step from the point at time s (X_0 = anchor) to s+1 in mode k,
    ``inertia`` the part the decoder carries over from the previous movement (dt · v_0 for s = 0).
    """
    from saliency.predict import _predict_relative

    cfg = runtime.cfg
    dt = float(cfg.target_dt)
    valid = batch["past_valid_mask"].bool()
    features = past_features(position, valid, dt)
    model_input = {**batch, "past_traj_original_scale": features,
                   "past_traj": normalized_past(features, valid, cfg.past_traj_min, cfg.past_traj_max)}
    decoder = runtime.model.model.motion_decoder
    if not getattr(decoder, "is_autoregressive", False):
        raise ValueError("Variante A braucht den schrittweisen Decoder (JointAutoregressiveDecoder)")
    hook = RolloutLeaves(dt, replay=replay, shifts=shifts)
    decoder.rollout_state_hook = hook
    try:
        relative = _predict_relative(runtime, model_input, model_input["past_traj"], seed,
                                     input_key="past_traj")[0]
    finally:
        decoder.rollout_state_hook = None
    agents = position.shape[1]
    anchor, initial_velocity = _metric_initial_state(model_input, 1, agents, position.device, position.dtype)
    anchor, initial_velocity = anchor[0], initial_velocity[0]
    modes = relative.shape[0]
    absolute = relative + anchor[None, :, None]
    start = torch.stack([anchor.expand(modes, agents, 2)] + [leaf[0] for leaf in hook.leaves], dim=2)
    first = (dt * initial_velocity).expand(modes, agents, 2)[:, :, None]
    return {"features": features, "past_traj": model_input["past_traj"], "absolute": absolute,
            "leaves": hook.leaves, "states": hook.states, "start": start, "movement": absolute - start,
            "inertia": torch.cat((first, start[:, :, 1:] - start[:, :, :-1]), dim=2)}


def target_jacobians(result: dict, position: torch.Tensor, target: int, modes, progress=None):
    """Jacobians ``[M,F,2,A,T,2]`` of the target movement and of its inertia part.

    Axis order: mode, movement step s (time s -> s+1), output Δx/Δy, person, input time
    (index 0..P-1 = observed t = -P+1..0, index P-1+t = predicted X_t), input x/y.
    Inputs at or after the movement's end are never reached and stay exactly zero.
    """
    leaves = result["leaves"]
    agents, past = position.shape[1], position.shape[2]
    future = result["movement"].shape[2]
    times = past + future - 1
    shape = (len(modes), future, 2, agents, times, 2)
    jacobians = {"movement": np.zeros(shape, np.float32), "inertia": np.zeros(shape, np.float32)}
    for row, mode in enumerate(modes):
        for step in range(future):
            inputs = [position, *leaves[:step]]
            for name, output in jacobians.items():
                for coordinate in range(2):
                    grads = torch.autograd.grad(result[name][mode, target, step, coordinate], inputs,
                                                retain_graph=True, allow_unused=True)
                    if grads[0] is not None:
                        output[row, step, coordinate, :, :past] = grads[0][0].cpu().numpy()
                    for offset, grad in enumerate(grads[1:]):
                        if grad is not None:
                            output[row, step, coordinate, :, past + offset] = grad[0, mode].cpu().numpy()
        if progress is not None:
            progress(row + 1, len(modes))
    return jacobians


def reanchored_jacobians(runtime, batch: dict, position: torch.Tensor, target: int, modes, *, seed: int,
                         fixed_index: int, progress=None) -> dict:
    """Variant B: restart the student after every step with the last ``P`` points as its observed past.

    Restart s sees the observed points s .. P-1 followed by the first steps of the fixed future
    ``fixed_index`` of the restarts before it, with the same noise every time. Only its first
    step is kept. Returns the Jacobians ``[M,F,2,A,P,2]`` of that step (movement and inertia,
    window axis 0 = oldest point, P-1 = start point), the windows, their validity and the first
    step of every listed future per restart ``[F,M,A,2]``.
    """
    agents, past = position.shape[1], position.shape[2]
    future = int(runtime.cfg.future_frames)
    predicted = batch["prediction_mask"][0].bool()
    window = position[0].detach().clone()
    valid = batch["past_valid_mask"][0].bool().clone()
    shape = (len(modes), future, 2, agents, past, 2)
    dtype = window.cpu().numpy().dtype  # windows are stored exactly as the model saw them
    out = {"movement": np.zeros(shape, np.float32), "inertia": np.zeros(shape, np.float32),
           "windows": np.zeros((future, agents, past, 2), dtype),
           "window_valid": np.zeros((future, agents, past), bool),
           "next_points": np.zeros((future, len(modes), agents, 2), dtype)}
    for step in range(future):
        leaf = window[None].clone().requires_grad_(True)
        result = rollout(runtime, {**batch, "past_valid_mask": valid[None]}, leaf, seed=seed)
        for name in ("movement", "inertia"):
            for row, mode in enumerate(modes):
                for coordinate in range(2):
                    grad = torch.autograd.grad(result[name][mode, target, 0, coordinate], leaf, retain_graph=True)[0]
                    out[name][row, step, coordinate] = grad[0].cpu().numpy()
        out["windows"][step] = window.cpu().numpy()
        out["window_valid"][step] = valid.cpu().numpy()
        out["next_points"][step] = result["absolute"][modes, :, 0].detach().cpu().numpy()
        following = result["absolute"][fixed_index, :, 0].detach() * predicted[:, None]
        window = torch.cat((window[:, 1:], following[:, None]), dim=1)
        valid = torch.cat((valid[:, 1:], predicted[:, None]), dim=1)
        if progress is not None:
            progress(step + 1, future)
    return out


def embed_window(jacobian: np.ndarray, future: int) -> np.ndarray:
    """Variant B window axis ``[..,A,P,2]`` onto variant A's time axis: step s covers times s .. s+P-1."""
    modes, steps, outputs, agents, past, coordinates = jacobian.shape
    out = np.zeros((modes, steps, outputs, agents, past + future - 1, coordinates), jacobian.dtype)
    for step in range(steps):
        out[:, step, :, :, step: step + past] = jacobian[:, step]
    return out


def window_overlap(first: dict, second: dict, window: np.ndarray, exclude=None) -> np.ndarray:
    """Per step, sum of min(p, q) of two weight distributions over persons and window points (1 = equal).

    ``exclude`` drops one person (e.g. the target) so that only the neighbours are compared.
    """
    overlap = np.zeros(window.shape[0])
    for step, mask in enumerate(window):
        p, q = first["weights"][step][:, mask], second["weights"][step][:, mask]
        if exclude is not None:
            p, q = np.delete(p, exclude, axis=0), np.delete(q, exclude, axis=0)
        if p.sum() > 0 and q.sum() > 0:
            overlap[step] = np.minimum(p / p.sum(), q / q.sum()).sum()
    return overlap


def neighbour_rank_correlation(first: dict, second: dict, window: np.ndarray, target: int) -> np.ndarray:
    """Per step, Spearman correlation of the neighbours' window weights: do both name the same people?"""
    from scipy.stats import spearmanr

    return np.array([spearmanr(np.delete(first["weights"][step][:, mask].sum(axis=1), target),
                               np.delete(second["weights"][step][:, mask].sum(axis=1), target)).correlation
                     for step, mask in enumerate(window)])


def time_masks(past: int, future: int):
    """Boolean ``[F,T]`` masks: window = the ``past`` points before each movement, older = earlier."""
    step = np.arange(future)[:, None]
    time = np.arange(past + future - 1)[None]
    window = (time >= step) & (time <= step + past - 1)
    older = time < step
    return window, older


def point_weights(jacobian: np.ndarray) -> np.ndarray:
    """diag(JᵀJ) summed over x and y of each input point, per mode: ``[M,F,A,T]``."""
    return np.square(jacobian.astype(np.float64)).sum(axis=(2, 5))


def gain(weights: np.ndarray) -> np.ndarray:
    """cm movement change per cm shift, root mean square over the shift direction x/y."""
    return np.sqrt(weights / 2.0)


def summarise(jacobian: np.ndarray, inertia: np.ndarray, past: int, fixed_row: int) -> dict:
    """All derived quantities; ``movement`` = full step, ``correction`` = step minus fixed inertia."""
    future = jacobian.shape[1]
    window, older = time_masks(past, future)
    out = {"window": window, "older": older}
    for name, jac in (("movement", jacobian), ("correction", jacobian - inertia)):
        per_mode = point_weights(jac)
        mean = per_mode.mean(axis=0)
        total = mean.sum(axis=(1, 2))
        share = np.divide(mean, total[:, None, None], out=np.zeros_like(mean), where=total[:, None, None] > 0)
        out[name] = {"weights": mean, "share": share, "gain": gain(mean),
                     "fixed_weights": per_mode[fixed_row],
                     "window_share": (share * window[:, None]).sum(-1),
                     "older_share": (share * older[:, None]).sum(-1)}
    # Agreement of the futures (observed points only, they are shared by all modes):
    # |mean_k J_k|² / mean_k |J_k|² = 1 if every future moves the same way, 0 if they cancel.
    observed = jacobian[..., :past, :].astype(np.float64)
    coherent = np.square(observed.mean(axis=0)).sum(axis=(1, 4))
    spread = np.square(observed).sum(axis=(2, 5)).mean(axis=0)
    out["coherence"] = np.divide(coherent, spread, out=np.full_like(spread, np.nan), where=spread > 0)
    return out


def fixed_path(past: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Positions ``[A,T,2]`` at every input time for one mode: observed past, then X_1 .. X_{F-1}."""
    return np.concatenate((past, start[:, 1:]), axis=1)
