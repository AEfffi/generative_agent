"""Vorhersage und Gradienten-Saliency fuer ein einzelnes Sample.

RMS-Jacobian: Fuer jeden ausgewaehlten Ausgabewert wird der Gradient bezogen
auf die beobachteten Eingabefeatures berechnet. Die quadrierten Gradienten
werden gemittelt und anschliessend wird die Wurzel gezogen. Dadurch heben
sich positive und negative Einfluesse nicht gegenseitig auf.

Der Teacher (:func:`_analyse_teacher_sample`) liefert nur Vorhersagen, keine
Saliency -- sein Sampling laeuft unter ``torch.no_grad`` (siehe
:mod:`saliency.runtime`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from data.dataloader_juelich import seq_collate_juelich
from utils.normalization import unnormalize_min_max

from .runtime import Runtime, TeacherRuntime, _to_device

FEATURE_NAMES = (
    "x absolut",
    "y absolut",
    "x relativ",
    "y relativ",
    "dx",
    "dy",
)


def _predict_relative(
    runtime: Runtime,
    batch: dict[str, torch.Tensor],
    input_tensor: torch.Tensor,
    seed: int,
    input_key: str = "past_traj_original_scale",
) -> torch.Tensor:
    torch.manual_seed(seed)
    if runtime.device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model_input = dict(batch)
    model_input[input_key] = input_tensor
    raw = runtime.model(model_input, num_to_gen=1).squeeze(1)  # [B, K, A, F*2]
    batch_size, modes, agents, flat_dim = raw.shape
    future_frames = int(runtime.cfg.future_frames)
    if flat_dim % future_frames != 0:
        raise ValueError(
            f"Modellausgabe {flat_dim} ist nicht durch future_frames={future_frames} teilbar."
        )
    pred = raw.reshape(batch_size, modes, agents, future_frames, flat_dim // future_frames)
    pred = pred[..., :2]
    return unnormalize_min_max(
        pred,
        runtime.cfg.fut_traj_min,
        runtime.cfg.fut_traj_max,
        -1,
        1,
    )


def _predict_teacher_relative(
    runtime: TeacherRuntime, batch: dict[str, torch.Tensor], seed: int
) -> torch.Tensor:
    """Wie :func:`_predict_relative`, aber mit dem iterativ sampelnden Teacher.

    Der Kontext-Encoder beider Modelle liest ausschliesslich
    ``past_traj_original_scale`` (siehe models/backbone_juelich.py); die vom
    Student-Runtime gebaute Batch kann daher unveraendert wiederverwendet
    werden -- nur die Rueckskalierung der Ausgabe nutzt die eigenen
    Trainings-Minima/Maxima des Teachers, die von seinem eigenen Trainingslauf
    abweichen koennen.
    """
    torch.manual_seed(seed)
    if runtime.device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    with torch.no_grad():
        pred_traj, _, _, _, _ = runtime.model.sample(
            batch, num_trajs=int(runtime.cfg.denoising_head_preds), return_all_states=False
        )
    batch_size, modes, agents, flat_dim = pred_traj.shape
    future_frames = int(runtime.cfg.future_frames)
    pred = pred_traj.reshape(batch_size, modes, agents, future_frames, flat_dim // future_frames)
    pred = pred[..., :2]
    return unnormalize_min_max(
        pred, runtime.cfg.fut_traj_min, runtime.cfg.fut_traj_max, -1, 1
    )


def _to_absolute_frames(
    batch: dict[str, torch.Tensor], predictions: torch.Tensor
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Beobachtung, echte Zukunft und Vorhersagen eines Samples in absolute
    Positionen umrechnen (alle drei liegen relativ zum letzten beobachteten
    Punkt vor, ausser der Beobachtung selbst)."""
    past = batch["past_traj_original_scale"].detach().cpu().numpy()[0, :, :, :2]
    future_rel = batch["fut_traj_original_scale"].detach().cpu().numpy()[0]
    predictions_rel = predictions.detach().cpu().numpy()[0]
    last = past[:, -1]
    future_abs = future_rel + last[:, None]
    predictions_abs = predictions_rel + last[None, :, None]
    return past, future_abs, predictions_abs


def _indices_from_setting(setting: Any, length: int, name: str) -> list[int]:
    if isinstance(setting, str):
        if setting == "all":
            return list(range(length))
        if setting == "final":
            return [length - 1]
        raise ValueError(f"{name}: erlaubt sind all, final oder eine Indexliste.")
    if not isinstance(setting, list) or not setting:
        raise ValueError(f"{name} muss eine nichtleere Liste oder ein erlaubter Text sein.")
    result = []
    for value in setting:
        index = int(value)
        if index < 0:
            index += length
        if not 0 <= index < length:
            raise IndexError(f"{name}: Index {value} liegt ausserhalb von 0..{length - 1}.")
        result.append(index)
    return result


def _coordinate_indices(setting: str) -> list[int]:
    choices = {"both": [0, 1], "x": [0], "y": [1]}
    if setting not in choices:
        raise ValueError("analysis.coordinates muss both, x oder y sein.")
    return choices[setting]


def _mode_indices(
    predictions: torch.Tensor,
    future: torch.Tensor,
    agent_index: int,
    mode: str,
    mode_index: int,
) -> tuple[list[int], np.ndarray]:
    num_modes = predictions.shape[1]
    ade = (
        predictions[0, :, agent_index].detach()
        .sub(future[0, agent_index])
        .norm(dim=-1)
        .mean(dim=-1)
    )
    if mode == "best_ade":
        indices = [int(ade.argmin().item())]
    elif mode == "index":
        if not 0 <= mode_index < num_modes:
            raise IndexError(f"mode_index muss zwischen 0 und {num_modes - 1} liegen.")
        indices = [mode_index]
    elif mode == "all":
        indices = list(range(num_modes))
    else:
        raise ValueError("analysis.mode muss best_ade, index oder all sein.")
    return indices, ade.cpu().numpy()


def _normalize_saliency(values: np.ndarray, method: str) -> np.ndarray:
    if method == "none":
        return values.copy()
    if method != "per_sample":
        raise ValueError("analysis.normalization muss per_sample oder none sein.")
    maximum = float(values.max())
    return values / maximum if maximum > 0 else np.zeros_like(values)


def _rms_jacobian(
    predictions: torch.Tensor,
    input_tensor: torch.Tensor,
    mode_indices: list[int],
    agent_index: int,
    future_indices: list[int],
    coordinate_indices: list[int],
) -> torch.Tensor:
    chosen = predictions[0, mode_indices, agent_index]
    chosen = chosen[:, future_indices]
    chosen = chosen[:, :, coordinate_indices].reshape(-1)
    if chosen.numel() == 0:
        raise ValueError("Die gewaehlte Vorhersage enthaelt keine Ausgabewerte.")

    squared_gradients = torch.zeros_like(input_tensor)
    for index, output_value in enumerate(chosen):
        gradient = torch.autograd.grad(
            output_value,
            input_tensor,
            retain_graph=index < chosen.numel() - 1,
            create_graph=False,
        )[0]
        squared_gradients.add_(gradient.square())
    return (squared_gradients / chosen.numel()).sqrt()


def _rms_jacobian_per_step(
    predictions: torch.Tensor,
    input_tensor: torch.Tensor,
    mode_indices: list[int],
    agent_index: int,
    future_indices: list[int],
    coordinate_indices: list[int],
) -> torch.Tensor:
    """Return one RMS input-Jacobian for every requested future step."""
    chosen = predictions[0, mode_indices, agent_index]
    outputs = [
        chosen[:, step, coordinate_indices].reshape(-1)
        for step in future_indices
    ]
    output_count = sum(int(values.numel()) for values in outputs)
    if output_count == 0:
        raise ValueError("Die gewaehlte Vorhersage enthaelt keine Ausgabewerte.")

    completed = 0
    per_step = []
    for values in outputs:
        squared_gradients = torch.zeros_like(input_tensor)
        for output_value in values:
            completed += 1
            gradient = torch.autograd.grad(
                output_value,
                input_tensor,
                retain_graph=completed < output_count,
                create_graph=False,
            )[0]
            squared_gradients.add_(gradient.square())
        per_step.append((squared_gradients / values.numel()).sqrt())
    return torch.stack(per_step, dim=0)


def _step_displacements(trajectory: torch.Tensor) -> torch.Tensor:
    """Convert positions relative to t=0 into one displacement per step."""

    if trajectory.ndim < 2 or trajectory.shape[-1] != 2:
        raise ValueError(
            "trajectory must end in [future_step, xy], got "
            f"{tuple(trajectory.shape)}"
        )
    origin = torch.zeros_like(trajectory[..., :1, :])
    return torch.diff(torch.cat((origin, trajectory), dim=-2), dim=-2)


def _target_counterfactual_effects(
    baseline: torch.Tensor,
    counterfactual: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cumulative position and current-step target effects in metres."""

    if tuple(baseline.shape) != tuple(counterfactual.shape):
        raise ValueError(
            "baseline and counterfactual must have identical shapes, got "
            f"{tuple(baseline.shape)} and {tuple(counterfactual.shape)}"
        )
    position_effect = (counterfactual - baseline).norm(dim=-1)
    step_effect = (
        _step_displacements(counterfactual) - _step_displacements(baseline)
    ).norm(dim=-1)
    return position_effect, step_effect


def _leave_one_agent_out_target_effects(
    runtime: Runtime,
    batch: dict[str, torch.Tensor],
    baseline_predictions: torch.Tensor,
    *,
    mode_index: int,
    target_agent_index: int,
    input_agent_indices: list[int],
    seed: int,
    input_key: str,
) -> dict[str, np.ndarray]:
    """Measure target effects after removing a complete context agent.

    This is a counterfactual perturbation diagnostic, not a causal estimate:
    removing a person can create a context that was rare during training.
    """
    baseline = baseline_predictions[
        0, mode_index, target_agent_index
    ].detach()
    position_effects = []
    step_effects = []
    with torch.no_grad():
        for input_agent_index in input_agent_indices:
            modified = dict(batch)
            for key in (
                "context_mask",
                "prediction_mask",
                "target_mask",
            ):
                if key in batch:
                    modified[key] = batch[key].clone()
                    modified[key][0, input_agent_index] = False
            for key in ("past_valid_mask", "future_valid_mask"):
                if key in batch:
                    modified[key] = batch[key].clone()
                    modified[key][0, input_agent_index] = False
            prediction = _predict_relative(
                runtime,
                modified,
                modified[input_key],
                seed,
                input_key=input_key,
            )
            position_effect, step_effect = _target_counterfactual_effects(
                baseline,
                prediction[0, mode_index, target_agent_index],
            )
            position_effects.append(position_effect.detach().cpu().numpy())
            step_effects.append(step_effect.detach().cpu().numpy())
    empty = np.empty((0, baseline_predictions.shape[3]), dtype=np.float64)
    return {
        "position_m": (
            np.asarray(position_effects, dtype=np.float64)
            if position_effects
            else empty
        ),
        "step_displacement_m": (
            np.asarray(step_effects, dtype=np.float64)
            if step_effects
            else empty.copy()
        ),
    }


def _leave_one_agent_out_effects(
    runtime: Runtime,
    batch: dict[str, torch.Tensor],
    baseline_predictions: torch.Tensor,
    *,
    mode_index: int,
    target_agent_index: int,
    input_agent_indices: list[int],
    seed: int,
    input_key: str,
) -> np.ndarray:
    """Backward-compatible cumulative whole-agent removal effect."""

    return _leave_one_agent_out_target_effects(
        runtime,
        batch,
        baseline_predictions,
        mode_index=mode_index,
        target_agent_index=target_agent_index,
        input_agent_indices=input_agent_indices,
        seed=seed,
        input_key=input_key,
    )["position_m"]


def _leave_one_target_edge_out_effects(
    runtime: Runtime,
    batch: dict[str, torch.Tensor],
    baseline_predictions: torch.Tensor,
    *,
    mode_index: int,
    target_agent_index: int,
    input_agent_indices: list[int],
    seed: int,
    input_key: str,
    active_step_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Ablate ``sender -> target`` in one physical step at a time.

    Unlike whole-agent removal, the context encoder and global scene plan see
    exactly the original set of people. For every measured future step, the
    baseline and counterfactual rollouts are identical through ``t-1``. Only
    the recurrent social link into the selected target is disabled at ``t``;
    the effect extracted for that same step is therefore not contaminated by
    an edge removal in earlier rollout steps.
    """

    baseline = baseline_predictions[
        0, mode_index, target_agent_index
    ].detach()
    num_agents = int(baseline_predictions.shape[2])
    future_steps = int(baseline_predictions.shape[3])
    if active_step_mask is None:
        active_steps = np.ones((future_steps, num_agents), dtype=bool)
    else:
        active_steps = np.asarray(active_step_mask, dtype=bool)
        if active_steps.shape != (future_steps, num_agents):
            raise ValueError(
                "active_step_mask must have shape "
                f"{(future_steps, num_agents)}, got {active_steps.shape}"
            )
    position_effects = np.full(
        (len(input_agent_indices), future_steps), np.nan, dtype=np.float64
    )
    step_effects = np.full_like(position_effects, np.nan)
    with torch.no_grad():
        for row_index, input_agent_index in enumerate(input_agent_indices):
            if input_agent_index == target_agent_index:
                raise ValueError("the target cannot be its own ablated sender")
            for future_step in np.flatnonzero(
                active_steps[:, input_agent_index]
            ):
                modified = dict(batch)
                edge_mask = torch.ones(
                    (
                        baseline_predictions.shape[0],
                        future_steps,
                        num_agents,
                        num_agents,
                    ),
                    dtype=torch.bool,
                    device=baseline_predictions.device,
                )
                edge_mask[
                    0,
                    future_step,
                    target_agent_index,
                    input_agent_index,
                ] = False
                modified["social_edge_mask"] = edge_mask
                prediction = _predict_relative(
                    runtime,
                    modified,
                    modified[input_key],
                    seed,
                    input_key=input_key,
                )
                position_effect, step_effect = _target_counterfactual_effects(
                    baseline,
                    prediction[0, mode_index, target_agent_index],
                )
                position_effects[row_index, future_step] = (
                    position_effect[future_step].item()
                )
                step_effects[row_index, future_step] = (
                    step_effect[future_step].item()
                )

    return {
        "position_m": position_effects,
        "step_displacement_m": step_effects,
    }


def _analyse_sample(
    runtime: Runtime,
    sample_index: int,
    settings: dict[str, Any],
) -> dict[str, Any]:
    if not 0 <= sample_index < len(runtime.dataset):
        raise IndexError(
            f"Sample {sample_index} liegt ausserhalb des Splits (0..{len(runtime.dataset)-1})."
        )
    batch = _to_device(
        seq_collate_juelich([runtime.dataset[sample_index]]), runtime.device
    )
    input_key = (
        "past_traj"
        if bool(runtime.cfg.get("normalize_context", False))
        and "past_traj" in batch
        else "past_traj_original_scale"
    )
    input_tensor = batch[input_key].detach().clone().requires_grad_(True)
    seed = int(settings.get("random_seed", 42)) + sample_index
    decoder = getattr(runtime.model.model, "motion_decoder", None)
    capture_interactions = bool(
        settings.get("capture_interactions", False)
    ) and decoder is not None and hasattr(decoder, "capture_interactions")
    previous_capture = (
        bool(decoder.capture_interactions) if capture_interactions else False
    )
    if capture_interactions:
        decoder.capture_interactions = True
    try:
        predictions = _predict_relative(
            runtime,
            batch,
            input_tensor,
            seed,
            input_key=input_key,
        )
        interaction_trace = (
            decoder.last_interaction_trace
            if capture_interactions
            else None
        )
    finally:
        if capture_interactions:
            decoder.capture_interactions = previous_capture

    agent_index = int(settings.get("agent_index", 0))
    num_agents = predictions.shape[2]
    if not 0 <= agent_index < num_agents:
        raise IndexError(f"agent_index muss zwischen 0 und {num_agents - 1} liegen.")

    mode_indices, ade = _mode_indices(
        predictions,
        batch["fut_traj_original_scale"],
        agent_index,
        str(settings.get("mode", "best_ade")),
        int(settings.get("mode_index", 0)),
    )
    future_indices = _indices_from_setting(
        settings.get("future_steps", "all"), predictions.shape[3], "future_steps"
    )
    coordinate_indices = _coordinate_indices(str(settings.get("coordinates", "both")))
    method = str(settings.get("method", "gradient"))
    if method != "gradient":
        raise ValueError("Derzeit ist analysis.method: gradient implementiert.")

    per_step_saliency = _rms_jacobian_per_step(
        predictions,
        input_tensor,
        mode_indices,
        agent_index,
        future_indices,
        coordinate_indices,
    )
    # RMS over all requested output steps, exactly equivalent to computing one
    # aggregate RMS-Jacobian while retaining the temporal attribution tensor.
    saliency = per_step_saliency.square().mean(dim=0).sqrt()
    raw_saliency = saliency.detach().cpu().numpy()[0]  # [A, P, 6]
    raw_saliency_per_step = (
        per_step_saliency.detach().cpu().numpy()[:, 0]
    )  # [T,A,P,6]
    normalized_saliency = _normalize_saliency(
        raw_saliency, str(settings.get("normalization", "per_sample"))
    )
    normalized_saliency_per_step = _normalize_saliency(
        raw_saliency_per_step,
        str(settings.get("normalization", "per_sample")),
    )

    past, future_abs, predictions_abs = _to_absolute_frames(batch, predictions)

    result = {
        "sample_index": sample_index,
        "agent_index": agent_index,
        "mode_indices": mode_indices,
        "ade": ade,
        "future_indices": future_indices,
        "coordinate_indices": coordinate_indices,
        "past": past,
        "future": future_abs,
        "predictions": predictions_abs,
        "saliency_raw": raw_saliency,
        "saliency_normalized": normalized_saliency,
        "saliency_per_future_step_raw": raw_saliency_per_step,
        "saliency_per_future_step_normalized": (
            normalized_saliency_per_step
        ),
    }
    if interaction_trace is not None:
        result["interaction_trace"] = {
            key: value.detach().cpu().numpy()
            for key, value in interaction_trace.items()
        }
    return result


def _analyse_teacher_sample(
    runtime: Runtime,
    teacher: TeacherRuntime,
    sample_index: int,
    settings: dict[str, Any],
) -> dict[str, Any]:
    """Wie :func:`_analyse_sample`, aber mit dem Flow-Matching-Teacher.

    Nutzt dasselbe Analyse-Dataset wie der Student (``runtime.dataset``), da
    beide Modelle auf denselben vereinheitlichten Juelich-Daten laufen; nur
    die Vorhersage selbst kommt vom Teacher. Es gibt keine
    Gradienten-Saliency (siehe :class:`TeacherRuntime`), nur Vorhersage,
    Modus-Auswahl und ADE -- ausreichend fuer den Vektorfeld-Vergleich.
    """
    if not 0 <= sample_index < len(runtime.dataset):
        raise IndexError(
            f"Sample {sample_index} liegt ausserhalb des Splits (0..{len(runtime.dataset)-1})."
        )
    batch = _to_device(
        seq_collate_juelich([runtime.dataset[sample_index]]), teacher.device
    )
    seed = int(settings.get("random_seed", 42)) + sample_index
    predictions = _predict_teacher_relative(teacher, batch, seed)

    agent_index = int(settings.get("agent_index", 0))
    num_agents = predictions.shape[2]
    if not 0 <= agent_index < num_agents:
        raise IndexError(f"agent_index muss zwischen 0 und {num_agents - 1} liegen.")

    mode_indices, ade = _mode_indices(
        predictions,
        batch["fut_traj_original_scale"],
        agent_index,
        str(settings.get("mode", "best_ade")),
        int(settings.get("mode_index", 0)),
    )
    past, future_abs, predictions_abs = _to_absolute_frames(batch, predictions)

    return {
        "sample_index": sample_index,
        "agent_index": agent_index,
        "mode_indices": mode_indices,
        "ade": ade,
        "past": past,
        "future": future_abs,
        "predictions": predictions_abs,
    }
