"""Synchronized, source-backed visuals for one common three-model scene.

Only supplied predictions are rendered. The selected sample is fixed before
looking at ground truth; no oracle sample or invented missing trajectory is
used. Single-scene diagnostics are deliberately labelled as such.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image, ImageDraw, ImageFont


MODEL_KEYS = ("moflow", "gru", "spdiff")
MODEL_NAMES = {"moflow": "MoFlow", "gru": "Social-GRU", "spdiff": "SPDiff"}
MODEL_FILES = {"moflow": "moflow.gif", "gru": "social_gru.gif", "spdiff": "spdiff.gif"}
MODEL_COLORS = {"moflow": "#d96a21", "gru": "#2577b5", "spdiff": "#8c4bac"}


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _validate(scene, predictions, metadata):
    past = np.asarray(scene["past"], dtype=float)
    future = np.asarray(scene["future"], dtype=float)
    past_valid = np.asarray(scene["past_valid"], dtype=bool)
    future_valid = np.asarray(scene["future_valid"], dtype=bool)
    target_mask = np.asarray(scene["target_mask"], dtype=bool)
    ids = np.asarray(scene["agent_ids"])
    if past.ndim != 3 or past.shape[-1] != 2 or min(past.shape[:2]) < 1:
        raise ValueError("past must be [A,P,2] with agents and observations")
    agents = past.shape[0]
    if future.ndim != 3 or future.shape[0] != agents or future.shape[-1] != 2 or future.shape[1] < 1:
        raise ValueError("future must be [A,H,2]")
    if past_valid.shape != past.shape[:2] or future_valid.shape != future.shape[:2]:
        raise ValueError("Observation/future validity has the wrong shape")
    if target_mask.shape != (agents,) or ids.shape != (agents,):
        raise ValueError("Agent IDs and strict target mask must be [A]")
    if len(set(ids.tolist())) != agents:
        raise ValueError("Agent IDs must be unique")
    if not past_valid[:, -1].all():
        raise ValueError("Each start-anchor person needs a valid last observation")
    if (target_mask & ~(past_valid.all(-1) & future_valid.all(-1))).any():
        raise ValueError("Strict target mask includes an incomplete trajectory")
    if not np.isfinite(past[past_valid]).all() or not np.isfinite(future[future_valid]).all():
        raise ValueError("Valid positions must be finite")
    target = int(scene["target_index"])
    dt = float(scene["dt"])
    if not 0 <= target < agents or not np.isfinite(dt) or dt <= 0:
        raise ValueError("Invalid target index or dt")
    fixed_index = int(metadata.get("fixed_index", 0))
    if fixed_index < 0:
        raise ValueError("fixed_index must be nonnegative")
    if set(predictions) != set(MODEL_KEYS):
        raise ValueError("Expected exactly the models moflow, gru and spdiff")
    arrays, selected = {}, {}
    for key in MODEL_KEYS:
        array = np.asarray(predictions[key], dtype=float)
        if array.ndim != 4 or array.shape[1:] != future.shape or array.shape[0] < 1:
            raise ValueError(f"{key} predictions must be [K,A,H,2]")
        if not np.isfinite(array).all():
            raise ValueError(f"{key} predictions contain non-finite coordinates")
        index = 0 if key == "gru" and array.shape[0] == 1 else fixed_index
        if index >= array.shape[0]:
            raise ValueError(f"fixed_index outside {key} sample bank")
        arrays[key], selected[key] = array, index
    clean = {**scene, "past": np.where(past_valid[..., None], past, np.nan),
             "future": np.where(future_valid[..., None], future, np.nan),
             "past_valid": past_valid, "future_valid": future_valid,
             "target_mask": target_mask, "agent_ids": ids,
             "target_index": target, "dt": dt}
    return clean, arrays, selected


def _bounds(points, margin=.7, min_span=(1., 1.)):
    points = np.concatenate([np.asarray(part).reshape(-1, 2) for part in points])
    points = points[np.isfinite(points).all(-1)]
    low, high = points.min(0), points.max(0)
    span = np.maximum(high - low, np.asarray(min_span))
    center = .5 * (low + high)
    low, high = center - .5 * span, center + .5 * span
    padding = np.maximum(span * .08, margin)
    return [float(low[0] - padding[0]), float(high[0] + padding[0]),
            float(low[1] - padding[1]), float(high[1] + padding[1])]


def _viewport(scene, predictions, selected, metadata):
    configured = metadata.get("view_bounds")
    if configured is not None:
        values = np.asarray(configured, dtype=float)
        if values.shape != (4,) or not np.isfinite(values).all() or values[0] >= values[1] or values[2] >= values[3]:
            raise ValueError("view_bounds must be [xmin,xmax,ymin,ymax]")
        return values.tolist()
    target = scene["target_index"]
    anchor = scene["past"][:, -1]
    sender_ids = metadata.get("measured_sender_ids", [])
    if sender_ids:
        neighbours = np.isin(scene["agent_ids"], sender_ids)
    else:
        neighbours = np.linalg.norm(anchor - anchor[target], axis=-1) <= 3.0
    # Censored neighbours can drift far outside the corridor. Their later
    # extrapolations must not shrink the actual comparison target to a dot.
    return _bounds([scene["past"][target], scene["future"][target], anchor[neighbours],
                    *[predictions[key][selected[key], target] for key in MODEL_KEYS]],
                   margin=.5, min_span=(5., 4.))


def _style_axis(axis, bounds):
    axis.set(xlim=bounds[:2], ylim=bounds[2:], xlabel="x [m]", ylabel="y [m]")
    axis.set_aspect("equal", adjustable="box")
    axis.grid(color="0.91", linewidth=.6)
    axis.tick_params(labelsize=8)


def _path(axis, points, valid=None, **kwargs):
    """NaNs preserve actual gaps rather than connecting missing samples."""
    values = np.array(points, dtype=float, copy=True)
    if valid is not None:
        values[~np.asarray(valid, dtype=bool)] = np.nan
    axis.plot(values[:, 0], values[:, 1], **kwargs)


def _preview(metadata):
    labels = metadata.get("run_labels", {})
    return bool(metadata.get("preview")) or any(
        "smoke" in str(value).lower() or "pilot" in str(value).lower()
        for value in labels.values()
    )


def _caption(scene, metadata):
    name = str(metadata.get("recording_name", "Szene"))
    split = str(metadata.get("split", "?"))
    index = metadata.get("scene_index", "?")
    target_id = scene["agent_ids"][scene["target_index"]]
    return f"{split} · {name} · Szene {index} · Ziel-ID {target_id}"


def _velocity_acceleration(path, anchor, past_velocity, dt):
    velocities = np.diff(np.concatenate((anchor[None], path), axis=0), axis=0) / dt
    previous = np.concatenate((past_velocity[None], velocities[:-1]), axis=0)
    acceleration = (velocities - previous) / dt
    return np.linalg.norm(velocities, axis=-1), np.linalg.norm(acceleration, axis=-1)


def comparison_metrics(scene, predictions, selected):
    """Descriptive quantities for this scene only, no oracle sample selection."""
    target, dt = scene["target_index"], scene["dt"]
    past, future = scene["past"], scene["future"]
    observed, strict = scene["future_valid"], scene["target_mask"]
    horizon = future.shape[1]
    if past.shape[1] > 1 and scene["past_valid"][target, -2:].all():
        past_velocity = (past[target, -1] - past[target, -2]) / dt
    else:
        past_velocity = np.full(2, np.nan)
    gt_speed, gt_acc = _velocity_acceleration(future[target], past[target, -1], past_velocity, dt)
    metrics = {}
    for key in MODEL_KEYS:
        samples = predictions[key]
        fixed = samples[selected[key]]
        mean = samples.mean(0)
        errors = np.linalg.norm(samples - future[None], axis=-1)
        fixed_errors = errors[selected[key]]
        mean_errors = np.linalg.norm(mean - future, axis=-1)
        target_error = fixed_errors[target]
        cohort = fixed_errors[strict].mean(0) if strict.any() else np.full(horizon, np.nan)
        spread = np.sqrt(np.square(samples[:, target] - mean[None, target]).sum(-1).mean(0))
        speed, acceleration = _velocity_acceleration(fixed[target], past[target, -1], past_velocity, dt)
        measured = int(observed[target].sum())
        metrics[key] = {
            "num_samples": int(samples.shape[0]), "selected_index": selected[key],
            "target_observed_points": measured,
            "target_ADE_observed_m": float(np.nanmean(target_error)) if measured else None,
            "target_FDE_m": float(target_error[-1]) if observed[target, -1] else None,
            "strict_num_agents": int(strict.sum()),
            "strict_ADE_m": float(fixed_errors[strict].mean()) if strict.any() else None,
            "strict_FDE_m": float(fixed_errors[strict, -1].mean()) if strict.any() else None,
            "target_error_m": target_error,
            "strict_cohort_error_m": cohort,
            "target_mean_error_m": mean_errors[target],
            "target_average_sample_error_m": errors[:, target].mean(0),
            "target_sample_spread_rms_m": spread,
            "target_speed_mps": speed, "target_acceleration_mps2": acceleration,
        }
    return {"scope": "Einzelszene, keine globale Rangfolge", "time_s": np.arange(1, horizon + 1) * dt,
            "target_agent_id": int(scene["agent_ids"][target]),
            "gt_target_speed_mps": gt_speed, "gt_target_acceleration_mps2": gt_acc,
            "models": metrics}


def _influence(scene, metadata):
    provided = metadata.get("influence")
    if not provided:
        return None, None
    agents, horizon = scene["future"].shape[:2]
    output = {}
    maxima = []
    for key in MODEL_KEYS:
        value = provided.get(key)
        if value is None:
            raise ValueError("Influence comparison requires all three models")
        effects = np.asarray(value["effect_m"], dtype=float)
        measured = np.asarray(value["measured_mask"], dtype=bool)
        if effects.shape != (horizon, agents) or measured.shape != effects.shape:
            raise ValueError("Influence effects and measured_mask must be [H,A]")
        if not np.isfinite(effects[measured]).all() or (effects[measured] < 0).any():
            raise ValueError("Measured influence magnitudes must be finite and nonnegative")
        effects = np.where(measured, effects, np.nan)
        effects[:, scene["target_index"]] = np.nan
        output[key] = effects
        maxima.extend(effects[np.isfinite(effects)].tolist())
    return output, max(max(maxima, default=0.0), 1e-6)


def _frame(scene, prediction, model_key, metadata, index, step, bounds, effects, effect_scale, dpi):
    target = scene["target_index"]
    past, future, dt = scene["past"], scene["future"], scene["dt"]
    horizon = future.shape[1]
    fig, axis = plt.subplots(figsize=(5.3, 6.2), dpi=dpi)
    fig.subplots_adjust(left=.14, right=.96, top=.83, bottom=.30 if effects is not None else .20)
    for agent in range(len(past)):
        if agent == target:
            continue
        _path(axis, past[agent], color="0.65", alpha=.13, lw=.5)
        context_path = np.concatenate((past[agent, -1:], prediction[agent, :step + 1]), axis=0)
        _path(axis, context_path, color="0.55", alpha=.18, lw=.55)
    positions = prediction[:, step]
    axis.scatter(positions[:, 0], positions[:, 1], s=10, color="0.64", alpha=.3, linewidths=0, zorder=3)
    if effects is not None:
        starts = past[:, -1] if step == 0 else prediction[:, step - 1]
        measured = np.flatnonzero(np.isfinite(effects[step]))
        norm = Normalize(0, 100 * effect_scale)
        cmap = plt.get_cmap("magma")
        for rank, sender in enumerate(measured):
            value = 100 * effects[step, sender]
            colour = cmap(norm(value))
            axis.annotate("", xy=starts[target], xytext=starts[sender],
                          arrowprops={"arrowstyle": "-|>", "color": colour, "alpha": .9,
                                      "lw": 1.4 + 1.8 * value / (100 * effect_scale),
                                      "mutation_scale": 13, "shrinkA": 7, "shrinkB": 9,
                                      "connectionstyle": f"arc3,rad={.16 if rank % 2 else -.16}"},
                          zorder=9)
            axis.scatter(*starts[sender], color=colour, edgecolor="black", lw=.8, s=85, zorder=10)
            if value == 0:
                number = "0 cm"
            elif value >= .1:
                number = f"{value:.3f} cm"
            elif value >= .001:
                number = f"{10 * value:.3f} mm"
            else:
                number = f"{10000 * value:.1f} µm"
            axis.annotate(f"ID {scene['agent_ids'][sender]}\nΔ {number}", starts[sender],
                          xytext=(9, 18 if rank % 2 else -30), textcoords="offset points",
                          fontsize=8, fontweight="bold", color="#222222",
                          bbox={"boxstyle": "round,pad=.3", "fc": "white", "ec": colour, "alpha": .95},
                          arrowprops={"arrowstyle": "-", "color": colour}, zorder=12)
        axis.scatter(*starts[target], s=85, facecolor="white", edgecolor="#111111", lw=1.4, zorder=10)
    _path(axis, past[target], color="#222222", marker="o", ms=2.6, lw=1.5, zorder=5)
    _path(axis, np.concatenate((past[target, -1:], future[target, :step + 1])),
          color="#258344", lw=2, marker="o", ms=3, zorder=6)
    selected_path = np.concatenate((past[target, -1:], prediction[target, :step + 1]))
    _path(axis, selected_path, color=MODEL_COLORS[model_key], lw=2.3, marker="o", ms=3.5, zorder=7)
    axis.scatter(*prediction[target, step], s=64, color=MODEL_COLORS[model_key], edgecolor="white", lw=.8, zorder=8)
    axis.annotate(f"Ziel {scene['agent_ids'][target]}", prediction[target, step], xytext=(8, 8),
                  textcoords="offset points", fontsize=8, fontweight="bold", zorder=13,
                  bbox={"facecolor": "white", "edgecolor": "none", "alpha": .8, "pad": 1})
    _style_axis(axis, bounds)
    label = str(metadata.get("run_labels", {}).get(model_key, ""))
    title = f"{MODEL_NAMES[model_key]} · {'deterministisch' if model_key == 'gru' else f'Sample {index}'}"
    if effects is not None:
        title += " · Nachbareffekt"
    fig.suptitle(title, fontsize=12, color=MODEL_COLORS[model_key], fontweight="bold", y=.975)
    axis.set_title(f"Schritt {step + 1}/{horizon} · t = {(step + 1) * dt:.1f} s", fontsize=10, pad=8)
    if label:
        fig.text(.5, .922, label[:70], ha="center", fontsize=7, color="0.35")
    if effects is not None:
        measured_count = len(metadata.get("measured_sender_ids", [])) or int(np.isfinite(effects).any(0).sum())
        fig.text(.5, .897, f"Nur {measured_count} gemeinsame Sender untersucht · gleiche Effekt-Farbskala",
                 ha="center", fontsize=6.8, color="0.35")
    legend = [Line2D([], [], color="#222222", lw=1.8, label="Beobachtung"),
              Line2D([], [], color="#258344", lw=1.8, label="Gemessene Zukunft"),
              Line2D([], [], color=MODEL_COLORS[model_key], lw=1.8, label="Vorhersage")]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.5, .06), ncol=3, fontsize=7.3,
               handlelength=1.4, columnspacing=.9, frameon=False)
    if effects is not None:
        color_axis = fig.add_axes([.22, .195, .58, .018])
        fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 100 * effect_scale), cmap="magma"), cax=color_axis,
                     orientation="horizontal", label="Änderung nächster Bewegung [cm]")
        color_axis.tick_params(labelsize=6)
        color_axis.xaxis.label.set_size(7)
        fig.text(.5, .115, "Pfeile: geprüfte Sender→Ziel-Kanten · Δ: Änderung des Zielschritts",
                 ha="center", fontsize=6.8, color="0.35")
    fig.text(.5, .025, "VORSCHAU / SMOKE – keine Ergebnisrangfolge" if _preview(metadata)
             else "Einzelszene · fester Pfad ohne Blick auf die Zukunft", ha="center", fontsize=7,
             color="#a13b2b" if _preview(metadata) else "0.35")
    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return Image.fromarray(rgb)


def _triptych(frames, caption, step, total, dt, preview):
    width, height = frames[0].size
    banner = 58
    combined = Image.new("RGB", (3 * width, height + banner), "white")
    for index, frame in enumerate(frames):
        combined.paste(frame, (index * width, banner))
    draw = ImageDraw.Draw(combined)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 17)
        small = ImageFont.truetype("DejaVuSans.ttf", 13)
    except OSError:
        font = small = ImageFont.load_default()
    draw.text((14, 6), caption, fill="#222222", font=font)
    summary = f"Schritt {step + 1}/{total} · {(step + 1) * dt:.1f} s · gleicher Raum- und Zeitmaßstab"
    if preview:
        summary += " · VORSCHAU / SMOKE"
    draw.text((14, 31), summary, fill="#555555", font=small)
    for x in (width, 2 * width):
        draw.line([(x, banner), (x, height + banner)], fill="#cccccc")
    return combined


def _save_gif(path, frames, duration_ms):
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=[duration_ms] * len(frames),
                   loop=0, optimize=False, disposal=2)


def _figure_title(fig, text, metadata):
    fig.suptitle(text + (" · VORSCHAU / SMOKE" if _preview(metadata) else ""), fontsize=12)
    fig.text(.5, .012, "Einzelszene, keine globale Rangfolge", ha="center", fontsize=8, color="0.4")


def _trajectories(scene, predictions, selected, metadata, path):
    target = scene["target_index"]
    bounds = _bounds([scene["past"][target], scene["future"][target],
                      *[values[:, target] for values in predictions.values()]], margin=.5)
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.5))
    for key, axis in zip(MODEL_KEYS, axes):
        samples = predictions[key][:, target]
        anchor = scene["past"][target, -1:]
        colour = MODEL_COLORS[key]
        for sample in samples:
            _path(axis, np.concatenate((anchor, sample)), color=colour, alpha=.17, lw=.8)
        _path(axis, scene["past"][target], color="0.15", lw=1.6, label="Beobachtung")
        _path(axis, np.concatenate((anchor, scene["future"][target])), color="#258344", lw=2,
              label="Gemessene Zukunft")
        _path(axis, np.concatenate((anchor, samples[selected[key]])), color=colour, lw=2,
              label="Fester Pfad")
        _path(axis, np.concatenate((anchor, samples.mean(0))), color=colour, lw=1.6, ls="--",
              label="Sample-Mittel")
        _style_axis(axis, bounds)
        axis.set_title(f"{MODEL_NAMES[key]} · K={len(samples)}", fontsize=11)
    axes[0].legend(fontsize=8, loc="best")
    _figure_title(fig, f"Ziel-ID {scene['agent_ids'][target]} · Zukunftsverteilungen", metadata)
    fig.tight_layout(rect=(0, .04, 1, .93))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _errors(report, metadata, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharex=True)
    time = report["time_s"]
    for key in MODEL_KEYS:
        model = report["models"][key]
        axes[0].plot(time, model["target_error_m"], color=MODEL_COLORS[key], marker=".", label=MODEL_NAMES[key])
        axes[1].plot(time, model["strict_cohort_error_m"], color=MODEL_COLORS[key], marker=".", label=MODEL_NAMES[key])
    axes[0].set_title(f"Zielperson ID {report['target_agent_id']} · echte Zukunftspunkte", fontsize=10)
    count = report["models"]["gru"]["strict_num_agents"]
    axes[1].set_title(f"Szenenmittel · {count} strikte Zielpersonen", fontsize=10)
    if count == 0:
        axes[1].text(.5, .5, "Keine strikten Zielpersonen", ha="center", transform=axes[1].transAxes)
    for axis in axes:
        axis.set(xlabel="Vorhersagezeit [s]", ylabel="Positionsfehler [m]")
        axis.grid(alpha=.2)
        axis.legend(fontsize=8)
    _figure_title(fig, "Fehler des vorab festgelegten Pfads", metadata)
    fig.tight_layout(rect=(0, .04, 1, .92))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _kinematics_plot(report, metadata, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharex=True)
    time = report["time_s"]
    for key in MODEL_KEYS:
        model = report["models"][key]
        axes[0].plot(time, model["target_speed_mps"], color=MODEL_COLORS[key], label=MODEL_NAMES[key])
        axes[1].plot(time, model["target_acceleration_mps2"], color=MODEL_COLORS[key], label=MODEL_NAMES[key])
    axes[0].plot(time, report["gt_target_speed_mps"], color="#258344", ls="--", label="Gemessene Zukunft")
    axes[1].plot(time, report["gt_target_acceleration_mps2"], color="#258344", ls="--", label="Gemessene Zukunft")
    axes[0].set(ylabel="Geschwindigkeit [m/s]", title="Betrag der Schrittgeschwindigkeit")
    axes[1].set(ylabel="Beschleunigung [m/s²]", title="Betrag der Geschwindigkeitsänderung")
    for axis in axes:
        axis.set_xlabel("Vorhersagezeit [s]")
        axis.grid(alpha=.2)
        axis.legend(fontsize=8)
    _figure_title(fig, f"Bewegung der Zielperson ID {report['target_agent_id']}", metadata)
    fig.tight_layout(rect=(0, .04, 1, .92))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _spread_plot(report, metadata, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharex=True)
    time = report["time_s"]
    for key in MODEL_KEYS:
        model = report["models"][key]
        label = MODEL_NAMES[key] + (" · deterministisch" if model["num_samples"] == 1 else f" · K={model['num_samples']}")
        axes[0].plot(time, model["target_sample_spread_rms_m"], color=MODEL_COLORS[key], label=label)
        axes[1].plot(time, model["target_mean_error_m"], color=MODEL_COLORS[key], label=MODEL_NAMES[key])
    axes[0].set(title="Empirische Streuung der K Pfade um ihr Mittel", ylabel="RMS-Abstand [m] · Nenner K")
    axes[1].set(title="Fehler der Mittelwert-Trajektorie", ylabel="Positionsfehler [m]")
    for axis in axes:
        axis.set_xlabel("Vorhersagezeit [s]")
        axis.grid(alpha=.2)
        axis.legend(fontsize=8)
    _figure_title(fig, "Deskriptive Streuung und Fehler · keine Konfidenzintervalle", metadata)
    fig.tight_layout(rect=(0, .04, 1, .92))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _influence_plot(scene, effects, scale, metadata, path):
    scores = np.zeros(len(scene["agent_ids"]))
    for values in effects.values():
        safe = np.where(np.isfinite(values), values, 0)
        scores = np.maximum(scores, safe.max(0))
    measured = np.zeros(len(scene["agent_ids"]), dtype=bool)
    for values in effects.values():
        measured |= np.isfinite(values).any(0)
    senders = np.flatnonzero(measured)
    senders = senders[np.lexsort((scene["agent_ids"][senders], -scores[senders]))][:10]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), sharey=True)
    cmap = plt.get_cmap("magma").with_extremes(bad="#dddddd")
    image = None
    horizon = scene["future"].shape[1]
    for key, axis in zip(MODEL_KEYS, axes):
        if len(senders):
            image = axis.imshow(np.ma.masked_invalid(100 * effects[key][:, senders].T), aspect="auto", origin="upper",
                                cmap=cmap, vmin=0, vmax=100 * scale)
            axis.set_yticks(range(len(senders)), [str(scene["agent_ids"][value]) for value in senders])
        else:
            axis.text(.5, .5, "Keine Nachbarperson", ha="center", transform=axis.transAxes)
        ticks = np.arange(horizon)[::max(1, horizon // 6)]
        axis.set_xticks(ticks, [f"{(value + 1) * scene['dt']:.1f}" for value in ticks])
        axis.set(xlabel="Vorhersagezeit [s]", title=MODEL_NAMES[key])
    axes[0].set_ylabel("Sender-ID · gemessene Kanten" + (" (Top 10)" if measured.sum() > 10 else ""))
    _figure_title(fig, "Nachbareffekt auf die nächste Bewegung · gemeinsame Skala", metadata)
    fig.subplots_adjust(left=.07, right=.88, top=.82, bottom=.23, wspace=.13)
    if image is not None:
        color_axis = fig.add_axes([.90, .23, .017, .57])
        fig.colorbar(image, cax=color_axis, label="Änderung nächster Bewegung [cm]")
    fig.text(.5, .08, "Grau: nicht gemessen · Eingriff misst Modellabhängigkeit, keine menschliche Kausalität",
             ha="center", fontsize=8, color="0.4")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def render_comparison(scene: dict, predictions: dict[str, np.ndarray], metadata: dict,
                      output_dir: Path, *, duration_ms=700, dpi=100) -> dict[str, str]:
    """Render supplied sample banks into synchronized GIFs and diagnostics.

    All animations use one fixed scene sample per model, common axes and the
    same frame count/durations. ``metadata['preview']`` visibly marks technical
    previews. Output folders are never reused.
    """
    if int(duration_ms) != duration_ms or duration_ms < 10 or duration_ms % 10:
        raise ValueError("duration_ms must be a positive multiple of 10 ms")
    if not isinstance(dpi, (int, float)) or not np.isfinite(dpi) or dpi < 30:
        raise ValueError("dpi must be finite and at least 30")
    scene, arrays, selected = _validate(scene, predictions, metadata)
    bounds = _viewport(scene, arrays, selected, metadata)
    influence, scale = _influence(scene, metadata)
    report = comparison_metrics(scene, arrays, selected)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    steps_dir = output_dir / "schritte"
    steps_dir.mkdir()
    horizon = scene["future"].shape[1]
    frames = {key: [] for key in MODEL_KEYS}
    combined = []
    artifacts: dict[str, str] = {}
    for step in range(horizon):
        panels = []
        for key in MODEL_KEYS:
            image = _frame(scene, arrays[key][selected[key]], key, metadata, selected[key], step, bounds,
                           influence[key] if influence is not None else None, scale, dpi)
            frames[key].append(image)
            panels.append(image)
        triptych = _triptych(panels, _caption(scene, metadata), step, horizon, scene["dt"], _preview(metadata))
        triptych.save(steps_dir / f"schritt_{step + 1:02d}.png")
        combined.append(triptych)
    for key in MODEL_KEYS:
        path = output_dir / MODEL_FILES[key]
        _save_gif(path, frames[key], int(duration_ms))
        artifacts[key] = str(path)
    triptych_path = output_dir / "vergleich_3_modelle.gif"
    _save_gif(triptych_path, combined, int(duration_ms))
    artifacts["comparison"] = str(triptych_path)
    figures = {"trajectories": ("trajectories.png", lambda path: _trajectories(scene, arrays, selected, metadata, path)),
               "errors": ("fehler_je_schritt.png", lambda path: _errors(report, metadata, path)),
               "kinematics": ("kinematik.png", lambda path: _kinematics_plot(report, metadata, path)),
               "spread": ("streuung.png", lambda path: _spread_plot(report, metadata, path))}
    for key, (filename, draw) in figures.items():
        path = output_dir / filename
        draw(path)
        artifacts[key] = str(path)
    if influence is not None:
        path = output_dir / "nachbareinfluss.png"
        _influence_plot(scene, influence, scale, metadata, path)
        artifacts["influence"] = str(path)
    report.update(metadata={key: value for key, value in metadata.items() if key != "influence"},
                  view_bounds_m=bounds, shared_axes=True, animation_frames=horizon,
                  camera_scope="Explicit common bounds" if metadata.get("view_bounds") is not None else
                  "Common target focus including target past/GT/fixed predictions and observed neighbour anchors; distant agents may be clipped",
                  duration_ms=int(duration_ms), preview=_preview(metadata),
                  sampling_rule="Fixed sample index supplied before inspecting GT; GRU has one deterministic path",
                  influence_common_scale_max_cm=100 * scale if scale is not None else None,
                  limitations=[*metadata.get("limitations", []),
                               "Single scene; population ADE/FDE must come from a separate full-split comparison.",
                               "Sample mean is not a generated path and may be physically implausible.",
                               "Missing GT breaks curves; FDE is absent if the final GT point is unavailable.",
                               "Empirical RMS spread uses denominator K and is descriptive, not an unbiased variance estimate or a confidence interval."])
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(_jsonable(report), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    artifacts["metrics"] = str(metrics_path)
    csv_path = output_dir / "per_step.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        columns = ["model", "step", "time_s", "target_error_m", "strict_cohort_error_m",
                   "target_mean_error_m", "target_sample_spread_rms_m", "target_speed_mps", "target_acceleration_mps2"]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for key in MODEL_KEYS:
            values = report["models"][key]
            for step, time in enumerate(report["time_s"]):
                row = {"model": key, "step": step + 1, "time_s": float(time)}
                row.update({name: _jsonable(values[name][step]) for name in columns[3:]})
                writer.writerow(row)
    artifacts["per_step"] = str(csv_path)
    return artifacts
