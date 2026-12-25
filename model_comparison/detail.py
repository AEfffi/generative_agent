"""Detailed, paired neighbour effects with explicit units and visual scaling.

All edge widths/colours use the same scale across models. Logarithmic bars
make tiny positive effects legible without changing their stored magnitude.
Arrows in the scene describe the tested directed edge, not a force vector.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import LogLocator, NullFormatter
import numpy as np
from PIL import Image

from .render import MODEL_COLORS, MODEL_KEYS, MODEL_NAMES, _caption, _jsonable, _preview, _validate


def effect_text(value_m: float) -> str:
    """Readable absolute magnitude, preserving very small measured effects."""
    if not np.isfinite(value_m):
        return "nicht gemessen"
    if value_m == 0:
        return "0"
    magnitude = abs(value_m)
    if magnitude >= .01:
        return f"{value_m * 100:.3g} cm"
    if magnitude >= .0001:
        return f"{value_m * 1000:.3g} mm"
    if magnitude >= 1e-7:
        return f"{value_m * 1e6:.3g} µm"
    return f"{value_m:.2e} m"


def effect_percent(effect_m: float, movement_m: float) -> float | None:
    if not np.isfinite(effect_m) or not np.isfinite(movement_m) or movement_m <= 1e-12:
        return None
    return 100 * effect_m / movement_m


def amplification_factor(max_effect_m: float) -> float:
    """One global power-of-ten factor, aiming for <=20 cm display delta."""
    if max_effect_m <= 0 or not np.isfinite(max_effect_m):
        return 1.0
    return float(10 ** np.clip(math.floor(math.log10(.2 / max_effect_m)), 0, 6))


def _effects(scene, metadata):
    if not metadata.get("influence"):
        raise ValueError("Detailed neighbour effects require measured influence data")
    horizon, agents = scene["future"].shape[1], len(scene["agent_ids"])
    output, union, positives = {}, np.zeros(agents, dtype=bool), []
    for key in MODEL_KEYS:
        supplied = metadata["influence"].get(key)
        if supplied is None:
            raise ValueError("Detailed comparison requires influence data for all three models")
        mask = np.asarray(supplied["measured_mask"], dtype=bool).copy()
        value = np.asarray(supplied["effect_m"], dtype=float).copy()
        if value.shape != (horizon, agents) or mask.shape != value.shape:
            raise ValueError("Influence values/masks must be [H,A]")
        if not np.isfinite(value[mask]).all() or (value[mask] < 0).any():
            raise ValueError("Measured effects must be finite and nonnegative")
        mask[:, scene["target_index"]] = False
        value[~mask] = np.nan
        vector = None
        if supplied.get("effect_vector_m") is not None:
            vector = np.asarray(supplied["effect_vector_m"], dtype=float).copy()
            if vector.shape != (horizon, agents, 2):
                raise ValueError("Effect vectors must be [H,A,2]")
            # Missing directions are permissible for legacy magnitude-only
            # MoFlow exports. Never infer a direction from an effect norm.
            vector[~mask] = np.nan
            known = mask & np.isfinite(vector).all(-1)
            if known.any() and not np.allclose(np.linalg.norm(vector[known], axis=-1), value[known],
                                               atol=2e-6, rtol=2e-3):
                raise ValueError("Stored effect vectors disagree with their magnitudes")
        output[key] = {"value": value, "mask": mask, "vector": vector}
        union |= mask.any(0)
        positives.extend(value[mask & (value > 0)].tolist())
    senders = np.flatnonzero(union)
    senders = senders[np.argsort(scene["agent_ids"][senders], kind="stable")]
    if not len(senders):
        raise ValueError("No neighbour edge was measured")
    low = 10 ** math.floor(math.log10(min(positives))) / 2 if positives else 1e-7
    maximum = max(positives, default=0.0)
    high = max(maximum * 2, low * 100)
    return output, senders, float(low), float(high), float(maximum)


def _shared_bounds(scene, predictions, selected, senders):
    actors = np.r_[scene["target_index"], senders]
    parts = [scene["past"][actors, -1]]
    for key in MODEL_KEYS:
        trajectory = predictions[key][selected[key]]
        # One union over all physical steps and all three models fixes the
        # camera in space and time while ignoring unrelated extrapolations.
        parts.append(trajectory[actors].reshape(-1, 2))
    points = np.concatenate(parts)
    low, high = points.min(0), points.max(0)
    center = (low + high) / 2
    span = np.maximum(high - low + .9, [3., 2.6])
    return [center[0] - span[0] / 2, center[0] + span[0] / 2,
            center[1] - span[1] / 2, center[1] + span[1] / 2]


def _edge_scene(axis, scene, trajectory, effect, senders, step, bounds, norm, key):
    target = scene["target_index"]
    start = scene["past"][:, -1] if step == 0 else trajectory[:, step - 1]
    axis.scatter(*start.T, s=12, color="0.65", alpha=.18, zorder=1)
    target_start, target_next = start[target], trajectory[target, step]
    history = np.concatenate((scene["past"][target, -1:], trajectory[target, :step + 1]))
    axis.plot(*history.T, color=MODEL_COLORS[key], alpha=.5, lw=1.4, zorder=3)
    cmap = plt.get_cmap("plasma")
    for rank, sender in enumerate(senders, 1):
        value = effect["value"][step, sender]
        measured = effect["mask"][step, sender]
        colour = cmap(norm(max(value, norm.vmin))) if measured and value > 0 else "#888888"
        # Always draw tested edges boldly, including zero and tiny effects;
        # magnitude is conveyed by shared colour plus an exact numeric label.
        axis.annotate("", xy=target_start, xytext=start[sender],
                      arrowprops={"arrowstyle": "-|>", "color": colour, "lw": 2.4,
                                  "mutation_scale": 16, "shrinkA": 13, "shrinkB": 13,
                                  "linestyle": "-" if measured else ":"}, zorder=5)
        axis.scatter(*start[sender], s=200, color=colour, edgecolor="black", lw=.9, zorder=6)
        axis.text(*start[sender], str(rank), ha="center", va="center", fontsize=9,
                  color="white", fontweight="bold", zorder=7)
        # Stable labels in the spare upper scene area avoid obscuring the
        # tightly packed target and neighbouring markers.
        side = (rank - 1) % 2
        row = (rank - 1) // 2
        label_position = (.025 if side == 0 else .975, .96 - .16 * row)
        axis.annotate(f"{rank}: ID {scene['agent_ids'][sender]}\n{effect_text(value)}",
                      start[sender], xytext=label_position, textcoords="axes fraction", fontsize=9,
                      ha="left" if side == 0 else "right", va="top",
                      arrowprops={"arrowstyle": "-", "color": "0.5", "lw": .7},
                      bbox={"facecolor": "white", "alpha": .95, "edgecolor": "0.8", "pad": 2}, zorder=8)
    axis.scatter(*target_start, marker="*", s=290, color=MODEL_COLORS[key],
                 edgecolor="black", lw=.8, zorder=9)
    axis.annotate(f"Ziel ID {scene['agent_ids'][target]}", target_start, xytext=(.97, .04),
                  textcoords="axes fraction", ha="right", va="bottom", fontsize=10, fontweight="bold",
                  arrowprops={"arrowstyle": "-", "color": "0.25", "lw": .8},
                  bbox={"facecolor": "white", "alpha": .9, "edgecolor": "none", "pad": 2}, zorder=10)
    axis.annotate("", xy=target_next, xytext=target_start,
                  arrowprops={"arrowstyle": "->", "color": MODEL_COLORS[key], "lw": 2.2}, zorder=8)
    axis.set(xlim=bounds[:2], ylim=bounds[2:], xlabel="x [m]", ylabel="y [m]")
    axis.set_aspect("equal", adjustable="box")
    axis.grid(alpha=.18)
    axis.tick_params(labelsize=9)
    maximum = np.nanmax(effect["value"])
    axis.set_title(f"{MODEL_NAMES[key]}\nMaximal gemessen: {effect_text(maximum)}", fontsize=12,
                   color=MODEL_COLORS[key], fontweight="bold", pad=10)


def _bars(axis, scene, effect, senders, step, low, high):
    values = effect["value"][step, senders]
    y = np.arange(len(senders))
    for index, value in enumerate(values):
        if not np.isfinite(value):
            axis.text(low * 1.1, index, "nicht gemessen", va="center", fontsize=9, color="0.5")
        elif value == 0:
            axis.scatter([low], [index], marker="|", s=110, color="black")
            axis.text(low * 1.4, index, "0 (gemessen)", va="center", fontsize=9)
        else:
            axis.barh(index, value - low, left=low, height=.43, color="#536b91")
            axis.text(min(value * 1.2, high / 1.05), index, effect_text(value), va="center", fontsize=9,
                      bbox={"facecolor": "white", "alpha": .85, "edgecolor": "none", "pad": 1})
    axis.set_xscale("log")
    axis.set_xlim(low, high)
    axis.set_yticks(y, [f"{rank + 1}: ID {scene['agent_ids'][sender]}" for rank, sender in enumerate(senders)])
    axis.set_ylim(len(senders) - .5, -.5)
    axis.xaxis.set_major_locator(LogLocator(base=10, numticks=6))
    axis.xaxis.set_minor_formatter(NullFormatter())
    axis.tick_params(labelsize=8)
    axis.grid(axis="x", which="major", alpha=.25)
    axis.set_xlabel("Effekt [m] · gemeinsame logarithmische Achse", fontsize=9)


def _table_and_vector(axis, scene, trajectory, effect, senders, step, factor, global_max):
    axis.set_axis_off()
    target = scene["target_index"]
    start = scene["past"][target, -1] if step == 0 else trajectory[target, step - 1]
    movement = np.linalg.norm(trajectory[target, step] - start)
    lines = [f"Zielbewegung: {effect_text(movement)}", "Sender     Effekt       Anteil der Zielbewegung"]
    for sender in senders:
        value = effect["value"][step, sender]
        percent = effect_percent(value, movement)
        percent_text = "–" if percent is None else f"{percent:.3g} %"
        lines.append(f"ID {int(scene['agent_ids'][sender]):<5} {effect_text(value):<12} {percent_text}")
    axis.text(0, .98, "\n".join(lines), va="top", fontsize=9, family="DejaVu Sans Mono",
              linespacing=1.7)
    values = effect["value"][step, senders]
    finite = np.flatnonzero(np.isfinite(values))
    if not len(finite):
        return
    sender = int(senders[finite[np.argmax(values[finite])]])
    vectors = effect["vector"]
    if vectors is None or not np.isfinite(vectors[step, sender]).all():
        axis.text(0, .18, "Effektrichtung nicht gespeichert.\nDer Betrag oben bleibt auswertbar.",
                  va="top", fontsize=9, color="0.4")
        return
    inset = axis.inset_axes([.69, .02, .29, .40])
    delta = vectors[step, sender] * factor
    half = max(global_max * factor * 1.15, .025)
    inset.scatter([0], [0], s=35, color="black", label="Original")
    inset.annotate("", xy=delta, xytext=(0, 0),
                   arrowprops={"arrowstyle": "-|>", "lw": 2, "color": "#c43d3d"})
    inset.scatter(*delta, marker="x", s=35, color="#c43d3d")
    inset.set(xlim=(-half, half), ylim=(-half, half))
    inset.set_aspect("equal", adjustable="box")
    inset.tick_params(labelsize=6)
    inset.grid(alpha=.2)
    inset.set_title(f"Δ × {factor:g}\nID {scene['agent_ids'][sender]}", fontsize=8)
    axis.text(0, .18, f"Richtung: Kante aus minus Original\nΔ für alle Modelle × {factor:g} gezeichnet;\nZahlen oben sind unskaliert.",
              va="top", fontsize=8, color="0.35")


def _frame(scene, predictions, selected, effects, senders, step, low, high, maximum, factor, metadata, dpi):
    figure = plt.figure(figsize=(18, 10.2), dpi=dpi)
    grid = figure.add_gridspec(3, 3, height_ratios=(4.2, 1.6, 2.15),
                              left=.055, right=.985, top=.86, bottom=.105, hspace=.52, wspace=.32)
    bounds = _shared_bounds(scene, predictions, selected, senders)
    norm = LogNorm(vmin=low, vmax=high)
    for column, key in enumerate(MODEL_KEYS):
        trajectory = predictions[key][selected[key]]
        _edge_scene(figure.add_subplot(grid[0, column]), scene, trajectory, effects[key], senders,
                    step, bounds, norm, key)
        _bars(figure.add_subplot(grid[1, column]), scene, effects[key], senders, step, low, high)
        _table_and_vector(figure.add_subplot(grid[2, column]), scene, trajectory, effects[key], senders,
                          step, factor, maximum)
    preview = " · VORSCHAU / SMOKE" if _preview(metadata) else ""
    figure.suptitle(f"Welche Nachbarkante verändert die nächste Bewegung?{preview}", fontsize=17, y=.985)
    figure.text(.5, .945, f"{_caption(scene, metadata)} · Schritt {step + 1}/{scene['future'].shape[1]} · "
                f"{step * scene['dt']:.1f}–{(step + 1) * scene['dt']:.1f} s", ha="center", fontsize=11)
    figure.text(.5, .915, "Pfeile: untersuchte Sender → Ziel · Kreise: identische gemessene Sender-IDs · "
                "Stern: Ziel vor dem Schritt", ha="center", fontsize=10, color="0.3")
    figure.text(.5, .06, "Gemeinsame logarithmische Achse macht kleine Werte sichtbar. Null ≠ nicht gemessen. "
                "Szenenpfeile sind Kanten, keine Kraftvektoren.", ha="center", fontsize=10, color="0.3")
    figure.text(.5, .025, f"Nur {len(senders)} Sender untersucht · lokaler Modelleffekt, keine menschliche Kausalität · "
                "SPDiff-Smoke ist kein abgeschlossenes Training" if _preview(metadata) else
                f"Nur {len(senders)} Sender untersucht · lokaler Modelleffekt, keine menschliche Kausalität",
                ha="center", fontsize=10, color="#97362c" if _preview(metadata) else "0.35")
    figure.canvas.draw()
    image = Image.fromarray(np.asarray(figure.canvas.buffer_rgba())[..., :3].copy())
    plt.close(figure)
    return image, bounds


def _summary(scene, effects, senders, metadata, path):
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharex=True, sharey=True)
    times = np.arange(1, scene["future"].shape[1] + 1) * scene["dt"]
    for key, axis in zip(MODEL_KEYS, axes):
        values = effects[key]["value"][:, senders]
        for index, sender in enumerate(senders):
            axis.plot(times, values[:, index] * 100, marker="o", ms=3,
                      label=f"ID {scene['agent_ids'][sender]}")
        axis.set_yscale("symlog", linthresh=1e-6)
        axis.set_title(f"{MODEL_NAMES[key]}\nMaximal {effect_text(np.nanmax(values))}", fontsize=12)
        axis.set_xlabel("Vorhersagezeit [s]")
        axis.grid(alpha=.2)
        axis.legend(fontsize=9)
    axes[0].set_ylabel("Kanteneffekt [cm]")
    figure.suptitle("Gemessene Nachbareffekte und ihre Größenordnungen" +
                   (" · VORSCHAU" if _preview(metadata) else ""), fontsize=14)
    figure.text(.5, .02, "Gemeinsame Symlog-Achse: kleine positive Werte und gemessene Nullwerte. Nur geprüfte Kanten dieser Einzelszene.",
                ha="center", fontsize=9, color="0.4")
    figure.tight_layout(rect=(0, .07, 1, .87))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def render_influence_details(scene, predictions, metadata, output_dir: Path, *, duration_ms=900, dpi=110):
    """Create a readable detailed GIF, numeric edge table and per-step PNGs."""
    if duration_ms < 10 or duration_ms % 10 or dpi < 30:
        raise ValueError("duration_ms must be a positive multiple of 10; dpi >=30")
    scene, arrays, selected = _validate(scene, predictions, metadata)
    effects, senders, low, high, maximum = _effects(scene, metadata)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    (output / "schritte").mkdir()
    frames, cameras = [], []
    factor = amplification_factor(maximum)
    for step in range(scene["future"].shape[1]):
        frame, bounds = _frame(scene, arrays, selected, effects, senders, step, low, high,
                               maximum, factor, metadata, dpi)
        frame.save(output / "schritte" / f"detail_{step + 1:02d}.png")
        frames.append(frame)
        cameras.append(bounds)
    animation = output / "detaillierte_nachbareffekte.gif"
    frames[0].save(animation, save_all=True, append_images=frames[1:],
                   duration=[duration_ms] * len(frames), loop=0, disposal=2, optimize=False)
    summary = output / "detail_summary.png"
    _summary(scene, effects, senders, metadata, summary)
    rows = []
    for key in MODEL_KEYS:
        trajectory = arrays[key][selected[key]]
        for step in range(scene["future"].shape[1]):
            start = scene["past"][scene["target_index"], -1] if step == 0 else trajectory[scene["target_index"], step - 1]
            movement = float(np.linalg.norm(trajectory[scene["target_index"], step] - start))
            for sender in senders:
                value = effects[key]["value"][step, sender]
                rows.append({"model": key, "step": step + 1, "time_s": (step + 1) * scene["dt"],
                             "sender_id": int(scene["agent_ids"][sender]),
                             "measured": bool(effects[key]["mask"][step, sender]),
                             "effect_m": float(value) if np.isfinite(value) else None,
                             "target_movement_m": movement, "effect_percent": effect_percent(value, movement)})
    csv_path = output / "per_edge.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "scene": _caption(scene, metadata), "preview": _preview(metadata),
        "measured_sender_ids": scene["agent_ids"][senders], "frames": len(frames),
        "duration_ms": duration_ms, "shared_log_axis_limits_m": [low, high],
        "global_vector_display_factor": factor, "common_camera_each_step": cameras,
        "max_effect_m": {key: float(np.nanmax(value["value"])) for key, value in effects.items()},
        "direction_available": {key: value["vector"] is not None for key, value in effects.items()},
        "limitations": ["Only the recorded sender subset was measured.",
                        "Scene arrows denote tested directed links, not effect directions.",
                        "Inset effect deltas use one explicit global display factor; numeric magnitudes remain unscaled.",
                        "Absent directions remain absent; no direction inferred from magnitude.",
                        "Local model dependencies, not human causality or global performance rankings."],
    }
    manifest_path = output / "detail_manifest.json"
    manifest_path.write_text(json.dumps(_jsonable(manifest), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {"detail_gif": str(animation), "detail_summary": str(summary),
            "detail_manifest": str(manifest_path), "per_edge": str(csv_path),
            "detail_first_frame": str(output / "schritte" / "detail_01.png")}
