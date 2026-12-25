"""Schrittgenaue Nachbareinfluesse auf eine Zielperson, wie die MoFlow-Diagnose.

Gegenstueck zu ``saliency/run_student_dense_saliency.py`` (``*_step_influence.gif``)
fuer die Social-GRU. Fuer jeden physischen Schritt h = 1..12 des freien
Rollouts wird jede Kante j -> Ziel *nur in diesem Schritt* per Gate
abgeschaltet (Nenner fest, eigener Zweig bleibt). Gemessen wird die Aenderung
der Zielbewegung t-1 -> t in Zentimetern. Alle anderen Personen, die
Vorgeschichte und der Zustand vor h bleiben identisch.

Gemeinsam mit MoFlow (unveraendert importiert, damit beide Modelle nach
denselben Regeln bewertet werden):

* Personenauswahl ``select_dense_close_encounters`` (dichte Gegenbegegnung,
  gleiche Parameter wie im F12-Job: Testszene 420, Ziel-ID 166),
* Paargeometrie ``_target_pair_step_geometry`` (Abstand, Annaeherungstempo,
  TTC, Minimalabstand am Beginn jedes Schritts entlang des Modell-Rollouts),
* physikalischer Filter ``_physical_sender_masks`` mit denselben Schwellen
  (sehr nah <= 1 m oder Begegnung mit Annaeherung >= 0,05 m/s, TTC <= 4,8 s,
  Minimalabstand <= 1 m; Effekt >= 0,1 cm und >= 0,5 % der Zielschrittweite),
* Fokusfenster x in [-5, 5] m, y in [-0,5, 4] m und Farbskala magma in cm.

Unterschied: Die Social-GRU hat keine Attention. An ihre Stelle tritt das
**Nachrichtengewicht** w_ij / (1 + Summe_k w_ik), also der Anteil, mit dem die
Nachricht von j in die aggregierte Nachricht der Zielperson eingeht.
Zusaetzlich wird pro Schritt der **gemeinsame** Effekt aller Nachbarn
(alle Nachrichten an die Zielperson in diesem Schritt aus) berichtet.

Beispiele::

    .venv/bin/python -m simple_social_step.person_influence \
        --checkpoint outputs/simple_social_step/full_seed42/checkpoint_best.pt --split test
    .venv/bin/python -m simple_social_step.person_influence \
        --checkpoint outputs/simple_social_step/pilot_seed42/checkpoint_best.pt --split val
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from .common import load_checkpoint, now_iso, project_path, resolve_device, write_json
from .data import DataSettings, _WithRecording, build_split, collate_scenes, loader_config
from .intervention import direct_effect_matrix
from .model import SocialGRU

# Dieselben Standardwerte wie run_student_dense_saliency.py bzw. der F12-Job.
SELECTION_DEFAULTS = {
    "count": 1,
    "min_anchor_gap_steps": 10,
    "min_scene_agents": 20,
    "max_distance_m": 0.6,
    "opposite_direction_cos": -0.3,
    "edge_margin_steps": 2,
}
PHYSICAL_DEFAULTS = {
    "close_radius_m": 1.0,
    "min_closing_speed_mps": 0.05,
    "closest_distance_m": 1.0,
    "ttc_horizon_s": 4.8,
    "minimum_effect_m": 0.001,
    "minimum_effect_fraction": 0.005,
}
X_LIMITS = (-5.0, 5.0)
Y_LIMITS = (-0.5, 4.0)


def _moflow_helpers():
    """Physik- und Auswahlfunktionen aus dem MoFlow-Saliency-Code."""
    from saliency.run_student_dense_saliency import (
        _direct_target_sender_mask,
        _forecast_step_geometry,
        _physical_sender_masks,
        _target_pair_step_geometry,
    )
    from saliency.teacher_vector_field import select_dense_close_encounters

    return SimpleNamespace(
        direct_mask=_direct_target_sender_mask,
        forecast_step_geometry=_forecast_step_geometry,
        physical_masks=_physical_sender_masks,
        pair_geometry=_target_pair_step_geometry,
        select=select_dense_close_encounters,
    )


@torch.no_grad()
def step_edge_effects(
    model: SocialGRU, inputs, target: int, horizon: int
) -> dict[str, np.ndarray]:
    """Freier Rollout und Einzelkanten-Effekte j -> Ziel fuer jeden Schritt.

    Rueckgabe (A = Personen der Szene, H = Schritte):
    ``predictions`` [A,H,2], ``effect_vector_m`` [H,A,2] (Eingriff - Original
    der Zielverschiebung), ``weight_share`` [H,A], ``raw_weight`` [H,A],
    ``collective_effect_vector_m`` [H,2] (alle Nachrichten an das Ziel aus).
    """
    mask = inputs.agent_mask
    state = model.encode_history(inputs.past_position, inputs.past_valid, mask)
    num_agents = mask.shape[1]
    predictions, effects, shares, weights, collective = [], [], [], [], []
    while state.step < horizon:
        output = model.step(state, mask, return_pairs=True)
        matrix = direct_effect_matrix(model, state, mask, 0)  # [A_i,A_j,2]
        effects.append(matrix[target].cpu().numpy())
        if output.pair_weight is None:  # Kontrollmodell ohne Nachbarpfad
            raw = torch.zeros(num_agents)
        else:
            raw = output.pair_weight[0, target].cpu()
        weights.append(raw.numpy())
        shares.append((raw / (1.0 + raw.sum())).numpy())
        silent = torch.ones((1, num_agents, num_agents), dtype=state.position.dtype)
        silent[0, target, :] = 0.0
        alone = model.step(state, mask, gate=silent.to(state.position.device))
        collective.append(
            (alone.displacement[0, target] - output.displacement[0, target]).cpu().numpy()
        )
        state = output.state
        predictions.append(state.position[0].cpu().numpy())
    return {
        "predictions": np.stack(predictions, axis=1),
        "effect_vector_m": np.stack(effects, axis=0),
        "weight_share": np.stack(shares, axis=0),
        "raw_weight": np.stack(weights, axis=0),
        "collective_effect_vector_m": np.stack(collective, axis=0),
    }


def _select(dataset, split: str, helpers, scene_index: int | None, target_id: int | None):
    if scene_index is not None:
        scene = dataset.scenes[int(scene_index)]
        ids = scene["agent_ids"].cpu().numpy()
        if target_id is None:
            raise ValueError("--scene-index braucht --target-agent-id")
        hits = np.flatnonzero(ids == int(target_id))
        if len(hits) != 1:
            raise ValueError(f"ID {target_id} nicht in Szene {scene_index}")
        return int(scene_index), int(hits[0]), {"criterion": "manuell vorgegeben"}
    selection = helpers.select(
        SimpleNamespace(dataset=dataset), dt_seconds=0.4, **SELECTION_DEFAULTS
    )[0]
    return selection.scene_index, selection.target_agent_index, {
        "criterion": (
            "dieselbe Regel wie die MoFlow-Einflussdiagnose (select_dense_close_encounters, "
            "densest, anchor-count 1, anchor-gap 10, min-scene-agents 20); nur Beobachtung"
        ),
        "partner_agent_id": int(selection.partner_agent_id),
        "closest_distance_m": float(selection.closest_distance_m),
        "split": split,
    }


def plot_person_step(
    path: Path,
    step: int,
    past: np.ndarray,
    future: np.ndarray,
    future_valid: np.ndarray,
    predictions: np.ndarray,
    target: int,
    agent_ids: np.ndarray,
    values_m: np.ndarray,
    weight_share: np.ndarray,
    masks: dict[str, np.ndarray],
    geometry: dict[str, np.ndarray],
    collective_m: float,
    scale_max_m: float,
    helpers,
    run_label: str,
    dt: float = 0.4,
    dpi: int = 110,
    model_label: str = "Social-GRU",
    prediction_label: str = "Zielperson: Social-GRU (1 Pfad)",
    weight_label: str = "Gewicht",
    mass_label: str = "Gewichtsmasse",
    show_collective: bool = True,
):
    """Ein Einzelbild im Layout der MoFlow-Einflussanimation."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patheffects as path_effects
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter

    cmap = plt.get_cmap("magma")
    norm = Normalize(0.0, scale_max_m)
    influences = np.where(masks["relevant"][step], values_m[step], np.nan)
    raw_influences = values_m[step]
    flagged = np.flatnonzero(masks["rejected"][step] & masks["meaningful"][step])
    active = np.flatnonzero(masks["relevant"][step] & np.isfinite(influences))
    order = active[np.argsort(influences[active])[::-1]] if len(active) else active
    top = order[:5]
    arrows = set(order[:15].tolist())
    rank_by_agent = {int(agent): rank for rank, agent in enumerate(top, start=1)}
    starts = past[:, -1] if step == 0 else predictions[:, step - 1]
    target_start = starts[target]

    fig = plt.figure(figsize=(14, 9), dpi=dpi)
    grid = fig.add_gridspec(2, 2, width_ratios=(30, 1.15), height_ratios=(7.0, 1.15),
                            wspace=0.08, hspace=0.10)
    ax = fig.add_subplot(grid[0, 0])
    colour_ax = fig.add_subplot(grid[0, 1])
    info_ax = fig.add_subplot(grid[1, :])
    info_ax.set_axis_off()
    info_ax.set_xlim(0.0, 1.0)
    info_ax.set_ylim(0.0, 1.0)
    for agent in range(len(past)):
        if agent == target:
            continue
        previous_path, segment = helpers.forecast_step_geometry(past[agent, -1], predictions[agent], step)
        ax.plot(*past[agent].T, color="0.70", lw=0.6, alpha=0.12, zorder=1)
        if len(previous_path) > 1:
            ax.plot(*previous_path.T, "--", color="0.70", lw=0.65, alpha=0.13, zorder=1)
        ax.plot(*segment.T, color="0.58", lw=0.55, alpha=0.26, zorder=2)
        ax.scatter(*starts[agent], s=12, color="0.56", edgecolor="0.25", linewidth=0.25,
                   alpha=0.68, zorder=4)
        if agent in flagged:
            ax.scatter(*starts[agent], marker="x", s=30, color="tab:red", linewidth=0.9,
                       alpha=0.62, zorder=5)
        if agent not in set(active.tolist()):
            continue
        value = float(influences[agent])
        colour = cmap(norm(value))
        relative = float(np.sqrt(np.clip(value / scale_max_m, 0.0, 1.0)))
        ranked = agent in rank_by_agent
        ax.plot(*segment.T, color=colour, lw=1.35 if ranked else 0.75 + 0.45 * relative,
                alpha=0.78 if ranked else 0.38 + 0.28 * relative, zorder=4)
        if ranked:
            ax.plot([starts[agent, 0], target_start[0]], [starts[agent, 1], target_start[1]],
                    color=colour, lw=0.55 + 1.05 * relative, alpha=0.16 + 0.48 * relative, zorder=2)
        ax.scatter(*starts[agent], s=46 if ranked else 17 + 18 * relative, color=colour,
                   edgecolor="black", linewidth=0.45 if ranked else 0.25,
                   alpha=0.96 if ranked else 0.82, zorder=5)
        if agent in arrows:
            ax.annotate("", xy=segment[1], xytext=starts[agent],
                        arrowprops={"arrowstyle": "-|>", "color": colour,
                                    "lw": 1.6 if ranked else 0.9, "alpha": 0.92 if ranked else 0.62,
                                    "mutation_scale": 10 if ranked else 7,
                                    "shrinkA": 6 if ranked else 3, "shrinkB": 0}, zorder=6)
        if ranked:
            ax.annotate(str(rank_by_agent[agent]), xy=starts[agent], xytext=(0, 0),
                        textcoords="offset points", ha="center", va="center", fontsize=7.0,
                        fontweight="bold", color="white",
                        path_effects=[path_effects.withStroke(linewidth=1.25, foreground="black")],
                        bbox={"boxstyle": "circle,pad=0.22", "facecolor": colour, "alpha": 0.95,
                              "edgecolor": "black", "linewidth": 0.55}, zorder=7)

    anchor = past[target, -1:]
    observed = future[target, : step + 1][future_valid[target, : step + 1]]
    ax.plot(*past[target].T, "o-", color="black", lw=2.2, ms=3.0,
            label=f"Zielperson ID {int(agent_ids[target])}: Beobachtung", zorder=8)
    ax.plot(*np.concatenate((anchor, observed), axis=0).T, "o-", color="tab:green", lw=2.2,
            ms=3.0, label="Zielperson: echte Zukunft", zorder=8)
    ax.plot(*np.concatenate((anchor, predictions[target, : step + 1]), axis=0).T, "o-",
            color="tab:orange", lw=2.4, ms=3.2, label=prediction_label, zorder=9)
    ax.plot(*anchor[0], marker="*", color="gold", mec="black", ms=13, zorder=10)
    ax.set_xlim(*X_LIMITS)
    ax.set_ylim(*Y_LIMITS)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.2)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(
        f"Zielperson ID {int(agent_ids[target])} · {model_label} · direkte Agenteneinflüsse · "
        f"Schritt {dt * step:.1f}–{dt * (step + 1):.1f} s\n"
        "Farbe/Zahl: physikalisch plausible relevante Kante · rotes ×: verworfene Rohmodellkante",
        fontsize=11,
    )
    handles, labels = ax.get_legend_handles_labels()
    handles += [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="0.56", markeredgecolor="0.25", markersize=4),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="0.55", markeredgecolor="black", markersize=6),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="0.55", markeredgecolor="black", markersize=4),
        Line2D([0], [0], marker="x", color="tab:red", markersize=5, linestyle="none"),
    ]
    labels += ["Alle Agenten: aktuelle Position", "Top 5 plausible relevante Effekte",
               "Weitere plausible relevante Effekte", "Rohmodellkante physikalisch verworfen"]
    ax.legend(handles, labels, loc="upper left", fontsize=7.5)
    scalar = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    scalar.set_array([])
    fig.colorbar(scalar, cax=colour_ax, label="Bewegungseffekt Δ [cm]",
                 format=FuncFormatter(lambda value, _: f"{100.0 * value:.2f}"))

    step_distance = float(geometry["target_step_distance_m"][step])
    header = "D1–D5 · plausible Kante nur in diesem Schritt entfernt: Effekt auf Bewegung t−1→t"
    if show_collective:
        header += f"   |   alle Nachbarnachrichten an das Ziel aus: Δ {100 * collective_m:.2f} cm"
    info_ax.text(0.01, 0.88, header, fontsize=9.0, fontweight="bold", color="0.15", va="top")
    if len(top):
        for rank, (agent, x_position) in enumerate(zip(top, np.linspace(0.09, 0.91, len(top))), start=1):
            value = float(influences[agent])
            fraction = value / step_distance if step_distance > 1e-9 else np.nan
            encounter = ("sehr nah" if bool(masks["very_close"][step, agent])
                         else f"TTC {geometry['ttc_s'][step, agent]:.1f} s")
            info_ax.text(
                float(x_position), 0.38,
                f"D{rank}  ·  ID {int(agent_ids[agent])}\n"
                f"Δ {100.0 * value:.2f} cm ({100.0 * fraction:.1f} %)  ·  d {geometry['distance_m'][step, agent]:.2f} m\n"
                f"{encounter}  ·  {weight_label} {float(weight_share[step, agent]):.2f}",
                ha="center", va="center", fontsize=8.0, color="0.12",
                bbox={"boxstyle": "round,pad=0.38", "facecolor": "white", "alpha": 0.96,
                      "edgecolor": cmap(norm(value)), "linewidth": 1.35},
            )
    else:
        info_ax.text(0.5, 0.38, "Keine physikalisch plausible relevante Agent→Ziel-Kante in diesem Schritt",
                     ha="center", va="center", fontsize=8.5, color="0.35")
    rejected_all = np.asarray(masks["rejected"][step], dtype=bool)
    text = (f"Rohmodell verworfen: {int(rejected_all.sum())} Kanten "
            f"({mass_label} {float(np.nansum(np.where(rejected_all, weight_share[step], 0.0))):.2f}); "
            f"davon {len(flagged)} über Effektschwelle")
    if len(flagged):
        strongest = int(flagged[np.nanargmax(raw_influences[flagged])])
        text += f" · stärkste: ID {int(agent_ids[strongest])}, Δ {100.0 * raw_influences[strongest]:.2f} cm"
    info_ax.text(0.5, 0.04, text + f"   ·   {run_label}", ha="center", va="bottom", fontsize=7.2,
                 color="tab:red" if len(flagged) else "0.42")
    fig.subplots_adjust(left=0.065, right=0.95, top=0.92, bottom=0.045)
    fig.savefig(path, dpi=dpi)
    fig.canvas.draw()
    frame = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return frame


def plot_step_heatmap(path: Path, values_m: np.ndarray, relevant: np.ndarray, collective_m: np.ndarray,
                      agent_ids: np.ndarray, target: int, run_label: str, dt: float = 0.4) -> list[int]:
    """Uebersicht ueber alle zwoelf Schritte: staerkste Sender und gemeinsamer Effekt."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shown = np.where(relevant, values_m, np.nan)
    strength = np.nan_to_num(np.nanmax(np.where(np.isfinite(shown), shown, -1.0), axis=0), nan=-1.0)
    senders = [int(agent) for agent in np.argsort(strength)[::-1][:10] if strength[agent] > 0]
    steps = values_m.shape[0]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 6.2), gridspec_kw={"height_ratios": [2.4, 1]},
                                      sharex=True)
    matrix = np.full((max(len(senders), 1), steps), np.nan)
    for row, agent in enumerate(senders):
        matrix[row] = 100.0 * values_m[:, agent]
    image = top.imshow(matrix, aspect="auto", cmap="magma", interpolation="nearest",
                       extent=(0.5, steps + 0.5, len(matrix) - 0.5, -0.5))
    for row, agent in enumerate(senders):
        for step in range(steps):
            if relevant[step, agent]:
                top.text(step + 1, row, "•", ha="center", va="center", color="white", fontsize=9)
    top.set_yticks(range(len(senders)))
    top.set_yticklabels([f"ID {int(agent_ids[agent])}" for agent in senders])
    top.set_title(f"Zielperson ID {int(agent_ids[target])} · Social-GRU · Einzelkanten-Effekt je Schritt "
                  "(• = physikalisch plausibel und relevant)", fontsize=10.5, loc="left")
    top.grid(False)
    fig.colorbar(image, ax=top, label="Δ Zielbewegung [cm]")
    bottom.plot(np.arange(1, steps + 1), 100.0 * collective_m, "o-", color="#2a78d6", lw=2,
                label="alle Nachbarnachrichten an das Ziel aus")
    bottom.plot(np.arange(1, steps + 1), 100.0 * np.nanmax(np.where(relevant, values_m, np.nan), axis=1),
                "o--", color="0.45", lw=1.4, label="stärkste plausible Einzelkante")
    bottom.set_ylabel("Δ [cm]")
    bottom.set_xticks(np.arange(1, steps + 1))
    bottom.set_xticklabels([f"{dt * (s - 1):.1f}–{dt * s:.1f}" for s in range(1, steps + 1)], fontsize=7.5)
    bottom.set_xlabel("Schritt [s]")
    bottom.set_ylim(bottom=0)
    bottom.legend(fontsize=8, loc="upper left")
    fig.text(0.01, -0.01, run_label, fontsize=8, color="0.35", va="top")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return senders


def moflow_person_masks(npz_path: Path, agent_ids: np.ndarray, target_id: int, helpers) -> dict[str, Any] | None:
    """Gespeicherte MoFlow-Einflussdiagnose derselben Person mit demselben Filter auswerten.

    Erwartet das NPZ aus run_student_dense_saliency.py (``anchor_XX_scene_XXXXX.npz``).
    Gibt None zurueck, wenn Szene oder Person nicht uebereinstimmen.
    """
    data = np.load(npz_path, allow_pickle=False)
    moflow_ids = np.asarray(data["agent_ids"])
    if moflow_ids.shape != agent_ids.shape or not np.array_equal(moflow_ids, agent_ids):
        return None
    hits = np.flatnonzero(moflow_ids == int(target_id))
    if len(hits) != 1:
        return None
    target = int(hits[0])
    mode = int(data["selected_scene_mode"])
    attention = np.asarray(data["decoder_attention"], dtype=np.float64)
    direct = helpers.direct_mask(attention, target)
    effects = np.where(direct, np.asarray(data["target_step_effect_m"], dtype=np.float64), np.nan)
    predictions = np.asarray(data["predictions"], dtype=np.float64)[mode]
    geometry = helpers.pair_geometry(np.asarray(data["past"], dtype=np.float64), predictions, target,
                                     dt_seconds=0.4, ttc_horizon_s=PHYSICAL_DEFAULTS["ttc_horizon_s"])
    masks = helpers.physical_masks(direct, effects, geometry, **PHYSICAL_DEFAULTS)
    return {"target": target, "mode": mode, "effects": effects, "attention": attention,
            "masks": masks, "geometry": geometry, "predictions": predictions}


def plot_moflow_comparison(path: Path, gru: dict[str, Any], moflow: dict[str, Any], agent_ids: np.ndarray,
                           target: int, run_label: str, dt: float = 0.4) -> list[dict[str, Any]]:
    """Gleiche Person, gleicher Filter: staerkste Einzelkante und verworfene Gewichtsmasse je Schritt."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = gru["effects"].shape[0]
    x = np.arange(1, steps + 1)
    rows = []
    strongest = {}
    rejected_mass = {}
    for name, item, weights in (("MoFlow", moflow, moflow["attention"]), ("Social-GRU", gru, gru["weights"])):
        relevant = np.where(item["masks"]["relevant"], item["effects"], np.nan)
        strongest[name] = np.array([np.nanmax(row) if np.isfinite(row).any() else 0.0 for row in relevant])
        rejected_mass[name] = np.nansum(np.where(item["masks"]["rejected"], weights, 0.0), axis=1)
    for step in range(steps):
        entry = {"step": step + 1}
        tops = {}
        for name, item in (("MoFlow", moflow), ("Social-GRU", gru)):
            relevant = np.flatnonzero(item["masks"]["relevant"][step])
            relevant = relevant[np.argsort(item["effects"][step, relevant])[::-1]][:5]
            tops[name] = [int(agent_ids[j]) for j in relevant]
            entry[f"{name}_top5_ids"] = tops[name]
            entry[f"{name}_strongest_cm"] = float(100 * strongest[name][step])
            entry[f"{name}_rejected_weight_mass"] = float(rejected_mass[name][step])
        entry["top5_overlap"] = len(set(tops["MoFlow"]) & set(tops["Social-GRU"]))
        rows.append(entry)

    fig, (upper, lower) = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True)
    upper.plot(x, 100 * strongest["MoFlow"], "o-", color="#1baf7a", lw=2, label="MoFlow: stärkste plausible Einzelkante")
    upper.plot(x, 100 * strongest["Social-GRU"], "o-", color="#2a78d6", lw=2,
               label="Social-GRU: stärkste plausible Einzelkante")
    upper.plot(x, 100 * gru["collective"], "o--", color="#2a78d6", lw=1.3,
               label="Social-GRU: alle Nachbarnachrichten an das Ziel aus")
    upper.set_ylabel("Δ Zielbewegung [cm]")
    upper.set_ylim(bottom=0)
    upper.legend(fontsize=8.5, loc="best")
    upper.set_title(f"Zielperson ID {int(agent_ids[target])}: gleiche Szene, gleicher physikalischer Filter",
                    fontsize=11, loc="left")
    lower.plot(x, rejected_mass["MoFlow"], "o-", color="#1baf7a", lw=2, label="MoFlow: Attention-Masse verworfener Kanten")
    lower.plot(x, rejected_mass["Social-GRU"], "o-", color="#2a78d6", lw=2,
               label="Social-GRU: Gewichtsmasse verworfener Kanten")
    for step, entry in enumerate(rows):
        lower.annotate(f"{entry['top5_overlap']}", (x[step], 0), xytext=(0, 3), textcoords="offset points",
                       ha="center", fontsize=8, color="0.3")
    lower.set_ylabel("Masse auf verworfenen Kanten")
    lower.set_ylim(bottom=0)
    lower.set_xticks(x)
    lower.set_xticklabels([f"{dt * (s - 1):.1f}–{dt * s:.1f}" for s in x], fontsize=7.5)
    lower.set_xlabel("Schritt [s]  (Zahl unten: gemeinsame IDs in den Top 5)")
    lower.legend(fontsize=8.5, loc="best")
    fig.text(0.01, -0.01, run_label + " · MoFlow: gespeicherte Student-Diagnose, Szenenmodus "
             f"{moflow['mode']}", fontsize=8, color="0.35", va="top")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--scene-index", type=int, default=None)
    parser.add_argument("--target-agent-id", type=int, default=None)
    parser.add_argument("--color-max-cm", type=float, default=None,
                        help="feste Farbskala, z. B. wie im MoFlow-Bild")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--moflow-npz", default=None,
                        help="anchor_XX_scene_XXXXX.npz der MoFlow-Diagnose derselben Person (Vergleich, "
                             "gemeinsame Farbskala)")
    args = parser.parse_args()

    from PIL import Image

    helpers = _moflow_helpers()
    device = resolve_device(args.device)
    model, payload = load_checkpoint(args.checkpoint, device)
    data_settings = DataSettings.from_dict(payload["settings"]["data"])
    dataset = build_split(data_settings, args.split, loader_config(data_settings))
    dt = float(data_settings.dt)
    horizon = int(data_settings.future_frames)
    scene_index, target, selection = _select(
        dataset, args.split, helpers, args.scene_index, args.target_agent_id
    )
    batch = collate_scenes([_WithRecording(dataset, [scene_index])[0]])
    inputs = batch.inputs.to(device)
    agent_ids = batch.meta.agent_ids[0].numpy()
    result = step_edge_effects(model, inputs, target, horizon)

    # Ungueltige Vergangenheit als NaN: unbekannte Geschwindigkeit, nicht 0.
    past = np.where(batch.inputs.past_valid[0, ..., None].numpy(),
                    batch.inputs.past_position[0].numpy(), np.nan).astype(np.float64)
    future = batch.targets.future_position[0].numpy().astype(np.float64)
    future_valid = batch.targets.future_valid[0].numpy()
    predictions = result["predictions"].astype(np.float64)
    effect_m = np.linalg.norm(result["effect_vector_m"], axis=-1).astype(np.float64)
    weight_share = result["weight_share"].astype(np.float64)
    weight_share[:, target] = np.nan
    direct = helpers.direct_mask(np.nan_to_num(weight_share, nan=0.0), target)
    direct_effect = np.where(direct, effect_m, np.nan)
    geometry = helpers.pair_geometry(past, predictions, target, dt_seconds=dt,
                                     ttc_horizon_s=PHYSICAL_DEFAULTS["ttc_horizon_s"])
    masks = helpers.physical_masks(direct, direct_effect, geometry, **PHYSICAL_DEFAULTS)
    collective_m = np.linalg.norm(result["collective_effect_vector_m"], axis=-1)

    relevant_values = np.where(masks["relevant"], direct_effect, np.nan)
    scale_max = max(float(np.nanmax(relevant_values)) if np.isfinite(relevant_values).any() else 0.0, 1e-3)
    moflow = None
    if args.moflow_npz and project_path(args.moflow_npz).is_file():
        moflow = moflow_person_masks(project_path(args.moflow_npz), agent_ids, int(agent_ids[target]), helpers)
        if moflow is None:
            print("Hinweis: MoFlow-NPZ gehoert zu einer anderen Szene/Person, kein Vergleich.")
        else:
            moflow_relevant = np.where(moflow["masks"]["relevant"], moflow["effects"], np.nan)
            if np.isfinite(moflow_relevant).any():
                scale_max = max(scale_max, float(np.nanmax(moflow_relevant)))
    if args.color_max_cm:
        scale_max = args.color_max_cm / 100.0
    run_label = (f"{payload.get('run_label')}, Checkpoint Update {payload.get('update')}, "
                 f"Seed {payload.get('seed')}, Split {args.split}")
    output_dir = (project_path(args.output_dir) if args.output_dir else
                  project_path(args.checkpoint).parent
                  / f"person_{args.split}_scene{scene_index:05d}_id{int(agent_ids[target])}")
    output_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for step in range(horizon):
        frames.append(Image.fromarray(plot_person_step(
            output_dir / f"schritt_{step + 1:02d}.png", step, past, future, future_valid, predictions,
            target, agent_ids, direct_effect, weight_share, masks, geometry, float(collective_m[step]),
            scale_max, helpers, run_label, dt,
        )))
    gif = output_dir / "step_influence.gif"
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=[700] * (horizon - 1) + [1400],
                   loop=0, optimize=True, disposal=2)
    top_senders = plot_step_heatmap(output_dir / "effekte_je_schritt.png", direct_effect, masks["relevant"],
                                    collective_m, agent_ids, target, run_label, dt)
    comparison = None
    if moflow is not None:
        comparison = plot_moflow_comparison(
            output_dir / "vergleich_moflow.png",
            {"effects": direct_effect, "masks": masks, "weights": weight_share, "collective": collective_m},
            moflow, agent_ids, target, run_label, dt,
        )

    with (output_dir / "step_edges.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["step", "time_start_s", "sender_slot", "sender_id", "effect_cm", "effect_x_cm",
                         "effect_y_cm", "effect_fraction_of_target_step", "weight_share", "raw_weight",
                         "distance_m", "closing_speed_mps", "ttc_s", "closest_distance_m", "direct",
                         "very_close", "approaching_encounter", "physically_plausible", "meaningful",
                         "relevant", "rejected"])
        for step in range(horizon):
            step_distance = max(float(geometry["target_step_distance_m"][step]), 1e-12)
            for sender in range(len(agent_ids)):
                if sender == target or not bool(batch.inputs.agent_mask[0, sender]):
                    continue
                vector = result["effect_vector_m"][step, sender]
                writer.writerow([
                    step + 1, round(dt * step, 2), sender, int(agent_ids[sender]),
                    round(100 * effect_m[step, sender], 5), round(100 * float(vector[0]), 5),
                    round(100 * float(vector[1]), 5), round(effect_m[step, sender] / step_distance, 6),
                    round(float(weight_share[step, sender]), 6), round(float(result["raw_weight"][step, sender]), 6),
                    round(float(geometry["distance_m"][step, sender]), 4),
                    round(float(geometry["closing_speed_mps"][step, sender]), 4),
                    round(float(geometry["ttc_s"][step, sender]), 4),
                    round(float(geometry["closest_distance_m"][step, sender]), 4),
                    int(bool(direct[step, sender])),
                    *(int(bool(masks[key][step, sender])) for key in
                      ("very_close", "approaching_encounter", "physically_plausible", "meaningful", "relevant",
                       "rejected")),
                ])
    np.savez_compressed(
        output_dir / "person_influence.npz",
        past=past, future=future, future_valid=future_valid, predictions=predictions,
        effect_vector_m=result["effect_vector_m"], effect_m=effect_m, weight_share=weight_share,
        raw_weight=result["raw_weight"], collective_effect_vector_m=result["collective_effect_vector_m"],
        agent_ids=agent_ids, target=target,
        **{f"mask_{key}": np.asarray(value) for key, value in masks.items()},
        **{f"geometry_{key}": np.asarray(value) for key, value in geometry.items()},
    )
    target_error = np.linalg.norm(predictions[target] - future[target], axis=-1)
    per_step = []
    for step in range(horizon):
        ranked = np.flatnonzero(masks["relevant"][step])
        ranked = ranked[np.argsort(direct_effect[step, ranked])[::-1]]
        per_step.append({
            "step": step + 1,
            "time_s": [round(dt * step, 2), round(dt * (step + 1), 2)],
            "target_step_m": float(geometry["target_step_distance_m"][step]),
            "collective_effect_cm": float(100 * collective_m[step]),
            "num_relevant": int(masks["relevant"][step].sum()),
            "num_rejected": int(masks["rejected"][step].sum()),
            "top": [{"id": int(agent_ids[j]), "effect_cm": float(100 * direct_effect[step, j]),
                     "distance_m": float(geometry["distance_m"][step, j]),
                     "weight_share": float(weight_share[step, j])} for j in ranked[:5]],
        })
    write_json(output_dir / "person_influence.json", {
        "created": now_iso(),
        "checkpoint": str(project_path(args.checkpoint)),
        "run_label": payload.get("run_label"),
        "checkpoint_update": payload.get("update"),
        "split": args.split,
        "scene_index": scene_index,
        "recording_name": batch.meta.recording_name[0],
        "start_frame": batch.meta.start_frame[0],
        "target_slot": target,
        "target_agent_id": int(agent_ids[target]),
        "selection": selection,
        "physical_filter": PHYSICAL_DEFAULTS,
        "color_max_cm": 100 * scale_max,
        "target_error_m": target_error.tolist(),
        "target_is_strict": bool(batch.targets.target_mask[0, target]),
        "top_senders_over_all_steps": [int(agent_ids[j]) for j in top_senders],
        "moflow_comparison": None if comparison is None else {
            "npz": str(project_path(args.moflow_npz)),
            "moflow_scene_mode": moflow["mode"],
            "per_step": comparison,
            "note": "Effekte der MoFlow-Diagnose aus dem NPZ; Filter hier mit denselben Funktionen neu berechnet.",
        },
        "per_step": per_step,
        "method": (
            "Pro Schritt h nur die Kante j->Ziel per Gate am Nachrichtenausgang abgeschaltet (Nenner fest), "
            "Zustand vor h identisch; Effekt = |Aenderung der Zielverschiebung t-1->t|. Gewicht = "
            "w_ij/(1+Summe w) als Gegenstueck zur MoFlow-Attention. Geometrie entlang des Social-GRU-Rollouts; "
            "unbeobachtete Vergangenheit als unbekannt (NaN), nicht als 0."
        ),
        "limits": [
            "Information ueber j im Hidden State und Pfade ueber andere Personen bleiben erhalten.",
            "Kein Nachweis menschlicher Kausalitaet; Aussage ueber dieses Modell.",
        ],
    })
    print(f"Szene {scene_index} ({batch.meta.recording_name[0]}, Frame {batch.meta.start_frame[0]}), "
          f"Ziel-ID {int(agent_ids[target])}: {output_dir}")


if __name__ == "__main__":
    main()
