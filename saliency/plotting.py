"""Alle Ausgaben der Saliency-Analyse: Plots, Vektorfeld-Kontext und CSV.

Die Trajektorien-/Heatmap-Abbildung (:func:`_plot_sample`) und ihr Mittelwert
ueber alle Samples (:func:`_plot_aggregate`) teilen sich die
Zellen-Beschriftung aus :func:`_annotate_heatmap_cells`. Der raeumliche
Vektorfeld-Kontext (:func:`_build_vector_context`) baut aus den
Szenen-Metadaten das Bewegungsfeld der Nachbarn und vergleicht es mit der
Modellvorhersage (siehe :mod:`saliency.vector_field`).
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .predict import FEATURE_NAMES
from .runtime import Runtime
from .vector_field import (
    ContextVectorField,
    SceneSample,
    build_context_vector_field,
    context_metrics,
)


def _grid_points(setting: Any) -> tuple[int, int]:
    if isinstance(setting, int):
        return setting, setting
    if (
        not isinstance(setting, list)
        or len(setting) != 2
        or any(int(value) < 2 for value in setting)
    ):
        raise ValueError("vector_field.grid_points muss [nx, ny] oder eine Zahl sein.")
    return int(setting[0]), int(setting[1])


def _scene_bounds(
    scene: SceneSample, past_frames: int, margin_m: float
) -> tuple[float, float, float, float]:
    """Kartengrenze aus der kompletten beobachteten Szene (nur Vergangenheit).

    Zeigt bewusst ALLE beobachteten Personen der Szene, nicht nur einen engen
    Ausschnitt um die Zielperson -- sonst verschwindet z. B. Gegenverkehr auf
    der anderen Korridorseite aus dem Bild. Trotzdem unabhaengig von
    Ground-Truth-Zukunft oder Vorhersagen: die Szene selbst (wer wann wo war)
    ist ein fester Fakt der Aufnahme, unabhaengig vom Modellverhalten -- die
    Box bleibt also vergleichbar, waechst aber nicht mit unsicheren/weit
    gestreuten Vorhersagen mit.
    """
    if margin_m < 0:
        raise ValueError("vector_field.box_margin_m darf nicht negativ sein.")
    points = scene.trajectories[:, :past_frames].reshape(-1, 2)
    xmin, ymin = points.min(axis=0) - margin_m
    xmax, ymax = points.max(axis=0) + margin_m
    return float(xmin), float(xmax), float(ymin), float(ymax)


def _fixed_radius_bounds(
    target_position: np.ndarray, box_radius_m: float
) -> tuple[float, float, float, float]:
    """Alternative zu :func:`_scene_bounds`: feste, enge Box um die Zielperson.

    Fuer Faelle, in denen ein enger, garantiert gleich grosser Ausschnitt
    wichtiger ist als der Ueberblick ueber die ganze Szene (``box_mode:
    fixed_radius`` in der Konfiguration).
    """
    if box_radius_m <= 0:
        raise ValueError("vector_field.box_radius_m muss groesser als null sein.")
    x, y = float(target_position[0]), float(target_position[1])
    return x - box_radius_m, x + box_radius_m, y - box_radius_m, y + box_radius_m


def _build_vector_context(
    runtime: Runtime,
    result: dict[str, Any],
    settings: dict[str, Any],
    dt_seconds: float,
) -> tuple[SceneSample, ContextVectorField, dict[str, Any]]:
    if runtime.scene_store is None:
        raise RuntimeError("Szenen-Metadaten wurden nicht geladen.")
    scene = runtime.scene_store.scene_for_sample(int(result["sample_index"]))
    agent = int(result["agent_index"])
    past_frames = int(runtime.cfg.past_frames)
    box_mode = str(settings.get("box_mode", "scene"))
    if box_mode == "scene":
        bounds = _scene_bounds(scene, past_frames, float(settings.get("box_margin_m", 1.0)))
    elif box_mode == "fixed_radius":
        target_position = np.asarray(result["past"][agent])[-1]
        bounds = _fixed_radius_bounds(target_position, float(settings.get("box_radius_m", 6.0)))
    else:
        raise ValueError("vector_field.box_mode muss scene oder fixed_radius sein.")
    field = build_context_vector_field(
        scene=scene,
        past_frames=past_frames,
        dt_seconds=dt_seconds,
        bounds=bounds,
        grid_points=_grid_points(settings.get("grid_points", [25, 15])),
        bandwidth_m=float(settings.get("bandwidth_m", 0.8)),
        min_weight=float(settings.get("min_weight", 0.15)),
        include_target=bool(settings.get("include_target", False)),
    )
    metrics = context_metrics(
        scene, field, result, dt_seconds,
        neighbor_radius_m=float(settings.get("neighbor_radius_m", 3.0)),
        min_relevant_neighbors=int(settings.get("min_relevant_neighbors", 3)),
        same_direction_cos=float(settings.get("same_direction_cos", 0.3)),
        opposite_direction_cos=float(settings.get("opposite_direction_cos", -0.3)),
    )
    return scene, field, metrics


def _annotate_heatmap_cells(ax, image, data: np.ndarray) -> None:
    """Saliency-Werte als Zahlen in jede Zelle schreiben und Zellen abgrenzen.

    Bei nur wenigen Zeitschritten x Features (typischerweise 8x6) zeigt reine
    Farbe zu wenig: aehnliche Farbtoene lassen sich kaum unterscheiden. Die
    Zahlen machen den exakten Wert sichtbar; die Gitterlinien trennen die
    Zellen klar voneinander, statt einer verschwommenen Farbflaeche.
    """
    vmin, vmax = image.get_clim()
    threshold = vmin + 0.6 * (vmax - vmin)
    rows, cols = data.shape
    for row in range(rows):
        for col in range(cols):
            value = data[row, col]
            color = "white" if value < threshold else "black"
            ax.text(
                col, row, f"{value:.2f}",
                ha="center", va="center", color=color, fontsize=8.5,
            )
    ax.set_xticks(np.arange(cols + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(rows + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8)
    ax.tick_params(which="minor", length=0)


def _plot_sample(result: dict[str, Any], output: Path, dt: float, dpi: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    agent = result["agent_index"]
    saliency = result["saliency_normalized"][agent]
    temporal = saliency.mean(axis=-1)
    past = result["past"][agent]
    future = result["future"][agent]
    predictions = result["predictions"][:, agent]
    selected = result["mode_indices"]

    fig, (ax_traj, ax_heat) = plt.subplots(
        1, 2, figsize=(17, 6.5), gridspec_kw={"width_ratios": [1.0, 1.5]}
    )
    for prediction in predictions:
        ax_traj.plot(*prediction.T, color="tab:blue", alpha=0.15, lw=1)
    for mode_index in selected:
        ax_traj.plot(
            *predictions[mode_index].T,
            "o-",
            color="tab:orange",
            ms=3,
            lw=2,
            label=f"erklaerte Vorhersage {mode_index}",
        )
    ax_traj.plot(*future.T, "o-", color="tab:green", ms=3, lw=2, label="echte Zukunft")
    ax_traj.plot(*past.T, "-", color="black", lw=1.5, label="beobachtet")
    points = ax_traj.scatter(
        past[:, 0],
        past[:, 1],
        c=temporal,
        cmap="magma",
        s=35 + 100 * temporal,
        edgecolors="black",
        linewidths=0.4,
        zorder=5,
    )
    fig.colorbar(points, ax=ax_traj, fraction=0.046, pad=0.04, label="Saliency")
    ax_traj.set_title(f"Sample {result['sample_index']} – Trajektorie")
    ax_traj.set_xlabel("x [m]")
    ax_traj.set_ylabel("y [m]")
    ax_traj.set_aspect("equal", adjustable="datalim")
    ax_traj.grid(alpha=0.25)
    handles, labels = ax_traj.get_legend_handles_labels()
    unique = dict(zip(labels, handles))

    image = ax_heat.imshow(saliency.T, aspect="auto", cmap="magma", vmin=0, interpolation="nearest")
    _annotate_heatmap_cells(ax_heat, image, saliency.T)
    steps = saliency.shape[0]
    seconds = (np.arange(steps) - (steps - 1)) * dt
    ax_heat.set_xticks(np.arange(steps), [f"{value:.1f}" for value in seconds], fontsize=10)
    ax_heat.set_yticks(np.arange(len(FEATURE_NAMES)), FEATURE_NAMES, fontsize=10)
    ax_heat.set_xlabel("Zeit relativ zum letzten beobachteten Punkt [s]")
    ax_heat.set_title("Saliency-Map der Eingabefeatures")
    fig.colorbar(image, ax=ax_heat, fraction=0.046, pad=0.04)

    best_ade = float(result["ade"][result["mode_indices"][0]])
    fig.suptitle(
        f"Student-Saliency | Modus {result['mode_indices']} | ADE {best_ade:.3f} m",
        fontsize=13,
        y=0.98,
    )
    fig.legend(
        unique.values(),
        unique.keys(),
        loc="lower center",
        ncol=3,
        fontsize=8.5,
        frameon=False,
    )
    fig.subplots_adjust(left=0.07, right=0.96, top=0.88, bottom=0.18, wspace=0.24)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_aggregate(
    saliency: np.ndarray,
    agent_index: int,
    output: Path,
    dt: float,
    dpi: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values = saliency[agent_index]
    fig, ax = plt.subplots(figsize=(12, 5.5))
    image = ax.imshow(values.T, aspect="auto", cmap="magma", vmin=0, interpolation="nearest")
    _annotate_heatmap_cells(ax, image, values.T)
    steps = values.shape[0]
    seconds = (np.arange(steps) - (steps - 1)) * dt
    ax.set_xticks(np.arange(steps), [f"{value:.1f}" for value in seconds], fontsize=10)
    ax.set_yticks(np.arange(len(FEATURE_NAMES)), FEATURE_NAMES, fontsize=10)
    ax.set_xlabel("Zeit relativ zum letzten beobachteten Punkt [s]")
    ax.set_title("Mittlere Saliency ueber alle analysierten Samples")
    fig.colorbar(image, ax=ax, label="mittlere Saliency")
    fig.tight_layout()
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _write_csv(results: Iterable[dict[str, Any]], output: Path, dt: float) -> None:
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            (
                "sample_index",
                "input_agent",
                "observation_step",
                "time_seconds",
                "feature",
                "saliency_raw",
                "saliency_normalized",
            )
        )
        for result in results:
            raw = result["saliency_raw"]
            normalized = result["saliency_normalized"]
            steps = raw.shape[1]
            for input_agent in range(raw.shape[0]):
                for step in range(steps):
                    seconds = (step - (steps - 1)) * dt
                    for feature, feature_name in enumerate(FEATURE_NAMES):
                        writer.writerow(
                            (
                                result["sample_index"],
                                input_agent,
                                step,
                                f"{seconds:.6f}",
                                feature_name,
                                f"{raw[input_agent, step, feature]:.10g}",
                                f"{normalized[input_agent, step, feature]:.10g}",
                            )
                        )
