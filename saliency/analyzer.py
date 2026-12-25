"""Einstiegspunkt der Saliency-Analyse: Konfiguration laden, Samples durchgehen.

Die eigentliche Arbeit steckt in den Nachbarmodulen:

* :mod:`saliency.runtime`   -- Checkpoint/Config/Dataset laden (Student + Teacher)
* :mod:`saliency.predict`   -- Vorhersage und Gradienten-Saliency je Sample
* :mod:`saliency.selection` -- welche Samples analysiert werden
* :mod:`saliency.plotting`  -- Trajektorien-/Heatmap-Plots, Vektorfeld-Kontext, CSV
* :mod:`saliency.vector_field` -- raeumliches Bewegungsfeld der Nachbarn

Diese Datei buendelt sie nur noch zum kompletten Ablauf (:func:`run_analysis`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from . import ROOT
from .plotting import _build_vector_context, _plot_aggregate, _plot_sample, _write_csv
from .predict import FEATURE_NAMES, _analyse_sample, _analyse_teacher_sample
from .runtime import _load_runtime, _load_teacher_runtime, _load_yaml, _project_path
from .selection import _resolve_sample_indices
from .vector_field import plot_context_vector_field


def _vector_plot_kwargs(vector_settings: dict[str, Any], dpi: int) -> dict[str, Any]:
    """Von Student- und Teacher-Plot gemeinsam genutzte Darstellungsoptionen."""
    return {
        "arrow_seconds": float(vector_settings.get("arrow_seconds", 0.5)),
        "show_all_predictions": bool(vector_settings.get("show_all_predictions", True)),
        "dpi": dpi,
        "field_speed_threshold_mps": float(
            vector_settings.get("field_speed_threshold_mps", 0.05)
        ),
        "oncoming_warning_fraction": float(
            vector_settings.get("oncoming_warning_fraction", 0.2)
        ),
        "same_direction_cos": float(vector_settings.get("same_direction_cos", 0.3)),
        "opposite_direction_cos": float(vector_settings.get("opposite_direction_cos", -0.3)),
    }


def _apply_overrides(config: dict[str, Any], overrides: dict[str, Any] | None) -> None:
    if not overrides:
        return
    if overrides.get("checkpoint") is not None:
        config.setdefault("model", {})["checkpoint"] = overrides["checkpoint"]
    if overrides.get("sample_indices") is not None:
        analysis_cfg = config.setdefault("analysis", {})
        analysis_cfg["sample_indices"] = overrides["sample_indices"]
        # Explizite --samples gewinnen immer gegen eine konfigurierte
        # automatische Auswahl (z. B. sample_selection.mode: bidirectional).
        analysis_cfg.setdefault("sample_selection", {})["mode"] = "manual"
    if overrides.get("agent_index") is not None:
        config.setdefault("analysis", {})["agent_index"] = int(
            overrides["agent_index"]
        )
    if overrides.get("future_steps") is not None:
        config.setdefault("analysis", {})["future_steps"] = overrides[
            "future_steps"
        ]
    if overrides.get("output_directory") is not None:
        config.setdefault("output", {})["directory"] = overrides["output_directory"]
    if overrides.get("disable_vector_field"):
        config.setdefault("vector_field", {})["enabled"] = False
    if overrides.get("disable_teacher"):
        config.setdefault("teacher", {})["enabled"] = False


def run_analysis(
    config_path: str | Path,
    overrides: dict[str, Any] | None = None,
) -> Path:
    """Analyse ausfuehren und den Ausgabeordner zurueckgeben."""

    config_path = _project_path(config_path)
    config = _load_yaml(config_path)
    _apply_overrides(config, overrides)
    settings = config.get("analysis", {})
    output_settings = config.get("output", {})
    vector_settings = config.get("vector_field", {})
    vector_enabled = bool(vector_settings.get("enabled", True))

    runtime = _load_runtime(config)
    teacher_runtime = _load_teacher_runtime(config)
    if teacher_runtime is not None and not vector_enabled:
        raise ValueError(
            "teacher.enabled benoetigt zusaetzlich vector_field.enabled: true "
            "(der Teacher-Vergleich ist ausschliesslich eine Vektorfeld-Grafik)."
        )
    sample_indices = _resolve_sample_indices(settings, runtime)

    output_dir = _project_path(output_settings.get("directory", "outputs/saliency"))
    output_dir.mkdir(parents=True, exist_ok=True)
    dt = float(settings.get("dt_seconds", 0.4))
    dpi = int(output_settings.get("dpi", 150))

    print(f"Checkpoint: {runtime.checkpoint.relative_to(ROOT)}")
    print(f"Modell-Konfiguration: {runtime.model_config.relative_to(ROOT)}")
    if teacher_runtime is not None:
        print(f"Teacher-Checkpoint: {teacher_runtime.checkpoint.relative_to(ROOT)}")
    print(f"Analysierte Samples: {sample_indices}")

    results = []
    for sample_index in sample_indices:
        print(f"  Sample {sample_index}: Gradienten berechnen ...")
        result = _analyse_sample(runtime, sample_index, settings)
        if vector_enabled:
            scene, field, metrics = _build_vector_context(
                runtime, result, vector_settings, dt
            )
            result["context_metrics"] = metrics
            result["context_field"] = field
            result["context_scene"] = scene
        results.append(result)
        stem = f"sample_{sample_index:05d}"
        if bool(output_settings.get("save_png", True)):
            _plot_sample(result, output_dir / f"{stem}.png", dt, dpi)
            if vector_enabled:
                plot_context_vector_field(
                    result=result,
                    field=result["context_field"],
                    metrics=result["context_metrics"],
                    scene=result["context_scene"],
                    output=output_dir / f"{stem}_vector_field.png",
                    dt_seconds=dt,
                    model_label="Student",
                    **_vector_plot_kwargs(vector_settings, dpi),
                )
                if teacher_runtime is not None:
                    print(f"  Sample {sample_index}: Teacher-Vorhersage ...")
                    teacher_result = _analyse_teacher_sample(
                        runtime, teacher_runtime, sample_index, settings
                    )
                    teacher_scene, teacher_field, teacher_metrics = _build_vector_context(
                        runtime, teacher_result, vector_settings, dt
                    )
                    plot_context_vector_field(
                        result=teacher_result,
                        field=teacher_field,
                        metrics=teacher_metrics,
                        scene=teacher_scene,
                        output=output_dir / f"{stem}_vector_field_teacher.png",
                        dt_seconds=dt,
                        model_label="Teacher",
                        **_vector_plot_kwargs(vector_settings, dpi),
                    )
                    result["teacher_context_metrics"] = teacher_metrics
                    result["teacher_ade_m"] = float(
                        teacher_result["ade"][teacher_result["mode_indices"][0]]
                    )
        if bool(output_settings.get("save_npz", True)):
            arrays = {
                "saliency_raw": result["saliency_raw"],
                "saliency_normalized": result["saliency_normalized"],
                "past": result["past"],
                "future": result["future"],
                "predictions": result["predictions"],
                "ade": result["ade"],
                "selected_modes": np.asarray(result["mode_indices"]),
            }
            if vector_enabled:
                context_field = result["context_field"]
                context_scene = result["context_scene"]
                arrays.update(
                    {
                        "context_grid_x": context_field.x,
                        "context_grid_y": context_field.y,
                        "context_field_u": context_field.u,
                        "context_field_v": context_field.v,
                        "context_support": context_field.weight,
                        "context_mask": context_field.mask,
                        "scene_observed_trajectories": context_scene.trajectories[
                            :, : int(runtime.cfg.past_frames)
                        ],
                        "scene_index": np.asarray(context_scene.scene_index),
                        "scene_target_local_index": np.asarray(
                            context_scene.target_local_index
                        ),
                    }
                )
            np.savez_compressed(output_dir / f"{stem}.npz", **arrays)

    aggregate = np.stack(
        [result["saliency_normalized"] for result in results], axis=0
    ).mean(axis=0)
    agent_index = int(settings.get("agent_index", 0))
    if bool(output_settings.get("save_png", True)):
        _plot_aggregate(aggregate, agent_index, output_dir / "aggregate.png", dt, dpi)
    if bool(output_settings.get("save_npz", True)):
        np.savez_compressed(output_dir / "aggregate.npz", saliency=aggregate)
    if bool(output_settings.get("save_csv", True)):
        _write_csv(results, output_dir / "saliency_values.csv", dt)

    summary = {
        "checkpoint": str(runtime.checkpoint),
        "model_config": str(runtime.model_config),
        "teacher_checkpoint": str(teacher_runtime.checkpoint) if teacher_runtime else None,
        "analysis_config": str(config_path),
        "samples": [
            {
                "sample_index": result["sample_index"],
                "agent_index": result["agent_index"],
                "selected_modes": result["mode_indices"],
                "selected_mode_ade_m": [
                    float(result["ade"][index]) for index in result["mode_indices"]
                ],
                "scene_context": result.get("context_metrics"),
                "teacher_mode_ade_m": result.get("teacher_ade_m"),
                "teacher_scene_context": result.get("teacher_context_metrics"),
            }
            for result in results
        ],
        "feature_names": list(FEATURE_NAMES),
        "method": settings.get("method", "gradient"),
        "normalization": settings.get("normalization", "per_sample"),
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    return output_dir
