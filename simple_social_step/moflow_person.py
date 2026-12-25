"""MoFlow-Einflussdiagnose fuer eine Person mit vorab festgelegtem Szenenmodus.

Die bestehende MoFlow-Analyse (``saliency/run_student_dense_saliency.py``)
zeigt den Szenenmodus, der am besten zur echten Zukunft passt (Oracle-
Auswahl). Fuer einen fairen Bildvergleich mit der Social-GRU erzeugt dieses
Skript dieselbe Diagnose fuer einen *vorab festgelegten* Modus (Standard 0),
ohne die bestehende Analyse zu veraendern:

* gleiche Person (``select_dense_close_encounters`` mit den Parametern des
  F12-Jobs: Testszene 420, ID 166),
* gleicher Seed wie die bestehende Analyse (42 + Szenenindex), also dieselben
  zwanzig Szenenzukuenfte; nur die Auswahl aendert sich,
* gleicher Eingriff ``_leave_one_target_edge_out_effects`` (Kante j -> Ziel nur
  in Schritt t aus) und Decoder-Attention als Kantengewicht.

Ausgabe: ein NPZ im Format der bestehenden Analyse (``decoder_attention``,
``target_step_effect_m``, ``past``, ``future``, ``predictions``,
``selected_scene_mode``, ``agent_ids``) plus JSON mit Herkunft. Beides liest
``simple_social_step.compare_gif``.

    .venv/bin/python -m simple_social_step.moflow_person --mode-index 0
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from .common import now_iso, project_path, write_json
from .moflow_reference import resolve_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=None, help="Standard: F12-Student checkpoint_best.pt")
    parser.add_argument("--mode-index", type=int, default=0, help="vorab festgelegter Szenenmodus")
    parser.add_argument("--seed", type=int, default=42, help="wie run_student_dense_saliency.py")
    parser.add_argument("--split", choices=("test", "train"), default="test")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", default="outputs/simple_social_step/moflow_person")
    parser.add_argument("--reference-npz", default=(
        "test_outputs/bi2009_ar_hier_v2_12g_m8/analysis/student/student_saliency/anchor_01_scene_00420.npz"
    ), help="bestehende Oracle-Analyse zum Abgleich der zwanzig Zukuenfte")
    args = parser.parse_args()

    from data.dataloader_juelich import seq_collate_juelich
    from saliency.predict import _analyse_sample, _leave_one_target_edge_out_effects
    from saliency.run_student_dense_saliency import _direct_target_sender_mask
    from saliency.runtime import _load_runtime, _to_device
    from saliency.teacher_vector_field import select_dense_close_encounters

    from .person_influence import SELECTION_DEFAULTS

    checkpoint = resolve_checkpoint("student", args.checkpoint)
    runtime = _load_runtime({
        "model": {"checkpoint": str(checkpoint), "run_config": "auto", "device": args.device},
        "data": {"directory": "data/interim/moflow_bi2009", "subset": "bi2009", "split": args.split},
        "vector_field": {"enabled": False},
    })
    selection = select_dense_close_encounters(runtime, dt_seconds=0.4, **SELECTION_DEFAULTS)[0]
    mode = int(args.mode_index)
    target = selection.target_agent_index
    settings = {
        "mode": "index",
        "mode_index": mode,
        "agent_index": target,
        "future_steps": "all",
        "coordinates": "both",
        "method": "gradient",
        "normalization": "per_sample",
        "random_seed": args.seed,
        "capture_interactions": True,
    }
    result = _analyse_sample(runtime, selection.scene_index, settings)
    trace = result.get("interaction_trace")
    if not isinstance(trace, dict) or "attention" not in trace:
        raise RuntimeError("Kein Interaktions-Trace: JointAutoregressiveDecoder erforderlich.")
    attention = np.asarray(trace["attention"], dtype=np.float64)[0, mode, :, target, :]
    direct = _direct_target_sender_mask(attention, target)
    senders = np.flatnonzero(direct.any(axis=0)).astype(np.int64).tolist()

    batch = _to_device(seq_collate_juelich([runtime.dataset[selection.scene_index]]), runtime.device)
    input_key = (
        "past_traj" if bool(runtime.cfg.get("normalize_context", False)) and "past_traj" in batch
        else "past_traj_original_scale"
    )
    predictions = np.asarray(result["predictions"], dtype=np.float64)
    anchors = np.asarray(result["past"][:, -1], dtype=np.float64)
    baseline = torch.as_tensor(
        (predictions - anchors[None, :, None])[None], device=runtime.device, dtype=batch[input_key].dtype
    )
    effects = _leave_one_target_edge_out_effects(
        runtime, batch, baseline, mode_index=mode, target_agent_index=target,
        input_agent_indices=senders, seed=args.seed + selection.scene_index,
        input_key=input_key, active_step_mask=direct,
    )
    step_effect = np.full(attention.shape, np.nan)
    step_effect[:, senders] = np.asarray(effects["step_displacement_m"]).T

    scene = runtime.dataset.scenes[selection.scene_index]
    agent_ids = np.asarray(scene["agent_ids"].detach().cpu(), dtype=np.int64)
    future = np.asarray(result["future"], dtype=np.float64)
    errors = np.linalg.norm(predictions[:, target] - future[target][None], axis=-1)  # [K,F]

    reference = project_path(args.reference_npz)
    same_futures = None
    max_mode_ade_difference = None
    if reference.is_file():
        stored = np.load(reference, allow_pickle=False)
        if stored["predictions"].shape == predictions.shape:
            stored_errors = np.linalg.norm(
                stored["predictions"][:, target] - future[target][None], axis=-1
            ).mean(axis=1)
            max_mode_ade_difference = float(np.abs(stored_errors - errors.mean(axis=1)).max())
            # GPU- und CPU-Sampling unterscheiden sich numerisch leicht.
            same_futures = max_mode_ade_difference < 0.02

    output_dir = project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"moflow_student_scene{selection.scene_index:05d}_id{selection.target_agent_id}_mode{mode}"
    np.savez_compressed(
        output_dir / f"{stem}.npz",
        decoder_attention=attention,
        direct_target_sender=direct,
        target_step_effect_m=step_effect,
        past=np.asarray(result["past"], dtype=np.float64),
        future=future,
        predictions=predictions,
        selected_scene_mode=np.int64(mode),
        agent_ids=agent_ids,
    )
    oracle_mode = int(np.argmin(errors.mean(axis=1)))
    write_json(output_dir / f"{stem}.json", {
        "created": now_iso(),
        "checkpoint": str(checkpoint),
        "scene_index": int(selection.scene_index),
        "recording_name": selection.recording_name,
        "start_frame": int(selection.start_frame),
        "target_agent_id": int(selection.target_agent_id),
        "partner_agent_id": int(selection.partner_agent_id),
        "closest_step": int(selection.closest_step),
        "mode_index": mode,
        "mode_rule": "vorab festgelegt (GT-unabhaengig)",
        "seed": int(args.seed) + int(selection.scene_index),
        "same_twenty_futures_as_reference": same_futures,
        "max_target_mode_ade_difference_m": max_mode_ade_difference,
        "reference_npz": str(reference),
        "target_ade_m_by_mode": errors.mean(axis=1).tolist(),
        "target_fde_m_by_mode": errors[:, -1].tolist(),
        "target_best_mode_oracle": oracle_mode,
        "target_ade_m_fixed_mode": float(errors[mode].mean()),
        "target_fde_m_fixed_mode": float(errors[mode, -1]),
        "target_ade_m_mean_over_modes": float(errors.mean()),
    })
    print(
        f"MoFlow Szene {selection.scene_index}, ID {selection.target_agent_id}, Modus {mode}: "
        f"ADE {errors[mode].mean():.3f} m, FDE {errors[mode, -1]:.3f} m; gleiche Zukuenfte wie "
        f"Referenz: {same_futures} -> {output_dir / stem}.npz"
    )


if __name__ == "__main__":
    main()
