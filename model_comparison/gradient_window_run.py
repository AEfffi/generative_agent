"""Command line: gradient weights in the moving eight-point window, MoFlow student, variants A and B.

    .venv/bin/python -m model_comparison.gradient_window_run \
      --moflow-checkpoint 'test_outputs/bi2009_ar_hier_v2_12g_m8/imle_bi2009/*/models/checkpoint_best.pt' \
      --split test --scene-index 420 --target-agent-id 166 --device cpu --num-threads 4 \
      --output-dir outputs/model_comparison/gradient_fenster_test420_id166

``--variant a`` or ``--variant b`` computes one variant only (default: both and their comparison).
``--render-npz <dir>/gradient_window.npz`` redraws a stored result without any inference.
Method and interpretation: ``model_comparison/GRADIENT_WINDOW.md``.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from simple_social_step.common import now_iso, resolve_device, write_json
from simple_social_step.data import DataSettings, _WithRecording, build_split
from spdiff_baseline.common import file_sha256
from spdiff_baseline.compare import causal_moflow_batch, load_moflow_runtime, predict_moflow, validate_moflow_config

from .gradient_window import point_weights, reanchored_jacobians, rollout, target_jacobians
from .gradient_window_render import build_views, render_all
from .run import checkpoint_path, select_scene

LIMITS = [
    "Lokale Empfindlichkeit des Modells für sehr kleine Verschiebungen, keine menschliche Kausalität.",
    "Variante A erklärt die normale Vorhersage; das Fenster ist eine Ansicht, das Gedächtnis reicht weiter zurück (Spalte 'älter').",
    "Variante B gibt dem Student seine eigenen Vorhersagen als Vergangenheit; dafür wurde er nicht trainiert, und seine Bahn ist eine andere als in A.",
    "Eine Szene und eine Person zeigen ein Verhalten; sie ergeben keine Modellbewertung.",
    "Die Kollisionszeit-Merkmale (TTC) des Decoders sind bei fast gleich schnellen Nachbarn sehr steil; dort gilt "
    "der Gradient nur für Verschiebungen weit unter 1 mm (siehe a_shift_checks, b_shift_checks).",
]
DEFINITIONS = {
    "output": "Bewegung der Zielperson vom Punkt zur Zeit s zum Punkt s+1 (dx, dy) in Metern",
    "inputs": "x/y-Position jeder Person zu jeder früheren Zeit (beobachtet oder vorhergesagt); alle anderen Punkte bleiben fest",
    "variant_a": "echter Ablauf: der Student rechnet die zwölf Schritte einmal; vorhergesagte Punkte sind eigene Eingaben",
    "variant_b": "neu verankert: nach jedem Schritt Neustart mit den letzten acht Punkten als Vergangenheit, gleiches Rauschen, nur der erste Schritt zählt, Fortsetzung mit der festgelegten Zukunft",
    "weight": "diag(J^T J) summiert über x und y des Punkts; Mittel über die Zukünfte",
    "gain_cm_per_cm": "Wurzel aus Gewicht/2: Änderung der Bewegung in cm je cm Verschiebung (quadratisch über die Richtung gemittelt)",
    "window": "die acht Punkte vor der Bewegung (Startpunkt und sieben davor); in Variante B die echte Modelleingabe",
    "older": "alle früheren Punkte; sie wirken in Variante A über Plan und Gedächtnis, in Variante B gar nicht",
    "correction": "Bewegung minus feste Trägheit (vorige Bewegung) = dt^2 * gelernte Beschleunigung",
    "coherence": "|Mittel_k J_k|^2 / Mittel_k |J_k|^2 für beobachtete Punkte: 1 = alle Zukünfte reagieren gleich",
    "shift_checks": "je Schritt der stärkste Nachbarpunkt wirklich um check_shift_m verschoben (alle anderen Punkte fest); bestätigt, wenn die Reaktion zwischen halbem und doppeltem Gradienten liegt",
}


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def save_bundle(path: Path, arrays: dict, meta: dict) -> None:
    np.savez_compressed(path, **{name: np.asarray(value) for name, value in arrays.items()})
    write_json(path.with_name("gradient_window_meta.json"), meta)


def load_bundle(path: Path):
    data = np.load(path, allow_pickle=False)
    meta = json.loads(path.with_name("gradient_window_meta.json").read_text(encoding="utf-8"))
    return {name: data[name] for name in data.files}, meta


def shift_checks(jacobian, respond, *, target, ids, past, shift_m, window_axis):
    """Per step: shift the strongest neighbour point by ``shift_m`` (all other points fixed) and compare.

    ``respond(step, agent, index, coordinate, offset)`` returns the target movement of that step in
    every listed future ``[M,2]`` with this one point moved. The gradient is exact for infinitesimal
    shifts (the tests compare it with central differences in float64); this check asks whether it
    still describes a realistic shift of about a centimetre.
    """
    weights = point_weights(jacobian).mean(axis=0)
    weights[:, target] = 0.0
    checks = []
    for step in range(weights.shape[0]):
        agent, index = np.unravel_index(np.argmax(weights[step]), weights[step].shape)
        coordinate = int(np.argmax(np.square(jacobian[:, step, :, agent, index]).sum(axis=(0, 1))))
        shifted = (respond(step, agent, index, coordinate, shift_m)
                   - respond(step, agent, index, coordinate, -shift_m)) / (2 * shift_m)
        linear = jacobian[:, step, :, agent, index, coordinate].astype(np.float64)
        gradient_gain = float(np.sqrt(np.square(linear).sum(axis=1).mean()))
        shifted_gain = float(np.sqrt(np.square(shifted).sum(axis=1).mean()))
        checks.append({"step": step + 1, "person_id": int(ids[agent]), "agent_index": int(agent),
                       "index": int(index), "window_position": int(index) - (past - 1 if window_axis else step + past - 1),
                       "coordinate": "xy"[coordinate], "shift_m": shift_m,
                       "gradient_cm_per_cm": gradient_gain, "shifted_cm_per_cm": shifted_gain,
                       "ratio": shifted_gain / gradient_gain if gradient_gain > 0 else float("nan")})
    return checks


def _log_checks(name: str, checks: list) -> None:
    for check in checks:
        _log(f"{name} Gegenprobe Schritt {check['step']}: ID {check['person_id']}, Punkt {check['window_position']} – "
             f"Gradient {check['gradient_cm_per_cm']:.4f}, {100 * check['shift_m']:g} cm verschoben "
             f"{check['shifted_cm_per_cm']:.4f} cm/cm")


def compute(args) -> tuple[dict, dict]:
    variants = ("a", "b") if args.variant == "both" else (args.variant,)
    device = resolve_device(args.device)
    checkpoint = checkpoint_path(args.moflow_checkpoint)
    settings = DataSettings(directory=args.data_dir, subset=args.subset)
    runtime = load_moflow_runtime(checkpoint, "student", settings, device)
    modes_total = int(runtime.cfg.denoising_head_preds)
    validate_moflow_config(runtime.cfg, settings, modes_total)
    cfg = copy.deepcopy(runtime.cfg)
    for name in ("fut_traj_min", "fut_traj_max"):
        cfg[name] = torch.as_tensor(cfg[name]).cpu().tolist()
    dataset = build_split(settings, args.split, cfg)
    index, target, selection_rule = select_scene(dataset, settings.dt, args.scene_index, args.target_agent_id)
    from data.dataloader_juelich import seq_collate_juelich

    item = _WithRecording(dataset)[index]
    raw = seq_collate_juelich([item])
    batch = causal_moflow_batch(raw, runtime.device)
    seed = args.seed + index
    if not 0 <= args.fixed_index < modes_total:
        raise ValueError("fixed-index is outside the generated scene modes")
    modes = list(range(modes_total)) if args.modes is None else sorted(set(args.modes) | {args.fixed_index})
    if not all(0 <= mode < modes_total for mode in modes):
        raise ValueError(f"--modes must lie in 0..{modes_total - 1}")
    row = modes.index(args.fixed_index)

    start = time.perf_counter()
    reference = predict_moflow(runtime, "student", raw, seed)[0]
    position = batch["past_traj_original_scale"][..., :2].detach().clone().requires_grad_(True)
    result = rollout(runtime, batch, position, seed=seed)
    checks = {
        "features_max_abs_difference": float((result["features"] - batch["past_traj_original_scale"]).abs().max()),
        "normalized_max_abs_difference": float((result["past_traj"] - batch["past_traj"]).abs().max()),
        "prediction_max_abs_difference_m": float((result["absolute"] - reference).abs().max()),
    }
    if max(checks["features_max_abs_difference"], checks["normalized_max_abs_difference"]) > 1e-5:
        raise ValueError(f"Rebuilt input channels differ from the loader: {checks}")
    if checks["prediction_max_abs_difference_m"] > 1e-4:
        raise ValueError(f"Prediction with separate points differs from the normal prediction: {checks}")
    past = position.shape[2]
    ids = raw["agent_ids"][0].numpy()
    _log(f"Szene {index}, Zielperson {int(ids[target])} (Index {target}), {position.shape[1]} Personen; "
         f"Eingaben exakt nachgebaut, Vorhersage weicht um {1000 * checks['prediction_max_abs_difference_m']:.4f} mm ab")
    arrays = {
        "past": batch["past_traj_original_scale"][0, ..., :2].cpu().numpy(),
        "past_valid": batch["past_valid_mask"][0].cpu().numpy(),
        "context": batch["context_mask"][0].cpu().numpy(),
        "future": (raw["fut_traj_original_scale"][0] + raw["past_traj_original_scale"][0, :, -1:, :2]).numpy(),
        "future_valid": raw["future_valid_mask"][0].numpy(), "agent_ids": ids, "modes": np.asarray(modes),
    }
    common = {"target": target, "ids": ids, "past": past, "shift_m": args.check_shift_m}

    if "a" in variants:
        jacobians = target_jacobians(result, position, target, modes,
                                     progress=lambda done, total: _log(f"Variante A: Zukunft {done}/{total}"))
        later = torch.autograd.grad(result["movement"][modes[0], target, 2, 0], result["leaves"][2:],
                                    retain_graph=True, allow_unused=True)
        checks["a_later_points_zero_gradient"] = all(grad is None or not torch.count_nonzero(grad) for grad in later)

        def respond_a(step, agent, index, coordinate, offset):
            moved, shifts = position.detach().clone(), {}
            if index < past:
                moved[0, agent, index, coordinate] += offset
            else:
                shift = torch.zeros_like(result["leaves"][0])
                shift[0, :, agent, coordinate] = offset
                shifts[int(index) - past + 1] = shift
            # A grad-enabled input keeps the gradient pass's numerical path (no inference fast path).
            other = rollout(runtime, batch, moved.requires_grad_(True), seed=seed, replay=result["states"],
                            shifts=shifts)
            return other["movement"][modes, target, step].detach().double().cpu().numpy()

        checks["a_shift_checks"] = shift_checks(jacobians["movement"], respond_a, window_axis=False, **common)
        arrays.update(a_jacobian_movement=jacobians["movement"], a_jacobian_inertia=jacobians["inertia"],
                      a_predicted=result["absolute"].detach().cpu().numpy()[modes])
        _log_checks("A", checks["a_shift_checks"])

    if "b" in variants:
        b = reanchored_jacobians(runtime, batch, position, target, modes, seed=seed, fixed_index=args.fixed_index,
                                 progress=lambda done, total: _log(f"Variante B: Neustart {done}/{total}"))

        def respond_b(step, agent, index, coordinate, offset):
            moved = torch.as_tensor(b["windows"][step], device=runtime.device)[None].clone()
            moved[0, agent, index, coordinate] += offset
            valid = torch.as_tensor(b["window_valid"][step], device=runtime.device)[None]
            other = rollout(runtime, {**batch, "past_valid_mask": valid}, moved.requires_grad_(True), seed=seed)
            return other["movement"][modes, target, 0].detach().double().cpu().numpy()

        checks["b_shift_checks"] = shift_checks(b["movement"], respond_b, window_axis=True, **common)
        checks["b_first_restart_prediction_max_abs_difference_m"] = float(
            np.abs(b["next_points"][0] - reference[modes, :, 0].cpu().numpy()).max())
        arrays.update(b_jacobian_movement=b["movement"], b_jacobian_inertia=b["inertia"], b_windows=b["windows"],
                      b_window_valid=b["window_valid"], b_next_points=b["next_points"])
        _log_checks("B", checks["b_shift_checks"])
        if "a" in variants:
            checks["first_step_a_equals_b_max_abs_difference"] = float(
                np.abs(arrays["a_jacobian_movement"][:, 0, :, :, :past] - b["movement"][:, 0]).max())
            checks["target_path_difference_a_b_m"] = np.linalg.norm(
                arrays["a_predicted"][row, target] - b["next_points"][:, row, target], axis=-1).round(5).tolist()
            _log(f"Erster Schritt A und B: Abweichung der Gradienten "
                 f"{checks['first_step_a_equals_b_max_abs_difference']:.2e}; Zielbahnen nach 12 Schritten "
                 f"{100 * checks['target_path_difference_a_b_m'][-1]:.1f} cm auseinander")

    meta = {
        "created": now_iso(), "variants": list(variants),
        "split": args.split, "scene_index": index, "recording_name": item["recording_name"],
        "start_frame": int(item["start_frame"]), "target_index": int(target), "target_agent_id": int(ids[target]),
        "selection_rule": selection_rule, "dt": float(settings.dt), "past_frames": int(settings.past_frames),
        "future_frames": int(settings.future_frames), "seed": args.seed, "scene_seed": seed,
        "fixed_index": args.fixed_index, "modes": modes, "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint), "model_config": str(runtime.model_config),
        "data_dir": str(settings.path), "subset": settings.subset, "checks": checks,
        "timing": {"seconds": time.perf_counter() - start, "device": str(device), "threads": torch.get_num_threads()},
        "definitions": DEFINITIONS, "limitations": LIMITS,
    }
    return arrays, meta


def write_tables(folder: Path, arrays: dict, meta: dict, view) -> None:
    ids, target, dt = arrays["agent_ids"], meta["target_index"], meta["dt"]
    past, future = meta["past_frames"], meta["future_frames"]
    summary, valid = view.summary, view.path_valid
    distance = np.linalg.norm(view.path - view.path[target][None], axis=-1)
    move, corr = summary["movement"], summary["correction"]
    with (folder / "gewichte.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["step", "from_time_s", "person_id", "is_target", "time_s", "window_position",
                         "region", "source", "diag_jtj_movement", "gain_movement_cm_per_cm", "share_movement",
                         "diag_jtj_correction", "gain_correction_cm_per_cm", "share_correction",
                         "diag_jtj_movement_fixed_sample", "coherence", "distance_to_target_m"])
        for step in range(future):
            first = step if view.key == "b" else 0  # variant B has no inputs before its window
            for agent in np.flatnonzero(arrays["context"]):
                for time_index in range(first, min(step + past, past + future - 1)):
                    if not valid[agent, time_index]:
                        continue
                    region = "window" if summary["window"][step, time_index] else "older"
                    coherence = summary["coherence"][step, agent, time_index] if time_index < past else np.nan
                    writer.writerow([step + 1, round(step * dt, 2), int(ids[agent]), int(agent == target),
                                     round((time_index - past + 1) * dt, 2), time_index - (step + past - 1), region,
                                     "observed" if time_index < past else "predicted",
                                     f"{move['weights'][step, agent, time_index]:.6e}",
                                     f"{move['gain'][step, agent, time_index]:.6e}",
                                     f"{move['share'][step, agent, time_index]:.6e}",
                                     f"{corr['weights'][step, agent, time_index]:.6e}",
                                     f"{corr['gain'][step, agent, time_index]:.6e}",
                                     f"{corr['share'][step, agent, time_index]:.6e}",
                                     f"{move['fixed_weights'][step, agent, time_index]:.6e}",
                                     "" if np.isnan(coherence) else f"{coherence:.4f}",
                                     round(float(distance[agent, step + past - 1]), 4)])
    with (folder / "personen_je_schritt.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["step", "person_id", "is_target", "window_share_movement", "older_share_movement",
                         "window_share_correction", "older_share_correction", "distance_at_start_m"])
        for step in range(future):
            order = np.argsort(-(corr["window_share"][step] + corr["older_share"][step]))
            for agent in order:
                if not arrays["context"][agent]:
                    continue
                writer.writerow([step + 1, int(ids[agent]), int(agent == target),
                                 f"{move['window_share'][step, agent]:.6f}", f"{move['older_share'][step, agent]:.6f}",
                                 f"{corr['window_share'][step, agent]:.6f}", f"{corr['older_share'][step, agent]:.6f}",
                                 round(float(distance[agent, step + past - 1]), 4)])


def write_outputs(output: Path, arrays: dict, meta: dict, *, top_k: int, dpi: int, duration_ms: int) -> None:
    views = build_views(arrays, meta)
    for view in views.values():
        folder = output / f"variante_{view.key}"
        folder.mkdir(exist_ok=True)
        write_tables(folder, arrays, meta, view)
    render_all(output, arrays, meta, views, top_k=top_k, dpi=dpi, duration_ms=duration_ms)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--moflow-checkpoint")
    parser.add_argument("--data-dir", default="data/interim/moflow_bi2009")
    parser.add_argument("--subset", default="bi2009")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--scene-index", type=int)
    parser.add_argument("--target-agent-id", type=int)
    parser.add_argument("--variant", choices=("a", "b", "both"), default="both",
                        help="a = real rollout, b = re-anchored after every step, both = both plus comparison")
    parser.add_argument("--seed", type=int, default=42, help="scene seed = seed + scene index, as in the other exports")
    parser.add_argument("--fixed-index", type=int, default=0,
                        help="future drawn on the map and continued in variant B, chosen before looking at the outcome")
    parser.add_argument("--modes", type=int, nargs="+", help="subset of futures for a quick run (default: all)")
    parser.add_argument("--check-shift-m", type=float, default=0.01,
                        help="shift of the strongest neighbour point per step for the plausibility check")
    parser.add_argument("--top-k", type=int, default=6, help="neighbours shown by name in the figures")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--dpi", type=int, default=110)
    parser.add_argument("--duration-ms", type=int, default=1100)
    parser.add_argument("--render-npz", help="redraw a stored gradient_window.npz without inference")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    torch.set_num_threads(max(1, args.num_threads))
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    if args.render_npz:
        arrays, meta = load_bundle(Path(args.render_npz).resolve())
    else:
        if not args.moflow_checkpoint:
            parser.error("--moflow-checkpoint is required unless --render-npz is given")
        arrays, meta = compute(args)
        save_bundle(output / "gradient_window.npz", arrays, meta)
    write_outputs(output, arrays, meta, top_k=args.top_k, dpi=args.dpi, duration_ms=args.duration_ms)
    _log(f"Geschrieben: {output}")


if __name__ == "__main__":
    main()
