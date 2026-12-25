"""MoFlow und Social-GRU fuer dieselbe Person nebeneinander (GIF und Einzelbilder).

1. **Bester Social-GRU-Lauf**, nur anhand der Validierung ausgewaehlt
   (kleinste val ADE bei 4,8 s unter allen heruntergeladenen Laeufen ohne
   Ablationen). Testzahlen werden erst fuer den gewaehlten Lauf gelesen.
2. **MoFlow**: der F12-Student mit *vorab festgelegtem* Szenenmodus
   (``simple_social_step.moflow_person``, Standard Modus 0), also ohne Blick
   auf die Zukunft, wie die Social-GRU.
3. Beide Seiten nutzen dasselbe Layout, denselben physikalischen Filter und
   dieselbe Person (Testszene 420, ID 166). Jede Seite hat ihre eigene
   Farbskala, weil die Effekte sich um eine Groessenordnung unterscheiden.

Ausgaben unter ``outputs/simple_social_step/vergleich_id166/``:
``vergleich_nebeneinander.gif``, ``vergleich_schritt_XX.png``,
``vergleich_kanten.png``, ``zusammenfassung.png``, ``vergleich.json``.

    .venv/bin/python -m simple_social_step.compare_gif
    .venv/bin/python -m simple_social_step.compare_gif --social-run downloads/simple_social_step/full_seed42
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .common import now_iso, project_path, write_json
from .person_influence import (
    _moflow_helpers,
    moflow_person_masks,
    plot_moflow_comparison,
    plot_person_step,
)

if TYPE_CHECKING:
    from PIL import Image

ABLATION_MARKERS = ("nosocial", "smoke")


def select_best_run(root: Path) -> tuple[Path, list[dict[str, Any]]]:
    """Kleinste val ADE bei 4,8 s; Test wird dafuer nicht angesehen."""
    rows = []
    for manifest_path in sorted(root.glob("*/run_manifest.json")):
        run_dir = manifest_path.parent
        if any(marker in run_dir.name for marker in ABLATION_MARKERS):
            continue
        metrics_path = run_dir / "eval_val" / "metrics_val.json"
        if not metrics_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        val = json.loads(metrics_path.read_text(encoding="utf-8"))["protocols"]["social_gru"]
        model = manifest["settings"]["model"]
        rows.append({
            "run": run_dir.name,
            "val_ADE_4_8": val["ADE"][-1],
            "val_FDE_4_8": val["FDE"][-1],
            "seed": manifest["seed"],
            "bandwidth_m": model.get("bandwidth_m"),
            "pair_gate": bool(model.get("pair_gate", False)),
            "best_update": (manifest.get("best") or {}).get("update"),
            "run_label": manifest.get("run_label"),
        })
    if not rows:
        raise FileNotFoundError(f"Keine ausgewerteten Laeufe unter {root}")
    rows.sort(key=lambda row: row["val_ADE_4_8"])
    return root / rows[0]["run"], rows


def _load_social(run_dir: Path, person_dir_name: str) -> dict[str, Any]:
    folder = run_dir / person_dir_name
    data = np.load(folder / "person_influence.npz", allow_pickle=False)
    info = json.loads((folder / "person_influence.json").read_text(encoding="utf-8"))
    masks = {key[len("mask_"):]: data[key] for key in data.files if key.startswith("mask_")}
    geometry = {key[len("geometry_"):]: data[key] for key in data.files if key.startswith("geometry_")}
    effect = np.where(masks["physically_plausible"] | masks["rejected"], data["effect_m"], np.nan)
    return {
        "past": data["past"], "future": data["future"], "future_valid": data["future_valid"],
        "predictions": data["predictions"], "effects": effect, "weights": data["weight_share"],
        "masks": masks, "geometry": geometry, "agent_ids": data["agent_ids"], "target": int(data["target"]),
        "collective": np.linalg.norm(data["collective_effect_vector_m"], axis=-1), "info": info,
    }


def _scale(effects: np.ndarray, relevant: np.ndarray) -> float:
    values = np.where(relevant, effects, np.nan)
    return max(float(np.nanmax(values)) if np.isfinite(values).any() else 0.0, 1e-3)


def _side_by_side(left: np.ndarray, right: np.ndarray, title: str) -> "Image.Image":
    from PIL import Image, ImageDraw, ImageFont

    height = max(left.shape[0], right.shape[0])
    banner = 46
    canvas = Image.new("RGB", (left.shape[1] + right.shape[1], height + banner), "white")
    canvas.paste(Image.fromarray(left), (0, banner))
    canvas.paste(Image.fromarray(right), (left.shape[1], banner))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    draw.text((16, 11), title, fill=(20, 20, 20), font=font)
    draw.line([(left.shape[1], banner), (left.shape[1], height + banner)], fill=(160, 160, 160), width=2)
    return canvas


def summary_figure(path: Path, social_test: dict[str, Any], moflow_test: dict[str, Any] | None,
                   person: dict[str, float], best_run: str, rows: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    protocols = social_test["protocols"]
    table = [["Social-GRU (1 Pfad)", "fair",
              protocols["social_gru"]["ADE"][-1], protocols["social_gru"]["FDE"][-1]]]
    if moflow_test is not None:
        mp = moflow_test["protocols"]
        table += [
            ["MoFlow fester Modus 0 (1 Pfad)", "fair", mp["fixed_index"]["ADE"][-1], mp["fixed_index"]["FDE"][-1]],
            ["MoFlow Mittel der 20 Zukünfte", "fair, kein Sample",
             mp["mean_trajectory"]["ADE"][-1], mp["mean_trajectory"]["FDE"][-1]],
            ["MoFlow Best-of-20", "ORACLE", mp["all_samples"]["ADE_min"][-1], mp["all_samples"]["FDE_min"][-1]],
        ]
    table.append(["Constant Velocity", "fair",
                  protocols["constant_velocity"]["ADE"][-1], protocols["constant_velocity"]["FDE"][-1]])
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    for axis in (left, right):
        axis.set_axis_off()
    cells = [[name, kind, f"{ade:.3f}", f"{fde:.3f}"] for name, kind, ade, fde in table]
    rendered = left.table(cellText=cells, colLabels=["Modell", "Protokoll", "ADE 4,8 s [m]", "FDE 4,8 s [m]"],
                          loc="center", cellLoc="left", colWidths=[0.42, 0.22, 0.18, 0.18])
    rendered.auto_set_font_size(False)
    rendered.set_fontsize(10)
    rendered.scale(1, 1.6)
    left.set_title(f"Alle Testszenen: {protocols['social_gru']['num_target_slots']} Zielpersonen, "
                   f"{protocols['social_gru']['num_target_scenes']} Szenen", fontsize=11, loc="left")
    lines = [
        "Zielperson ID 166 (Testszene 420)",
        f"Social-GRU:           ADE {person['social_ade']:.3f} m · FDE {person['social_fde']:.3f} m",
        f"MoFlow Modus 0:     ADE {person['moflow_ade']:.3f} m · FDE {person['moflow_fde']:.3f} m",
        f"MoFlow Oracle-Modus {person['oracle_mode']}: ADE {person['oracle_ade']:.3f} m (nach Zukunft gewählt)",
        "",
        f"Social-GRU-Lauf: {best_run}",
        f"gewählt nach val ADE unter {len(rows)} Läufen",
    ]
    if len(rows) > 1:
        values = np.array([row["val_ADE_4_8"] for row in rows])
        lines.append(f"val ADE 4,8 s aller Läufe: {values.min():.3f}–{values.max():.3f} m")
    right.text(0.0, 0.95, "\n".join(lines), va="top", ha="left", fontsize=10.5, family="DejaVu Sans")
    fig.text(0.01, 0.01, "Best-of-20 wählt nach der echten Zukunft und begründet keine faire Rangfolge. "
             "Eine deterministische Regression tendiert zum Mittel, ein einzelnes Sample streut.",
             fontsize=8.5, color="0.35")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", default="downloads/simple_social_step")
    parser.add_argument("--social-run", default=None, help="Standard: bester Lauf nach Validierung")
    parser.add_argument("--person-dir", default="person_test_scene00420_id166")
    parser.add_argument("--moflow-npz", default=(
        "outputs/simple_social_step/moflow_person/moflow_student_scene00420_id166_mode0.npz"))
    parser.add_argument("--output-dir", default="outputs/simple_social_step/vergleich_id166")
    parser.add_argument("--duration-ms", type=int, default=900)
    args = parser.parse_args()

    from PIL import Image

    helpers = _moflow_helpers()
    rows: list[dict[str, Any]] = []
    if args.social_run:
        run_dir = project_path(args.social_run)
    else:
        run_dir, rows = select_best_run(project_path(args.runs_root))
    social = _load_social(run_dir, args.person_dir)
    agent_ids = social["agent_ids"]
    target = social["target"]
    moflow_path = project_path(args.moflow_npz)
    moflow = moflow_person_masks(moflow_path, agent_ids, int(agent_ids[target]), helpers)
    if moflow is None:
        raise ValueError("MoFlow-NPZ gehoert zu einer anderen Szene oder Person")
    moflow_info_path = moflow_path.with_suffix(".json")
    moflow_info = json.loads(moflow_info_path.read_text(encoding="utf-8")) if moflow_info_path.is_file() else {}
    mode = int(moflow["mode"])

    output_dir = project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    social_label = social["info"].get("run_label") or "Social-GRU"
    social_scale = _scale(social["effects"], social["masks"]["relevant"])
    moflow_scale = _scale(moflow["effects"], moflow["masks"]["relevant"])
    steps = social["predictions"].shape[1]
    frames = []
    for step in range(steps):
        left = plot_person_step(
            output_dir / f"_moflow_{step + 1:02d}.png", step, social["past"], social["future"],
            social["future_valid"], moflow["predictions"], target, agent_ids, moflow["effects"],
            moflow["attention"], moflow["masks"], moflow["geometry"], 0.0, moflow_scale, helpers,
            f"MoFlow F12-Student, fester Modus {mode}, Seed {moflow_info.get('seed', '?')}",
            model_label=f"MoFlow (fester Modus {mode})",
            prediction_label=f"Zielperson: MoFlow, Modus {mode} (vorab festgelegt)",
            weight_label="Attention", mass_label="Attention-Masse", show_collective=False,
        )
        right = plot_person_step(
            output_dir / f"_social_{step + 1:02d}.png", step, social["past"], social["future"],
            social["future_valid"], social["predictions"], target, agent_ids, social["effects"],
            social["weights"], social["masks"], social["geometry"], float(social["collective"][step]),
            social_scale, helpers, f"Social-GRU {run_dir.name}, {social_label}",
        )
        combined = _side_by_side(
            left, right,
            f"ID 166 · Schritt {0.4 * step:.1f}–{0.4 * (step + 1):.1f} s · links MoFlow "
            f"(Modus {mode}, ohne Blick auf die Zukunft) · rechts Social-GRU ({run_dir.name}) · "
            "eigene Farbskalen",
        )
        combined.save(output_dir / f"vergleich_schritt_{step + 1:02d}.png")
        frames.append(combined)
        for temporary in (output_dir / f"_moflow_{step + 1:02d}.png", output_dir / f"_social_{step + 1:02d}.png"):
            temporary.unlink(missing_ok=True)
    scaled = [frame.resize((frame.width * 2 // 3, frame.height * 2 // 3), Image.LANCZOS) for frame in frames]
    scaled[0].save(output_dir / "vergleich_nebeneinander.gif", save_all=True, append_images=scaled[1:],
                   duration=[args.duration_ms] * (steps - 1) + [2 * args.duration_ms], loop=0, optimize=True)

    comparison = plot_moflow_comparison(
        output_dir / "vergleich_kanten.png",
        {"effects": social["effects"], "masks": social["masks"], "weights": social["weights"],
         "collective": social["collective"]},
        moflow, agent_ids, target, f"Social-GRU {run_dir.name}", 0.4,
    )
    social_errors = np.linalg.norm(social["predictions"][target] - social["future"][target], axis=-1)
    moflow_errors = np.linalg.norm(moflow["predictions"][target] - social["future"][target], axis=-1)
    person = {
        "social_ade": float(social_errors.mean()), "social_fde": float(social_errors[-1]),
        "moflow_ade": float(moflow_errors.mean()), "moflow_fde": float(moflow_errors[-1]),
        "oracle_mode": int(moflow_info.get("target_best_mode_oracle", -1)),
        "oracle_ade": float(min(moflow_info.get("target_ade_m_by_mode", [np.nan]))),
    }
    social_test_path = run_dir / "eval_test" / "metrics_test.json"
    moflow_test_path = run_dir / "moflow_reference" / "moflow_student_test_metrics.json"
    social_test = json.loads(social_test_path.read_text(encoding="utf-8"))
    moflow_test = (json.loads(moflow_test_path.read_text(encoding="utf-8"))
                   if moflow_test_path.is_file() else None)
    summary_figure(output_dir / "zusammenfassung.png", social_test, moflow_test, person, run_dir.name,
                   rows or [{"run": run_dir.name}])
    write_json(output_dir / "vergleich.json", {
        "created": now_iso(),
        "social_run": str(run_dir),
        "selection": "kleinste val ADE bei 4,8 s" if rows else "manuell vorgegeben",
        "candidates_validation_only": rows,
        "moflow_npz": str(moflow_path),
        "moflow_mode": mode,
        "moflow_mode_rule": "vorab festgelegt, ohne Blick auf die Zukunft",
        "color_scales_cm": {"moflow": 100 * moflow_scale, "social_gru": 100 * social_scale},
        "person_errors_m": person,
        "per_step": comparison,
    })
    print(f"Social-GRU-Lauf: {run_dir.name}" + (f" (bester von {len(rows)} nach val ADE)" if rows else ""))
    for row in rows:
        print(f"  {row['run']:32s} val ADE {row['val_ADE_4_8']:.4f}  FDE {row['val_FDE_4_8']:.4f}  "
              f"Bandbreite {row['bandwidth_m']}  Paargewicht {row['pair_gate']}  Seed {row['seed']}")
    print(f"ID 166: Social-GRU ADE/FDE {person['social_ade']:.3f}/{person['social_fde']:.3f} m, "
          f"MoFlow Modus {mode} {person['moflow_ade']:.3f}/{person['moflow_fde']:.3f} m")
    print(f"Ausgabe: {output_dir}")


if __name__ == "__main__":
    main()
