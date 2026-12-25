"""Szenenmittel statt Einzelperson: alle Zielpersonen einer Szene, beide Modelle.

Fuer die Vergleichsszene (Standard Testszene 420) wird der Fehler jeder
Person mit vollstaendiger Vergangenheit und Zukunft (strikte Kohorte) fuer
beide Modelle berechnet und ueber die Szene gemittelt:

* Social-GRU: Vorhersage aus der Personenanalyse des gewaehlten Laufs
  (``person_influence.npz``, alle Personen der Szene),
* MoFlow: dieselben zwanzig Szenenzukuenfte wie im Nebeneinander-GIF
  (``moflow_person``-NPZ): fester Modus 0 (fair), Mittelwert der zwanzig
  Zukuenfte (fair, kein Sample) und je Person beste der zwanzig (ORACLE).

    .venv/bin/python -m simple_social_step.scene_average
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from .common import now_iso, project_path, write_json
from .data import DataSettings, build_split, loader_config

BLUE, AQUA, GRAY, INK = "#2a78d6", "#1baf7a", "#8a8985", "#0b0b0b"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--social-run", default=None, help="Standard: Lauf aus vergleich.json")
    parser.add_argument("--person-dir", default="person_test_scene00420_id166")
    parser.add_argument("--moflow-npz", default=(
        "outputs/simple_social_step/moflow_person/moflow_student_scene00420_id166_mode0.npz"))
    parser.add_argument("--comparison-json", default="outputs/simple_social_step/vergleich_id166/vergleich.json")
    parser.add_argument("--output-dir", default="outputs/simple_social_step/vergleich_id166")
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if args.social_run:
        run_dir = project_path(args.social_run)
    else:
        run_dir = project_path(json.loads(project_path(args.comparison_json).read_text())["social_run"])
    social = np.load(run_dir / args.person_dir / "person_influence.npz", allow_pickle=False)
    info = json.loads((run_dir / args.person_dir / "person_influence.json").read_text())
    moflow = np.load(project_path(args.moflow_npz), allow_pickle=False)
    if not np.array_equal(social["agent_ids"], moflow["agent_ids"]):
        raise ValueError("Personen der beiden Dateien stimmen nicht ueberein")

    settings = DataSettings()
    dataset = build_split(settings, info["split"], loader_config(settings))
    scene = dataset.scenes[int(info["scene_index"])]
    if not np.array_equal(scene["agent_ids"].numpy(), social["agent_ids"]):
        raise ValueError("Szene im Datensatz passt nicht zur Personenanalyse")
    strict = scene["target_mask"].numpy().astype(bool)
    future = social["future"]
    ids = social["agent_ids"][strict]

    gru = np.linalg.norm(social["predictions"][strict] - future[strict], axis=-1)  # [N,12]
    samples = np.linalg.norm(moflow["predictions"][:, strict] - future[strict][None], axis=-1)  # [K,N,12]
    mode = int(moflow["selected_scene_mode"])
    curves = {
        "Social-GRU (1 Pfad)": gru,
        f"MoFlow Modus {mode} (1 Pfad)": samples[mode],
        "MoFlow Mittelwert der 20": np.linalg.norm(
            moflow["predictions"][:, strict].mean(axis=0) - future[strict], axis=-1),
        "MoFlow beste von 20 je Person (ORACLE)": samples[
            samples.mean(axis=2).argmin(axis=0), np.arange(strict.sum())],
    }
    summary = {
        name: {"ADE_m": float(err.mean()), "FDE_m": float(err[:, -1].mean()),
               "FDE_median_m": float(np.median(err[:, -1]))}
        for name, err in curves.items()
    }
    gru_fde = gru[:, -1]
    moflow_fde = samples[mode][:, -1]
    gru_better = int((gru_fde < moflow_fde).sum())

    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.25, 1]})
    time = 0.4 * np.arange(1, 13)
    styles = {
        "Social-GRU (1 Pfad)": dict(color=BLUE, lw=2.6),
        f"MoFlow Modus {mode} (1 Pfad)": dict(color=AQUA, lw=2.4),
        "MoFlow Mittelwert der 20": dict(color=AQUA, lw=1.8, ls=(0, (4, 2))),
        "MoFlow beste von 20 je Person (ORACLE)": dict(color=GRAY, lw=1.6, ls=(0, (1, 2))),
    }
    for name, err in curves.items():
        mean = err.mean(axis=0)
        left.plot(time, mean, marker="o", ms=3.5, label=f"{name}: FDE {mean[-1]:.2f} m", **styles[name])
    left.set_xlabel("Vorhersagezeit [s]")
    left.set_ylabel("mittlerer Positionsfehler [m]")
    left.set_ylim(bottom=0)
    left.set_xticks(time[1::2])
    left.grid(alpha=0.25)
    left.legend(fontsize=9, loc="upper left", frameon=False)
    left.set_title(f"Mittel über alle {strict.sum()} Personen der Szene", fontsize=11, loc="left")

    limit = 1.05 * max(gru_fde.max(), moflow_fde.max())
    right.plot([0, limit], [0, limit], color=GRAY, lw=1, ls=(0, (3, 3)))
    right.scatter(moflow_fde, gru_fde, s=26, color=BLUE, alpha=0.7, edgecolor="white", linewidth=0.5)
    focus = np.flatnonzero(ids == 166)
    if len(focus):
        right.scatter(moflow_fde[focus], gru_fde[focus], s=90, facecolor="none", edgecolor=INK, linewidth=1.5)
        right.annotate("ID 166", (moflow_fde[focus][0], gru_fde[focus][0]), xytext=(8, -4),
                       textcoords="offset points", fontsize=9)
    right.set_xlim(0, limit)
    right.set_ylim(0, limit)
    right.set_aspect("equal")
    right.set_xlabel(f"MoFlow Modus {mode}: Endabweichung [m]")
    right.set_ylabel("Social-GRU: Endabweichung [m]")
    right.grid(alpha=0.25)
    box = {"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "0.8", "alpha": 0.9}
    right.text(0.03 * limit, 0.97 * limit, f"über der Linie: MoFlow genauer\n({strict.sum() - gru_better} Personen)",
               fontsize=9, va="top", color=AQUA, fontweight="bold", bbox=box)
    right.text(0.97 * limit, 0.60 * limit, f"unter der Linie: Social-GRU genauer\n({gru_better} Personen)",
               fontsize=9, ha="right", va="top", color=BLUE, fontweight="bold", bbox=box)
    right.set_title("Jede Person einzeln (Endabweichung bei 4,8 s)", fontsize=11, loc="left")
    fig.suptitle(
        f"Testszene {info['scene_index']} ({info['recording_name']}, Frame {info['start_frame']}): "
        f"Social-GRU ({run_dir.name}) gegen MoFlow F12-Student", fontsize=12, x=0.01, ha="left")
    fig.text(0.01, -0.02, "Strikte Kohorte: vollständige Vergangenheit und Zukunft. MoFlow: dieselben 20 Zukünfte "
             "wie im Nebeneinander-GIF. Die Oracle-Kurve wählt je Person nach der echten Zukunft "
             "und ist kein fairer Vergleich.", fontsize=8.5, color="0.35")
    output_dir = project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "szene_mittel.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    write_json(output_dir / "szene_mittel.json", {
        "created": now_iso(),
        "social_run": str(run_dir),
        "scene_index": info["scene_index"],
        "num_persons": int(strict.sum()),
        "summary": summary,
        "social_gru_more_accurate_fde": gru_better,
        "per_person": [
            {"id": int(i), "social_gru_fde_m": float(a), f"moflow_mode{mode}_fde_m": float(b)}
            for i, a, b in zip(ids, gru_fde, moflow_fde)
        ],
    })
    for name, values in summary.items():
        print(f"{name:42s} ADE {values['ADE_m']:.3f} m  FDE {values['FDE_m']:.3f} m")
    print(f"Social-GRU genauer bei {gru_better} von {strict.sum()} Personen -> {output_dir / 'szene_mittel.png'}")


if __name__ == "__main__":
    main()
