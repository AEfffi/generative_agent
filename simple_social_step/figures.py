"""Pilotbilder aus tatsaechlich trainierten Gewichten und gespeicherten Ergebnissen.

Erzeugt im Lauf-Ordner ``figures_<split>/``:

1. ``01_architektur.png``        Schema (keine Ergebnisse)
2. ``02_szene.png``              reale Szene: Vergangenheit, echte Zukunft,
                                 Social-GRU, Constant Velocity (+ MoFlow)
3. ``03_fehlerkurve.png``        Fehler je Schritt, Endabweichung bei 4,8 s
4. ``04_eingriff.png``           Original gegen einmal abgeschalteten Nachbarn
5. ``05_direkte_effekte.png``    alle Kanten einer festen Szenenauswahl:
                                 direkter Effekt gegen Abstand
und ``figures_manifest.json`` mit Checkpoint, Seed, Trainingsumfang und Szene.

Voraussetzung: ``evaluate`` und ``intervention`` wurden fuer den Split
ausgefuehrt (Standardpfade im Lauf-Ordner). Beispiel::

    .venv/bin/python -m simple_social_step.figures \
        --run-dir outputs/simple_social_step/pilot_seed42 --split val \
        --moflow-metrics outputs/simple_social_step/moflow_reference/moflow_student_val_metrics.json
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from .common import now_iso, project_path, write_json  # noqa: E402

# Validierte Referenzpalette (dataviz, Slots 1-3 bestehen alle Paarpruefungen).
SERIES = {
    "social_gru": "#2a78d6",
    "constant_velocity": "#eb6834",
    "moflow": "#1baf7a",
}
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#8a8985"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": INK_MUTED,
        "axes.labelcolor": INK_SECONDARY,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "text.color": INK,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "legend.frameon": False,
    }
)


def _badge(fig, text: str) -> None:
    """Herkunftszeile unterhalb aller Achsen (bbox_inches='tight' erweitert die Flaeche)."""
    fig.text(0.01, -0.01, text, fontsize=8, color=INK_SECONDARY, ha="left", va="top", wrap=True)


# ---------------------------------------------------------------------- #
# 1. Architektur
# ---------------------------------------------------------------------- #
def architecture_figure(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(13, 3.9))
    ax.set_axis_off()
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 3.7)
    boxes = [
        (0.1, "Beobachtete\nVergangenheit\n8 Punkte (3,2 s)\nRohpositionen in m"),
        (2.75, "History-GRU\nje Person\n(maskiert,\ngeteilte Gewichte)"),
        (5.4, "Soziale Schrittzelle\nNachricht j→i aus\nrel. Position, rel. Tempo\nund Zustaenden,\nGauss-Distanzgewicht"),
        (8.05, "Kopf\nnaechste Verschiebung\nΔ = (Δx, Δy),\nalle gleichzeitig"),
        (10.7, "neue Position\n= Position + Δ\n(nach 0,4 s)"),
    ]
    width, height, y = 2.25, 1.8, 1.2
    for x, label in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, y), width, height, boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor="#eef4fc" if "Schritt" in label or "Kopf" in label else "#f3f2ef",
                edgecolor=SERIES["social_gru"] if "Schritt" in label or "Kopf" in label else INK_MUTED,
                linewidth=1.2,
            )
        )
        ax.text(x + width / 2, y + height / 2, label, ha="center", va="center", fontsize=9)
    for (x0, _), (x1, _) in zip(boxes[:-1], boxes[1:]):
        ax.add_patch(
            FancyArrowPatch((x0 + width, y + height / 2), (x1, y + height / 2),
                            arrowstyle="-|>", mutation_scale=12, color=INK_SECONDARY, linewidth=1.2)
        )
    ax.add_patch(
        FancyArrowPatch((10.7 + width / 2, y), (5.4 + width / 2, y),
                        connectionstyle="arc3,rad=-0.35", arrowstyle="-|>", mutation_scale=12,
                        color=SERIES["social_gru"], linewidth=1.5)
    )
    ax.text(8.2, 0.15, "12 x frei fortsetzen: nur eigene Vorhersagen, Hidden State bleibt erhalten",
            ha="center", va="center", fontsize=9, color=SERIES["social_gru"])
    ax.text(0.1, 3.5, "Social-GRU: genau eine naechste Bewegung pro Modellschritt",
            fontsize=12, fontweight="bold", ha="left")
    _badge(fig, "Schema, keine Ergebnisse. Gate-Eingriff: Nachricht j→i in genau einem Schritt h "
                "abschalten (Nenner fest, eigener Zweig bleibt).")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------- #
# 2. Szene
# ---------------------------------------------------------------------- #
def _match_moflow(moflow: dict[str, np.ndarray] | None, row: dict[str, Any]) -> np.ndarray | None:
    if moflow is None:
        return None
    hits = np.flatnonzero(
        (moflow["dataset_index"] == row["dataset_index"])
        & (moflow["scene_id"] == row["scene_id"])
        & (moflow["start_frame"] == row["start_frame"])
        & (moflow["recording_name"] == row["recording_name"])
    )
    if len(hits) != 1:
        return None
    return moflow["pred_fixed_index"][hits[0]]


def scene_figure(
    path: Path,
    predictions: dict[str, np.ndarray],
    scene_row: int,
    receiver: int,
    moflow: dict[str, np.ndarray] | None,
    title_note: str,
    window_m: float = 3.0,
    neighbours: int = 6,
    sender: int | None = None,
) -> dict[str, Any]:
    mask = predictions["agent_mask"][scene_row].astype(bool)
    past = predictions["past_position"][scene_row]
    past_valid = predictions["past_valid"][scene_row].astype(bool)
    future = predictions["future_position"][scene_row]
    future_valid = predictions["future_valid"][scene_row].astype(bool)
    social = predictions["pred_social_gru"][scene_row]
    cv = predictions["pred_constant_velocity"][scene_row]
    row = {
        key: predictions[key][scene_row].item() if predictions[key][scene_row].ndim == 0
        else predictions[key][scene_row]
        for key in ("dataset_index", "scene_id", "start_frame", "recording_name")
    }
    moflow_prediction = _match_moflow(moflow, row)
    center = past[receiver, -1]
    distance = np.linalg.norm(past[:, -1] - center, axis=1)
    distance[~mask] = np.inf
    # Zielperson + ihre naechsten Nachbarn am Anker vollstaendig, alle anderen
    # Personen nur als blasse Ankerpunkte (Kontext ohne Linienchaos).
    order = np.argsort(distance)
    shown = [int(agent) for agent in order[: neighbours + 1] if np.isfinite(distance[agent])]
    if sender is not None and sender not in shown:
        shown.append(int(sender))

    fig, ax = plt.subplots(figsize=(10, 5.0))
    context = mask & (np.abs(past[:, -1] - center) <= window_m + 1.0).all(axis=1)
    ax.plot(past[context, -1, 0], past[context, -1, 1], "o", color=INK_MUTED, markersize=3, alpha=0.5)
    for agent in shown:
        focus = agent == receiver
        alpha = 1.0 if focus else 0.55
        width = 2.6 if focus else 1.3
        anchor = past[agent, -1]
        valid_past = past[agent][past_valid[agent]]
        ax.plot(valid_past[:, 0], valid_past[:, 1], color=INK_MUTED, linewidth=width, alpha=alpha,
                solid_capstyle="round")
        ax.plot(*anchor, "o", color=INK_SECONDARY, markersize=6 if focus else 4, alpha=alpha)
        truth = np.vstack((anchor, future[agent][future_valid[agent]]))
        ax.plot(truth[:, 0], truth[:, 1], color=INK, linewidth=width, alpha=alpha)
        ax.plot(*np.vstack((anchor, social[agent])).T, color=SERIES["social_gru"], linewidth=width, alpha=alpha)
        ax.plot(*np.vstack((anchor, cv[agent])).T, color=SERIES["constant_velocity"], linewidth=width,
                alpha=alpha, linestyle=(0, (4, 2)))
        if moflow_prediction is not None:
            ax.plot(*np.vstack((anchor, moflow_prediction[agent])).T, color=SERIES["moflow"],
                    linewidth=width, alpha=alpha, linestyle=(0, (1, 1.5)))
    ax.annotate("i", past[receiver, -1], xytext=(-10, 8), textcoords="offset points",
                fontsize=11, fontweight="bold", color=INK)
    if sender is not None:
        ax.plot(*past[sender, -1], "o", markersize=11, markerfacecolor="none",
                markeredgecolor=INK, markeredgewidth=1.4)
        ax.annotate("j", past[sender, -1], xytext=(6, 8), textcoords="offset points",
                    fontsize=11, fontweight="bold", color=INK)
    ax.set_xlim(center[0] - window_m * 1.6, center[0] + window_m * 1.6)
    ax.set_ylim(center[1] - window_m, center[1] + window_m)
    handles = [
        plt.Line2D([], [], color=INK_MUTED, linewidth=2, label="beobachtete Vergangenheit (3,2 s)"),
        plt.Line2D([], [], color=INK, linewidth=2, label="echte Zukunft"),
        plt.Line2D([], [], color=SERIES["social_gru"], linewidth=2, label="Social-GRU (frei, 1 Pfad)"),
        plt.Line2D([], [], color=SERIES["constant_velocity"], linewidth=2, linestyle=(0, (4, 2)),
                   label="Constant Velocity"),
    ]
    if moflow_prediction is not None:
        handles.append(plt.Line2D([], [], color=SERIES["moflow"], linewidth=2, linestyle=(0, (1, 1.5)),
                                  label="MoFlow, fester Sample-Index"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x entlang des Korridors [m]")
    ax.set_ylabel("y quer [m]")
    ax.set_title(
        f"{row['recording_name']}, Frame {row['start_frame']}, Szene {row['scene_id']}: "
        f"Zielperson i (dick), {neighbours} naechste Nachbarn"
        + (", Nachbar j aus dem Eingriff (Ring)" if sender is not None else ""),
        fontsize=11, loc="left",
    )
    _badge(fig, title_note)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return {**{k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()},
            "receiver_slot": int(receiver), "moflow_matched": moflow_prediction is not None}


# ---------------------------------------------------------------------- #
# 3. Fehlerkurve
# ---------------------------------------------------------------------- #
def error_curve_figure(
    path: Path, social_metrics: dict[str, Any], moflow_metrics: dict[str, Any] | None, note: str
) -> None:
    """Links: faire Ein-Pfad-Protokolle. Rechts: Oracle-, Zusatz- und Diagnosegroessen."""
    protocols = social_metrics["protocols"]
    time = np.asarray(protocols["social_gru"]["per_step_time_s"])
    social_line = ("Social-GRU (frei, 1 Pfad)", protocols["social_gru"]["per_step_error_m"],
                   {"color": SERIES["social_gru"], "linewidth": 2.4})
    fair = [
        social_line,
        ("Constant Velocity", protocols["constant_velocity"]["per_step_error_m"],
         {"color": SERIES["constant_velocity"], "linewidth": 2.0, "linestyle": (0, (4, 2))}),
    ]
    extra = [
        ("Social-GRU (Referenz)", protocols["social_gru"]["per_step_error_m"],
         {"color": SERIES["social_gru"], "linewidth": 1.4, "alpha": 0.5}),
    ]
    if moflow_metrics is not None:
        moflow = moflow_metrics["protocols"]
        modes = moflow_metrics["num_modes"]
        fair.append((f"MoFlow fester Sample-Index {moflow_metrics['fixed_index']}",
                     moflow["fixed_index"]["per_step_error_m"],
                     {"color": SERIES["moflow"], "linewidth": 2.0}))
        if "mean_trajectory" in moflow:
            fair.append((f"MoFlow Mittelwert-Trajektorie ({modes} Samples)",
                         moflow["mean_trajectory"]["per_step_error_m"],
                         {"color": SERIES["moflow"], "linewidth": 2.0, "linestyle": (0, (4, 2))}))
        extra.append((f"MoFlow Fehler gemittelt ueber {modes} Samples",
                      moflow["all_samples"]["per_step_error_m"],
                      {"color": SERIES["moflow"], "linewidth": 1.4, "linestyle": (0, (1, 1.5))}))
        extra.append((f"MoFlow Best-of-{modes} je Szene (ORACLE)",
                      moflow["all_samples"]["per_step_error_scene_best_oracle_m"],
                      {"color": INK_MUTED, "linewidth": 1.6, "linestyle": (0, (5, 3))}))
    if "diagnostic_messages_off" in protocols:
        extra.append(("Social-GRU, alle Nachbarnachrichten aus (DIAGNOSE)",
                      protocols["diagnostic_messages_off"]["per_step_error_m"],
                      {"color": SERIES["social_gru"], "linewidth": 1.6, "linestyle": (0, (6, 2, 1, 2))}))
    extra.append(("Social-GRU One-Step mit echten Vorgaengern (ORACLE)",
                  protocols["oracle_one_step_social_gru"]["per_step_error_m"],
                  {"color": INK_MUTED, "linewidth": 1.2, "linestyle": (0, (1, 2))}))

    fig, (left, right) = plt.subplots(1, 2, figsize=(13.5, 5.0), sharey=True)
    for axis, lines in ((left, fair), (right, extra)):
        for label, values, style in lines:
            axis.plot(time, np.asarray(values), marker="o", markersize=3.2, label=label, **style)
        axis.set_xlim(0, time[-1] + 1.1)
        axis.set_xticks(time[1::2])
        axis.set_xticklabels([f"{t:.1f}" for t in time[1::2]])
        axis.set_xlabel("Vorhersagezeit [s] (Schritt h · 0,4 s)")
        axis.legend(loc="upper left", fontsize=8.5)
    for label, values, style in fair:
        final = float(values[-1])
        left.annotate(f"{final:.2f}", (time[-1], final), xytext=(6, 0), textcoords="offset points",
                      va="center", fontsize=8.5, color=INK_SECONDARY)
    left.set_ylim(bottom=0)
    left.set_ylabel("Positionsfehler [m] (Wert bei 4,8 s = FDE)")
    social = protocols["social_gru"]
    left.set_title(
        f"Ein Pfad je Person, fair vergleichbar ({social_metrics['split']}: "
        f"{social['num_target_slots']} Zielpersonen, {social['num_target_scenes']} Szenen)",
        fontsize=10.5, loc="left",
    )
    right.set_title("Oracle-, Zusatz- und Diagnosegroessen (keine faire Rangfolge)",
                    fontsize=10.5, loc="left")
    _badge(fig, note + " Deterministische Regression tendiert zum Mittel; ein einzelnes Sample streut.")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------- #
# 4. Eingriff
# ---------------------------------------------------------------------- #
def intervention_figure(path: Path, arrays: dict[str, np.ndarray], report: dict[str, Any], note: str) -> None:
    effect = report["effects"]["selected"]
    receiver, sender = report["receiver"], report["sender"]
    step_h, dt = report["step_h"], report["step_time_s"] / report["step_h"]
    original = arrays["original_positions"]
    intervened = arrays["intervened_positions"]
    snapshot = arrays["snapshot_position"]
    mask = arrays["agent_mask"].astype(bool)
    center = snapshot[receiver]

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.35, 1]})
    near = mask & (np.abs(snapshot - center) <= 3.5).all(axis=1)
    for agent in np.flatnonzero(near):
        if agent in (receiver, sender):
            continue
        track = np.vstack((snapshot[agent], original[agent]))
        left.plot(track[:, 0], track[:, 1], color=INK_MUTED, linewidth=1, alpha=0.4)
    for agent, color, name in ((receiver, SERIES["social_gru"], "Empfaenger i"),
                               (sender, SERIES["constant_velocity"], "Nachbar j")):
        track = np.vstack((snapshot[agent], original[agent]))
        changed = np.vstack((snapshot[agent], intervened[agent]))
        left.plot(track[:, 0], track[:, 1], color=color, linewidth=2.2, label=f"{name}: Original")
        left.plot(changed[:, 0], changed[:, 1], color=color, linewidth=1.6, linestyle=(0, (3, 2)),
                  label=f"{name}: Nachricht j→i in h={step_h} aus")
        left.plot(*snapshot[agent], "o", color=color, markersize=6)
    direct = np.asarray(effect["direct_vector_cm"]) / 100.0
    scale = 0.6 / max(np.linalg.norm(direct), 1e-9)
    left.add_patch(
        FancyArrowPatch(tuple(center), tuple(center + direct * scale), arrowstyle="-|>",
                        mutation_scale=14, color=INK, linewidth=1.8)
    )
    left.annotate(f"direkter Effekt {effect['direct_cm']:.2f} cm\n(Pfeil auf 60 cm skaliert)",
                  center + direct * scale, xytext=(8, 8), textcoords="offset points", fontsize=9)
    left.set_xlim(center[0] - 3.5, center[0] + 5.0)
    left.set_ylim(center[1] - 3.0, center[1] + 3.0)
    left.set_aspect("equal", adjustable="box")
    left.set_xlabel("x [m]")
    left.set_ylabel("y [m]")
    left.set_title(f"Zustand vor Schritt h={step_h} ({report['step_time_s']:.1f} s) und freie Fortsetzung",
                   fontsize=10.5, loc="left")
    left.legend(fontsize=8, loc="best")

    times = np.asarray(effect["steps"]) * dt
    right.plot(times, effect["receiver_divergence_cm"], color=SERIES["social_gru"], linewidth=2.2,
               marker="o", markersize=4, label="Empfaenger i")
    right.plot(times, effect["max_other_divergence_cm"], color=INK_MUTED, linewidth=1.4,
               linestyle=(0, (3, 2)), marker="o", markersize=3, label="groesste Abweichung einer anderen Person")
    right.set_xlabel("Vorhersagezeit [s]")
    right.set_ylabel("|Eingriff - Original| [cm]")
    right.set_ylim(bottom=0)
    right.set_title("Fortgepflanzter Effekt nach einmaligem Eingriff", fontsize=10.5, loc="left")
    right.legend(fontsize=8.5, loc="upper left")
    _badge(fig, note)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def direct_effect_scatter(path: Path, csv_path: Path, step_h: int, note: str) -> dict[str, Any]:
    distance, effect = [], []
    with csv_path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            distance.append(float(row["distance_m"]))
            effect.append(float(row["direct_cm"]))
    distance = np.asarray(distance)
    effect = np.asarray(effect)
    floor = 1e-3
    fig, ax = plt.subplots(figsize=(8, 4.5))
    shown = distance <= 6.0
    ax.scatter(distance[shown], np.maximum(effect[shown], floor), s=8, color=SERIES["social_gru"],
               alpha=0.15, linewidths=0, rasterized=True)
    edges = np.arange(0.0, 6.01, 0.5)
    centers, medians, upper = [], [], []
    for low, high in zip(edges[:-1], edges[1:]):
        selected = (distance >= low) & (distance < high)
        if selected.sum() >= 5:
            centers.append(0.5 * (low + high))
            medians.append(float(np.median(effect[selected])))
            upper.append(float(np.quantile(effect[selected], 0.9)))
    ax.plot(centers, medians, color=INK, linewidth=2, marker="o", markersize=4, label="Median je 0,5 m")
    ax.plot(centers, upper, color=INK_SECONDARY, linewidth=1.2, linestyle=(0, (3, 2)), label="90-%-Quantil")
    ax.set_yscale("log")
    ax.set_ylim(bottom=floor * 0.8)
    ax.set_xlabel("Abstand j zu i unmittelbar vor Schritt h [m]")
    ax.set_ylabel("|direkter Effekt| [cm], log (< 0,001 cm am Boden)")
    ax.set_title(f"Direkter Effekt jeder Kante j→i in Schritt h={step_h} ({len(effect)} Kanten)",
                 fontsize=11, loc="left")
    ax.legend(fontsize=9)
    _badge(fig, note)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return {"pairs": int(len(effect)), "bins": centers, "median_cm": medians, "q90_cm": upper}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--checkpoint-name", default="checkpoint_best.pt")
    parser.add_argument("--intervention-dir", default=None)
    parser.add_argument("--moflow-metrics", default=None)
    parser.add_argument("--moflow-predictions", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    run_dir = project_path(args.run_dir)
    eval_dir = run_dir / f"eval_{args.split}"
    output_dir = project_path(args.output_dir) if args.output_dir else run_dir / f"figures_{args.split}"
    output_dir.mkdir(parents=True, exist_ok=True)
    with (eval_dir / f"metrics_{args.split}.json").open(encoding="utf-8") as handle:
        metrics = json.load(handle)
    with (run_dir / "run_manifest.json").open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    predictions = dict(np.load(eval_dir / f"predictions_{args.split}.npz", allow_pickle=False))
    moflow_metrics = None
    if args.moflow_metrics:
        with project_path(args.moflow_metrics).open(encoding="utf-8") as handle:
            moflow_metrics = json.load(handle)
        if moflow_metrics["split"] != args.split:
            raise ValueError("MoFlow-Metriken gehoeren zu einem anderen Split")
        if (moflow_metrics["protocols"]["all_samples"]["num_target_slots"]
                != metrics["protocols"]["social_gru"]["num_target_slots"]):
            raise ValueError("MoFlow-Metriken haben eine andere Kohorte")
    moflow_predictions = None
    moflow_npz = args.moflow_predictions
    if moflow_npz is None and args.moflow_metrics:
        candidate = project_path(args.moflow_metrics).with_name(
            project_path(args.moflow_metrics).name.replace("_metrics.json", "_predictions.npz")
        )
        moflow_npz = str(candidate) if candidate.is_file() else None
    if moflow_npz:
        moflow_predictions = dict(np.load(project_path(moflow_npz), allow_pickle=False))

    intervention_dir = (
        project_path(args.intervention_dir) if args.intervention_dir
        else sorted(run_dir.glob(f"intervention_{args.split}_h*"))[-1]
    )
    with (intervention_dir / "intervention.json").open(encoding="utf-8") as handle:
        intervention = json.load(handle)
    intervention_arrays = dict(np.load(intervention_dir / "intervention.npz", allow_pickle=False))

    label = manifest["run_label"]
    training = (
        f"{label}: {manifest['updates_done']} Updates ({manifest['elapsed_seconds'] / 60:.0f} min, "
        f"{manifest['device']}), Seed {manifest['seed']}, bester Checkpoint Update "
        f"{(manifest.get('best') or {}).get('update')} (Validierung). Split {args.split}."
    )
    paths = {
        "architecture": output_dir / "01_architektur.png",
        "scene": output_dir / "02_szene.png",
        "error_curve": output_dir / "03_fehlerkurve.png",
        "intervention": output_dir / "04_eingriff.png",
        "direct_effects": output_dir / "05_direkte_effekte.png",
    }
    architecture_figure(paths["architecture"])

    scene_rows = np.flatnonzero(predictions["dataset_index"] == intervention["dataset_index"])
    if len(scene_rows) != 1:
        raise ValueError("Interventionsszene fehlt in den Vorhersagen")
    scene_info = scene_figure(
        paths["scene"], predictions, int(scene_rows[0]), int(intervention["receiver"]),
        moflow_predictions,
        title_note=training + " Szene nach Beobachtungskriterium gewaehlt, nicht nach Fehler: "
        + intervention["scene_selection"]["criterion"] + ". Einzelszene, keine Gesamtleistung.",
        sender=int(intervention["sender"]),
    )
    error_curve_figure(paths["error_curve"], metrics, moflow_metrics, training)
    intervention_figure(
        paths["intervention"], intervention_arrays, intervention,
        training + " Gate entfernt nur den lokalen Pfad j→i in Schritt h; Information ueber j "
        "im Hidden State bleibt. Kein Kausalnachweis fuer Menschen.",
    )
    scatter = direct_effect_scatter(
        paths["direct_effects"], intervention_dir / "direct_effects_by_distance.csv",
        int(intervention["step_h"]),
        training + f" {intervention['aggregate']['scenes']} gleichmaessig verteilte Szenen, alle Kanten.",
    )
    write_json(
        output_dir / "figures_manifest.json",
        {
            "created": now_iso(),
            "run_label": label,
            "split": args.split,
            "checkpoint": str(run_dir / args.checkpoint_name),
            "seed": manifest["seed"],
            "updates_done": manifest["updates_done"],
            "best": manifest.get("best"),
            "elapsed_seconds": manifest["elapsed_seconds"],
            "metrics_file": str(eval_dir / f"metrics_{args.split}.json"),
            "moflow_metrics": args.moflow_metrics,
            "moflow_predictions": moflow_npz,
            "intervention_dir": str(intervention_dir),
            "scene": scene_info,
            "intervention": {
                key: intervention[key]
                for key in ("dataset_index", "scene_id", "recording_name", "start_frame", "receiver",
                            "receiver_agent_id", "sender", "sender_agent_id", "step_h",
                            "scene_selection", "sender_selection")
            },
            "direct_effect_summary": scatter,
            "figures": {name: str(path) for name, path in paths.items()},
            "notes": [
                "Alle Ergebnisbilder stammen aus den trainierten Gewichten des genannten Checkpoints.",
                "Abbildung 1 ist ein Schema ohne Ergebnisse.",
                "Pilotbilder aus der Validierung; Testbilder erst nach festgehaltener Konfiguration.",
            ],
        },
    )
    print("Bilder:", *[str(path) for path in paths.values()], sep="\n  ")


if __name__ == "__main__":
    main()
