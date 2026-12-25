"""Social-GRU und Constant Velocity auf einem Split auswerten.

Beispiel::

    .venv/bin/python -m simple_social_step.evaluate \
        --checkpoint outputs/simple_social_step/pilot/checkpoint_best.pt --split val

Schreibt ``metrics_<split>.json`` (alle Protokolle), ``predictions_<split>.npz``
(gepolsterte Szenenarrays fuer Bilder) und optional eine Vergleichstabelle mit
einer MoFlow-Referenz (``--moflow-metrics``, erzeugt von
``simple_social_step.moflow_reference``).
"""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import torch

from .common import load_checkpoint, project_path, resolve_device, write_json, now_iso
from .data import DataSettings, build_split, describe_split, loader_config, make_loader
from .metrics import MetricAccumulator
from .model import SocialGRU, constant_velocity

PROTOCOL_NOTES = {
    "social_gru": "Social-GRU, ein deterministischer freier 12-Schritt-Pfad (K=1)",
    "constant_velocity": "Constant Velocity aus den letzten beiden beobachteten Punkten (K=1)",
    "oracle_one_step_social_gru": (
        "ORACLE-DIAGNOSE: nach jedem Schritt echte Position eingesetzt, wo "
        "beobachtet. Ersetzt nicht den freien 12-Schritt-Test."
    ),
    "diagnostic_messages_off": (
        "DIAGNOSE: dasselbe trainierte Modell, alle Nachbarnachrichten in allen "
        "Schritten per Gate abgeschaltet. Ausserhalb der Trainingsverteilung; "
        "keine trainierte No-Social-Ablation."
    ),
}


@torch.no_grad()
def evaluate_loader(
    model: SocialGRU,
    loader,
    device: torch.device,
    future_frames: int,
    dt: float,
    include_baselines: bool = True,
    collect: bool = False,
) -> tuple[dict[str, dict[str, Any]], dict[str, np.ndarray] | None]:
    """Freie Rollouts fuer alle Szenen eines Loaders, Metriken je Protokoll."""
    model.eval()
    protocols = ["social_gru"]
    if include_baselines:
        protocols += [
            "constant_velocity",
            "oracle_one_step_social_gru",
            "diagnostic_messages_off",
        ]
    accumulators = {name: MetricAccumulator(future_frames, dt) for name in protocols}
    records: list[dict[str, Any]] = []
    for batch in loader:
        inputs = batch.inputs.to(device)
        targets = batch.targets.to(device)
        free = model.rollout(
            inputs.past_position, inputs.past_valid, inputs.agent_mask, horizon=future_frames
        ).positions
        predictions = {"social_gru": free}
        if include_baselines:
            predictions["constant_velocity"] = constant_velocity(
                inputs.past_position, inputs.past_valid, inputs.agent_mask, future_frames, dt
            )
            predictions["oracle_one_step_social_gru"] = model.rollout(
                inputs.past_position,
                inputs.past_valid,
                inputs.agent_mask,
                horizon=future_frames,
                teacher_position=targets.future_position,
                teacher_valid=targets.future_valid,
            ).positions
            batch_size, num_agents = inputs.agent_mask.shape
            silent = torch.zeros(
                (batch_size, num_agents, num_agents),
                device=device,
                dtype=inputs.past_position.dtype,
            )
            predictions["diagnostic_messages_off"] = model.rollout(
                inputs.past_position,
                inputs.past_valid,
                inputs.agent_mask,
                horizon=future_frames,
                gates={step: silent for step in range(1, future_frames + 1)},
            ).positions
        for name, predicted in predictions.items():
            accumulators[name].add(
                MetricAccumulator.distances(predicted[:, None], targets.future_position),
                targets.target_mask,
                targets.future_valid,
                targets.prediction_mask,
            )
        if collect:
            records.append(
                {
                    "past_position": inputs.past_position.cpu().numpy(),
                    "past_valid": inputs.past_valid.cpu().numpy(),
                    "agent_mask": inputs.agent_mask.cpu().numpy(),
                    "future_position": targets.future_position.cpu().numpy(),
                    "future_valid": targets.future_valid.cpu().numpy(),
                    "target_mask": targets.target_mask.cpu().numpy(),
                    "agent_ids": batch.meta.agent_ids.cpu().numpy(),
                    "pred_social_gru": free.cpu().numpy(),
                    "pred_constant_velocity": predictions.get(
                        "constant_velocity", free
                    ).cpu().numpy(),
                    "dataset_index": np.asarray(batch.meta.dataset_index),
                    "scene_id": np.asarray(batch.meta.scene_id),
                    "start_frame": np.asarray(batch.meta.start_frame),
                    "recording_name": np.asarray(batch.meta.recording_name),
                }
            )
    summaries = {
        name: accumulator.summary(name, PROTOCOL_NOTES[name])
        for name, accumulator in accumulators.items()
    }
    return summaries, (_stack_records(records) if collect else None)


def _stack_records(records: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Batches mit verschiedener Personenzahl auf ein gemeinsames A polstern."""
    max_agents = max(record["agent_mask"].shape[1] for record in records)
    stacked: dict[str, np.ndarray] = {}
    for key in records[0]:
        parts = []
        for record in records:
            value = record[key]
            if value.ndim >= 2 and key not in {"recording_name"}:
                pad = [(0, 0)] * value.ndim
                pad[1] = (0, max_agents - value.shape[1])
                fill = -1 if key == "agent_ids" else 0
                value = np.pad(value, pad, constant_values=fill)
            parts.append(value)
        stacked[key] = np.concatenate(parts, axis=0)
    return stacked


def comparison_table(
    social: dict[str, dict[str, Any]], moflow: dict[str, Any] | None
) -> tuple[list[dict[str, Any]], str]:
    """Zeilen fuer eine Vergleichstabelle; Oracle-Werte klar getrennt."""
    rows: list[dict[str, Any]] = []

    def add(label: str, kind: str, summary: dict[str, Any], prefix: str) -> None:
        rows.append(
            {
                "label": label,
                "kind": kind,
                "ADE": summary[f"ADE_{prefix}"],
                "FDE": summary[f"FDE_{prefix}"],
                "JADE": summary[f"JADE_{prefix}"],
                "JFDE": summary[f"JFDE_{prefix}"],
                "num_target_slots": summary["num_target_slots"],
                "num_target_scenes": summary["num_target_scenes"],
            }
        )

    add("Social-GRU (1 Pfad)", "fair, K=1", social["social_gru"], "min")
    add("Constant Velocity", "fair, K=1", social["constant_velocity"], "min")
    if moflow is not None:
        protocols = moflow["protocols"]
        if "fixed_index" in protocols:
            add(
                f"MoFlow fester Sample-Index {moflow['fixed_index']} (Seed {moflow['seed']})",
                "fair, K=1, GT-unabhaengig",
                protocols["fixed_index"],
                "min",
            )
        if "mean_trajectory" in protocols:
            add(
                f"MoFlow Mittelwert-Trajektorie der {moflow['num_modes']} Samples",
                "K=1, GT-unabhaengig, kein Modell-Sample",
                protocols["mean_trajectory"],
                "min",
            )
        if "all_samples" in protocols:
            add(
                f"MoFlow Fehler gemittelt ueber {protocols['all_samples']['num_modes']} Samples",
                "Zusatzgroesse",
                protocols["all_samples"],
                "avg",
            )
            add(
                f"MoFlow Best-of-{protocols['all_samples']['num_modes']}",
                "ORACLE (Auswahl nach echter Zukunft)",
                protocols["all_samples"],
                "min",
            )
    add(
        "Social-GRU One-Step mit echten Vorgaengern",
        "ORACLE-DIAGNOSE",
        social["oracle_one_step_social_gru"],
        "min",
    )
    if "diagnostic_messages_off" in social:
        add(
            "Social-GRU, alle Nachbarnachrichten aus",
            "DIAGNOSE (keine trainierte Ablation)",
            social["diagnostic_messages_off"],
            "min",
        )

    horizons = social["social_gru"]["horizons_s"]
    header = "| Modell | Protokoll | " + " | ".join(
        f"ADE/FDE {h:.1f}s" for h in horizons
    ) + f" | JADE/JFDE {horizons[-1]:.1f}s |"
    lines = [header, "|" + "---|" * (3 + len(horizons))]
    for row in rows:
        cells = " | ".join(
            f"{row['ADE'][index]:.3f} / {row['FDE'][index]:.3f}" for index in range(len(horizons))
        )
        lines.append(
            f"| {row['label']} | {row['kind']} | {cells} | "
            f"{row['JADE'][-1]:.3f} / {row['JFDE'][-1]:.3f} |"
        )
    first = rows[0]
    lines.append("")
    lines.append(
        f"Kohorte: strikte Zielpersonen, {first['num_target_slots']} Personen-Slots in "
        f"{first['num_target_scenes']} Szenen. ADE/FDE personengewichtet, "
        "JADE/JFDE szenengewichtet. Meter."
    )
    lines.append(
        "Best-of-K und One-Step-mit-echten-Vorgaengern sind Oracle-Werte und "
        "begruenden keine faire Rangfolge gegenueber einem einzelnen Pfad."
    )
    lines.append(
        "Eine deterministische Regression tendiert zum bedingten Mittel; ein einzelnes "
        "Sample eines generativen Modells streut. Ein-Pfad-Fehler bevorzugen daher "
        "gemittelte Vorhersagen (vgl. MoFlow-Mittelwert-Trajektorie)."
    )
    return rows, "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--data-dir", default=None, help="Ordner statt des im Checkpoint gespeicherten")
    parser.add_argument("--subset", default=None, help="Pickle-Subset im Datenordner")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--moflow-metrics", default=None, help="JSON aus moflow_reference")
    parser.add_argument("--no-predictions", action="store_true")
    args = parser.parse_args()

    device = resolve_device(args.device)
    model, payload = load_checkpoint(args.checkpoint, device)
    settings = payload["settings"]
    data_values = dict(settings["data"])
    if args.data_dir:
        data_values["directory"] = args.data_dir
    if args.subset:
        data_values["subset"] = args.subset
    data_settings = DataSettings.from_dict(data_values)
    dataset = build_split(data_settings, args.split, loader_config(data_settings))
    loader = make_loader(dataset, args.batch_size, shuffle=False)
    summaries, predictions = evaluate_loader(
        model,
        loader,
        device,
        data_settings.future_frames,
        data_settings.dt,
        collect=not args.no_predictions,
    )
    checkpoint_path = project_path(args.checkpoint)
    output_dir = (
        project_path(args.output_dir)
        if args.output_dir
        else checkpoint_path.parent / f"eval_{args.split}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    moflow = None
    if args.moflow_metrics:
        import json

        with project_path(args.moflow_metrics).open(encoding="utf-8") as handle:
            moflow = json.load(handle)
        if moflow.get("split") != args.split:
            raise ValueError(
                f"MoFlow-Referenz ist fuer Split {moflow.get('split')!r}, nicht {args.split!r}"
            )
        expected = summaries["social_gru"]["num_target_slots"]
        actual = moflow["protocols"]["all_samples"]["num_target_slots"]
        if expected != actual:
            raise ValueError(
                f"Kohorten unterscheiden sich: Social-GRU {expected}, MoFlow {actual} Zielslots"
            )
    rows, table = comparison_table(summaries, moflow)
    report = {
        "created": now_iso(),
        "split": args.split,
        "checkpoint": str(checkpoint_path),
        "checkpoint_update": payload.get("update"),
        "checkpoint_epoch": payload.get("epoch"),
        "run_label": payload.get("run_label"),
        "data": describe_split(dataset),
        "data_settings": data_values,
        "trained_on": settings["data"],
        "protocols": summaries,
        "comparison_rows": rows,
        "moflow_reference": None if moflow is None else args.moflow_metrics,
    }
    write_json(output_dir / f"metrics_{args.split}.json", report)
    (output_dir / f"comparison_{args.split}.md").write_text(table + "\n", encoding="utf-8")
    if predictions is not None:
        np.savez_compressed(output_dir / f"predictions_{args.split}.npz", **predictions)
    print(table)
    print(f"Geschrieben: {output_dir}")


if __name__ == "__main__":
    main()
