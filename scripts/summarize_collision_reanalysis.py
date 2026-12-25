#!/usr/bin/env python
"""Vier MoFlow-Auswertungen zu einem Kollisionsvergleich zusammenfassen.

Alle Abstaende sind Punkt-/Nahkontakt-Proxys zwischen getrackten
Personenpunkten und ausdruecklich kein Nachweis einer physischen
Koerperkollision.

Der Vergleich ist nur dann fair, wenn alle Varianten auf denselben Ankern
(Aufnahme, ``scene_index``, Startframe, Zeitanteil), mit demselben
Vorhersagehorizont und denselben Schwellen ausgewertet wurden. Weicht etwas
ab, bricht das Skript mit einer sammelnden Fehlermeldung ab, statt eine
scheinbar vergleichbare Tabelle zu erzeugen.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np


VARIANTS = {
    "native/student": "2009 Student (2 Ep.)",
    "native/teacher": "2009 Teacher (2 Ep.)",
    "transfer/student": "Transfer Student (50 Ep.)",
    "transfer/teacher": "Transfer Teacher (50 Ep.)",
}
# Schwellen, die der Kurzreport als Spalten zeigt. Welche Schwellen wirklich
# vorliegen, kommt aus den JSONs; fehlt eine davon, bricht der Lauf ab.
REPORT_THRESHOLDS = ("0.2", "0.4")
DISTANCE_TOLERANCE_M = 1e-6

REGENERATE_HINT = (
    "Die Vektorfelder muessen mit dem aktuellen Code neu laufen "
    "(saliency/collision_metrics.py)."
)


class ComparabilityError(ValueError):
    """Die vier Varianten sind nicht auf derselben Grundlage ausgewertet."""


def _threshold_key(value: float) -> str:
    """Wie ``saliency.collision_metrics._threshold_key``."""

    return f"{float(value):g}"


def _load_json(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise ValueError(f"{path} ist nicht lesbar: {error}") from error
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"{path} ist kein gueltiges JSON: {error}"
        ) from error
    if not isinstance(data, dict):
        raise ValueError(f"{path} enthaelt kein JSON-Objekt.")
    return data


def _need(data: dict[str, Any], key: str, path: Path, context: str) -> Any:
    """Pflichtfeld holen und sonst sagen, was genau fehlt."""

    if not isinstance(data, dict) or key not in data:
        raise ValueError(
            f"{path}: Feld '{key}' fehlt in {context}. {REGENERATE_HINT}"
        )
    value = data[key]
    if value is None:
        raise ValueError(
            f"{path}: Feld '{key}' in {context} ist leer. {REGENERATE_HINT}"
        )
    return value


def _need_number(
    data: dict[str, Any], key: str, path: Path, context: str
) -> float:
    value = _need(data, key, path, context)
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{path}: Feld '{key}' in {context} ist keine Zahl: {value!r}."
        ) from error
    if not math.isfinite(number):
        raise ValueError(
            f"{path}: Feld '{key}' in {context} ist nicht endlich: {value!r}."
        )
    return number


def _optional_number(value: Any, path: Path, key: str) -> float | None:
    """``None`` bleibt ``None``; NaN/Inf gelten als kaputt, nicht als Wert."""

    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{path}: '{key}' ist weder Zahl noch null: {value!r}."
        ) from error
    if not math.isfinite(number):
        raise ValueError(
            f"{path}: '{key}' ist nicht endlich ({value!r}); erwartet wird "
            "eine Zahl oder null."
        )
    return number


def _count(data: dict[str, Any], key: str, path: Path, context: str) -> int:
    value = _need(data, key, path, context)
    try:
        return int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{path}: '{key}' in {context} ist keine ganze Zahl: {value!r}."
        ) from error


def _variant_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Verzeichnis fehlt: {directory}.")
    summaries = sorted(
        path
        for path in directory.glob("*_vector_field*.json")
        if not path.name.endswith("_index.json")
    )
    if not summaries:
        raise FileNotFoundError(f"Keine Vektorfeld-JSONs unter {directory}.")
    return summaries


def _row_from_summary(
    path: Path, data: dict[str, Any], variant: str, label: str
) -> dict[str, Any]:
    collision = data.get("collision_metrics")
    if not collision:
        raise ValueError(
            f"{path} enthaelt keine collision_metrics; {REGENERATE_HINT}"
        )
    predicted = _need(collision, "selected_mode", path, "collision_metrics")
    truth = _need(collision, "ground_truth", path, "collision_metrics")
    pair = _need(collision, "selected_pair", path, "collision_metrics")
    aggregate = _need(
        collision, "all_modes_aggregate", path, "collision_metrics"
    )
    selection = _need(data, "selection", path, "der Zusammenfassung")

    raw_thresholds = _need(
        collision, "thresholds_m", path, "collision_metrics"
    )
    if not isinstance(raw_thresholds, (list, tuple)) or not raw_thresholds:
        raise ValueError(
            f"{path}: 'thresholds_m' ist keine nicht-leere Liste."
        )
    thresholds = tuple(_threshold_key(value) for value in raw_thresholds)

    row: dict[str, Any] = {
        "variant": variant,
        "variant_label": label,
        "source_json": path.name,
        "model_kind": _need(data, "model_kind", path, "der Zusammenfassung"),
        "checkpoint": _need(data, "checkpoint", path, "der Zusammenfassung"),
        "scene_index": int(_need(selection, "scene_index", path, "selection")),
        "recording_name": str(
            _need(selection, "recording_name", path, "selection")
        ),
        "start_frame": int(_need(selection, "start_frame", path, "selection")),
        "recording_time_fraction": _need_number(
            selection, "recording_time_fraction", path, "selection"
        ),
        "target_agent_id": int(
            _need(selection, "target_agent_id", path, "selection")
        ),
        "partner_agent_id": int(
            _need(selection, "partner_agent_id", path, "selection")
        ),
        "selection_closest_distance_m": _need_number(
            selection, "closest_distance_m", path, "selection"
        ),
        "context_agents": int(
            _need(selection, "context_agents", path, "selection")
        ),
        "prediction_steps": int(
            _need(predicted, "steps", path, "collision_metrics.selected_mode")
        ),
        "modes": int(_need(collision, "modes", path, "collision_metrics")),
        "thresholds": thresholds,
        "selected_joint_mode": int(
            _need(data, "selected_joint_mode", path, "der Zusammenfassung")
        ),
        "joint_mode_ade_m": _need_number(
            data, "joint_mode_ade_m", path, "der Zusammenfassung"
        ),
        "target_mode_ade_m": _need_number(
            data, "target_mode_ade_m", path, "der Zusammenfassung"
        ),
        "predicted_min_distance_m": _optional_number(
            predicted.get("minimum_distance_m"),
            path,
            "selected_mode.minimum_distance_m",
        ),
        "ground_truth_min_distance_m": _optional_number(
            truth.get("minimum_distance_m"),
            path,
            "ground_truth.minimum_distance_m",
        ),
        "selected_pair_predicted_min_distance_m": _optional_number(
            pair.get("selected_mode_minimum_distance_m"),
            path,
            "selected_pair.selected_mode_minimum_distance_m",
        ),
        "selected_pair_ground_truth_min_distance_m": _optional_number(
            pair.get("ground_truth_minimum_distance_m"),
            path,
            "selected_pair.ground_truth_minimum_distance_m",
        ),
        "possible_pairs": int(
            _need(
                predicted,
                "possible_pairs",
                path,
                "collision_metrics.selected_mode",
            )
        ),
        "predicted_observed_pairs": int(
            _need(
                predicted,
                "observed_pairs",
                path,
                "collision_metrics.selected_mode",
            )
        ),
        "ground_truth_observed_pairs": int(
            _need(
                truth,
                "observed_pairs",
                path,
                "collision_metrics.ground_truth",
            )
        ),
    }

    predicted_thresholds = _need(
        predicted, "thresholds_m", path, "collision_metrics.selected_mode"
    )
    truth_thresholds = _need(
        truth, "thresholds_m", path, "collision_metrics.ground_truth"
    )
    for threshold in thresholds:
        safe = threshold.replace(".", "_")
        pred_values = _need(
            predicted_thresholds, threshold, path, "selected_mode.thresholds_m"
        )
        gt_values = _need(
            truth_thresholds, threshold, path, "ground_truth.thresholds_m"
        )
        mode_values = _need(aggregate, threshold, path, "all_modes_aggregate")
        row[f"predicted_pairs_lt_{safe}m"] = _count(
            pred_values, "unique_pairs", path, f"selected_mode <{threshold} m"
        )
        row[f"predicted_new_pairs_lt_{safe}m"] = _count(
            pred_values,
            "new_unique_pairs",
            path,
            f"selected_mode <{threshold} m",
        )
        row[f"predicted_new_pairs_unknown_anchor_lt_{safe}m"] = _count(
            pred_values,
            "new_unique_pairs_unknown_anchor",
            path,
            f"selected_mode <{threshold} m",
        )
        row[f"ground_truth_pairs_lt_{safe}m"] = _count(
            gt_values, "unique_pairs", path, f"ground_truth <{threshold} m"
        )
        row[f"ground_truth_new_pairs_lt_{safe}m"] = _count(
            gt_values,
            "new_unique_pairs",
            path,
            f"ground_truth <{threshold} m",
        )
        row[f"collision_free_modes_lt_{safe}m"] = _count(
            mode_values,
            "collision_free_modes",
            path,
            f"all_modes_aggregate <{threshold} m",
        )
    return row


def _read_rows(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for variant, label in VARIANTS.items():
        for path in _variant_files(root / variant):
            rows.append(
                _row_from_summary(path, _load_json(path), variant, label)
            )
    return rows


def _anchor_key(row: dict[str, Any]) -> tuple[str, int]:
    return (str(row["recording_name"]), int(row["start_frame"]))


def _anchor_text(key: tuple[str, int]) -> str:
    return f"{key[0]}@frame {key[1]}"


def _close(left: Any, right: Any, tolerance: float) -> bool:
    if left is None or right is None:
        return left is None and right is None
    return abs(float(left) - float(right)) <= tolerance


def _check_comparability(
    rows: list[dict[str, Any]], expected_anchors: int | None = None
) -> list[tuple[str, int]]:
    """Alle Fairness-Bedingungen pruefen und gesammelt melden."""

    problems: list[str] = []
    by_variant: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_variant[str(row["variant"])].append(row)

    for variant, label in VARIANTS.items():
        current = by_variant.get(variant, [])
        if not current:
            problems.append(f"{label}: keine Ergebnisse gefunden.")
            continue
        seen: dict[tuple[str, int], list[str]] = defaultdict(list)
        for row in current:
            seen[_anchor_key(row)].append(str(row["source_json"]))
        for key, sources in sorted(seen.items()):
            if len(sources) > 1:
                problems.append(
                    f"{label}: Anker {_anchor_text(key)} kommt "
                    f"{len(sources)}-mal vor ({', '.join(sorted(sources))}). "
                    "Alte Laeufe im Ausgabeverzeichnis loeschen."
                )

    complete = [variant for variant in VARIANTS if by_variant.get(variant)]
    if len(complete) < len(VARIANTS):
        raise ComparabilityError(
            "Vergleich nicht moeglich:\n- " + "\n- ".join(problems)
        )

    anchor_sets = {
        variant: {_anchor_key(row) for row in by_variant[variant]}
        for variant in VARIANTS
    }
    reference_variant = next(iter(VARIANTS))
    reference = anchor_sets[reference_variant]
    for variant, label in VARIANTS.items():
        current = anchor_sets[variant]
        if current == reference:
            continue
        missing = sorted(reference - current)
        extra = sorted(current - reference)
        details = []
        if missing:
            details.append(
                "fehlt: " + ", ".join(_anchor_text(key) for key in missing)
            )
        if extra:
            details.append(
                "zusaetzlich: " + ", ".join(_anchor_text(key) for key in extra)
            )
        problems.append(
            f"{label}: andere Szenenanker als "
            f"{VARIANTS[reference_variant]} ({'; '.join(details)}). "
            "Ein direkter Vergleich waere unfair."
        )

    if expected_anchors is not None:
        for variant, label in VARIANTS.items():
            count = len(by_variant[variant])
            if count != expected_anchors:
                problems.append(
                    f"{label}: {count} statt {expected_anchors} Anker."
                )

    shared_fields: tuple[tuple[str, str, float | None], ...] = (
        ("scene_index", "scene_index", None),
        ("recording_time_fraction", "Zeitanteil der Aufnahme", 1e-9),
        ("prediction_steps", "Vorhersagehorizont in Schritten", None),
        ("thresholds", "Schwellenwerte", None),
        ("target_agent_id", "Zielperson", None),
        ("partner_agent_id", "Begegnungspartner", None),
        ("possible_pairs", "moegliche Personenpaare", None),
        (
            "selection_closest_distance_m",
            "echter Minimalabstand des Begegnungspaares",
            DISTANCE_TOLERANCE_M,
        ),
        (
            "ground_truth_min_distance_m",
            "echter Minimalabstand der Szene",
            DISTANCE_TOLERANCE_M,
        ),
    )
    by_anchor: dict[tuple[str, int], dict[str, dict[str, Any]]] = defaultdict(
        dict
    )
    for row in rows:
        by_anchor[_anchor_key(row)][str(row["variant"])] = row
    for key in sorted(by_anchor):
        present = by_anchor[key]
        if len(present) < len(VARIANTS):
            continue  # bereits als Ankerabweichung gemeldet
        for field, description, tolerance in shared_fields:
            values = {
                VARIANTS[variant]: present[variant][field]
                for variant in VARIANTS
            }
            first = next(iter(values.values()))
            if tolerance is None:
                identical = all(value == first for value in values.values())
            else:
                identical = all(
                    _close(value, first, tolerance)
                    for value in values.values()
                )
            if not identical:
                shown = ", ".join(
                    f"{name}: {value}" for name, value in values.items()
                )
                problems.append(
                    f"Anker {_anchor_text(key)}: unterschiedliche Werte fuer "
                    f"{description} ({shown})."
                )
        if len({tuple(row["thresholds"]) for row in present.values()}) > 1:
            continue  # Schwellenabweichung ist gemeldet, der Rest waere Rauschen
        # Die Ground Truth haengt nicht vom Modell ab. Weicht sie ab, sind
        # es trotz gleichem Anker verschiedene Szenen.
        for threshold in present[reference_variant]["thresholds"]:
            safe = threshold.replace(".", "_")
            for field in (
                f"ground_truth_pairs_lt_{safe}m",
                f"ground_truth_new_pairs_lt_{safe}m",
            ):
                values = {
                    VARIANTS[variant]: present[variant].get(field)
                    for variant in VARIANTS
                }
                if len(set(values.values())) > 1:
                    shown = ", ".join(
                        f"{name}: {value}" for name, value in values.items()
                    )
                    problems.append(
                        f"Anker {_anchor_text(key)}: die echte Zukunft "
                        f"({field}) weicht zwischen den Varianten ab "
                        f"({shown})."
                    )

    thresholds = {tuple(row["thresholds"]) for row in rows}
    if len(thresholds) > 1:
        problems.append(
            "Es wurden unterschiedliche Schwellenwerte verwendet: "
            + " | ".join(str(item) for item in sorted(thresholds))
        )
    else:
        available = next(iter(thresholds))
        missing = [
            threshold
            for threshold in REPORT_THRESHOLDS
            if threshold not in available
        ]
        if missing:
            problems.append(
                "Der Report braucht die Schwellen "
                f"{', '.join(missing)} m, vorhanden sind "
                f"{', '.join(available)} m."
            )

    if problems:
        raise ComparabilityError(
            "Die vier Varianten sind nicht vergleichbar:\n- "
            + "\n- ".join(problems)
        )
    return sorted(reference)


def _mean(rows: list[dict[str, Any]], key: str) -> float | None:
    """Mittelwert der auswertbaren Zeilen; ``None`` wenn es keine gibt.

    ``None`` statt NaN, damit die JSON-Fassung streng gueltig bleibt und
    "kein beobachteter Wert" nicht wie eine Zahl aussieht.
    """

    values = [
        float(row[key])
        for row in rows
        if row.get(key) is not None and math.isfinite(float(row[key]))
    ]
    return float(np.mean(values)) if values else None


def _rate(count: int, total: int) -> float | None:
    return count / total if total else None


def _aggregates(
    rows: list[dict[str, Any]], thresholds: Iterable[str]
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["variant"]].append(row)
    output = []
    for variant in VARIANTS:
        current = grouped[variant]
        possible_pairs = sum(int(row["possible_pairs"]) for row in current)
        aggregate: dict[str, Any] = {
            "variant": variant,
            "variant_label": VARIANTS[variant],
            "anchors": len(current),
            "possible_pairs_across_anchors": possible_pairs,
            "predicted_observed_pairs_across_anchors": sum(
                int(row["predicted_observed_pairs"]) for row in current
            ),
            "ground_truth_observed_pairs_across_anchors": sum(
                int(row["ground_truth_observed_pairs"]) for row in current
            ),
            "mean_target_ade_m": _mean(current, "target_mode_ade_m"),
            "mean_joint_ade_m": _mean(current, "joint_mode_ade_m"),
            "mean_predicted_min_distance_m": _mean(
                current, "predicted_min_distance_m"
            ),
            "mean_ground_truth_min_distance_m": _mean(
                current, "ground_truth_min_distance_m"
            ),
            "mean_selected_pair_predicted_min_distance_m": _mean(
                current, "selected_pair_predicted_min_distance_m"
            ),
            "mean_selected_pair_ground_truth_min_distance_m": _mean(
                current, "selected_pair_ground_truth_min_distance_m"
            ),
        }
        for threshold in thresholds:
            safe = threshold.replace(".", "_")
            pred_total = sum(
                int(row[f"predicted_pairs_lt_{safe}m"]) for row in current
            )
            new_total = sum(
                int(row[f"predicted_new_pairs_lt_{safe}m"]) for row in current
            )
            unknown_total = sum(
                int(row[f"predicted_new_pairs_unknown_anchor_lt_{safe}m"])
                for row in current
            )
            gt_total = sum(
                int(row[f"ground_truth_pairs_lt_{safe}m"]) for row in current
            )
            gt_new_total = sum(
                int(row[f"ground_truth_new_pairs_lt_{safe}m"])
                for row in current
            )
            aggregate[f"predicted_pairs_lt_{safe}m"] = pred_total
            aggregate[f"predicted_new_pairs_lt_{safe}m"] = new_total
            aggregate[
                f"predicted_new_pairs_unknown_anchor_lt_{safe}m"
            ] = unknown_total
            aggregate[f"ground_truth_pairs_lt_{safe}m"] = gt_total
            aggregate[f"ground_truth_new_pairs_lt_{safe}m"] = gt_new_total
            aggregate[f"predicted_pair_rate_lt_{safe}m"] = _rate(
                pred_total, possible_pairs
            )
            aggregate[f"predicted_new_pair_rate_lt_{safe}m"] = _rate(
                new_total, possible_pairs
            )
            aggregate[f"ground_truth_pair_rate_lt_{safe}m"] = _rate(
                gt_total, possible_pairs
            )
            aggregate[f"ground_truth_new_pair_rate_lt_{safe}m"] = _rate(
                gt_new_total, possible_pairs
            )
            aggregate[f"collision_free_selected_anchors_lt_{safe}m"] = sum(
                int(row[f"predicted_pairs_lt_{safe}m"]) == 0
                for row in current
            )
        output.append(aggregate)
    return output


def _csv_value(value: Any) -> Any:
    if isinstance(value, tuple):
        return " ".join(str(item) for item in value)
    return value


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("Ohne Zeilen laesst sich keine CSV schreiben.")
    fieldnames = list(rows[0])
    for row in rows:
        if list(row) != fieldnames:
            raise ValueError(
                "Die Ergebniszeilen haben unterschiedliche Spalten; "
                "vermutlich unterschiedliche Schwellen je Variante."
            )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {key: _csv_value(value) for key, value in row.items()}
            )


def _number(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    number = float(value)
    return "n/a" if not math.isfinite(number) else f"{number:.{digits}f}"


def _percent(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    number = float(value)
    return "n/a" if not math.isfinite(number) else f"{100 * number:.{digits}f}%"


def _write_report(
    path: Path, aggregates: list[dict[str, Any]], anchors: int
) -> None:
    lines = [
        "# Kollisions- und Nahkontaktvergleich",
        "",
        "Die Abstaende werden zwischen getrackten Personenpunkten gemessen. "
        "Sie sind Nahkontakt-Proxys und kein Nachweis einer physischen "
        "Koerperkollision. `neu` bedeutet: Das Paar lag bei t=0 noch nicht "
        "nachweislich unter derselben Schwelle. Alle Varianten werden auf "
        f"denselben 2009er Testszenen und denselben {anchors} Zeitankern "
        "verglichen; Abweichungen davon brechen die Auswertung ab.",
        "",
        "| Modell | Anker | Ziel-ADE [m] | neues Paar <0,2 m | Rate | "
        "neues Paar <0,4 m | Rate | Begegnungspaar Modell / echt [m] |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in aggregates:
        lines.append(
            f"| {item['variant_label']} | {item['anchors']} | "
            f"{_number(item['mean_target_ade_m'])} | "
            f"{item['predicted_new_pairs_lt_0_2m']} | "
            f"{_percent(item['predicted_new_pair_rate_lt_0_2m'])} | "
            f"{item['predicted_new_pairs_lt_0_4m']} | "
            f"{_percent(item['predicted_new_pair_rate_lt_0_4m'])} | "
            f"{_number(item['mean_selected_pair_predicted_min_distance_m'])} / "
            f"{_number(item['mean_selected_pair_ground_truth_min_distance_m'])} |"
        )
    reference = aggregates[0]
    lines += [
        "",
        "Zum Vergleich die echte Zukunft auf denselben Ankern: "
        f"{reference['ground_truth_new_pairs_lt_0_2m']} neue Paare <0,2 m "
        f"({_percent(reference['ground_truth_new_pair_rate_lt_0_2m'])}), "
        f"{reference['ground_truth_new_pairs_lt_0_4m']} neue Paare <0,4 m "
        f"({_percent(reference['ground_truth_new_pair_rate_lt_0_4m'])}).",
        "",
        "## Leseschluessel",
        "",
        "- `Ziel-ADE` bewertet die ausgewaehlte Zielperson; kleiner ist besser.",
        "- Die Kontaktrate teilt neue nahe Paare durch alle moeglichen "
        "Personenpaare ueber alle Anker. Dadurch bleiben verschieden grosse "
        "Szenen vergleichbarer.",
        "- `Begegnungspaar` vergleicht das automatisch gewaehlte Gegenverkehrspaar "
        "mit seiner echten Zukunft. Ein deutlich groesserer Modellabstand "
        "bedeutet, dass das Modell die enge Begegnung nicht reproduziert.",
        "- Der gemeinsam ausgewaehlte Modus minimiert die Szenen-ADE gegen die "
        "Ground Truth. Die Zahlen sind deshalb diagnostische Best-Mode-Werte, "
        "keine kalibrierte Kollisionswahrscheinlichkeit.",
        "- Paare ohne beobachteten Anker bei t=0 zaehlen konservativ als `neu`; "
        "ihr Anteil steht als `predicted_new_pairs_unknown_anchor_lt_*` in "
        "CSV und JSON.",
        "",
        "Einzelwerte pro Szene stehen in `collision_comparison.csv`; die "
        "maschinenlesbare Fassung samt Aggregaten in "
        "`collision_comparison.json`.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_values(aggregates: list[dict[str, Any]], key: str) -> list[float]:
    return [
        float("nan") if item[key] is None else float(item[key])
        for item in aggregates
    ]


def _write_plot(path: Path, aggregates: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [item["variant_label"] for item in aggregates]
    x = np.arange(len(labels))
    rates_02 = [
        100 * value
        for value in _plot_values(aggregates, "predicted_new_pair_rate_lt_0_2m")
    ]
    rates_04 = [
        100 * value
        for value in _plot_values(aggregates, "predicted_new_pair_rate_lt_0_4m")
    ]
    pair_pred = _plot_values(
        aggregates, "mean_selected_pair_predicted_min_distance_m"
    )
    pair_gt = _plot_values(
        aggregates, "mean_selected_pair_ground_truth_min_distance_m"
    )
    target_ade = _plot_values(aggregates, "mean_target_ade_m")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.8), layout="constrained")
    width = 0.36
    axes[0].bar(x - width / 2, rates_02, width, label="neu <0,2 m", color="#4C78A8")
    axes[0].bar(x + width / 2, rates_04, width, label="neu <0,4 m", color="#F28E2B")
    axes[0].set_ylabel("neue nahe Paare / mögliche Paare [%]")
    axes[0].set_title("Nahkontakt-Rate")
    axes[0].legend(frameon=False)

    axes[1].bar(x - width / 2, pair_pred, width, label="Modell", color="#4C78A8")
    axes[1].bar(x + width / 2, pair_gt, width, label="echte Zukunft", color="#BAB0AC")
    axes[1].set_ylabel("mittlerer Minimalabstand [m]")
    axes[1].set_title("Ausgewähltes Begegnungspaar")
    axes[1].legend(frameon=False)

    axes[2].bar(x, target_ade, width=0.58, color="#59A14F")
    axes[2].set_ylabel("ADE [m]")
    axes[2].set_title("Zieltrajektorie")

    for axis in axes:
        axis.set_xticks(x, labels, rotation=18, ha="right")
        axis.grid(axis="y", alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    anchors = aggregates[0]["anchors"] if aggregates else 0
    fig.suptitle(
        "MoFlow auf denselben Jülich-2009-Testszenen\n"
        "Punktabstände sind Nahkontakt-Proxys, keine sicheren Körperkollisionen; "
        f"{anchors} Zeitanker je Modell.",
        fontsize=13,
    )
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def summarize(
    root: Path, expected_anchors: int | None = None, plot: bool = True
) -> list[dict[str, Any]]:
    """Rohzeilen lesen, Vergleichbarkeit pruefen und Artefakte schreiben."""

    rows = _read_rows(root)
    anchors = _check_comparability(rows, expected_anchors)
    thresholds = tuple(rows[0]["thresholds"])
    aggregates = _aggregates(rows, thresholds)
    root.mkdir(parents=True, exist_ok=True)
    _write_csv(root / "collision_comparison.csv", rows)
    (root / "collision_comparison.json").write_text(
        json.dumps(
            {
                "definition": (
                    "Abstands-Proxys zwischen getrackten Personenpunkten; "
                    "keine gesicherten physischen Koerperkollisionen."
                ),
                "thresholds_m": list(thresholds),
                "anchors": [
                    {"recording_name": name, "start_frame": frame}
                    for name, frame in anchors
                ],
                "rows": rows,
                "aggregates": aggregates,
            },
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    _write_report(root / "collision_report.md", aggregates, len(anchors))
    if plot:
        _write_plot(root / "collision_comparison.png", aggregates)
    return aggregates


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", default="outputs/bi2009_collision_reanalysis"
    )
    parser.add_argument(
        "--expected-anchors",
        type=int,
        default=None,
        help=(
            "Erwartete Ankerzahl je Variante (z. B. --anchor-count des Jobs). "
            "Ohne Angabe wird nur verlangt, dass alle Varianten dieselben "
            "Anker haben."
        ),
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Nur CSV/JSON/Report schreiben, keine PNG-Grafik.",
    )
    args = parser.parse_args(argv)
    root = Path(args.root)
    try:
        summarize(
            root, expected_anchors=args.expected_anchors, plot=not args.no_plot
        )
    except (ComparabilityError, FileNotFoundError, ValueError) as error:
        parser.exit(2, f"Abbruch: {error}\n")
    print(f"Vergleich geschrieben: {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
