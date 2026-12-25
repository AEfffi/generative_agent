"""Wie stabil sind die Kanteneffekte? Seeds und Varianten im Vergleich.

Liest ``intervention_val_h3/direct_effects_by_distance.csv`` aller
heruntergeladenen Laeufe. Die Datei stammt aus ``intervention.py``: 60
gleichmaessig verteilte Validierungsszenen, jede Kante j->i einzeln im
Schritt h abgeschaltet, direkter Effekt in cm. Alle Laeufe muessen dieselben
Kanten in derselben Reihenfolge enthalten.

Ausgewertet werden nur Kanten an strikte Zielpersonen:

* **Median des direkten Effekts je Abstandsband**, Abstand aus dem eigenen
  Rollout des Laufs unmittelbar vor Schritt h,
* **Spearman-Rangkorrelation** der Kanteneffekte je Laufpaar. Damit jeder
  Vergleich dieselben Kanten nutzt, entscheidet der Abstand im Referenzlauf
  (``--reference``), ob eine Kante unter ``--max-distance`` liegt,
* **gleiche staerkste Kante:** Anteil der Zielpersonen, bei denen beide Laeufe
  denselben Sender als staerksten ausweisen (alle Sender, bei Gleichstand der
  erste in Dateireihenfolge),
* **staerkste Kante gleich naechster Nachbar** je Lauf (eigener Rollout).

Ausgaben unter ``outputs/simple_social_step/kantenstabilitaet/``:
``kantenstabilitaet.json`` und ``kantenstabilitaet.md``.

    .venv/bin/python -m simple_social_step.edge_stability
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np

from .common import now_iso, project_path, write_json

# Ablationen haben keinen oder keinen trainierten Nachbarpfad (wie in compare_gif)
SKIP_MARKERS = ("nosocial", "smoke")
EDGE_FILE = Path("intervention_val_h3") / "direct_effects_by_distance.csv"
DEFAULT_BANDS = ((0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.0))


def load_edges(path: str | Path) -> dict[str, np.ndarray]:
    """CSV aus ``intervention.aggregate_direct_effects`` als Spaltenarrays."""
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        rows = np.array([[float(value) for value in row] for row in reader], dtype=np.float64)
    columns = {name: rows[:, index] for index, name in enumerate(header)}
    for name in ("dataset_index", "receiver", "sender", "receiver_is_target"):
        columns[name] = columns[name].astype(np.int64)
    return columns


def average_ranks(values: np.ndarray) -> np.ndarray:
    """Raenge 1..n, Gleichstaende erhalten den mittleren Rang."""
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ordered = values[order]
    starts = np.concatenate([[0], np.flatnonzero(np.diff(ordered)) + 1])
    ends = np.concatenate([starts[1:], [len(values)]])
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.repeat((starts + ends + 1) / 2.0, ends - starts)
    return ranks


def spearman(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.corrcoef(average_ranks(first), average_ranks(second))[0, 1])


def pick_per_receiver(key: np.ndarray, value: np.ndarray, largest: bool) -> dict[int, int]:
    """Zeilenindex mit groesstem bzw. kleinstem Wert je Empfaenger.

    Bei Gleichstand gewinnt die erste Zeile in Dateireihenfolge.
    """
    index = np.arange(len(key))
    if largest:
        order = np.lexsort((-index, value, key))  # je Gruppe zuletzt: groesster Wert, kleinster Index
        last = np.r_[key[order][1:] != key[order][:-1], True]
        chosen = order[last]
    else:
        order = np.lexsort((index, value, key))  # je Gruppe zuerst: kleinster Wert, kleinster Index
        first = np.r_[True, key[order][1:] != key[order][:-1]]
        chosen = order[first]
    return {int(key[row]): int(row) for row in chosen}


def band_median(values: np.ndarray) -> float | None:
    """Median eines Abstandsbands; ``None``, wenn das Band keine Kanten hat."""
    return float(np.median(values)) if len(values) else None


def receiver_key(edges: dict[str, np.ndarray]) -> np.ndarray:
    return edges["dataset_index"] * 100_000 + edges["receiver"]


def check_aligned(runs: dict[str, dict[str, np.ndarray]]) -> None:
    names = list(runs)
    reference = runs[names[0]]
    for name in names[1:]:
        for column in ("dataset_index", "receiver", "sender", "receiver_is_target"):
            if not np.array_equal(runs[name][column], reference[column]):
                raise ValueError(f"Kanten von {name} und {names[0]} stimmen nicht ueberein ({column})")


def stability_report(
    runs: dict[str, dict[str, np.ndarray]],
    labels: dict[str, str],
    reference: str,
    max_distance: float = 3.0,
    bands: tuple[tuple[float, float], ...] = DEFAULT_BANDS,
) -> dict[str, Any]:
    check_aligned(runs)
    base = runs[reference]
    target = base["receiver_is_target"] == 1
    near = target & (base["distance_m"] < max_distance)
    key = receiver_key(base)

    strongest = {}
    per_run = {}
    for name, edges in runs.items():
        picks = pick_per_receiver(key[target], edges["direct_cm"][target], largest=True)
        nearest = pick_per_receiver(key[target], edges["distance_m"][target], largest=False)
        senders = edges["sender"][target]
        strongest[name] = {receiver: senders[row] for receiver, row in picks.items()}
        effect = edges["direct_cm"][target]
        distance = edges["distance_m"][target]
        per_run[name] = {
            "label": labels[name],
            "median_direct_cm_by_distance": {
                f"{low:g}-{high:g} m": band_median(effect[(distance >= low) & (distance < high)])
                for low, high in bands
            },
            "p99_direct_cm": float(np.quantile(effect, 0.99)),
            "max_direct_cm": float(effect.max()),
            "strongest_is_nearest": float(np.mean([
                picks[receiver] == nearest[receiver] for receiver in picks
            ])),
        }

    receivers = sorted(strongest[reference])
    pairs = []
    for first, second in itertools.combinations(runs, 2):
        pairs.append({
            "runs": [first, second],
            "labels": [labels[first], labels[second]],
            "spearman": spearman(runs[first]["direct_cm"][near], runs[second]["direct_cm"][near]),
            "same_strongest_sender": float(np.mean([
                strongest[first][receiver] == strongest[second][receiver] for receiver in receivers
            ])),
        })

    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for pair in pairs:
        groups.setdefault(tuple(sorted(pair["labels"])), []).append(pair)
    group_rows = []
    for (first, second), members in sorted(groups.items()):
        rho = [pair["spearman"] for pair in members]
        same = [pair["same_strongest_sender"] for pair in members]
        group_rows.append({
            "labels": [first, second],
            "num_pairs": len(members),
            "spearman_min": min(rho), "spearman_max": max(rho),
            "same_strongest_sender_min": min(same), "same_strongest_sender_max": max(same),
        })

    return {
        "reference_run": reference,
        "max_distance_m": max_distance,
        "num_scenes": int(len(np.unique(base["dataset_index"]))),
        "num_target_receivers": len(receivers),
        "num_edges_compared": int(near.sum()),
        "runs": per_run,
        "pairs": pairs,
        "groups": group_rows,
    }


def run_label(manifest: dict[str, Any]) -> str:
    model = manifest["settings"]["model"]
    kind = "Paargewicht" if model.get("pair_gate") else "Distanzgewicht"
    return f"{kind} {float(model['bandwidth_m']):.1f} m".replace(".", ",")


def discover_runs(root: Path) -> list[Path]:
    return [
        path.parent for path in sorted(root.glob("*/run_manifest.json"))
        if not any(marker in path.parent.name for marker in SKIP_MARKERS) and (path.parent / EDGE_FILE).is_file()
    ]


def markdown(report: dict[str, Any], step_h: int | None) -> str:
    step = f"Schritt {step_h}" if step_h is not None else "dem gespeicherten Schritt"
    lines = [
        "# Stabilitaet der Kanteneffekte",
        "",
        f"{report['num_scenes']} Validierungsszenen, Eingriff in {step}, "
        f"{report['num_target_receivers']} strikte Zielpersonen als Empfaenger. "
        f"Rangkorrelation ueber {report['num_edges_compared']} Kanten unter "
        f"{report['max_distance_m']:g} m im Rollout von {report['reference_run']}.",
        "",
        "| Lauf | Variante | " + " | ".join(
            f"Median {band}" for band in next(iter(report["runs"].values()))["median_direct_cm_by_distance"]
        ) + " | staerkste = naechste |",
        "|---|---|" + "---:|" * (len(DEFAULT_BANDS) + 1),
    ]
    for name, row in report["runs"].items():
        medians = " | ".join(
            "keine Kanten" if value is None else f"{value:.3f} cm"
            for value in row["median_direct_cm_by_distance"].values()
        )
        lines.append(f"| {name} | {row['label']} | {medians} | {100 * row['strongest_is_nearest']:.1f} % |")
    lines += [
        "",
        "| Variante A | Variante B | Paare | Spearman | gleiche staerkste Kante |",
        "|---|---|---:|---:|---:|",
    ]
    for group in report["groups"]:
        lines.append(
            f"| {group['labels'][0]} | {group['labels'][1]} | {group['num_pairs']} | "
            f"{group['spearman_min']:.2f}-{group['spearman_max']:.2f} | "
            f"{100 * group['same_strongest_sender_min']:.0f}-{100 * group['same_strongest_sender_max']:.0f} % |"
        )
    lines += [
        "",
        "Jeder Lauf misst entlang seines eigenen Rollouts bis zum Eingriffsschritt. "
        "Aussage ueber die Modelle, kein Nachweis menschlicher Kausalitaet.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", default="downloads/simple_social_step")
    parser.add_argument("--reference", default="full_seed42", help="Lauf, dessen Abstaende die Kantenauswahl bestimmen")
    parser.add_argument("--max-distance", type=float, default=3.0)
    parser.add_argument("--output-dir", default="outputs/simple_social_step/kantenstabilitaet")
    args = parser.parse_args()

    run_dirs = discover_runs(project_path(args.runs_root))
    if len(run_dirs) < 2:
        raise FileNotFoundError(f"Mindestens zwei Laeufe mit {EDGE_FILE} unter {args.runs_root} noetig")
    names = [run.name for run in run_dirs]
    if args.reference not in names:
        raise ValueError(f"Referenzlauf {args.reference!r} fehlt (vorhanden: {names})")
    runs = {run.name: load_edges(run / EDGE_FILE) for run in run_dirs}
    labels = {
        run.name: run_label(json.loads((run / "run_manifest.json").read_text(encoding="utf-8")))
        for run in run_dirs
    }
    seeds = {
        run.name: json.loads((run / "run_manifest.json").read_text(encoding="utf-8")).get("seed")
        for run in run_dirs
    }
    report = stability_report(runs, labels, args.reference, args.max_distance)
    for name, row in report["runs"].items():
        row["seed"] = seeds[name]
    intervention_json = run_dirs[0] / EDGE_FILE.parent / "intervention.json"
    step_h = (json.loads(intervention_json.read_text(encoding="utf-8")).get("step_h")
              if intervention_json.is_file() else None)

    output_dir = project_path(args.output_dir)
    write_json(output_dir / "kantenstabilitaet.json", {
        "created": now_iso(),
        "runs_root": str(project_path(args.runs_root)),
        "edge_file": str(EDGE_FILE),
        "step_h": step_h,
        **report,
    })
    text = markdown(report, step_h)
    (output_dir / "kantenstabilitaet.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"Ausgabe: {output_dir}")


if __name__ == "__main__":
    main()
