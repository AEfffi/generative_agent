"""Messung A: Kommen sich Personen in den Vorhersagen echter Szenen näher als in Wirklichkeit?

Im Weltbaukasten gehen die Modelle oft durch ein einzelnes Gegenüber hindurch. Diese Messung
trennt zwei Erklärungen: Kann das Modell nicht ausweichen (dann auch in echten, dichten Szenen
zu viele Unterschreitungen), oder kennt es nur die leere Szene nicht (dann in echten Szenen
etwa so wie die echten Bahnen)?

Für jede echte Szene des Splits sagen die Modelle alle Personen gemeinsam vorher. Je Personen-
paar wird der kleinste Abstand im Vorhersagezeitraum bestimmt, zwischen den 0,4-s-Punkten
gleichzeitig linear weiterbewegt (zwei Personen, die sich zwischen zwei Punkten kreuzen,
zählen also mit Abstand fast 0). Dasselbe für die echten Bahnen. Gezählt wird je Person:
Kommt sie irgendwem näher als die Grenze c, und war sie am Anker noch mindestens c entfernt?

Grenzen: nn_p1 aus dem Trainingssplit (so nah kommen sich echte Menschen höchstens noch;
darunter überlappen die Körper, „durchdringen“), der Kollisionsradius aus dem MoFlow-Training
und die festen Grenzen des Weltbaukastens. Aufgeteilt nach Dichte (Personen in der Szene) und
nach Art des Paars (gegenläufig, gleichläufig).

    .venv/bin/python -m model_comparison.real_distances \\
        --moflow-student-checkpoint 'test_outputs/bi2009_ar_hier_v2_12g_m8/imle_bi2009/*/models/checkpoint_best.pt' \\
        --moflow-teacher-checkpoint 'test_outputs/bi2009_ar_hier_v2_12g_m8/cor_fm_bi2009/*/models/checkpoint_best.pt' \\
        --output-dir outputs/model_comparison/messung_a_abstaende_val
"""
from __future__ import annotations

import argparse
import csv
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from model_comparison.dataset_card import STANDING_SPEED_MPS
from model_comparison.encounter_reference import (
    AXIS,
    INK,
    MUTED,
    OPPOSITE_COS,
    SECONDARY,
    SURFACE,
    git_state,
    style_axis,
)
from model_comparison.run import checkpoint_path
from model_comparison.worldbuilder.metrics import BOOTSTRAP_DRAWS, FIXED_THRESHOLDS_M
from model_comparison.worldbuilder.suite import MODEL_LABELS, ModelSuite, extra_teacher_key
from simple_social_step.common import file_sha256, now_iso, project_path, write_json
from simple_social_step.data import DataSettings, build_split
from spdiff_baseline.evaluate import scene_iterator

SPARSE_MAX_PERSONS = 5  # von Hand gesetzt (Gespräch 03.11.): „dünn“ = höchstens fünf Personen in der Szene
CDF_MAX_M = 1.2  # von Hand gesetzt: Bildausschnitt der Abstandsverteilung
MODEL_COLORS = {"moflow_student": "#d96a21", "moflow_teacher": "#9c4a14", "spdiff": "#8c4bac",
                "gru": "#2577b5", "cvm": "#7a7a74"}  # wie im Weltbaukasten (static/app.js)
EXTRA_COLORS = ("#2a9d8f", "#e9c46a", "#e76f51", "#264653", "#b5838d")  # für zusätzliche Teacher (z. B. V1, V3)
PAIR_FILTERS = ("alle", "gegenläufig", "gleichläufig")
TRUTH = "echt"


# Geometrie -----------------------------------------------------------------------------------

def closest_approach(paths: np.ndarray) -> np.ndarray:
    """Kleinster Abstand je Paar [A,A] für Bahnen [A,T,2], zwischen den Punkten gleichzeitig linear.

    Beide Personen bewegen sich im selben Zeitabschnitt geradlinig; der Abstandsvektor ändert
    sich dann linear, sein Minimum je Abschnitt liegt am Lotfußpunkt (auf [0, 1] begrenzt).
    """
    relative = paths[:, None] - paths[None]  # [A,A,T,2]
    start, step = relative[..., :-1, :], np.diff(relative, axis=-2)
    length = (step ** 2).sum(-1)
    moving = length > 0
    t = np.where(moving, -(start * step).sum(-1) / np.where(moving, length, 1.0), 0.0)
    closest = start + np.clip(t, 0.0, 1.0)[..., None] * step
    return np.sqrt((closest ** 2).sum(-1)).min(-1)


def pair_kinds(velocity: np.ndarray) -> np.ndarray:
    """Art je Paar [A,A]: 'gegenläufig', 'gleichläufig' oder 'stehend' (mindestens einer steht)."""
    speed = np.linalg.norm(velocity, axis=-1)
    heading = velocity / np.maximum(speed, 1e-12)[:, None]
    cosine = heading @ heading.T
    standing = speed < STANDING_SPEED_MPS
    kinds = np.where(cosine < OPPOSITE_COS, "gegenläufig", "gleichläufig").astype(object)
    kinds[standing[:, None] | standing[None, :]] = "stehend"
    return kinds


def person_hits(minimum: np.ndarray, start: np.ndarray, threshold: float, allowed: np.ndarray) -> np.ndarray:
    """Je Person [A]: kommt sie in einem erlaubten Paar näher als ``threshold``, obwohl sie am Anker
    mindestens ``threshold`` entfernt war? ``minimum`` [..., A, A], ``start`` und ``allowed`` [A,A]."""
    eye = np.eye(start.shape[0], dtype=bool)
    usable = allowed & (start >= threshold) & ~eye
    return ((minimum < threshold) & usable).any(-1)


def nearest(minimum: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """Kleinster Abstand je Person zu irgendeinem erlaubten Partner [..., A]; inf ohne Partner."""
    eye = np.eye(allowed.shape[0], dtype=bool)
    return np.where(allowed & ~eye, minimum, np.inf).min(-1)


# Messen --------------------------------------------------------------------------------------

def scene_cohort(batch) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Kohorte, Anker [A,2], Schritt am Anker [A,2] und Personen in der Szene.

    Kohorte: alle vorhergesagten Personen mit voller echter Zukunft und zwei gültigen letzten
    Punkten (für die Laufrichtung). Nicht die strikte Kohorte ``target_mask``: Die verlangt die
    volle Vergangenheit und schließt damit den Anfang jeder Aufnahme aus, also gerade die dünnen
    Szenen; vorhergesagt werden diese Personen trotzdem.
    """
    inputs, targets = batch.inputs, batch.targets
    cohort = (targets.prediction_mask[0] & targets.future_valid[0].all(-1) & inputs.past_valid[0, :, -2:].all(-1))
    past = inputs.past_position[0].double().numpy()
    return cohort.numpy(), past[:, -1], past[:, -1] - past[:, -2], int(inputs.agent_mask[0].sum())


def measure_scene(batches: dict[str, tuple[Any, dict[str, Any]]], suite: ModelSuite, keys: list[str],
                  seed: int, thresholds: list[float], dt: float) -> tuple[dict[str, Any], dict[str, float]]:
    """Treffer je Grenze und Paarfilter sowie kleinste Abstände je Person, echt und je Modell."""
    batch = batches["base"][0]
    cohort, anchor, step, persons = scene_cohort(batch)
    rows = np.flatnonzero(cohort)
    record: dict[str, Any] = {"personen": persons, "kohorte": int(len(rows)), "quellen": {}}
    seconds: dict[str, float] = {}
    if len(rows) < 2:
        return record, seconds
    kinds = pair_kinds(step[rows] / dt)
    allowed = {"alle": np.ones(kinds.shape, dtype=bool),
               "gegenläufig": kinds == "gegenläufig", "gleichläufig": kinds == "gleichläufig"}
    start = np.linalg.norm(anchor[rows, None] - anchor[None, rows], axis=-1)
    truth = batch.targets.future_position[0].double().numpy()[rows]
    sources = {TRUTH: truth[None]}
    for key in keys:
        begin = time.perf_counter()
        sources[key] = suite._predict(key, batches, seed)[:, rows]
        seconds[key] = time.perf_counter() - begin
    for name, futures in sources.items():
        minimum = np.stack([closest_approach(np.concatenate([anchor[rows, None], future], axis=1))
                            for future in futures])  # [K,A,A]
        record["quellen"][name] = {
            "treffer": {kind: np.array([person_hits(minimum, start, c, mask).mean(0) for c in thresholds])
                        for kind, mask in allowed.items()},  # [C,A], Mittel über K
            "naechster": {kind: nearest(minimum, mask) for kind, mask in allowed.items()},  # [K,A]
        }
    return record, seconds


def iterate_batches(suite: ModelSuite, settings: DataSettings, split: str, keys: list[str],
                    max_scenes: int | None):
    """Dieselbe echte Szene je Konfiguration; MoFlow braucht seine eigene Normierung."""
    from data.dataloader_juelich import seq_collate_juelich

    cfg_keys = sorted({key if key.startswith("moflow_") else "base" for key in keys} | {"base"})
    datasets = {key: build_split(settings, split, suite.cfgs[key]) for key in cfg_keys}
    sizes = {len(dataset) for dataset in datasets.values()}
    if len(sizes) != 1:
        raise ValueError(f"Splits je Konfiguration unterschiedlich groß: {sizes}")
    indices = list(range(min(sizes.pop(), max_scenes or sys.maxsize)))
    iterators = {key: scene_iterator(dataset, indices, 4) for key, dataset in datasets.items()}
    for _ in indices:
        items = {key: next(iterator) for key, iterator in iterators.items()}
        base = items["base"][1]
        for key, (_, batch) in items.items():
            same = (batch.meta.scene_id == base.meta.scene_id and batch.meta.start_frame == base.meta.start_frame
                    and torch.equal(batch.inputs.past_position, base.inputs.past_position))
            if not same:
                raise ValueError(f"Konfiguration {key} liefert eine andere Szene als base")
        yield base, {key: (batch, seq_collate_juelich([item])) for key, (item, batch) in items.items()}


# Zusammenfassen ------------------------------------------------------------------------------

def density_classes(persons: np.ndarray) -> tuple[np.ndarray, dict[str, str]]:
    """Dünn bis ``SPARSE_MAX_PERSONS``, den Rest am Median teilen (gemessen im ausgewerteten Split)."""
    rest = persons[persons > SPARSE_MAX_PERSONS]
    split = float(np.median(rest)) if len(rest) else np.inf
    labels = np.where(persons <= SPARSE_MAX_PERSONS, "dünn", np.where(persons <= split, "mittel", "dicht"))
    names = {"dünn": f"dünn (bis {SPARSE_MAX_PERSONS} Personen)",
             "mittel": f"mittel ({SPARSE_MAX_PERSONS + 1} bis {split:.0f})",
             "dicht": f"dicht (über {split:.0f})"}
    return labels, names


def cluster_rate(hits: np.ndarray, sizes: np.ndarray, clusters: np.ndarray,
                 rng: np.random.Generator) -> tuple[float, list[float] | None]:
    """Anteil und 95-%-Bereich per Bootstrap über ganze Gruppen (Aufnahmen oder Szenen)."""
    if sizes.sum() == 0:
        return float("nan"), None
    rate = float(hits.sum() / sizes.sum())
    names = np.unique(clusters)
    if len(names) < 3:
        return rate, None
    group_hits = np.array([hits[clusters == name].sum() for name in names])
    group_sizes = np.array([sizes[clusters == name].sum() for name in names])
    picks = rng.integers(0, len(names), size=(BOOTSTRAP_DRAWS, len(names)))
    totals = group_sizes[picks].sum(1)
    draws = group_hits[picks].sum(1) / np.where(totals > 0, totals, 1)
    return rate, np.quantile(draws[totals > 0], [0.025, 0.975]).tolist()


def summarize(records: list[dict[str, Any]], sources: list[str], thresholds: list[float],
              seed: int) -> dict[str, Any]:
    used = [record for record in records if record["quellen"]]
    persons = np.array([record["personen"] for record in used])
    labels, names = density_classes(persons)
    recordings = np.array([record["aufnahme"] for record in used])
    clusters = recordings if len(np.unique(recordings)) >= 3 else np.array([record["index"] for record in used])
    rng = np.random.default_rng(seed)
    rows = []
    for density in ("alle", "dünn", "mittel", "dicht"):
        chosen = np.ones(len(used), dtype=bool) if density == "alle" else labels == density
        if not chosen.any():
            continue
        for kind in PAIR_FILTERS:
            for source in sources:
                hits = np.stack([used[i]["quellen"][source]["treffer"][kind].sum(-1) for i in np.flatnonzero(chosen)])
                sizes = np.array([used[i]["kohorte"] for i in np.flatnonzero(chosen)], dtype=float)
                near = np.concatenate([used[i]["quellen"][source]["naechster"][kind].ravel()
                                       for i in np.flatnonzero(chosen)])
                near = near[np.isfinite(near)]
                row = {"dichte": density, "paare": kind, "quelle": source,
                       "szenen": int(chosen.sum()), "personen": int(sizes.sum()),
                       "naechster_median_m": float(np.median(near)) if len(near) else None}
                for slot, threshold in enumerate(thresholds):
                    rate, interval = cluster_rate(hits[:, slot], sizes, clusters[chosen], rng)
                    row[f"unter_{threshold:.3f}"] = rate
                    row[f"unter_{threshold:.3f}_bereich"] = interval
                rows.append(row)
    return {"zeilen": rows, "dichteklassen": names,
            "bootstrap_ueber": "Aufnahmen" if clusters is recordings else "Szenen",
            "gruppen": int(len(np.unique(clusters)))}


# Bilder und Bericht --------------------------------------------------------------------------

def source_label(source: str) -> str:
    return "echte Bahnen" if source == TRUTH else MODEL_LABELS[source]


def source_style(source: str) -> dict[str, Any]:
    if source == TRUTH:
        return {"color": INK, "linewidth": 2.2, "linestyle": (0, (4, 2))}
    return {"color": MODEL_COLORS[source], "linewidth": 2.0}


def plot_distribution(path: Path, records: list[dict[str, Any]], sources: list[str],
                      marks: dict[str, float]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    used = [record for record in records if record["quellen"]]
    labels, names = density_classes(np.array([record["personen"] for record in used]))
    densities = [density for density in ("dünn", "mittel", "dicht") if (labels == density).any()]
    figure, axes = plt.subplots(2, len(densities), figsize=(4.2 * len(densities), 6.6), squeeze=False,
                                sharex=True, sharey="row", facecolor=SURFACE)
    grid = np.linspace(0, CDF_MAX_M, 241)
    for row, kind in enumerate(("alle", "gegenläufig")):
        for column, density in enumerate(densities):
            axis = axes[row][column]
            style_axis(axis)
            chosen = np.flatnonzero(labels == density)
            for source in sources:
                near = np.concatenate([used[i]["quellen"][source]["naechster"][kind].ravel() for i in chosen])
                near = near[np.isfinite(near)]
                if len(near):
                    share = np.searchsorted(np.sort(near), grid, side="right") / len(near)
                    axis.plot(grid, 100 * share, label=source_label(source), **source_style(source))
            for text, value in marks.items():
                axis.axvline(value, color=MUTED, linewidth=0.9, linestyle=(0, (1, 2)))
                if row == 0 and column == 0:
                    axis.text(value, 1.0, f" {text}", transform=axis.get_xaxis_transform(), color=SECONDARY,
                              fontsize=8, va="top", rotation=90)
            title = names[density] if row == 0 else f"{names[density]}, nur Gegenläufer"
            axis.set_title(title, color=INK, fontsize=10, loc="left")
            if column == 0:
                axis.set_ylabel("Personen mit kleinerem Abstand [%]", color=SECONDARY, fontsize=9)
            if row == 1:
                axis.set_xlabel("kleinster Abstand zu einer anderen Person in 4,8 s [m]", color=SECONDARY, fontsize=9)
    axes[0][-1].legend(frameon=False, fontsize=8, labelcolor=SECONDARY, loc="lower right")
    figure.suptitle("Wie nah kommen sich Personen? Echte Szenen, Vorhersage gegen echte Bahnen",
                    color=INK, fontsize=11, x=0.01, ha="left")
    figure.tight_layout()
    figure.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(figure)


def plot_shares(path: Path, summary: dict[str, Any], sources: list[str], thresholds: dict[str, float]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    densities = [density for density in ("dünn", "mittel", "dicht")
                 if any(row["dichte"] == density for row in summary["zeilen"])]
    figure, axes = plt.subplots(1, len(thresholds), figsize=(5.2 * len(thresholds), 3.8), squeeze=False,
                                facecolor=SURFACE)
    width = 0.8 / len(sources)
    for column, (text, threshold) in enumerate(thresholds.items()):
        axis = axes[0][column]
        style_axis(axis)
        for slot, source in enumerate(sources):
            for position, density in enumerate(densities):
                row = next(row for row in summary["zeilen"]
                           if row["dichte"] == density and row["paare"] == "alle" and row["quelle"] == source)
                rate, interval = row[f"unter_{threshold:.3f}"], row[f"unter_{threshold:.3f}_bereich"]
                x = position - 0.4 + width * (slot + 0.5)
                style = source_style(source)
                axis.bar(x, 100 * rate, width=width * 0.92, color=style["color"],
                         label=source_label(source) if position == 0 else None,
                         hatch="//" if source == TRUTH else None, edgecolor=SURFACE if source != TRUTH else AXIS)
                if interval is not None:
                    low, high = sorted((100 * interval[0], 100 * interval[1]))
                    axis.errorbar(x, 100 * rate, yerr=[[max(0.0, 100 * rate - low)], [max(0.0, high - 100 * rate)]],
                                  fmt="none", ecolor=INK, elinewidth=1, capsize=2)
        axis.set_xticks(range(len(densities)), [summary["dichteklassen"][density] for density in densities],
                        fontsize=8)
        axis.set_ylabel("Anteil Personen [%]", color=SECONDARY, fontsize=9)
        axis.set_title(f"näher als {threshold:.3f} m ({text})", color=INK, fontsize=10, loc="left")
    axes[0][0].legend(frameon=False, fontsize=8, labelcolor=SECONDARY)
    figure.suptitle("Wie viele Personen kommen jemandem zu nahe? (Balken: 95-%-Bereich per Bootstrap)",
                    color=INK, fontsize=11, x=0.01, ha="left")
    figure.tight_layout()
    figure.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(figure)


def _pct(value: float | None) -> str:
    return "–" if value is None or not np.isfinite(value) else f"{100 * value:.1f} %"


def write_report(path: Path, summary: dict[str, Any], sources: list[str], marks: dict[str, float],
                 meta: dict[str, Any]) -> None:
    durch, radius = marks["durchdringen"], marks["MoFlow-Training"]
    lines = [
        "# Messung A: Abstände in echten Szenen",
        "",
        f"Split `{meta['split']}`, {meta['szenen']} Szenen, {meta['kohorte']} Personen mit voller Zukunft. "
        f"Modelle: {', '.join(source_label(s) for s in sources if s != TRUTH)}. Seed {meta['seed']} + Szenenindex.",
        "",
        f"- **Durchdringen**: näher als {durch:.3f} m (nn_p1 im Trainingssplit: so nah kommen sich echte Menschen "
        "höchstens noch).",
        f"- **MoFlow-Trainingsgrenze**: {radius:.3f} m (`collision_radius_m` der Kollisionsstrafe).",
        "- Je Person: kommt sie irgendwem in den 4,8 s näher, obwohl sie am Anker noch weiter weg war. "
        "Modelle: Mittel über die K Zukünfte.",
        f"- 95-%-Bereich: Bootstrap über {summary['gruppen']} {summary['bootstrap_ueber']}.",
        "",
        "| Dichte | Paare | Quelle | Personen | durchdringen | unter MoFlow-Grenze | nächster Abstand (Median) |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for row in summary["zeilen"]:
        if row["paare"] == "gleichläufig":
            continue
        density = summary["dichteklassen"].get(row["dichte"], "alle Szenen")
        median = row["naechster_median_m"]
        lines.append(f"| {density} | {row['paare']} | {source_label(row['quelle'])} | {row['personen']} | "
                     f"{_pct(row[f'unter_{durch:.3f}'])} | {_pct(row[f'unter_{radius:.3f}'])} | "
                     f"{'–' if median is None else f'{median:.2f} m'} |")
    lines += [
        "",
        "Bilder: `abstand_verteilung.png` (Anteil Personen unter jedem Abstand), `unterschreitung.png` "
        "(Anteile je Dichte).",
        "",
        "## Grenzen der Messung",
        "",
        "- Nur Personen mit voller beobachteter Zukunft zählen; wer den Messbereich verlässt, fehlt in "
        "Wirklichkeit und Vorhersage gleich.",
        "- Zwischen den 0,4-s-Punkten wird geradlinig weitergerechnet, für echte Bahnen wie für Vorhersagen.",
        "- Szenen überlappen zeitlich; der Bootstrap über ganze Aufnahmen berücksichtigt das, über Szenen nicht.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    flat = [{key: (" … ".join(f"{v:.4f}" for v in value) if isinstance(value, list) else value)
             for key, value in row.items()} for row in rows]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)


# Ablauf --------------------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--moflow-student-checkpoint")
    parser.add_argument("--moflow-teacher-checkpoint")
    parser.add_argument("--moflow-teacher-guidance", choices=("zwischen", "ende", "alle"),
                        help="Teacher sampelt mit Kollisions-Guidance (moflow_objectives.guidance)")
    parser.add_argument("--spdiff-checkpoint")
    parser.add_argument("--gru-checkpoint")
    parser.add_argument("--moflow-teacher-extra", action="append", default=[], metavar="NAME=PFAD",
                        help="weiterer MoFlow-Teacher zum Vergleich, z. B. V3=…; mehrfach angebbar")
    parser.add_argument("--no-cvm", action="store_true", help="konstante Geschwindigkeit weglassen")
    parser.add_argument("--data-dir", default="data/interim/moflow_bi2009")
    parser.add_argument("--subset", default="bi2009")
    parser.add_argument("--split", default="val", choices=("val", "test"))
    parser.add_argument("--max-scenes", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    output = project_path(args.output_dir)
    if output.exists():
        raise SystemExit(f"{output} gibt es schon; bitte einen neuen Ordner angeben.")
    torch.set_num_threads(args.num_threads)
    paths = {name: None if value is None else checkpoint_path(value) for name, value in (
        ("moflow_student", args.moflow_student_checkpoint), ("moflow_teacher", args.moflow_teacher_checkpoint),
        ("spdiff", args.spdiff_checkpoint), ("gru", args.gru_checkpoint))}
    if not any(paths.values()):
        raise SystemExit("Mindestens ein Modell-Checkpoint nötig.")
    extra = {}
    for item in args.moflow_teacher_extra:
        name, separator, value = item.partition("=")
        if not separator:
            raise SystemExit(f"--moflow-teacher-extra erwartet NAME=PFAD, nicht {item!r}")
        extra[name] = checkpoint_path(value)
    settings = DataSettings(directory=args.data_dir, subset=args.subset)
    print("Lade Trainingsdaten und Modelle …", flush=True)
    suite = ModelSuite(settings, torch.device(args.device), teacher_guidance=args.moflow_teacher_guidance,
                       extra_teachers=extra, **paths)
    palette = iter(EXTRA_COLORS)
    for key, model in suite.models.items():
        MODEL_LABELS.setdefault(key, model.label)
        if key not in MODEL_COLORS:
            MODEL_COLORS[key] = next(palette)
    keys = [key for key in suite.models if not (key == "cvm" and args.no_cvm)]
    radii = {float(suite.cfgs[key].get("collision_radius_m")) for key in keys
             if key.startswith("moflow_") and suite.cfgs[key].get("collision_radius_m") is not None}
    if len(radii) > 1:
        raise SystemExit(f"Student und Teacher haben verschiedene Kollisionsradien: {sorted(radii)}")
    marks = {"durchdringen": float(suite.context.nn_p1)}
    if radii:
        marks["MoFlow-Training"] = radii.pop()
    thresholds = sorted({round(value, 6) for value in (*marks.values(), *FIXED_THRESHOLDS_M)})

    records, seconds, count = [], defaultdict(float), 0
    start = time.perf_counter()
    for batch, batches in iterate_batches(suite, settings, args.split, keys, args.max_scenes):
        index = batch.meta.dataset_index[0]
        record, used = measure_scene(batches, suite, keys, args.seed + index, thresholds, settings.dt)
        record.update(index=index, aufnahme=batch.meta.recording_name[0])
        records.append(record)
        for key, value in used.items():
            seconds[key] += value
        count += 1
        if count % 25 == 0:
            print(f"[{time.strftime('%H:%M:%S')}] {count} Szenen, {time.perf_counter() - start:.0f} s", flush=True)
    sources = [TRUTH, *keys]
    summary = summarize(records, sources, thresholds, args.seed)
    if "MoFlow-Training" not in marks:
        marks["MoFlow-Training"] = max(FIXED_THRESHOLDS_M)

    output.mkdir(parents=True)
    meta = {"split": args.split, "szenen": sum(1 for r in records if r["quellen"]),
            "szenen_gesamt": len(records), "kohorte": int(sum(r["kohorte"] for r in records if r["quellen"])),
            "seed": args.seed}
    plot_distribution(output / "abstand_verteilung.png", records, sources, marks)
    plot_shares(output / "unterschreitung.png", summary, sources, marks)
    write_report(output / "BERICHT.md", summary, sources, marks, meta)
    write_csv(output / "summary.csv", summary["zeilen"])
    np.savez_compressed(output / "naechster_abstand.npz", **{
        f"{source}__{kind}__{record['index']}": record["quellen"][source]["naechster"][kind]
        for record in records if record["quellen"] for source in sources for kind in PAIR_FILTERS})
    write_json(output / "summary.json", {
        "erstellt": now_iso(), **meta, "grenzen_m": thresholds, "markierungen_m": marks,
        "dichteklassen": summary["dichteklassen"], "bootstrap_ueber": summary["bootstrap_ueber"],
        "gruppen": summary["gruppen"], "zeilen": summary["zeilen"],
        "rechenzeit_s": dict(seconds),
        "szenen": [{key: record[key] for key in ("index", "aufnahme", "personen", "kohorte")} for record in records],
    })
    write_json(output / "manifest.json", {
        "erstellt": now_iso(), "befehl": "python -m model_comparison.real_distances " + " ".join(sys.argv[1:]),
        "checkpoints": {key: {"pfad": str(path), "sha256": file_sha256(path)}
                        for key, path in {**paths, **{extra_teacher_key(name): path
                                                      for name, path in extra.items()}}.items() if path is not None},
        "modelle": suite.describe(), "kontext": suite.context.to_dict(),
        "python": platform.python_version(), "torch": torch.__version__, "git": git_state(),
    })
    print(f"[{time.strftime('%H:%M:%S')}] Geschrieben: {output}", flush=True)


if __name__ == "__main__":
    main()
