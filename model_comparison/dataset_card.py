"""Datenkarte: Eingaben, Skalen und Kohorten je vorbereitetem Datensatz.

Alle drei Modelle lesen dieselben Szenen-Pickles (``data/interim/moflow_*``).
Die Karte zeigt, was dabei als Eingabe ankommt und welche Skalen die Daten
nahelegen, damit Datensaetze vergleichbar werden, bevor ein Modell darauf
trainiert wird:

* Kohorten je Split und ob sich Aufnahmen zwischen Splits ueberschneiden,
* Positionsbereich (Eingangskanal der Min-Max-Normierung) und Geschwindigkeiten,
* Abstand zum naechsten Nachbarn -- wie nah sich Personen wirklich kommen; daran
  laesst sich ein Personenradius aus den Daten statt von Hand ableiten,
* Standardabweichung der normierten Zukunft -- der Vergleichswert zum fest
  eingestellten ``sigma_data`` des MoFlow-Teachers (Standard 0,13, aus dem
  ETH/UCY-Setup uebernommen),
* RMS der naechsten Beschleunigung -- der Wert, den ``acceleration_scale_mps2:
  auto`` im SPDiff-Training verwendet.

    .venv/bin/python -m model_comparison.dataset_card
    .venv/bin/python -m model_comparison.dataset_card \\
        --dataset bi2009=data/interim/moflow_bi2009:bi2009 --output karte.json
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import torch

from simple_social_step import ROOT
from simple_social_step.data import (
    DataSettings,
    build_split,
    describe_split,
    loader_config,
    make_loader,
    train_normalization,
)

SPLITS = ("train", "val", "test")
# Der in moflow_official/cfg/juelich/cor_fm.yml fest eingestellte Wert.
CONFIGURED_SIGMA_DATA = 0.13
STANDING_SPEED_MPS = 0.1


def _display_path(path: Path) -> str:
    """Pfad relativ zum Projekt, sonst unveraendert."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def discover(root: Path | None = None) -> dict[str, tuple[str, str]]:
    """Alle vollstaendig vorbereiteten Datensaetze als ``name -> (ordner, subset)``."""
    root = ROOT / "data" / "interim" if root is None else Path(root)
    found: dict[str, tuple[str, str]] = {}
    for train in sorted(root.glob("moflow_*/original/*/*_train.pkl")):
        subset = train.parent.name
        if train.name != f"{subset}_train.pkl":
            continue
        if all((train.parent / f"{subset}_{split}.pkl").exists() for split in SPLITS):
            directory = train.parents[2]
            found[directory.name.removeprefix("moflow_")] = (_display_path(directory), subset)
    return found


def read_metadata(directory: str, subset: str) -> dict[str, Any]:
    """Aufbau-Metadaten des Trainings-Pickles: Horizonte, Stride, Obergrenzen, Quelle."""
    path = Path(directory)
    path = path if path.is_absolute() else ROOT / path
    with open(path / "original" / subset / f"{subset}_train.pkl", "rb") as handle:
        data = pickle.load(handle)
    return {
        "past_frames": int(data.get("obs_len", 8)),
        "future_frames": int(data.get("pred_len", 12)),
        "dt": float(data.get("target_dt", 0.4)),
        "scene_stride": int(data.get("scene_stride", 1)),
        "max_train_context_slots": data.get("max_train_context_slots"),
        "max_eval_context_slots": data.get("max_eval_context_slots"),
        "source_dataset": data.get("source_dataset"),
        "mask_contract": data.get("mask_contract"),
    }


def is_thinned(pickle_info: dict[str, Any]) -> bool:
    """True, wenn der Datensatz nicht jeden Modellanker enthaelt (Smoke-/Teilmenge)."""
    return (pickle_info["scene_stride"] != 1 or pickle_info["max_train_context_slots"] is not None
            or pickle_info["max_eval_context_slots"] is not None)


def step_speeds(scenes: list[dict[str, Any]], dt: float) -> torch.Tensor:
    """Geschwindigkeit [m/s] aller aufeinanderfolgenden gueltigen Kontextpunkte."""
    chunks = []
    for scene in scenes:
        valid = scene["past_valid_mask"] & scene["context_mask"][:, None]
        position = scene["past_traj_original_scale"][..., :2]
        pair = valid[:, 1:] & valid[:, :-1]
        step = (position[:, 1:] - position[:, :-1]).norm(dim=-1) / dt
        chunks.append(step[pair])
    return torch.cat(chunks) if chunks else torch.zeros(0)


def nearest_neighbour_distances(scenes: list[dict[str, Any]]) -> torch.Tensor:
    """Abstand jeder Kontextperson zu ihrem naechsten Nachbarn am Anker [m].

    Jeder Rasterzeitpunkt ist genau einmal Anker, die Verteilung zaehlt also keinen
    Zeitpunkt doppelt. Abstand ist Mitte zu Mitte (gemessene Kopfposition).
    """
    chunks = []
    for scene in scenes:
        position = scene["past_traj_original_scale"][scene["context_mask"]][:, -1, :2]
        if len(position) < 2:
            continue
        distance = torch.cdist(position, position)
        distance.fill_diagonal_(float("inf"))
        chunks.append(distance.min(dim=1).values)
    return torch.cat(chunks) if chunks else torch.zeros(0)


def full_history_share(scenes: list[dict[str, Any]]) -> float:
    """Anteil der Kontext-Slots mit allen beobachteten Vergangenheitspunkten."""
    full = sum(int((scene["past_valid_mask"].all(dim=1) & scene["context_mask"]).sum()) for scene in scenes)
    total = sum(int(scene["context_mask"].sum()) for scene in scenes)
    return full / max(total, 1)


def normalised_future(scenes: list[dict[str, Any]]) -> torch.Tensor:
    """Normierte Zukunftsverschiebungen [N,2]; nur echte Punkte der Vorhersagepersonen."""
    parts = [scene["fut_traj"][scene["future_valid_mask"] & scene["prediction_mask"][:, None]] for scene in scenes]
    return torch.cat(parts) if parts else torch.zeros(0, 2)


def acceleration_rms(train, cfg, normalization: dict[str, Any], batch_size: int = 8) -> dict[str, Any]:
    """Dieselbe Schaetzung wie ``acceleration_scale_mps2: auto`` im SPDiff-Training."""
    from spdiff_baseline.common import load_settings
    from spdiff_baseline.train import estimate_acceleration_scale

    model_config = load_settings()["model"]
    return estimate_acceleration_scale(make_loader(train, batch_size, shuffle=False), model_config, normalization)


def build_card(
    directory: str, subset: str, *, dt: float | None = None, past_frames: int | None = None,
    future_frames: int | None = None, with_acceleration: bool = True,
) -> dict[str, Any]:
    stored = read_metadata(directory, subset)
    dt = stored["dt"] if dt is None else dt
    past_frames = stored["past_frames"] if past_frames is None else past_frames
    future_frames = stored["future_frames"] if future_frames is None else future_frames
    settings = DataSettings(directory=directory, subset=subset, past_frames=past_frames,
                            future_frames=future_frames, dt=dt)
    cfg = loader_config(settings)
    cfg.data_norm = "min_max"  # wie im MoFlow-Training: Statistik des Trainingssplits
    datasets = {"train": build_split(settings, "train", cfg)}
    for split in ("val", "test"):
        datasets[split] = build_split(settings, split, cfg)

    train = datasets["train"]
    splits = {name: describe_split(dataset) for name, dataset in datasets.items()}
    recordings = {name: set(info["recordings"]) for name, info in splits.items()}
    overlap = sorted(
        (recordings["train"] & recordings["val"]) | (recordings["train"] & recordings["test"])
        | (recordings["val"] & recordings["test"])
    )

    speeds = step_speeds(train.scenes, dt)
    nearest = nearest_neighbour_distances(train.scenes)
    future = normalised_future(train.scenes)
    past_min, past_max = (torch.tensor(values) for values in (cfg.past_traj_min, cfg.past_traj_max))
    card: dict[str, Any] = {
        "directory": directory, "subset": subset, "dt": dt,
        "past_frames": past_frames, "future_frames": future_frames,
        "pickle": {key: stored[key] for key in (
            "source_dataset", "scene_stride", "max_train_context_slots", "max_eval_context_slots", "mask_contract")},
        "thinned": is_thinned(stored),
        "splits": splits,
        "recording_overlap_between_splits": overlap,
        "full_history_share_train": round(full_history_share(train.scenes), 4),
        "speed_mps": {
            "median": round(float(speeds.median()), 3),
            "p95": round(float(speeds.quantile(0.95)), 3),
            "max": round(float(speeds.max()), 3),
            "share_standing": round(float((speeds < STANDING_SPEED_MPS).float().mean()), 4),
        },
        "nearest_neighbour_m": None if not len(nearest) else {
            "median": round(float(nearest.median()), 3),
            "p5": round(float(nearest.quantile(0.05)), 3),
            "p1": round(float(nearest.quantile(0.01)), 3),
            "share_below_0.4m": round(float((nearest < 0.4).float().mean()), 4),
        },
        "position_range_m": {
            "x": [round(float(past_min[0]), 3), round(float(past_max[0]), 3)],
            "y": [round(float(past_min[1]), 3), round(float(past_max[1]), 3)],
        },
        "normalised_future_std": {
            "x": round(float(future[:, 0].std()), 4),
            "y": round(float(future[:, 1].std()), 4),
            "pooled": round(float(future.flatten().std()), 4),
            "configured_sigma_data": CONFIGURED_SIGMA_DATA,
        },
    }
    if with_acceleration:
        card["acceleration"] = acceleration_rms(train, cfg, train_normalization(cfg))
    return card


def format_cards(cards: dict[str, dict[str, Any]]) -> str:
    """Eine Spalte je Datensatz, eine Zeile je Kennzahl."""
    names = list(cards)
    table: list[tuple[str, list[str]]] = [
        ("Horizont (Past + Zukunft, dt)",
         [f"{cards[n]['past_frames']}+{cards[n]['future_frames']}, {cards[n]['dt']:g} s" for n in names]),
        ("Quelle / Szenen-Stride",
         [f"{cards[n]['pickle']['source_dataset']} / {cards[n]['pickle']['scene_stride']}"
          + (" *" if cards[n]["thinned"] else "") for n in names]),
    ]
    for split in SPLITS:
        table.append((f"{split}: Szenen / Aufnahmen",
                      [f"{cards[n]['splits'][split]['num_scenes']} / {len(cards[n]['splits'][split]['recordings'])}"
                       for n in names]))
    for split in SPLITS:
        table.append((f"{split}: Kontext- / Ziel-Slots",
                      [f"{cards[n]['splits'][split]['num_context_slots']} / "
                       f"{cards[n]['splits'][split]['num_target_slots']}" for n in names]))
    table += [
        ("max. Personen je Szene (train)", [str(cards[n]["splits"]["train"]["max_agents"]) for n in names]),
        ("Aufnahmen in mehreren Splits", [str(len(cards[n]["recording_overlap_between_splits"])) for n in names]),
        ("volle Historie (train)", [f"{cards[n]['full_history_share_train']:.0%}" for n in names]),
        ("Tempo Median / 95 % [m/s]",
         [f"{cards[n]['speed_mps']['median']:.2f} / {cards[n]['speed_mps']['p95']:.2f}" for n in names]),
        ("Anteil stehend (<0,1 m/s)", [f"{cards[n]['speed_mps']['share_standing']:.0%}" for n in names]),
        ("Nächster Nachbar Median / 5 % / 1 % [m]",
         ["-" if cards[n]["nearest_neighbour_m"] is None else
          "{median:.2f} / {p5:.2f} / {p1:.2f}".format(**cards[n]["nearest_neighbour_m"]) for n in names]),
        ("Anteil mit Nachbar näher als 0,4 m",
         ["-" if cards[n]["nearest_neighbour_m"] is None else
          f"{cards[n]['nearest_neighbour_m']['share_below_0.4m']:.0%}" for n in names]),
        ("x-Bereich [m]", ["{:.1f}..{:.1f}".format(*cards[n]["position_range_m"]["x"]) for n in names]),
        ("y-Bereich [m]", ["{:.1f}..{:.1f}".format(*cards[n]["position_range_m"]["y"]) for n in names]),
        ("Std norm. Zukunft x / y",
         [f"{cards[n]['normalised_future_std']['x']:.3f} / {cards[n]['normalised_future_std']['y']:.3f}"
          for n in names]),
        (f"Std gesamt (Teacher: {CONFIGURED_SIGMA_DATA})",
         [f"{cards[n]['normalised_future_std']['pooled']:.3f}" for n in names]),
    ]
    if all("acceleration" in cards[n] for n in names):
        table.append(("Beschleunigungs-RMS [m/s^2]",
                      [f"{cards[n]['acceleration']['scale_mps2']:.3f}" for n in names]))

    label_width = max(len(label) for label, _ in table) + 2
    width = max(len(cell) for _, cells in table for cell in cells + names) + 2
    lines = [f"{'':<{label_width}}" + "".join(f"{name:>{width}}" for name in names),
             f"{'':<{label_width}}" + "".join(f"{'-' * (width - 2):>{width}}" for _ in names)]
    lines += [f"{label:<{label_width}}" + "".join(f"{cell:>{width}}" for cell in cells) for label, cells in table]
    if any(cards[n]["thinned"] for n in names):
        lines.append("* ausgeduennt: nicht jeder Modellanker (Stride > 1 oder Obergrenze), z. B. ein Smoke-Datensatz")
    return "\n".join(lines)


def parse_dataset(value: str) -> tuple[str, tuple[str, str]]:
    try:
        name, rest = value.split("=", 1)
        directory, subset = rest.rsplit(":", 1)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Format: name=ordner:subset") from error
    return name, (directory, subset)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", action="append", type=parse_dataset, metavar="NAME=ORDNER:SUBSET",
                        help="wiederholbar; ohne Angabe werden alle Ordner unter data/interim gefunden")
    parser.add_argument("--dt", type=float, help="Standard: aus dem Pickle")
    parser.add_argument("--past-frames", type=int, help="Standard: aus dem Pickle")
    parser.add_argument("--future-frames", type=int, help="Standard: aus dem Pickle")
    parser.add_argument("--no-acceleration", action="store_true", help="SPDiff-Beschleunigungsschaetzung auslassen")
    parser.add_argument("--output", help="Karte zusaetzlich als JSON speichern")
    args = parser.parse_args()

    datasets = dict(args.dataset) if args.dataset else discover()
    if not datasets:
        raise SystemExit("Keine vorbereiteten Datensaetze gefunden (data/interim/moflow_*/original/...).")
    cards = {}
    for name, (directory, subset) in datasets.items():
        print(f"Lese {name} ({directory}, {subset}) ...", flush=True)
        cards[name] = build_card(directory, subset, dt=args.dt, past_frames=args.past_frames,
                                 future_frames=args.future_frames, with_acceleration=not args.no_acceleration)
    print()
    print(format_cards(cards))
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cards, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nGespeichert: {path}")


if __name__ == "__main__":
    main()
