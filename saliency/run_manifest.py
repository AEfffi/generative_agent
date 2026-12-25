"""Selbstbeschreibung eines MoFlow-Laufs (Teacher oder Student).

Ein MoFlow-Checkpoint enthaelt nur Gewichte, Optimierer und EMA. Die Modellkonfiguration
liegt als YAML neben dem Lauf, die Min-Max-Normierung wird beim Laden aus den Pickles neu
berechnet, und welche Epoche als "beste" gilt, steht nur im Log. Das Manifest
``moflow_manifest.json`` im Laufordner haelt das fest, damit ein Lauf wie Social-GRU und
SPDiff ohne Vorwissen ausgewertet werden kann:

* Konfiguration (Werte und SHA-256 der YAML),
* Daten (Subset, Kohorten und Summen je Split, SHA-256 der Pickles),
* Normierung (Min-Max von Vergangenheit und Zukunft),
* alle Checkpoints (Groesse, SHA-256, Schritt, Epoche),
* Validierungsverlauf je Epoche (aus den TensorBoard-Dateien des Trainings),
* Checkpoint-Wahl: was der Trainer gewaehlt hat (bester von K Samples, nutzt die echte
  Zukunft) und was nach dem einheitlichen Kriterium (erwarteter Fehler eines Samples,
  ``JADE_avg``) am besten ist -- dasselbe Kriterium, nach dem SPDiff waehlt.

``saliency.runtime`` prueft Konfiguration, Checkpoint, Normierung und Daten gegen das
Manifest, sobald eines existiert. Die Daten werden ueber Kohortengroessen und Summen der
Positionen verglichen, nicht ueber Dateibytes: Pickles, die auf dem Cluster (andere
Python-Version) neu geschrieben wurden, haben andere Bytes bei gleichem Inhalt.
Aeltere Laeufe bekommen das Manifest nachtraeglich:

    .venv/bin/python -m saliency.run_manifest --run-dir <Laufordner> \\
        --data-dir data/interim/moflow_bi2009 --subset bi2009
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import struct
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from . import ROOT

FORMAT = "moflow_run_manifest/v1"
MANIFEST_NAME = "moflow_manifest.json"
UNIFIED_CRITERION = "JADE_avg"
TRAINER_CRITERION = "JADE_min"
HISTORY_KEYS = ("JADE_min", "JADE_avg", "JFDE_min", "JFDE_avg", "ADE_avg", "FDE_avg")
NORMALIZATION_KEYS = ("past_traj_min", "past_traj_max", "fut_traj_min", "fut_traj_max")
# Diese Namen wuerden bei gleichem Wert zuerst gewaehlt (beides sind "beste" Staende).
PREFERRED_NAMES = ("checkpoint_best_avg.pt", "checkpoint_best.pt")


class ManifestMismatch(ValueError):
    """Ein geladener Lauf passt nicht zu seinem Manifest."""


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# --------------------------------------------------------------------------- #
# Validierungsverlauf aus den TensorBoard-Dateien
# --------------------------------------------------------------------------- #


def read_tensorboard_scalars(directory: str | Path) -> dict[str, dict[int, float]]:
    """Skalare ``{tag: {schritt: wert}}`` ohne das tensorboard-Paket lesen.

    Gelesen werden TFRecord-Dateien mit den Protobuf-Klassen von tensorboardX (die der
    Trainer ohnehin braucht). Eine abgeschnittene Datei, etwa nach einem Abbruch,
    liefert, was bis dahin vollstaendig geschrieben war.
    """
    try:
        from tensorboardX.proto import event_pb2
    except ImportError:
        return {}
    scalars: dict[str, dict[int, float]] = defaultdict(dict)
    for path in sorted(Path(directory).glob("**/events.out.tfevents.*")):
        with path.open("rb") as handle:
            while True:
                header = handle.read(12)  # Laenge (8) + CRC (4)
                if len(header) < 12:
                    break
                (length,) = struct.unpack("<Q", header[:8])
                payload = handle.read(length)
                handle.read(4)  # CRC der Nutzdaten
                if len(payload) < length:
                    break
                try:
                    event = event_pb2.Event.FromString(payload)
                except Exception:  # noqa: BLE001 -- beschaedigter Rest der Datei
                    break
                for value in event.summary.value:
                    if value.HasField("simple_value"):
                        scalars[value.tag][int(event.step)] = float(value.simple_value)
    return dict(scalars)


def validation_history(run_dir: str | Path, future_frames: int, dt: float) -> list[dict[str, float]]:
    """Validierungswerte je Epoche beim letzten Horizont (bei 12 x 0,4 s also 4,8 s)."""
    scalars = read_tensorboard_scalars(Path(run_dir) / "tb")
    horizon = f"{future_frames * dt:.1f}s"
    series = {key: scalars.get(f"eval_val/{key}_{horizon}", {}) for key in HISTORY_KEYS}
    epochs = sorted(set(series["JADE_min"]) & set(series["JADE_avg"]))
    return [
        {"epoch": epoch, **{key: series[key][epoch] for key in HISTORY_KEYS if epoch in series[key]}}
        for epoch in epochs
    ]


# --------------------------------------------------------------------------- #
# Daten und Normierung
# --------------------------------------------------------------------------- #


def normalization_of(cfg: Any) -> dict[str, list[float]]:
    """Min-Max-Werte, die ``JuelichDataset`` aus dem Trainingssplit auf ``cfg`` gelegt hat."""
    return {
        key: torch.as_tensor(cfg[key]).detach().cpu().double().flatten().tolist()
        for key in NORMALIZATION_KEYS
    }


def data_summary(dataset: Any) -> dict[str, Any]:
    """Kohortengroessen und Summen eines Splits -- robust gegen andere Datei-Bytes."""
    scenes = dataset.scenes
    past_sum = torch.zeros(2, dtype=torch.float64)
    past_square_sum = 0.0
    future_sum = torch.zeros(2, dtype=torch.float64)
    past_points = future_points = context_slots = target_slots = 0
    for scene in scenes:
        past_valid = scene["past_valid_mask"] & scene["context_mask"][:, None]
        position = scene["past_traj_original_scale"][..., :2][past_valid].double()
        past_sum += position.sum(dim=0)
        past_square_sum += float(position.square().sum())
        past_points += int(past_valid.sum())
        future_valid = scene["future_valid_mask"] & scene["prediction_mask"][:, None]
        future_sum += scene["fut_traj_original_scale"][future_valid].double().sum(dim=0)
        future_points += int(future_valid.sum())
        context_slots += int(scene["context_mask"].sum())
        target_slots += int(scene["target_mask"].sum())
    return {
        "num_scenes": len(scenes),
        "recordings": sorted({str(scene["recording_name"]) for scene in scenes}),
        "num_context_slots": context_slots,
        "num_target_slots": target_slots,
        "num_past_points": past_points,
        "num_future_points": future_points,
        "past_position_sum": [float(v) for v in past_sum],
        "past_position_square_sum": float(past_square_sum),
        "future_displacement_sum": [float(v) for v in future_sum],
    }


def summary_differences(expected: dict[str, Any], actual: dict[str, Any], rtol: float = 1e-6) -> list[str]:
    """Namen der Felder, die abweichen. Zaehler exakt, Summen mit relativer Toleranz."""
    differences = []
    for key, value in expected.items():
        other = actual.get(key)
        numeric = isinstance(value, float) or (
            isinstance(value, list) and bool(value) and all(isinstance(v, float) for v in value)
        )
        if numeric and other is not None and np.shape(value) == np.shape(other):
            same = np.allclose(np.asarray(value, dtype=float), np.asarray(other, dtype=float), rtol=rtol, atol=1e-6)
        else:
            same = value == other
        if not same:
            differences.append(key)
    return differences


# --------------------------------------------------------------------------- #
# Checkpoints und Auswahl
# --------------------------------------------------------------------------- #


def checkpoint_records(models_dir: Path, iterations_per_epoch: int | None) -> list[dict[str, Any]]:
    """Name, Groesse, SHA-256, Schritt und Epoche jedes Checkpoints im Laufordner."""
    records = []
    for path in sorted(models_dir.glob("*.pt")):
        step = None
        try:
            state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            step = int(state["step"]) if isinstance(state, dict) and "step" in state else None
            del state
        except Exception:  # noqa: BLE001 -- unlesbarer Checkpoint bleibt ohne Schritt
            pass
        named = re.fullmatch(r"checkpoint_epoch_(\d+)\.pt", path.name)
        if named:
            epoch = int(named.group(1))
        elif step is not None and iterations_per_epoch:
            epoch = step // iterations_per_epoch
        else:
            epoch = None
        records.append({
            "name": path.name, "bytes": path.stat().st_size, "sha256": file_sha256(path),
            "step": step, "epoch": epoch,
        })
    return records


def choose_checkpoint(
    history: list[dict[str, float]], records: list[dict[str, Any]], criterion: str = UNIFIED_CRITERION,
) -> dict[str, Any]:
    """Waehlt unter den vorhandenen Checkpoints den mit dem kleinsten ``criterion`` (Validierung).

    Gibt zusaetzlich an, welche Epochen laut Verlauf besser waren, deren Checkpoint aber
    nicht mehr existiert (der Trainer behaelt nur die letzten Epochen).
    """
    result: dict[str, Any] = {"criterion": criterion, "recommended": None, "trainer_choice": None,
                              "available": [], "better_epochs_without_checkpoint": []}
    by_epoch = {row["epoch"]: row for row in history}
    for record in records:
        row = by_epoch.get(record["epoch"])
        if row is not None and criterion in row:
            result["available"].append({"file": record["name"], "epoch": record["epoch"],
                                        **{k: row[k] for k in (TRAINER_CRITERION, UNIFIED_CRITERION) if k in row}})
    if not result["available"]:
        result["note"] = "kein Validierungsverlauf zu den vorhandenen Checkpoints gefunden"
        return result

    def rank(entry):
        priority = PREFERRED_NAMES.index(entry["file"]) if entry["file"] in PREFERRED_NAMES else len(PREFERRED_NAMES)
        return entry[criterion], priority, -entry["epoch"]

    result["recommended"] = min(result["available"], key=rank)
    trainer = next((e for e in result["available"] if e["file"] == "checkpoint_best.pt"), None)
    if trainer is not None:
        result["trainer_choice"] = {**trainer, "criterion": f"{TRAINER_CRITERION} (bester von K Samples)"}
        result["difference_to_trainer_choice"] = result["recommended"][criterion] - trainer[criterion]
    have = {record["epoch"] for record in records}
    best_value = result["recommended"][criterion]
    result["better_epochs_without_checkpoint"] = sorted(
        ({"epoch": row["epoch"], criterion: row[criterion]}
         for row in history if criterion in row and row[criterion] < best_value and row["epoch"] not in have),
        key=lambda item: item[criterion],
    )[:3]
    return result


# --------------------------------------------------------------------------- #
# Manifest bauen, lesen, pruefen
# --------------------------------------------------------------------------- #


def _git_commit() -> str | None:
    try:
        done = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
    except OSError:
        return None
    return done.stdout.strip() or None if done.returncode == 0 else None


def build_manifest(run_dir: str | Path, data_dir: str | Path, subset: str) -> dict[str, Any]:
    """Manifest eines Teacher- oder Student-Laufs aus Konfiguration, Daten und Checkpoints."""
    from data.dataloader_juelich import JuelichDataset

    from .runtime import _prepare_model_config, _prepare_teacher_config, _resolve_model_config

    run_dir = Path(run_dir).resolve()
    models_dir = run_dir / "models"
    if not models_dir.is_dir():
        raise FileNotFoundError(f"Kein models-Ordner in {run_dir}")
    config_path = _resolve_model_config(models_dir / "checkpoint_best.pt", "auto")
    raw_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    kind = "teacher" if raw_config.get("denoising_method") == "fm" else "student"
    cfg = (_prepare_teacher_config if kind == "teacher" else _prepare_model_config)(config_path, torch.device("cpu"))

    data_path = Path(data_dir)
    data_path = data_path if data_path.is_absolute() else ROOT / data_path
    pickles = {split: data_path / "original" / subset / f"{subset}_{split}.pkl" for split in ("train", "val", "test")}
    # Der Trainingssplit zuerst: er legt die Min-Max-Werte auf cfg.
    datasets = {"train": JuelichDataset(cfg=cfg, training=True, data_dir=str(data_path), subset=subset,
                                        rotate_time_frame=cfg.rotate_time_frame, imle=False)}
    for split in ("val", "test"):
        datasets[split] = JuelichDataset(cfg=cfg, training=False, data_dir=str(data_path), subset=subset,
                                         rotate_time_frame=cfg.rotate_time_frame, imle=False, split=split)

    batch_size = int(cfg.get("train_batch_size", 1))
    iterations_per_epoch = math.ceil(len(datasets["train"]) / batch_size)
    records = checkpoint_records(models_dir, iterations_per_epoch)
    # Gegenprobe der Epochenrechnung an den Dateien, deren Epoche im Namen steht.
    epoch_consistent = all(
        record["step"] // iterations_per_epoch == record["epoch"]
        for record in records if re.fullmatch(r"checkpoint_epoch_\d+\.pt", record["name"]) and record["step"] is not None
    )
    if not epoch_consistent:
        for record in records:
            if not re.fullmatch(r"checkpoint_epoch_\d+\.pt", record["name"]):
                record["epoch"] = None
    history = validation_history(run_dir, int(cfg.future_frames), float(cfg.get("target_dt", 1.0)))

    return {
        "format": FORMAT,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "kind": kind,
        "run_dir": run_dir.name,
        "git": _git_commit(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "config": {"file": config_path.name, "sha256": file_sha256(config_path), "values": raw_config},
        "data": {
            "subset": subset,
            "past_frames": int(cfg.past_frames), "future_frames": int(cfg.future_frames),
            "target_dt": float(cfg.get("target_dt", 1.0)),
            "sha256": {split: file_sha256(path) for split, path in pickles.items()},
            "splits": {split: data_summary(dataset) for split, dataset in datasets.items()},
        },
        "normalization": normalization_of(cfg),
        "training": {"iterations_per_epoch": iterations_per_epoch, "train_batch_size": batch_size,
                     "epoch_rule_checked_against_files": epoch_consistent},
        "checkpoints": records,
        "validation_history": history,
        "selection": choose_checkpoint(history, records),
        "limitations": [
            "Die Daten werden ueber Kohortengroessen und Summen verglichen, nicht ueber Dateibytes.",
            "Der Validierungsverlauf stammt aus den TensorBoard-Dateien; fehlen sie, entfaellt die Empfehlung.",
            "Fuer nachtraeglich erstellte Manifeste gilt der Stand der Dateien zum Zeitpunkt `created`.",
        ],
    }


def write_manifest(run_dir: str | Path, manifest: dict[str, Any], *, force: bool = False) -> Path:
    path = Path(run_dir) / MANIFEST_NAME
    if path.exists() and not force:
        raise FileExistsError(f"{path} existiert bereits; zum bewussten Ersetzen --force angeben")
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)
    return path


def load_manifest(run_dir: str | Path) -> dict[str, Any] | None:
    path = Path(run_dir) / MANIFEST_NAME
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def verify_run_manifest(
    checkpoint: str | Path, model_config: str | Path, cfg: Any, subset: str,
    dataset: Any = None, split: str | None = None,
) -> dict[str, Any] | None:
    """Prueft einen geladenen Lauf gegen sein Manifest; ohne Manifest geschieht nichts.

    ``cfg`` muss die Min-Max-Werte des Trainingssplits tragen (Nebeneffekt des Aufbaus
    von ``JuelichDataset``), ``dataset`` ist der gerade geladene Split.
    """
    checkpoint = Path(checkpoint)
    run_dir = checkpoint.parent.parent
    manifest = load_manifest(run_dir)
    if manifest is None:
        return None
    problems = []
    if manifest.get("format") != FORMAT:
        problems.append(f"unbekanntes Manifestformat {manifest.get('format')!r}")
    if subset != manifest["data"]["subset"]:
        problems.append(f"Subset {subset!r} statt {manifest['data']['subset']!r}")
    if file_sha256(model_config) != manifest["config"]["sha256"]:
        problems.append(f"Konfiguration {Path(model_config).name} weicht vom Manifest ab")
    record = next((r for r in manifest["checkpoints"] if r["name"] == checkpoint.name), None)
    if record is not None and (checkpoint.stat().st_size != record["bytes"] or file_sha256(checkpoint) != record["sha256"]):
        problems.append(f"{checkpoint.name} ist nicht mehr der Stand des Manifests")
    live = normalization_of(cfg)
    for key in NORMALIZATION_KEYS:
        if not np.allclose(live[key], manifest["normalization"][key], rtol=1e-6, atol=1e-7):
            problems.append(f"Normierung {key} weicht ab")
    if dataset is not None and split in manifest["data"]["splits"]:
        differences = summary_differences(manifest["data"]["splits"][split], data_summary(dataset))
        if differences:
            problems.append(f"Daten des Splits {split!r} weichen ab ({', '.join(differences)})")
    if problems:
        raise ManifestMismatch(
            f"Der Lauf {run_dir.name} passt nicht zu {MANIFEST_NAME}: " + "; ".join(problems)
            + ". Sind das die Pickles des Trainings? Nur wenn die Aenderung gewollt ist, das Manifest mit "
            "`python -m saliency.run_manifest ... --force` neu schreiben oder `model.manifest_check: off` setzen."
        )
    return {"manifest": str(run_dir / MANIFEST_NAME), "split": split, "checkpoint": checkpoint.name}


def format_summary(manifest: dict[str, Any]) -> str:
    selection = manifest["selection"]
    lines = [
        f"{manifest['kind']}-Lauf {manifest['run_dir']}: Subset {manifest['data']['subset']}, "
        f"Konfiguration {manifest['config']['file']}",
    ]
    if not selection["available"]:
        return "\n".join(lines + [selection.get("note", "keine Auswahl moeglich")])
    recommended = (selection["recommended"] or {}).get("file")
    chosen = (selection["trainer_choice"] or {}).get("file")
    lines.append(f"{'Checkpoint':28s} {'Epoche':>6} {'JADE_min':>9} {'JADE_avg':>9}")
    for entry in sorted(selection["available"], key=lambda e: (e["epoch"], e["file"])):
        marks = (" <- Wahl des Trainers (JADE_min)" if entry["file"] == chosen else "") + (
            " <- Empfehlung (JADE_avg)" if entry["file"] == recommended else "")
        lines.append(f"{entry['file']:28s} {entry['epoch']:6d} {entry.get('JADE_min', float('nan')):9.4f} "
                     f"{entry.get('JADE_avg', float('nan')):9.4f}{marks}")
    for item in selection["better_epochs_without_checkpoint"]:
        lines.append(f"Besser war Epoche {item['epoch']} (JADE_avg {item['JADE_avg']:.4f}), "
                     "ihr Checkpoint wurde bei der Rotation geloescht.")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, help="Laufordner mit models/ und der YAML-Konfiguration")
    parser.add_argument("--data-dir", default="data/interim/moflow_bi2009")
    parser.add_argument("--subset", default="bi2009")
    parser.add_argument("--force", action="store_true", help="ein vorhandenes Manifest ersetzen")
    parser.add_argument("--show", action="store_true", help="vorhandenes Manifest nur anzeigen")
    args = parser.parse_args()
    if args.show:
        manifest = load_manifest(args.run_dir)
        if manifest is None:
            raise SystemExit(f"Kein {MANIFEST_NAME} in {args.run_dir}")
    else:
        manifest = build_manifest(args.run_dir, args.data_dir, args.subset)
        print(f"Geschrieben: {write_manifest(args.run_dir, manifest, force=args.force)}")
    print(format_summary(manifest))


if __name__ == "__main__":
    main()
