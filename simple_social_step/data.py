"""Adapter auf die bestehende Juelich-Datenpipeline.

Es gibt hier bewusst keine zweite Datenpipeline: Splits, Einheiten, Drehung,
Zeitraster, Szenenanker und alle Masken kommen unveraendert aus
``moflow_official/data/dataloader_juelich.py`` und den Pickles unter
``data/interim/moflow_bi2009`` -- denselben Dateien, auf denen der F12-MoFlow-
Lauf ``bi2009_ar_hier_v2_12g_m8`` trainiert und ausgewertet wurde.

Der Adapter trennt nur sauber, was das Modell sehen darf
(:class:`SceneInputs`: Rohpositionen der Vergangenheit, deren Gueltigkeit und
die Personenmenge am Anker) von dem, was ausschliesslich Loss und Auswertung
nutzen (:class:`SceneTargets`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from . import ROOT
from data.dataloader_juelich import JuelichDataset, seq_collate_juelich


@dataclass(frozen=True)
class DataSettings:
    directory: str = "data/interim/moflow_bi2009"
    subset: str = "bi2009"
    past_frames: int = 8
    future_frames: int = 12
    dt: float = 0.4

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "DataSettings":
        return cls(**{key: values[key] for key in values if key in cls.__annotations__})

    @property
    def path(self) -> Path:
        path = Path(self.directory)
        return path if path.is_absolute() else ROOT / path


@dataclass
class SceneInputs:
    """Alles, was das Modell sehen darf.

    ``past_position``  [B,A,P,2] Rohpositionen in Metern (Weltkoordinaten nach
                       der Profil-Drehung); ungueltige Zeitpunkte sind 0 und
                       werden vom Modell nie gelesen.
    ``past_valid``     [B,A,P] tatsaechlich beobachtete Vergangenheit.
    ``agent_mask``     [B,A] kausal bekannte Personen am Anker
                       (``context_mask`` = ``prediction_mask`` im Schema v2);
                       False = Padding.
    """

    past_position: torch.Tensor
    past_valid: torch.Tensor
    agent_mask: torch.Tensor

    def to(self, device: torch.device | str) -> "SceneInputs":
        return SceneInputs(
            past_position=self.past_position.to(device),
            past_valid=self.past_valid.to(device),
            agent_mask=self.agent_mask.to(device),
        )


@dataclass
class SceneTargets:
    """Nur fuer Loss und Auswertung -- nie Eingang des Vorhersage-Forwards.

    ``future_position`` enthaelt an zensierten Zeitpunkten die kausal
    aufgefuellten Werte des Loaders. Sie sind keine Ground Truth; jede Nutzung
    muss ``future_valid`` beachten.
    """

    future_position: torch.Tensor  # [B,A,F,2] absolut, Meter
    future_valid: torch.Tensor  # [B,A,F] echte Zukunftspunkte
    target_mask: torch.Tensor  # [B,A] strikte Auswertungskohorte
    prediction_mask: torch.Tensor  # [B,A]

    def to(self, device: torch.device | str) -> "SceneTargets":
        return SceneTargets(
            future_position=self.future_position.to(device),
            future_valid=self.future_valid.to(device),
            target_mask=self.target_mask.to(device),
            prediction_mask=self.prediction_mask.to(device),
        )


@dataclass
class SceneMeta:
    dataset_index: list[int]
    scene_id: list[int]
    start_frame: list[int]
    recording_name: list[str]
    agent_ids: torch.Tensor  # [B,A], -1 = Padding


@dataclass
class SceneBatch:
    inputs: SceneInputs
    targets: SceneTargets
    meta: SceneMeta


def loader_config(settings: DataSettings) -> SimpleNamespace:
    """Minimal-Konfiguration fuer ``JuelichDataset``.

    ``data_norm='original'`` liefert die Rohwerte in Metern; die
    Min-Max-Statistik des Trainingssplits setzt der Loader trotzdem auf das
    Objekt (``past_traj_min``/``past_traj_max``). ``rotate`` bleibt aus, wie im
    F12-Lauf (Lauftag ohne ``_rot``).
    """
    return SimpleNamespace(
        past_frames=int(settings.past_frames),
        future_frames=int(settings.future_frames),
        target_dt=float(settings.dt),
        data_norm="original",
        rotate=False,
        rotate_aug=False,
    )


class _WithRecording(Dataset):
    """Reicht ``recording_name`` durch, den ``__getitem__`` sonst verwirft."""

    def __init__(self, dataset: JuelichDataset, indices: list[int] | None = None):
        self.dataset = dataset
        self.indices = list(range(len(dataset))) if indices is None else list(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, Any]:
        index = self.indices[item]
        output = dict(self.dataset[index])
        output["recording_name"] = self.dataset.scenes[index]["recording_name"]
        output["dataset_index"] = index
        return output


def collate_scenes(items: list[dict[str, Any]]) -> SceneBatch:
    batch = seq_collate_juelich(items)
    context_mask = batch["context_mask"]
    prediction_mask = batch["prediction_mask"] & context_mask
    past = batch["past_traj_original_scale"]
    past_position = past[..., :2].clone()
    past_valid = batch["past_valid_mask"] & context_mask[..., None]
    past_position[~past_valid] = 0.0

    anchor = past_position[:, :, -1]
    future_position = anchor[:, :, None] + batch["fut_traj_original_scale"]
    future_valid = batch["future_valid_mask"] & prediction_mask[..., None]
    future_position = torch.where(
        prediction_mask[..., None, None], future_position, torch.zeros_like(future_position)
    )
    if bool((context_mask & ~past_valid[:, :, -1]).any()):
        raise ValueError("Jede Kontextperson braucht einen gueltigen Ankerpunkt.")

    return SceneBatch(
        inputs=SceneInputs(
            past_position=past_position,
            past_valid=past_valid,
            agent_mask=context_mask,
        ),
        targets=SceneTargets(
            future_position=future_position,
            future_valid=future_valid,
            target_mask=batch["target_mask"] & context_mask,
            prediction_mask=prediction_mask,
        ),
        meta=SceneMeta(
            dataset_index=[int(item["dataset_index"]) for item in items],
            scene_id=[int(value) for value in batch["scene_id"].tolist()],
            start_frame=[int(value) for value in batch["start_frame"].tolist()],
            recording_name=[str(item["recording_name"]) for item in items],
            agent_ids=batch["agent_ids"],
        ),
    )


def build_split(
    settings: DataSettings,
    split: str,
    cfg: SimpleNamespace | None = None,
) -> JuelichDataset:
    """Einen Split laden. ``training=True`` nur fuer ``train`` (setzt Statistik)."""
    cfg = loader_config(settings) if cfg is None else cfg
    return JuelichDataset(
        cfg,
        training=(split == "train"),
        data_dir=str(settings.path),
        subset=settings.subset,
        split=split,
    )


def train_normalization(cfg: SimpleNamespace) -> dict[str, list[float]]:
    """Vorhandene Min-Max-Statistik des Trainingssplits wiederverwenden.

    ``JuelichDataset(training=True)`` legt ``past_traj_min/max`` fuer die sechs
    Kanaele [x, y, x_rel, y_rel, vx, vy] an. Das Modell braucht davon nur die
    absolute Position (Kanaele 0-1) und die Geschwindigkeit (Kanaele 4-5).
    """
    if not hasattr(cfg, "past_traj_min"):
        raise ValueError("Zuerst den Trainingssplit laden (setzt die Statistik).")
    past_min = [float(value) for value in cfg.past_traj_min]
    past_max = [float(value) for value in cfg.past_traj_max]
    return {
        "position_min": past_min[0:2],
        "position_max": past_max[0:2],
        "velocity_min": past_min[4:6],
        "velocity_max": past_max[4:6],
        "source": "JuelichDataset(train).past_traj_min/max, Kanaele 0-1 und 4-5",
    }


def subset_indices(length: int, limit: int | None, seed: int) -> list[int] | None:
    """Deterministische Teilmenge fuer Smoke-Laeufe (ganze Szenen)."""
    if limit is None or limit >= length:
        return None
    generator = np.random.default_rng(seed)
    return sorted(int(index) for index in generator.choice(length, size=limit, replace=False))


def make_loader(
    dataset: JuelichDataset,
    batch_size: int,
    shuffle: bool,
    seed: int = 0,
    indices: list[int] | None = None,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return DataLoader(
        _WithRecording(dataset, indices),
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        collate_fn=collate_scenes,
        num_workers=0,
        generator=generator,
    )


def describe_split(dataset: JuelichDataset) -> dict[str, Any]:
    """Kohortengroessen fuer Datenpruefung und Manifest."""
    scenes = dataset.scenes
    recordings = sorted({scene["recording_name"] for scene in scenes})
    return {
        "split": dataset.split,
        "num_scenes": len(scenes),
        "recordings": recordings,
        "num_context_slots": int(sum(int(scene["context_mask"].sum()) for scene in scenes)),
        "num_target_slots": int(sum(int(scene["target_mask"].sum()) for scene in scenes)),
        "num_target_scenes": int(sum(bool(scene["target_mask"].any()) for scene in scenes)),
        "num_partial_past_slots": int(
            sum(int((~scene["past_valid_mask"].all(dim=1)).sum()) for scene in scenes)
        ),
        "num_censored_future_points": int(
            sum(
                int((~scene["future_valid_mask"] & scene["prediction_mask"][:, None]).sum())
                for scene in scenes
            )
        ),
        "max_agents": int(max(int(scene["context_mask"].sum()) for scene in scenes)),
    }


def main() -> None:
    """Datenpruefung: Splits, Kohorten, Statistik; Abgleich mit MoFlow-Testmetriken.

    ``.venv/bin/python -m simple_social_step.data``
    """
    import argparse
    import json

    from .common import load_settings, project_path, write_json

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--moflow-metrics",
        default="test_outputs/bi2009_ar_hier_v2_12g_m8/imle_bi2009",
        help="Ordner oder Datei mit gespeicherter MoFlow-metrics_test.json zum Kohortenabgleich",
    )
    args = parser.parse_args()
    settings = load_settings(args.config)
    data_settings = DataSettings.from_dict(settings["data"])
    cfg = loader_config(data_settings)
    report = {"data_dir": str(data_settings.path), "splits": {}}
    for split in ("train", "val", "test"):
        report["splits"][split] = describe_split(build_split(data_settings, split, cfg))
    report["normalization"] = train_normalization(cfg)
    recordings = [set(report["splits"][split]["recordings"]) for split in ("train", "val", "test")]
    report["recordings_disjoint"] = not (
        recordings[0] & recordings[1] or recordings[0] & recordings[2] or recordings[1] & recordings[2]
    )
    reference = project_path(args.moflow_metrics)
    files = [reference] if reference.is_file() else sorted(reference.glob("*/metrics_test.json"))
    if files:
        with files[0].open(encoding="utf-8") as handle:
            stored = json.load(handle)
        test = report["splits"]["test"]
        report["moflow_test_cohort_check"] = {
            "file": str(files[0]),
            "moflow_num_target_slots": stored.get("num_trajs"),
            "moflow_num_target_scenes": stored.get("num_target_scenes"),
            "moflow_num_context_slots": stored.get("num_context_slots"),
            "ours_num_target_slots": test["num_target_slots"],
            "ours_num_target_scenes": test["num_target_scenes"],
            "ours_num_context_slots": test["num_context_slots"],
            "identical": (
                stored.get("num_trajs") == test["num_target_slots"]
                and stored.get("num_target_scenes") == test["num_target_scenes"]
                and stored.get("num_context_slots") == test["num_context_slots"]
            ),
        }
    output = project_path(settings["output_root"]) / "data_check.json"
    write_json(output, report)
    for split, info in report["splits"].items():
        print(
            f"{split:5s}: {info['num_scenes']:5d} Szenen, {info['num_target_slots']:6d} Zielpersonen "
            f"in {info['num_target_scenes']} Szenen, {info['num_context_slots']} Kontextslots, "
            f"max {info['max_agents']} Personen, Aufnahmen {info['recordings']}"
        )
    print("Aufnahmen disjunkt:", report["recordings_disjoint"])
    if "moflow_test_cohort_check" in report:
        print("Kohorte identisch mit MoFlow-Testmetriken:", report["moflow_test_cohort_check"]["identical"])
    print(f"Geschrieben: {output}")


if __name__ == "__main__":
    main()
