"""bi2009 im Eingabeformat des Autorencodes, wahlweise ganze Szene oder jede Person einzeln.

Vorhergesagt werden wie im Original nur Personen, deren 12 Zukunftsschritte alle bekannt sind. In der Vergangenheit
müssen die letzten beiden Punkte da sein, frühere dürfen fehlen (dafür der Jülich-Encoder). Das ist genau die Gruppe,
an der alle Modelle der Arbeit gemessen werden (Messung A). Merkmale, Drehung und Normierung sind die von
``ETHDataset`` in ``original/data/dataloader_eth_ucy.py``; ``check.py`` vergleicht beide.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch

from .network import use_original

use_original()

from data.dataloader_eth_ucy import rotate_traj  # noqa: E402
from utils.normalization import normalize_min_max  # noqa: E402

VIEWS = ("scene", "solo")
SAMPLE_KEYS = ("y_t", "y_pred_data")


def predicted_rows(past_valid: np.ndarray, future_valid: np.ndarray) -> np.ndarray:
    """Zeilen der vorherzusagenden Personen: ganze Zukunft und die letzten beiden Punkte bekannt."""
    return np.flatnonzero(future_valid.all(1) & past_valid[:, -2:].all(1))


def read_scenes(path) -> list[dict]:
    """Szenen mit mindestens einer vorherzusagenden Person; ``index`` ist die Stelle in der Datei."""
    with open(path, "rb") as handle:
        raw = pickle.load(handle)["scenes"]
    scenes = []
    for index, scene in enumerate(raw):
        past_valid = np.asarray(scene["past_valid_mask"], dtype=bool)
        future_valid = np.asarray(scene["future_valid_mask"], dtype=bool)
        if not np.asarray(scene["context_mask"], dtype=bool).all():
            raise ValueError(f"Szene {index}: Zeilen ohne Person")
        if (np.diff(past_valid.astype(int), axis=1) < 0).any():
            raise ValueError(f"Szene {index}: Lücke in der Vergangenheit")
        rows = predicted_rows(past_valid, future_valid)
        if len(rows) == 0:
            continue
        past = np.where(past_valid[..., None], np.asarray(scene["obs_traj"], dtype=np.float32), 0.0)
        scenes.append({
            "index": index, "recording": str(scene["recording_name"]), "start_frame": int(scene["start_frame"]),
            "ids": np.asarray(scene["agent_ids"]), "rows": rows, "past": torch.from_numpy(past.astype(np.float32)),
            "past_valid": torch.from_numpy(past_valid),
            "future": torch.from_numpy(np.asarray(scene["fut_traj"], dtype=np.float32)[rows]),
        })
    return scenes


def features(past_abs, past_valid, future_abs, rotate: bool, rotate_time_frame: int):
    """Wie ``ETHDataset.__init__``: ``[B,A,8,2]`` und ``[B,A,12,2]`` -> Merkmale ``[B,A,8,6]`` (Ort, Ort zum letzten
    Punkt, Schritt), Zukunft zum letzten Punkt, ihre Schritte. Fehlende Schritte stehen auf 0; der Encoder ersetzt sie."""
    anchor = past_abs[:, :, -1:]
    past_rel = (past_abs - anchor).contiguous()
    future = (future_abs - anchor).contiguous()
    if rotate:
        past_rel, future, past_abs = rotate_traj(past_rel, future, past_abs, past_abs.shape[1], rotate_time_frame)
    past_vel = torch.cat((past_rel[:, :, 1:] - past_rel[:, :, :-1], torch.zeros_like(past_rel[:, :, -1:])), dim=2)
    future_vel = torch.cat((future[:, :, 1:] - future[:, :, :-1], torch.zeros_like(future[:, :, -1:])), dim=2)
    past = torch.cat((past_abs, past_rel, past_vel), dim=-1).masked_fill(~past_valid[..., None], 0)
    return past, future, future_vel


class JuelichDataset:
    """Ein Eintrag ist eine Szene (``scene``) oder eine Person (``solo``)."""

    def __init__(self, cfg, path, training: bool, view: str, rotate_time_frame: int = 0, samples=None, max_scenes=None):
        if view not in VIEWS:
            raise ValueError(f"Sicht {view}: erlaubt sind {VIEWS}")
        if view == "scene" and cfg.rotate:
            raise ValueError("Ganze Szenen nicht drehen: Die Lage der Personen zueinander ginge verloren")
        self.cfg, self.view, self.path = cfg, view, Path(path)
        scenes = read_scenes(path)[:max_scenes]
        self.scenes = scenes
        self.items = []
        if view == "scene":
            for scene in scenes:
                rows = torch.from_numpy(scene["rows"])
                valid = scene["past_valid"]
                everyone, _, _ = features(scene["past"][None], valid[None], scene["past"][None, :, -1:], False, 0)
                _, future, velocity = features(scene["past"][None, rows], valid[None, rows], scene["future"][None],
                                               False, 0)
                self.items.append({"context": everyone[0], "context_valid": valid, "rows": rows,
                                   "past": everyone[0][rows], "future": future[0], "velocity": velocity[0]})
        else:
            past = torch.cat([scene["past"][scene["rows"]] for scene in scenes])[:, None]
            valid = torch.cat([scene["past_valid"][scene["rows"]] for scene in scenes])[:, None]
            future = torch.cat([scene["future"] for scene in scenes])[:, None]
            past, future, velocity = features(past, valid, future, bool(cfg.rotate), rotate_time_frame)
            rows = torch.zeros(1, dtype=torch.long)
            self.items = [{"context": past[i], "context_valid": valid[i], "rows": rows, "past": past[i],
                           "future": future[i], "velocity": velocity[i]} for i in range(len(past))]
        if training:
            futures = torch.cat([item["future"].reshape(-1) for item in self.items])
            pasts = torch.cat([item["context"][item["context_valid"]].reshape(-1) for item in self.items])
            cfg.fut_traj_max, cfg.fut_traj_min = futures.max(), futures.min()
            cfg.past_traj_max, cfg.past_traj_min = pasts.max(), pasts.min()
        self.samples = None if samples is None else self._match(samples)

    def _match(self, samples: list[dict]) -> list[dict]:
        """Gezogene Zukünfte des Teachers den Einträgen zuordnen; die mitgespeicherte Zukunft muss genau passen."""
        if len(samples) != len(self.items):
            raise ValueError(f"{len(samples)} gezogene Einträge für {len(self.items)} im Datensatz")
        for i, (sample, item) in enumerate(zip(samples, self.items)):
            if not torch.equal(sample["future"], item["future"]):
                raise ValueError(f"Eintrag {i}: gezogene Zukünfte gehören zu anderen Daten")
        return samples

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        item, cfg = self.items[i], self.cfg
        out = {
            "indexes": torch.tensor([i], dtype=torch.int32),
            "past_traj": normalize_min_max(item["past"], cfg.past_traj_min, cfg.past_traj_max, -1, 1),
            "fut_traj": normalize_min_max(item["future"], cfg.fut_traj_min, cfg.fut_traj_max, -1, 1),
            "past_traj_original_scale": item["past"], "fut_traj_original_scale": item["future"],
            "fut_traj_vel": item["velocity"],
            "context": item["context"], "context_valid": item["context_valid"], "rows": item["rows"],
        }
        if self.samples is not None:
            out.update({key: self.samples[i][key] for key in SAMPLE_KEYS})
        return out


def collate(batch: list[dict]) -> dict:
    data = {key: torch.stack([item[key] for item in batch]) for key in batch[0]}
    data["batch_size"] = torch.tensor(len(batch))
    return data


def read_samples(folder) -> list[dict]:
    """Die vom Teacher gezogenen Zukünfte (eine Datei je Batch, geschrieben von ``Trainer.save_latent_states``) in der
    Reihenfolge des Datensatzes. ``y_t`` ist wie bei den Autoren der letzte Zustand."""
    files = {}
    for path in Path(folder).glob("denoising_samples_train_batch_*.pkl"):
        files[int(path.name.split("_batch_")[1].split("_")[0])] = path
    if not files or sorted(files) != list(range(len(files))):
        raise FileNotFoundError(f"{folder}: gezogene Zukünfte fehlen oder sind lückenhaft ({len(files)} Dateien)")
    samples = []
    for number in range(len(files)):
        with open(files[number], "rb") as handle:
            data = pickle.load(handle)
        for i in range(len(data["y_t"])):
            samples.append({"future": torch.from_numpy(data["fut_traj_original_scale"][i]),
                            "y_t": torch.from_numpy(data["y_t"][i, -1].copy()),
                            "y_pred_data": torch.from_numpy(data["y_pred_data"][i])})
    return samples
