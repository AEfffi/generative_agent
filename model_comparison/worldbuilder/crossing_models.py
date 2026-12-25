"""Crossing-90 model runs and the training statistics used in the world builder."""
from __future__ import annotations

import hashlib
import copy
import json
import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from simple_social_step import ROOT
from simple_social_step.data import DataSettings, loader_config, train_normalization
from spdiff_baseline.common import load_checkpoint
from spdiff_baseline.compare import load_gru_checkpoint, load_moflow_runtime, validate_moflow_config
from spdiff_baseline.evaluate import compare_normalization

from .findings import RealBaseline
from .reference import EncounterReference
from .scene import WorldContext
from .suite import LoadedModel, ModelSuite, checkpoint_warnings


def _checkpoint(entry):
    """An exported analysis may contain a second, byte-identical copy of the model."""
    for name in entry["files"]:
        path = ROOT / name
        if path.is_file():
            if hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]:
                return path
            logging.getLogger(__name__).warning("Abweichender Crossing-Checkpoint: %s", path)
    return None


class CrossingSuite(ModelSuite):
    def __init__(self, device, *, num_samples=20, spdiff_sampler=None, spdiff_steps=None):
        folder = Path(__file__).parent
        profile = json.loads((folder / "crossing_profile.json").read_text(encoding="utf-8"))
        self.context = WorldContext(**profile["context"])
        self.settings = DataSettings(directory="data/interim/moflow_cross90", subset=self.context.subset,
                                     dt=self.context.dt, past_frames=self.context.past_frames,
                                     future_frames=self.context.future_frames)
        # GRU and SPDiff receive metre coordinates and use their own checkpoint normalization.
        self.cfgs = {"base": loader_config(self.settings)}
        self.normalization = profile["normalization"]
        self.train_sha256 = profile["train_sha256"]
        self.device, self.num_samples = device, num_samples
        self.spdiff_sampler, self.spdiff_steps = spdiff_sampler, spdiff_steps
        self.baseline = RealBaseline(**profile["baseline"])
        with np.load(folder / "crossing_reference.npz", allow_pickle=False) as reference:
            self.reference = EncounterReference(profile["reference_label"], **reference)
        self.models = {}
        for key, entry in profile["models"].items():
            path = _checkpoint(entry)
            if path is None:
                continue
            if key == "moflow_teacher" or entry.get("kind") == "teacher":
                self._load_teacher(key, entry, path)
                continue
            if key == "spdiff":
                handle, payload = load_checkpoint(path, device)
            else:
                handle, payload, _ = load_gru_checkpoint(path, device)
            data = DataSettings.from_dict(payload["settings"]["data"])
            if (payload["format"] != entry["format"] or payload["data_hashes"]["train"] != profile["train_sha256"]
                    or payload["update"] <= 0 or data.subset != self.settings.subset
                    or (data.dt, data.past_frames, data.future_frames) !=
                    (self.settings.dt, self.settings.past_frames, self.settings.future_frames)):
                raise ValueError(f"Crossing-Datenvertrag des Checkpoints passt nicht: {path}")
            compare_normalization(payload["normalization"], self.normalization, entry["label"])
            update, planned = payload["update"], payload["planned_updates"]
            completed = entry["training_updates_done"] == planned
            summary = (f"Training abgeschlossen ({planned} Updates). Bester Checkpoint bei Update {update}."
                       if completed else None)
            self.models[key] = LoadedModel(
                key, entry["label"], num_samples if key == "spdiff" else 1, key != "spdiff",
                info={"checkpoint": str(path.relative_to(ROOT)), "update": update, "geplant": planned,
                      "training_summary": summary},
                warnings=[] if completed else checkpoint_warnings(path, payload), handle=handle, payload=payload,
            )

    def _load_teacher(self, key, entry, path):
        # Each teacher names the training snapshot whose min/max values it learned with
        # (the FM pilot: its own 14 scenes; the variants of 08.11.: the full split).
        settings = replace(self.settings, directory=str(ROOT / entry["data_directory"]))
        snapshot = settings.path / "original" / settings.subset / f"{settings.subset}_train.pkl"
        if not snapshot.is_file() or hashlib.sha256(snapshot.read_bytes()).hexdigest() != entry["train_snapshot_sha256"]:
            logging.getLogger(__name__).warning("Trainingsdaten des Crossing-Teachers fehlen oder weichen ab: %s", snapshot)
            return
        runtime = load_moflow_runtime(path, "teacher", settings, self.device)
        validate_moflow_config(runtime.cfg, settings, entry["samples"])
        if entry["train_snapshot_sha256"] == self.train_sha256:
            # Full split: the teacher must see the same input scaling as GRU and SPDiff.
            compare_normalization(train_normalization(runtime.cfg), self.normalization, entry["label"])
        cfg = copy.deepcopy(runtime.cfg)
        for name in ("fut_traj_min", "fut_traj_max"):
            cfg[name] = torch.as_tensor(cfg[name]).cpu().tolist()
        self.cfgs[key] = cfg
        self.models[key] = LoadedModel(
            key, entry["label"], entry["samples"], deterministic=False, kind="teacher", handle=runtime,
            info={"checkpoint": str(path.relative_to(ROOT)), "art": "teacher",
                  "training_summary": entry["training_summary"]},
        )
