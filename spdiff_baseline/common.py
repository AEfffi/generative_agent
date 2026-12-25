"""Settings, isolated checkpoints and provenance for the SPDiff adaptation."""
from __future__ import annotations

import copy
import hashlib
from dataclasses import fields
from pathlib import Path
from typing import Any

import torch
import yaml

from simple_social_step import ROOT
from simple_social_step.common import (
    now_iso as now_iso, project_path as project_path,
    resolve_device as resolve_device, set_seed as set_seed, write_json as write_json,
)
from .model import SPDiff, SPDiffConfig

FORMAT = "spdiff_baseline/v1"
MODEL_ID = "spdiff_causal_juelich_v1"
DEFAULT_CONFIG = ROOT / "spdiff_baseline" / "config.yaml"


def load_settings(config_path=None, profile=None) -> dict[str, Any]:
    path = project_path(config_path) if config_path else DEFAULT_CONFIG
    settings = copy.deepcopy(yaml.safe_load(path.read_text(encoding="utf-8")))
    profiles = settings.pop("profiles", {}) or {}
    if profile:
        if profile not in profiles:
            raise ValueError(f"Unknown profile {profile!r}; available: {sorted(profiles)}")
        overrides = copy.deepcopy(profiles[profile])
        # Profiles may override training/model/evaluation sections explicitly.
        if any(key in overrides for key in ("training", "model", "evaluation")):
            for section, values in overrides.items():
                if section not in ("training", "model", "evaluation"):
                    raise ValueError(f"Unsupported profile section: {section}")
                settings[section].update(values)
        else:
            settings["training"].update(overrides)
    unknown = set(settings["model"]) - {item.name for item in fields(SPDiffConfig)}
    if unknown:
        raise ValueError(f"Unknown model options: {sorted(unknown)}")
    settings.update(profile=profile or "custom", config_path=str(path))
    return settings


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_hashes() -> dict[str, str]:
    files = list((ROOT / "spdiff_baseline").glob("*.py"))
    files += [ROOT / "simple_social_step" / name for name in (
        "__init__.py", "data.py", "metrics.py", "common.py", "model.py", "train.py",
    )]
    files += [ROOT / "moflow_official" / name for name in (
        "data/dataloader_juelich.py", "trainer/denoising_model_trainers.py",
    )]
    return {str(path.relative_to(ROOT)): file_sha256(path) for path in sorted(files) if path.is_file()}


def fresh_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=False)
    return path


def save_checkpoint(path, model: SPDiff, **payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        **payload,
        "format": FORMAT, "model_id": MODEL_ID,
        "model": model.state_dict(), "model_config": model.config.to_dict(),
        "normalization": model.normalization,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def load_checkpoint(path, device="cpu") -> tuple[SPDiff, dict[str, Any]]:
    payload = torch.load(project_path(path), map_location=device, weights_only=False)
    if payload.get("format") != FORMAT or payload.get("model_id") != MODEL_ID:
        raise ValueError(f"Expected a {FORMAT} checkpoint: {path}")
    # Checkpoints written before these switches existed used the fixed relaxation
    # force and had no absolute position input; keep them loadable unchanged.
    # The later opt-in v2 fields (pair gate, lateral force, dropout, social scale
    # start, per-axis scales, position_scale_m) are absent from older checkpoints
    # and take their dataclass defaults, which are exactly the v1 behavior.
    config = {"fixed_traction": True, "use_absolute_position": False, **payload["model_config"]}
    model = SPDiff(SPDiffConfig(**config), payload["normalization"]).to(device)
    model.load_state_dict(payload["model"], strict=True)
    return model.eval(), payload
