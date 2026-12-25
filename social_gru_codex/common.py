"""Isolated settings, checkpoint format and experiment provenance."""
from __future__ import annotations

import copy
import hashlib
from dataclasses import fields
from pathlib import Path
from typing import Any

import torch
import yaml

from simple_social_step.common import (
    now_iso as now_iso, project_path, resolve_device as resolve_device,
    set_seed as set_seed, write_json as write_json,
)
from simple_social_step import ROOT
from .model import SocialGRUCodex, SocialGRUCodexConfig

FORMAT = "social_gru_codex/v1"
DEFAULT_CONFIG = ROOT / "social_gru_codex" / "config.yaml"


def load_settings(config_path=None, profile=None, variant="codex") -> dict[str, Any]:
    path = project_path(config_path) if config_path else DEFAULT_CONFIG
    settings = copy.deepcopy(yaml.safe_load(path.read_text(encoding="utf-8")))
    profiles = settings.pop("profiles", {})
    variants = settings.pop("variants", {})
    if profile:
        if profile not in profiles:
            raise ValueError(f"Unknown profile {profile!r}; available: {sorted(profiles)}")
        settings["training"].update(profiles[profile])
    if variant not in variants:
        raise ValueError(f"Unknown variant {variant!r}; available: {sorted(variants)}")
    settings["model"].update(variants[variant])
    unknown = set(settings["model"]) - {item.name for item in fields(SocialGRUCodexConfig)}
    if unknown:
        raise ValueError(f"Unknown model options: {sorted(unknown)}")
    settings.update(profile=profile or "custom", variant=variant, config_path=str(path))
    return settings


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_hashes() -> dict[str, str]:
    # Shared runtime code is versioned too, since it is deliberately imported
    # rather than copied or modified by this experiment.
    files = list((ROOT / "social_gru_codex").glob("*.py"))
    files += [ROOT / "simple_social_step" / name for name in (
        "__init__.py", "model.py", "data.py", "metrics.py", "common.py", "train.py", "evaluate.py",
    )]
    files += [ROOT / "moflow_official" / name for name in (
        "data/dataloader_juelich.py", "trainer/denoising_model_trainers.py",
    )]
    return {str(path.relative_to(ROOT)): file_sha256(path) for path in sorted(files) if path.is_file()}


def save_checkpoint(path, model, **payload) -> None:
    path = Path(path)
    state = {
        **payload,
        "format": FORMAT,
        "model_id": "social_gru_codex_v1",
        "model": model.state_dict(),
        "model_config": model.config.to_dict(),
        "normalization": model.normalization,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def load_checkpoint(path, device="cpu") -> tuple[SocialGRUCodex, dict[str, Any]]:
    payload = torch.load(project_path(path), map_location=device, weights_only=False)
    if payload.get("format") != FORMAT:
        raise ValueError(f"Expected a {FORMAT} checkpoint: {path}")
    model = SocialGRUCodex(SocialGRUCodexConfig(**payload["model_config"]), payload["normalization"])
    model = model.to(device)
    model.load_state_dict(payload["model"], strict=True)
    return model.eval(), payload


def fresh_directory(path: Path) -> Path:
    """Fail even for an empty existing directory; never reuse output silently."""
    path.mkdir(parents=True, exist_ok=False)
    return path
