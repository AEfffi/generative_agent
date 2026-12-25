"""Gemeinsame Hilfen: Einstellungen, Geraet, Seeds, Checkpoints, Manifest."""

from __future__ import annotations

import copy
import hashlib
import json
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from . import ROOT
from .model import SocialGRU, SocialGRUConfig

DEFAULT_CONFIG = ROOT / "simple_social_step" / "config.yaml"


def project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def file_sha256(path: str | Path) -> str:
    """SHA-256 einer Datei, blockweise gelesen."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_settings(
    config_path: str | Path | None = None,
    profile: str | None = None,
) -> dict[str, Any]:
    """YAML laden und das gewaehlte Profil in ``training`` einmischen."""
    path = project_path(config_path) if config_path else DEFAULT_CONFIG
    with path.open(encoding="utf-8") as handle:
        settings = yaml.safe_load(handle)
    settings = copy.deepcopy(settings)
    profiles = settings.pop("profiles", {}) or {}
    if profile:
        if profile not in profiles:
            raise ValueError(f"Profil {profile!r} fehlt in {path} (vorhanden: {sorted(profiles)})")
        settings["training"].update(profiles[profile])
    settings["profile"] = profile or "custom"
    settings["config_path"] = str(path)
    return settings


def resolve_device(name: str = "auto") -> torch.device:
    name = str(name).lower()
    if name == "auto":
        # MPS ist fuer die vielen kleinen GRU-Schritte gemessen langsamer als
        # die CPU (1,9 s gegen 0,5 s pro Update) und wird daher nur explizit
        # gewaehlt.
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA angefordert, aber nicht verfuegbar")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS angefordert, aber nicht verfuegbar")
    return torch.device(name)


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def git_commit() -> str:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--", "simple_social_step"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
        return commit + ("+lokale_aenderungen_simple_social_step" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unbekannt"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=_json_default)
        handle.write("\n")


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"nicht serialisierbar: {type(value)}")


def save_checkpoint(path: str | Path, model: SocialGRU, **payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "model": model.state_dict(),
        "model_config": model.config.to_dict(),
        "normalization": model.normalization,
        "format": "simple_social_step/v1",
    }
    state.update(payload)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def load_checkpoint(
    path: str | Path, device: torch.device | str = "cpu"
) -> tuple[SocialGRU, dict[str, Any]]:
    payload = torch.load(project_path(path), map_location=device, weights_only=False)
    if payload.get("format") != "simple_social_step/v1":
        raise ValueError(f"Kein Social-GRU-Checkpoint: {path}")
    config = SocialGRUConfig(**payload["model_config"])
    model = SocialGRU(config, payload["normalization"]).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    return model, payload
