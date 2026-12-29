"""Was Vorhersage (Autorencode) und Messung (Messcode der Arbeit) gemeinsam brauchen; lädt keinen der beiden.

Die Schrittwahl ist die von Ego-MoFlow ohne Vorausschau: ein fester Rauschvektor für alle Personen und Schritte, gegangen
wird der zentralste der 20 Vorschläge oder, bei 20 Welten, ein zufälliger unter den 15 zentralsten. Die drei Formeln
stehen hier noch einmal, weil ``ego_moflow`` und der Autorencode nicht in einen Prozess passen; der Test vergleicht sie.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
RUNS = "outputs/moflow_baseline/bi2009_20261226"
LOCK_FILE = "TEST_GESPERRT.json"
STEPS, CANDIDATES, WORLDS, CENTRAL = 12, 20, 20, 15
MODEL_SEED = 42  # Startwert je Szene: 42 + Stelle in der Datei, wie bei allen Modellen
NOISE_SEED = 0  # fester Rauschvektor des Students, wie bei Ego-MoFlow
# Zeile: (Name, Sicht, Netz, Zahl der Zukünfte)
LINES = {
    "original_teacher": ("MoFlow-Original, Teacher", "scene", "teacher", CANDIDATES),
    "original_student": ("MoFlow-Original, Student", "scene", "student", CANDIDATES),
    "solo_welten": ("Solo-MoFlow (20 Welten)", "solo", "student", WORLDS),
    "solo_welt": ("Solo-MoFlow (eine Welt)", "solo", "student", 1),
    "solo_teacher_offen": ("Solo-MoFlow, Teacher im Open-Loop", "solo", "teacher", CANDIDATES),
    "solo_student_offen": ("Solo-MoFlow, Student im Open-Loop", "solo", "student", CANDIDATES),
}


def fixed_noise(dim: int = 128) -> torch.Tensor:
    return torch.randn((dim,), generator=torch.Generator().manual_seed(NOISE_SEED))


def rank_order(points: torch.Tensor) -> torch.Tensor:
    """Vorschläge ``[P,K,2]`` nach der Summe ihrer Abstände zu den anderen ordnen, der zentralste (Medoid) zuerst."""
    return torch.argsort((points[:, :, None] - points[:, None]).norm(dim=-1).sum(-1), dim=-1, stable=True)


def world_seed(scene_index: int, world: int) -> int:
    return (MODEL_SEED + int(scene_index)) * 100 + int(world)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve(path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def shown(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def run_dir(runs: Path, view: str) -> Path:
    return runs / f"{view}_seed{MODEL_SEED}"


def best(runs: Path, view: str, phase: str) -> Path:
    """Der Stand mit dem kleinsten minADE auf den Validierungsdaten; der Lauf muss fertig sein."""
    folder = run_dir(runs, view) / phase
    found = {name: sorted(folder.glob(f"*/models/checkpoint_{name}.pt")) for name in ("best", "last")}
    if len(found["best"]) != 1 or len(found["last"]) > 1:  # veröffentlicht ist nur checkpoint_best.pt
        raise SystemExit(f"{folder}: kein fertiger Lauf mit genau einem checkpoint_best.pt")
    return found["best"][0]


def protocol(runs: Path, view: str) -> dict:
    return json.loads((run_dir(runs, view) / "protokoll.json").read_text(encoding="utf-8"))
