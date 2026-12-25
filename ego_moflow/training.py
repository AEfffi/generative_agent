"""Gemeinsame Teile von Teacher- und Student-Training: Gerät, Fingerabdruck, Manifest, Checkpoints, Ankergruppen.

* Optimierer und Lernrate kommen aus dem Original (``trainer.denoising_model_trainers.build_optimizer`` /
  ``build_scheduler``: AdamW über alle Parameter, 5 % linearer Warmup ab LR_CLIP, dann Kosinus bis LR_CLIP;
  ein Schritt der Lernrate je Optimierungsschritt). Gradient bis 1,0 wie ``GRAD_NORM_CLIP``.
* Fortsetzen (Gemini W8): Checkpoints werden immer auf die CPU geladen; die Zufallszustände bleiben CPU-ByteTensoren
  (``torch.set_rng_state`` und ``torch.cuda.set_rng_state_all`` lehnen GPU-Tensoren ab).
* Ankergruppen (Gemini F5/W2): Auf CUDA wird zu Beginn jedes Jobs ein voller Vorwärts- und Rückwärtslauf auf dem
  dichtesten train-Batch (die zwei größten Szenen, 143 Personen) mit 1, 2, 3, 4, 6, 12 Gruppen gemessen; gewählt
  wird die kleinste Gruppenzahl, deren reservierte Spitze unter ``memory_limit_gib`` bleibt (0 = 75 % der Karte,
  auf einer 12-GB-Karte also 9 GiB). Die Messung läuft in
  ``torch.random.fork_rng`` und verändert weder Gewichte noch Zufallszustand. Beim Fortsetzen wird zuerst die
  gespeicherte Gruppenzahl auf der neuen Karte gemessen und behalten, wenn sie passt (gleiche Rechnung wie vorher).
  Nur wenn der Folgejob auf einer kleineren Karte landet, wird die nächstgrößere passende Gruppenzahl genommen.
  Der Gradient ist dann derselbe bis auf Rundung (Test der Ankergruppen).
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch

from agent_based_pedestrians.scenes import file_sha256, load_split, make_loader, to_observation
from moflow_objectives import MOFLOW, ROOT

GIB = 2 ** 30
GROUP_CHOICES = (1, 2, 3, 4, 6, 12)
# Dateien außerhalb von ego_moflow, deren Inhalt das Ergebnis bestimmt (auch Abgleich lokal/Server in submit.sh)
PROJECT_FILES = (
    "moflow_objectives/__init__.py",
    "agent_flow/__init__.py", "agent_flow/features.py", "agent_flow/run_train.py",
    "agent_based_pedestrians/data.py", "agent_based_pedestrians/scenes.py", "agent_based_pedestrians/rollout.py",
    "agent_based_pedestrians/geometry.py",
)
MOFLOW_FILES = (
    "models/flow_matching.py", "models/backbone_juelich.py", "models/context_encoder/juelich_encoder.py",
    "models/motion_decoder/mtr_decoder.py", "models/utils/common_layers.py", "utils/normalization.py",
    "utils/utils.py", "trainer/denoising_model_trainers.py", "data/dataloader_juelich.py",
    "cfg/juelich/cor_fm.yml", "cfg/juelich/imle.yml",
)


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def file_digests() -> dict[str, str]:
    """SHA-256 je Datei: ego_moflow (ohne Tests), die importierten Projektdateien und moflow_official (``MOFLOW``)."""
    package = Path(__file__).resolve().parent
    files = {path.relative_to(ROOT).as_posix(): path for path in sorted(package.rglob("*.py"))
             if "tests" not in path.relative_to(package).parts}
    files.update({name: ROOT / name for name in PROJECT_FILES})
    files.update({f"moflow_official/{name}": MOFLOW / name for name in MOFLOW_FILES})
    return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()}


def code_fingerprint() -> dict:
    digests = file_digests()
    combined = hashlib.sha256("".join(f"{name}\0{value}\0" for name, value in sorted(digests.items())).encode())
    return {"sha256": combined.hexdigest(), "dateien": digests, "moflow_official": str(MOFLOW)}


def manifest(kind: str, config: dict, data, device, extra: dict) -> dict:
    info = {"format": f"ego_moflow_{kind}_run/v1", "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "python": platform.python_version(), "torch": torch.__version__, "device": str(device),
            "threads": torch.get_num_threads(), "command": [sys.executable, "-m", f"ego_moflow.train_{kind}", *sys.argv[1:]],
            "config": config, "code": code_fingerprint(), **extra}
    if torch.cuda.is_available() and device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
    try:
        info["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                            check=True).stdout.strip()
        info["git_status"] = subprocess.run(["git", "status", "--short", "--", "ego_moflow", "agent_flow",
                                             "agent_based_pedestrians", "moflow_official"],
                                            cwd=ROOT, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        info["git_error"] = repr(error)
    if data is not None and hasattr(data, "settings"):
        folder = data.settings.path / "original" / data.settings.subset
        info["data_sha256"] = {split: file_sha256(folder / f"{data.settings.subset}_{split}.pkl")
                               for split in ("train", "val")}
    return info


def build_optimization(model: torch.nn.Module, cfg, steps_per_epoch: int):
    """AdamW und Lernratenplan genau wie ``Trainer.__init__`` des Originals."""
    from trainer.denoising_model_trainers import build_optimizer, build_scheduler

    optimizer = build_optimizer(model, cfg.OPTIMIZATION)
    scheduler = build_scheduler(optimizer, cfg.OPTIMIZATION, steps_per_epoch)
    return optimizer, scheduler


def steps_per_epoch(scenes: int, batch_size: int) -> int:
    return math.ceil(scenes / batch_size)


def rng_state() -> dict:
    state = {"torch_rng": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda_rng"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(payload: dict) -> None:
    torch.set_rng_state(payload["torch_rng"])
    if "cuda_rng" in payload and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(payload["cuda_rng"])


def save_payload(path: Path, payload: dict) -> None:
    """Atomar schreiben (erst ``.tmp``, dann umbenennen)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_payload(path: Path, expected_format: str | None = None) -> dict:
    """Immer auf die CPU laden (Gemini W8)."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if expected_format is not None and payload.get("format") != expected_format:
        raise ValueError(f"{path} ist kein Checkpoint im Format {expected_format}")
    return payload


def same(left, right) -> bool:
    return json.loads(json.dumps(left, default=str)) == json.loads(json.dumps(right, default=str))


def append_jsonl(path: Path, row: dict) -> None:
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def densest_batch(data, scenes: int = 2):
    """Die ``scenes`` größten train-Szenen als ein Batch (Speicherprüfung); Rückgabe obs, targets, Personen."""
    dataset = load_split(data, "train")
    persons = [len(scene["past_traj_original_scale"]) for scene in dataset.scenes]
    largest = sorted(sorted(range(len(persons)), key=lambda index: -persons[index])[:scenes])
    batch = next(iter(make_loader(dataset, len(largest), False, indices=largest)))
    obs, targets = to_observation(batch, data.bands)
    return obs, targets, [persons[index] for index in largest]


def choose_groups(run_step, device: torch.device, limit_gib: float, log=print,
                  choices=GROUP_CHOICES) -> tuple[int, list[dict]]:
    """Kleinste Gruppenzahl, deren Spitze (reserviert) auf CUDA unter ``limit_gib`` bleibt.

    ``run_step(groups)`` rechnet einen vollen Vorwärts- und Rückwärtslauf auf dem dichtesten Batch und setzt die
    Gradienten danach selbst zurück.
    """
    if limit_gib <= 0:  # 75 % der Karte: auf 12 GB 9 GiB, auf größeren Karten weniger Gruppen (schneller)
        limit_gib = 0.75 * torch.cuda.get_device_properties(device).total_memory / GIB
    results = []
    for groups in choices:
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        begin = time.perf_counter()
        try:
            with torch.random.fork_rng(devices=[device]):
                run_step(groups)
            torch.cuda.synchronize(device)
            row = {"gruppen": groups, "reserviert_gib": torch.cuda.max_memory_reserved(device) / GIB,
                   "belegt_gib": torch.cuda.max_memory_allocated(device) / GIB,
                   "sekunden": time.perf_counter() - begin}
        except torch.cuda.OutOfMemoryError:
            row = {"gruppen": groups, "reserviert_gib": math.inf, "belegt_gib": math.inf, "zu_gross": True}
        torch.cuda.empty_cache()
        results.append(row)
        log(f"  Speicher mit {groups} Ankergruppen: reserviert höchstens {row['reserviert_gib']:.2f} GiB "
            f"(Grenze {limit_gib:.1f} GiB)")
        if row["reserviert_gib"] < limit_gib:
            return groups, results
    raise RuntimeError(f"Auch mit {choices[-1]} Ankergruppen über {limit_gib} GiB")


def resume_choices(stored: int, choices=GROUP_CHOICES) -> tuple[int, ...]:
    """Reihenfolge der Messung beim Fortsetzen: zuerst die gespeicherte Gruppenzahl, dann nur größere."""
    return (int(stored),) + tuple(groups for groups in choices if groups > int(stored))


def remaining(begin: float, done: int, left: int) -> str:
    """Geschätzte Restzeit aus dem Mittel der bisherigen Epochen dieses Jobs (mit Auswertungen)."""
    if done <= 0:
        return ""
    hours = (time.perf_counter() - begin) / done * left / 3600
    return f"; Rest etwa {hours:.1f} h"


def check_finite(norm: torch.Tensor, step: int) -> None:
    if not torch.isfinite(norm):
        raise FloatingPointError(f"Gradient nicht endlich in Schritt {step}; Lauf angehalten (letzter Checkpoint bleibt)")


def main(argv=None) -> None:
    """``python -m ego_moflow.training --moflow-files``: die benötigten Dateien von moflow_official (für submit.sh)."""
    import argparse

    parser = argparse.ArgumentParser(description="Hilfen für die Server-Skripte")
    parser.add_argument("--moflow-files", action="store_true")
    parser.add_argument("--digests", action="store_true")
    args = parser.parse_args(argv)
    if args.moflow_files:
        print("\n".join(MOFLOW_FILES))
    if args.digests:
        for name, value in sorted(file_digests().items()):
            print(f"{value}  {name}")


if __name__ == "__main__":
    main()
