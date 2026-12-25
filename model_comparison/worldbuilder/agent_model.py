"""Die Agenten-Policy (``agent_based_pedestrians``) als Modell im Weltbaukasten.

Die Policy rechnet für jede Person ihren nächsten Schritt aus der eigenen Bahn, den anderen Personen
und den beiden Gangwänden; zwölf Schritte nacheinander ergeben die Vorhersage (``rollout``). Sie ist
deterministisch und liefert eine Zukunft je Aufruf, wie die Social-GRU.

Eingabe: dieselben Tensoren wie bei der Social-GRU (``simple_social_step.data.collate_scenes``, absolute
Meter, ohne Drehung). ``agent_based_pedestrians.scenes.collate`` folgt diesem Bündeln Zeile für Zeile.

Wände: Anders als MoFlow, SPDiff und Social-GRU bekommt die Policy die Gangwände als Eingabe. Im Training
standen sie je Aufnahme bei y = 0 und y = Gangbreite, in x über den Bereich, in dem echte Bahnen die Wand
nie überschreiten (``moflow_objectives.walls.measure_wall_bands``, nur Trainingssplit). Der Weltbaukasten
nimmt die Gangbreite seiner Karte (bi2009: 3,6 m) und den dazu im Trainingssplit gemessenen Wandbereich.
Vor dem Laden wird geprüft, dass der Weltbaukasten dieselben Trainingsdaten sieht wie der Lauf (Skalen
im Checkpoint; Szenenzahl und Wandbereich in ``manifest.json``), siehe ``check_training_data``.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch

LABEL = "Agenten-Policy"
_BAND_TOLERANCE_M = 1e-6  # Rechengenauigkeit; der Wandbereich muss derselbe sein wie im Training


def agent_key(name: str | None = None) -> str:
    """``None`` -> ``agent``; ``"rel"`` -> ``agent_rel`` (Name nur aus Buchstaben, Ziffern und _)."""
    if name is None:
        return "agent"
    if not name or not name.isascii() or not name.replace("_", "").isalnum():
        raise ValueError(f"Name einer weiteren Agenten-Policy nur aus Buchstaben, Ziffern und _: {name!r}")
    return f"agent_{name.lower()}"


def corridor_band(train_scenes, walls: tuple[float, float, float, float] | None):
    """Wandbereich des Trainings zur Gangbreite der Karte, oder ``None`` (Karte ohne Gangwände)."""
    from moflow_objectives.walls import measure_wall_bands

    if walls is None:
        return None
    width = round(float(walls[3]) - float(walls[2]), 1)
    band = measure_wall_bands(train_scenes).get(f"{width:.1f}")
    if band is None:
        raise ValueError(f"{LABEL}: Für die Gangbreite {width} m gibt es im Trainingssplit keinen Wandbereich")
    return band


def corridor_walls(band, y_min: float, device: torch.device):
    """Zwei endliche Wandsegmente wie ``agent_based_pedestrians.scenes.walls_for``, Batch 1."""
    from agent_based_pedestrians.geometry import Walls

    if band is None:  # ungültige Wände ergeben null Merkmale
        segments = torch.zeros(1, 2, 2, 2)
        segments[:, :, 1, 0] = 1.0
        valid = torch.zeros(1, 2, dtype=torch.bool)
    else:
        low, high = float(y_min), float(y_min) + float(band.width_m)
        segments = torch.tensor([[[[band.x_min, low], [band.x_max, low]],
                                  [[band.x_min, high], [band.x_max, high]]]], dtype=torch.float32)
        valid = torch.ones(1, 2, dtype=torch.bool)
    normals = torch.tensor([[[0.0, 1.0], [0.0, -1.0]]])
    return Walls(segments, normals, valid).to(device)


def _training_manifest(path: Path) -> dict[str, Any] | None:
    """``manifest.json`` des Laufordners (``<lauf>/checkpoints/best.pt`` -> ``<lauf>/manifest.json``)."""
    for folder in (path.parent, path.parent.parent):
        candidate = folder / "manifest.json"
        if candidate.is_file():
            try:
                return json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
    return None


def _epochs_done(path: Path) -> int | None:
    """Abgeschlossene Epochen laut ``<lauf>/metrics.jsonl`` (eine Zeile je Epoche), sonst ``None``."""
    for folder in (path.parent, path.parent.parent):
        metrics = folder / "metrics.jsonl"
        if metrics.is_file():
            try:
                rows = [json.loads(line) for line in metrics.read_text(encoding="utf-8").splitlines() if line.strip()]
                return max(int(row["epoch"]) for row in rows) + 1 if rows else 0
            except (OSError, ValueError, KeyError, TypeError):
                return None
    return None


def data_fingerprint(train, dt: float) -> dict[str, float]:
    """Inhalt des Trainingssplits, wie ihn der Lauf festhält: Szenenzahl und die daraus gemessenen Skalen."""
    from agent_based_pedestrians.scenes import measure_scales

    position, velocity = measure_scales(train, dt)
    return {"scenes": len(train.scenes), "position_scale_m": position, "velocity_scale_mps": velocity}


def check_training_data(config, manifest: dict[str, Any] | None, band, data_file: Path,
                        fingerprint: dict[str, float]) -> tuple[list[str], str]:
    """Sieht der Weltbaukasten dieselben Trainingsdaten und Wände wie der Lauf? ``(Hinweise, Befund)``.

    Verglichen wird der Inhalt, nicht nur die Datei: Die Kopie auf dem Cluster hat andere Bytes
    (andere Prüfsumme), aber in allen Läufen dieselbe Szenenzahl, dieselben Skalen und dieselben
    Wandbereiche wie die lokale. Weicht der Inhalt ab, wird die Policy nicht geladen.
    """
    from agent_based_pedestrians.scenes import file_sha256

    for name in ("position_scale_m", "velocity_scale_mps"):  # im Checkpoint, aus dem Trainingssplit gemessen
        if not math.isclose(float(getattr(config, name)), float(fingerprint[name]), rel_tol=1e-9):
            raise ValueError(f"{LABEL}: Trainingsdaten weichen ab ({name}: {getattr(config, name)} im Lauf, "
                             f"{fingerprint[name]} hier)")
    if manifest is None:
        return (["keine manifest.json neben dem Checkpoint: Wandbereich nicht gegen das Training geprüft"],
                "Skalen wie im Training")
    notes = []
    trained = (manifest.get("geometry") or {}).get("bands") or {}
    if band is not None:
        saved = trained.get(f"{band.width_m:.1f}")
        if saved is None:
            notes.append("manifest.json nennt keinen Wandbereich für diese Gangbreite")
        elif any(abs(float(saved[name]) - float(getattr(band, name))) > _BAND_TOLERANCE_M
                 for name in ("x_min", "x_max", "width_m")):
            raise ValueError(f"{LABEL}: Wandbereich weicht vom Training ab ({saved} gegen {band.to_dict()})")
    count = (manifest.get("scenes") or {}).get("train")
    if count is not None and int(count) != int(fingerprint["scenes"]):
        raise ValueError(f"{LABEL}: Trainingsdaten weichen ab ({count} Szenen im Lauf, {fingerprint['scenes']} hier)")
    digest = (manifest.get("data_sha256") or {}).get("train")
    if digest is not None and data_file.is_file() and file_sha256(data_file) == digest:
        return notes, "dieselbe Trainingsdatei wie im Lauf"
    return notes, "gleicher Inhalt wie im Lauf (Szenenzahl, Skalen, Wandbereich), andere Datei-Prüfsumme"


def describe_training(payload: dict[str, Any]) -> tuple[str, list[str]]:
    """Kurzbeschreibung des Laufs und Warnungen (Versuchs- und Kontrollvarianten)."""
    train, model = payload.get("train_config", {}), payload.get("model_config", {})
    anchors = {"first": "nur nächster Schritt", "all": "alle Anker"}.get(train.get("anchors"), train.get("anchors"))
    mode = "gemeinsamer Rollout" if train.get("mode") == "joint_rollout" else f"Einzelschritt, {anchors}"
    parts = [mode]
    if model.get("neighbor_track"):
        parts.append("acht Punkte je Nachbar")
    elif model.get("neighbor_history"):
        parts.append("Zusammenfassung der Nachbarbahn")
    if model.get("fill_history"):
        parts.append("Vergangenheit aufgefüllt")
    if model.get("own_position") == "relative":
        parts.append("eigene Bahn relativ")
    parts.append(f"Kernweite {_de(model.get('bandwidth_m', 1.5))} m")
    warnings = []
    if train.get("exit_speed_mps") is not None:
        warnings.append(f"Versuch mit Austrittsziel {_de(train['exit_speed_mps'])} m/s")
    if not model.get("use_walls", True):
        warnings.append("Kontrolle ohne Wände")
    if not model.get("use_social", True):
        warnings.append("Kontrolle ohne Nachbarn")
    epoch, epochs = payload.get("epoch"), train.get("epochs")
    if epoch is not None and epochs:
        parts.append(f"Stand Epoche {int(epoch) + 1} von {int(epochs)}")
    best = payload.get("best_JADE_m")
    if best is not None and math.isfinite(float(best)):
        parts.append(f"bester JADE auf val {_de(best, '.3f')} m")
    return ", ".join(parts), warnings


def _de(value, spec: str = "g") -> str:
    """Zahl mit deutschem Dezimalkomma, wie die übrigen Texte der Oberfläche."""
    return format(float(value), spec).replace(".", ",")


def load_agent(path: Path, settings, band, fingerprint: dict[str, float], device: torch.device):
    """Policy laden und gegen den Datenvertrag des Weltbaukastens prüfen; ``(Modell, Payload, Info, Warnungen)``."""
    from agent_based_pedestrians.run_train import load_policy

    model, payload = load_policy(path, device)
    config, train = model.config, payload.get("train_config", {})
    for name, expected in (("past_frames", settings.past_frames), ("dt", settings.dt)):
        if abs(float(getattr(config, name)) - float(expected)) > 1e-9:
            raise ValueError(f"{LABEL}: Datenvertrag weicht ab ({name}: {getattr(config, name)} statt {expected})")
    if train.get("subset", settings.subset) != settings.subset:
        raise ValueError(f"{LABEL}: auf {train.get('subset')} trainiert, Weltbaukasten zeigt {settings.subset}")
    data_file = Path(settings.path) / "original" / settings.subset / f"{settings.subset}_train.pkl"
    notes, data_status = check_training_data(config, _training_manifest(path), band, data_file, fingerprint)
    summary, warnings = describe_training(payload)
    done, planned = _epochs_done(path), train.get("epochs")
    if done is not None and planned and done < int(planned):
        warnings.append(f"Lauf noch nicht fertig: {done} von {int(planned)} Epochen")
    walls = (f"Gangwände als Eingabe (x {_de(band.x_min)} bis {_de(band.x_max)} m, wie im Training)"
             if band is not None else "ohne Wände (Karte ohne Gangwände)")
    info = {"checkpoint": str(path), "art": "agent", "training_summary": f"{summary}; {walls}",
            "daten": data_status, "parameter": sum(p.numel() for p in model.parameters())}
    return model, payload, info, warnings + notes


@torch.no_grad()
def predict_agent(model, walls, inputs, horizon: int) -> torch.Tensor:
    """Vorhersage ``[B,1,A,H,2]`` aus den Eingaben der Social-GRU (``SceneInputs``)."""
    from agent_based_pedestrians.data import Observation
    from agent_based_pedestrians.rollout import rollout

    obs = Observation(inputs.past_position.float(), inputs.past_valid.bool(), inputs.agent_mask.bool(), walls)
    return rollout(model, obs, horizon).positions[:, None]
