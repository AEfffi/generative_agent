"""Trainierte Modelle einmal laden und Weltbaukasten-Szenen vorhersagen lassen.

Der Eingabeweg ist derselbe wie für echte Szenen in ``spdiff_baseline.compare``:
Roh-Dict -> ``_validated_scenes`` -> ``_prepare_scene`` -> ``_normalize_scenes`` (mit der
Normierung des jeweiligen Modells) -> ``collate_scenes`` / ``seq_collate_juelich`` -> Modell.
Es wird nichts trainiert und kein Modellcode verändert.

Zufall: Eine Wiederholung ist ein neuer Seed (``seed + r``). MoFlow erzeugt je Aufruf K
gemeinsame Zukünfte, SPDiff K Samples; Social-GRU und konstante Geschwindigkeit sind
deterministisch. Eingangsrauschen (``noise_sigma``) stört die beobachteten Punkte aller
gehenden Personen je Wiederholung neu und ist der einzige Weg zu einer Verteilung für die GRU.
Stehende Personen bleiben ungestört: Das Rauschmaß ist an gehenden Personen gemessen, und
gestörte Standpunkte würden Modelle als Bewegung fortschreiben.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

import simple_social_step  # noqa: F401  richtet den Importpfad auf moflow_official ein
from data.dataloader_juelich import (
    JuelichDataset,
    _normalize_scenes,
    _prepare_scene,
    _validated_scenes,
    seq_collate_juelich,
)
from model_comparison.dataset_card import STANDING_SPEED_MPS, nearest_neighbour_distances, step_speeds
from simple_social_step.data import (
    DataSettings,
    _WithRecording,
    build_split,
    collate_scenes,
    loader_config,
    train_normalization,
)
from simple_social_step.model import constant_velocity
from spdiff_baseline.evaluate import compare_normalization, sampling_options

from .agent_model import agent_key, corridor_band, corridor_walls, data_fingerprint, load_agent, predict_agent
from .findings import measure_baseline
from .reference import EncounterReference
from .scene import Scene, WorldContext, raw_scene

MODEL_LABELS = {
    "moflow_student": "MoFlow Student",
    "moflow_teacher": "MoFlow Teacher",
    "spdiff": "SPDiff",
    "gru": "Social-GRU",
    "agent": "Agenten-Policy",
    "cvm": "Konstante Geschwindigkeit",
}


@dataclass
class LoadedModel:
    key: str
    label: str
    samples: int
    deterministic: bool
    info: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    handle: Any = None
    payload: dict[str, Any] | None = None
    kind: str | None = None  # MoFlow: "student" oder "teacher"
    guidance: Any = None  # Teacher: moflow_objectives.guidance.GuidanceSettings oder None


def guided_key(teacher_key: str, mode: str) -> str:
    """Schlüssel eines Teachers mit Guidance, z. B. ``moflow_teacher`` + ``ende`` -> ``moflow_teacher_g_ende``."""
    return f"{teacher_key}_g_{mode}"


def guidance_settings(mode: str, subset: str):
    """Guidance-Einstellungen aus der Kalibrierung (Grenzen aus den Daten gemessen)."""
    from moflow_objectives.guidance import GuidanceSettings

    return GuidanceSettings.from_calibration(mode, subset=subset)


def extra_teacher_key(name: str) -> str:
    """Schlüssel eines zusätzlichen Teachers, z. B. ``V3`` -> ``moflow_teacher_v3``."""
    if not name or not name.isascii() or not name.replace("_", "").isalnum():
        raise ValueError(f"Name eines zusätzlichen Teachers nur aus Buchstaben, Ziffern und _: {name!r}")
    return f"moflow_teacher_{name.lower()}"


def _relative(path: Path) -> str:
    from simple_social_step import ROOT

    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def completed_best_checkpoint_run(path: Path, payload: dict[str, Any] | None) -> dict[str, Any] | None:
    """An earlier best checkpoint can belong to a fully completed training run.

    Bind its neighbouring run receipt to the loaded payload before using it;
    an unrelated/stale receipt must not hide a partial-checkpoint warning.
    """
    if payload is None or path.name != "checkpoint_best.pt":
        return None
    try:
        manifest = json.loads(path.with_name("run_manifest.json").read_text(encoding="utf-8"))
        planned, update = int(payload["planned_updates"]), int(payload["update"])
        if (planned <= 0 or update <= 0 or int(manifest["planned_updates"]) != planned
                or int(manifest["updates_done"]) < planned or int(manifest["best_update"]) != update
                or manifest.get("stop_reason") not in {"planned training completed", "alle Epochen abgeschlossen"}):
            return None
        for key in ("settings", "source_hashes", "data_hashes"):
            if key not in payload or key not in manifest or payload[key] != manifest[key]:
                return None
        return manifest
    except (OSError, ValueError, KeyError, TypeError):
        return None


def checkpoint_training_summary(path: Path, payload: dict[str, Any] | None) -> str | None:
    manifest = completed_best_checkpoint_run(path, payload)
    if manifest is None:
        return None
    def number(value):
        return f"{int(value):,}".replace(",", ".")

    return (f"Training abgeschlossen: {number(manifest['updates_done'])}/{number(manifest['planned_updates'])} Updates. "
            f"Bester Validierungscheckpoint: Update {number(payload['update'])}.")


def checkpoint_warnings(path: Path, payload: dict[str, Any] | None) -> list[str]:
    """Hinweise auf unfertige Läufe aus Pfadnamen und gespeichertem Trainingsstand."""
    warnings = []
    text = str(path).lower()
    if "pilot" in text or "smoke" in text:
        warnings.append("Pilot- bzw. Smoke-Lauf, kein endgültiges Training")
    if payload is not None:
        update, planned = payload.get("update"), payload.get("planned_updates")
        if update is not None and int(update) == 0:
            warnings.append(f"Checkpoint bei Update 0 von {planned}: praktisch untrainiert")
        elif (update is not None and planned and int(update) < int(planned)
              and completed_best_checkpoint_run(path, payload) is None):
            warnings.append(f"Zwischenstand: Update {update} von {planned}")
    return warnings


def track_noise_sigma(scenes: list[dict[str, Any]], dt: float) -> float:
    """Rauschen je Koordinate, das gerade Spuren im Mittel so krumm macht wie echte.

    Je gehender Person mit vollständiger Vergangenheit: RMS-Abstand der P Punkte zu ihrer
    Ausgleichsgeraden (enthält Messrauschen und Schrittpendeln). Für unabhängiges Rauschen
    σ je Koordinate ist der mittlere quadrierte Abstand 2σ²(P-2)/P; daraus folgt σ aus dem Median.
    """
    chunks = []
    for scene in scenes:
        valid = scene["past_valid_mask"].all(dim=1) & scene["context_mask"]
        if not valid.any():
            continue
        position = scene["past_traj_original_scale"][valid][..., :2].double()
        frames = position.shape[1]
        time_index = torch.arange(frames, dtype=torch.float64) - (frames - 1) / 2
        center = position.mean(dim=1, keepdim=True)
        slope = (time_index[None, :, None] * (position - center)).sum(1, keepdim=True) / time_index.pow(2).sum()
        residual = position - center - slope * time_index[None, :, None]
        moving = slope[:, 0].norm(dim=-1) / dt >= STANDING_SPEED_MPS
        chunks.append(residual.pow(2).sum(-1).mean(-1).sqrt()[moving])
    rms = torch.cat(chunks)
    return float(rms.median()) / math.sqrt(2 * (frames - 2) / frames)


def measure_context(settings: DataSettings, train: JuelichDataset) -> WorldContext:
    """Tempo, Abstände, Positionsbereich und Geometrie aus dem Trainingssplit messen."""
    from pedestrian_fm.data import DATASET_PROFILES, DATASET_SUBSETS

    speeds = step_speeds(train.scenes, settings.dt)
    moving = speeds[speeds >= STANDING_SPEED_MPS]
    nearest = nearest_neighbour_distances(train.scenes)
    points = torch.cat([
        scene["past_traj_original_scale"][..., :2][scene["past_valid_mask"] & scene["context_mask"][:, None]]
        for scene in train.scenes
    ])
    name = next((key for key, subset in DATASET_SUBSETS.items() if subset == settings.subset), None)
    profile = DATASET_PROFILES.get(name) if name is not None else None
    geometry = None if profile is None else profile.geometry
    walls = None if geometry is None else (geometry.wall_x_min_m, geometry.wall_x_max_m,
                                           geometry.wall_y_min_m, geometry.wall_y_max_m)
    return WorldContext(
        subset=settings.subset, label=settings.subset if profile is None else profile.label, dt=settings.dt,
        past_frames=settings.past_frames, future_frames=settings.future_frames,
        bounds=tuple(float(value) for value in (points[:, 0].min(), points[:, 0].max(),
                                                points[:, 1].min(), points[:, 1].max())),
        walls=walls,
        speed_median=float(moving.median()), speed_p25=float(moving.quantile(0.25)),
        speed_p95=float(moving.quantile(0.95)),
        nn_p1=float(nearest.quantile(0.01)), nn_p5=float(nearest.quantile(0.05)),
        nn_median=float(nearest.median()),
        share_standing=float((speeds < STANDING_SPEED_MPS).float().mean()),
        track_noise_sigma=track_noise_sigma(train.scenes, settings.dt),
    )


class ModelSuite:
    """Hält die geladenen Modelle und den gemessenen Datensatz-Kontext; ``run`` sagt vorher."""

    def __init__(self, settings: DataSettings, device: torch.device, *, moflow_student: Path | None = None,
                 moflow_teacher: Path | None = None, spdiff: Path | None = None, gru: Path | None = None,
                 extra_teachers: dict[str, Path] | None = None, teacher_guidance: str | None = None,
                 guided: list[tuple[str | None, str]] | tuple = (),
                 agent: Path | None = None, extra_agents: dict[str, Path] | None = None,
                 num_samples: int = 20, spdiff_sampler: str | None = None, spdiff_steps: int | None = None):
        """``extra_teachers``: weitere MoFlow-Teacher zum Vergleich, Name -> Checkpoint (z. B. ``{"V3": …}``).

        ``teacher_guidance``: der Haupt-Teacher sampelt selbst mit dieser Guidance (Schlüssel bleibt
        ``moflow_teacher``; für Batch-Messungen). ``guided``: zusätzliche Modelle (Teacher-Name oder
        ``None`` für den Haupt-Teacher, Guidance-Art), die dieselben Gewichte nutzen und daneben stehen.
        ``agent``/``extra_agents``: Agenten-Policy (``agent_based_pedestrians``) und weitere Läufe davon,
        Name -> Checkpoint (Schlüssel ``agent_<name>``); sie bekommen die Gangwände als Eingabe.
        """
        from spdiff_baseline.common import load_checkpoint
        from spdiff_baseline.compare import load_gru_checkpoint, load_moflow_runtime, validate_moflow_config

        self.settings, self.device, self.num_samples = settings, device, int(num_samples)
        self.spdiff_sampler, self.spdiff_steps = spdiff_sampler, spdiff_steps
        self.cfgs: dict[str, Any] = {"base": loader_config(settings)}
        # Der Trainingssplit setzt die Min-Max-Statistik auf die Basis-Konfiguration; alle
        # Modelle müssen dieselbe Statistik verwenden, sonst sähen sie andere Eingaben.
        train = build_split(settings, "train", self.cfgs["base"])
        self.normalization = train_normalization(self.cfgs["base"])
        self.context = measure_context(settings, train)
        # Maßstäbe der Befunde: was in echten Bahnen vorkommt (Wand, Umkehr, Ruckeln, …).
        self.baseline = measure_baseline(train.scenes, settings.dt, settings.past_frames, self.context.walls)
        self.context = dataclasses.replace(self.context, wall_span=self.baseline.wall_span)
        # Vergleichszeile der Ergebnistabelle: echte Begegnungen aus demselben Trainingssplit.
        self.reference = EncounterReference.measure(train.scenes, settings.dt, settings.past_frames,
                                                    settings.future_frames, f"{settings.subset}, Trainingssplit")
        agents = ([] if agent is None else [(agent_key(), MODEL_LABELS["agent"], agent)])
        agents += [(agent_key(name), f"{MODEL_LABELS['agent']} {name}", path) for name, path in (extra_agents or {}).items()]
        # Wände der Policy: Gangbreite der Karte, Wandbereich in x wie im Training aus dem Trainingssplit;
        # dazu Szenenzahl und Skalen, um zu prüfen, dass der Lauf dieselben Trainingsdaten hatte.
        agent_band = corridor_band(train.scenes, self.context.walls) if agents else None
        agent_data = data_fingerprint(train, settings.dt) if agents else None
        del train
        self.models: dict[str, LoadedModel] = {}
        main_guidance = None if teacher_guidance is None else guidance_settings(teacher_guidance, settings.subset)
        moflow = [("moflow_student", MODEL_LABELS["moflow_student"], "student", moflow_student, None),
                  ("moflow_teacher", MODEL_LABELS["moflow_teacher"], "teacher", moflow_teacher, main_guidance)]
        moflow += [(extra_teacher_key(name), f"{MODEL_LABELS['moflow_teacher']} {name}", "teacher", path, None)
                   for name, path in (extra_teachers or {}).items()]
        if len({key for key, *_ in moflow}) != len(moflow):
            raise ValueError("Zwei zusätzliche Teacher haben denselben Namen")
        for key, label, kind, path, guidance in moflow:
            if path is None:
                continue
            if guidance is not None:
                label = f"{label} + {guidance.label}"
            runtime = load_moflow_runtime(path, kind, settings, device)
            validate_moflow_config(runtime.cfg, settings, int(runtime.cfg.denoising_head_preds))
            compare_normalization(train_normalization(runtime.cfg), self.normalization, label)
            cfg = copy.deepcopy(runtime.cfg)
            for name in ("fut_traj_min", "fut_traj_max"):
                cfg[name] = torch.as_tensor(cfg[name]).cpu().tolist()
            self.cfgs[key] = cfg
            self.models[key] = LoadedModel(
                key, label, int(runtime.cfg.denoising_head_preds), False,
                info={"checkpoint": _relative(path), "art": kind,
                      **({} if guidance is None else {"guidance": guidance.stamp()})},
                warnings=checkpoint_warnings(path, None), handle=runtime, kind=kind, guidance=guidance,
            )
        for name, mode in guided:
            base = "moflow_teacher" if name is None else extra_teacher_key(name)
            source = self.models.get(base)
            if source is None or source.guidance is not None:
                raise ValueError(f"Guidance {mode!r}: Teacher {name or '(Haupt-Teacher)'} ist nicht ohne Guidance geladen")
            key = guided_key(base, mode)
            if key in self.models:
                raise ValueError(f"Guidance {mode!r} für {source.label} doppelt oder Name schon vergeben: {key}")
            settings_g = guidance_settings(mode, settings.subset)
            self.cfgs[key] = self.cfgs[base]
            self.models[key] = LoadedModel(
                key, f"{source.label} + {settings_g.label}", source.samples, False,
                info={**source.info, "guidance": settings_g.stamp()}, warnings=list(source.warnings),
                handle=source.handle, kind=source.kind, guidance=settings_g,
            )
        for key, path in (("spdiff", spdiff), ("gru", gru)):
            if path is None:
                continue
            if key == "spdiff":
                model, payload = load_checkpoint(path, device)
            else:
                model, payload, _ = load_gru_checkpoint(path, device)
            data = DataSettings.from_dict(payload["settings"]["data"])
            for name in ("subset", "past_frames", "future_frames", "dt"):
                if getattr(data, name) != getattr(settings, name):
                    raise ValueError(f"{MODEL_LABELS[key]}: Datenvertrag weicht ab ({name})")
            compare_normalization(payload["normalization"], self.normalization, MODEL_LABELS[key])
            self.models[key] = LoadedModel(
                key, MODEL_LABELS[key], self.num_samples if key == "spdiff" else 1, key == "gru",
                info={"checkpoint": _relative(path), "lauf": payload.get("run_label"),
                      "update": payload.get("update"), "geplant": payload.get("planned_updates"),
                      "training_summary": checkpoint_training_summary(path, payload)},
                warnings=checkpoint_warnings(path, payload), handle=model, payload=payload,
            )
        if len({key for key, *_ in agents}) != len(agents):
            raise ValueError("Zwei Agenten-Policies haben denselben Namen")
        self.agent_walls = None
        if agents:
            y_min = 0.0 if self.context.walls is None else float(self.context.walls[2])
            self.agent_walls = corridor_walls(agent_band, y_min, device)
        for key, label, path in agents:
            model, payload, info, warnings = load_agent(path, settings, agent_band, agent_data, device)
            if self.context.walls is not None and abs(y_min) > 1e-9:
                warnings.append(f"Wand der Karte bei y = {y_min:g} m statt 0 wie im Training")
            self.models[key] = LoadedModel(
                key, label, 1, True, info={**info, "checkpoint": _relative(path)},
                warnings=checkpoint_warnings(path, None) + warnings, handle=model, payload=payload, kind="agent",
            )
        self.models["cvm"] = LoadedModel("cvm", MODEL_LABELS["cvm"], 1, True,
                                         info={"art": "Referenz ohne Lernen: ignoriert alle anderen Personen"})

    def describe(self) -> list[dict[str, Any]]:
        return [{"key": model.key, "label": model.label, "samples": model.samples,
                 "deterministic": model.deterministic, "info": model.info, "warnings": model.warnings}
                for model in self.models.values()]

    def prepared_scenes(self, raw: dict[str, Any], cfg_key: str = "base") -> list[dict[str, Any]]:
        """Roh-Dict -> geprüfte, aufbereitete und normierte Szene, wie der Jülich-Loader es mit echten Szenen tut."""
        cfg = self.cfgs[cfg_key]
        validated = _validated_scenes({"schema_version": 2, "scenes": [raw]},
                                      self.settings.past_frames, self.settings.future_frames)
        scenes = [_prepare_scene(item, cfg, 0) for item in validated]
        _normalize_scenes(scenes, cfg)
        return scenes

    def batches_from_raw(self, raw: dict[str, Any], cfg_keys: set[str]) -> dict[str, tuple[Any, dict[str, Any]]]:
        """Modelleingaben je Konfiguration aus einem Roh-Dict (Schema v2)."""
        output = {}
        for cfg_key in sorted(cfg_keys):
            cfg = self.cfgs[cfg_key]
            # Hülle ohne Pickle: __getitem__ braucht nur die Szenen und die Augmentierungs-Schalter.
            dataset = object.__new__(JuelichDataset)
            dataset.cfg, dataset.training, dataset.split, dataset.rotate_time_frame = cfg, False, "synthetic", 0
            dataset.imle, dataset.rotate_aug, dataset.imle_meta_data = False, False, None
            dataset.scenes = self.prepared_scenes(raw, cfg_key)
            item = _WithRecording(dataset)[0]
            output[cfg_key] = (collate_scenes([item]), seq_collate_juelich([item]))
        return output

    def _batches(self, scene: Scene, keep: list[int], noise: np.ndarray | None,
                 cfg_keys: set[str]) -> dict[str, tuple[Any, dict[str, Any]]]:
        settings = self.settings
        raw = raw_scene(scene, settings.past_frames, settings.future_frames, settings.dt,
                        keep=keep, past_noise=noise)
        return self.batches_from_raw(raw, cfg_keys)

    @torch.no_grad()
    def _predict(self, key: str, batches: dict[str, tuple[Any, dict[str, Any]]], seed: int) -> np.ndarray:
        from spdiff_baseline.compare import predict_moflow

        model = self.models[key]
        if key.startswith("moflow_"):
            batch, raw = batches[key]
            if model.guidance is not None:
                from moflow_objectives.guidance import predict_teacher

                output = predict_teacher(model.handle, raw, seed, model.guidance)
            else:
                output = predict_moflow(model.handle, model.kind, raw, seed)
        else:
            batch, _ = batches["base"]
            inputs = batch.inputs.to(self.device)
            if key == "spdiff":
                options = sampling_options(model.payload, num_samples=model.samples,
                                           sampling_steps=self.spdiff_steps, sampler=self.spdiff_sampler, seed=seed)
                output = model.handle.sample(inputs.past_position, inputs.past_valid, inputs.agent_mask,
                                             horizon=self.settings.future_frames, **options)
            elif key in {"gru", "simple_gru"}:
                output = model.handle.rollout(inputs.past_position, inputs.past_valid, inputs.agent_mask,
                                              horizon=self.settings.future_frames).positions[:, None]
            elif model.kind == "agent":
                output = predict_agent(model.handle, self.agent_walls, inputs, self.settings.future_frames)
            else:
                output = constant_velocity(inputs.past_position, inputs.past_valid, inputs.agent_mask,
                                           self.settings.future_frames, self.settings.dt)[:, None]
        return self._checked(model, batch, output)

    def _checked(self, model: LoadedModel, batch: Any, output: torch.Tensor) -> np.ndarray:
        result = output[0].detach().cpu().numpy().astype(np.float64)
        expected = (model.samples, batch.inputs.agent_mask.shape[1], self.settings.future_frames, 2)
        if result.shape != expected or not np.isfinite(result).all():
            raise ValueError(f"{model.label}: ungültige Ausgabe {result.shape}, erwartet {expected}")
        return result

    @torch.no_grad()
    def _predict_with_weights(self, key: str, batches: dict[str, tuple[Any, dict[str, Any]]],
                              seed: int) -> tuple[np.ndarray, np.ndarray | None]:
        """Wie ``_predict``; dazu die Auswahlgewichte [K] der Zukünfte, wenn das Modell welche hat.

        Nur ein MoFlow-Teacher ohne Guidance gibt sie aus (``moflow_objectives.scores``): gelernte
        Auswahlgewichte bei festen Köpfen, lauter gleiche Gewichte bei unabhängigen Rauschziehungen (D1).
        Die Bahnen sind dieselben wie bei ``_predict`` (gleiche Zufallszahlen).
        """
        model = self.models[key]
        if not (key.startswith("moflow_") and model.kind == "teacher" and model.guidance is None):
            return self._predict(key, batches, seed), None
        from moflow_objectives.scores import predict_teacher_scored

        batch, raw = batches[key]
        output, probability = predict_teacher_scored(model.handle, raw, seed)
        return self._checked(model, batch, output), probability[0].detach().cpu().numpy().astype(np.float64)

    def run(self, scene: Scene, keys: list[str], *, seed: int, repetitions: int, noise_sigma: float = 0.0,
            keep: list[int] | None = None,
            fixed_model_seed: bool = False) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, float]]:
        """Vorhersagen, Anker und Rechenzeit; Beschreibung bei ``run_scored``."""
        return self.run_scored(scene, keys, seed=seed, repetitions=repetitions, noise_sigma=noise_sigma, keep=keep,
                               fixed_model_seed=fixed_model_seed, _scored=False)[:3]

    def run_scored(self, scene: Scene, keys: list[str], *, seed: int, repetitions: int, noise_sigma: float = 0.0,
                   keep: list[int] | None = None, fixed_model_seed: bool = False, _scored: bool = True
                   ) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, float], dict[str, np.ndarray | None]]:
        """Vorhersagen [R,K,A,H,2] je Modell, tatsächliche Eingabe-Anker [R,A,2] und Rechenzeit je Modell.

        Mit ``keep`` sehen die Modelle nur diese Personen (Nullmessung); die Arrays enthalten
        dann nur sie, in Szenenreihenfolge. Das Rauschen wird immer für die ganze Szene
        gezogen, damit eine Person mit und ohne die anderen dieselben gestörten Punkte sieht.
        Stehende Personen bekommen kein Rauschen. Wiederholung r rechnet mit dem Modell-Seed
        ``seed + r``; mit ``fixed_model_seed`` alle mit ``seed``, dann ändert sich nur das Rauschen.

        Vierter Wert: je Modell die Auswahlgewichte [R,K] der Zukünfte oder ``None`` (siehe
        ``_predict_with_weights``). ``run`` gibt nur die ersten drei Werte zurück.
        """
        unknown = [key for key in keys if key not in self.models]
        if unknown:
            raise ValueError(f"Nicht geladene Modelle: {unknown}")
        if repetitions < 1:
            raise ValueError("Mindestens eine Wiederholung")
        indices = list(range(len(scene.persons))) if keep is None else sorted(set(keep))
        standing = [index for index, person in enumerate(scene.persons) if person.standing]
        cfg_keys = {key if key.startswith("moflow_") else "base" for key in keys}
        outputs: dict[str, list[np.ndarray]] = {key: [] for key in keys}
        weights: dict[str, list[np.ndarray | None]] = {key: [] for key in keys}
        seconds = {key: 0.0 for key in keys}
        anchors = []
        batches = None
        for repetition in range(repetitions):
            noise = None
            if noise_sigma > 0:
                rng = np.random.default_rng([seed, repetition])
                noise = rng.normal(0.0, noise_sigma, size=(len(scene.persons), self.settings.past_frames, 2))
                noise[standing] = 0.0
            if batches is None or noise is not None:
                batches = self._batches(scene, indices, noise, cfg_keys)
            first = batches[min(cfg_keys)][0]
            anchors.append(first.inputs.past_position[0, :, -1].numpy().astype(np.float64))
            for key in keys:
                if self.models[key].deterministic and noise is None and outputs[key]:
                    outputs[key].append(outputs[key][0])
                    weights[key].append(weights[key][0])
                    continue
                began = time.perf_counter()
                model_seed = seed if fixed_model_seed else seed + repetition
                prediction, weight = (self._predict_with_weights(key, batches, model_seed) if _scored
                                      else (self._predict(key, batches, model_seed), None))
                outputs[key].append(prediction)
                weights[key].append(weight)
                seconds[key] += time.perf_counter() - began
        return ({key: np.stack(value) for key, value in outputs.items()}, np.stack(anchors), seconds,
                {key: None if any(item is None for item in value) else np.stack(value)
                 for key, value in weights.items()})
