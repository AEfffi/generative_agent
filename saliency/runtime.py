"""Modell- und Datensatz-Laufzeit fuer die Saliency-Analyse.

Laedt Checkpoint, YAML-Konfiguration und den passenden Analyse-Split fuer den
Student (:class:`Runtime`, IMLE) und optional den Flow-Matching-Teacher
(:class:`TeacherRuntime`) -- beide teilen sich Checkpoint-/Config-Aufloesung
und Split-Aufbau.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from easydict import EasyDict

from data.dataloader_juelich import JuelichDataset
from models.backbone_juelich import JuelichIMLETransformer, JuelichMotionTransformer
from models.flow_matching import FlowMatcher
from models.imle import IMLE

from . import ROOT
from .vector_field import SceneStore


@dataclass
class Runtime:
    cfg: EasyDict
    model: IMLE
    dataset: JuelichDataset
    device: torch.device
    checkpoint: Path
    model_config: Path
    scene_store: SceneStore | None


@dataclass
class TeacherRuntime:
    """Geladener Flow-Matching-Teacher (vor der IMLE-Destillation).

    Nur fuer den Vorhersage-/Vektorfeld-Vergleich gedacht: ``FlowMatcher.sample``
    laeuft unter ``torch.no_grad`` (siehe models/flow_matching.py), es gibt
    also keine Gradienten-Saliency fuer den Teacher, nur Vorhersagen.
    """

    cfg: EasyDict
    model: FlowMatcher
    device: torch.device
    checkpoint: Path
    model_config: Path
    dataset: JuelichDataset


def _project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Konfiguration nicht gefunden: {path}")
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Konfiguration muss ein YAML-Mapping sein: {path}")
    return data


def _resolve_device(name: str) -> torch.device:
    name = name.lower()
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA wurde gewaehlt, ist aber nicht verfuegbar.")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS wurde gewaehlt, ist aber nicht verfuegbar.")
    if name not in {"cpu", "cuda", "mps"}:
        raise ValueError("model.device muss cpu, cuda, mps oder auto sein.")
    return torch.device(name)


def _resolve_checkpoint(model_cfg: dict[str, Any]) -> Path:
    configured = str(model_cfg.get("checkpoint", "auto"))
    if configured != "auto":
        checkpoint = _project_path(configured)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint nicht gefunden: {checkpoint}")
        return checkpoint

    pattern = str(
        model_cfg.get(
            "checkpoint_glob",
            "outputs/moflow_bi/imle_bi/*/models/checkpoint_best.pt",
        )
    )
    candidates = list(ROOT.glob(pattern))
    if not candidates:
        raise FileNotFoundError(
            f"Kein Student-Checkpoint fuer das Muster gefunden: {pattern}"
        )
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _resolve_model_config(checkpoint: Path, configured: str) -> Path:
    if configured != "auto":
        path = _project_path(configured)
        if not path.is_file():
            raise FileNotFoundError(f"Modell-Konfiguration nicht gefunden: {path}")
        return path

    run_dir = checkpoint.parent.parent
    candidates = list(run_dir.glob("*_updated.yml"))
    if not candidates:
        candidates = [
            path
            for path in run_dir.glob("*.yml")
            if not path.name.endswith("_updated.yml")
        ]
    if not candidates:
        raise FileNotFoundError(
            f"Keine Modell-Konfiguration neben dem Checkpoint gefunden: {run_dir}"
        )
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _prepare_model_config(path: Path, device: torch.device) -> EasyDict:
    cfg = EasyDict(_load_yaml(path))
    required = ("MODEL", "past_frames", "future_frames", "denoising_head_preds")
    missing = [name for name in required if name not in cfg]
    if missing:
        raise KeyError(f"Fehlende Modell-Einstellungen in {path}: {missing}")

    # Alte Checkpoints besitzen dieselben Gewichte, koennen in ihrer gesicherten
    # YAML aber noch die frueheren ETH/UCY-Namen tragen.
    cfg.dataset = "juelich"
    cfg.MODEL.CONTEXT_ENCODER.NAME = "JuelichEncoder"
    cfg.device = str(device)
    cfg.objective = cfg.get("objective", "set")
    cfg.data_norm = cfg.get("data_norm", "min_max")
    cfg.rotate = cfg.get("rotate", False)
    cfg.rotate_aug = False
    cfg.rotate_time_frame = cfg.get("rotate_time_frame", 0)
    cfg.num_to_gen = cfg.get("num_to_gen", 1)
    if cfg.data_norm != "min_max":
        raise NotImplementedError(
            "Das Saliency-Modul unterstuetzt derzeit Student-Checkpoints mit "
            "data_norm: min_max."
        )
    return cfg


def _resolve_data_settings(config: dict[str, Any]) -> tuple[Path, str, str, Path]:
    data_settings = config.get("data", {})
    data_dir = _project_path(data_settings.get("directory", "data/interim/moflow_bi"))
    subset = str(data_settings.get("subset", "bi"))
    split = str(data_settings.get("split", "test")).lower()
    if split not in {"train", "test"}:
        raise ValueError("data.split muss train oder test sein.")
    data_file = data_dir / "original" / subset / f"{subset}_{split}.pkl"
    return data_dir, subset, split, data_file


def _build_split_datasets(
    cfg: EasyDict, data_dir: Path, subset: str, split: str
) -> JuelichDataset:
    """Trainings- (und ggf. Analyse-)Split aufbauen; setzt cfg.fut_traj_min/max.

    Der Trainingssplit setzt dieselben Min-/Max-Werte, die auch beim Training
    verwendet wurden -- erst danach wird der gewaehlte Analysesplit aufgebaut.
    Beide Modelle (Student und Teacher) brauchen genau diesen Schritt, da die
    Skalare auf dem jeweils uebergebenen ``cfg`` landen (Nebeneffekt von
    ``JuelichDataset.__init__``).
    """
    train_dataset = JuelichDataset(
        cfg=cfg,
        training=True,
        data_dir=str(data_dir),
        subset=subset,
        rotate_time_frame=cfg.rotate_time_frame,
        imle=False,
    )
    if split != "test":
        return train_dataset
    return JuelichDataset(
        cfg=cfg,
        training=False,
        data_dir=str(data_dir),
        subset=subset,
        rotate_time_frame=cfg.rotate_time_frame,
        imle=False,
    )


def _verify_manifest(
    settings: dict[str, Any], checkpoint: Path, model_config: Path, cfg: EasyDict,
    subset: str, dataset: JuelichDataset, split: str,
) -> None:
    """Lauf gegen ``moflow_manifest.json`` pruefen, falls es existiert.

    Ohne Manifest (aeltere Laeufe) geschieht nichts; ``manifest_check: off`` in den
    Modelleinstellungen schaltet die Pruefung bewusst ab.
    """
    if str(settings.get("manifest_check", "on")).lower() == "off":
        return
    try:
        from .run_manifest import verify_run_manifest
    except ModuleNotFoundError as error:
        if error.name != f"{__package__}.run_manifest":
            raise
        return  # Auslieferung ohne Manifest-Modul
    verify_run_manifest(checkpoint, model_config, cfg, subset, dataset, split)


def _validate_model_io_shapes(cfg: EasyDict, dataset: JuelichDataset) -> None:
    if len(dataset) == 0:
        raise ValueError("Der gewaehlte Datensplit ist leer.")

    sample = dataset[0]
    try:
        past_shape = tuple(sample["past_traj_original_scale"].shape)
        future_shape = tuple(sample["fut_traj_original_scale"].shape)
    except KeyError as exc:
        raise ValueError(
            f"Dataset-Sample enthaelt das erwartete Feld {exc.args[0]!r} nicht."
        ) from exc

    expected_output = int(cfg.future_frames) * 2
    if past_shape[-2:] != (int(cfg.past_frames), 6):
        raise ValueError(
            "Unerwartete Beobachtungsform: "
            f"{past_shape}; erwartet werden (..., {cfg.past_frames}, 6)."
        )
    if future_shape[-2:] != (int(cfg.future_frames), 2):
        raise ValueError(
            "Unerwartete Zukunftsform: "
            f"{future_shape}; erwartet werden (..., {cfg.future_frames}, 2)."
        )
    if int(cfg.MODEL.MODEL_OUT_DIM) != expected_output:
        raise ValueError(
            f"MODEL_OUT_DIM muss future_frames*2={expected_output} entsprechen."
        )
    if int(cfg.MODEL.REGRESSION_MLPS[-1]) != expected_output:
        raise ValueError(
            f"Der letzte Regression-Head muss {expected_output} Werte ausgeben."
        )
    if int(cfg.MODEL.NUM_PROPOSED_QUERY) != int(cfg.denoising_head_preds):
        raise ValueError(
            "NUM_PROPOSED_QUERY und denoising_head_preds muessen identisch sein."
        )


def _load_runtime(config: dict[str, Any]) -> Runtime:
    model_settings = config.get("model", {})
    checkpoint = _resolve_checkpoint(model_settings)
    model_config = _resolve_model_config(
        checkpoint, str(model_settings.get("run_config", "auto"))
    )
    device = _resolve_device(str(model_settings.get("device", "cpu")))
    cfg = _prepare_model_config(model_config, device)

    data_dir, subset, split, data_file = _resolve_data_settings(config)
    dataset = _build_split_datasets(cfg, data_dir, subset, split)
    _validate_model_io_shapes(cfg, dataset)
    _verify_manifest(model_settings, checkpoint, model_config, cfg, subset, dataset, split)

    vector_settings = config.get("vector_field", {})
    scene_store = None
    if bool(vector_settings.get("enabled", True)):
        if bool(cfg.rotate):
            raise NotImplementedError(
                "Das Kontext-Vektorfeld ist fuer rotate: true noch nicht implementiert."
            )
        scene_store = SceneStore.from_pickle(data_file)
        if len(scene_store.trajectories) != len(dataset):
            raise ValueError(
                "Szenen-Metadaten und Analysedataset enthalten verschieden viele Samples."
            )

    # Die Skalare muessen fuer die Ruecktransformation auf demselben Device wie
    # die Modellvorhersage liegen.
    cfg.fut_traj_min = torch.as_tensor(cfg.fut_traj_min, device=device)
    cfg.fut_traj_max = torch.as_tensor(cfg.fut_traj_max, device=device)

    logger = logging.getLogger("saliency.model")
    backbone = JuelichIMLETransformer(
        model_config=cfg.MODEL,
        logger=logger,
        config=cfg,
    )
    model = IMLE(cfg=cfg, model=backbone, logger=logger).to(device)
    states = torch.load(checkpoint, map_location=device, weights_only=True)
    state_dict = states.get("model", states)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    return Runtime(
        cfg=cfg,
        model=model,
        dataset=dataset,
        device=device,
        checkpoint=checkpoint,
        model_config=model_config,
        scene_store=scene_store,
    )


def _prepare_teacher_config(path: Path, device: torch.device) -> EasyDict:
    """Wie :func:`_prepare_model_config`, aber fuer den Flow-Matching-Teacher."""
    cfg = EasyDict(_load_yaml(path))
    required = (
        "MODEL", "past_frames", "future_frames", "denoising_head_preds",
        "sampling_steps", "objective",
    )
    missing = [name for name in required if name not in cfg]
    if missing:
        raise KeyError(f"Fehlende Teacher-Einstellungen in {path}: {missing}")

    cfg.dataset = "juelich"
    cfg.MODEL.CONTEXT_ENCODER.NAME = "JuelichEncoder"
    cfg.device = str(device)
    # ``FlowMatcher.sample()`` leitet die aktuelle Personenzahl dynamisch aus
    # dem Batch ab. Der YAML-Wert bleibt nur aus Checkpoint-Kompatibilitaet
    # erhalten und begrenzt die Multi-Agent-Szene nicht.
    cfg.agents = int(cfg.get("agents", 1))
    cfg.data_norm = cfg.get("data_norm", "min_max")
    cfg.rotate = cfg.get("rotate", False)
    cfg.rotate_aug = False
    cfg.rotate_time_frame = cfg.get("rotate_time_frame", 0)
    cfg.tied_noise = cfg.get("tied_noise", False)
    cfg.solver = cfg.get("solver", "euler")
    if cfg.data_norm != "min_max":
        raise NotImplementedError(
            "Das Saliency-Modul unterstuetzt derzeit Teacher-Checkpoints mit "
            "data_norm: min_max."
        )
    if str(cfg.get("denoising_method", "fm")) != "fm":
        raise NotImplementedError(
            "Das Saliency-Modul unterstuetzt derzeit nur denoising_method: fm."
        )
    return cfg


def _load_teacher_runtime(config: dict[str, Any]) -> TeacherRuntime | None:
    """Optionalen Flow-Matching-Teacher fuer den Vektorfeld-Vergleich laden.

    Gibt ``None`` zurueck, wenn ``teacher.enabled`` nicht gesetzt ist -- die
    komplette Teacher-Analyse ist optional und wird sonst uebersprungen.
    """
    teacher_settings = config.get("teacher", {})
    if not bool(teacher_settings.get("enabled", False)):
        return None

    default_glob = "outputs/moflow_bi/cor_fm_bi/*/models/checkpoint_best.pt"
    checkpoint = _resolve_checkpoint(
        {**teacher_settings, "checkpoint_glob": teacher_settings.get("checkpoint_glob", default_glob)}
    )
    model_config = _resolve_model_config(
        checkpoint, str(teacher_settings.get("run_config", "auto"))
    )
    device_name = str(
        teacher_settings.get("device", config.get("model", {}).get("device", "cpu"))
    )
    device = _resolve_device(device_name)
    cfg = _prepare_teacher_config(model_config, device)

    data_dir, subset, split, _ = _resolve_data_settings(config)
    dataset = _build_split_datasets(cfg, data_dir, subset, split)
    _validate_model_io_shapes(cfg, dataset)
    _verify_manifest(teacher_settings, checkpoint, model_config, cfg, subset, dataset, split)

    cfg.fut_traj_min = torch.as_tensor(cfg.fut_traj_min, device=device)
    cfg.fut_traj_max = torch.as_tensor(cfg.fut_traj_max, device=device)

    logger = logging.getLogger("saliency.teacher_model")
    backbone = JuelichMotionTransformer(model_config=cfg.MODEL, logger=logger, config=cfg)
    if int((cfg.get("OBJECTIVE", None) or {}).get("train_draws", 0) or 0) > 0:
        # Teacher mit echtem Flow Matching (moflow_objectives, Variante D1): Er sampelt anders als der
        # alte FlowMatcher, naemlich eine Zukunft je unabhaengiger Rauschziehung.
        from moflow_objectives.flow_matcher import ObjectiveFlowMatcher

        model = ObjectiveFlowMatcher(cfg, backbone, logger).to(device)
    else:
        model = FlowMatcher(cfg=cfg, model=backbone, logger=logger).to(device)
    states = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(states.get("model", states), strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    return TeacherRuntime(
        cfg=cfg,
        model=model,
        device=device,
        checkpoint=checkpoint,
        model_config=model_config,
        dataset=dataset,
    )


def _to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}
