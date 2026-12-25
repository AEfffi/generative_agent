"""Einstellungen: die Original-YAML (``cor_fm.yml``, ``imle.yml``) plus die Änderungen des Bauplans vom 05.12.

Geändert gegenüber dem Original (Bauplan B3/B4/B6, Entscheidungen in Abschnitt 7 der Rückmeldung):

* ein Schritt statt 12: ``future_frames 1``, ``MODEL_OUT_DIM 2``, ``REGRESSION_MLPS [128, 256, 2]``;
* Ziel Δp relativ zum Anker, Min-Max-Grenzen und ``sigma_data`` aus train gemessen (``data.measure_scales``);
* Teacher: Gewinner je Person (``LOSS_NN_MODE agent``), Gewicht der Bewertung 0,02 statt 1,0 (Gemini F3/W1),
  Fluss wie der alte Teacher (``tied_noise``, ``fm_in_scaling``, ``drop_method emb``, logit-normal −0,5/1,5);
* Student: M = 4 Rauschziehungen statt 30 (Original) bzw. 8 (alter Student), Gemini F5/W2;
* 50 Epochen wie V0, D1 und Student D1 (nicht 150 aus ``cor_fm.yml``), Batch 2 Szenen mit allen 12 Ankern.

Alles andere bleibt wie in den YAML-Dateien: Encoder, MTR-Decoder (4 Blöcke, 8 Köpfe, D = 128), K = 20,
``CLASSIFICATION_MLPS [128, 128, 1]``, AdamW mit Lernrate 1e-4, Weight Decay 0,01, Kosinus mit Warmup, Gradient bis 1,0.
"""
from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml
from easydict import EasyDict

from moflow_objectives import MOFLOW

TEACHER_YAML = MOFLOW / "cfg" / "juelich" / "cor_fm.yml"
STUDENT_YAML = MOFLOW / "cfg" / "juelich" / "imle.yml"
OUT_DIM = 2  # Δp in x und y
FORMAT_TEACHER = "ego_moflow_teacher_v1"
FORMAT_STUDENT = "ego_moflow_student_v1"
FORMAT_SCORE = "ego_moflow_score_v1"
STEP_LIMIT_M = 1.5  # Gemini F2: größte Schrittlänge in train darüber -> Quantile 0,1/99,9 % als Grenzen (3,75 m/s)


@dataclass(frozen=True)
class Scales:
    """Aus train gemessen: Min-Max der 6 Merkmale (wie der Loader) und Grenzen und Streuung des Ziels Δp."""
    feature_min: tuple[float, ...]
    feature_max: tuple[float, ...]
    fut_min: tuple[float, float]
    fut_max: tuple[float, float]
    sigma_data: float
    normierung: str                 # "min_max" oder "quantile"
    report: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> "Scales":
        values = dict(values)
        for key in ("feature_min", "feature_max", "fut_min", "fut_max"):
            values[key] = tuple(float(value) for value in values[key])
        return cls(**values)


@dataclass(frozen=True)
class TeacherConfig:
    epochs: int = 50
    batch_size: int = 2              # Szenen je Optimierungsschritt, je mit allen 12 Ankern
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    cls_weight: float = 0.02         # Original 1,0; Gemini F3/W1, Entscheidung 05.12.
    loss_nn_mode: str = "agent"
    tied_noise: bool = True
    fm_in_scaling: bool = True
    drop_method: str = "emb"
    drop_logi_k: float = 20.0
    drop_logi_m: float = 0.5
    t_schedule: str = "logit_normal"
    logit_norm_mean: float = -0.5
    logit_norm_std: float = 1.5
    sampling_steps: int = 10
    anchor_groups: int = 0           # 0 = automatisch: auf CUDA am dichtesten Batch gemessen, sonst 1
    memory_limit_gib: float = 0.0    # Grenze der automatischen Wahl; 0 = 75 % der Karte (12 GB -> 9 GiB)
    val_every: int = 5               # dazu immer nach Epoche 1 und nach der letzten
    checkpoint_every: int = 5
    start_noise_seed: int = 0        # festes 2D-Startrauschen [1,1,1,2] für alle Personen (Gemini F6/W4)
    seed: int = 42
    max_train_scenes: int | None = None  # nur für Probeläufe
    max_val_scenes: int | None = None
    directory: str = "data/interim/moflow_bi2009"
    subset: str = "bi2009"

    def __post_init__(self):
        if min(self.epochs, self.batch_size, self.val_every, self.checkpoint_every, self.sampling_steps) < 1:
            raise ValueError("Epochen, Batch, val_every, checkpoint_every und sampling_steps müssen positiv sein")
        if self.anchor_groups < 0 or self.anchor_groups > 12:
            raise ValueError("anchor_groups: 0 (automatisch) oder 1 bis 12")
        if self.loss_nn_mode != "agent":
            raise ValueError("Ego-Teacher: Gewinner je Person (agent)")


@dataclass(frozen=True)
class StudentConfig:
    epochs: int = 50
    batch_size: int = 2
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    num_to_gen: int = 4              # M (Gemini F5)
    anchor_groups: int = 0
    memory_limit_gib: float = 0.0
    val_every: int = 5
    checkpoint_every: int = 5
    z_seed: int = 0                  # fester Rauschvektor z [128] zur Laufzeit
    z_probe_seeds: tuple[int, ...] = (1, 2, 3, 4)
    score_epochs: int = 20           # Bewertungskopf auf dem eingefrorenen Ausgabetoken
    score_learning_rate: float = 1e-4
    score_weight_decay: float = 0.01
    teacher_sample_seed: int = 0     # Ziehungen des Teachers für die Destillation (B5)
    seed: int = 42
    max_train_scenes: int | None = None
    max_val_scenes: int | None = None
    directory: str = "data/interim/moflow_bi2009"
    subset: str = "bi2009"

    def __post_init__(self):
        if min(self.epochs, self.batch_size, self.num_to_gen, self.val_every, self.checkpoint_every) < 1:
            raise ValueError("Epochen, Batch, M, val_every und checkpoint_every müssen positiv sein")
        if self.score_epochs < 0 or self.anchor_groups < 0 or self.anchor_groups > 12:
            raise ValueError("score_epochs >= 0, anchor_groups 0 bis 12")


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _one_step(base: dict, scales: Scales, device) -> dict:
    cfg = copy.deepcopy(base)
    cfg["MODEL"]["MODEL_OUT_DIM"] = OUT_DIM
    cfg["MODEL"]["REGRESSION_MLPS"] = [*cfg["MODEL"]["REGRESSION_MLPS"][:-1], OUT_DIM]
    # wie fm_juelich.py / imle_juelich.py ohne Schalter: Post-Norm, Schichten und Dropout aus der YAML
    cfg["MODEL"]["USE_PRE_NORM"] = False
    cfg["MODEL"]["NUM_LAYERS"] = None
    cfg["MODEL"]["DROPOUT"] = None
    cfg.update({
        "future_frames": 1,
        "data_norm": "min_max",
        "fut_traj_min": [float(value) for value in scales.fut_min],
        "fut_traj_max": [float(value) for value in scales.fut_max],
        "past_traj_min": [float(value) for value in scales.feature_min],
        "past_traj_max": [float(value) for value in scales.feature_max],
        "rotate": False,
        "device": device,
    })
    if cfg["MODEL"]["MOTION_DECODER"].get("NAME", "MTRDecoder") != "MTRDecoder":
        raise ValueError("Ego-MoFlow nutzt den MTR-Decoder des Originals")
    return cfg


def teacher_cfg(config: TeacherConfig, scales: Scales, device) -> EasyDict:
    """Wie ``fm_juelich.init_basics`` mit den Schaltern des alten Teachers (``train_teacher.py:105-119``)."""
    cfg = _one_step(load_yaml(TEACHER_YAML), scales, device)
    cfg.update({
        "denoising_method": "fm", "objective": "pred_data", "sampling_steps": int(config.sampling_steps),
        "t_schedule": config.t_schedule, "logit_norm_mean": float(config.logit_norm_mean),
        "logit_norm_std": float(config.logit_norm_std), "fm_wrapper": "direct", "fm_rew_sqrt": False,
        "fm_in_scaling": bool(config.fm_in_scaling), "sigma_data": float(scales.sigma_data),
        "drop_method": config.drop_method, "drop_logi_k": float(config.drop_logi_k),
        "drop_logi_m": float(config.drop_logi_m), "tied_noise": bool(config.tied_noise),
        "LOSS_NN_MODE": config.loss_nn_mode, "LOSS_REG_REDUCTION": "mean", "LOSS_REG_SQUARED": False,
        "LOSS_VELOCITY": False, "train_batch_size": int(config.batch_size),
    })
    optimization = cfg["OPTIMIZATION"]
    optimization["NUM_EPOCHS"] = int(config.epochs)
    optimization["LR"] = float(config.learning_rate)
    optimization["WEIGHT_DECAY"] = float(config.weight_decay)
    optimization["LOSS_WEIGHTS"] = {**optimization["LOSS_WEIGHTS"], "cls": float(config.cls_weight)}
    return EasyDict(cfg)


def student_cfg(config: StudentConfig, scales: Scales, device) -> EasyDict:
    """Wie ``imle_juelich.py`` (Objective ``set``, ``latent_tau 0``), M aus der Konfiguration."""
    cfg = _one_step(load_yaml(STUDENT_YAML), scales, device)
    cfg.update({"objective": "set", "num_to_gen": int(config.num_to_gen), "latent_tau": 0,
                "loss_reg_chamfer_weight": 1.0, "loss_reg_gt_weight": 0.0, "loss_reg_reduction": "mean",
                "train_batch_size": int(config.batch_size)})
    optimization = cfg["OPTIMIZATION"]
    optimization["NUM_EPOCHS"] = int(config.epochs)
    optimization["LR"] = float(config.learning_rate)
    optimization["WEIGHT_DECAY"] = float(config.weight_decay)
    return EasyDict(cfg)


def plain(cfg) -> dict:
    """Für JSON: EasyDict ohne Gerät."""
    return json.loads(json.dumps({key: value for key, value in dict(cfg).items() if key != "device"}, default=str))
