#!/usr/bin/env python
"""EINZIGER Start- und Kontrollpunkt: MoFlow trainieren und auswerten.

Alle Einstellungen stehen unten im ``EXPERIMENT``-Block als einfache, feste
Werte -- Batchgroesse, Epochen, Abtastrate, wie viele Beispielpersonen im
Ausgabebild gezeigt werden usw. Datei anpassen, dann:

* per Play-Button im Editor starten, oder
* auf der Kommandozeile:      .venv/bin/python src/run_experiment.py
* oder ueber den CLI-Launcher mit Kommandozeilenoptionen:
      .venv/bin/python scripts/run_experiment.py --mode all --epochs 50

Ablauf (siehe ``main()``):

1. Rohaufnahmen vereinheitlichen und als MoFlow-Pickles ablegen (wird
   uebersprungen, wenn die Pickles schon existieren -- ``force_unify``
   erzwingt den Neuaufbau)
2. MoFlow-Teacher trainieren (``moflow_official/fm_juelich.py``)
3. Teacher-Auswertung auf dem Test-Split: ADE/FDE + Vorhersage-Samples
4. IMLE-Student destillieren: Teacher-Samples auf dem Trainingssplit erzeugen,
   Student trainieren (``imle_juelich.py``), auswerten -- der Student sagt alle
   ``num_futures`` Trajektorien in einem einzigen Schritt voraus
5. Beispielbilder fuer Teacher und Student: beobachtete Vergangenheit, echte
   Zukunft, alle Vorhersagen und die beste Vorhersage hervorgehoben

Die Split-Zuordnung der Aufnahmen kommt zentral aus
``pedestrian_fm.data.DATASET_SPLITS``. Der Standard baut die vollständigen
Splits mit jedem Modellanker auf; für einen kurzen Smoke-Run können
``scene_stride`` und die optionalen Slot-Obergrenzen bewusst gesetzt werden.
Ergebnisse landen unter
``outputs/moflow_<subset_name>/``: Checkpoints, Metriken (``metrics_test.json``)
und Beispielbilder mit den Vorhersagen.
"""

from __future__ import annotations

import json
import os
import pickle
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pedestrian_fm.data import (  # noqa: E402
    DATASET_NOTES, DATASET_PROFILES, DATASET_RECORDING_METADATA, DATASET_SPLITS,
)
from pedestrian_fm.data.unify import (  # noqa: E402
    build_socialgan_pickle,
    save_socialgan_pickle,
    subsample_scenes,
    unify_dataset_splits,
)

MOFLOW = ROOT / "moflow_official"


@dataclass(frozen=True)
class ExperimentSettings:
    """Alle festen Werte fuer einen kompletten Trainings- und Auswertungslauf.

    Einfach die Werte unten in ``EXPERIMENT`` anpassen -- keine Kommandozeile
    noetig. ``main()`` druckt beim Start eine Zusammenfassung dieser Werte.
    """

    # ==== ABLAUFSTEUERUNG: einzelne Etappen ueberspringen ====
    force_unify: bool = False  # True = Pickles neu erzeugen, auch wenn vorhanden
    allow_inferred_metadata: bool = False  # Unbestaetigte Rohbildraten explizit zulassen
    verified_fps_only: bool = False  # Nur Aufnahmen mit belegter Rohbildrate, eigener Datenordner
    run_training: bool = True  # False = letzten trainierten Teacher weiterverwenden
    run_eval: bool = True      # Teacher-Auswertung auf dem Test-Split
    run_student: bool = True   # IMLE-Student destillieren und auswerten

    # ==== DATEN ====
    dataset: str = "bidirectional"  # Schluessel aus DATASET_PROFILES (uni-/bidirectional)
    subset_name: str = "bi"         # Name in Pickle-Dateien und Ergebnisordnern
    # Zielrate nach der Vereinheitlichung, in Sekunden pro Zeitschritt
    # (0,4 s = 2,5 Hz, die ETH/UCY-Konvention). Rohaufnahmen laufen mit ihrer
    # eigenen Bildrate (siehe pedestrian_fm.data.DATASET_PROFILES, z. B. 25 fps
    # fuer bidirectional) und werden auf diese gemeinsame Rate interpoliert.
    target_dt: float = 0.4
    obs_len: int = 8                 # beobachtete Schritte
    pred_len: int = 12               # vorhergesagte Schritte
    scene_stride: int = 1            # 1 = jeder Modellanker, >1 nur fuer Smoke-Runs
    max_train_agents: int | None = None  # None = kompletter Trainingssplit
    max_eval_agents: int | None = None   # None = komplette Val-/Testauswertung

    # ==== TEACHER-TRAINING (Flow Matching) ====
    epochs: int = 10
    # Szenen enthalten variable Agentenzahlen und die Attention skaliert
    # quadratisch in A. Kleine Szenen-Batches sind daher absichtlich der
    # Standard; ein Batch ist nicht mehr eine Sammlung einzelner Personen.
    batch_size: int = 2
    eval_batch_size: int = 2
    init_lr: float = 1e-4
    checkpt_freq: int = 2            # alle so viele Epochen validieren + speichern
    exp_name: str = "bi_erster_lauf"

    # ==== STUDENT-TRAINING (IMLE-Distillation) ====
    student_epochs: int = 10
    student_batch_size: int = 2
    student_lr: float = 1e-4
    student_num_to_gen: int = 20     # Kandidaten pro Trainingsschritt (IMLE-Loss)

    # ==== VORHERSAGE ====
    # So viele gekoppelte Szenenzukuenfte sagen Teacher und Student voraus. Ein
    # Modus k gilt gemeinsam fuer alle Zielpersonen der Szene. Achtung: Die Zahl
    # steckt in der Modellarchitektur (gelernte Queries) -- nach einer Aenderung
    # muessen beide Modelle neu trainiert werden.
    num_futures: int = 20
    sampling_steps: int = 10         # Integrationsschritte des Teacher-Solvers

    # ==== SCHRITTWEISER GEMEINSAMER DECODER ====
    # Der globale Modus bleibt ueber alle Zukunftsschritte fest. Danach werden
    # alle Agenten synchron in Metern fortgeschrieben und koennen auf den
    # gemeinsam vorhergesagten Zustand des vorigen Schritts reagieren.
    # "MTRDecoder" aktiviert weiterhin exakt die bisherige One-shot-Baseline.
    motion_decoder_name: str = "JointAutoregressiveDecoder"
    ar_plan_blocks: int = 1
    ar_max_acceleration_mps2: float = 4.0
    ar_social_radius_m: float = 4.0
    ar_hierarchical_local_residual: bool = True
    ar_ttc_pair_features: bool = True
    ar_local_residual_max_acceleration_mps2: float = 2.0
    teacher_scene_loss_weight: float = 0.7
    student_agent_aux_weight: float = 0.25
    mode_diversity_margin_m: float = 0.35
    teacher_diversity_weight: float = 0.02
    student_diversity_weight: float = 0.02
    collision_radius_m: float = 0.4
    teacher_collision_weight: float = 0.5
    student_collision_weight: float = 0.5

    # ==== AUSGABE ====
    out_dir: str = "outputs/moflow_bi"  # Checkpoints, Metriken, Beispielbilder
    # Fuer Metriken wird weiterhin der ganze Split ausgewertet. Auf Platte
    # landen nur so viele Beispiel-Batches fuer die Vorhersageplots.
    max_saved_sample_batches: int = 1
    num_example_agents: int = 6         # max. ID-Beschriftungen je Szenenbild
    plot_dpi: int = 110                 # Aufloesung der Beispielbilder


# >>> HIER das Experiment einstellen. <<<
################
################
EXPERIMENT = ExperimentSettings()
################
################


def prepare_data(s: ExperimentSettings) -> Path:
    """Daten vereinheitlichen und als MoFlow-Pickles ablegen (mit Cache)."""
    suffix = "_verified" if s.verified_fps_only else ""
    data_dir = ROOT / "data/interim" / f"moflow_{s.subset_name}{suffix}"
    pkl_dir = data_dir / "original" / s.subset_name
    profile = DATASET_PROFILES[s.dataset]
    splits = {
        split: [
            name for name in names
            if not s.verified_fps_only or name not in profile.inferred_fps_recordings
        ]
        for split, names in DATASET_SPLITS[s.dataset].items()
    }
    if any(not names for names in splits.values()):
        raise ValueError("Der gewaehlte Filter laesst einen leeren Datensplit zurueck.")
    recording_metadata = DATASET_RECORDING_METADATA.get(s.dataset, {})
    for note in DATASET_NOTES.get(s.dataset, []):
        print(f"  Datenhinweis: {note}")
    cache_settings = {
        "obs_len": int(s.obs_len),
        "pred_len": int(s.pred_len),
        "target_dt": float(s.target_dt),
        "scene_stride": int(s.scene_stride),
        "max_train_context_slots": s.max_train_agents,
        "max_eval_context_slots": s.max_eval_agents,
        "source_dataset": s.dataset,
        "min_context_points": 1,
        "min_resampled_steps": 1,
        "min_strict_targets": 0,
        "min_future_points": 1,
        "mask_contract": "causal_tri_mask_completion_v2",
    }
    if profile.fps_by_recording:
        cache_settings["fps_by_recording"] = {
            name: profile.fps_by_recording[name] for names in splits.values() for name in names
        }
        cache_settings["allow_inferred_metadata"] = s.allow_inferred_metadata
        cache_settings["verified_fps_only"] = s.verified_fps_only
    if profile.scale_by_recording:
        cache_settings["scale_by_recording"] = {
            name: profile.scale_by_recording[name] for names in splits.values() for name in names
        }
    required_scene_keys = {
        "scene_id",
        "start_frame",
        "agent_ids",
        "context_mask",
        "prediction_mask",
        "target_mask",
        "past_valid_mask",
        "future_valid_mask",
    }
    expected = [
        pkl_dir / f"{s.subset_name}_{split}.pkl" for split in ("train", "val", "test")
    ]
    cache_is_current = False
    if not s.force_unify and all(p.exists() for p in expected):
        try:
            cache_is_current = True
            for path in expected:
                with open(path, "rb") as handle:
                    cached = pickle.load(handle)
                scenes = cached.get("scenes")
                if (
                    cached.get("schema_version") != 2
                    or not scenes
                    or any(
                        not required_scene_keys.issubset(scene)
                        for scene in scenes
                    )
                    or any(
                        cached.get(key) != value
                        for key, value in cache_settings.items()
                    )
                ):
                    cache_is_current = False
                    break
        except (OSError, EOFError, pickle.UnpicklingError, AttributeError):
            cache_is_current = False
    if cache_is_current:
        print(
            "Szenen-Pickles (Schema 2) vorhanden, Vereinheitlichung "
            f"uebersprungen: {pkl_dir.relative_to(ROOT)}"
        )
        return data_dir
    if all(p.exists() for p in expected) and not s.force_unify:
        print(
            "Alte beziehungsweise unvollständige Szenen-Pickles erkannt; "
            "sie werden einmalig mit Kontext-, Target- und Zeitmasken neu aufgebaut."
        )

    per_split = unify_dataset_splits(
        DATASET_PROFILES[s.dataset],
        splits,
        ROOT,
        dt=s.target_dt,
        min_steps=1,
        allow_inferred_metadata=s.allow_inferred_metadata,
    )
    manifest = {
        "dataset": s.dataset,
        "subset": s.subset_name,
        "raw_directory": profile.directory,
        "position_scale_to_m": profile.scale if not profile.scale_by_recording else None,
        "scale_by_recording": cache_settings.get("scale_by_recording"),
        "target_dt_s": s.target_dt,
        "scene_stride": s.scene_stride,
        "obs_len": s.obs_len,
        "pred_len": s.pred_len,
        "allow_inferred_metadata": s.allow_inferred_metadata,
        "verified_fps_only": s.verified_fps_only,
        "notes": DATASET_NOTES.get(s.dataset, []),
        "split_policy": "Whole recordings held out; not a participant-disjoint split.",
        "splits": {},
    }
    for split, recordings in per_split.items():
        data = build_socialgan_pickle(
            recordings,
            obs_len=s.obs_len,
            pred_len=s.pred_len,
            stride=s.scene_stride,
            min_agents=0,
            min_future_points=1,
        )
        data.update(cache_settings)
        if recording_metadata:
            data["recording_metadata"] = {name: recording_metadata[name] for name in recordings}
        cap = s.max_train_agents if split == "train" else s.max_eval_agents
        data = subsample_scenes(data, max_agents=cap)
        save_socialgan_pickle(data, pkl_dir / f"{s.subset_name}_{split}.pkl")
        num_context = sum(len(scene["agent_ids"]) for scene in data["scenes"])
        num_predictions = int(
            sum(
                np.asarray(scene["prediction_mask"], dtype=bool).sum()
                for scene in data["scenes"]
            )
        )
        num_targets = int(sum(np.asarray(scene["target_mask"]).sum() for scene in data["scenes"]))
        num_partial = int(
            sum(
                (~np.asarray(scene["past_valid_mask"], dtype=bool).all(axis=-1)).sum()
                for scene in data["scenes"]
            )
        )
        num_partial_future = int(
            sum(
                (
                    np.asarray(scene["future_valid_mask"], dtype=bool).any(axis=-1)
                    & ~np.asarray(
                        scene["future_valid_mask"], dtype=bool
                    ).all(axis=-1)
                ).sum()
                for scene in data["scenes"]
            )
        )
        num_without_future = int(
            sum(
                (
                    np.asarray(scene["prediction_mask"], dtype=bool)
                    & ~np.asarray(
                        scene["future_valid_mask"], dtype=bool
                    ).any(axis=-1)
                ).sum()
                for scene in data["scenes"]
            )
        )
        print(
            f"  {split}: {len(data['scenes'])} Szenen, "
            f"{num_context} Kontext- und {num_predictions} Prediction-Slots "
            f"({num_partial} Kurz-Historien, {num_partial_future} "
            f"Teilzukünfte, {num_without_future} ohne beobachtete Zukunft), "
            f"{num_targets} strikte Zieltrajektorien"
        )
        manifest["splits"][split] = {
            "recordings": [
                {"name": name, **recording_metadata.get(name, {})}
                for name in recordings
            ],
            "scene_count": len(data["scenes"]),
            "context_slots": num_context,
            "prediction_slots": num_predictions,
            "strict_target_slots": num_targets,
        }
    (data_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return data_dir


def write_model_cfg(s: ExperimentSettings, out_root: Path, template: str) -> Path:
    """MoFlow-Konfiguration aus einer Juelich-Vorlage ableiten.

    ``template`` ist ``cor_fm`` (Teacher) oder ``imle`` (Student). Horizonte
    und Anzahl der vorhergesagten Trajektorien kommen aus den Settings, damit
    Pickles und Modell garantiert zusammenpassen.
    """
    with open(MOFLOW / f"cfg/juelich/{template}.yml") as f:
        cfg = yaml.safe_load(f)

    cfg["results_root_dir"] = str(out_root)
    cfg["past_frames"] = s.obs_len
    cfg["future_frames"] = s.pred_len
    cfg["target_dt"] = s.target_dt
    cfg["k_preds"] = s.num_futures
    cfg["denoising_head_preds"] = s.num_futures
    cfg["multi_agent_scenes"] = True
    cfg["normalize_context"] = True
    cfg["MODEL"]["NUM_PROPOSED_QUERY"] = s.num_futures
    cfg["MODEL"]["MODEL_OUT_DIM"] = 2 * s.pred_len
    cfg["MODEL"]["REGRESSION_MLPS"][-1] = 2 * s.pred_len
    cfg["MODEL"]["CONTEXT_ENCODER"]["PAST_FRAMES"] = s.obs_len
    decoder_cfg = cfg["MODEL"]["MOTION_DECODER"]
    decoder_cfg["NAME"] = s.motion_decoder_name
    if s.motion_decoder_name in {
        "JointAutoregressiveDecoder",
        "AutoregressiveSocialDecoder",
    }:
        decoder_cfg["NUM_PLAN_BLOCKS"] = s.ar_plan_blocks
        decoder_cfg["MAX_ACCELERATION_MPS2"] = s.ar_max_acceleration_mps2
        decoder_cfg["SOCIAL_RADIUS_M"] = s.ar_social_radius_m
        decoder_cfg["HIERARCHICAL_LOCAL_RESIDUAL"] = (
            s.ar_hierarchical_local_residual
        )
        decoder_cfg["TTC_PAIR_FEATURES"] = s.ar_ttc_pair_features
        decoder_cfg["LOCAL_RESIDUAL_MAX_MPS2"] = (
            s.ar_local_residual_max_acceleration_mps2
        )
        decoder_cfg["TTC_HORIZON_S"] = s.pred_len * s.target_dt
    cfg["collision_radius_m"] = s.collision_radius_m
    cfg["collision_ignore_preexisting"] = True
    cfg["mode_diversity_margin_m"] = s.mode_diversity_margin_m
    if template == "cor_fm":
        cfg["OPTIMIZATION"]["LOSS_WEIGHTS"][
            "collision"
        ] = s.teacher_collision_weight
        cfg["OPTIMIZATION"]["LOSS_WEIGHTS"][
            "diversity"
        ] = s.teacher_diversity_weight
        cfg["OPTIMIZATION"]["LOSS_WEIGHTS"][
            "omega"
        ] = s.teacher_scene_loss_weight
    else:
        cfg["loss_collision_weight"] = s.student_collision_weight
        cfg["loss_diversity_weight"] = s.student_diversity_weight
        cfg["loss_reg_agent_aux_weight"] = s.student_agent_aux_weight
    # Agenten-IDs beziehungsweise ihre Listenposition sind keine semantische
    # Kategorie. Ohne Index-Embedding bleibt das Modell permutationsäquivariant.
    cfg["MODEL"]["USE_AGENT_ORDER_EMBEDDING"] = False
    cfg["description"] = f"MoFlow ({template}) auf Juelich ({s.dataset})"

    cfg_path = out_root / f"{template}_{s.subset_name}.yml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cfg_path, "w") as f:
        yaml.dump(cfg, f)
    return cfg_path


def _run(cmd: list) -> None:
    """Einen moflow_official-Befehl mit MPS-Fallback ausfuehren."""
    env = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="1")
    print("\n$", " ".join(str(c) for c in cmd), "\n", flush=True)
    subprocess.run([str(c) for c in cmd], cwd=MOFLOW, env=env, check=True)


def _train_cmd(
    script: str,
    s: ExperimentSettings,
    cfg_path: Path,
    data_dir: Path,
    exp: str,
    epochs: int,
    batch_size: int,
    lr: float,
    extra: list,
) -> list:
    """Gemeinsame Flags der beiden Trainingsskripte buendeln."""
    return [
        sys.executable, script,
        "--cfg", cfg_path,
        "--exp", exp,
        "--subset", s.subset_name,
        "--data_dir", data_dir,
        "--epochs", epochs,
        "--batch_size", batch_size,
        "--init_lr", lr,
        "--checkpt_freq", s.checkpt_freq,
        "--fix_random_seed",
        *extra,
    ]


def teacher_cmd(s: ExperimentSettings, cfg_path: Path, data_dir: Path) -> list:
    return _train_cmd(
        "fm_juelich.py", s, cfg_path, data_dir,
        exp=s.exp_name, epochs=s.epochs, batch_size=s.batch_size, lr=s.init_lr,
        extra=[
            "--tied_noise",
            "--fm_in_scaling",
            "--sampling_steps", s.sampling_steps,
            # Der dominante Szenenanteil hält k* gekoppelt. Der kleinere
            # agentenweise Anteil verhindert, dass dichte Szenen einzelne
            # lokal schlechte Bahnen im Gesamtmittel verstecken.
            "--loss_nn_mode", "both",
            # Szenen mit vielen oder lange beobachteten Agenten sollen den
            # Batch-Loss nicht allein durch ihre Punktzahl dominieren.
            "--loss_reg_reduction", "mean",
        ],
    )


def student_cmd(
    s: ExperimentSettings, cfg_path: Path, data_dir: Path, teacher_dir: Path
) -> list:
    return _train_cmd(
        "imle_juelich.py", s, cfg_path, data_dir,
        exp=f"{s.exp_name}_student", epochs=s.student_epochs,
        batch_size=s.student_batch_size, lr=s.student_lr,
        extra=[
            "--load_pretrained",
            "--ckpt_path", teacher_dir / "models" / "checkpoint_best.pt",
            "--num_to_gen", s.student_num_to_gen,
            "--loss_reg_reduction", "mean",
        ],
    )


def evaluate_teacher(
    s: ExperimentSettings, run_dir: Path, data_dir: Path, on_train: bool = False
) -> None:
    """Teacher auswerten; ``on_train=True`` erzeugt die Distillationsziele."""
    cmd = [
        sys.executable, "eval_juelich.py",
        "--ckpt_path", run_dir / "models" / "checkpoint_best.pt",
        "--subset", s.subset_name,
        "--data_dir", data_dir,
        "--sampling_steps", s.sampling_steps,
        "--batch_size", s.eval_batch_size,
        "--save_samples",
        # Die Distillation braucht ein Target fuer jede Trainingsszene. Fuer
        # Testplots reicht dagegen ein kleiner Beispiel-Batch.
        "--max_saved_sample_batches",
        0 if on_train else s.max_saved_sample_batches,
        "--fix_random_seed",
    ]
    if on_train:
        cmd.append("--eval_on_train")
    _run(cmd)


def write_run_manifest(run_dir: Path, data_dir: Path, subset: str, *, trained: bool) -> None:
    """Selbstbeschreibung des Laufs ablegen (Konfig, Normierung, Daten, Checkpoint-Wahl).

    Ein neu trainierter Lauf ersetzt ein altes Manifest, ein nur ausgewerteter behaelt
    seines. Ein Fehler hier darf einen stundenlangen Lauf nicht beenden: er wird gemeldet.
    """
    manifest = run_dir / "moflow_manifest.json"
    if manifest.exists() and not trained:
        return
    command = [sys.executable, "-m", "saliency.run_manifest", "--run-dir", run_dir,
               "--data-dir", data_dir, "--subset", subset]
    if manifest.exists():
        command.append("--force")
    done = subprocess.run([str(part) for part in command], cwd=ROOT, check=False)
    if done.returncode != 0:
        print(f"WARNUNG: moflow_manifest.json fuer {run_dir.name} nicht geschrieben (Code {done.returncode}).")


def find_run_dir(out_root: Path, cfg_name: str, exp_name: str) -> Path:
    """Den (neuesten) Ergebnisordner eines Trainingslaufs finden."""
    candidates = sorted(
        (out_root / cfg_name).glob(f"{exp_name}*/models/checkpoint_best.pt"),
        key=lambda p: p.stat().st_mtime,
    )
    if not candidates:
        raise FileNotFoundError(
            f"Kein Checkpoint unter {out_root / cfg_name}/{exp_name}*/models/ -- "
            "erst die zugehoerige Trainingsetappe laufen lassen."
        )
    return candidates[-1].parents[1]


def stage_teacher_samples_for_student(
    s: ExperimentSettings, teacher_dir: Path, data_dir: Path
) -> None:
    """Teacher-Samples des Trainingssplits nach ``data_dir/imle/`` verschieben.

    Genau dort erwartet ``JuelichDataset(imle=True)`` die Distillationsziele.
    Verschieben vermeidet eine mehrere Gigabyte grosse zweite Kopie im
    Ergebnisordner.
    """
    files = sorted((teacher_dir / "samples").glob("denoising_samples_train_batch_*.pkl"))
    if not files:
        raise FileNotFoundError(
            f"Keine Teacher-Train-Samples unter {teacher_dir / 'samples'} gefunden."
        )
    imle_dir = data_dir / "imle" / s.subset_name
    imle_dir.mkdir(parents=True, exist_ok=True)
    for old in imle_dir.glob("*.pkl"):
        old.unlink()
    for f in files:
        shutil.move(f, imle_dir / f.name)
    print(
        f"{len(files)} Teacher-Sample-Dateien nach "
        f"{imle_dir.relative_to(ROOT)} verschoben."
    )


def report_metrics(run_dir: Path, heading: str, num_futures: int) -> None:
    """Die vom Trainer abgelegten Test-Metriken (JSON) ausgeben."""
    metrics_file = run_dir / "metrics_test.json"
    print(f"\n{heading}")
    if not metrics_file.exists():
        print(f"  Keine {metrics_file.name} unter {run_dir.relative_to(ROOT)} -- "
              "Auswertung mit aktuellem Code erneut laufen lassen.")
        return
    m = json.loads(metrics_file.read_text())
    coverage = ""
    if "num_context_slots" in m:
        coverage = (
            f", {m['num_context_slots']} Kontext-Slots, "
            f"{m.get('num_prediction_slots', m['num_context_slots'])} "
            f"Prediction-Slots, "
            f"{m.get('num_context_only_slots', 0)} nicht strikt, "
            f"{m.get('num_partial_context_slots', 0)} mit Kurz-Historie, "
            f"{m.get('num_partial_future_prediction_slots', 0)} mit "
            f"Teilzukunft, "
            f"{m.get('num_unobserved_future_prediction_slots', 0)} ohne "
            f"beobachtete Zukunft, "
            f"{m.get('num_target_scenes', m.get('num_scenes', '?'))} "
            f"strikte Zielszenen"
        )
    print(
        f"(Meter; min = beste der {num_futures} Vorhersagen, "
        f"{m['num_trajs']} strikte Target-Slots{coverage})"
    )
    for index, (h, ade, fde) in enumerate(
        zip(m["horizons_s"], m["ADE_min"], m["FDE_min"])
    ):
        joint = ""
        if "JADE_min" in m and "JFDE_min" in m:
            joint = (
                f"   JADE_min: {m['JADE_min'][index]:.4f}"
                f"   JFDE_min: {m['JFDE_min'][index]:.4f}"
            )
        print(
            f"  strikt {h:g}s: ADE_min {ade:.4f}   "
            f"FDE_min {fde:.4f}{joint}"
        )

    observed_ade = m.get("ADE_min_observed_censored")
    observed_fde = m.get("FDE_min_observed_censored")
    observed_jade = m.get("JADE_min_observed_censored")
    observed_jfde = m.get("JFDE_min_observed_censored")
    slot_counts = m.get("num_observed_prediction_slots_by_horizon", [])
    scene_counts = m.get("num_observed_prediction_scenes_by_horizon", [])
    if observed_ade is not None and observed_fde is not None:
        print("  zensierte Horizon-Auswertung aller bis dahin beobachteten Personen:")
        for index, h in enumerate(m["horizons_s"]):
            if (
                index >= len(observed_ade)
                or observed_ade[index] is None
                or observed_fde[index] is None
            ):
                continue
            joint = ""
            if (
                observed_jade is not None
                and observed_jfde is not None
                and observed_jade[index] is not None
                and observed_jfde[index] is not None
            ):
                joint = (
                    f"   JADE_min {observed_jade[index]:.4f}"
                    f"   JFDE_min {observed_jfde[index]:.4f}"
                )
            slots = slot_counts[index] if index < len(slot_counts) else "?"
            scenes = scene_counts[index] if index < len(scene_counts) else "?"
            print(
                f"    {h:g}s: ADE_min {observed_ade[index]:.4f}   "
                f"FDE_min {observed_fde[index]:.4f}{joint}   "
                f"({slots} Slots/{scenes} Szenen)"
            )


def plot_predictions(
    s: ExperimentSettings,
    samples_dir: Path,
    pattern: str,
    out_png: Path,
    title: str,
) -> None:
    """Beispielbild: Vergangenheit, echte Zukunft, alle K Vorhersagen.

    Ein gemeinsamer bester Modus pro Szene wird orange hervorgehoben. Alle
    Panels verwenden dieselbe feste Korridorgeometrie in Metern; die Raumachse
    wandert daher nicht mit der jeweils dargestellten Person.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    samples = sorted(samples_dir.glob(pattern))
    if not samples:
        print(f"Keine Samples ({pattern}) unter {samples_dir} -- Bild uebersprungen.")
        return

    # Nicht blind den ersten Eval-Batch zeichnen. Gesucht wird ueber alle
    # gespeicherten Batches die dichteste Szene, deren gezeigte Personen eine
    # vollstaendige Vergangenheit und alle zwoelf Zukunftsschritte besitzen.
    ranked_batches: list[tuple[tuple[int, int], Path, dict]] = []
    for sample_path in samples:
        with open(sample_path, "rb") as handle:
            candidate = pickle.load(handle)
        candidate_past = np.asarray(
            candidate["past_traj_original_scale"]
        )[..., :2]
        candidate_future = np.asarray(
            candidate["fut_traj_original_scale"]
        )
        agent_shape = candidate_past.shape[:2]
        candidate_prediction = np.asarray(
            candidate.get(
                "prediction_mask",
                candidate.get(
                    "context_mask", np.ones(agent_shape, dtype=bool)
                ),
            ),
            dtype=bool,
        )
        candidate_past_valid = np.asarray(
            candidate.get(
                "past_valid_mask",
                np.ones(candidate_past.shape[:3], dtype=bool),
            ),
            dtype=bool,
        )
        candidate_future_valid = np.asarray(
            candidate.get(
                "future_valid_mask",
                np.repeat(
                    candidate_prediction[..., None],
                    candidate_future.shape[-2],
                    axis=-1,
                ),
            ),
            dtype=bool,
        )
        strict = (
            candidate_prediction
            & candidate_past_valid.all(axis=-1)
            & candidate_future_valid.all(axis=-1)
        )
        strict_counts = strict.sum(axis=-1)
        rank = (
            int(strict_counts.max()) if strict_counts.size else 0,
            int((strict_counts > 0).sum()),
        )
        ranked_batches.append((rank, sample_path, candidate))
    _, selected_sample, data = max(
        ranked_batches, key=lambda item: (item[0], str(item[1]))
    )

    # Neue Samples sind [B,A,...] mit Padding. Fuer dieses qualitative Bild
    # werden nur streng vergleichbare Personen mit kompletter Beobachtung und
    # kompletter Zukunft gezeichnet. Zensierte/partielle Slots bleiben in den
    # separaten quantitativen Metriken enthalten.
    past_ba = np.asarray(data["past_traj_original_scale"])[..., :2]
    fut_rel_ba = np.asarray(data["fut_traj_original_scale"])
    pred_rel_bka = np.asarray(data["y_pred_data"])
    if pred_rel_bka.ndim != 5:
        raise ValueError(
            "y_pred_data muss die Form [B,K,A,F,2] haben; "
            f"erhalten: {pred_rel_bka.shape}"
        )

    expected_agent_shape = past_ba.shape[:2]
    context_mask = np.asarray(
        data.get("context_mask", np.ones(expected_agent_shape, dtype=bool)),
        dtype=bool,
    )
    prediction_mask = np.asarray(
        data.get("prediction_mask", context_mask), dtype=bool
    )
    target_mask = np.asarray(
        data.get("target_mask", prediction_mask), dtype=bool
    )
    past_valid_mask = np.asarray(
        data.get(
            "past_valid_mask",
            np.ones(past_ba.shape[:3], dtype=bool),
        ),
        dtype=bool,
    )
    future_valid_mask = np.asarray(
        data.get(
            "future_valid_mask",
            np.repeat(target_mask[..., None], fut_rel_ba.shape[-2], axis=-1),
        ),
        dtype=bool,
    )
    for name, mask in (
        ("context_mask", context_mask),
        ("prediction_mask", prediction_mask),
        ("target_mask", target_mask),
    ):
        if mask.shape != expected_agent_shape:
            raise ValueError(
                f"{name} muss [B,A] entsprechen; erhalten: {mask.shape} "
                f"für {expected_agent_shape}"
            )
    if past_valid_mask.shape != past_ba.shape[:3]:
        raise ValueError(
            "past_valid_mask muss [B,A,P] entsprechen; "
            f"erhalten: {past_valid_mask.shape}"
        )
    if future_valid_mask.shape != fut_rel_ba.shape[:3]:
        raise ValueError(
            "future_valid_mask muss [B,A,F] entsprechen; "
            f"erhalten: {future_valid_mask.shape}"
        )
    if np.any(prediction_mask & ~context_mask):
        raise ValueError("prediction_mask muss Teilmenge von context_mask sein")
    if np.any(target_mask & ~prediction_mask):
        raise ValueError("target_mask muss Teilmenge von prediction_mask sein")

    strict_mask = (
        prediction_mask
        & past_valid_mask.all(axis=-1)
        & future_valid_mask.all(axis=-1)
    )
    visible_indices = np.argwhere(strict_mask)
    if len(visible_indices) == 0:
        print(
            f"Keine Agenten mit vollstaendiger Zukunft im Sample "
            f"{selected_sample} -- "
            "Bild uebersprungen."
        )
        return

    agent_ids_ba = np.asarray(
        data.get(
            "agent_ids",
            np.broadcast_to(np.arange(past_ba.shape[1]), past_ba.shape[:2]),
        )
    )
    if agent_ids_ba.shape != expected_agent_shape:
        raise ValueError(
            f"agent_ids muss [B,A] entsprechen; erhalten: {agent_ids_ba.shape}"
        )

    # Ein MoFlow-Modus k ist eine gekoppelte Zukunft der gesamten Szene. Daher
    # wird auch für die Darstellung genau ein gemeinsames bestes k je Szene
    # gewählt, nicht nachträglich ein anderes k pro Person.
    best_by_scene: dict[int, int] = {}
    joint_ade_by_scene: dict[int, float | None] = {}
    for batch_index in range(past_ba.shape[0]):
        scene_prediction = strict_mask[batch_index]
        valid = (
            future_valid_mask[batch_index]
            & scene_prediction[:, None]
        )
        if not valid.any():
            best_by_scene[batch_index] = 0
            joint_ade_by_scene[batch_index] = None
            continue
        anchor = past_ba[batch_index, :, -1]
        future_abs = fut_rel_ba[batch_index] + anchor[:, None]
        prediction_abs = (
            pred_rel_bka[batch_index] + anchor[None, :, None]
        )
        distances = np.linalg.norm(
            prediction_abs - future_abs[None], axis=-1
        )
        mode_ade = (distances * valid[None]).sum(axis=(1, 2)) / valid.sum()
        best_mode = int(np.argmin(mode_ade))
        best_by_scene[batch_index] = best_mode
        joint_ade_by_scene[batch_index] = float(mode_ade[best_mode])

    # Ein Panel ist eine vollständige Szene, nicht eine einzelne Person. So
    # bleibt sichtbar, dass derselbe Modusindex k alle Agenten gemeinsam
    # bewegt. Ein gespeicherter Eval-Batch enthält standardmäßig zwei Szenen.
    strict_counts = strict_mask.sum(axis=1)
    scene_indices = np.flatnonzero(strict_counts > 0)
    scene_indices = scene_indices[
        np.argsort(strict_counts[scene_indices])[::-1]
    ][:3]
    cols = min(2, len(scene_indices))
    rows = -(-len(scene_indices) // cols)
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(7.2 * cols, 5.6 * rows),
        squeeze=False,
        dpi=s.plot_dpi,
    )

    axis_points: list[np.ndarray] = []
    for batch_index in scene_indices:
        for agent_index in np.flatnonzero(strict_mask[batch_index]):
            anchor = past_ba[batch_index, agent_index, -1]
            axis_points.append(
                past_ba[batch_index, agent_index][
                    past_valid_mask[batch_index, agent_index]
                ]
            )
            axis_points.append(
                (
                    pred_rel_bka[batch_index, :, agent_index]
                    + anchor[None, None]
                ).reshape(-1, 2)
            )
            valid_future = future_valid_mask[batch_index, agent_index]
            if valid_future.any():
                axis_points.append(
                    fut_rel_ba[batch_index, agent_index][valid_future]
                    + anchor
                )
    geometry = DATASET_PROFILES[s.dataset].geometry
    if geometry is not None:
        x_min, x_max, y_min, y_max = geometry.view_bounds_m
    else:
        all_axis_points = np.concatenate(axis_points, axis=0)
        xy_min = all_axis_points.min(axis=0)
        xy_max = all_axis_points.max(axis=0)
        span = np.maximum(xy_max - xy_min, 0.5)
        margin = np.maximum(0.05 * span, 0.1)
        x_min, y_min = xy_min - margin
        x_max, y_max = xy_max + margin

    for ax, batch_index in zip(axes.flat, scene_indices):
        active_agents = np.flatnonzero(strict_mask[batch_index])
        best_mode = best_by_scene[int(batch_index)]
        label_positions = set(
            np.unique(
                np.linspace(
                    0,
                    len(active_agents) - 1,
                    min(s.num_example_agents, len(active_agents)),
                ).astype(int)
            ).tolist()
        )
        for local_index, agent_index in enumerate(active_agents):
            anchor = past_ba[batch_index, agent_index, -1]
            valid_past = past_valid_mask[batch_index, agent_index]
            valid_future = future_valid_mask[batch_index, agent_index]
            past = past_ba[batch_index, agent_index][valid_past]
            future = (
                fut_rel_ba[batch_index, agent_index][valid_future]
                + anchor
            )
            prediction = (
                pred_rel_bka[batch_index, :, agent_index]
                + anchor[None, None]
            )
            for mode_index in range(prediction.shape[0]):
                ax.plot(
                    *prediction[mode_index].T,
                    color="tab:blue",
                    alpha=0.055,
                    lw=0.65,
                    zorder=2,
                )
            ax.plot(
                *prediction[best_mode].T,
                color="tab:orange",
                alpha=0.8,
                lw=1.45,
                zorder=4,
            )
            ax.plot(
                *past.T,
                "o-",
                color="black",
                ms=2.6,
                lw=1.25,
                alpha=0.82,
                zorder=5,
            )
            if len(future):
                ax.plot(
                    *future.T,
                    "o-",
                    color="tab:green",
                    ms=2.5,
                    lw=1.25,
                    alpha=0.8,
                    zorder=5,
                )
            anchor_color = (
                "tab:green"
                if target_mask[batch_index, agent_index]
                else "tab:purple"
            )
            ax.scatter(
                *anchor,
                s=24,
                color=anchor_color,
                edgecolor="white",
                linewidth=0.45,
                zorder=7,
            )
            if local_index in label_positions:
                ax.annotate(
                    str(int(agent_ids_ba[batch_index, agent_index])),
                    xy=anchor,
                    xytext=(3, 3),
                    textcoords="offset points",
                    fontsize=7,
                    color="0.2",
                    zorder=8,
                )

        joint_ade = joint_ade_by_scene[int(batch_index)]
        joint_text = (
            "ohne GT"
            if joint_ade is None
            else f"joint ADE {joint_ade:.2f} m"
        )
        strict_count = int(target_mask[batch_index, active_agents].sum())
        short_count = int(
            (
                ~past_valid_mask[batch_index, active_agents].all(axis=-1)
            ).sum()
        )
        future_any = future_valid_mask[
            batch_index, active_agents
        ].any(axis=-1)
        future_full = future_valid_mask[
            batch_index, active_agents
        ].all(axis=-1)
        partial_future_count = int((future_any & ~future_full).sum())
        no_future_count = int((~future_any).sum())
        ax.set_title(
            f"Szene {int(batch_index)}: {len(active_agents)} Personen, "
            f"{strict_count} strikt, {short_count} Kurz-Historien\n"
            f"{partial_future_count} Teilzukünfte, {no_future_count} ohne GT; "
            f"gemeinsames k={best_mode} ({joint_text})"
        )
        if geometry is not None:
            ax.plot(
                [geometry.wall_x_min_m, geometry.wall_x_max_m],
                [geometry.wall_y_min_m, geometry.wall_y_min_m],
                color="0.35",
                lw=2.5,
                zorder=1,
            )
            ax.plot(
                [geometry.wall_x_min_m, geometry.wall_x_max_m],
                [geometry.wall_y_max_m, geometry.wall_y_max_m],
                color="0.35",
                lw=2.5,
                zorder=1,
            )
        # ``adjustable='box'`` hält sowohl den Metermaßstab als auch die
        # expliziten Korridorgrenzen fest. Bei ``datalim`` dürfte Matplotlib
        # dagegen eine gesetzte Grenze verändern.
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.grid(alpha=0.3)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
    for ax in axes.flat[len(scene_indices):]:
        ax.axis("off")

    handles = [
        plt.Line2D([], [], color="black", marker="o",
                   label=f"Past ({(s.obs_len - 1) * s.target_dt:g} s)"),
        plt.Line2D([], [], color="tab:green", marker="o",
                   label="beobachtete GT"),
        plt.Line2D(
            [], [], color="tab:blue", alpha=0.6,
            label=f"{pred_rel_bka.shape[1]} Szenenmodi",
        ),
        plt.Line2D(
            [], [], color="tab:orange", marker="o",
            label="gemeinsames bestes k",
        ),
        plt.Line2D(
            [], [], color="tab:purple", marker="o", linestyle="None",
            label="nicht-strikter Anker",
        ),
        plt.Line2D([], [], color="0.35", lw=2.5, label="Korridorwand"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    fig.suptitle(
        f"{title}\n"
        "Strikte dichte Szene: nur vollstaendige Beobachtung + 12 Zukunftsschritte",
        fontsize=15,
    )
    fig.tight_layout(rect=(0, 0.14, 1, 0.95))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    display_path = (
        out_png.relative_to(ROOT)
        if out_png.is_relative_to(ROOT)
        else out_png
    )
    print(f"Beispielbild geschrieben: {display_path}")


def print_config(s: ExperimentSettings) -> None:
    """Uebersicht der wichtigsten harten Werte vor dem Start ausgeben."""
    profile = DATASET_PROFILES[s.dataset]
    fps_raw = profile.fps_raw
    print("=" * 60)
    raw_rate = f"{fps_raw:g} fps" if not profile.fps_by_recording else "/".join(
        f"{rate:g}" for rate in sorted(set(profile.fps_by_recording.values()))
    ) + " fps je Aufnahme"
    print(f"Datensatz        : {s.dataset} ({s.subset_name}), Rohdaten {raw_rate}")
    print(f"Ziel-Abtastrate  : {1 / s.target_dt:g} Hz ({s.target_dt:g} s/Schritt)")
    print(
        f"Beobachtung      : {s.obs_len} Punkte "
        f"({(s.obs_len - 1) * s.target_dt:g} s Spannweite)"
    )
    print(
        f"Vorhersage       : {s.pred_len} Schritte "
        f"({s.pred_len * s.target_dt:g} s), "
        f"{s.num_futures} gekoppelte Szenenmodi"
    )
    print(
        f"Decoder          : {s.motion_decoder_name} "
        f"(Interaktionsradius {s.ar_social_radius_m:g} m, "
        f"hierarchisch={s.ar_hierarchical_local_residual}, "
        f"TTC={s.ar_ttc_pair_features})"
    )
    print(
        f"Modus-Loss       : {s.teacher_scene_loss_weight:.0%} Szene / "
        f"{1 - s.teacher_scene_loss_weight:.0%} Agent, "
        f"Diversity T/S {s.teacher_diversity_weight:g}/"
        f"{s.student_diversity_weight:g}"
    )
    print(
        f"Kollisionen      : Radius {s.collision_radius_m:g} m, "
        f"Gewicht Teacher/Student "
        f"{s.teacher_collision_weight:g}/{s.student_collision_weight:g}"
    )
    print(
        f"Teacher-Training : {s.epochs} Epochen, "
        f"{s.batch_size} Szenen/Batch, LR {s.init_lr:g}"
    )
    print(f"Student-Training : {s.student_epochs} Epochen, Batchgroesse {s.student_batch_size}, "
          f"LR {s.student_lr:g}")
    print(f"Ausgabe          : {s.out_dir} (Beispielbilder mit {s.num_example_agents} "
          f"Personen, {s.plot_dpi} dpi)")
    print("=" * 60)


def main(settings: ExperimentSettings | None = None) -> None:
    """Kompletten Durchlauf ausfuehren.

    ``settings`` erlaubt Aufrufern (z. B. ``scripts/run_experiment.py``), die
    Einstellungen zu ueberschreiben; ohne Argument gilt das ``EXPERIMENT``
    oben in dieser Datei.
    """
    s = settings if settings is not None else EXPERIMENT
    print_config(s)
    out_root = ROOT / s.out_dir
    out_root.mkdir(parents=True, exist_ok=True)

    data_dir = prepare_data(s)

    # ---- Teacher ----
    if s.run_training:
        cfg_path = write_model_cfg(s, out_root, template="cor_fm")
        _run(teacher_cmd(s, cfg_path, data_dir))

    teacher_dir = find_run_dir(out_root, f"cor_fm_{s.subset_name}", s.exp_name)
    print(f"Teacher-Lauf: {teacher_dir.relative_to(ROOT)}")
    write_run_manifest(teacher_dir, data_dir, s.subset_name, trained=s.run_training)

    if s.run_eval:
        evaluate_teacher(s, teacher_dir, data_dir)

    report_metrics(
        teacher_dir,
        f"Teacher (Flow Matching, {s.sampling_steps} Solver-Schritte) -- Test-Split:",
        s.num_futures,
    )
    plot_predictions(
        s,
        teacher_dir / "samples", "denoising_samples_test_batch_*.pkl",
        out_root / f"vorhersagen_{s.exp_name}_teacher.png",
        f"Teacher-Vorhersagen ({s.subset_name}, Test-Split)",
    )

    # ---- Student (IMLE-Distillation) ----
    if s.run_student:
        evaluate_teacher(s, teacher_dir, data_dir, on_train=True)
        stage_teacher_samples_for_student(s, teacher_dir, data_dir)

        student_cfg = write_model_cfg(s, out_root, template="imle")
        _run(student_cmd(s, student_cfg, data_dir, teacher_dir))

        student_dir = find_run_dir(
            out_root, f"imle_{s.subset_name}", f"{s.exp_name}_student"
        )
        print(f"Student-Lauf: {student_dir.relative_to(ROOT)}")
        write_run_manifest(student_dir, data_dir, s.subset_name, trained=True)

        _run(
            student_cmd(s, student_cfg, data_dir, teacher_dir)
            + [
                "--eval",
                "--save_samples",
                "--max_saved_sample_batches",
                s.max_saved_sample_batches,
            ]
        )

        report_metrics(
            student_dir,
            "Student (IMLE, 1 Schritt) -- Test-Split:",
            s.num_futures,
        )
        plot_predictions(
            s,
            student_dir / "samples", "imle_samples_test_batch_*.pkl",
            out_root / f"vorhersagen_{s.exp_name}_student.png",
            f"Student-Vorhersagen ({s.subset_name}, Test-Split, ein Schritt)",
        )


if __name__ == "__main__":
    main()
