"""Fairer Vergleich SPDiff v1 / v2a / v2b bei gleicher Schrittzahl.

Bauplan: ``docs/Gemini_Rueckfrage_SPDiff_Vergleich_2026-11-27.md``, Abschnitt 6 (nach Geminis Rückmeldung
``docs/gemini_einarbeitung_2026-11-25/vorschlaege/2026-11-27_rueckmeldung_spdiff_vergleich.md``).

    .venv/bin/python -m spdiff_baseline.werkzeuge.vergleich genauigkeit --modell v2a
    .venv/bin/python -m spdiff_baseline.werkzeuge.vergleich genauigkeit --modell v2b
    .venv/bin/python -m spdiff_baseline.werkzeuge.vergleich genauigkeit --modell v1
    .venv/bin/python -m spdiff_baseline.werkzeuge.vergleich entscheidung
    .venv/bin/python -m spdiff_baseline.werkzeuge.vergleich pruefmasse --modell v1 --schritte 50   # Reproduktion
    .venv/bin/python -m spdiff_baseline.werkzeuge.vergleich pruefmasse --modell v1
    .venv/bin/python -m spdiff_baseline.werkzeuge.vergleich pruefmasse --modell v2a
    .venv/bin/python -m spdiff_baseline.werkzeuge.vergleich pruefmasse --modell v2b
    .venv/bin/python -m spdiff_baseline.werkzeuge.vergleich reproduktion
    .venv/bin/python -m spdiff_baseline.werkzeuge.vergleich_bericht

Feste Regeln
------------
* **Auswahl:** Zwischen v2a und v2b entscheidet nur ``JADE_avg`` auf val (Festlegung 12.11.2026) nach ``regel``
  (vor dem Lauf festgelegt). ``entscheidung`` schreibt ``ENTSCHEIDUNG.md`` mit Uhrzeit; ``pruefmasse`` rechnet v2
  erst, wenn diese Datei da ist. Kontakt, Gegenbegegnungen und Wand sind Prüfmaße.
* **Gleiche Rechenmenge:** 20 DDIM-Schritte, K = 20 Zukünfte, Seed je Szene 42 + Datensatzindex, für alle Modelle
  (wie ``spdiff_baseline.compare``). v1 mit 50 Schritten nur als Reproduktionsprobe gegen die Ausdünnung.
* **Genauigkeit** (``genauigkeit``): ganzer val-Split (373 Szenen, 335 mit Zielpersonen), strenge Kohorte
  ``target_mask``, dieselben Zähler wie ``spdiff_baseline.evaluate``. Dazu die Werte je Szene: der Zuwachs der
  offiziellen Summen, also genau das, was ``JADE_avg`` mittelt (``selbstpruefung``).
* **Prüfmaße** (``pruefmasse``): ``model_comparison.thinning_run`` unverändert, nur Stufe 0 % und jede 3. val-Szene
  (125 Szenen, 116 mit Personen der Messung A). Anders sind nur der SPDiff-Checkpoint und die Schrittzahl.
* **Daten:** Die Pickle-Bytes lokal weichen von denen im v1-Checkpoint ab, der Inhalt nicht. Geprüft wird deshalb
  der Inhalts-Fingerabdruck ``cohort_and_data_sha256`` (Wert des v1-Vergleichs vom 27.10.2026) statt der
  Byte-Hashes; die Byte-Hashes werden nur festgehalten. Nur train (Normierung, Kontaktgrenze, Wände) und val; test
  bleibt unberührt.
* In ``model_comparison/`` wird nichts geändert. Ergebnisse nur unter ``--ausgabe``; nichts wird überschrieben.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from model_comparison import thinning_run
from model_comparison.run import checkpoint_path
from model_comparison.thinning_report import Blocks, de
from model_comparison.worldbuilder.metrics import BOOTSTRAP_DRAWS
from simple_social_step.data import DataSettings, build_split, loader_config, train_normalization
from spdiff_baseline.common import ROOT, file_sha256, load_checkpoint, project_path, write_json
from spdiff_baseline.evaluate import SampleMetrics, compare_normalization, fingerprint_scene, scene_iterator

FORMAT = "spdiff_vergleich/v1"
AUSGABE = "outputs/spdiff_baseline/vergleich_20schritte_20261127"
K = 20  # Zukünfte je Szene, wie in allen Vergleichen
SEED = 42  # Seed je Szene = 42 + Datensatzindex (spdiff_baseline.compare, model_comparison.thinning_run)
SAMPLER = "ddim"
SCHRITTE = 20  # gleiche Rechenmenge für alle Modelle
THREADS = 4  # für alle Läufe gleich: andere Thread-Zahlen ändern auf der CPU die Rundung in der letzten Stelle
# cohort_and_data_sha256 des v1-Vergleichs vom 27.10.2026 (Job 9533380): Inhalt des ganzen val-Splits.
VAL_FINGERABDRUCK = "21f00a1cd33416170349bea25b5ba469835861187951f7bc694c27c18e27d073"
SCHWELLE_M = 0.01  # darunter gilt v2a gegen v2b als Gleichstand (am 27.11. waren 0,005 vorgesehen)
REGEL_FESTGELEGT = "28.11.2026, vor dem Ansehen der v2-Zahlen"
SCHWELLE_GRUND = ("Etwa so stark ändert sich JADE schon durch einen anderen Trainings-Seed (Agenten-Policy auf denselben "
                  "Daten, fünf Seeds: 1,0 bis 1,7 cm). Der 95-%-Bereich erfasst nur die Auswahl der Szenen, nicht dieses "
                  "Trainingsglück, und jede Fassung hat nur einen Seed.")
BLOCK_BILDER = 20  # Zeitblöcke von 8 s, wie in der Ausdünnung
BOOTSTRAP_SEED = 42  # wie model_comparison.thinning_report
CLUSTER_TOLERANZ_M = 1e-4  # GPU gegen CPU; das Startrauschen wird in beiden Fällen auf der CPU gezogen
REPRO_STETIG = 1e-4  # Reproduktion: größte erlaubte Abweichung stetiger Maße (m bzw. Verhältnis)
REPRO_ZAEHL = 5e-4  # Reproduktion: größte erlaubte mittlere Änderung eines Zählmaßes (0,05 Prozentpunkte)
SUMMEN = ("ADE_min", "FDE_min", "ADE_avg", "FDE_avg", "JADE_min", "JFDE_min", "JADE_avg", "JFDE_avg")
MODELLE = {
    "v1": "outputs/spdiff_baseline/full_seed42_server_20261027/checkpoint_best.pt",
    "v2a": "downloads/spdiff_baseline/*_v2a_full_seed42.*/checkpoint_best.pt",
    "v2b": "downloads/spdiff_baseline/*_v2b_full_seed42.*/checkpoint_best.pt",
    # Zusatzlauf aus Neugier nach dem Einfrieren (E1 = v1), nicht Teil der Arbeit.
    "v1t": "downloads/spdiff_baseline/*_v1t_full_seed42.*/checkpoint_best.pt",
}
LAUFNAMEN = {"v2a": "v2a_full_seed42", "v2b": "v2b_full_seed42", "v1t": "v1t_full_seed42"}
FERTIG = "planned training completed"
AUSDUENNUNG = "outputs/abschluss_20261115/ausduennung_10"  # v1 mit 50 Schritten auf der GPU, Stufe 0 gespeichert
# Reproduktion: Kennungen müssen gleich sein, stetige Maße bis REPRO_STETIG, Zählmaße dürfen an einer Schwelle
# kippen (GPU gegen CPU), solange sich ihr Mittel um weniger als REPRO_ZAEHL ändert.
KENNUNGEN = ("r_stufe", "r_ziehung", "r_person", "r_zeile", "r_entfernt", "r_bleiben", "r_naechster_entfernter_m",
             "p_stufe", "p_ziehung", "p_a", "p_b", "p_art")
STETIGE = ("ade_m", "fde_m", "ade_min_m", "fde_min_m", "streuung_m", "abw_mittel_m", "abw_ende_m", "abw_max_m",
           "k_tempo_rel", "k_netto_m", "k_bogen_m", "k_naechster_m")
ZAEHLMASSE = ("kontakt", "endstillstand", "wand", "stillstand_s")
AUSGAENGE = ("kontakt", "abgeschlossen", "offen")  # wie moflow_objectives.behavior.OUTCOMES
STEMPEL_GLEICH = ("format", "gruppe", "modelle", "stride", "model_seed", "thin_seed", "kontakt_m", "passage_m",
                  "daten_sha256", "spdiff")


def rel(path: str | Path) -> str:
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def checkpoint_von(modell: str, explicit: str | None = None) -> Path:
    try:
        return checkpoint_path(explicit or MODELLE[modell])
    except ValueError as error:
        hint = f"erst abholen: bash spdiff_baseline/download_results.sh {LAUFNAMEN[modell]}, " if modell in LAUFNAMEN else ""
        raise SystemExit(f"{modell}: {error}. {hint}oder --checkpoint angeben") from None


# Genauigkeit auf dem ganzen val-Split ------------------------------------------------------------


def val_daten(payload: dict) -> tuple[DataSettings, Any, Any]:
    """val wie in ``spdiff_baseline.evaluate.main``: train setzt zuerst die Min-Max-Statistik."""
    settings = DataSettings.from_dict(payload["settings"]["data"])
    cfg = loader_config(settings)
    build_split(settings, "train", cfg)
    return settings, cfg, build_split(settings, "val", cfg)


def fingerabdruck(dataset, indices: list[int]) -> str:
    """``cohort_and_data_sha256`` wie in ``spdiff_baseline.evaluate`` und ``compare``, ohne Modell."""
    digest = hashlib.sha256()
    for _, batch in scene_iterator(dataset, indices, 4):
        fingerprint_scene(digest, batch)
    return digest.hexdigest()


def selbstpruefung(summary: dict, arrays: dict[str, np.ndarray]) -> None:
    """Die Werte je Szene ergeben genau die offiziellen Mittel (JADE/JFDE je Szene, ADE/FDE je Person)."""
    ziele = arrays["ziele"]
    szenen, personen = int((ziele > 0).sum()), int(ziele.sum())
    if szenen != summary["num_target_scenes"] or personen != summary["num_target_slots"]:
        raise RuntimeError("Zahl der Zielszenen oder Zielpersonen passt nicht zum offiziellen Zähler")
    for key in SUMMEN:
        if np.any(arrays[key][ziele == 0] != 0.0):
            raise RuntimeError(f"{key}: eine Szene ohne Zielperson trägt etwas bei")
        mean = arrays[key].sum(0) / max(szenen if key.startswith("J") else personen, 1)
        if not np.allclose(mean, summary[key], rtol=1e-10, atol=1e-12):
            raise RuntimeError(f"{key}: die Werte je Szene ergeben nicht das offizielle Mittel")


@torch.no_grad()
def genauigkeit(args) -> Path:
    path = checkpoint_von(args.modell, args.checkpoint)
    target = project_path(args.ausgabe) / "genauigkeit" / f"{args.modell}_s{args.schritte}"
    if target.exists():
        raise SystemExit(f"{target} gibt es schon; nichts überschrieben")
    torch.set_num_threads(args.num_threads)
    model, payload = load_checkpoint(path, "cpu")
    if model.training:
        raise RuntimeError("SPDiff nicht im Auswertemodus (Dropout wäre an)")
    settings, cfg, dataset = val_daten(payload)
    compare_normalization(payload["normalization"], train_normalization(cfg), args.modell)
    indices = list(range(len(dataset)))[:args.max_szenen]
    full = len(indices) == len(dataset)
    expected_digest = fingerabdruck(dataset, indices)
    if full and expected_digest != VAL_FINGERABDRUCK:
        raise SystemExit(f"Inhalt von val weicht vom v1-Vergleich ab ({expected_digest[:16]}… statt "
                         f"{VAL_FINGERABDRUCK[:16]}…)")
    print(f"[genauigkeit {args.modell}_s{args.schritte}] {rel(path)}: {len(indices)} Szenen, K = {K}, Seed {SEED} + Index; "
          f"Fingerabdruck {'gleich dem v1-Vergleich' if full else 'nicht geprüft (Probelauf)'}", flush=True)
    metrics = SampleMetrics(settings.future_frames, settings.dt, 0)
    sums = metrics.values["all_samples"].sums
    digest = hashlib.sha256()
    rows: dict[str, list] = {"index": [], "aufnahme": [], "start": [], "ziele": [], **{key: [] for key in SUMMEN}}
    seconds, began = 0.0, time.time()
    for number, (_, batch) in enumerate(scene_iterator(dataset, indices, 4)):
        fingerprint_scene(digest, batch)
        index, inputs = int(batch.meta.dataset_index[0]), batch.inputs
        before = {key: list(sums[key]) for key in SUMMEN}
        start = time.perf_counter()
        prediction = model.sample(inputs.past_position, inputs.past_valid, inputs.agent_mask,
                                  horizon=settings.future_frames, num_samples=K, seed=SEED + index,
                                  sampling_steps=args.schritte, sampler=SAMPLER)
        seconds += time.perf_counter() - start
        expected = (1, K, inputs.agent_mask.shape[1], settings.future_frames, 2)
        if tuple(prediction.shape) != expected:
            raise ValueError(f"SPDiff-Ausgabe {tuple(prediction.shape)}, erwartet {expected}")
        metrics.add(prediction.cpu(), batch.targets)
        rows["index"].append(index)
        rows["aufnahme"].append(str(batch.meta.recording_name[0]))
        rows["start"].append(int(batch.meta.start_frame[0]))
        rows["ziele"].append(int(batch.targets.target_mask.sum()))
        for key in SUMMEN:
            rows[key].append([after - old for after, old in zip(sums[key], before[key])])
        if (number + 1) % 25 == 0 or number + 1 == len(indices):
            print(f"[genauigkeit {args.modell}_s{args.schritte}] {number + 1}/{len(indices)} Szenen, "
                  f"{(time.time() - began) / 60:.1f} min", flush=True)
    if digest.hexdigest() != expected_digest:
        raise RuntimeError("Fingerabdruck der Auswertung weicht vom Fingerabdruck vorab ab")
    if not sum(rows["ziele"]):
        raise SystemExit("Unter den gewählten Szenen hat keine Zielpersonen (val beginnt mit 7 solchen Szenen); "
                         "--max-szenen größer wählen")
    protocols = metrics.summary("spdiff")
    arrays = {"index": np.asarray(rows["index"], dtype=np.int64), "aufnahme": np.asarray(rows["aufnahme"]),
              "start": np.asarray(rows["start"], dtype=np.int64), "ziele": np.asarray(rows["ziele"], dtype=np.int64),
              **{key: np.asarray(rows[key], dtype=np.float64) for key in SUMMEN}}
    selbstpruefung(protocols["all_samples"], arrays)
    data_dir = settings.path / "original" / settings.subset
    report = {
        "format": FORMAT, "erstellt": datetime.now().astimezone().isoformat(timespec="seconds"),
        "modell": args.modell, "checkpoint": rel(path), "checkpoint_sha256": file_sha256(path),
        "run_label": payload.get("run_label"), "update": payload.get("update"),
        "model_config": payload["model_config"], "acceleration_scale_info": payload.get("acceleration_scale_info"),
        "num_parameters": int(sum(parameter.numel() for parameter in model.parameters())),
        "protocols": protocols, "split": "val",
        "cohort_and_data_sha256": digest.hexdigest(), "fingerabdruck_geprueft": full,
        "num_scenes": len(indices), "full_split_num_scenes": len(dataset), "subset_evaluation": not full,
        "dataset_indices": indices,
        "sampling": {"num_samples": K, "sampling_steps": int(args.schritte), "sampler": SAMPLER, "seed": SEED,
                     "seed_rule": "seed + original dataset_index, one unpadded scene", "fixed_index": 0,
                     "denoiser_calls_per_scene": settings.future_frames * int(args.schritte),
                     "inference_scene_batch_size": 1},
        "daten_bytes": {split: {"lokal": file_sha256(data_dir / f"{settings.subset}_{split}.pkl"),
                                "checkpoint": payload.get("data_hashes", {}).get(split)} for split in ("train", "val")},
        "daten_hinweis": "Byte-Hashes nur festgehalten; geprüft wird der Inhalt (cohort_and_data_sha256).",
        "timing": {"seconds": seconds, "seconds_per_scene": seconds / len(indices),
                   "note": "CPU, nur informativ; kein Laufzeitvergleich (andere Läufe liefen gleichzeitig)"},
        "geraet": "cpu", "threads": torch.get_num_threads(), "torch": torch.__version__,
    }
    target.mkdir(parents=True)
    np.savez_compressed(target / "szenen.npz", **arrays)
    write_json(target / "metrics.json", report)
    all_samples = protocols["all_samples"]
    print(f"[genauigkeit {args.modell}_s{args.schritte}] JADE_avg 4,8 s = {all_samples['JADE_avg'][-1]:.4f} m "
          f"({all_samples['num_target_scenes']} Zielszenen) -> {rel(target)}", flush=True)
    return target


# Entscheidung v2a gegen v2b ---------------------------------------------------------------------


def lade_genauigkeit(folder: Path, schritte: int = SCHRITTE, probelauf: bool = False) -> tuple[dict, dict[str, np.ndarray]]:
    """Ergebnis von ``genauigkeit`` laden; ``probelauf`` lässt Teilmengen zu (nur für den Bericht, nie für die Wahl)."""
    if not (folder / "metrics.json").exists():
        raise SystemExit(f"{folder} fehlt: erst `genauigkeit` rechnen")
    report = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    sampling = report["sampling"]
    whole = not report["subset_evaluation"] and report["cohort_and_data_sha256"] == VAL_FINGERABDRUCK
    if ((not whole and not probelauf)
            or (sampling["num_samples"], sampling["sampling_steps"], sampling["seed"], sampling["sampler"])
            != (K, schritte, SEED, SAMPLER)):
        raise SystemExit(f"{folder}: nicht der ganze val-Split mit K = {K}, {schritte} Schritten und Seed {SEED}")
    with np.load(folder / "szenen.npz") as data:
        arrays = {key: data[key] for key in data.files}
    selbstpruefung(report["protocols"]["all_samples"], arrays)
    return report, arrays


def zeitbloecke(aufnahme: np.ndarray, start: np.ndarray) -> tuple[Blocks, np.ndarray, list[str]]:
    """Zeitblöcke von 8 s je Aufnahme wie in ``thinning_report`` (Aufnahmen in der Reihenfolge ihres Auftretens)."""
    names = list(dict.fromkeys(str(value) for value in aufnahme))
    codes = np.array([names.index(str(value)) for value in aufnahme], dtype=np.int64)
    start = np.asarray(start, dtype=np.int64)
    blocks = Blocks({"record": {"aufnahme": codes, "start": start}}, BLOCK_BILDER, BOOTSTRAP_DRAWS, BOOTSTRAP_SEED)
    return blocks, blocks.of(codes, start), names


def bereich(draws: np.ndarray) -> list[float]:
    return [float(value) for value in np.nanquantile(draws, [0.025, 0.975])]


def gepaart(first: dict[str, np.ndarray], second: dict[str, np.ndarray], key: str = "JADE_avg") -> dict[str, Any]:
    """``key`` nach 4,8 s: Mittel über die Zielszenen und gepaarter Unterschied ``second − first`` mit 95-%-Bereich."""
    for name in ("index", "aufnahme", "start", "ziele"):
        if not np.array_equal(first[name], second[name]):
            raise SystemExit(f"Die beiden Auswertungen haben verschiedene Szenen ({name})")
    mask = first["ziele"] > 0
    a, b = first[key][mask, -1], second[key][mask, -1]
    recording, start = first["aufnahme"][mask], first["start"][mask]
    blocks, block, names = zeitbloecke(recording, start)
    point, draws = blocks.mean(b - a, block)
    per_recording = {name: {"a": float(a[recording == name].mean()), "b": float(b[recording == name].mean()),
                            "unterschied": float((b - a)[recording == name].mean()),
                            "szenen": int((recording == name).sum())} for name in names}
    return {"a": float(a.mean()), "b": float(b.mean()), "unterschied": float(point), "bereich": bereich(draws),
            "bloecke": int(blocks.count), "szenen": int(mask.sum()), "aufnahmen": per_recording}


def regel(unterschied: float, interval: list[float], schwelle: float = SCHWELLE_M) -> tuple[str, str]:
    """Gewinner aus ``unterschied`` = JADE_avg(v2b) − JADE_avg(v2a) in Metern (vor dem Lauf festgelegt).

    Gleichstand, wenn der Unterschied kleiner als ``schwelle`` ist oder der 95-%-Bereich die Null einschließt; dann
    v2a (weniger Bauteile: kein freier Rollout, kürzeres Training). Sonst gewinnt die kleinere JADE_avg.
    """
    if abs(unterschied) < schwelle:
        return "v2a", f"Gleichstand: Der Unterschied liegt unter {de(schwelle * 100, 1)} cm, deshalb v2a"
    if interval[0] <= 0.0 <= interval[1]:
        return "v2a", "Gleichstand: Der 95-%-Bereich des Unterschieds schließt die Null ein, deshalb v2a"
    winner = "v2b" if unterschied < 0 else "v2a"
    return winner, (f"{winner} hat die kleinere JADE_avg; der Unterschied liegt über {de(schwelle * 100, 1)} cm "
                    "und der 95-%-Bereich schließt die Null nicht ein")


def cluster_gegenprobe(report: dict) -> dict[str, Any]:
    """Lokale JADE_avg gegen den automatischen Vergleich am Ende des Cluster-Jobs (nur bei gleichen Einstellungen)."""
    folder = project_path(report["checkpoint"]).parent
    found = sorted(folder.glob("comparison_val_*/metrics.json"))
    if not found:
        other = sorted(folder.glob("eval_val_*/metrics.json"))
        return {"stand": "nicht vergleichbar" if other else "keine Cluster-Auswertung",
                "datei": rel(other[-1]) if other else None,
                "grund": ("nur der evaluate-Zweig von cluster.job lief (K und Seed aus dem Checkpoint)" if other
                          else "im Ordner des Checkpoints liegt keine Cluster-Auswertung")}
    data = json.loads(found[-1].read_text(encoding="utf-8"))
    spdiff = data["models"]["spdiff"]
    sampling = spdiff["sampling"]
    settings = (sampling["num_samples"], sampling["sampling_steps"], sampling["seed"], sampling["sampler"])
    wanted = (K, report["sampling"]["sampling_steps"], SEED, SAMPLER)
    if settings != wanted or data.get("cohort_and_data_sha256") != report["cohort_and_data_sha256"]:
        return {"stand": "nicht vergleichbar", "datei": rel(found[-1]),
                "grund": f"Einstellungen {settings} statt {wanted} oder anderer Fingerabdruck"}
    cluster = float(spdiff["protocols"]["all_samples"]["JADE_avg"][-1])
    local = float(report["protocols"]["all_samples"]["JADE_avg"][-1])
    return {"stand": "bestätigt" if abs(cluster - local) <= CLUSTER_TOLERANZ_M else "ABWEICHUNG",
            "datei": rel(found[-1]), "cluster_m": cluster, "lokal_m": local, "abweichung_m": abs(cluster - local),
            "geraet_cluster": data.get("device")}


def laufstand(report: dict) -> dict[str, Any]:
    manifest = project_path(report["checkpoint"]).parent / "run_manifest.json"
    if not manifest.exists():
        return {"stop_reason": "run_manifest.json fehlt"}
    data = json.loads(manifest.read_text(encoding="utf-8"))
    return {key: data.get(key) for key in ("stop_reason", "best_update", "planned_updates", "acceleration_scale_info")}


def entscheidung(args) -> Path:
    root = project_path(args.ausgabe)
    target = root / "ENTSCHEIDUNG.md"
    if target.exists():
        raise SystemExit(f"{target} gibt es schon; die Entscheidung wird nicht neu geschrieben")
    reports, arrays, status, checks = {}, {}, {}, {}
    for name in ("v2a", "v2b"):
        reports[name], arrays[name] = lade_genauigkeit(root / "genauigkeit" / f"{name}_s{SCHRITTE}")
        status[name] = laufstand(reports[name])
        if status[name]["stop_reason"] != FERTIG:
            raise SystemExit(f"{name}: Training nicht vollständig ({status[name]['stop_reason']}); erst fortsetzen")
        checks[name] = cluster_gegenprobe(reports[name])
        if checks[name]["stand"] == "ABWEICHUNG":
            raise SystemExit(f"{name}: lokale JADE_avg weicht vom Cluster-Vergleich ab: {checks[name]}")
    paired = gepaart(arrays["v2a"], arrays["v2b"])
    for name, key in (("v2a", "a"), ("v2b", "b")):
        if not math.isclose(paired[key], reports[name]["protocols"]["all_samples"]["JADE_avg"][-1], rel_tol=1e-10):
            raise RuntimeError(f"{name}: JADE_avg aus den Szenen weicht vom offiziellen Wert ab")
    winner, reason = regel(paired["unterschied"], paired["bereich"])
    payload = {
        "format": FORMAT, "geschrieben": datetime.now().astimezone().isoformat(timespec="seconds"),
        "gewinner": winner, "grund": reason,
        "regel": {"mass": "JADE_avg nach 4,8 s, val, je Szene gewichtet", "schwelle_m": SCHWELLE_M,
                  "bereich": f"95 %, gepaarter Bootstrap über Zeitblöcke von {BLOCK_BILDER} Bildern "
                             f"({BOOTSTRAP_DRAWS} Ziehungen, Seed {BOOTSTRAP_SEED})",
                  "gleichstand": "v2a", "festgelegt": REGEL_FESTGELEGT, "schwelle_grund": SCHWELLE_GRUND},
        "jade_avg": paired,
        "laeufe": {name: {"checkpoint": reports[name]["checkpoint"], "checkpoint_sha256": reports[name]["checkpoint_sha256"],
                          "update": reports[name]["update"], **status[name]} for name in reports},
        "cluster_gegenprobe": checks,
        "kohorte": {"szenen": reports["v2a"]["num_scenes"], "zielszenen": paired["szenen"],
                    "zielpersonen": reports["v2a"]["protocols"]["all_samples"]["num_target_slots"],
                    "cohort_and_data_sha256": VAL_FINGERABDRUCK, "num_samples": K, "sampling_steps": SCHRITTE, "seed": SEED},
    }
    write_json(root / "entscheidung.json", payload)
    target.write_text(entscheidung_md(payload), encoding="utf-8")
    print(f"Entscheidung: {winner} ({reason}) -> {rel(target)}", flush=True)
    return target


def entscheidung_md(payload: dict) -> str:
    jade, cohort = payload["jade_avg"], payload["kohorte"]
    lines = [
        "# Entscheidung SPDiff v2a gegen v2b", "",
        f"Geschrieben am {payload['geschrieben']}. `pruefmasse` rechnet v2 erst, wenn diese Datei da ist; Kontakt, "
        "Gegenbegegnungen und Wand waren also noch nicht gerechnet.", "",
        f"**Gewinner: {payload['gewinner']}.** {payload['grund']}.", "",
        f"## Regel (festgelegt am {REGEL_FESTGELEGT})", "",
        "- Es zählt nur `JADE_avg` nach 4,8 s auf dem ganzen val-Split, je Szene gewichtet.",
        f"- Gleichstand, wenn der Unterschied unter {de(SCHWELLE_M * 100, 1)} cm liegt oder der 95-%-Bereich des "
        "gepaarten Unterschieds die Null einschließt. Bei Gleichstand gilt v2a (kein freier Rollout, kürzeres Training).",
        f"- Warum {de(SCHWELLE_M * 100, 1)} cm: {SCHWELLE_GRUND} Am 27.11. waren 0,5 cm vorgesehen.",
        f"- Bereich: gepaarter Bootstrap über Zeitblöcke von 8 s je Aufnahme ({BOOTSTRAP_DRAWS} Ziehungen, Seed "
        f"{BOOTSTRAP_SEED}), {jade['bloecke']} Blöcke.",
        "- Die Regel wählt nur zwischen v2a und v2b. Ob v2 die Fassung v1 ersetzt, entscheidet sie nicht.", "",
        "## Zahlen", "",
        "| JADE_avg nach 4,8 s [m] | v2a | v2b | v2b − v2a (95-%-Bereich) |", "|---|---:|---:|---:|",
        f"| val, {jade['szenen']} Zielszenen | {de(jade['a'], 4)} | {de(jade['b'], 4)} | {de(jade['unterschied'], 4)} "
        f"({de(jade['bereich'][0], 4)} bis {de(jade['bereich'][1], 4)}) |",
    ]
    for name, entry in jade["aufnahmen"].items():
        lines.append(f"| davon {name}, {entry['szenen']} Szenen | {de(entry['a'], 4)} | {de(entry['b'], 4)} | "
                     f"{de(entry['unterschied'], 4)} |")
    lines += ["", f"Kohorte: ganzer val-Split, {cohort['szenen']} Szenen, {cohort['zielszenen']} mit Zielpersonen, "
                  f"{cohort['zielpersonen']} Zielpersonen (strenge `target_mask`); K = {K}, {SCHRITTE} DDIM-Schritte, "
                  f"Seed {SEED} + Datensatzindex. Inhalts-Fingerabdruck `{VAL_FINGERABDRUCK[:16]}…` (gleich dem "
                  "v1-Vergleich vom 27.10.2026).", "", "## Gegenproben", ""]
    for name, check in payload["cluster_gegenprobe"].items():
        detail = (f"Cluster {de(check['cluster_m'], 5)} m, lokal {de(check['lokal_m'], 5)} m" if "cluster_m" in check
                  else check.get("grund", ""))
        lines.append(f"- {name}, Cluster-Vergleich: {check['stand']} ({detail}; `{check.get('datei')}`)")
    for name, run in payload["laeufe"].items():
        lines.append(f"- {name}, Training: {run['stop_reason']}, bestes Update {run.get('best_update')}, "
                     f"Checkpoint `{run['checkpoint']}` (SHA-256 {run['checkpoint_sha256'][:12]}…)")
    lines += ["", "## Einordnung", "",
              "- v2a und v2b sind zwei Trainingspakete, nicht nur „mit und ohne Rollout“: v2b hat die halbe Batch "
              "(4 statt 8), damit doppelt so viele Updates je Epoche bei gleicher EMA-Rate, und einen Lehrplan für den "
              "freien Rollout (Gewicht 0,05).",
              "- Ein Seed (42). Die Epoche wurde auf denselben val-Daten gewählt; das trifft beide Läufe gleich.", ""]
    return "\n".join(lines)


# Prüfmaße auf der Kohorte der Ausdünnung ---------------------------------------------------------


class PruefRunner(thinning_run.Runner):
    """``thinning_run.Runner`` mit anderem SPDiff-Checkpoint und fester Schrittzahl; sonst unverändert."""

    def __init__(self, args, checkpoint: Path, schritte: int):
        self.schritte = int(schritte)  # vor super().__init__: der Stempel ruft spdiff_options auf
        original = thinning_run.CHECKPOINTS
        thinning_run.CHECKPOINTS = {**original, "spdiff": rel(checkpoint)}
        try:
            super().__init__(args)
        finally:
            thinning_run.CHECKPOINTS = original
        model = self.suite.models["spdiff"]
        if self.paths["spdiff"] != Path(checkpoint).resolve():
            raise RuntimeError(f"Falscher SPDiff-Checkpoint geladen: {self.paths['spdiff']}")
        if model.samples != K or model.handle.training:
            raise RuntimeError("SPDiff nicht mit K = 20 im Auswertemodus geladen")
        if self.stamp["spdiff"] != self.spdiff_options(0):
            raise RuntimeError(f"Stempel zeigt andere SPDiff-Einstellungen: {self.stamp['spdiff']}")

    def spdiff_options(self, seed: int) -> dict[str, Any]:
        return {"num_samples": K, "sampling_steps": self.schritte, "sampler": SAMPLER, "seed": int(seed)}

    def check(self, number: int) -> dict:
        """Gegenprobe Entfernen gegen Maske wie in ``thinning_run``, das Ergebnis zusätzlich als Datei."""
        result = super().check(number)
        write_json(project_path(self.args.output_dir) / f"gegenprobe_{self.args.part}_{self.args.parts}.json", result)
        return result


def pruefmasse(args) -> None:
    root = project_path(args.ausgabe)
    if args.modell != "v1" and not (root / "ENTSCHEIDUNG.md").exists():
        raise SystemExit("Erst `entscheidung`: Die Prüfmaße von v2 werden erst nach der Wahl zwischen v2a und v2b gerechnet")
    checkpoint = checkpoint_von(args.modell, args.checkpoint)
    folder = root / "pruefmasse" / f"{args.modell}_s{args.schritte}"
    argv = ["--gruppe", "spdiff", "--stufen", "0", "--ziehungen", "1", "--stride", "3", "--output-dir", str(folder),
            "--teil", args.teil, "--pruefen", str(args.pruefen), "--num-threads", str(args.num_threads), "--device", "cpu"]
    if args.max_szenen:
        argv += ["--max-szenen", str(args.max_szenen)]
    original = thinning_run.Runner
    thinning_run.Runner = lambda run_args: PruefRunner(run_args, checkpoint, args.schritte)
    try:
        thinning_run.main(argv)
    finally:
        thinning_run.Runner = original


# Reproduktion: v1 mit 50 Schritten gegen die gespeicherte Ausdünnung -----------------------------


def gleich(first: Any, second: Any) -> bool:
    """Stempelwerte vergleichen; Kommazahlen (Kontaktgrenze, Passage) bis auf Rundung im letzten Bit."""
    if isinstance(first, float) and isinstance(second, float):
        return math.isclose(first, second, rel_tol=1e-12, abs_tol=0.0)
    return first == second


def stufe0(data) -> dict[str, np.ndarray]:
    """Zeilen und Paare der Stufe 0 einer Szenendatei von ``thinning_run``; Maße ohne Modellpräfix."""
    rows, pairs = data["r_stufe"] == 0, data["p_stufe"] == 0
    output = {}
    for key in data.files:
        if key == "meta" or key.endswith("|sekunden"):
            continue
        value, name = data[key], key.split("|", 1)[-1]
        if key.startswith("p_"):
            output[key] = value[pairs]
        elif key.startswith("r_"):
            output[key] = value[rows]
        elif name == "ausgang":
            output[name] = value[:, pairs]
        else:
            output[name] = value[:, rows] if value.ndim == 2 else value[rows]
    return output


def vergleiche_szene(new: dict[str, np.ndarray], old: dict[str, np.ndarray]) -> dict[str, Any]:
    """Abweichungen einer Szene: Kennungen, stetige Maße (größter Betrag), Zählmaße (Summe der Änderungen)."""
    result: dict[str, Any] = {"kennungen": [key for key in KENNUNGEN
                                            if not np.array_equal(new[key], old[key], equal_nan=True)],
                              "stetig": {}, "zaehl": {}}
    if result["kennungen"]:
        return result
    for key in STETIGE:
        a, b = new[key].astype(np.float64), old[key].astype(np.float64)
        if not np.array_equal(np.isnan(a), np.isnan(b)):
            result["stetig"][key] = math.inf
            continue
        difference = np.abs(a - b)[~np.isnan(a)]
        result["stetig"][key] = float(difference.max()) if difference.size else 0.0
    for key in ZAEHLMASSE:
        a, b = new[key].astype(np.float64), old[key].astype(np.float64)
        if not np.array_equal(np.isnan(a), np.isnan(b)):
            result["zaehl"][key] = {"summe": math.inf, "geaendert": len(a), "anzahl": len(a)}
            continue
        usable = ~np.isnan(a)
        result["zaehl"][key] = {"summe": float((a - b)[usable].sum()),
                                "geaendert": int((np.abs(a - b)[usable] > 1e-6).sum()), "anzahl": int(usable.sum())}
    opposing = new["p_art"] == thinning_run.OPPOSING
    for code, name in enumerate(AUSGAENGE):
        a, b = new["ausgang"][code, opposing].astype(np.float64), old["ausgang"][code, opposing].astype(np.float64)
        result["zaehl"][f"gegenbegegnung_{name}"] = {"summe": float((a - b).sum()),
                                                      "geaendert": int((np.abs(a - b) > 1e-6).sum()),
                                                      "anzahl": int(opposing.sum())}
    return result


def zusammenfassen(scenes: list[dict[str, Any]]) -> dict[str, Any]:
    """Ergebnis über alle Szenen; bestanden, wenn Kennungen gleich, stetige Maße bis REPRO_STETIG und die Mittel
    der Zählmaße bis REPRO_ZAEHL gleich sind (einzelnes Kippen an einer Schwelle wird gezählt, nicht verworfen)."""
    broken = [scene["index"] for scene in scenes if scene["kennungen"]]
    continuous = {key: max([scene["stetig"].get(key, 0.0) for scene in scenes if not scene["kennungen"]] or [0.0])
                  for key in STETIGE}
    counts: dict[str, dict[str, float]] = {}
    for scene in scenes:
        for key, entry in scene["zaehl"].items():
            total = counts.setdefault(key, {"summe": 0.0, "geaendert": 0, "anzahl": 0})
            for name in total:
                total[name] += entry[name]
    for entry in counts.values():
        entry["mittlere_aenderung"] = entry["summe"] / entry["anzahl"] if entry["anzahl"] else 0.0
    passed = (not broken and all(value <= REPRO_STETIG for value in continuous.values())
              and all(abs(entry["mittlere_aenderung"]) <= REPRO_ZAEHL for entry in counts.values()))
    return {"bestanden": bool(passed), "szenen_mit_anderen_kennungen": broken, "stetig_max": continuous,
            "zaehlmasse": counts, "grenzen": {"stetig": REPRO_STETIG, "zaehl_mittel": REPRO_ZAEHL}}


def reproduktion(args) -> dict[str, Any]:
    root = project_path(args.ausgabe)
    ours, stored = root / "pruefmasse" / "v1_s50", project_path(args.vorlage)
    new_stamp = json.loads((ours / "lauf_spdiff.json").read_text(encoding="utf-8"))
    old_stamp = json.loads((stored / "lauf_spdiff.json").read_text(encoding="utf-8"))
    stamp_differences = [key for key in STEMPEL_GLEICH if not gleich(new_stamp.get(key), old_stamp.get(key))]
    if new_stamp["checkpoints"]["spdiff"]["sha256"] != old_stamp["checkpoints"]["spdiff"]["sha256"]:
        stamp_differences.append("checkpoints.spdiff.sha256")
    indices = [index for index in new_stamp["indizes"] if (ours / "teile" / "spdiff" / f"szene_{index:04d}.npz").exists()]
    complete = indices == new_stamp["indizes"] == old_stamp["indizes"]
    if complete and new_stamp["szenen"] != old_stamp["szenen"]:
        stamp_differences.append("szenen")
    if not complete and not args.teilweise:
        raise SystemExit(f"Erst {len(indices)} von {len(old_stamp['indizes'])} Szenen gerechnet (oder Probelauf); "
                         "--teilweise vergleicht nur die vorhandenen")
    scenes, persons, pairs, empty = [], 0, 0, 0
    for index in indices:
        with np.load(ours / "teile" / "spdiff" / f"szene_{index:04d}.npz") as new_file, \
                np.load(stored / "teile" / "spdiff" / f"szene_{index:04d}.npz") as old_file:
            new_meta, old_meta = json.loads(str(new_file["meta"])), json.loads(str(old_file["meta"]))
            if new_meta["leer"] or old_meta["leer"]:
                if new_meta["leer"] != old_meta["leer"]:
                    scenes.append({"index": index, "kennungen": ["leer"], "stetig": {}, "zaehl": {}})
                empty += 1
                continue
            new, old = stufe0(new_file), stufe0(old_file)
        scene = vergleiche_szene(new, old)
        scene["index"] = index
        scenes.append(scene)
        persons += len(new["r_person"])
        pairs += int((new["p_art"] == thinning_run.OPPOSING).sum())
    result = {"format": FORMAT, "erstellt": datetime.now().astimezone().isoformat(timespec="seconds"),
              "neu": rel(ours), "vorlage": rel(stored), "vollstaendig": complete, "szenen": len(indices),
              "szenen_mit_kohorte": len(indices) - empty, "personen": persons, "gegenbegegnungen": pairs,
              "stempel_unterschiede": stamp_differences,
              "stempel_hinweis": "Stufen und Ziehungen unterscheiden sich gewollt; 'geraet' steht nur bei GPU-Läufen.",
              **zusammenfassen(scenes)}
    result["bestanden"] = bool(result["bestanden"] and not stamp_differences)
    name = "reproduktion.json" if complete else "reproduktion_teilweise.json"
    write_json(root / name, result)
    print(f"Reproduktion {'BESTANDEN' if result['bestanden'] else 'NICHT BESTANDEN'}: {len(indices)} Szenen "
          f"({result['szenen_mit_kohorte']} mit Kohorte), {persons} Personen, {pairs} Gegenbegegnungen; "
          f"stetig max {max(result['stetig_max'].values()):.2e}; Stempel {stamp_differences or 'gleich'} -> {rel(root / name)}",
          flush=True)
    if not result["bestanden"]:
        raise SystemExit(1)
    return result


# Befehlszeile ------------------------------------------------------------------------------------


def parse_args(argv=None):
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--ausgabe", default=AUSGABE, help="Ergebnisordner (Standard: %(default)s)")
    parser = argparse.ArgumentParser(description="Fairer Vergleich SPDiff v1 / v2a / v2b bei gleicher Schrittzahl.")
    commands = parser.add_subparsers(dest="befehl", required=True)
    accuracy = commands.add_parser("genauigkeit", parents=[common], help="ganzer val-Split, K = 20, Werte je Szene")
    accuracy.add_argument("--modell", choices=sorted(MODELLE), required=True)
    accuracy.add_argument("--schritte", type=int, default=SCHRITTE)
    accuracy.add_argument("--checkpoint", help="statt der Standardsuche in MODELLE")
    accuracy.add_argument("--max-szenen", type=int, help="nur die ersten Szenen (Probelauf, ohne Fingerabdruckprüfung)")
    accuracy.add_argument("--num-threads", type=int, default=THREADS)
    commands.add_parser("entscheidung", parents=[common], help="v2a gegen v2b nach JADE_avg, schreibt ENTSCHEIDUNG.md")
    checks = commands.add_parser("pruefmasse", parents=[common], help="Stufe 0 der Ausdünnung über thinning_run")
    checks.add_argument("--modell", choices=sorted(MODELLE), required=True)
    checks.add_argument("--schritte", type=int, default=SCHRITTE)
    checks.add_argument("--checkpoint", help="statt der Standardsuche in MODELLE")
    checks.add_argument("--teil", default="0/1", help="i/n wie in thinning_run: jede n-te Szene ab der i-ten")
    checks.add_argument("--max-szenen", type=int, help="nur die ersten Szenen (Probelauf)")
    checks.add_argument("--pruefen", type=int, default=1, help="so viele Szenen gegen das Ausblenden per Maske prüfen")
    checks.add_argument("--num-threads", type=int, default=THREADS)
    repro = commands.add_parser("reproduktion", parents=[common], help="v1 mit 50 Schritten gegen die Ausdünnung")
    repro.add_argument("--vorlage", default=AUSDUENNUNG)
    repro.add_argument("--teilweise", action="store_true", help="nur die schon gerechneten Szenen vergleichen")
    args = parser.parse_args(argv)
    if getattr(args, "schritte", 1) < 1:
        parser.error("--schritte muss positiv sein")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    {"genauigkeit": genauigkeit, "entscheidung": entscheidung, "pruefmasse": pruefmasse,
     "reproduktion": reproduktion}[args.befehl](args)


if __name__ == "__main__":
    main()
