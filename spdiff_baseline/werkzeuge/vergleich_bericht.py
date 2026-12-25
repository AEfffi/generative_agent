"""Bericht zum fairen Vergleich SPDiff v1 / v2a / v2b (Teile A bis D).

    .venv/bin/python -m spdiff_baseline.werkzeuge.vergleich_bericht

Liest aus dem Ausgabeordner von ``spdiff_baseline.werkzeuge.vergleich`` (``genauigkeit/``, ``entscheidung.json``,
``pruefmasse/``, ``reproduktion.json``) und schreibt ``ERGEBNIS.md`` und ``vergleich.json`` daneben. Fehlt etwas,
steht „vorläufig“ oben und der Teil fehlt oder ist unvollständig.

* **Teil A:** Entscheidung v2a gegen v2b, unverändert aus ``entscheidung.json``.
* **Teil B:** Genauigkeit auf dem ganzen val-Split (strenge Kohorte ``target_mask``), alle mit K = 20 und Seed 42;
  dazu v1 mit 50 Schritten aus dem Cluster-Vergleich vom 27.10.2026 (Stand Kapitel, gleicher Fingerabdruck).
  Unterschiede v2 − v1 (20 Schritte) gepaart über dieselben Szenen, Bereich aus Zeitblöcken von 8 s.
* **Teil C:** Prüfmaße auf der Kohorte der Ausdünnung (Stufe 0, Messung A) mit denselben Maßen und demselben
  Bootstrap wie ``model_comparison.thinning_report``. Gepaarte Unterschiede v2 − v1 (20 Schritte): bei Mitteln und
  Anteilen das Mittel der Unterschiede, bei Medianen der Unterschied der Mediane in jeder Bootstrap-Ziehung.
* **Teil D:** Gegenproben (Fingerabdruck, Cluster, Reproduktion, Entfernen gegen Maske, gleiche Checkpoints).

Die Kohorten von Teil B und Teil C sind verschieden und werden nie gemischt. Wertende Sätze stehen nur in einer
von Hand geschriebenen ``notiz.md`` im Ausgabeordner, falls vorhanden.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from model_comparison.thinning_report import MEASURES, OPPOSING, Blocks, cell, de, load
from model_comparison.worldbuilder.metrics import BOOTSTRAP_DRAWS
from spdiff_baseline.common import project_path, write_json
from spdiff_baseline.werkzeuge.vergleich import (
    AUSDUENNUNG, AUSGABE, BLOCK_BILDER, BOOTSTRAP_SEED, K, SCHRITTE, SEED, SUMMEN, VAL_FINGERABDRUCK, bereich,
    gepaart, lade_genauigkeit, rel,
)

GENAUIGKEIT = ("v1_s20", "v2a_s20", "v2b_s20")  # weitere Ordner (z. B. v2a_s50) erscheinen dahinter
PRUEF = ("v1_s50", "v1_s20", "v2a_s20", "v2b_s20")
BEZUG = "v1_s20"  # Bezug der gepaarten Unterschiede: gleiche Schrittzahl
NAMEN = {"v1": "SPDiff v1", "v2a": "SPDiff v2a", "v2b": "SPDiff v2b"}
V1_CLUSTER = "outputs/spdiff_baseline/full_seed42_server_20261027/comparison_val_9533380_20261027T082350/metrics.json"
PRUEF_MASSE = ("kontakt", "paar_kontakt", "paar_abgeschlossen", "naechster_m", "wand", "endstillstand", "tempo_rel",
               "ade_m", "fde_m")
AUFNAHME_MASSE = ("kontakt", "paar_kontakt", "wand", "ade_m")
STEMPEL_GLEICH = ("indizes", "szenen", "kontakt_m", "passage_m", "model_seed", "thin_seed", "daten_sha256", "stride",
                  "stufen", "ziehungen")


def lauf(name: str) -> tuple[str, int]:
    model, steps = name.rsplit("_s", 1)
    return model, int(steps)


def titel(name: str) -> str:
    model, steps = lauf(name)
    return f"{NAMEN.get(model, model)}, {steps} Schritte"


def reihenfolge(folder: Path, preferred: tuple[str, ...], marker: str) -> list[str]:
    names = [name for name in preferred if (folder / name / marker).exists()]
    return names + sorted(path.name for path in folder.glob("*_s*") if (path / marker).exists() and path.name not in names)


def eintrag(point: float | None, draws: np.ndarray | None) -> dict[str, Any] | None:
    if point is None:
        return None
    return {"wert": float(point), "bereich": None if draws is None else bereich(draws)}


# Teil B: Genauigkeit ----------------------------------------------------------------------------


def v1_cluster() -> dict[str, Any] | None:
    path = project_path(V1_CLUSTER)
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    spdiff = data["models"]["spdiff"]
    values, sampling = spdiff["protocols"]["all_samples"], spdiff["sampling"]
    same = (data.get("cohort_and_data_sha256") == VAL_FINGERABDRUCK and sampling["num_samples"] == K
            and sampling["seed"] == SEED and sampling["sampler"] == "ddim")
    return {"datei": rel(path), "gleiche_kohorte_und_einstellungen": same, "schritte": sampling["sampling_steps"],
            "aufrufe": sampling.get("denoiser_calls_per_scene"), "geraet": data.get("device"),
            **{key: values[key][-1] for key in SUMMEN}, "streuung_m": values["sample_spread_per_step_m"][-1]}


def teil_b(root: Path, probelauf: bool = False) -> dict[str, Any] | None:
    folder = root / "genauigkeit"
    names = reihenfolge(folder, GENAUIGKEIT, "metrics.json")
    if not names:
        return None
    runs = {name: lade_genauigkeit(folder / name, lauf(name)[1], probelauf) for name in names}
    rows = {}
    for name, (report, _) in runs.items():
        values = report["protocols"]["all_samples"]
        rows[name] = {"schritte": report["sampling"]["sampling_steps"],
                      "aufrufe": report["sampling"]["denoiser_calls_per_scene"],
                      "parameter": report["num_parameters"], **{key: values[key][-1] for key in SUMMEN},
                      "streuung_m": values["sample_spread_per_step_m"][-1],
                      "zielszenen": values["num_target_scenes"], "zielpersonen": values["num_target_slots"],
                      "checkpoint": report["checkpoint"], "checkpoint_sha256": report["checkpoint_sha256"],
                      "skalen": report.get("acceleration_scale_info"),
                      "skala_mps2": (report.get("model_config", {}).get("acceleration_scale_xy_mps2")
                                     or report.get("model_config", {}).get("acceleration_scale_mps2")),
                      "sekunden_je_szene_cpu": report["timing"]["seconds_per_scene"],
                      "ganzer_split": not report["subset_evaluation"] and report["cohort_and_data_sha256"] == VAL_FINGERABDRUCK}
    differences = {}
    if BEZUG in runs:
        for name in names:
            if name != BEZUG and lauf(name)[1] == lauf(BEZUG)[1]:
                differences[name] = {key: gepaart(runs[BEZUG][1], runs[name][1], key) for key in ("JADE_avg", "JFDE_avg")}
    return {"laeufe": rows, "v1_cluster_50": None if probelauf else v1_cluster(), "unterschiede": differences,
            "bezug": BEZUG, "fehlend": [name for name in GENAUIGKEIT if name not in runs]}


# Teil C: Prüfmaße -------------------------------------------------------------------------------


def masse(blocks: Blocks, values: dict, name: str, block: np.ndarray, pair_mask: np.ndarray,
          pair_block: np.ndarray) -> tuple[float | None, np.ndarray | None]:
    kind, source, factor, _, _ = MEASURES[name]
    if kind == "pair":
        return blocks.mean(factor * values["ausgang"][int(source)][pair_mask].astype(np.float64), pair_block[pair_mask])
    if kind == "median":
        return blocks.median(factor * values[source], block)
    return blocks.mean(factor * values[source].astype(np.float64), block)


def unterschied(blocks: Blocks, values: dict, reference: dict, name: str, block: np.ndarray, pair_mask: np.ndarray,
                pair_block: np.ndarray) -> tuple[float | None, np.ndarray | None]:
    """Gepaart: Mittel der Unterschiede je Person oder Paar; bei Medianen der Unterschied der Mediane je Ziehung."""
    kind, source, factor, _, _ = MEASURES[name]
    if kind == "median":
        point, draws = blocks.median(factor * values[source], block)
        point_ref, draws_ref = blocks.median(factor * reference[source], block)
        if point is None or point_ref is None:
            return None, None
        return point - point_ref, draws - draws_ref
    if kind == "pair":  # Ausgänge sind 0/1 (bool): erst in Kommazahlen, dann abziehen
        difference = values["ausgang"][int(source)].astype(np.float64) - reference["ausgang"][int(source)].astype(np.float64)
        return blocks.mean(factor * difference[pair_mask], pair_block[pair_mask])
    return blocks.mean(factor * (values[source].astype(np.float64) - reference[source].astype(np.float64)), block)


def teil_c(root: Path, probelauf: bool = False) -> dict[str, Any] | None:
    folder = root / "pruefmasse"
    names = reihenfolge(folder, PRUEF, "lauf_spdiff.json")
    if not names:
        return None
    reference = json.loads((project_path(AUSDUENNUNG) / "lauf_spdiff.json").read_text(encoding="utf-8"))
    loaded = {}
    for name in names:
        try:
            loaded[name] = load(folder / name)
        except SystemExit:  # noch keine fertige Szene
            continue
        stamp = loaded[name]["stamps"]["spdiff"]
        if not probelauf and (stamp["indizes"], stamp["szenen"]) != (reference["indizes"], reference["szenen"]):
            raise SystemExit(f"Prüfmaße {name}: nicht dieselben Szenen wie {AUSDUENNUNG} (Probelauf? dann --probelauf)")
        if stamp["stufen"] != [0.0] or np.any(loaded[name]["record"]["stufe"] != 0):
            raise SystemExit(f"Prüfmaße {name}: nicht nur Stufe 0")
    unfinished = [name for name in names if name not in loaded or len(loaded[name]["indices"]) != loaded[name]["planned"]]
    usable = [name for name in names if name not in unfinished]
    if not usable:
        return {"fehlend": [name for name in PRUEF if name not in names], "unfertig": unfinished, "laeufe": []}
    base = loaded[usable[0]]
    for name in usable[1:]:
        for key in STEMPEL_GLEICH:
            if loaded[name]["stamps"]["spdiff"][key] != base["stamps"]["spdiff"][key]:
                raise SystemExit(f"Prüfmaße {name}: {key} weicht von {usable[0]} ab")
        for part in ("record", "pair"):
            for key, value in base[part].items():
                if not np.array_equal(value, loaded[name][part][key]):
                    raise SystemExit(f"Prüfmaße {name}: {part}.{key} weicht von {usable[0]} ab")
    record, pair = base["record"], base["pair"]
    blocks = Blocks(base, BLOCK_BILDER, BOOTSTRAP_DRAWS, BOOTSTRAP_SEED)
    block = blocks.of(record["aufnahme"], record["start"])
    pair_block = blocks.of(pair["aufnahme"], pair["start"]) if len(pair["stufe"]) else np.zeros(0, dtype=np.int64)
    opposing = pair["art"] == OPPOSING
    values = {name: loaded[name]["values"]["spdiff"] for name in usable}
    table = {name: {measure: eintrag(*masse(blocks, values[name], measure, block, opposing, pair_block))
                    for measure in PRUEF_MASSE} for name in usable}
    for name in usable:
        table[name]["streuung_cm"] = eintrag(*blocks.mean(100.0 * values[name]["streuung_m"].astype(np.float64), block))
    differences = {}
    if BEZUG in usable:
        for name in usable:
            if name != BEZUG and lauf(name)[1] == lauf(BEZUG)[1]:
                differences[name] = {measure: eintrag(*unterschied(blocks, values[name], values[BEZUG], measure, block,
                                                                   opposing, pair_block)) for measure in PRUEF_MASSE}
                differences[name]["streuung_cm"] = eintrag(*blocks.mean(
                    100.0 * (values[name]["streuung_m"] - values[BEZUG]["streuung_m"]).astype(np.float64), block))
    recordings = {}
    for number, recording in enumerate(base["recordings"]):
        rows, pairs = record["aufnahme"] == number, (pair["aufnahme"] == number) & opposing
        recordings[recording] = {}
        for name in usable:
            entry = {}
            for measure in AUFNAHME_MASSE:
                kind, source, factor, _, _ = MEASURES[measure]
                data = values[name]["ausgang"][int(source)][pairs] if kind == "pair" else values[name][source][rows]
                entry[measure] = float(np.nanmean(factor * data.astype(np.float64))) if data.size else None
            recordings[recording][name] = entry
    checks = {}
    for name in usable:
        files = sorted((folder / name).glob("gegenprobe_*.json"))
        results = [json.loads(path.read_text(encoding="utf-8")) for path in files]
        checks[name] = {"dateien": len(files), "max_m": max((value for result in results for model in result["modelle"].values()
                                                               for value in model.values()), default=None)}
    return {"laeufe": usable, "fehlend": [name for name in PRUEF if name not in names], "unfertig": unfinished,
            "bezug": BEZUG, "tabelle": table, "unterschiede": differences, "aufnahmen": recordings,
            "masken_gegenprobe": checks, "bloecke": int(blocks.count),
            "zaehlung": {"szenen": len(np.unique(record["szene"])), "personen": int(len(record["stufe"])),
                         "gegenbegegnungen": int(opposing.sum())},
            "checkpoints": {name: loaded[name]["stamps"]["spdiff"]["checkpoints"]["spdiff"] for name in usable},
            "stempel": {name: loaded[name]["stamps"]["spdiff"]["stamp_id"] for name in usable}}


# Teil D und Bericht -----------------------------------------------------------------------------


def gleiche_checkpoints(accuracy: dict | None, checks: dict | None) -> dict[str, Any]:
    """Gleiches Modell in Teil B und C: dieselbe Checkpoint-Datei (SHA-256)."""
    if not accuracy or not checks or not checks.get("laeufe"):
        return {}
    by_model: dict[str, set[str]] = {}
    for name, row in accuracy["laeufe"].items():
        by_model.setdefault(lauf(name)[0], set()).add(row["checkpoint_sha256"])
    for name, entry in checks["checkpoints"].items():
        by_model.setdefault(lauf(name)[0], set()).add(entry["sha256"])
    return {model: len(hashes) == 1 for model, hashes in by_model.items()}


def klein(value: float) -> str:
    """Kleine Zahl in deutscher Schreibweise, z. B. 5,4·10⁻⁶."""
    if value == 0.0:
        return "0"
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa.replace('.', ',')}·10{str(int(exponent)).translate(str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'))}"


def skalen_text(accuracy: dict | None) -> str:
    """Beschleunigungsskalen aus den Checkpoints (eine Zahl für beide Achsen oder [x, y])."""
    parts = []
    for name, row in (accuracy or {}).get("laeufe", {}).items():
        scale = row.get("skala_mps2")
        if isinstance(scale, (list, tuple)):
            parts.append(f"{titel(name)}: x {de(scale[0], 4)}, y {de(scale[1], 4)} m/s²")
        elif scale is not None:
            parts.append(f"{titel(name)}: {de(scale, 4)} m/s² für beide Achsen")
    return f" Skalen: {'; '.join(parts)}." if parts else ""


def zeile_b(label: str, row: dict[str, Any]) -> str:
    return (f"| {label} | {row['schritte']} | {row['aufrufe']} | {de(row['ADE_avg'], 4)} | {de(row['FDE_avg'], 4)} | "
            f"{de(row['JADE_avg'], 4)} | {de(row['JFDE_avg'], 4)} | {de(row['streuung_m'], 3)} |")


def markdown(root: Path, summary: dict[str, Any]) -> str:
    decision, accuracy, checks, repro = (summary[key] for key in ("entscheidung", "genauigkeit", "pruefmasse", "reproduktion"))
    lines = [f"# Fairer Vergleich SPDiff v1 / v2a / v2b bei {SCHRITTE} DDIM-Schritten", ""]
    if summary["vorlaeufig"]:
        lines += [f"**VORLÄUFIG:** {summary['vorlaeufig']}", ""]
    lines += [f"Erstellt am {summary['erstellt']} mit `spdiff_baseline/werkzeuge/vergleich_bericht.py`. Nur train und val, "
              "test unberührt. Alle Modelle mit K = 20 Zukünften und Seed 42 + Datensatzindex.", "",
              "Kontakt, Gegenbegegnungen und Wand sind Prüfmaße. Die Wahl zwischen v2a und v2b fiel vorher, nur nach "
              "`JADE_avg` auf val (Teil A).", ""]
    note = root / "notiz.md"
    if note.exists():
        lines += ["## Was die Zahlen zeigen", "", note.read_text(encoding="utf-8").strip(), ""]
    lines += ["## Teil A: Entscheidung v2a gegen v2b", ""]
    if decision:
        jade = decision["jade_avg"]
        lines += [f"**{decision['gewinner']}**, geschrieben am {decision['geschrieben']}. {decision['grund']}.", "",
                  f"`JADE_avg` nach 4,8 s: v2a {de(jade['a'], 4)} m, v2b {de(jade['b'], 4)} m, v2b − v2a "
                  f"{de(jade['unterschied'], 4)} m ({de(jade['bereich'][0], 4)} bis {de(jade['bereich'][1], 4)}); "
                  "Regel und Gegenproben in `ENTSCHEIDUNG.md`.", ""]
    else:
        lines += ["Noch nicht entschieden (`entscheidung` fehlt).", ""]
    lines += ["## Teil B: Genauigkeit auf dem ganzen val-Split" if not summary["probelauf"]
              else "## Teil B: Genauigkeit (Probelauf: nur die ersten val-Szenen)", ""]
    if accuracy:
        first = next(iter(accuracy["laeufe"].values()))
        lines += [f"Kohorte: strenge `target_mask`, {first['zielszenen']} Szenen mit Zielpersonen, {first['zielpersonen']} "
                  "Zielpersonen; ADE/FDE je Person, JADE/JFDE je Szene gewichtet; Fehler in Metern nach 4,8 s, gemittelt "
                  "über die 20 Zukünfte. Streuung wie in `spdiff_baseline.evaluate`: Wurzel aus dem mittleren quadrierten "
                  "Abstand der 20 Zukünfte zu ihrem Mittel, nach 4,8 s.", "",
                  "| Modell | Schritte | Netzaufrufe je Szene | ADE | FDE | JADE | JFDE | Streuung [m] |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        cluster = accuracy["v1_cluster_50"]
        if cluster and cluster["gleiche_kohorte_und_einstellungen"]:
            lines.append(zeile_b("SPDiff v1, Stand Kapitel (Cluster, 27.10.2026)", cluster))
        for name, row in accuracy["laeufe"].items():
            lines.append(zeile_b(titel(name), row))
        lines += ["", "Bestes von 20 Zukünften (ORAKEL, Auswahl nach der echten Zukunft; nur zur Einordnung):", "",
                  "| Modell | minADE | minFDE | minJADE | minJFDE |", "|---|---:|---:|---:|---:|"]
        for name, row in accuracy["laeufe"].items():
            lines.append(f"| {titel(name)} | {de(row['ADE_min'], 4)} | {de(row['FDE_min'], 4)} | {de(row['JADE_min'], 4)} | "
                         f"{de(row['JFDE_min'], 4)} |")
        if accuracy["unterschiede"]:
            lines += ["", f"Gepaarte Unterschiede zu {titel(accuracy['bezug'])} (dieselben Szenen, dasselbe Startrauschen "
                          "im normierten Raum; 95-%-Bereich aus Zeitblöcken von 8 s):", "",
                      "| Modell | JADE v2 − v1 [m] | JFDE v2 − v1 [m] | je Aufnahme (JADE) |", "|---|---:|---:|---|"]
            for name, entry in accuracy["unterschiede"].items():
                jade, jfde = entry["JADE_avg"], entry["JFDE_avg"]
                per = "; ".join(f"{recording}: {de(value['unterschied'], 4)}" for recording, value in jade["aufnahmen"].items())
                lines.append(f"| {titel(name)} | {de(jade['unterschied'], 4)} ({de(jade['bereich'][0], 4)} bis "
                             f"{de(jade['bereich'][1], 4)}) | {de(jfde['unterschied'], 4)} ({de(jfde['bereich'][0], 4)} bis "
                             f"{de(jfde['bereich'][1], 4)}) | {per} |")
        if accuracy["fehlend"]:
            lines += ["", f"Noch nicht gerechnet: {', '.join(accuracy['fehlend'])}."]
        lines.append("")
    else:
        lines += ["Noch nichts gerechnet.", ""]
    lines += ["## Teil C: Prüfmaße auf der Kohorte der Ausdünnung (Stufe 0)", ""]
    if checks and checks.get("laeufe"):
        count = checks["zaehlung"]
        lines += [f"Kohorte von Messung A (volle echte Zukunft, zwei gültige letzte Punkte): {count['szenen']} Szenen, "
                  f"{count['personen']} Personen, {count['gegenbegegnungen']} Gegenbegegnungen; jede 3. val-Szene. Maße "
                  "und Bootstrap wie `model_comparison.thinning_report` (95-%-Bereich aus "
                  f"{checks['bloecke']} Zeitblöcken von 8 s). Nicht mit Teil B mischen.", "",
                  "| Maß | " + " | ".join(titel(name) for name in checks["laeufe"]) + " |",
                  "|---|" + "---:|" * len(checks["laeufe"])]
        for measure in (*PRUEF_MASSE, "streuung_cm"):
            label, digits = (("Streuung: mittlerer Abstand zweier Zukünfte [cm]", 1) if measure == "streuung_cm"
                             else (MEASURES[measure][4], MEASURES[measure][3]))
            lines.append(f"| {label} | " + " | ".join(cell(checks["tabelle"][name][measure], digits)
                                                     for name in checks["laeufe"]) + " |")
        if checks["unterschiede"]:
            names = list(checks["unterschiede"])
            lines += ["", f"Gepaarte Unterschiede zu {titel(checks['bezug'])}:", "",
                      "| Maß | " + " | ".join(f"{titel(name)} − v1" for name in names) + " |", "|---|" + "---:|" * len(names)]
            for measure in (*PRUEF_MASSE, "streuung_cm"):
                label, digits = (("Streuung: mittlerer Abstand zweier Zukünfte [cm]", 1) if measure == "streuung_cm"
                                 else (MEASURES[measure][4], MEASURES[measure][3]))
                lines.append(f"| {label} | " + " | ".join(cell(checks["unterschiede"][name][measure], digits)
                                                         for name in names) + " |")
        lines += ["", "Beide Aufnahmen getrennt (ohne Bereich):", "",
                  "| Aufnahme | Modell | Kontakt [%] | Gegenbegegnungen mit Kontakt [%] | hinter der Wand [%] | ADE [m] |",
                  "|---|---|---:|---:|---:|---:|"]
        for recording, entries in checks["aufnahmen"].items():
            for name, entry in entries.items():
                lines.append(f"| {recording} | {titel(name)} | {de(entry['kontakt'], 1)} | {de(entry['paar_kontakt'], 1)} | "
                             f"{de(entry['wand'], 2)} | {de(entry['ade_m'], 3)} |")
        if checks["unfertig"] or checks["fehlend"]:
            lines += ["", f"Noch nicht fertig: {', '.join(checks['unfertig'] + checks['fehlend'])}."]
        lines.append("")
    else:
        lines += ["Noch nichts gerechnet.", ""]
    lines += ["## Teil D: Gegenproben", ""]
    if accuracy:
        if all(row["ganzer_split"] for row in accuracy["laeufe"].values()):
            lines.append(f"- Inhalt von val: Fingerabdruck `{VAL_FINGERABDRUCK[:16]}…` in allen Läufen von Teil B, gleich "
                         "dem v1-Vergleich vom 27.10.2026. Die Pickle-Bytes lokal weichen von denen im v1-Checkpoint ab, "
                         "der Inhalt nicht; die Byte-Hashes stehen in den `metrics.json`.")
        else:
            lines.append("- Inhalt von val: nicht geprüft, Teilmenge (Probelauf).")
        lines.append("- Werte je Szene: ergeben in jedem Lauf genau die offiziellen Mittel (Selbstprüfung beim Laden).")
    if decision:
        for name, check in decision["cluster_gegenprobe"].items():
            detail = (f"Abweichung {klein(check['abweichung_m'])} m" if "abweichung_m" in check else check.get("grund", ""))
            lines.append(f"- {name} gegen den Cluster-Vergleich am Ende des Jobs: {check['stand']} ({detail}).")
    if repro:
        changed = {key: entry["geaendert"] for key, entry in repro["zaehlmasse"].items() if entry["geaendert"]}
        scope = "" if repro["vollstaendig"] else f" (teilweise: nur {repro['szenen']} Szenen gerechnet)"
        lines.append(f"- Reproduktion v1 mit 50 Schritten gegen `ausduennung_10/` (GPU){scope}: "
                     f"{'bestanden' if repro['bestanden'] else 'NICHT bestanden'}; {repro['szenen_mit_kohorte']} Szenen mit Kohorte, "
                     f"{repro['personen']} Personen, {repro['gegenbegegnungen']} Gegenbegegnungen; stetige Maße höchstens "
                     f"{klein(max(repro['stetig_max'].values()))} auseinander; "
                     + (f"an einer Schwelle gekippt: {changed}." if changed else "kein Zählmaß gekippt."))
    if checks and checks.get("laeufe"):
        for name, entry in checks["masken_gegenprobe"].items():
            lines.append(f"- {titel(name)}, Entfernen gegen Ausblenden per Maske: {entry['dateien']} Prüfszene(n), "
                         f"größte Abweichung {klein(entry['max_m'])} m." if entry["max_m"] is not None
                         else f"- {titel(name)}: keine Gegenprobe gespeichert.")
    for model, same in summary["gleiche_checkpoints"].items():
        lines.append(f"- {NAMEN.get(model, model)}: {'derselbe' if same else 'NICHT derselbe'} Checkpoint in Teil B und C.")
    lines += ["", "## Einordnung", "",
              "- v2a und v2b sind zwei Trainingspakete: v2b hat außer dem freien Rollout (Gewicht 0,05, mit Lehrplan) "
              "die halbe Batch (4 statt 8) und damit doppelt so viele Updates je Epoche bei gleicher EMA-Rate.",
              "- Ein Seed (42) je Fassung. v1 wurde mit 5 Schritten und K = 4 ausgewählt und hat keine EMA; v2 wurde mit "
              "20 Schritten und K = 8 ausgewählt und nutzt EMA-Gewichte. Die Epochen wurden auf denselben val-Daten "
              "gewählt, auf denen hier gemessen wird.",
              "- Gleiches Startrauschen gilt im normierten Raum. v1 skaliert beide Achsen mit einer Zahl, v2 jede Achse "
              "für sich; dieselbe Zufallszahl ist also physikalisch nicht dieselbe Störung." + skalen_text(accuracy),
              "- Kosten als Netzaufrufe je Szene (12 Schritte mal DDIM-Schritte). CPU-Zeiten liefen parallel zu anderen "
              "Rechnungen und sind kein Laufzeitvergleich.",
              "- Teil B (val, strenge `target_mask`) und Teil C (jede 3. Szene, Messung A) haben verschiedene Kohorten; "
              "auch die ADE von v1 unterscheidet sich deshalb leicht.", ""]
    return "\n".join(lines)


def bericht(root: Path, probelauf: bool = False) -> dict[str, Any]:
    """``probelauf``: Teilmengen zulassen, um den Ablauf zu prüfen; der Bericht ist dann oben so gekennzeichnet."""
    decision_file, repro_file = root / "entscheidung.json", root / "reproduktion.json"
    if probelauf and not repro_file.exists():
        repro_file = root / "reproduktion_teilweise.json"
    decision = json.loads(decision_file.read_text(encoding="utf-8")) if decision_file.exists() else None
    repro = json.loads(repro_file.read_text(encoding="utf-8")) if repro_file.exists() else None
    accuracy, checks = teil_b(root, probelauf), teil_c(root, probelauf)
    missing = []
    if decision is None:
        missing.append("Entscheidung")
    if accuracy is None or accuracy["fehlend"]:
        missing.append("Genauigkeit " + ", ".join(accuracy["fehlend"]) if accuracy else "Genauigkeit")
    if checks is None or checks["fehlend"] or checks["unfertig"]:
        missing.append("Prüfmaße " + ", ".join(checks["fehlend"] + checks["unfertig"]) if checks else "Prüfmaße")
    if repro is None:
        missing.append("Reproduktion")
    note = ("es fehlt: " + "; ".join(missing)) if missing else None
    if probelauf:
        note = "PROBELAUF auf Teilmengen, nur zum Prüfen des Ablaufs; keine Ergebnisse" + (f" ({note})" if note else "")
    summary = {"erstellt": datetime.now().astimezone().isoformat(timespec="seconds"), "probelauf": probelauf,
               "vorlaeufig": note, "entscheidung": decision, "genauigkeit": accuracy, "pruefmasse": checks,
               "reproduktion": repro, "gleiche_checkpoints": gleiche_checkpoints(accuracy, checks)}
    write_json(root / "vergleich.json", summary)
    (root / "ERGEBNIS.md").write_text(markdown(root, summary), encoding="utf-8")
    print(f"{rel(root / 'ERGEBNIS.md')}" + (f" – VORLÄUFIG ({note})" if note else ""), flush=True)
    return summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Bericht zum fairen Vergleich SPDiff v1 / v2a / v2b.")
    parser.add_argument("--ausgabe", default=AUSGABE)
    parser.add_argument("--probelauf", action="store_true", help="Teilmengen zulassen (nur zum Prüfen des Ablaufs)")
    args = parser.parse_args(argv)
    root = project_path(args.ausgabe)
    if not root.exists():
        raise SystemExit(f"{root} gibt es nicht")
    bericht(root, args.probelauf)


if __name__ == "__main__":
    main()
