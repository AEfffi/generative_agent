"""Bericht zu H6: Erklärung gegen Eingriff. Regeln, Bestätigungsquoten und ihre Bereiche.

    .venv/bin/python -m model_comparison.explain_report

Liest ``teile/<modell>/szene_<index>.npz`` aus ``explain_run`` und schreibt ``ERGEBNIS.md``, ``erklaerung.json``
und ``quoten.png``/``quoten.pdf``, dazu ``ERGEBNIS.tex``/``ERGEBNIS.pdf`` (LaTeX-Fassung über ``report_tex``,
abschaltbar mit ``--kein-pdf``). Ausgewertet werden nur Szenen, die für alle gewählten Modelle fertig sind.

Wann eine Erklärung als bestätigt gilt (festgelegt vor dem Rechnen, 15.11.2026)
-------------------------------------------------------------------------------
Ein *Fall* ist ein Paar aus Zielperson i und Nachbar j in einer val-Szene. Nachbarn von i sind ihre
``NEIGHBOURS`` nächsten Personen am Anker und alle Personen, mit denen i im Layout eine Begegnung hat.
Erklärt wird, wie sich die vorhergesagte Bahn von i verschiebt, gemittelt über die 12 Schritte (ein Vektor).

**Regel 1, Gradient gegen Verschieben (Größe und Richtung).** Der Gradient sagt voraus: „Wird j um δ
verschoben, verschiebt sich die Bahn von i um J·δ.“ Bestätigt, wenn die gemessene Verschiebung

* in dieselbe Richtung zeigt (höchstens ``ANGLE_DEG`` Grad daneben) und
* zwischen halb und doppelt so groß ist wie vorhergesagt (``RATIO``).

Liegen Vorhersage und Messung beide unter der Messgrenze ``FLOOR_M``, zählt der Fall nicht mit: Beide sagen
„kein Einfluss“, und kleiner lässt sich in einfacher Genauigkeit nicht messen. Ihr Anteil wird genannt. Geprüft
wird je Verschiebungsart, Richtung und Größe δ. **Reichweite** des Gradienten heißt die größte geprüfte
Verschiebung, bis zu der durchgehend mindestens ``REACH`` der Fälle bestätigt sind.

**Regel 2, Rangfolge gegen Weglassen** (und gegen Verschieben um ``RANK_SHIFT_M``). Gradient und Gewicht
sagen: „Nachbar j ist für i wichtiger als Nachbar l.“ Bestätigt, wenn der Eingriff bei j die Bahn von i auch
stärker ändert als bei l. Verglichen werden alle Nachbarpaare (j, l) derselben Zielperson. Unterscheiden sich die
beiden Wirkungen um weniger als die Messgrenze, zählt das Paar nicht mit; nennt das Verfahren für beide denselben
Wert, macht es keine Aussage (Anteil wird genannt). Raten ergäbe 50 %. Als Kontrolle steht daneben die bloße
Nähe: „Der nähere Nachbar ist wichtiger.“

Bereich in Klammern: 95 % aus dem Bootstrap über Zeitblöcke innerhalb der Aufnahmen (val hat nur zwei
Aufnahmen); dazu beide Aufnahmen getrennt und die einzelnen Seeds.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from model_comparison.explain_run import MODELS, OUTPUTS, SHIFT_KINDS
from model_comparison.report_tex import build
from model_comparison.thinning_report import STYLE, Blocks, cell, de
from simple_social_step import ROOT

FLOOR_M = 1e-5  # von Hand gesetzt: 0,01 mm; gleiche Zeilen im selben Stapel liegen höchstens etwa 0,002 mm
# auseinander (explain_repeat.py), gemessen wird immer gegen die unveränderte Zeile im selben Stapel
DISTANCE_EDGES_M = (0.0, 1.0, 2.0, 4.0, np.inf)  # Nebenrechnung: Abstand am Anker
RATIO = (0.5, 2.0)  # wie die bisherige Gegenprobe im Gradientenfenster: zwischen halb und doppelt
ANGLE_DEG = 45.0  # von Hand gesetzt
NEIGHBOURS = 6  # von Hand gesetzt: Nachbarmenge je Zielperson
RANK_SHIFT_M = 0.1  # von Hand gesetzt: Verschiebung für den Rangvergleich
REACH = 0.5  # von Hand gesetzt: Anteil bestätigter Fälle, bis zu dem der Gradient „trägt“
OPPOSING = 1  # Index von "entgegen" in moflow_objectives.behavior.KINDS
FAMILIES = [
    ("student", "MoFlow Student (aus D1)", ["student"]),
    ("teacher", "MoFlow Teacher D1 (Seeds 42, 43)", ["teacher_d1_s42", "teacher_d1_s43"]),
    ("spdiff", "SPDiff", ["spdiff"]),
    ("gru", "Social-GRU", ["gru"]),
    ("agent", "Agenten-Policy 6 m (Seeds 42–46)", [f"agent_s{seed}" for seed in (42, 43, 44, 45, 46)]),
]
KIND_LABEL = {"bahn": "ganze Bahn starr verschoben", "punkt": "nur der letzte Punkt verschoben"}
METHODS = [("gradient", "Gradient (Punktgewichte)"), ("gradient_starr", "Gradient (starre Verschiebung)"),
           ("gewicht", "Gewicht (Attention)"), ("geradeaus", "engster Abstand bei geradem Weitergehen (Kontrolle)"),
           ("naehe", "Nähe am Anker (Kontrolle)")]
EFFECTS = [("weg", "Weglassen"), ("schub", "Verschieben")]


def shift_label(value: float) -> str:
    return f"{1000 * value:g} mm".replace(".", ",") if value < 0.01 else f"{100 * value:g} cm".replace(".", ",")


# Laden ---------------------------------------------------------------------------------------

_VAL: list = []  # Einstellungen und val-Szenen, erst bei Bedarf geladen


def straight_closest(index: int, targets: np.ndarray, senders: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    """Engster Abstand [Z,S] zwischen Zielperson und Sender, wenn beide 4,8 s geradeaus weitergehen.

    Zweite Kontrolle neben der Nähe am Anker: reine Geometrie aus den beobachteten Punkten, ohne Modell.
    Geschwindigkeit aus den letzten beiden beobachteten Punkten (ohne vorletzten Punkt: Stillstand).
    """
    if not _VAL:
        import simple_social_step  # noqa: F401  richtet den Importpfad auf moflow_official ein
        from simple_social_step.data import DataSettings, _WithRecording, build_split, loader_config

        settings = DataSettings()
        _VAL.extend((settings, _WithRecording(build_split(settings, "val", loader_config(settings)))))
    settings, dataset = _VAL
    item = dataset[index]
    past = item["past_traj_original_scale"][..., :2].double().numpy()
    valid = item["past_valid_mask"].numpy().astype(bool)
    if not np.allclose(past[targets, -1], anchor, atol=1e-4):
        raise SystemExit(f"Szene {index}: Zeilen der val-Szene passen nicht zu den gespeicherten Ankern")
    velocity = np.where((valid[:, -1] & valid[:, -2])[:, None], (past[:, -1] - past[:, -2]) / settings.dt, 0.0)
    offset = past[senders, -1][None] - past[targets, -1][:, None]
    relative = velocity[senders][None] - velocity[targets][:, None]
    time = np.clip(-(offset * relative).sum(-1) / np.maximum(np.square(relative).sum(-1), 1e-12), 0.0,
                   settings.future_frames * settings.dt)
    return np.linalg.norm(offset + time[..., None] * relative, axis=-1)


def load(folder: Path, only: list[str] | None = None, need: list[str] | None = None) -> dict[str, Any]:
    stamp = json.loads((folder / "lauf.json").read_text(encoding="utf-8"))
    names = [name for name in MODELS if (folder / "teile" / name).is_dir() and (only is None or name in only)]
    if not names:
        raise SystemExit(f"Keine Modelle in {folder / 'teile'}")
    required = [name for name in names if need is None or name in need]
    indices = [index for index in stamp["indizes"]
               if all((folder / "teile" / name / f"szene_{index:04d}.npz").exists() for name in required)]
    names = [name for name in names
             if all((folder / "teile" / name / f"szene_{index:04d}.npz").exists() for index in indices)]
    pair: dict[str, list] = {key: [] for key in ("szene", "start", "aufnahme", "gruppe", "ziel", "sender", "abstand",
                                                 "rang", "begegnung", "engster")}
    values: dict[str, dict[str, list]] = {name: {} for name in names}
    seconds = {name: np.zeros(2) for name in names}
    checks = {name: {"grundlauf_m": 0.0, "null_m": 0.0} for name in names}
    checkpoints, recordings, groups, used = {}, [], 0, []
    for index in indices:
        files = {name: np.load(folder / "teile" / name / f"szene_{index:04d}.npz") for name in names}
        metas = {name: json.loads(str(data["meta"])) for name, data in files.items()}
        for name, meta in metas.items():
            if meta["stamp"] != stamp["stamp_id"]:
                raise SystemExit(f"Szene {index}, {name}: Datei gehört zu einem anderen Lauf")
            checkpoints[name] = meta["checkpoint"]
        meta = metas[names[0]]
        if meta["leer"]:
            continue
        base = files[names[0]]
        for name in names[1:]:  # alle Modelle müssen dieselben Zielpersonen und Sender haben
            for key in ("ziel", "sender"):
                if not np.array_equal(base[key], files[name][key]):
                    raise SystemExit(f"Szene {index}: {key} unterscheidet sich zwischen den Modellen")
        if meta["aufnahme"] not in recordings:
            recordings.append(meta["aufnahme"])
        targets, senders = base["ziel"], base["sender"]
        rows, columns = np.nonzero(targets[:, None] != senders[None])
        used.append(index)
        for key, value in (("szene", index), ("start", meta["start_frame"]), ("aufnahme", recordings.index(meta["aufnahme"]))):
            pair[key].append(np.full(len(rows), value))
        pair["gruppe"].append(groups + rows)
        groups += len(targets)
        pair["ziel"].append(base["ziel_id"][rows])
        pair["sender"].append(base["sender_id"][columns])
        for key, source in (("abstand", "abstand_m"), ("rang", "rang"), ("begegnung", "begegnung")):
            pair[key].append(base[source][rows, columns])
        pair["engster"].append(straight_closest(index, targets, senders, base["anker"])[rows, columns])
        for name in names:
            data = files[name]
            jacobian = np.moveaxis(data["jacobi"].astype(np.float64), (1, 3), (0, 1))[rows, columns]  # [N,O,2,P,2]
            entry = {
                "starr": jacobian.sum(axis=3), "punkt": jacobian[:, :, :, -1],  # [N,O,Δx/Δy,x/y]
                "g_punkte": np.sqrt(np.square(jacobian[:, 0]).sum(axis=(1, 2, 3))),
                "gewicht": data["gewicht"].astype(np.float64)[rows, columns].mean(-1),
                "weg": data["weg_norm"].astype(np.float64)[rows, columns],
                "schub_norm": data["schub_norm"].astype(np.float64)[rows, columns],
                **{f"schub_{output}": data[f"schub_{output}"].astype(np.float64)[rows, columns] for output in OUTPUTS},
            }
            entry["g_starr"] = np.sqrt(np.square(entry["starr"][:, 0]).sum(axis=(1, 2)))
            for key, value in entry.items():
                values[name].setdefault(key, []).append(value)
            seconds[name] += data["sekunden"]
            checks[name]["grundlauf_m"] = max(checks[name]["grundlauf_m"], float(data["grundlauf_abweichung_m"]))
            checks[name]["null_m"] = max(checks[name]["null_m"], float(data["null_m"]))
    if not pair["szene"]:
        raise SystemExit("Noch keine fertige Szene in allen Modellen")
    return {"stamp": stamp, "models": names, "indices": indices, "used": used, "recordings": recordings,
            "planned": len(stamp["indizes"]), "shifts": np.array(stamp["verschiebungen_m"]), "groups": groups,
            "pair": {key: np.concatenate(value) for key, value in pair.items()},
            "values": {name: {key: np.concatenate(value) for key, value in entries.items()}
                       for name, entries in values.items()},
            "seconds": seconds, "checks": checks, "checkpoints": checkpoints}


def restrict(data: dict[str, Any], scenes: list[int], models: list[str]) -> dict[str, Any]:
    """Dieselben Daten nur für diese Szenen und Modelle; Aufnahmen nach Namen sortiert nummeriert."""
    keep = np.isin(data["pair"]["szene"], scenes)
    names = sorted(data["recordings"])
    renumber = np.array([names.index(name) for name in data["recordings"]])
    pair = {key: value[keep] for key, value in data["pair"].items()}
    pair["aufnahme"] = renumber[pair["aufnahme"]]
    return {**data, "models": models, "used": list(scenes), "indices": list(scenes), "recordings": names, "pair": pair,
            "values": {name: {key: value[keep] for key, value in data["values"][name].items()} for name in models}}


# Regeln --------------------------------------------------------------------------------------

def rule_one(entry: dict[str, np.ndarray], shifts: np.ndarray, output: int, kind: int) -> dict[str, np.ndarray]:
    """Je Fall, Richtung und Größe [N,D,M]: bestätigt (1), nicht (0) oder unter der Messgrenze (NaN)."""
    jacobian = entry["starr" if SHIFT_KINDS[kind] == "bahn" else "punkt"][:, output]  # [N,Δx/Δy,x/y]
    predicted = np.einsum("nod,m->ndmo", jacobian, shifts)
    measured = entry[f"schub_{OUTPUTS[output]}"][:, kind]
    size_p, size_m = np.linalg.norm(predicted, axis=-1), np.linalg.norm(measured, axis=-1)
    cosine = (predicted * measured).sum(-1) / np.maximum(size_p * size_m, 1e-300)
    ratio = size_m / np.maximum(size_p, 1e-300)
    measurable = np.maximum(size_p, size_m) >= FLOOR_M
    size_ok = (ratio >= RATIO[0]) & (ratio <= RATIO[1])
    direction_ok = cosine >= np.cos(np.deg2rad(ANGLE_DEG))
    nan = np.where(measurable, 1.0, np.nan)
    return {"bestaetigt": nan * (size_ok & direction_ok), "messbar": measurable.astype(np.float64),
            "zu_klein": nan * (ratio < RATIO[0]), "zu_gross": nan * (ratio > RATIO[1]),
            "richtung": nan * (size_ok & ~direction_ok), "verhaeltnis": np.where(measurable, ratio, np.nan)}


def rule_two(score: np.ndarray, effect: np.ndarray, group: np.ndarray, member: np.ndarray):
    """Alle Nachbarpaare (j, l) je Zielperson: Vergleich [n] (1 gleich, 0 verschieden, NaN ohne Aussage) mit Zeile
    des ersten Nachbarn; dazu je Zielperson der Treffer beim wichtigsten Nachbarn und die Ratewahrscheinlichkeit."""
    usable = member & np.isfinite(score) & np.isfinite(effect)
    order = np.flatnonzero(usable)
    order = order[np.argsort(group[order], kind="stable")]
    bounds = np.flatnonzero(np.diff(group[order])) + 1
    compared, owner, state, top, chance, top_owner = [], [], [], [], [], []
    for members in np.split(order, bounds):
        if len(members) < 2:
            continue
        first, second = np.triu_indices(len(members), 1)
        d_effect = effect[members][first] - effect[members][second]
        d_score = score[members][first] - score[members][second]
        measurable, said = np.abs(d_effect) >= FLOOR_M, d_score != 0
        compared.append(np.where(measurable & said, (np.sign(d_effect) == np.sign(d_score)).astype(np.float64), np.nan))
        state.append(np.where(~measurable, 0, np.where(said, 2, 1)))  # 0 nicht messbar, 1 keine Aussage, 2 Vergleich
        owner.append(members[first])
        best = score[members] == score[members].max()
        ranked = np.sort(effect[members])
        # nur wenn der Eingriff einen wichtigsten Nachbarn messbar auszeichnet und das Verfahren genau einen nennt
        if ranked[-1] - ranked[-2] >= FLOOR_M and best.sum() == 1:
            top.append(float(np.argmax(effect[members]) == np.argmax(score[members])))
            chance.append(1.0 / len(members))
            top_owner.append(members[0])
    if not compared:
        empty = np.zeros(0)
        return empty, empty.astype(np.int64), empty.astype(np.int64), empty, empty, empty.astype(np.int64)
    return (np.concatenate(compared), np.concatenate(owner), np.concatenate(state), np.array(top), np.array(chance),
            np.array(top_owner, dtype=np.int64))


def summarize(data: dict[str, Any], blocks: Blocks) -> dict[str, Any]:
    pair, values, shifts = data["pair"], data["values"], data["shifts"]
    block = blocks.of(pair["aufnahme"], pair["start"])
    neighbour = (pair["rang"] < NEIGHBOURS) | (pair["begegnung"] >= 0)
    subsets = {"alle": neighbour, "gegen": neighbour & (pair["begegnung"] == OPPOSING),
               **{f"aufnahme_{number}": neighbour & (pair["aufnahme"] == number) for number in range(len(data["recordings"]))},
               **{f"abstand_{number}": neighbour & (pair["abstand"] >= low) & (pair["abstand"] < high)
                  for number, (low, high) in enumerate(zip(DISTANCE_EDGES_M[:-1], DISTANCE_EDGES_M[1:]))}}
    level = int(np.argmin(np.abs(shifts - RANK_SHIFT_M)))
    families = []
    for key, label, members in FAMILIES:  # fehlen Seeds, steht im Namen, welche gerechnet sind
        present = [member for member in members if member in values]
        if present:
            families.append((key, label if present == members else f"{label.split(' (')[0]} (nur {', '.join(present)})", present))

    def family_entry(members: list[str], compute) -> dict[str, Any] | None:
        results = [compute(model) for model in members]
        if any(point is None for point, _ in results):
            return None
        points = [point for point, _ in results]
        draws = np.mean([draw for _, draw in results], axis=0)
        return {"wert": float(np.mean(points)), "bereich": [float(v) for v in np.nanquantile(draws, [0.025, 0.975])],
                "seeds": [float(point) for point in points] if len(points) > 1 else None}

    result: dict[str, Any] = {"familien": [(key, label) for key, label, _ in families], "regel1": {}, "regel2": {},
                              "groessen": {}, "rang_verschiebung_m": float(shifts[level])}
    directions = values[data["models"][0]]["schub_norm"].shape[2]
    tests = {name: {(output, kind): rule_one(entry, shifts, output, kind) for output in range(len(OUTPUTS))
                    for kind in range(len(SHIFT_KINDS))} for name, entry in values.items()}
    for subset, mask in subsets.items():
        owner = np.repeat(block[mask], directions)
        for output, output_name in enumerate(OUTPUTS):
            if subset != "alle" and output:
                continue
            for kind, kind_name in enumerate(SHIFT_KINDS):
                table: dict[str, Any] = {}
                for key, _, members in families:
                    rows = {"bestaetigt": [], "messbar": [], "zu_klein": [], "zu_gross": [], "richtung": []}
                    for step in range(len(shifts)):
                        for field in rows:
                            factor = 100.0
                            compute = lambda model: blocks.mean(
                                factor * tests[model][(output, kind)][field][mask][:, :, step].ravel(), owner)
                            rows[field].append(family_entry(members, compute))
                    reach = None  # größte Verschiebung, bis zu der durchgehend mindestens REACH bestätigt sind
                    for step, entry in enumerate(rows["bestaetigt"]):
                        if entry is None or entry["wert"] < 100 * REACH:
                            break
                        reach = float(shifts[step])
                    table[key] = {**rows, "reichweite_m": reach}
                result["regel1"][f"{subset}|{output_name}|{kind_name}"] = table
    scores = {"gradient": lambda entry: entry["g_punkte"], "gradient_starr": lambda entry: entry["g_starr"],
              "gewicht": lambda entry: entry["gewicht"], "naehe": lambda entry: -pair["abstand"],
              "geradeaus": lambda entry: -pair["engster"]}
    effects = {"weg": lambda entry: entry["weg"],
               "schub": lambda entry: np.sqrt(np.square(entry["schub_norm"][:, 0, :, level]).mean(-1))}
    for subset, mask in subsets.items():
        if subset.startswith("abstand_"):
            continue  # die Rangfolge vergleicht Nachbarn derselben Zielperson, nicht Abstandsklassen
        for effect_key, effect in effects.items():
            for method, score in scores.items():
                compared = {name: rule_two(score(entry), effect(entry), pair["gruppe"], mask)
                            for name, entry in values.items()}
                table = {}
                for key, _, members in families:
                    table[key] = {
                        "paar": family_entry(members, lambda model: blocks.mean(100 * compared[model][0], block[compared[model][1]])),
                        "keine_aussage": family_entry(members, lambda model: blocks.mean(
                            100.0 * (compared[model][2][compared[model][2] > 0] == 1), block[compared[model][1]][compared[model][2] > 0])),
                        "top": family_entry(members, lambda model: blocks.mean(100 * compared[model][3], block[compared[model][5]])),
                        "top_zufall": float(np.mean([100 * compared[model][4].mean() if len(compared[model][4]) else np.nan
                                                     for model in members])),
                        "vergleiche": int(np.mean([np.isfinite(compared[model][0]).sum() for model in members])),
                        "zielpersonen": int(np.mean([len(compared[model][3]) for model in members])),
                    }
                result["regel2"][f"{subset}|{effect_key}|{method}"] = table
    for key, _, members in families:  # Größenordnungen: wie stark wirkt ein Nachbar überhaupt?
        mask = subsets["alle"]
        result["groessen"][key] = {
            "weg_median_cm": float(np.mean([100 * np.nanmedian(values[m]["weg"][mask]) for m in members])),
            # alle gerechneten Paare, nicht nur die Nachbarmenge: wie weit reicht das Weglassen?
            "weg_nach_abstand_cm": [float(np.mean([100 * np.nanmedian(values[m]["weg"][(pair["abstand"] >= low)
                                                                                      & (pair["abstand"] < high)])
                                                   for m in members]))
                                    for low, high in zip(DISTANCE_EDGES_M[:-1], DISTANCE_EDGES_M[1:])],
            "weg_q90_cm": float(np.mean([100 * np.nanquantile(values[m]["weg"][mask], 0.9) for m in members])),
            "schub_median_mm": float(np.mean([1000 * np.nanmedian(effects["schub"](values[m])[mask]) for m in members])),
            "kopplung_bahn": float(np.mean([np.nanmedian(values[m]["g_starr"][mask]) / np.sqrt(2) for m in members])),
            "kopplung_punkt": float(np.mean([np.nanmedian(np.sqrt(np.square(values[m]["punkt"][:, 0]).sum((1, 2)))[mask])
                                             / np.sqrt(2) for m in members])),
        }
    result["umfang"] = {
        "szenen": len(data["used"]), "zielpersonen": int(len(np.unique(pair["gruppe"][neighbour]))),
        "faelle": int(neighbour.sum()), "gegenbegegnungen": int(subsets["gegen"].sum()),
        "abstand_median_m": float(np.median(pair["abstand"][neighbour])),
        "abstand_q90_m": float(np.quantile(pair["abstand"][neighbour], 0.9)),
        "faelle_je_aufnahme": [int(subsets[f"aufnahme_{number}"].sum()) for number in range(len(data["recordings"]))],
        "faelle_je_abstand": [int(subsets[f"abstand_{number}"].sum()) for number in range(len(DISTANCE_EDGES_M) - 1)],
        "gerechnete_paare": int(len(neighbour)),
    }
    return result


def future_check(main: dict[str, Any], folders: list[Path], args) -> tuple[list[str], dict[str, Any]] | None:
    """Gegenprobe: dieselben Zielpersonen und Nachbarn mit anderen Rauschziehungen und anderer Zukunft.

    Verglichen werden nur Szenen und Modelle, die im Hauptlauf und in allen Gegenproben fertig sind.
    """
    loaded = [(path, load(path)) for path in folders]
    if not loaded:
        return None
    models = [name for name in main["models"] if all(name in data["models"] for _, data in loaded)]
    scenes = sorted(set(main["used"]).intersection(*[set(data["used"]) for _, data in loaded]))
    if not models or not scenes:
        return None
    sets = [("gewählte Zukunft (Hauptlauf)", restrict(main, scenes, models))]
    sets += [(f"andere Rauschziehung {data['stamp'].get('variante', number)}", restrict(data, scenes, models))
             for number, (_, data) in enumerate(loaded, start=1)]
    first = sets[0][1]["pair"]
    for label, data in sets[1:]:
        for key in ("szene", "ziel", "sender", "rang", "begegnung"):
            if not np.array_equal(first[key], data["pair"][key]):
                raise SystemExit(f"Gegenprobe „{label}“: {key} weicht vom Hauptlauf ab")
    blocks = Blocks({"record": {"aufnahme": first["aufnahme"], "start": first["start"]}}, args.block_frames,
                    args.draws, args.seed)
    summaries = [summarize(data, blocks) for _, data in sets]
    shifts = main["shifts"]
    picks = [int(np.argmin(np.abs(shifts - value))) for value in (0.01, 0.1, 0.3)]
    columns = [(f"Regel 1, {kind}, {shift_label(shifts[step])}", ("regel1", f"alle|mittel|{kind}", step))
               for kind in SHIFT_KINDS for step in picks]
    columns += [(f"Regel 2, {label}", ("regel2", f"alle|weg|{method}", None))
                for method, label in (("gradient", "Gradient"), ("gewicht", "Gewicht"))]

    def entry_of(summary, family, where):
        part, key, step = where
        return summary[part][key][family]["bestaetigt"][step] if part == "regel1" else summary[part][key][family]["paar"]

    neighbour = (first["rang"] < NEIGHBOURS) | (first["begegnung"] >= 0)
    lines = ["## Gegenprobe: Hängt die Quote von der gewählten Zukunft ab?", "",
             f"Dieselben {len(scenes)} Szenen, Zielpersonen und Nachbarn ({int(neighbour.sum())} Fälle), gerechnet mit der "
             f"Zukunft des Hauptlaufs und mit {len(sets) - 1} anderen Rauschziehungen (anderer Modell-Seed, andere "
             "Zukunft k). Bestätigt [%]; „Bahn“ = ganze Bahn starr verschoben, „Punkt“ = nur der letzte Punkt. "
             "Spanne: größter minus kleinster Wert der Zeilen darüber, in Prozentpunkten.", ""]
    result: dict[str, Any] = {"szenen": scenes, "faelle": int(neighbour.sum()), "modelle": models, "tabellen": {},
                              "gleiches_urteil": {}}
    for family, label in summaries[0]["familien"]:
        lines += [f"### {label}", "", "| Zukunft | " + " | ".join(name.replace("bahn", "Bahn").replace("punkt", "Punkt")
                                                                 for name, _ in columns) + " |",
                  "|---|" + "---|" * len(columns)]
        table = {}
        for (name, _), summary in zip(sets, summaries):
            entries = [entry_of(summary, family, where) for _, where in columns]
            table[name] = entries
            lines.append(f"| {name} | " + " | ".join(cell(entry, 1) for entry in entries) + " |")
        spans = [max(row[column]["wert"] for row in table.values()) - min(row[column]["wert"] for row in table.values())
                 if all(row[column] is not None for row in table.values()) else None for column in range(len(columns))]
        lines += ["| **Spanne** | " + " | ".join(de(span, 1) for span in spans) + " |", ""]
        result["tabellen"][family] = {"spalten": [name for name, _ in columns], "zeilen": table, "spanne": spans}
    lines += ["Gleiches Urteil je Fall: Anteil der Fälle (Zielperson, Nachbar, Richtung, Größe), die in der Gegenprobe "
              "dasselbe Urteil bekommen wie im Hauptlauf (beide bestätigt oder beide nicht). In Klammern: so viel wäre "
              "zu erwarten, wenn das Urteil nur von der Quote abhinge und nicht vom einzelnen Fall.", "",
              "| Modell | Zukunft | " + " | ".join(f"Regel 1, {kind.capitalize()} [%]" for kind in SHIFT_KINDS) + " |",
              "|---|---|" + "---|" * len(SHIFT_KINDS)]
    for name in models:
        for label, data in sets[1:]:
            cells = []
            for kind in range(len(SHIFT_KINDS)):
                base = rule_one(sets[0][1]["values"][name], shifts, 0, kind)["bestaetigt"][neighbour]
                other = rule_one(data["values"][name], shifts, 0, kind)["bestaetigt"][neighbour]
                both = np.isfinite(base) & np.isfinite(other)
                same = float((base[both] == other[both]).mean()) if both.any() else float("nan")
                p, q = float(base[both].mean()), float(other[both].mean())
                cells.append(f"{de(100 * same, 1)} ({de(100 * (p * q + (1 - p) * (1 - q)), 1)})")
                result["gleiches_urteil"][f"{name}|{label}|{SHIFT_KINDS[kind]}"] = {
                    "gleich": same, "erwartet": p * q + (1 - p) * (1 - q), "faelle": int(both.sum())}
            lines.append(f"| {name} | {label} | " + " | ".join(cells) + " |")
    lines.append("")
    return lines, result


# Bild ----------------------------------------------------------------------------------------

def plot(summary: dict[str, Any], shifts: np.ndarray, path: Path, preliminary: str | None) -> None:
    """Bild im Satz des Berichts (Breite des Satzspiegels, Schrift wie im LaTeX-Text); Erklärung in der Unterschrift."""
    from model_comparison.report_tex import GRID, MUTED, TEXT_WIDTH_IN, comma_axis, figure_style

    figure_style()
    import matplotlib.pyplot as plt

    figure = plt.figure(figsize=(TEXT_WIDTH_IN, 5.0))
    top = 0.855 if preliminary else 0.88
    upper = figure.add_gridspec(1, 2, left=0.085, right=0.985, top=top, bottom=0.52, wspace=0.08)
    lower = figure.add_gridspec(1, 1, left=0.29, right=0.985, top=0.375, bottom=0.085)
    axes = [figure.add_subplot(upper[0, 0])]
    axes += [figure.add_subplot(upper[0, 1], sharey=axes[0]), figure.add_subplot(lower[0, 0])]
    families = summary["familien"]
    handles = {}
    titles = {"bahn": "(a) Regel 1, ganze Bahn verschoben", "punkt": "(b) Regel 1, nur letzter Punkt verschoben"}
    for axis, kind in zip(axes[:2], SHIFT_KINDS):
        table = summary["regel1"][f"alle|mittel|{kind}"]
        for number, (key, label) in enumerate(families):
            color, marker, style, _ = STYLE[key]
            entries = table[key]["bestaetigt"]
            x = np.array([100 * shift for shift, entry in zip(shifts, entries) if entry is not None])
            x = x * (1 + 0.03 * (number - (len(families) - 1) / 2))  # leicht versetzt, damit sich Striche nicht decken
            y = np.array([entry["wert"] for entry in entries if entry is not None])
            low = np.array([entry["bereich"][0] for entry in entries if entry is not None])
            high = np.array([entry["bereich"][1] for entry in entries if entry is not None])
            axis.errorbar(x, y, yerr=(np.maximum(y - low, 0), np.maximum(high - y, 0)), color=color, linewidth=0,
                          elinewidth=0.8, capsize=0, alpha=0.75, zorder=2)
            handles[label], = axis.plot(x, y, color=color, marker=marker, linestyle=style, linewidth=1.1,
                                        markersize=3.8, markeredgecolor="white", markeredgewidth=0.5, zorder=3)
        axis.axhline(100 * REACH, color=MUTED, linewidth=0.6, linestyle=(0, (3, 2)), zorder=1)
        axis.set_xscale("log")
        axis.set_xticks([100 * shift for shift in shifts], [f"{100 * shift:g}".replace(".", ",") for shift in shifts])
        axis.minorticks_off()
        axis.set_ylim(0, 102)
        axis.set_xlabel("Verschiebung des Nachbarn [cm]")
        axis.set_title(titles[kind])
        axis.grid(axis="y")
        comma_axis(axis)
    axes[0].set_ylabel("bestätigt [%]")
    axes[1].tick_params(labelleft=False)
    axis = axes[2]
    shown = [(method, label) for method, label in METHODS if method != "gradient_starr"]
    names = {"gradient": "Gradient", "gewicht": "Gewicht (Attention)",
             "geradeaus": "Kontrolle: engster Abstand\nbei geradem Weitergehen", "naehe": "Kontrolle: Nähe am Anker"}
    for number, (key, label) in enumerate(families):
        color, marker, _, _ = STYLE[key]
        for position, (method, _) in enumerate(shown):
            entry = summary["regel2"][f"alle|weg|{method}"][key]["paar"]
            if entry is None:
                continue
            y = position + 0.15 * (number - (len(families) - 1) / 2)
            axis.errorbar([entry["wert"]], [y], xerr=([max(entry["wert"] - entry["bereich"][0], 0)],
                                                      [max(entry["bereich"][1] - entry["wert"], 0)]),
                          color=color, linewidth=0, elinewidth=0.8, capsize=1.4, capthick=0.8, zorder=2)
            axis.plot([entry["wert"]], [y], color=color, marker=marker, markersize=4, markeredgecolor="white",
                      markeredgewidth=0.5, linestyle="none", zorder=3)
    for position in range(1, len(shown)):
        axis.axhline(position - 0.5, color=GRID, linewidth=0.5, zorder=0)
    axis.axvline(50, color=MUTED, linewidth=0.6, linestyle=(0, (3, 2)), zorder=1)
    axis.text(50.6, -0.42, "Raten", color=MUTED, fontsize=7.5, ha="left", va="center")
    axis.set_yticks(range(len(shown)), [names[method] for method, _ in shown])
    axis.tick_params(axis="y", length=0)
    axis.set_ylim(len(shown) - 0.5, -0.5)
    axis.set_xlim(45, 95)
    axis.set_xlabel("gleicher Nachbar wichtiger wie beim Weglassen [%]")
    axis.set_title("(c) Regel 2, Rangfolge der Nachbarn gegen Weglassen")
    axis.grid(axis="x")
    axis.set_axisbelow(True)
    comma_axis(axis, "x")
    title = f"VORLÄUFIG ({preliminary})" if preliminary else None
    figure.legend(handles.values(), handles.keys(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0),
                  columnspacing=1.6, title=title)
    for suffix in (".png", ".pdf"):
        figure.savefig(path.with_suffix(suffix))
    plt.close(figure)


# Bericht -------------------------------------------------------------------------------------

def write_report(folder: Path, data: dict[str, Any], summary: dict[str, Any], args, preliminary: str | None,
                 extra: list[str] | None = None) -> None:
    shifts, families, stamp = data["shifts"], summary["familien"], data["stamp"]
    labels = [shift_label(shift) for shift in shifts]
    scope = summary["umfang"]
    lines = ["# Erklärung gegen Eingriff auf val (H6)", ""]
    if preliminary:
        lines += [f"**Vorläufig: {preliminary}.**", ""]
    missing = [label for key, label, members in FAMILIES if key not in dict(families)]
    lines += [
        f"Erstellt mit `model_comparison/explain_report.py` aus {scope['szenen']} val-Szenen (jede {stamp['stride']}. "
        f"Szene; Aufnahmen: {', '.join(data['recordings'])}). Kein Training, alle Gewichte unverändert, test unberührt."
        + (f" Noch nicht dabei: {', '.join(missing)}." if missing else ""), "",
        "## Was herauskommt", ""]
    note = folder / "notiz.md"
    lines += [note.read_text(encoding="utf-8").strip() if note.exists() else "_Die Notiz steht noch aus (`notiz.md`)._", "",
              "![Bestätigte Fälle je Modell](quoten.png)", "",
              "_Abbildung: Bestätigte Fälle je Modell. (a), (b) Regel 1: Anteil der Fälle, in denen der Gradient Richtung "
              "und Größe der gemessenen Verschiebung trifft, über der Größe der Verschiebung (logarithmische Achse); "
              "gestrichelt die Schwelle der Reichweite (50 %). (c) Regel 2: Anteil der Nachbarpaare, in denen das "
              "Verfahren denselben Nachbarn wichtiger nennt wie das Weglassen; Gewicht: Attention des Decoders (MoFlow) "
              "bzw. gelerntes Paargewicht (Social-GRU, Agenten-Policy); die Kontrollen sind reine Geometrie ohne "
              "Modell; gestrichelt Raten (50 %). Striche: 95-%-Bereich (Bootstrap über Zeitblöcke von 8 s), in (a) und "
              "(b) meist kleiner als die Marker._", "",
              "## Die Regeln (vor dem Rechnen festgelegt)", "",
              f"Ein **Fall** ist ein Paar aus Zielperson und Nachbar in einer Szene. Nachbarn einer Zielperson sind ihre "
              f"{NEIGHBOURS} nächsten Personen am Anker und alle Personen, mit denen sie eine Begegnung hat. Erklärt wird, "
              "wie sich die vorhergesagte Bahn der Zielperson verschiebt, gemittelt über alle 12 Schritte (4,8 s).", "",
              "**Regel 1, Gradient gegen Verschieben.** Der Gradient sagt voraus, um wie viel und wohin sich die Bahn "
              "der Zielperson verschiebt, wenn der Nachbar um δ verschoben wird. Bestätigt ist das, wenn die gemessene "
              f"Verschiebung in dieselbe Richtung zeigt (höchstens {ANGLE_DEG:g}° daneben) **und** zwischen halb und "
              "doppelt so groß ist wie vorhergesagt. Sagen Gradient und Messung beide „kein Einfluss“ (unter "
              f"{de(1000 * FLOOR_M, 2)} mm), zählt der Fall nicht mit. **Reichweite** heißt die größte geprüfte "
              f"Verschiebung, bis zu der durchgehend mindestens {100 * REACH:g} % der Fälle bestätigt sind.", "",
              "**Regel 2, Rangfolge gegen Weglassen.** Gradient und Gewicht sagen, welcher von zwei Nachbarn derselben "
              "Zielperson der wichtigere ist. Bestätigt ist das, wenn das Weglassen dieses Nachbarn die Bahn auch "
              "stärker ändert. Raten ergäbe 50 %. Als Kontrolle stehen daneben zwei Schätzungen aus reiner Geometrie, ohne "
              "Modell: der engste Abstand, wenn beide geradeaus weitergehen, und die Nähe am Anker. (Die zweite Kontrolle "
              "kam am 16.11. nach dem Lauf dazu; die Nachbarmenge enthält Begegnungspartner, die am Anker noch weit weg "
              "sind, und benachteiligt deshalb die Nähe am Anker.)", "",
              "## Vorgehen", "",
              f"- **Zielpersonen:** je Szene höchstens {stamp['max_ziele']} zufällig gewählte Personen der Kohorte von "
              "Messung A; für alle Modelle dieselben.",
              "- **Eine feste Zukunft:** Student, Teacher und SPDiff geben 20 Zukünfte aus. Erklärt wird je Szene eine "
              "davon (zufällig gewählt), mit festgehaltenem Rauschen. So ist die Vorhersage eine feste Funktion der "
              "beobachteten Punkte, und jede Änderung kommt allein vom Eingriff.",
              "- **Gradient:** Ableitung der Zielbahn nach jedem beobachteten Punkt jeder Person, mit Autograd durch "
              "den ganzen Vorhersageweg: beim Teacher durch alle 10 Sampler-Schritte, bei Social-GRU und "
              "Agenten-Policy durch alle 12 Schritte.",
              "- **Gewicht:** MoFlow: Attention des Decoders (Teacher: Mittel über die Sampler-Schritte). Social-GRU "
              "und Agenten-Policy: ihr gelerntes Paargewicht. Jeweils gemittelt über die 12 Schritte. SPDiff hat "
              "kein gelerntes Gewicht.",
              "- **Verschieben:** in +x (Gangrichtung) und +y (quer), auf zwei Arten: die ganze beobachtete Bahn des "
              "Nachbarn starr (er steht woanders, geht aber gleich), oder nur sein letzter Punkt (Ort und letzte "
              "Geschwindigkeit ändern sich; so wurde die bisherige Einzelszene geprüft).",
              "- **Weglassen:** Der Nachbar wird aus allen Masken genommen; für das Modell war er nie da.",
              f"- **Bereich in Klammern:** 95 % aus {args.draws} Bootstrap-Ziehungen über Zeitblöcke von "
              f"{de(args.block_frames * 0.4, 0)} s ({summary['bloecke']} Blöcke). val hat nur zwei Aufnahmen, ein "
              "Bootstrap über Aufnahmen geht nicht. Benachbarte Blöcke teilen Personen; der Bereich ist eher zu schmal.",
              "- **Mehrere Seeds:** Teacher D1 und Agenten-Policy sind das Mittel ihrer Seeds; die einzelnen Seeds "
              "stehen unten.", "",
              "## Umfang", "",
              f"{scope['szenen']} Szenen, {scope['zielpersonen']} Zielpersonen, {scope['faelle']} Fälle (Zielperson, "
              f"Nachbar), davon {scope['gegenbegegnungen']} Gegenbegegnungen. Abstand am Anker: Median "
              f"{de(scope['abstand_median_m'], 2)} m, 90 % unter {de(scope['abstand_q90_m'], 2)} m. Je Aufnahme: "
              + ", ".join(f"{name} {count}" for name, count in zip(data["recordings"], scope["faelle_je_aufnahme"])) + ".", "",
              "Wie stark ein Nachbar überhaupt wirkt (Median über alle Fälle):", "",
              "| Modell | Weglassen ändert die Bahn um [cm] | 90 % unter [cm] | "
              f"{shift_label(summary['rang_verschiebung_m'])} verschoben ändert sie um [mm] | "
              "Kopplung Bahn [cm je cm] | Kopplung letzter Punkt [cm je cm] |", "|---|---|---|---|---|---|"]
    for key, label in families:
        size = summary["groessen"][key]
        lines.append(f"| {label} | {de(size['weg_median_cm'], 2)} | {de(size['weg_q90_cm'], 1)} | "
                     f"{de(size['schub_median_mm'], 2)} | {de(size['kopplung_bahn'], 3)} | {de(size['kopplung_punkt'], 3)} |")
    lines += ["", "Kopplung: So viele cm verschiebt sich die Bahn der Zielperson laut Gradient, wenn der Nachbar um "
              "1 cm verschoben wird (über die Richtung gemittelt).", "",
              "Wie weit das Weglassen reicht: Änderung der Bahn nach Abstand am Anker, Median in cm, über alle "
              f"gerechneten Paare ({scope['gerechnete_paare']}), nicht nur die Nachbarmenge:", "",
              "| Modell | " + " | ".join(f"{de(low, 0)}–{de(high, 0)} m" if np.isfinite(high) else f"über {de(low, 0)} m"
                                        for low, high in zip(DISTANCE_EDGES_M[:-1], DISTANCE_EDGES_M[1:])) + " |",
              "|---|" + "---|" * (len(DISTANCE_EDGES_M) - 1)]
    lines += [f"| {label} | " + " | ".join(de(value, 2) for value in summary["groessen"][key]["weg_nach_abstand_cm"]) + " |"
              for key, label in families] + [""]

    def rule_one_table(key_: str, field: str = "bestaetigt", digits: int = 1) -> list[str]:
        table = summary["regel1"][key_]
        rows = ["| Modell | " + " | ".join(labels) + " | Reichweite |", "|---|" + "---|" * (len(labels) + 1)]
        for key, label in families:
            reach = table[key]["reichweite_m"]
            reach_text = ("unter " + labels[0]) if reach is None else (
                "mindestens " + labels[-1] if reach >= shifts[-1] else shift_label(reach))
            rows.append(f"| {label} | " + " | ".join(cell(entry, digits) for entry in table[key][field]) + f" | {reach_text} |")
        return rows

    lines += ["## Regel 1: Gradient gegen Verschieben", ""]
    for kind in SHIFT_KINDS:
        lines += [f"### Bestätigt [%], {KIND_LABEL[kind]}", "", *rule_one_table(f"alle|mittel|{kind}"), ""]
    lines += ["### Wie viele Fälle über der Messgrenze liegen [%]", "",
              "Der Rest sagt übereinstimmend „kein Einfluss“ und zählt oben nicht mit.", ""]
    for kind in SHIFT_KINDS:
        table = summary["regel1"][f"alle|mittel|{kind}"]
        lines += [f"{KIND_LABEL[kind][0].upper() + KIND_LABEL[kind][1:]}:", "", "| Modell | " + " | ".join(labels) + " |",
                  "|---|" + "---|" * len(labels)]
        lines += [f"| {label} | " + " | ".join(cell({"wert": entry["wert"]} if entry else None, 0)
                                               for entry in table[key]["messbar"]) + " |" for key, label in families]
        lines.append("")
    lines += ["### Warum nicht bestätigt [% der messbaren Fälle]", "",
              "zu klein: Die Bahn reagiert weniger als halb so stark wie vorhergesagt. zu groß: mehr als doppelt so "
              "stark. Richtung: Größe passt, Richtung nicht.", ""]
    for kind in SHIFT_KINDS:
        table = summary["regel1"][f"alle|mittel|{kind}"]
        lines += [f"{KIND_LABEL[kind][0].upper() + KIND_LABEL[kind][1:]}:", "", "| Modell | Grund | " + " | ".join(labels) + " |",
                  "|---|---|" + "---|" * len(labels)]
        for key, label in families:
            for field, name in (("zu_klein", "zu klein"), ("zu_gross", "zu groß"), ("richtung", "Richtung")):
                lines.append(f"| {label} | {name} | " + " | ".join(
                    cell({"wert": entry["wert"]} if entry else None, 1) for entry in table[key][field]) + " |")
        lines.append("")
    lines += ["### Nebenrechnungen", "", "Endpunkt nach 4,8 s statt Mittel über die 12 Schritte, bestätigt [%]:", ""]
    for kind in SHIFT_KINDS:
        lines += [f"{KIND_LABEL[kind][0].upper() + KIND_LABEL[kind][1:]}:", "", *rule_one_table(f"alle|ende|{kind}"), ""]
    lines += ["Nur Gegenbegegnungen (Paare, die bei geradem Weitergehen aufeinanderträfen), bestätigt [%]:", ""]
    for kind in SHIFT_KINDS:
        lines += [f"{KIND_LABEL[kind][0].upper() + KIND_LABEL[kind][1:]}:", "", *rule_one_table(f"gegen|mittel|{kind}"), ""]

    classes = [f"{de(low, 0)}–{de(high, 0)} m" if np.isfinite(high) else f"über {de(low, 0)} m"
               for low, high in zip(DISTANCE_EDGES_M[:-1], DISTANCE_EDGES_M[1:])]
    lines += ["Nach Abstand am Anker, bestätigt [%] (nachträgliche Aufschlüsselung, nicht Teil der Regel). Fälle je "
              "Klasse: " + ", ".join(f"{name} {count}" for name, count in zip(classes, scope["faelle_je_abstand"])) + ".", ""]
    for kind in SHIFT_KINDS:
        lines += [f"{KIND_LABEL[kind][0].upper() + KIND_LABEL[kind][1:]}:", "", "| Modell | Abstand | " + " | ".join(labels) + " |",
                  "|---|---|" + "---|" * len(labels)]
        for key, label in families:
            for number, name in enumerate(classes):
                entries = summary["regel1"][f"abstand_{number}|mittel|{kind}"][key]["bestaetigt"]
                lines.append(f"| {label} | {name} | " + " | ".join(cell(entry, 1) for entry in entries) + " |")
        lines.append("")

    def rule_two_table(subset: str, effect: str, field: str) -> list[str]:
        rows = ["| Modell | " + " | ".join(label for _, label in METHODS) + " |", "|---|" + "---|" * len(METHODS)]
        for key, label in families:
            rows.append(f"| {label} | " + " | ".join(
                cell(summary["regel2"][f"{subset}|{effect}|{method}"][key][field], 1) for method, _ in METHODS) + " |")
        return rows

    lines += ["## Regel 2: Rangfolge der Nachbarn", "",
              "### Gegen Weglassen: gleicher Nachbar wichtiger [%] (Raten: 50 %)", "", *rule_two_table("alle", "weg", "paar"), "",
              f"### Gegen Verschieben um {shift_label(summary['rang_verschiebung_m'])} (ganze Bahn): gleicher Nachbar "
              "wichtiger [%] (Raten: 50 %)", "", *rule_two_table("alle", "schub", "paar"), "",
              "### Wichtigster Nachbar richtig genannt [%], gegen Weglassen", "",
              "Nennt das Verfahren denselben Nachbarn als den wichtigsten wie das Weglassen? In Klammern der Bereich; "
              "letzte Spalte: so oft träfe Raten.", "",
              "| Modell | " + " | ".join(label for _, label in METHODS) + " | Raten |", "|---|" + "---|" * (len(METHODS) + 1)]
    for key, label in families:
        entries = [summary["regel2"][f"alle|weg|{method}"][key] for method, _ in METHODS]
        lines.append(f"| {label} | " + " | ".join(cell(entry["top"], 1) for entry in entries)
                     + f" | {de(entries[0]['top_zufall'], 1)} |")
    lines += ["", "Zahl der Vergleiche und Anteil ohne Aussage (das Verfahren nennt für beide Nachbarn denselben Wert), "
              "gegen Weglassen:", "", "| Modell | Vergleiche | " + " | ".join(f"ohne Aussage: {label} [%]" for _, label in METHODS) + " |",
              "|---|---|" + "---|" * len(METHODS)]
    for key, label in families:
        entries = [summary["regel2"][f"alle|weg|{method}"][key] for method, _ in METHODS]
        lines.append(f"| {label} | {entries[0]['vergleiche']} | " + " | ".join(
            cell({"wert": entry["keine_aussage"]["wert"]} if entry["keine_aussage"] else None, 1) for entry in entries) + " |")
    lines += ["", "Nur Gegenbegegnungen, gegen Weglassen [%]:", "", *rule_two_table("gegen", "weg", "paar"), "",
              *(extra or []),
              "## Beide Aufnahmen getrennt", "",
              "Nur zwei Aufnahmen: Das ist kein Intervall, zeigt aber, ob beide dasselbe sagen.", ""]
    for number, recording in enumerate(data["recordings"]):
        lines += [f"### {recording}", ""]
        for kind in SHIFT_KINDS:
            lines += [f"Regel 1, {KIND_LABEL[kind]}, bestätigt [%]:", "", *rule_one_table(f"aufnahme_{number}|mittel|{kind}"), ""]
        lines += ["Regel 2 gegen Weglassen [%]:", "", *rule_two_table(f"aufnahme_{number}", "weg", "paar"), ""]
    seeded = [(key, label) for key, label in families
              if summary["regel1"][f"alle|mittel|{SHIFT_KINDS[0]}"][key]["bestaetigt"][0]
              and summary["regel1"][f"alle|mittel|{SHIFT_KINDS[0]}"][key]["bestaetigt"][0].get("seeds")]
    if seeded:
        lines += ["## Einzelne Seeds", ""]
        members = {key: [name for name in names if name in data["models"]] for key, _, names in FAMILIES}
        for kind in SHIFT_KINDS:
            lines += [f"Regel 1, {KIND_LABEL[kind]}, bestätigt [%]:", "", "| Modell | " + " | ".join(labels) + " |",
                      "|---|" + "---|" * len(labels)]
            for key, _ in seeded:
                entries = summary["regel1"][f"alle|mittel|{kind}"][key]["bestaetigt"]
                for position, name in enumerate(members[key]):
                    lines.append(f"| {name} | " + " | ".join(de(entry["seeds"][position], 1) if entry else "–"
                                                             for entry in entries) + " |")
            lines.append("")
        lines += ["Regel 2 gegen Weglassen [%]:", "", "| Modell | " + " | ".join(label for _, label in METHODS) + " |",
                  "|---|" + "---|" * len(METHODS)]
        for key, _ in seeded:
            for position, name in enumerate(members[key]):
                cells = []
                for method, _ in METHODS:
                    entry = summary["regel2"][f"alle|weg|{method}"][key]["paar"]
                    cells.append(de(entry["seeds"][position], 1) if entry and entry.get("seeds") else "–")
                lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("")
    repeat_file = folder / "wiederholgenauigkeit.json"
    repeat = json.loads(repeat_file.read_text(encoding="utf-8"))["modelle"] if repeat_file.exists() else {}
    worst = max((entry["gleiche_zeilen_mittelpunkt_m"] for entries in repeat.values() for entry in entries), default=None)
    lines += ["## Kontrollen und Rechenzeit", "",
              "Grundlauf: größte Abweichung zwischen dem Rechenweg dieser Auswertung und der normalen Vorhersage. "
              "Stapel gegen Einzellauf: größte Abweichung der unveränderten Szene im Rechenstapel vom Einzellauf "
              "(irgendeine Koordinate irgendeiner Person, schlimmste Szene). Gemessen wird aber immer gegen die "
              "unveränderte Zeile **im selben Stapel**. Gleiche Zeilen im Stapel: so weit liegen unveränderte Zeilen dort "
              "auseinander, im Maß der Auswertung (Mittelpunkt der Zielbahnen), geprüft mit `explain_repeat.py` an den "
              "auffälligsten Szenen je Modell."
              + ("" if worst is None else f" Der größte Wert ist {de(1000 * worst, 4)} mm; die Messgrenze von "
                 f"{de(1000 * FLOOR_M, 2)} mm liegt rund {de(FLOOR_M / max(worst, 1e-12), 0)}-mal darüber."), "",
              "| Modell | Grundlauf [mm] | Stapel gegen Einzellauf [mm] | gleiche Zeilen im Stapel [mm] | "
              "Gradient [s je Szene] | Eingriffe [s je Szene] |", "|---|---|---|---|---|---|"]
    for name in data["models"]:
        check, spent = data["checks"][name], data["seconds"][name] / max(len(data["used"]), 1)
        same = max((entry["gleiche_zeilen_mittelpunkt_m"] for entry in repeat.get(name, [])), default=None)
        lines.append(f"| {name} | {de(1000 * check['grundlauf_m'], 4)} | {de(1000 * check['null_m'], 4)} | "
                     f"{'–' if same is None else de(1000 * same, 4)} | {de(spent[0], 1)} | {de(spent[1], 1)} |")
    lines += ["", "## Herkunft", "",
              f"- Lauf `{stamp['stamp_id']}`: jede {stamp['stride']}. val-Szene, höchstens {stamp['max_ziele']} Zielpersonen, "
              f"{stamp['naechste']} nächste Nachbarn plus Begegnungspartner als Sender, Verschiebungen "
              f"{', '.join(labels)}, Auswahl-Seed {stamp['seed']}, Modell-Seed {stamp['model_seed']} + Datensatzindex."]
    for name in data["models"]:
        checkpoint = data["checkpoints"][name]
        lines.append(f"  - {name}: `{checkpoint['pfad']}` (SHA-256 {checkpoint['sha256'][:12]}…)")
    lines += [f"- Daten: val SHA-256 {stamp['daten_sha256']['val'][:12]}…, train {stamp['daten_sha256']['train'][:12]}…", ""]
    (folder / "ERGEBNIS.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None) -> None:
    from model_comparison.worldbuilder.metrics import BOOTSTRAP_DRAWS

    parser = argparse.ArgumentParser(description="H6: Regeln anwenden, Bestätigungsquoten, Bild und Bericht.")
    parser.add_argument("--output-dir", default="outputs/abschluss_20261115/erklaerung")
    parser.add_argument("--modelle", nargs="+", default=None, help="nur diese Modelle (Standard: alle vorhandenen)")
    parser.add_argument("--block-frames", type=int, default=20, help="Länge eines Zeitblocks in Bildern (0,4 s je Bild)")
    parser.add_argument("--draws", type=int, default=BOOTSTRAP_DRAWS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gegenprobe", nargs="*", default=None,
                        help="Ordner mit Läufen anderer Rauschziehungen (Standard: <output-dir>_zukunft*)")
    parser.add_argument("--kein-pdf", action="store_true", help="nur Markdown und JSON, keine LaTeX-Fassung")
    args = parser.parse_args(argv)
    folder = Path(args.output_dir)
    folder = folder if folder.is_absolute() else ROOT / folder
    data = load(folder, args.modelle)
    blocks = Blocks({"record": {"aufnahme": data["pair"]["aufnahme"], "start": data["pair"]["start"]}},
                    args.block_frames, args.draws, args.seed)
    summary = summarize(data, blocks)
    summary["bloecke"] = blocks.count
    preliminary = (None if len(data["indices"]) == data["planned"]
                   else f"{len(data['indices'])} von {data['planned']} Szenen fertig")
    others = (sorted(folder.parent.glob(folder.name + "_zukunft*")) if args.gegenprobe is None
              else [path if path.is_absolute() else ROOT / path for path in map(Path, args.gegenprobe)])
    check = future_check(data, [path for path in others if (path / "lauf.json").exists()
                                and any((path / "teile").glob("*/szene_*.npz"))], args)
    plot(summary, data["shifts"], folder / "quoten", preliminary)
    write_report(folder, data, summary, args, preliminary, None if check is None else check[0])
    summary["gegenprobe_zukunft"] = None if check is None else check[1]
    (folder / "erklaerung.json").write_text(json.dumps({
        "vorlaeufig": preliminary, "szenen": data["used"], "geplant": data["planned"], "aufnahmen": data["recordings"],
        "modelle": data["models"], "verschiebungen_m": data["shifts"].tolist(), "verschiebungsarten": list(SHIFT_KINDS),
        "regeln": {"messgrenze_m": FLOOR_M, "verhaeltnis": list(RATIO), "winkel_grad": ANGLE_DEG, "nachbarn": NEIGHBOURS,
                   "rang_verschiebung_m": RANK_SHIFT_M, "reichweite_anteil": REACH},
        "block_bilder": args.block_frames, "bootstrap_ziehungen": args.draws, "lauf": data["stamp"]["stamp_id"],
        "kontrollen": data["checks"], **summary,
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{folder / 'ERGEBNIS.md'}: {len(data['indices'])} von {data['planned']} Szenen, {summary['umfang']['faelle']} "
          f"Fälle, {blocks.count} Zeitblöcke" + (f" – VORLÄUFIG ({preliminary})" if preliminary else ""))
    if not args.kein_pdf:
        build(folder / "ERGEBNIS.md")


if __name__ == "__main__":
    main()
