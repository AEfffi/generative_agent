"""Ausdünnungskurve: Tabellen, Kurven und Notiz aus den Dateien von ``thinning_run``.

    .venv/bin/python -m model_comparison.thinning_report

Liest ``teile/<gruppe>/szene_<index>.npz`` und schreibt ``ERGEBNIS.md``, ``ausduennung.json`` und
``kurven.png``/``kurven.pdf`` in denselben Ordner, dazu ``ERGEBNIS.tex``/``ERGEBNIS.pdf`` (LaTeX-Fassung über
``report_tex``, abschaltbar mit ``--kein-pdf``). Gerechnet wird nur mit Szenen, die in allen vorhandenen
Gruppen fertig sind; fehlen noch Szenen, steht „vorläufig“ im Bericht.

Zusammenfassen
--------------
* Anteile und Mittelwerte: Mittel über alle Personen (je Person vorher das Mittel über ihre K Zukünfte).
* Mediane (Tempo, kleinster Abstand): über alle Zukünfte aller Personen, wie in ``moflow_objectives.behavior``.
* Modelle mit mehreren Seeds (Teacher D1, Agenten-Policy): Mittel der Seeds; die einzelnen Seeds stehen daneben.
* **Intervall:** val hat nur zwei Aufnahmen, ein Bootstrap über Aufnahmen geht also nicht. Stattdessen werden
  Zeitblöcke gezogen: Jede Aufnahme wird in Blöcke von ``--block-frames`` Bildern geteilt (Standard 20 = 8 s,
  die Länge eines Fensters aus Vergangenheit und Zukunft). Je Aufnahme werden so viele Blöcke mit Zurücklegen
  gezogen, wie sie hat; alle Szenen, Ziehungen und Personen eines Blocks bleiben zusammen. Angegeben ist der
  95-%-Bereich. Benachbarte Blöcke teilen noch Personen, der Bereich ist deshalb eher zu schmal als zu breit.
* Der Text unter „Was die Kurven zeigen“ kommt aus ``notiz.md`` im Ausgabeordner (von Hand geschrieben).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from simple_social_step import ROOT

FAMILIES = [
    ("echt", "echte Bahnen", ["echt"]),
    ("cvm", "konstante Geschwindigkeit", ["cvm"]),
    ("student", "MoFlow Student (aus D1)", ["student"]),
    ("teacher", "MoFlow Teacher D1 (Seeds 42, 43)", ["teacher_d1_s42", "teacher_d1_s43"]),
    ("spdiff", "SPDiff", ["spdiff"]),
    ("gru", "Social-GRU", ["gru"]),
    ("agent", "Agenten-Policy 6 m (Seeds 42–46)", [f"agent_s{seed}" for seed in (42, 43, 44, 45, 46)]),
    # Vergleichszeile nach E2 (30.11.2026), kein Endmodell; keine Nachwahl aus test (AUSWAHLREGEL_E2.md)
    ("d2a", "Vergleich: MoFlow Teacher D2a (Seed 42)", ["teacher_d2a"]),
    # Ego-Agent mit Flow Matching (agent_flow, 03.12.2026), kein Endmodell; erscheint nur, wenn seine Gruppe da ist
    ("ego_v1", "Ego-Agent V1: Transformer + Flow (Seeds 42–44)", [f"ego_v1_s{seed}" for seed in (42, 43, 44)]),
    ("ego_v2", "Ego-Agent V2: Transformer, fester Kopf (Seeds 42–44)", [f"ego_v2_s{seed}" for seed in (42, 43, 44)]),
    ("ego_v3", "Ego-Agent V3: Policy-Kern + Flow (Seeds 42–44)", [f"ego_v3_s{seed}" for seed in (42, 43, 44)]),
    # Ego-MoFlow (ego_moflow, 05.12.2026), kein Endmodell; erscheint nur, wenn seine Gruppe da ist
    ("egomf_teacher", "Ego-MoFlow Teacher: argmax cls (Seed 42)", ["egomf_teacher"]),
    ("egomf_student", "Ego-MoFlow Student: Medoid (Seed 42)", ["egomf_student"]),
    ("egomf_kopf", "Ego-MoFlow Student: Bewertungskopf (Seed 42)", ["egomf_kopf"]),
    # W6b (06.12.2026): Ego-MoFlow nach der Feinabstimmung im Kreis, A mit Fächer-Anker, B ohne; kein Endmodell
    ("egomf_w6b_a", "Ego-MoFlow W6b-A mit Anker: Medoid (Seed 42)", ["egomf_w6b_a"]),
    ("egomf_w6b_a_kopf", "Ego-MoFlow W6b-A mit Anker: Bewertungskopf (Seed 42)", ["egomf_w6b_a_kopf"]),
    ("egomf_w6b_b", "Ego-MoFlow W6b-B ohne Anker: Medoid (Seed 42)", ["egomf_w6b_b"]),
    ("egomf_w6b_b_kopf", "Ego-MoFlow W6b-B ohne Anker: Bewertungskopf (Seed 42)", ["egomf_w6b_b_kopf"]),
]
HIST_BINS = 2000  # wie moflow_objectives.behavior: Auflösung der Mediane im Bootstrap
OPPOSING = 1
DISTANCE_EDGES = (0.0, 1.0, 2.0, 4.0, np.inf)  # von Hand gesetzt: Abstand zur nächsten entfernten Person [m]
# Maß: (Art, Quelle, Faktor, Nachkommastellen, Überschrift)
MEASURES: dict[str, tuple[str, str, float, int, str]] = {
    "kontakt": ("mean", "kontakt", 100.0, 1, "Kontakt [%]"),
    "paar_kontakt": ("pair", "0", 100.0, 1, "Gegenbegegnungen mit Kontakt [%]"),
    "paar_abgeschlossen": ("pair", "1", 100.0, 1, "Gegenbegegnungen, Passage abgeschlossen [%]"),
    "naechster_m": ("median", "k_naechster_m", 1.0, 2, "kleinster Abstand, Median [m]"),
    "wand": ("mean", "wand", 100.0, 2, "hinter der Wand [%]"),
    "endstillstand": ("mean", "endstillstand", 100.0, 2, "steht am Ende [%]"),
    "tempo_rel": ("median", "k_tempo_rel", 1.0, 2, "Tempo relativ zum beobachteten, Median"),
    "abw_mittel_cm": ("mean", "abw_mittel_m", 100.0, 1, "Abweichung von der vollen Szene, Mittel über 12 Schritte [cm]"),
    "abw_ende_cm": ("mean", "abw_ende_m", 100.0, 1, "Abweichung von der vollen Szene nach 4,8 s [cm]"),
    "ade_m": ("mean", "ade_m", 1.0, 3, "ADE gegen die echte Zukunft [m] (mit Vorbehalt)"),
    "fde_m": ("mean", "fde_m", 1.0, 3, "FDE gegen die echte Zukunft [m] (mit Vorbehalt)"),
    "d_ade_cm": ("mean", "d_ade_m", 100.0, 1, "ADE minus ADE derselben Personen in der vollen Szene [cm]"),
}


def de(value: float | None, digits: int) -> str:
    if value is None or not np.isfinite(value):
        return "–"
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def cell(entry: dict[str, Any] | None, digits: int) -> str:
    if entry is None or entry["wert"] is None:
        return "–"
    text = de(entry["wert"], digits)
    if entry.get("bereich"):
        text += f" ({de(entry['bereich'][0], digits)}–{de(entry['bereich'][1], digits)})"
    return text


# Laden ---------------------------------------------------------------------------------------

def load(folder: Path, only: list[str] | None = None) -> dict[str, Any]:
    stamps = {path.stem.removeprefix("lauf_"): json.loads(path.read_text(encoding="utf-8"))
              for path in sorted(folder.glob("lauf_*.json"))}
    if only:  # z. B. nur die schnellen Modelle, solange SPDiff noch rechnet
        stamps = {name: stamp for name, stamp in stamps.items() if name in only}
    if not stamps:
        raise SystemExit(f"Keine lauf_*.json in {folder}")
    first = next(iter(stamps.values()))
    for name, stamp in stamps.items():
        for key in ("indizes", "stufen", "ziehungen", "thin_seed", "model_seed", "kontakt_m", "szenen"):
            if stamp[key] != first[key]:
                raise SystemExit(f"Gruppe {name}: {key} weicht von den anderen Gruppen ab")
    groups = list(stamps)
    models = [model for name in groups for model in stamps[name]["modelle"]]
    indices = [index for index in first["indizes"]
               if all((folder / "teile" / name / f"szene_{index:04d}.npz").exists() for name in groups)]
    record: dict[str, list] = {key: [] for key in ("szene", "start", "aufnahme", "personen", "stufe", "ziehung", "person",
                                                   "entfernt", "bleiben", "naechster_entfernter_m")}
    pair: dict[str, list] = {key: [] for key in ("szene", "start", "aufnahme", "stufe", "ziehung", "art")}
    values: dict[str, dict[str, list]] = {model: {} for model in models}
    seconds = {model: np.zeros(len(first["stufen"])) for model in models}
    recordings: list[str] = []
    for index in indices:
        files = {name: np.load(folder / "teile" / name / f"szene_{index:04d}.npz") for name in groups}
        metas = {name: json.loads(str(data["meta"])) for name, data in files.items()}
        for name in groups:
            if metas[name]["stamp"] != stamps[name]["stamp_id"]:
                raise SystemExit(f"Szene {index}, Gruppe {name}: Datei gehört zu einem anderen Lauf")
        meta = metas[groups[0]]
        if meta["leer"]:
            continue
        base = files[groups[0]]
        for name in groups[1:]:  # alle Gruppen müssen dieselben Ziehungen und Personen haben
            for key in ("r_stufe", "r_ziehung", "r_person", "p_stufe", "p_ziehung", "p_a", "p_b"):
                if not np.array_equal(base[key], files[name][key]):
                    raise SystemExit(f"Szene {index}: {key} unterscheidet sich zwischen den Gruppen")
        if meta["aufnahme"] not in recordings:
            recordings.append(meta["aufnahme"])
        count, pairs = len(base["r_stufe"]), len(base["p_stufe"])
        for key, value in (("szene", index), ("start", meta["start_frame"]),
                           ("aufnahme", recordings.index(meta["aufnahme"])), ("personen", meta["personen"])):
            record[key].append(np.full(count, value))
        for key in ("stufe", "ziehung", "person", "entfernt", "bleiben", "naechster_entfernter_m"):
            record[key].append(base[f"r_{key}"])
        for key, value in (("szene", index), ("start", meta["start_frame"]), ("aufnahme", recordings.index(meta["aufnahme"]))):
            pair[key].append(np.full(pairs, value))
        for key in ("stufe", "ziehung", "art"):
            pair[key].append(base[f"p_{key}"])
        for name in groups:
            for model in stamps[name]["modelle"]:
                prefix = f"{model}|"
                for key in files[name].files:
                    if key.startswith(prefix) and key != f"{model}|sekunden":
                        values[model].setdefault(key[len(prefix):], []).append(files[name][key])
                seconds[model] += files[name][f"{model}|sekunden"]
    if not record["stufe"]:
        raise SystemExit("Noch keine fertige Szene in allen Gruppen")
    return {
        "stamps": stamps, "groups": groups, "models": models, "indices": indices, "recordings": recordings,
        "planned": len(first["indizes"]), "levels": first["stufen"], "draws": first["ziehungen"],
        "record": {key: np.concatenate(value) for key, value in record.items()},
        "pair": {key: np.concatenate(value) for key, value in pair.items()},
        "values": {model: {key: np.concatenate(value, axis=-1) for key, value in entries.items()}
                   for model, entries in values.items()},
        "seconds": seconds,
    }


def _rows(data: dict[str, Any], keep_record: np.ndarray, keep_pair: np.ndarray) -> None:
    """Behält nur die gewählten Zeilen (Personen und Paare) in allen Feldern."""
    records, pairs = len(keep_record), len(keep_pair)
    data["record"] = {key: value[keep_record] for key, value in data["record"].items()}
    data["pair"] = {key: value[keep_pair] for key, value in data["pair"].items()}
    for entries in data["values"].values():
        for key, value in entries.items():
            keep = keep_pair if key == "ausgang" else keep_record
            if value.shape[-1] != (pairs if key == "ausgang" else records):
                raise SystemExit(f"Feld {key} hat eine unerwartete Länge")
            entries[key] = value[..., keep]


def select(data: dict[str, Any], shares: list[float]) -> dict[str, Any]:
    """Nur diese Stufen zeigen (0 gehört immer dazu)."""
    have = [round(level, 6) for level in data["levels"]]
    wanted = sorted({0.0, *(round(share, 6) for share in shares)})
    missing = [share for share in wanted if share not in have]
    if missing:
        raise SystemExit(f"Stufen nicht gerechnet: {missing}; vorhanden: {have}")
    old = [have.index(share) for share in wanted]
    remap = np.full(len(have), -1)
    remap[old] = np.arange(len(old))
    _rows(data, remap[data["record"]["stufe"]] >= 0, remap[data["pair"]["stufe"]] >= 0)
    for part in ("record", "pair"):
        data[part]["stufe"] = remap[data[part]["stufe"]]
    data["levels"] = [data["levels"][i] for i in old]
    data["draws"] = [data["draws"][i] for i in old]
    data["seconds"] = {model: value[old] for model, value in data["seconds"].items()}
    return data


def merge(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
    """Hängt die Stufen eines Ergänzungslaufs an (gleiche Szenen, Ziehungen und Modelle; Stufe 0 nur einmal)."""
    for key in ("thin_seed", "model_seed", "kontakt_m", "szenen", "indizes", "checkpoints"):
        a, b = (next(iter(data["stamps"].values())) for data in (first, second))
        if a[key] != b[key]:
            raise SystemExit(f"Ergänzungslauf: {key} weicht ab")
    if first["models"] != second["models"]:
        raise SystemExit("Ergänzungslauf: andere Modelle")
    common = sorted(set(first["indices"]) & set(second["indices"]))
    known = {round(level, 6) for level in first["levels"]}
    new = [i for i, level in enumerate(second["levels"]) if round(level, 6) not in known]
    for data, extra in ((first, None), (second, new)):
        keep_r = np.isin(data["record"]["szene"], common)
        keep_p = np.isin(data["pair"]["szene"], common)
        if extra is not None:
            keep_r &= np.isin(data["record"]["stufe"], extra)
            keep_p &= np.isin(data["pair"]["stufe"], extra)
        _rows(data, keep_r, keep_p)
    names = [first["recordings"][i] for i in np.unique(first["record"]["aufnahme"])]
    if any(name not in second["recordings"] for name in names) or first["recordings"][:len(second["recordings"])] != \
            second["recordings"][:len(first["recordings"])]:
        raise SystemExit("Ergänzungslauf: Aufnahmen in anderer Reihenfolge")
    offset = len(first["levels"])
    shift = np.full(len(second["levels"]), -1)
    shift[new] = offset + np.arange(len(new))
    for part in ("record", "pair"):
        second[part]["stufe"] = shift[second[part]["stufe"]]
        first[part] = {key: np.concatenate([first[part][key], second[part][key]]) for key in first[part]}
    for model, entries in first["values"].items():
        for key in entries:
            entries[key] = np.concatenate([entries[key], second["values"][model][key]], axis=-1)
        first["seconds"][model] = np.concatenate([first["seconds"][model], second["seconds"][model][new]])
    first["levels"] = first["levels"] + [second["levels"][i] for i in new]
    first["draws"] = first["draws"] + [second["draws"][i] for i in new]
    for name, stamp in second["stamps"].items():
        key, number = f"{name} (Ergänzung)", 2
        while key in first["stamps"]:  # mehrere Ergänzungsläufe nacheinander
            key, number = f"{name} (Ergänzung {number})", number + 1
        first["stamps"][key] = stamp
    first["indices"] = common
    return select(first, first["levels"])  # sortiert die Stufen aufsteigend


# Bootstrap -----------------------------------------------------------------------------------

class Blocks:
    """Zeitblöcke je Aufnahme und die Ziehungen des Bootstraps (wie oft jeder Block in jeder Ziehung vorkommt)."""

    def __init__(self, data: dict[str, Any], frames: int, draws: int, seed: int):
        record = data["record"]
        first = {int(rec): int(record["start"][record["aufnahme"] == rec].min()) for rec in np.unique(record["aufnahme"])}
        self.first, self.frames = first, frames
        keys = np.unique(np.stack([record["aufnahme"], self.slot(record["aufnahme"], record["start"])], axis=1), axis=0)
        self.keys = {(int(rec), int(slot)): number for number, (rec, slot) in enumerate(keys)}
        self.count = len(keys)
        self.per_recording = {rec: [number for (r, _), number in self.keys.items() if r == rec] for rec in first}
        rng = np.random.default_rng(seed)
        self.multiplicity = np.zeros((draws, self.count))
        for numbers in self.per_recording.values():
            picks = rng.choice(numbers, size=(draws, len(numbers)))
            for column in range(picks.shape[1]):
                np.add.at(self.multiplicity, (np.arange(draws), picks[:, column]), 1.0)

    def slot(self, recording: np.ndarray, start: np.ndarray) -> np.ndarray:
        base = np.array([self.first[int(rec)] for rec in recording])
        return (start - base) // self.frames

    def of(self, recording: np.ndarray, start: np.ndarray) -> np.ndarray:
        slots = self.slot(recording, start)
        return np.array([self.keys[(int(rec), int(slot))] for rec, slot in zip(recording, slots)], dtype=np.int64)

    def mean(self, values: np.ndarray, block: np.ndarray) -> tuple[float | None, np.ndarray | None]:
        """Mittel und seine Bootstrap-Ziehungen; NaN-Werte zählen nicht."""
        usable = np.isfinite(values)
        if not usable.any():
            return None, None
        sums = np.bincount(block[usable], weights=values[usable], minlength=self.count)
        counts = np.bincount(block[usable], minlength=self.count).astype(float)
        totals = self.multiplicity @ counts
        draws = np.where(totals > 0, (self.multiplicity @ sums) / np.maximum(totals, 1.0), np.nan)
        return float(sums.sum() / counts.sum()), draws

    def ratio(self, numerator: np.ndarray, denominator: np.ndarray,
              block: np.ndarray) -> tuple[float | None, np.ndarray | None]:
        """Verhältnis zweier Summen, z. B. Rechtsvorbeigänge durch kontaktfreie Passagen, mit Bootstrap-Ziehungen
        als Verhältnis der Blocksummen (nicht als Mittel einzelner Quoten; Paare mit kleinem Nenner wiegen so
        nicht mehr als ihre Zählung)."""
        numerator, denominator = np.asarray(numerator, dtype=np.float64), np.asarray(denominator, dtype=np.float64)
        if not len(block) or denominator.sum() <= 0:
            return None, None
        top = np.bincount(block, weights=numerator, minlength=self.count)
        bottom = np.bincount(block, weights=denominator, minlength=self.count)
        upper, lower = self.multiplicity @ top, self.multiplicity @ bottom
        draws = np.where(lower > 0, upper / np.where(lower > 0, lower, 1.0), np.nan)
        return float(top.sum() / bottom.sum()), draws

    def median(self, values: np.ndarray, block: np.ndarray) -> tuple[float | None, np.ndarray | None]:
        """Median über alle Zukünfte [K,R] und seine Bootstrap-Ziehungen (über Häufigkeiten je Block)."""
        from moflow_objectives.behavior import histogram_median

        flat, owner = values.ravel(), np.tile(block, values.shape[0])
        usable = np.isfinite(flat)
        if not usable.any():
            return None, None
        flat, owner = flat[usable].astype(np.float64), owner[usable]
        low, high = float(flat.min()), float(flat.max())
        if high <= low:
            return low, np.full(self.multiplicity.shape[0], low)
        edges = np.linspace(low, high, HIST_BINS + 1)
        position = np.minimum(((flat - low) / (high - low) * HIST_BINS).astype(np.int64), HIST_BINS - 1)
        histogram = np.zeros((self.count, HIST_BINS))
        np.add.at(histogram, (owner, position), 1.0)
        return float(np.median(flat)), histogram_median(self.multiplicity @ histogram, edges)


def summarize(data: dict[str, Any], blocks: Blocks) -> dict[str, Any]:
    record, pair, values = data["record"], data["pair"], data["values"]
    block = blocks.of(record["aufnahme"], record["start"])
    pair_block = blocks.of(pair["aufnahme"], pair["start"]) if len(pair["stufe"]) else np.zeros(0, dtype=np.int64)
    opposing = pair["art"] == OPPOSING
    # Dieselbe Person in der vollen Szene (Stufe 0), für gepaarte Differenzen.
    key = record["szene"].astype(np.int64) * 1_000_000 + record["person"].astype(np.int64)
    full = np.flatnonzero(record["stufe"] == 0)
    order = full[np.argsort(key[full])]
    partner = order[np.searchsorted(key[order], key)]
    if not np.array_equal(key[partner], key):
        raise SystemExit("Nicht jede Person hat einen Eintrag in der vollen Szene")
    for model in data["models"]:
        values[model]["d_ade_m"] = values[model]["ade_m"] - values[model]["ade_m"][partner]
    levels = range(len(data["levels"]))

    def family_entry(members: list[str], compute) -> dict[str, Any] | None:
        results = [compute(model) for model in members]
        if any(point is None for point, _ in results):
            return None
        points = [point for point, _ in results]
        draws = np.mean([draw for _, draw in results], axis=0)
        return {"wert": float(np.mean(points)),
                "bereich": [float(value) for value in np.nanquantile(draws, [0.025, 0.975])],
                "seeds": [float(point) for point in points] if len(points) > 1 else None}

    result: dict[str, Any] = {"masse": {}, "aufnahmen": {}, "abstand": {}, "zaehlung": []}
    families = [(key_, label, members) for key_, label, members in FAMILIES if all(m in values for m in members)]
    for name, (kind, source, factor, _, _) in MEASURES.items():
        table: dict[str, list] = {}
        for family, _, members in families:
            row = []
            for level in levels:
                if kind == "pair":
                    mask = (pair["stufe"] == level) & opposing
                    compute = lambda model: blocks.mean(factor * values[model]["ausgang"][int(source)][mask].astype(np.float64),
                                                        pair_block[mask])
                elif kind == "median":
                    mask = record["stufe"] == level
                    compute = lambda model: blocks.median(factor * values[model][source][:, mask], block[mask])
                else:
                    mask = record["stufe"] == level
                    compute = lambda model: blocks.mean(factor * values[model][source][mask].astype(np.float64), block[mask])
                undefined = (family == "echt" and name.startswith(("abw_", "ade", "fde", "d_ade"))) or \
                            (level == 0 and name.startswith(("abw_", "d_ade")))
                row.append(None if undefined or not mask.any() else family_entry(members, compute))
            table[family] = row
        result["masse"][name] = table
    # Streuung der Zukünfte untereinander in der vollen Szene, als Maßstab für die Abweichung.
    result["streuung_cm"] = {}
    for family, _, members in families:
        mask = record["stufe"] == 0
        entry = family_entry(members, lambda model: blocks.mean(100.0 * values[model]["streuung_m"][mask].astype(np.float64), block[mask]))
        result["streuung_cm"][family] = entry
    # Beide Aufnahmen getrennt (ohne Intervall): Kontakt und Abweichung.
    for number, recording in enumerate(data["recordings"]):
        entry = {}
        for name in ("kontakt", "abw_mittel_cm", "ade_m"):
            _, source, factor, _, _ = MEASURES[name]
            entry[name] = {}
            for family, _, members in families:
                row = []
                for level in levels:
                    mask = (record["stufe"] == level) & (record["aufnahme"] == number)
                    usable = mask.any() and not (family == "echt" and name != "kontakt") and not (level == 0 and name == "abw_mittel_cm")
                    row.append(float(np.mean([np.nanmean(factor * values[m][source][mask]) for m in members])) if usable else None)
                entry[name][family] = row
        result["aufnahmen"][recording] = entry
    # Abweichung nach Abstand zur nächsten entfernten Person, auf den beiden kleinsten Stufen (wenige Entfernte).
    low = np.isin(record["stufe"], [1, 2])
    distance = record["naechster_entfernter_m"]
    for family, _, members in families:
        if family in ("echt", "cvm"):
            continue
        row = []
        for left, right in zip(DISTANCE_EDGES[:-1], DISTANCE_EDGES[1:]):
            mask = low & (distance >= left) & (distance < right)
            row.append(None if not mask.any() else family_entry(
                members, lambda model: blocks.mean(100.0 * values[model]["abw_ende_m"][mask].astype(np.float64), block[mask])))
        result["abstand"][family] = row
    result["abstand_personen"] = [int((low & (distance >= left) & (distance < right)).sum())
                                  for left, right in zip(DISTANCE_EDGES[:-1], DISTANCE_EDGES[1:])]
    # Zählung je Stufe.
    for level in levels:
        mask = record["stufe"] == level
        draws_key = record["szene"][mask].astype(np.int64) * 1000 + record["ziehung"][mask]
        _, first_index = np.unique(draws_key, return_index=True)
        removed, total = record["entfernt"][mask][first_index], record["personen"][mask][first_index]
        result["zaehlung"].append({
            "stufe": float(data["levels"][level]), "ziehungen": int(data["draws"][level]),
            "szenen": int(len(np.unique(record["szene"][mask]))), "szenen_ziehungen": int(len(first_index)),
            "personen": int(mask.sum()), "gegenbegegnungen": int(((pair["stufe"] == level) & opposing).sum()),
            "entfernt_mittel": float(removed.mean()) if len(removed) else None,
            "bleiben_mittel": float((total - removed).mean()) if len(removed) else None,
            "anteil_tatsaechlich": float(removed.sum() / total.sum()) if len(removed) else None,
        })
    result["familien"] = [{"schluessel": family, "name": label, "modelle": members} for family, label, members in families]
    return result


# Bild ----------------------------------------------------------------------------------------

STYLE = {  # Farbe folgt dem Modell; dazu je Modell eine eigene Markerform (Druck, Farbsehschwäche)
    "echt": ("#0b0b0b", "o", "-", 2.4), "cvm": ("#8a8985", "X", (0, (4, 2)), 1.6),
    "student": ("#2a78d6", "o", "-", 2.0), "teacher": ("#eb6834", "s", "-", 2.0),
    "spdiff": ("#1baf7a", "^", "-", 2.0), "gru": ("#eda100", "D", "-", 2.0), "agent": ("#e87ba4", "v", "-", 2.0),
    "d2a": ("#7a4fc9", "P", (0, (2, 1.5)), 1.6),  # Vergleichszeile: gestrichelt
    "ego_v1": ("#0f8b8d", "h", (0, (5, 1.5)), 1.8), "ego_v2": ("#6b8e23", "p", (0, (5, 1.5)), 1.8),
    "ego_v3": ("#a0522d", "*", (0, (5, 1.5)), 1.8),
    "egomf_teacher": ("#c2410c", "s", (0, (1, 1)), 1.8), "egomf_student": ("#1d4ed8", "o", (0, (1, 1)), 1.8),
    "egomf_kopf": ("#0e7490", "d", (0, (1, 1)), 1.8),
    # W6b: gedacht für ein eigenes Bild mit --bild-familien (alt, A, B, dazu echt und konstante Geschwindigkeit). Blau,
    # Rot und Grün bestehen den Farbprüfer der dataviz-Vorgaben über alle Paare, auch bei Farbsehschwäche und im
    # Kontrast. Die Köpfe sind für die Tabellen gedacht; im Bild trügen sie die Farbe ihres Medoids mit anderer Form.
    "egomf_w6b_a": ("#ec4647", "s", (0, (4, 1.5)), 1.8), "egomf_w6b_b": ("#008a17", "^", (0, (4, 1.5, 1, 1.5)), 1.8),
    "egomf_w6b_a_kopf": ("#ec4647", "d", (0, (1, 1)), 1.8), "egomf_w6b_b_kopf": ("#008a17", "d", (0, (1, 1)), 1.8),
}
PANELS = [("kontakt", "Kontakt [%]"), ("paar_kontakt", "Gegenbegegnungen mit Kontakt [%]"),
          ("abw_mittel_cm", "Abweichung von der vollen Szene [cm]"),
          ("ade_m", "ADE gegen die echte Zukunft [m]\n(mit Vorbehalt)"), ("wand", "hinter der Wand [%]"),
          ("naechster_m", "kleinster Abstand, Median [m]")]


def even(levels: list[float]) -> bool:
    """Gleichmäßige Stufen: dann ist die x-Achse mit gleichen Abständen auch maßstäblich."""
    steps = np.diff(levels)
    return bool(len(steps)) and bool(np.allclose(steps, steps[0]))


def plot(summary: dict[str, Any], levels: list[float], path: Path, preliminary: str | None,
         only: list[str] | None = None) -> None:
    """Bild im Satz des Berichts (Breite des Satzspiegels, Schrift wie im LaTeX-Text); Erklärung in der Unterschrift.

    ``only``: nur diese Familien zeichnen (Schlüssel); die Tabellen behalten alle.
    """
    from model_comparison.report_tex import TEXT_WIDTH_IN, comma_axis, figure_style

    figure_style()
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(3, 2, figsize=(TEXT_WIDTH_IN, 7.4))
    positions = np.arange(len(levels))
    families = [family for family in summary["familien"] if only is None or family["schluessel"] in only]
    handles = {}
    for number_panel, (axis, (name, title)) in enumerate(zip(axes.ravel(), PANELS)):
        table = summary["masse"][name]
        shown = [family for family in families if any(entry is not None for entry in table[family["schluessel"]])]
        for number, family in enumerate(shown):
            color, marker, line, width = STYLE[family["schluessel"]]
            entries = table[family["schluessel"]]
            x = np.array([positions[i] for i, entry in enumerate(entries) if entry is not None], dtype=float)
            x = x + (number - (len(shown) - 1) / 2) * 0.05  # leicht versetzt, damit die Intervalle nebeneinander stehen
            y = np.array([entry["wert"] for entry in entries if entry is not None])
            low = np.array([entry["bereich"][0] for entry in entries if entry is not None])
            high = np.array([entry["bereich"][1] for entry in entries if entry is not None])
            axis.errorbar(x, y, yerr=[np.maximum(y - low, 0), np.maximum(high - y, 0)], color=color, linewidth=0,
                          elinewidth=0.8, capsize=0, alpha=0.75, zorder=2)
            handles[family["name"]], = axis.plot(x, y, color=color, linestyle=line, linewidth=0.55 * width,
                                                 marker=marker, markersize=3.6, markeredgecolor="white",
                                                 markeredgewidth=0.5, solid_joinstyle="round", zorder=3)
        axis.set_title(f"({chr(97 + number_panel)}) {title.split(chr(10))[0]}")  # Vorbehalt steht in der Unterschrift
        axis.set_xticks(positions, [f"{100 * level:g}".replace(".", ",") for level in levels])
        axis.set_xlim(-0.5, len(levels) - 0.5)
        axis.tick_params(axis="x", labelsize=7.5)
        if number_panel >= 4:
            axis.set_xlabel("entfernte Personen [%]" + ("" if even(levels) else " (Achse nicht maßstäblich)"))
        axis.grid(axis="y")
        axis.set_axisbelow(True)
        axis.set_ylim(bottom=0)
        comma_axis(axis)
    title = f"VORLÄUFIG ({preliminary})" if preliminary else None
    columns, top = 3, (0.915 if title else 0.94)
    long_names = max((len(name) for name in handles), default=0) > 45  # z. B. die W6b-Zeilen: dreispaltig zu breit
    if len(handles) > 10 or long_names:  # viele Modelle oder lange Namen: Legende zweispaltig, Bild um die Zeilen höher
        columns = 2
        rows = -(-len(handles) // columns)
        legend_in = 0.17 * rows + (0.35 if title else 0.15)
        figure.set_size_inches(TEXT_WIDTH_IN, 7.4 + legend_in)
        top = 1 - legend_in / (7.4 + legend_in)
    figure.legend(handles.values(), handles.keys(), loc="upper center", ncol=columns, bbox_to_anchor=(0.5, 1.0),
                  columnspacing=1.4, title=title)
    figure.tight_layout(rect=(0, 0, 1, top), h_pad=1.2, w_pad=1.5)
    figure.savefig(path.with_suffix(".png"))
    figure.savefig(path.with_suffix(".pdf"))
    plt.close(figure)


# Bericht -------------------------------------------------------------------------------------

def write_report(folder: Path, data: dict[str, Any], summary: dict[str, Any], args, preliminary: str | None) -> None:
    levels = [f"{100 * level:g} %".replace(".", ",") for level in data["levels"]]
    families = summary["familien"]
    stamp = next(iter(data["stamps"].values()))
    lines = ["# Ausdünnungskurve auf val (Prüfbedingung 4)", ""]
    if preliminary:
        lines += [f"**Vorläufig: {preliminary}.**", ""]
    lines += [
        f"Erstellt mit `model_comparison/thinning_report.py` aus {len(data['indices'])} von {data['planned']} Szenen "
        f"(jede {stamp['stride']}. val-Szene; Aufnahmen: {', '.join(data['recordings'])}). Kein Training, alle Gewichte "
        "unverändert, test unberührt.", "",
        "## Was die Kurven zeigen", ""]
    note = folder / "notiz.md"
    lines += [note.read_text(encoding="utf-8").strip() if note.exists() else "_Die Notiz steht noch aus (`notiz.md`)._", "",
              "![Ausdünnungskurven](kurven.png)", "",
              "_Abbildung: Ausdünnungskurven je Modell über dem Anteil zufällig entfernter Personen"
              + ("" if even(data["levels"]) else " (x-Achse nicht maßstäblich)") +
              ". Kontakt, Abstand und Wand zählen nur unter den Verbleibenden; die schwarze Linie zeigt "
              "dasselbe für die echten Bahnen. ADE gegen die echte Zukunft nur mit Vorbehalt, denn die echten Menschen "
              "haben noch auf die Entfernten reagiert. Striche: 95-%-Bereich (Bootstrap über Zeitblöcke von 8 s)."
              + ("" if not args.bild_familien else " Im Bild nur: " + "; ".join(
                  family["name"] for family in families if family["schluessel"] in args.bild_familien)
                 + ". Alle Modelle stehen in den Tabellen.") + "_", "",
              "## Vorgehen", "",
              "- **Entfernen:** Aus jeder Szene werden zufällig k = round(Anteil · N) der N Personen gestrichen. Sie fehlen "
              "in der Eingabe ganz; für die Modelle waren sie nie da. Innerhalb einer Ziehung sind die Stufen "
              "geschachtelt (wer bei 10 % fehlt, fehlt auch bei 20 %).",
              "- **Ziehung heißt: einmal auslosen, wer entfernt wird.** Mehrere Ziehungen je Stufe sind mehrere "
              "verschiedene ausgedünnte Fassungen derselben Szene. Das ist etwas anderes als die 20 Zukünfte, die Student "
              "und Teacher je Szene ausgeben. Gemittelt werden nie Bahnen, sondern nur die Messwerte: Kontakt wird in "
              "jeder Zukunft und jeder Ziehung für sich ausgezählt (ja oder nein), danach wird der Anteil gebildet.",
              "- **Alle Maße betreffen die ganzen 12 vorhergesagten Schritte (4,8 s),** nicht nur den nächsten Schritt: "
              "Kontakt, Wand und kleinster Abstand irgendwann in den 12 Schritten; Abweichung und ADE als Mittel über die "
              "12 Schritte, FDE und „nach 4,8 s“ am letzten Schritt. Social-GRU und Agenten-Policy gehen dafür 12 "
              "Schritte nacheinander, MoFlow gibt alle 12 auf einmal aus.",
              "- **Gleiche Ziehungen für alle Modelle**, gleiche Gewichte, Modell-Seed 42 + Szenenindex. Jede "
              "verbleibende Person behält das Rauschen, das sie in der vollen Szene hatte. Die Abweichung von der "
              "vollen Szene kommt also allein vom Entfernen und ist bei 0 % genau null.",
              "- **Gemessen wird nur an Verbleibenden** der Kohorte von Messung A (volle echte Zukunft, zwei gültige "
              f"letzte Punkte). Kontaktgrenze {de(stamp['kontakt_m'], 3)} m (1-%-Quantil des nächsten Nachbarn im Training).",
              "- **Drei Bezüge:** physikalische Kriterien; die Vorhersage derselben Person in der vollen Szene; die echte "
              "Zukunft nur mit Vorbehalt, denn die echten Menschen haben noch auf die Entfernten reagiert.",
              f"- **Bereich in Klammern:** 95 % aus {args.draws} Bootstrap-Ziehungen über Zeitblöcke von "
              f"{de(args.block_frames * 0.4, 0)} s ({summary['bloecke']} Blöcke). val hat nur zwei Aufnahmen, ein Bootstrap "
              "über Aufnahmen geht nicht. Benachbarte Blöcke teilen Personen; der Bereich ist eher zu schmal.",
              "- **Mehrere Seeds:** Teacher D1 und Agenten-Policy sind das Mittel ihrer Seeds; die einzelnen Seeds stehen "
              "unten.", "",
              "## Umfang je Stufe", "",
              "| entfernt (Soll) | Ziehungen | Szenen | Szenen × Ziehungen | entfernt im Mittel | bleiben im Mittel | "
              "entfernt tatsächlich | gemessene Personen | Gegenbegegnungen |", "|---|---|---|---|---|---|---|---|---|"]
    for entry, level in zip(summary["zaehlung"], levels):
        lines.append(f"| {level} | {entry['ziehungen']} | {entry['szenen']} | {entry['szenen_ziehungen']} | "
                     f"{de(entry['entfernt_mittel'], 1)} | {de(entry['bleiben_mittel'], 1)} | "
                     f"{de(100 * entry['anteil_tatsaechlich'], 1)} % | {entry['personen']} | {entry['gegenbegegnungen']} |")
    lines += ["", "Szenen, die für eine Stufe zu klein sind (k = 0), zählen dort nicht mit. Gegenbegegnungen: Paare, die "
              "bei geradem Weitergehen in 4,8 s aufeinanderträfen und von denen beide bleiben.", ""]

    def table(name: str, extra: str | None = None) -> None:
        digits, title = MEASURES[name][3], MEASURES[name][4]
        lines.extend([f"### {title}", ""] + ([extra, ""] if extra else []))
        lines.extend(["| Quelle | " + " | ".join(levels) + " |", "|---|" + "---|" * len(levels)])
        for family in families:
            row = summary["masse"][name][family["schluessel"]]
            if all(entry is None for entry in row):
                continue
            lines.append(f"| {family['name']} | " + " | ".join(cell(entry, digits) for entry in row) + " |")
        lines.append("")

    lines += ["## Physikalische Kriterien", ""]
    table("kontakt", "Anteil der verbleibenden Personen, die einer anderen verbleibenden Person näher kommen als die "
                     "Kontaktgrenze (Mittel über die Zukünfte). Mit weniger Personen gibt es weniger mögliche Partner; "
                     "der Maßstab je Stufe ist deshalb die Zeile der echten Bahnen.")
    table("paar_kontakt", "Anteil der Gegenbegegnungen, in denen sich die beiden näher kommen als die Kontaktgrenze. "
                          "Dieses Maß hängt nicht von der Zahl der Partner ab.")
    table("paar_abgeschlossen")
    table("naechster_m")
    table("wand")
    table("endstillstand")
    table("tempo_rel")
    lines += ["## Abweichung von der Vorhersage in der vollen Szene", ""]
    table("abw_mittel_cm", "Abstand zwischen der Bahn einer Person in der ausgedünnten und in der vollen Szene (gleiche "
                           "Zukunft, gleiches Rauschen). Null hieße: Das Modell beachtet die Entfernten nicht.")
    table("abw_ende_cm")
    lines += ["Zum Maßstab: Streuung der 20 Zukünfte einer Person untereinander in der vollen Szene (Mittel über 12 "
              "Schritte), also wie stark das Modell schon ohne Eingriff schwankt.", "",
              "| Quelle | Streuung [cm] |", "|---|---|"]
    for family in families:
        entry = summary["streuung_cm"][family["schluessel"]]
        if entry is not None and entry["wert"] is not None and np.isfinite(entry["wert"]):
            lines.append(f"| {family['name']} | {cell(entry, 1)} |")
    edges = [f"{de(left, 0)}–{de(right, 0)} m" if np.isfinite(right) else f"über {de(left, 0)} m"
             for left, right in zip(DISTANCE_EDGES[:-1], DISTANCE_EDGES[1:])]
    lines += ["", "### Abweichung nach 4,8 s nach Abstand zur nächsten entfernten Person [cm]", "",
              f"Nur die Stufen {levels[1]} und {levels[2]} (wenige Entfernte, der Abstand ist dort aussagekräftig). "
              "Abstand am Anker.", "",
              "| Quelle | " + " | ".join(edges) + " |", "|---|" + "---|" * len(edges),
              "| gemessene Personen | " + " | ".join(str(count) for count in summary["abstand_personen"]) + " |"]
    for family in families:
        if family["schluessel"] in summary["abstand"]:
            lines.append(f"| {family['name']} | " + " | ".join(cell(entry, 1) for entry in summary["abstand"][family["schluessel"]]) + " |")
    lines += ["", "## Echte Zukunft (mit Vorbehalt)", "",
              "Die echte Zukunft der Verbleibenden entstand, als die Entfernten noch da waren. Ein Modell, das richtig in "
              "eine frei gewordene Lücke läuft, wird hier schlechter. Der Fehler misst darum vor allem, wie stark das "
              "Modell von den Nachbarn abhängt.", ""]
    table("ade_m")
    table("d_ade_cm", "Gepaart: dieselbe Person, ausgedünnte minus volle Szene.")
    table("fde_m")
    lines += ["## Beide Aufnahmen getrennt", "",
              "Ohne Bereich. Zeigt, ob das Bild an einer Aufnahme hängt."]
    for name in ("kontakt", "abw_mittel_cm", "ade_m"):
        digits = MEASURES[name][3]
        lines += ["", f"### {MEASURES[name][4]}", "", "| Aufnahme | Quelle | " + " | ".join(levels) + " |",
                  "|---|---|" + "---|" * len(levels)]
        for recording, entry in summary["aufnahmen"].items():
            for family in families:
                row = entry[name][family["schluessel"]]
                if all(value is None for value in row):
                    continue
                lines.append(f"| {recording} | {family['name']} | " + " | ".join(de(value, digits) for value in row) + " |")
    lines += ["", "## Einzelne Seeds", ""]
    for name in ("kontakt", "paar_kontakt", "abw_mittel_cm", "ade_m"):
        digits = MEASURES[name][3]
        lines += [f"### {MEASURES[name][4]}", "", "| Modell | " + " | ".join(levels) + " |", "|---|" + "---|" * len(levels)]
        for family in families:
            if len(family["modelle"]) < 2:
                continue
            row = summary["masse"][name][family["schluessel"]]
            for position, model in enumerate(family["modelle"]):
                lines.append(f"| {model} | " + " | ".join(
                    "–" if entry is None else de(entry["seeds"][position], digits) for entry in row) + " |")
        lines.append("")
    lines += ["## Rechenzeit", "", "Summe über alle Szenen dieses Berichts, ein Rechenfaden je Prozess; mehrere Prozesse "
              "liefen gleichzeitig, die Zeiten sind also nur ein grober Anhalt.", "",
              "| Modell | Minuten |", "|---|---|"]
    for model in data["models"]:
        if model != "echt":
            lines.append(f"| {model} | {de(float(data['seconds'][model].sum()) / 60, 1)} |")
    lines += ["", "## Herkunft", ""]
    for name, stamp_ in data["stamps"].items():
        lines.append(f"- Gruppe `{name}`: Lauf `{stamp_['stamp_id']}`, Stufen {stamp_['stufen']}, Ziehungen {stamp_['ziehungen']}, "
                     f"Zufall der Ziehungen {stamp_['thin_seed']}.")
        for model, entry in stamp_["checkpoints"].items():
            lines.append(f"  - {model}: `{entry['pfad']}` (SHA-256 {entry['sha256'][:12]}…)")
    lines.append(f"- Daten: val SHA-256 {stamp['daten_sha256']['val'][:12]}…, train {stamp['daten_sha256']['train'][:12]}…")
    (folder / "ERGEBNIS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> None:
    from model_comparison.worldbuilder.metrics import BOOTSTRAP_DRAWS

    parser = argparse.ArgumentParser(description="Ausdünnungskurve: Tabellen, Kurven und Notiz.")
    parser.add_argument("--output-dir", default="outputs/abschluss_20261115/ausduennung")
    parser.add_argument("--block-frames", type=int, default=20, help="Länge eines Zeitblocks in Bildern (0,4 s je Bild)")
    parser.add_argument("--draws", type=int, default=BOOTSTRAP_DRAWS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gruppen", nargs="+", default=None,
                        help="nur diese Gruppen auswerten (Standard: alle mit lauf_*.json)")
    parser.add_argument("--dazu", nargs="*", default=[],
                        help="Ordner von Ergänzungsläufen mit weiteren Stufen; eine Stufe zählt aus dem ersten Ordner, "
                             "der sie hat")
    parser.add_argument("--stufen", type=float, nargs="+", default=None, help="nur diese Stufen zeigen (Anteile)")
    parser.add_argument("--kein-pdf", action="store_true", help="nur Markdown und JSON, keine LaTeX-Fassung")
    parser.add_argument("--bild-familien", nargs="+", default=None, choices=[key for key, _, _ in FAMILIES],
                        help="nur diese Familien im Bild zeigen (Standard: alle); die Tabellen behalten alle")
    args = parser.parse_args(argv)
    folder = Path(args.output_dir)
    folder = folder if folder.is_absolute() else ROOT / folder
    data = load(folder, args.gruppen)
    for extra in map(Path, args.dazu):
        data = merge(data, load(extra if extra.is_absolute() else ROOT / extra, args.gruppen))
    if args.stufen:
        data = select(data, args.stufen)
    blocks = Blocks(data, args.block_frames, args.draws, args.seed)
    summary = summarize(data, blocks)
    summary["bloecke"] = blocks.count
    preliminary = (None if len(data["indices"]) == data["planned"]
                   else f"{len(data['indices'])} von {data['planned']} Szenen fertig")
    plot(summary, data["levels"], folder / "kurven", preliminary, args.bild_familien)
    write_report(folder, data, summary, args, preliminary)
    (folder / "ausduennung.json").write_text(json.dumps({
        "vorlaeufig": preliminary, "szenen": data["indices"], "geplant": data["planned"], "aufnahmen": data["recordings"],
        "stufen": data["levels"], "ziehungen": data["draws"], "block_bilder": args.block_frames,
        "bootstrap_ziehungen": args.draws, "bloecke": blocks.count,
        "laeufe": {name: stamp["stamp_id"] for name, stamp in data["stamps"].items()}, **summary,
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{folder / 'ERGEBNIS.md'}: {len(data['indices'])} von {data['planned']} Szenen, {blocks.count} Zeitblöcke"
          + (f" – VORLÄUFIG ({preliminary})" if preliminary else ""))
    if not args.kein_pdf:
        from model_comparison.report_tex import build

        build(folder / "ERGEBNIS.md")


if __name__ == "__main__":
    main()
