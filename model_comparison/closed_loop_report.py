"""Bericht zu Auftrag 4: MoFlow im geschlossenen Kreis gegen offen (val).

    .venv/bin/python -m model_comparison.closed_loop_report
    .venv/bin/python -m model_comparison.closed_loop_report --ordner outputs/abschluss_20261115/kreis_probe/lauf_verteilt --kein-pdf

Liest die Dateien von ``closed_loop_run`` (``lauf_<modell>_<satz>.json``, ``teile/<modell>/<satz>/szene_<index>.npz``),
von ``closed_loop_frontal`` (``weltbaukasten/frontal_kreis_<modell>.json``) und von ``closed_loop_sides``
(``seiten/seiten_kreis.json``). Schreibt ``ERGEBNIS.md``, ``kreis.json`` und ``kreis.png``/``kreis.pdf`` in den
Ordner, dazu ``ERGEBNIS.tex``/``ERGEBNIS.pdf`` über ``report_tex`` (abschaltbar mit ``--kein-pdf``). Der Text unter
„Was die Zahlen zeigen“ kommt aus ``notiz.md`` im Ordner (von Hand geschrieben).

Zusammenfassen wie ``thinning_report``: Anteile und Mittel über die Personen der Kohorte (je Person vorher das
Mittel über ihre Welten), Mediane über alle Welten aller Personen, 95-%-Bereich aus dem Bootstrap über
8-s-Zeitblöcke (``thinning_report.Blocks``). Gepaarte Unterschiede Kreis − offen: dieselben Personen in denselben
Welten; der Bootstrap zieht für beide Seiten dieselben Blöcke. Entscheidungsregel: Bauanleitung, Abschnitt 7.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from model_comparison.thinning_report import STYLE, Blocks, cell, de
from simple_social_step import ROOT

MOFLOW = ("student", "teacher_d1_s42", "teacher_d1_s43")
NAMES = {"student": "Student", "teacher_d1_s42": "Teacher s42", "teacher_d1_s43": "Teacher s43"}
KINDS = {"offen20": "offen, alle 20 Zukünfte", "offen": "offen", "kreis1": "Kreis", "kreis2": "Kreis, k = 2",
         "kreis4": "Kreis, k = 4", "kreis1_frisch": "Kreis, frisches Rauschen"}
AGENTS = tuple(f"agent_s{seed}" for seed in (42, 43, 44, 45, 46))
REFERENCE = (("echt", "echte Bahnen", ("echt",)), ("cvm", "konstante Geschwindigkeit", ("cvm",)),
             ("agent", "Agenten-Policy 6 m (Seeds 42–46)", AGENTS), ("gru", "Social-GRU", ("gru",)))
DOSE_MODELS = ("teacher_d1_s42", "student")
DOSE = ((12, "neben", "offen"), (4, "neben", "kreis4"), (2, "neben", "kreis2"), (1, "haupt", "kreis1"))
EXPECTED = [*((model, "haupt") for model in MOFLOW), *((model, "neben") for model in DOSE_MODELS), ("bezug", "bezug")]
OPPOSING = 1  # Index von „entgegen“, wie thinning_report
THINNING = "outputs/abschluss_20261115/ausduennung"  # Auftrag 1: SPDiff, Stufe 0
POLICY = "outputs/agent_based_pedestrians/schritt_20261114/weltbaukasten_frontal_egoall_bw46_last"
POLICY_PREFIX = "agent_egoallbw6_s"  # Kernweite 6 m, last.pt (Wahl vom 15.11.)
OUTCOMES = {1: "rechts", -1: "links", 0: "Zusammenstoß", 2: "nicht vorbei"}
# Maß: (Art, Quelle, Faktor, Nachkommastellen, Überschrift)
MEASURES: dict[str, tuple[str, str, float, int, str]] = {
    "kontakt": ("mean", "kontakt", 100.0, 1, "Kontakt [%]"),
    "paar_kontakt": ("pair", "0", 100.0, 1, "Gegenbegegnungen mit Kontakt [%]"),
    "naechster_m": ("median", "k_naechster_m", 1.0, 2, "kleinster Abstand, Median [m]"),
    "wand": ("mean", "wand", 100.0, 2, "hinter der Wand [%]"),
    "endstillstand": ("mean", "endstillstand", 100.0, 2, "steht am Ende [%]"),
    "tempo_rel": ("median", "k_tempo_rel", 1.0, 2, "Tempo relativ, Median"),
    "tempo_ende_rel": ("median", "k_tempo_ende_rel", 1.0, 2, "Tempo am Ende relativ, Median"),
    "ade_m": ("mean", "ade_m", 1.0, 3, "ADE [m] (mit Vorbehalt)"),
    "fde_m": ("mean", "fde_m", 1.0, 3, "FDE [m] (mit Vorbehalt)"),
    "umplanen_cm": ("mean", "umplanen_cm", 1.0, 1, "Umplanen [cm]"),
    "abw_offen_mittel_cm": ("mean", "abw_offen_mittel_m", 100.0, 1, "Abstand zur offenen Bahn, Mittel [cm]"),
    "abw_offen_ende_cm": ("mean", "abw_offen_ende_m", 100.0, 1, "Abstand zur offenen Bahn nach 4,8 s [cm]"),
    "a_seitlich_rms": ("median", "a_seitlich_rms", 1.0, 2, "seitliche Beschleunigung, Median [m/s²]"),
    "rest_cm": ("median", "rest_cm", 1.0, 2, "Rest nach der Parabel, Median [cm]"),
    "plan_tempo_ende_rel": ("median", "plan_tempo_ende_rel", 1.0, 2, "geplantes Tempo am Planende, Median"),
}
MAIN = (("Kontakt und Abstand", ("kontakt", "paar_kontakt", "naechster_m", "wand", "endstillstand")),
        ("Tempo und Fehler gegen die echte Zukunft", ("tempo_rel", "tempo_ende_rel", "ade_m", "fde_m")))
PAIRED = ("kontakt", "paar_kontakt", "tempo_ende_rel", "ade_m")
PAIRED_DIGITS = {"kontakt": 2, "paar_kontakt": 1, "tempo_ende_rel": 3, "ade_m": 3}
PAIRED_TITLES = {"kontakt": "Kontakt [Prozentpunkte]", "paar_kontakt": "Gegenbegegnungen mit Kontakt [Prozentpunkte]",
                 "tempo_ende_rel": "Tempo am Ende relativ, Median", "ade_m": "ADE [m] (mit Vorbehalt)"}
PLAN_CHECK_TOLERANCE = 1e-6  # Plan 0 ist die offene Bahn: geplantes Tempo am Ende = k_tempo_ende_rel von offen
WORLD_CHECK_TOLERANCE = 1e-6  # offen aus Haupt- und Nebensatz: dieselbe Rechnung, float32 gespeichert
CHECK_TOLERANCE_G = 1e-6  # Grenze von G in alten Prüfdateien ohne Eintrag (wie closed_loop_run.CHECK_TOLERANCE)


def title(key: str) -> str:
    return MEASURES[key][4]


def digits(key: str) -> int:
    return MEASURES[key][3]


# Laden ---------------------------------------------------------------------------------------

def find_runs(folder: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """(Modell, Satz) -> Stempel, fertige und geplante Szenen."""
    runs: dict[tuple[str, str], dict[str, Any]] = {}
    for path in sorted(folder.glob("lauf_*.json")):
        stamp = json.loads(path.read_text(encoding="utf-8"))
        key = (stamp["modell"], stamp["satz"])
        directory = folder / "teile" / key[0] / key[1]
        done = sorted(int(item.name.removeprefix("szene_").removesuffix(".npz")) for item in directory.glob("szene_*.npz")
                      if not item.name.endswith(".tmp.npz"))
        runs[key] = {"stamp": stamp, "fertig": done, "geplant": list(stamp["auswahl"])}
    if not runs:
        raise SystemExit(f"Keine lauf_*.json in {folder}")
    first = next(iter(runs.values()))["stamp"]
    for key, run in runs.items():
        for field in ("stride", "indizes", "model_seed", "kontakt_m", "szenen", "daten_sha256"):
            if run["stamp"][field] != first[field]:
                raise SystemExit(f"Lauf {key}: {field} weicht von den anderen Läufen ab")
    formats = {run["stamp"]["format"] for run in runs.values()}
    if len(formats) > 1:  # v1 fehlen nur rest_cm und a_seitlich_rms; sie stehen dann als „–“ im Bericht
        print(f"Hinweis: Läufe mit verschiedenen Formaten {sorted(formats)}", flush=True)
    return runs


class Scenes:
    """Kohorte, Gegenbegegnungen und Werte aller Quellen der gewählten Läufe auf denselben Szenen.

    Quellen heißen ``<modell>|<satz>|<quelle>`` (MoFlow) oder nur ``<quelle>`` (Bezug). Werte [J,n], geplantes
    Tempo [J,R,n] und Ausgang [J,3,P] sind über die Szenen aneinandergehängt (letzte Achse).
    """

    def __init__(self, folder: Path, runs: dict, chosen: list[tuple[str, str]], indices: list[int]):
        record: dict[str, list] = {key: [] for key in ("szene", "start", "aufnahme", "person")}
        pair: dict[str, list] = {key: [] for key in ("szene", "start", "aufnahme", "art")}
        values: dict[str, dict[str, list]] = {}
        self.seconds: dict[str, float] = {}
        self.recordings: list[str] = []
        self.indices: list[int] = []  # Szenen mit Kohorte
        self.done, self.chosen = list(indices), chosen  # done: auch Szenen ohne Kohorte
        for index in indices:
            files = {run: np.load(folder / "teile" / run[0] / run[1] / f"szene_{index:04d}.npz", allow_pickle=False)
                     for run in chosen}
            try:
                metas = {run: json.loads(str(data["meta"])) for run, data in files.items()}
                for run, meta in metas.items():
                    if meta["stamp"] != runs[run]["stamp"]["stamp_id"]:
                        raise SystemExit(f"Szene {index}, Lauf {run}: Datei gehört zu einem anderen Lauf")
                base, meta = files[chosen[0]], metas[chosen[0]]
                for run in chosen[1:]:  # alle Läufe messen an derselben Kohorte und denselben Paaren
                    for key in ("r_person", "p_a", "p_b", "p_art"):
                        if not np.array_equal(base[key], files[run][key]):
                            raise SystemExit(f"Szene {index}: {key} unterscheidet sich zwischen {chosen[0]} und {run}")
                if meta["leer"]:
                    continue
                self.indices.append(index)
                if meta["aufnahme"] not in self.recordings:
                    self.recordings.append(meta["aufnahme"])
                recording = self.recordings.index(meta["aufnahme"])
                for part, count in ((record, len(base["r_person"])), (pair, len(base["p_a"]))):
                    part["szene"].append(np.full(count, index))
                    part["start"].append(np.full(count, meta["start_frame"]))
                    part["aufnahme"].append(np.full(count, recording))
                record["person"].append(base["r_person"])
                pair["art"].append(base["p_art"])
                for run, data in files.items():
                    for source in metas[run]["quellen"]:
                        name = source if run[1] == "bezug" else f"{run[0]}|{run[1]}|{source}"
                        prefix = f"{source}|"
                        for key in data.files:
                            if not key.startswith(prefix):
                                continue
                            measure = key[len(prefix):]
                            if measure == "bahnen":
                                continue
                            if measure == "sekunden":
                                self.seconds[name] = self.seconds.get(name, 0.0) + float(data[key])
                            elif measure == "plan_tempo_ende_rel" and data[key].ndim != 3:
                                continue  # Format v1: nur ein Mittel je Szene
                            else:
                                values.setdefault(name, {}).setdefault(measure, []).append(data[key])
            finally:
                for data in files.values():
                    data.close()
        if not self.indices:
            raise SystemExit("Keine Szene mit Kohorte")
        self.record = {key: np.concatenate(value) for key, value in record.items()}
        self.pair = {key: np.concatenate(value) for key, value in pair.items()}
        persons, pairs = len(self.record["person"]), len(self.pair["art"])
        self.values: dict[str, dict[str, np.ndarray]] = {}
        for name, entries in values.items():
            self.values[name] = {}
            for measure, parts in entries.items():
                array = np.concatenate(parts, axis=-1)
                if array.shape[-1] != (pairs if measure == "ausgang" else persons):
                    raise SystemExit(f"{name}|{measure}: fehlt in einem Teil der Szenen")
                self.values[name][measure] = array


class Borrowed:
    """SPDiff aus Auftrag 1 (Stufe 0) in der Form von ``Scenes``; Werte dort schon über die 20 Zukünfte gemittelt."""

    def __init__(self, data: dict[str, Any]):
        self.record = {key: data["record"][key] for key in ("aufnahme", "start")}
        self.pair = {key: data["pair"][key] for key in ("aufnahme", "start", "art")}
        self.recordings, self.indices = data["recordings"], data["indices"]
        self.values = {"spdiff": {key: value if key.startswith("k_") else value[None]
                                  for key, value in data["values"]["spdiff"].items()}}


# Zusammenfassen ------------------------------------------------------------------------------

class Summary:
    def __init__(self, scenes, frames: int, draws: int, seed: int):
        self.scenes = scenes
        self.blocks = Blocks({"record": scenes.record}, frames, draws, seed)
        self.block = self.blocks.of(scenes.record["aufnahme"], scenes.record["start"])
        self.pair_block = (self.blocks.of(scenes.pair["aufnahme"], scenes.pair["start"]) if len(scenes.pair["art"])
                           else np.zeros(0, dtype=np.int64))
        self.opposing = scenes.pair["art"] == OPPOSING

    def has(self, name: str, key: str) -> bool:
        kind, source = MEASURES[key][:2]
        return (("ausgang" if kind == "pair" else source) in self.scenes.values.get(name, {}))

    def raw(self, name: str, key: str, worlds: int | None = None, recording: int | None = None,
            plan: int | None = None) -> tuple[float | None, np.ndarray | None]:
        """Wert und Bootstrap-Ziehungen eines Maßes einer Quelle (erste ``worlds`` Welten, eine Aufnahme; beim
        geplanten Tempo der Plan ``plan``)."""
        kind, source, factor = MEASURES[key][:3]
        if not self.has(name, key):
            return None, None
        entries = self.scenes.values[name]
        if kind == "pair":
            mask = self.opposing.copy()
            if recording is not None:
                mask &= self.scenes.pair["aufnahme"] == recording
            if not mask.any():
                return None, None
            data = factor * entries["ausgang"][:worlds].astype(np.float64).mean(0)[int(source)]
            return self.blocks.mean(data[mask], self.pair_block[mask])
        array = entries[source][:worlds]
        if array.ndim == 3:  # geplantes Tempo [J,R,n]
            array = array[:, plan]
        array = factor * array.astype(np.float64)
        mask = (np.ones(array.shape[-1], dtype=bool) if recording is None
                else self.scenes.record["aufnahme"] == recording)
        if not mask.any():
            return None, None
        if kind == "median":
            return self.blocks.median(array[:, mask], self.block[mask])
        return self.blocks.mean(array.mean(0)[mask], self.block[mask])

    def entry(self, names: tuple[str, ...], key: str, worlds: int | None = None,
              plan: int | None = None) -> dict[str, Any] | None:
        """Mittel über ``names`` (Seeds) mit 95-%-Bereich; die einzelnen Seeds daneben."""
        results = [self.raw(name, key, worlds, plan=plan) for name in names]
        if any(point is None for point, _ in results):
            return None
        points = [point for point, _ in results]
        draws = np.mean([draw for _, draw in results], axis=0)
        return {"wert": float(np.mean(points)), "bereich": [float(v) for v in np.nanquantile(draws, [0.025, 0.975])],
                "seeds": [float(point) for point in points] if len(points) > 1 else None}

    def difference(self, first: str, second: str, key: str, worlds: int | None = None) -> dict[str, Any] | None:
        """Gepaart: ``first`` minus ``second`` an denselben Personen und Welten, dazu je Aufnahme."""
        (one, one_draws), (two, two_draws) = self.raw(first, key, worlds), self.raw(second, key, worlds)
        if one is None or two is None:
            return None
        recordings = []
        for number in range(len(self.scenes.recordings)):
            a, b = self.raw(first, key, worlds, number)[0], self.raw(second, key, worlds, number)[0]
            recordings.append(None if a is None or b is None else float(a - b))
        draws = one_draws - two_draws
        return {"wert": float(one - two), "bereich": [float(v) for v in np.nanquantile(draws, [0.025, 0.975])],
                "aufnahmen": recordings}


def verdict(diff: dict[str, Any] | None, recordings: int) -> str | None:
    """Regel aus Abschnitt 7: Bereich ganz auf einer Seite der 0 und beide Aufnahmen in dieselbe Richtung."""
    if diff is None:
        return None
    low, high = diff["bereich"]
    signs = [value for value in diff["aufnahmen"] if value is not None]
    if len(signs) == recordings and high < 0 and all(value < 0 for value in signs):
        return "senkt"
    if len(signs) == recordings and low > 0 and all(value > 0 for value in signs):
        return "erhöht"
    return "kein klarer Unterschied"


def joint_verdict(verdicts: list[str | None]) -> str:
    if any(item is None for item in verdicts):
        return "noch offen (nicht alle Seeds gerechnet)"
    if all(item == "senkt" for item in verdicts):
        return "Kreis senkt den Kontakt"
    if all(item == "erhöht" for item in verdicts):
        return "Kreis erhöht den Kontakt"
    return "kein klarer Unterschied"


def load_spdiff(frames: int, draws: int, seed: int) -> dict[str, Any] | None:
    from model_comparison.thinning_report import load, select

    folder = ROOT / THINNING
    if not (folder / "lauf_spdiff.json").exists():
        return None
    data = select(load(folder, ["spdiff"]), [0.0])
    summary = Summary(Borrowed(data), frames, draws, seed)
    keys = [key for _, keys in MAIN for key in keys]
    return {"szenen": len(data["indices"]), "geplant": data["planned"],
            "masse": {key: summary.entry(("spdiff",), key) for key in keys}}


# Weltbaukasten und Seitenwahl ---------------------------------------------------------------

def load_frontal(folder: Path) -> dict[str, Any]:
    models = {}
    for path in sorted((folder / "weltbaukasten").glob("frontal_kreis_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        models[data["modell"]] = data
    base = ROOT / POLICY
    policy = None
    if (base / "frontal_reaktion.json").exists():
        reaction = json.loads((base / "frontal_reaktion.json").read_text(encoding="utf-8"))
        pair = json.loads((base / "paar_allein.json").read_text(encoding="utf-8"))["laeufe"]
        variants = json.loads((base / "seiten" / "frontal_varianten.json").read_text(encoding="utf-8"))["laeufe"]
        seeds = sorted(key for key in reaction if key.startswith(POLICY_PREFIX))
        policy = {"seeds": seeds, "reaktion": [reaction[s] for s in seeds], "paar": [pair[s] for s in seeds],
                  "varianten": [variants[s] for s in seeds]}
    return {"modelle": models, "policy": policy}


def load_checks(folder: Path) -> list[dict[str, Any]]:
    """Gegenproben D, E und G, die ``closed_loop_run`` zu Beginn jedes Prozesses geschrieben hat."""
    rows = []
    for path in sorted((folder / "pruefungen").glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for item in data["gegenproben"]:
            rows.append({"lauf": f"{data['modell']} {data['satz']}", "teil": data["teil"],
                         "rechner": data.get("rechner", "–"), **item})
    return rows


def check_rows(checks: list[dict[str, Any]]) -> list[str]:
    """Gegenproben je Lauf zusammengefasst (auf dem Server sind es viele Prozesse)."""
    lines = []
    for run in dict.fromkeys(row["lauf"] for row in checks):
        rows = [row for row in checks if row["lauf"] == run]
        g = [row["G_auftrag1"] for row in rows]
        d = [row["D_zukunft_egal_m"] for row in rows if row.get("D_zukunft_egal_m") is not None]
        e = [row["E_band_gleich"] for row in rows if row.get("E_band_gleich") is not None]
        exact = all(item.get("zaehlmasse_genau", True) for item in g)
        changed = sum(item.get("zaehlmasse_verschieden", 0) for item in g)
        values = sum(item.get("zaehlmasse_werte", 0) for item in g)
        lines.append(f"| {run} | {len(rows)} | {', '.join(sorted({row['rechner'] for row in rows}))} | "
                     f"{', '.join(str(row['index']) for row in rows)} | {de(max(d), 7) if d else '–'} | "
                     f"{yes_count(e) if e else '–'} | {de(max(item['groesste_abweichung'] for item in g), 7)} "
                     f"(Grenze {de(max(item.get('toleranz', CHECK_TOLERANCE_G) for item in g), 7)}) | "
                     + ("genau" if exact else f"{changed} von {values} verschieden") + " |")
    return lines


def spread(values: list, scale: float = 1.0, places: int = 2) -> str:
    """Mittel und Spanne über Seeds; ein Wert allein ohne Spanne."""
    numbers = [scale * value for value in values if value is not None and np.isfinite(value)]
    if not numbers:
        return "–"
    if len(numbers) == 1:
        return de(numbers[0], places)
    return f"{de(float(np.mean(numbers)), places)} ({de(min(numbers), places)}–{de(max(numbers), places)})"


def steps(values: list) -> str:
    return "/".join("–" if value is None else str(int(value)) for value in values)


def outcome_text(codes: list) -> str:
    names = [OUTCOMES.get(int(code), str(code)) for code in codes]
    if len(names) == 1:
        return names[0]
    return ", ".join(f"{names.count(name)}× {name}" for name in dict.fromkeys(names))


def yes_count(flags: list) -> str:
    if len(flags) == 1:
        return "ja" if flags[0] else "nein"
    return f"{sum(bool(flag) for flag in flags)} von {len(flags)}"


# Bild ----------------------------------------------------------------------------------------

def plot(dose: dict[str, Any], path: Path, preliminary: str | None) -> None:
    from model_comparison.report_tex import TEXT_WIDTH_IN, comma_axis, figure_style

    figure_style()
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.9))
    positions = np.arange(len(DOSE))
    handles = {}
    for number_panel, (axis, key) in enumerate(zip(axes, ("kontakt", "tempo_ende_rel"))):
        shown = [model for model in DOSE_MODELS if model in dose]
        for number, model in enumerate(shown):
            color, marker, line, width = STYLE["student" if model == "student" else "teacher"]
            entries = [row["masse"].get(key) for row in dose[model]["zeilen"]]
            x = np.array([positions[i] for i, item in enumerate(entries) if item is not None], dtype=float)
            x = x + (number - (len(shown) - 1) / 2) * 0.06
            y = np.array([item["wert"] for item in entries if item is not None])
            low = np.array([item["bereich"][0] for item in entries if item is not None])
            high = np.array([item["bereich"][1] for item in entries if item is not None])
            axis.errorbar(x, y, yerr=[np.maximum(y - low, 0), np.maximum(high - y, 0)], color=color, linewidth=0,
                          elinewidth=0.8, capsize=0, alpha=0.75, zorder=2)
            label = f"{NAMES[model]} ({dose[model]['szenen']} Szenen, {dose[model]['welten']} Welten)"
            handles[label], = axis.plot(x, y, color=color, linestyle=line, linewidth=0.55 * width, marker=marker,
                                        markersize=3.6, markeredgecolor="white", markeredgewidth=0.5, zorder=3)
        axis.set_title(f"({chr(97 + number_panel)}) {title(key)}")
        axis.set_xticks(positions, ["12 (offen)", "4", "2", "1"])
        axis.set_xlim(-0.5, len(DOSE) - 0.5)
        axis.set_xlabel("Umplanen alle k Schritte")
        axis.grid(axis="y")
        axis.set_axisbelow(True)
        comma_axis(axis)
    axes[1].axhline(1.0, color="#8a8985", linewidth=0.6, linestyle=(0, (3, 2)), zorder=1)  # so schnell wie beobachtet
    legend_title = "VORLÄUFIG (was fehlt, steht im Bericht)" if preliminary else None
    figure.legend(handles.values(), handles.keys(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0),
                  title=legend_title)
    figure.tight_layout(rect=(0, 0, 1, 0.84 if legend_title else 0.88), w_pad=2.0)
    figure.savefig(path.with_suffix(".png"))
    figure.savefig(path.with_suffix(".pdf"))
    plt.close(figure)


# Bericht -------------------------------------------------------------------------------------

def write_report(folder: Path, result: dict[str, Any], args) -> None:
    main, frontal, sides = result["haupt"], result["frontal"], result["seiten"]
    recordings = main["aufnahmen"]
    lines = ["# MoFlow im geschlossenen Kreis (Auftrag 4, val)", ""]
    if result["vorlaeufig"]:
        lines += [f"**Vorläufig: {result['vorlaeufig']}.**", ""]
    lines += [
        f"Erstellt mit `model_comparison/closed_loop_report.py` aus {len(main['fertig'])} von {main['geplant']} "
        f"Szenen (jede {main['stride']}. val-Szene; {len(main['fertig']) - len(main['szenen'])} davon ohne Kohorte; "
        f"Aufnahmen: {', '.join(recordings)}). Kein Training, alle Gewichte unverändert, test unberührt.", "",
        "## Worum es geht", "",
        "- **Offen:** MoFlow sagt die 12 Schritte (4,8 s) für alle Personen auf einmal vorher. So wurde MoFlow bisher "
        "gemessen.",
        "- **Im geschlossenen Kreis:** Alle Personen gehen nur den ersten Schritt ihrer Vorhersage. Dann sagt MoFlow "
        "von den neuen Orten aus neu vorher. Das wiederholt sich, bis 12 Schritte gegangen sind. So rechnen auch "
        "SPDiff, Social-GRU und die Agenten-Policy.",
        "- **Welt:** eine der 20 Zukünfte, durchgehend gegangen (in jeder Runde die j-te). Nie gemittelt, nie nach "
        "der echten Bahn ausgewählt.",
        "- **Rauschen fest:** Jede Runde zieht mit demselben Seed, also dieselbe „Absicht“. Frisches Rauschen läuft "
        "nur als Gegenprobe.", "",
        "## Was die Zahlen zeigen", ""]
    note = folder / "notiz.md"
    lines += [note.read_text(encoding="utf-8").strip() if note.exists() else "_Die Notiz steht noch aus (`notiz.md`)._",
              ""]
    if result["dosis"]:
        lines += ["![Kontakt und Tempo am Ende gegen den Umplanabstand](kreis.png)", "",
                  "_Abbildung: Kontakt und Tempo am Ende (letzte 3 Schritte, relativ zum beobachteten Tempo) gegen "
                  "den Umplanabstand k. k = 12 ist offen, k = 1 der Kreis mit Umplanen nach jedem Schritt. Gleiche "
                  "Szenen und Welten für alle k. Striche: 95-%-Bereich (Bootstrap über Zeitblöcke von 8 s)._", ""]

    lines += ["## Entscheidung", "",
              "Regel (Bauanleitung, Abschnitt 7, vorab festgelegt): „Kreis senkt den Kontakt“, wenn der 95-%-Bereich "
              "von Kreis − offen ganz unter 0 liegt, beide Aufnahmen in dieselbe Richtung zeigen und beide "
              "Teacher-Seeds das auch tun; „erhöht“ ebenso über 0; sonst „kein klarer Unterschied“. Der Student wird "
              "getrennt berichtet.", "",
              "| Modell | Kreis − offen, Kontakt [Prozentpunkte] | " + " | ".join(recordings) + " | je Modell |",
              "|---|---|" + "---|" * len(recordings) + "---|"]
    for model, item in result["entscheidung"]["modelle"].items():
        diff = item["unterschied"]
        lines.append(f"| {NAMES[model]} | {cell(diff, 2)} | "
                     + " | ".join(de(value, 2) for value in (diff["aufnahmen"] if diff else [None] * len(recordings)))
                     + f" | {item['ergebnis'] or '–'} |")
    lines += ["", f"- **Teacher (beide Seeds):** {result['entscheidung']['teacher']}",
              f"- **Student:** {result['entscheidung']['student']}", "",
              "Pflicht daneben (Abschnitt 7): Tempo am Ende und Gegenbegegnungen mit Kontakt, siehe unten. Ist der "
              "Kreis schneller als offen und hat mehr Kontakt, ist das zuerst ein Tempo-Befund, kein "
              "Ausweich-Befund.", ""]

    lines += ["## Haupttabelle", "",
              "Kohorte von Messung A wie in Auftrag 1. MoFlow: je Person das Mittel über ihre Welten; Mediane über "
              "alle Welten aller Personen. Echte Bahnen, konstante Geschwindigkeit, Social-GRU und Policy aus dem "
              "Bezugslauf; ihre Werte sind dieselben wie in Auftrag 1, Stufe 0 (Gegenprobe G zu Beginn jedes Laufs). "
              "„offen, alle 20 Zukünfte“ ist genau der Wert aus Auftrag 1.", ""]
    spdiff = result["spdiff"]
    for heading, keys in MAIN:
        lines += [f"### {heading}", "", "| Quelle | " + " | ".join(title(key) for key in keys) + " |",
                  "|---|" + "---|" * len(keys)]
        for row in main["zeilen"]:
            lines.append(f"| {row['name']} | " + " | ".join(cell(row["masse"].get(key), digits(key)) for key in keys)
                         + " |")
        if spdiff:
            lines.append(f"| SPDiff ({spdiff['szenen']} von {spdiff['geplant']} Szenen, aus Auftrag 1) | "
                         + " | ".join(cell(spdiff["masse"].get(key), digits(key)) for key in keys) + " |")
        lines.append("")
    lines += ["Tempo am Ende: mittleres Tempo der letzten 3 Schritte geteilt durch das beobachtete Tempo am Anker. "
              "ADE und FDE nur mit Vorbehalt: Im Kreis entfernt sich die Szene von der echten. "
              + ("SPDiff rechnet in Auftrag 1 noch; seine Zeile steht auf weniger Szenen, Tempo am Ende fehlt dort."
                 if spdiff and spdiff["szenen"] < spdiff["geplant"] else
                 "Für SPDiff fehlt Tempo am Ende (Auftrag 1 speichert keine Bahnen)." if spdiff else ""), ""]

    lines += ["## Gepaarter Unterschied: Kreis − offen", "",
              "Dieselben Personen in denselben Welten. Kontakt und Gegenbegegnungen in Prozentpunkten, Tempo am Ende "
              "als Unterschied der Mediane, ADE in Metern.", "",
              "| Modell | " + " | ".join(PAIRED_TITLES[key] for key in PAIRED) + " |", "|---|" + "---|" * len(PAIRED)]
    for model, row in result["unterschied"].items():
        lines.append(f"| {NAMES[model]} | " + " | ".join(cell(row.get(key), PAIRED_DIGITS[key]) for key in PAIRED) + " |")
    lines += ["", "### Beide Aufnahmen getrennt", "", "Ohne Bereich. Zeigt, ob das Bild an einer Aufnahme hängt.", "",
              "| Aufnahme | Modell | " + " | ".join(PAIRED_TITLES[key] for key in PAIRED) + " |",
              "|---|---|" + "---|" * len(PAIRED)]
    for number, recording in enumerate(recordings):
        for model, row in result["unterschied"].items():
            lines.append(f"| {recording} | {NAMES[model]} | " + " | ".join(
                de(row[key]["aufnahmen"][number], PAIRED_DIGITS[key]) if row.get(key) else "–" for key in PAIRED) + " |")
    lines.append("")

    lines += ["## Wie stark der Kreis die Bahnen verändert", "",
              "Abstand zur offenen Bahn derselben Person in derselben Welt; Umplanen: wie weit sich der Plan beim "
              "Neuplanen verschiebt (|Plan der Runde r am Schritt k − Plan der Runde r + 1 am Schritt 0|, gemittelt). "
              "Geplantes Tempo am Planende: Tempo der letzten 3 Schritte eines Plans relativ zum beobachteten, Median "
              "über Welten und Personen, wie „Tempo am Ende“. Plan 1 ist die offene Vorhersage; gegangen wird von "
              "jedem Plan nur der erste Schritt.", "",
              "| Modell | " + " | ".join(title(key) for key in ("abw_offen_mittel_cm", "abw_offen_ende_cm", "umplanen_cm"))
              + " |", "|---|---|---|---|"]
    for model, row in result["veraenderung"].items():
        lines.append(f"| {NAMES[model]} | " + " | ".join(
            cell(row["masse"].get(key), digits(key)) for key in ("abw_offen_mittel_cm", "abw_offen_ende_cm", "umplanen_cm"))
            + " |")
    planned = {model: row for model, row in result["veraenderung"].items() if row["plaene"]}
    if planned:
        numbers = [item["plan"] for item in next(iter(planned.values()))["plaene"]]
        lines += ["", "| Modell | " + " | ".join(f"geplantes Tempo am Planende, Plan {number}"
                                                   + (" (= offen)" if number == 1 else "") for number in numbers)
                  + " | gegangen: Tempo am Ende im Kreis |", "|---|" + "---|" * (len(numbers) + 1)]
        realized = {row["quellen"][0]: row["masse"].get("tempo_ende_rel") for row in main["zeilen"]}
        for model, row in planned.items():
            lines.append(f"| {NAMES[model]} | " + " | ".join(cell(item["eintrag"], 2) for item in row["plaene"])
                         + f" | {cell(realized.get(f'{model}|haupt|kreis1'), 2)} |")
        worst = max(row["plan1_abweichung_von_offen"] for row in planned.values())
        lines += ["", "Gegenprobe: Plan 1 trifft „Tempo am Ende“ der offenen Vorhersage "
                  + (f"genau (größte Abweichung {de(worst, 7)})." if worst <= PLAN_CHECK_TOLERANCE else
                     f"**nicht** genau (größte Abweichung {de(worst, 6)}) – bitte prüfen.")]
    lines.append("")

    if result["dosis"]:
        keys = ("kontakt", "paar_kontakt", "tempo_ende_rel", "ade_m", "umplanen_cm")
        lines += ["## Dosis: Umplanen alle k Schritte", "",
                  "Gleiche Szenen und Welten für alle k (Welten j < 2). k = 12 ist offen. „Kontakt − offen“ "
                  "gepaart, in Prozentpunkten.", "",
                  "| Modell | k | " + " | ".join(title(key) for key in keys) + " | Kontakt − offen |",
                  "|---|---|" + "---|" * (len(keys) + 1)]
        for model, item in result["dosis"].items():
            for row in item["zeilen"]:
                lines.append(f"| {NAMES[model]} ({item['szenen']} Szenen) | {row['k']} | "
                             + " | ".join(cell(row["masse"].get(key), digits(key)) for key in keys)
                             + f" | {cell(row.get('kontakt_minus_offen'), 2)} |")
        worst = max(item["welten_abweichung"] for item in result["dosis"].values())
        lines += ["", "Gegenprobe: offen aus dem Nebensatz trifft offen aus dem Hauptsatz in den Welten j < 2 "
                  + ("genau (größte Abweichung in Kontakt und ADE: " + de(worst, 7) + ")."
                     if worst <= WORLD_CHECK_TOLERANCE else
                     f"**nicht** genau (größte Abweichung {de(worst, 6)}) – bitte prüfen."), ""]

    if result["rauschen"]:
        keys = ("umplanen_cm", "a_seitlich_rms", "rest_cm", "kontakt")
        lines += ["## Rauschen fest gegen frisch", "",
                  "Kreis mit festem Rauschen (dieselbe „Absicht“ in jeder Runde) gegen frisches Rauschen in jeder "
                  "Runde; offen als Maßstab für die Sprungmaße. Welten j < 2, Szenen wie in der Dosis-Tabelle.", "",
                  "| Modell | Variante | " + " | ".join(title(key) for key in keys) + " |",
                  "|---|---|" + "---|" * len(keys)]
        for model, rows in result["rauschen"].items():
            for row in rows:
                lines.append(f"| {NAMES[model]} | {row['name']} | "
                             + " | ".join(cell(row["masse"].get(key), digits(key)) for key in keys) + " |")
        lines.append("")

    lines += ["## Weltbaukasten: Frontalbegegnung", ""]
    if frontal["modelle"]:
        meta = next(iter(frontal["modelle"].values()))["meta"]
        lines += ["Vorlage `frontal`: A und B gehen frontal aufeinander zu. „offen“ = ein Aufruf für 12 Schritte, "
                  "„Kreis“ = Umplanen nach jedem Schritt. Policy-Zeilen (6 m, `last.pt`) aus den vorhandenen Dateien "
                  f"übernommen (`{POLICY}`), nicht neu gerechnet.", "",
                  "### (a) Reaktion vor dem Zusammentreffen (ohne Eingangsrauschen, Welt 0)", "",
                  f"Reaktion: erster Schritt, in dem A mit B um mehr als {de(meta['reaktion_ab_cm'], 0)} cm von A "
                  "allein abweicht (A allein mit dem Rauschband der gemeinsamen Szene). Sie zählt nur, wenn sie nicht "
                  "nach dem Schritt des kleinsten Abstands beginnt. Kleinster Abstand zwischen den Schritten (wie "
                  "`evaluate`).", "",
                  "| Modell | Art | b [m] | Reaktion ab Schritt | Abstand davor [m] | kleinster Abstand bei Schritt | "
                  "vor dem Zusammentreffen | kleinster Abstand [m] | Wirkung am Ende [cm] | Ausgang |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for model, data in frontal["modelle"].items():
            for kind, entry in data["arten"].items():
                for offset in ("b0", "b0.3"):
                    item = entry[offset]
                    lines.append(f"| {NAMES[model]} | {KINDS[kind]} | {offset[1:].replace('.', ',')} | "
                                 f"{steps([item['reaktion_schritt']])} | {de(item['abstand_davor_m'], 2)} | "
                                 f"{item['naechster_schritt']} | {yes_count([item['vor_dem_zusammentreffen']])} | "
                                 f"{de(item.get('d_min_m'), 2)} | {de(item['wirkung_ende_cm'], 1)} | "
                                 f"{outcome_text([item['ausgang']])} |")
        policy = frontal["policy"]
        if policy:
            reaction, variants = policy["reaktion"], policy["varianten"]
            lines.append(f"| Policy (Seeds 42–46) | – | 0 | {steps([r['reaktion_schritt'] for r in reaction])} | "
                         f"{spread([r['abstand_davor_m'] for r in reaction])} | "
                         f"{steps([r['naechster_schritt'] for r in reaction])} | "
                         f"{yes_count([r['vor_dem_zusammentreffen'] for r in reaction])} | "
                         f"{spread([v['b0']['kleinster_abstand_m'] for v in variants])} | "
                         f"{spread([v['b0']['wirkung_ende_cm'] for v in variants], places=1)} | "
                         f"{outcome_text([v['b0']['ausgang'] for v in variants])} |")
            lines.append(f"| Policy (Seeds 42–46) | – | 0,3 | {steps([v['b0.3']['reaktion_schritt'] for v in variants])} | "
                         f"{spread([v['b0.3']['abstand_vor_reaktion_m'] for v in variants])} | – | – | "
                         f"{spread([v['b0.3']['kleinster_abstand_m'] for v in variants])} | "
                         f"{spread([v['b0.3']['wirkung_ende_cm'] for v in variants], places=1)} | "
                         f"{outcome_text([v['b0.3']['ausgang'] for v in variants])} |")
        lines += ["", f"### (b) Gemeinsam gegen getrennt ({meta['wiederholungen']} Wiederholungen mit Eingangsrauschen "
                  f"{de(100 * meta['rauschen_m'], 1)} cm)", "",
                  f"Zusammenstoß: kleinster Abstand unter {de(meta['schwelle_m'], 2)} m. Getrennt: A und B je allein "
                  "gerechnet (mit dem Rauschband der gemeinsamen Szene), dann der Abstand ihrer Bahnen. Gewinn durch "
                  "Wechselwirkung = Mittel von (Abstand gemeinsam − Abstand getrennt). Ablenkung: seitliche Lage von A "
                  "am Schirm mit B minus allein. MoFlow: Welt j = r mod 20.", "",
                  "| Modell | Art | Zusammenstoß gemeinsam [%] | Zusammenstoß getrennt [%] | Abstand gemeinsam [m] | "
                  "Abstand getrennt [m] | Gewinn durch Wechselwirkung [cm] | rechts [%] | links [%] | "
                  "Ablenkung [cm] |", "|---|---|---|---|---|---|---|---|---|---|"]
        for model, data in frontal["modelle"].items():
            for kind, entry in data["arten"].items():
                item = entry["rauschen"]
                lines.append(f"| {NAMES[model]} | {KINDS[kind]} | {de(100 * item['zusammenstoss_gemeinsam'], 0)} | "
                             f"{de(100 * item['zusammenstoss_getrennt'], 0)} | {de(item['abstand_gemeinsam_m'], 2)} | "
                             f"{de(item['abstand_getrennt_m'], 2)} | {de(100 * item['abstand_gewinn_m'], 1)} | "
                             f"{de(100 * item['rechts'], 0)} | {de(100 * item['links'], 0)} | "
                             f"{de(100 * item['ablenkung_m'], 1)} |")
        if policy:
            pair, variants = policy["paar"], policy["varianten"]
            lines.append(f"| Policy (Seeds 42–46) | – | {spread([p['zusammenstoss_gemeinsam'] for p in pair], 100, 0)} | "
                         f"{spread([p['zusammenstoss_getrennt'] for p in pair], 100, 0)} | "
                         f"{spread([p['abstand_gemeinsam_m'] for p in pair])} | "
                         f"{spread([p['abstand_getrennt_m'] for p in pair])} | "
                         f"{spread([p['abstand_gewinn_m'] for p in pair], 100, 1)} | "
                         f"{spread([v['rauschen']['rechts'] for v in variants], 100, 0)} | "
                         f"{spread([v['rauschen']['links'] for v in variants], 100, 0)} | "
                         f"{spread([v['rauschen']['ablenkung_m'] for v in variants], 100, 1)} |")
        lines += ["", "Ein Ausweichen ist erst belegt, wenn der Gewinn durch Wechselwirkung steigt und die Reaktion vor "
                  "dem Zusammentreffen beginnt (Abschnitt 7).", ""]
    else:
        lines += ["_Noch nicht gerechnet (`closed_loop_frontal`)._", ""]

    lines += ["## Echte Gegenbegegnungen: Seitenwahl", ""]
    if sides:
        meta = sides["meta"]
        lines += [f"Begegnungen wie `seiten_agent.py`: {meta['begegnungen_val']} auf ganz val, davon "
                  f"{meta['begegnungen']} in den {meta['szenen']} Szenen dieses Berichts "
                  f"({meta['frontal_unter_0_1']} fast frontal, |b| < {de(meta['frontal_m'], 1)} m). Seite, vorbei und "
                  "kleinster Abstand mit A und B als einzigen Personen. Bei mehreren Welten zählt jede Welt als ein "
                  "möglicher Ausgang (Mittel über die Welten). „gleiche Seite wie offen“: Kreis und offen wählen in "
                  "derselben Welt dieselbe Seite (wo beide vorbei sind).", "",
                  "| Quelle | Welten | rechts vorbei [%] | rechts, fast frontal [%] | gleiche Seite wie echt [%] | "
                  "Zusammenstoß im Paar [%] | gleiche Seite wie offen [%] |", "|---|---|---|---|---|---|---|"]
        for row in sides_rows(sides):
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    else:
        lines += ["_Noch nicht gerechnet (`closed_loop_sides`)._", ""]

    stamps = list(result["stempel"].values())
    main_worlds = ", ".join(f"{NAMES[s['modell']]} J = {s['welten']}" for s in stamps if s["satz"] == "haupt")
    side_worlds = ", ".join(f"{NAMES[s['modell']]} J = {s['welten']} ({len(s['auswahl'])} Szenen)"
                            for s in stamps if s["satz"] == "neben")
    lines += ["## Vorgehen", "",
              f"- **Szenen:** val, jede {main['stride']}. Szene ({main['geplant']} Szenen, dieselben wie Auftrag 1). "
              "Gemessen an der Kohorte von Messung A (volle echte Zukunft, zwei gültige letzte Punkte). Kontaktgrenze "
              f"{de(main['kontakt_m'], 3)} m.",
              "- **Personen:** Wer am Anker da ist, läuft alle 12 Schritte; niemand kommt hinzu, niemand geht. Alle "
              "rücken gleichzeitig vor. Die Masken folgen in jeder Runde der Regel des Loaders.",
              "- **Runde 0** ist derselbe Aufruf wie offen (Seed 42 + Szenenindex) und wird für alle Welten und "
              "Varianten nur einmal gerechnet.",
              f"- **Welten:** im Hauptsatz {main_worlds or '–'}; im Nebensatz (Dosis, Rauschen) {side_worlds or '–'}.",
              f"- **Bereich in Klammern:** 95 % aus {args.draws} Bootstrap-Ziehungen über Zeitblöcke von "
              f"{de(args.block_frames * 0.4, 0)} s ({main['bloecke']} Blöcke), wie in Auftrag 1. Benachbarte Blöcke "
              "teilen Personen; der Bereich ist eher zu schmal.",
              "- **Prüfungen:** Tests T1–T8 (`model_comparison/tests/test_closed_loop.py`) und zu Beginn jedes Laufs "
              "die Gegenproben D (Zukunft und Zielmaske ändern nichts), E (festes Rauschen gibt in jeder Runde "
              "dasselbe Band) und G (offen trifft Auftrag 1, Stufe 0). Schlägt eine fehl, bricht der Lauf ab.",
              ""]
    if result["gegenproben"]:
        lines += ["### Gegenproben zu Beginn der Läufe", "",
                  "Je Prozess eine Szene nahe der mittleren Personenzahl. G vergleicht die stetigen Maße mit "
                  "Auftrag 1 (Stufe 0); die Zählmaße (Kontakt, Stillstand, Wand, Ausgang) müssen auf demselben "
                  "Rechner genau stimmen. Auf einem anderen Rechner werden sie nur gezählt, weil eine Bahn genau "
                  "an einer Grenze kippen kann.", "",
                  "| Lauf | Prozesse | Rechner | Szenen | D: Zukunft egal, größter Wert [m] | E: Band gleich | "
                  "G: stetige Maße, größte Abweichung [m] | G: Zählmaße |",
                  "|---|---|---|---|---|---|---|---|"]
        lines += check_rows(result["gegenproben"])
        lines.append("")

    lines += ["## Rechenzeit", "", "Ein Rechenfaden je Prozess, mehrere Prozesse gleichzeitig; nur ein grober Anhalt.", "",
              "| Lauf | Minuten |", "|---|---|"]
    for name, minutes in result["rechenzeit"].items():
        lines.append(f"| {name} | {de(minutes, 1)} |")
    lines += ["", "## Herkunft", ""]
    for name, stamp in result["stempel"].items():
        lines.append(f"- Lauf `{name}`: `{stamp['stamp_id']}`, {len(stamp['auswahl'])} Szenen, Welten {stamp['welten']}, "
                     f"Format `{stamp['format']}`.")
        for model, entry in stamp["checkpoints"].items():
            lines.append(f"  - {model}: `{entry['pfad']}` (SHA-256 {entry['sha256'][:12]}…)")
    stamp = next(iter(result["stempel"].values()))
    lines.append(f"- Daten: val SHA-256 {stamp['daten_sha256']['val'][:12]}…, train {stamp['daten_sha256']['train'][:12]}…")
    (folder / "ERGEBNIS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def sides_rows(sides: dict[str, Any]) -> list[list[str]]:
    def pct(value) -> str:
        return de(None if value is None else 100 * value, 1)

    def pct_spread(values) -> str:
        return spread(values, 100, 1)

    rows = []
    echt = sides["echt"]
    rows.append(["echte Bahnen", "1", pct(echt["rechts_von_vorbei"]), pct(echt["rechts_von_vorbei_frontal"]), "100,0",
                 pct(sides["quellen"].get("echt", {}).get("mittel", {}).get("zusammenstoss")), "–"])
    sources = sides["quellen"]
    for key, label in (("cvm", "konstante Geschwindigkeit"), ("agent", "Agenten-Policy (Seeds 42–46)"),
                       ("gru", "Social-GRU")):
        members = [name for name in sources if (name.startswith("agent_s") if key == "agent" else name == key)]
        if not members:
            continue
        get = lambda field: [sources[name]["mittel"][field] for name in members]  # noqa: E731
        rows.append([label, "1", pct_spread(get("rechts_von_vorbei")), pct_spread(get("rechts_von_vorbei_frontal")),
                     pct_spread(get("gleiche_seite_wie_echt")), pct_spread(get("zusammenstoss")), "–"])
    for model in MOFLOW:
        for source in ("offen", "kreis1"):
            entry = sources.get(f"{model} {source}")
            if entry is None:
                continue
            mean = entry["mittel"]
            same = entry.get("gleiche_seite_wie_offen", {}).get("mittel")
            rows.append([f"{NAMES[model]}, {KINDS[source]}", str(entry["welten"]), pct(mean["rechts_von_vorbei"]),
                         pct(mean["rechts_von_vorbei_frontal"]), pct(mean["gleiche_seite_wie_echt"]),
                         pct(mean["zusammenstoss"]), pct(same)])
    return rows


# Ablauf --------------------------------------------------------------------------------------

def main(argv=None) -> None:
    from model_comparison.worldbuilder.metrics import BOOTSTRAP_DRAWS

    parser = argparse.ArgumentParser(description="Bericht: MoFlow im geschlossenen Kreis gegen offen.")
    parser.add_argument("--ordner", default="outputs/abschluss_20261115/kreis")
    parser.add_argument("--block-frames", type=int, default=20, help="Länge eines Zeitblocks in Bildern (0,4 s je Bild)")
    parser.add_argument("--draws", type=int, default=BOOTSTRAP_DRAWS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--kein-pdf", action="store_true", help="nur Markdown und JSON, keine LaTeX-Fassung")
    args = parser.parse_args(argv)
    folder = Path(args.ordner)
    folder = folder if folder.is_absolute() else ROOT / folder
    runs = find_runs(folder)
    missing = [f"{model} {kind}" for model, kind in EXPECTED if (model, kind) not in runs]
    unfinished = [f"{model} {kind}: {len(run['fertig'])} von {len(run['geplant'])}" for (model, kind), run in runs.items()
                  if len(set(run["fertig"]) & set(run["geplant"])) < len(run["geplant"])]
    frames, draws, seed = args.block_frames, args.draws, args.seed

    # Hauptsatz und Bezug: gemeinsame fertige Szenen
    chosen = [key for key in runs if key[1] in ("haupt", "bezug")]
    if not chosen:
        raise SystemExit("Weder Hauptsatz noch Bezug gerechnet")
    chosen.sort(key=lambda key: (key[1] != "bezug", key))  # Bezug zuerst, falls da
    common = sorted(set.intersection(*(set(runs[key]["fertig"]) for key in chosen)))
    scenes = Scenes(folder, runs, chosen, common)
    summary = Summary(scenes, frames, draws, seed)
    stamp = runs[chosen[0]]["stamp"]
    keys = [key for _, group in MAIN for key in group]
    rows = []
    for family, label, members in REFERENCE:
        if all(name in scenes.values for name in members):
            rows.append({"name": label, "quellen": list(members),
                         "masse": {key: (None if family == "echt" and key in ("ade_m", "fde_m")
                                         else summary.entry(members, key)) for key in keys}})
    for model in MOFLOW:
        if (model, "haupt") not in runs:
            continue
        worlds = runs[(model, "haupt")]["stamp"]["welten"]
        for source in ("offen20", "offen", "kreis1"):
            name = f"{model}|haupt|{source}"
            if name in scenes.values:
                label = f"{NAMES[model]}, {KINDS[source]}" + ("" if source == "offen20" else f" ({worlds} Welten)")
                rows.append({"name": label, "quellen": [name], "masse": {key: summary.entry((name,), key) for key in keys}})
    main_result = {"szenen": scenes.indices, "fertig": scenes.done, "geplant": len(stamp["auswahl"]),
                   "stride": stamp["stride"],
                   "aufnahmen": scenes.recordings, "bloecke": summary.blocks.count, "kontakt_m": stamp["kontakt_m"],
                   "laeufe": [f"{model} {kind}" for model, kind in chosen], "zeilen": rows}

    # Gepaart Kreis − offen, Entscheidung, Veränderung der Bahnen
    differences, decisions, changes = {}, {}, {}
    for model in MOFLOW:
        if f"{model}|haupt|kreis1" not in scenes.values:
            continue
        first, second = f"{model}|haupt|kreis1", f"{model}|haupt|offen"
        differences[model] = {key: summary.difference(first, second, key) for key in PAIRED}
        decisions[model] = {"unterschied": differences[model]["kontakt"],
                            "ergebnis": verdict(differences[model]["kontakt"], len(scenes.recordings))}
        planned = scenes.values[first].get("plan_tempo_ende_rel")  # [J,R,n]
        rounds = None if planned is None else int(planned.shape[1])
        plan_rows, plan_check = [], None
        if rounds:
            for number in sorted({0, rounds // 2, rounds - 1}):
                plan_rows.append({"plan": number + 1, "eintrag": summary.entry((first,), "plan_tempo_ende_rel", plan=number)})
            open_end = scenes.values[second]["k_tempo_ende_rel"].astype(np.float64)
            plan_check = float(np.nanmax(np.abs(planned[:, 0].astype(np.float64) - open_end)))
        changes[model] = {"masse": {key: summary.entry((first,), key)
                                    for key in ("abw_offen_mittel_cm", "abw_offen_ende_cm", "umplanen_cm")},
                          "plaene": plan_rows, "runden": rounds, "plan1_abweichung_von_offen": plan_check}
    teacher = joint_verdict([decisions.get(model, {}).get("ergebnis") for model in ("teacher_d1_s42", "teacher_d1_s43")])
    student = decisions.get("student", {}).get("ergebnis") or "noch offen"

    # Dosis und Rauschen: Haupt- und Nebensatz desselben Modells auf den Szenen des Nebensatzes
    dose, noise = {}, {}
    for model in DOSE_MODELS:
        pair_runs = [(model, "haupt"), (model, "neben")]
        if not all(key in runs for key in pair_runs):
            continue
        indices = sorted(set(runs[(model, "neben")]["fertig"]) & set(runs[(model, "haupt")]["fertig"]))
        if not indices:
            continue
        part = Scenes(folder, runs, pair_runs, indices)
        local = Summary(part, frames, draws, seed)
        worlds = runs[(model, "neben")]["stamp"]["welten"]
        reference = f"{model}|neben|offen"
        shift = max(float(np.nanmax(np.abs(part.values[reference][key].astype(np.float64)
                                           - part.values[f"{model}|haupt|offen"][key][:worlds])))
                    for key in ("kontakt", "ade_m"))
        dose_rows = []
        for k, kind, source in DOSE:
            name = f"{model}|{kind}|{source}"
            row = {"k": k, "quelle": name,
                   "masse": {key: (None if k == 12 and key == "umplanen_cm" else local.entry((name,), key, worlds))
                             for key in ("kontakt", "paar_kontakt", "tempo_ende_rel", "ade_m", "umplanen_cm")}}
            row["kontakt_minus_offen"] = None if k == 12 else local.difference(name, reference, "kontakt", worlds)
            dose_rows.append(row)
        dose[model] = {"szenen": len(part.indices), "welten": worlds, "zeilen": dose_rows, "welten_abweichung": shift,
                       "sekunden_nebensatz": sum(seconds for name, seconds in part.seconds.items()
                                                 if name.startswith(f"{model}|neben|"))}
        noise[model] = [
            {"name": label, "quelle": name,
             "masse": {key: (None if name.endswith("offen") and key == "umplanen_cm" else local.entry((name,), key, worlds))
                       for key in ("umplanen_cm", "a_seitlich_rms", "rest_cm", "kontakt")}}
            for label, name in (("offen", reference), ("Kreis, Rauschen fest", f"{model}|haupt|kreis1"),
                                ("Kreis, Rauschen frisch", f"{model}|neben|kreis1_frisch"))]

    frontal = load_frontal(folder)
    checks = load_checks(folder)
    sides_path = folder / "seiten" / "seiten_kreis.json"
    sides = json.loads(sides_path.read_text(encoding="utf-8")) if sides_path.exists() else None
    spdiff = load_spdiff(frames, draws, seed)
    missing_frontal = [NAMES[model] for model in MOFLOW if model not in frontal["modelle"]]
    parts = []
    if missing:
        parts.append("fehlt: " + ", ".join(missing))
    if unfinished:
        parts.append("unfertig: " + "; ".join(unfinished))
    if missing_frontal:
        parts.append("Weltbaukasten fehlt für " + ", ".join(missing_frontal))
    if sides is None:
        parts.append("Seitenwahl fehlt")
    preliminary = "; ".join(parts) or None

    timing: dict[str, float] = {}
    for model, kind in chosen:
        if kind == "bezug":
            timing["Bezugsmodelle"] = sum(seconds for name, seconds in scenes.seconds.items() if "|" not in name) / 60
        else:
            prefix = f"{model}|{kind}|"
            timing[f"{NAMES[model]}, Hauptsatz"] = sum(seconds for name, seconds in scenes.seconds.items()
                                                      if name.startswith(prefix) and not name.endswith("|offen20")) / 60
    for model, item in dose.items():
        timing[f"{NAMES[model]}, Nebensatz ({item['szenen']} Szenen)"] = item["sekunden_nebensatz"] / 60
    for model, data in frontal["modelle"].items():
        timing[f"{NAMES[model]}, Weltbaukasten"] = sum(entry["sekunden"] for entry in data["arten"].values()) / 60

    result = {"vorlaeufig": preliminary, "haupt": main_result, "spdiff": spdiff, "unterschied": differences,
              "entscheidung": {"modelle": decisions, "teacher": teacher, "student": student},
              "veraenderung": changes, "dosis": dose, "rauschen": noise, "frontal": frontal, "seiten": sides,
              "gegenproben": checks,
              "rechenzeit": timing, "stempel": {f"{model} {kind}": run["stamp"] for (model, kind), run in runs.items()},
              "bootstrap": {"block_bilder": frames, "ziehungen": draws, "seed": seed}}
    if dose:
        plot(dose, folder / "kreis", preliminary)
    write_report(folder, result, args)
    stamps = result.pop("stempel")
    result["laeufe"] = {name: stamp_["stamp_id"] for name, stamp_ in stamps.items()}
    (folder / "kreis.json").write_text(json.dumps(result, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"{folder / 'ERGEBNIS.md'}: {len(scenes.indices)} von {main_result['geplant']} Szenen"
          + (f" – VORLÄUFIG ({preliminary})" if preliminary else ""))
    print(f"Entscheidung: Teacher {teacher}; Student {student}")
    if not args.kein_pdf:
        from model_comparison.report_tex import build

        build(folder / "ERGEBNIS.md")


if __name__ == "__main__":
    main()
