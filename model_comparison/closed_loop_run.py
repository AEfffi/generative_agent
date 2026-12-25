"""MoFlow im geschlossenen Kreis auf val (Auftrag 4): Bahnen und Maße je Szene speichern.

    .venv/bin/python -m model_comparison.closed_loop_run --modell teacher_d1_s42 --satz haupt --teil 0/2
    .venv/bin/python -m model_comparison.closed_loop_run --modell teacher_d1_s42 --satz neben --jede 2 --teil 0/2
    .venv/bin/python -m model_comparison.closed_loop_run --modell student --satz haupt
    .venv/bin/python -m model_comparison.closed_loop_run --modell bezug --satz bezug
    .venv/bin/python -m model_comparison.closed_loop_report

Auf dem Cluster (alle sechs Läufe und der Weltbaukasten in einem CPU-Job): ``model_comparison/server/submit_kreis.sh``,
Abholen mit ``model_comparison/server/download_kreis.sh``. Dort gilt ``--toleranz-g 1e-4`` (anderer Prozessor als
Auftrag 1, Zählmaße werden nur gezählt); ``--nur-stempel`` schreibt vor den parallelen Prozessen nur den Stempel.

Bauanleitung: ``docs/Bauanleitung_geschlossener_Kreis_2026-11-16.md``. Es wird nichts trainiert; gerechnet wird nur
auf val, auf denselben Szenen wie die Ausdünnungskurve (jede 3. Szene, 125) und mit denselben Maßen.

Quellen je Satz
---------------
* ``haupt``: ``offen`` (Welten j < J), ``offen20`` (alle 20 Zukünfte, Gegenprobe zu Auftrag 1) und ``kreis1``
  (Umplanen nach jedem Schritt, Rauschen fest).
* ``neben``: ``offen`` (j < J), ``kreis2`` und ``kreis4`` (Umplanen alle 2 bzw. 4 Schritte) und ``kreis1_frisch``
  (Umplanen nach jedem Schritt, frisches Rauschen).
* ``bezug``: die schnellen Bezugsmodelle, so wie sie sind (echte Bahnen, konstante Geschwindigkeit, Social-GRU,
  Agenten-Policy Seeds 42–46). Sie rechnen schon Schritt für Schritt; gebraucht werden sie hier nur für die neuen
  Maße (Tempo am Ende, Seitenwahl). Ihre übrigen Maße prüft die Gegenprobe gegen Auftrag 1.

Runde 0 ist für alle Welten und Quellen eines Satzes derselbe Aufruf wie offen und wird nur einmal gerechnet.

Maße je Quelle, je Welt ([J,n], Ausgang [J,3,P])
------------------------------------------------
Alles aus ``thinning_run.Runner.measure`` (Kontakt, Ausgang der Gegenbegegnungen, kleinster Abstand, hinter der
Wand, steht am Ende, Tempo, ADE/FDE), gemessen an der Kohorte von Messung A wie in Auftrag 1. Dazu:
``k_tempo_ende_rel`` (Tempo der letzten 3 Schritte relativ zum beobachteten), ``abw_offen_mittel_m`` und
``abw_offen_ende_m`` (Abstand zur offenen Bahn derselben Welt), ``umplanen_cm`` (wie stark sich der Plan beim
Umplanen ändert), ``plan_tempo_ende_rel`` [J,R,n] (geplantes Tempo am Ende jedes Plans, wie
``k_tempo_ende_rel``; Plan 0 ist offen), ``rest_cm`` und
``a_seitlich_rms`` (Sprünge: Rest nach der Parabel und seitliche Beschleunigung, wie ``behavior.measure_tracks``;
``Runner.measure`` gibt sie nicht weiter) und ``bahnen`` [J,n,H,2] (Kohorte, für die Seitenwahl).

Gegenprobe zu Beginn jedes Prozesses (``--pruefen``): Zukunft und Zielmaske ändern die Vorhersage nicht (D),
festes Rauschen gibt in Runde 1 dasselbe Band wie in Runde 0 (E), und offen mit allen 20 Zukünften trifft die
Werte von Auftrag 1 auf Stufe 0 genau (G).

Ergebnis: je Szene ``teile/<modell>/<satz>/szene_<index>.npz``. Vorhandene Dateien werden übersprungen, ein
abgebrochener Lauf lässt sich also einfach neu starten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from model_comparison import thinning_run
from model_comparison.closed_loop import (FRESH_SEED_STEP, SuitePredictor, advance_raw, fixed_seed, fresh_seed,
                                          replan_change, rollout)
from simple_social_step import ROOT

FORMAT = "closed_loop_run/v3"  # v2: dazu rest_cm und a_seitlich_rms; v3: plan_tempo_ende_rel je Person
MOFLOW = ("student", "teacher_d1_s42", "teacher_d1_s43")
REFERENCE = ("echt", "cvm", "gru", "agent_s42", "agent_s43", "agent_s44", "agent_s45", "agent_s46")
SETS = {  # Satz -> Quellen (Name, Umplanen alle k Schritte, Rauschen)
    "haupt": (("kreis1", 1, "fest"),),
    "neben": (("kreis2", 2, "fest"), ("kreis4", 4, "fest"), ("kreis1_frisch", 1, "frisch")),
    "bezug": (),
}
WORLDS = {"haupt": {"student": 5, "teacher_d1_s42": 3, "teacher_d1_s43": 3}, "neben": 2}  # Bauanleitung, Abschnitt 3
THINNING = "outputs/abschluss_20261115/ausduennung"  # Auftrag 1, Stufe 0 als Gegenprobe
CHECK_TOLERANCE = 1e-6  # Gegenprobe G: beide Seiten float32 aus derselben Rechnung
CHECK_KEYS = ("kontakt", "endstillstand", "stillstand_s", "ade_m", "fde_m", "wand", "k_tempo_rel", "k_netto_m",
              "k_bogen_m", "k_naechster_m", "ausgang")
# Anteile über die Zukünfte: Liegt eine Bahn genau an einer Grenze, kann eine Rechenungenauigkeit sie kippen (wie
# COUNTS in server/probe_check.py). Auf demselben Rechner wie Auftrag 1 müssen auch sie genau stimmen.
CHECK_COUNTS = ("kontakt", "endstillstand", "stillstand_s", "wand", "ausgang")


def jumps(tracks: np.ndarray, normal: np.ndarray, dt: float) -> dict[str, np.ndarray]:
    """``rest_cm`` und ``a_seitlich_rms`` [K,n] für Bahnen [K,n,T+1,2] ab dem Anker, Formel wie ``measure_tracks``."""
    from moflow_objectives.behavior import parabola

    side = np.einsum("knti,ni->knt", tracks - tracks[:, :, :1], normal)  # NaN ohne Laufrichtung
    smooth = side @ parabola(side.shape[-1]).T
    return {"rest_cm": 100 * np.sqrt(((side - smooth) ** 2).mean(-1)),
            "a_seitlich_rms": np.sqrt(((np.diff(side, n=2, axis=2) / dt ** 2) ** 2).mean(-1))}


def sha256_text(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


class ClosedLoopRunner:
    def __init__(self, args):
        from moflow_objectives.behavior import END_STEPS

        self.args, self.end_steps = args, END_STEPS
        self.moflow = args.modell in MOFLOW
        names = [args.modell] if self.moflow else list(REFERENCE)
        thin_args = ["--gruppe", "schnell", "--modelle", *names, "--stride", str(args.stride)]
        if args.max_szenen:
            thin_args += ["--max-szenen", str(args.max_szenen)]
        self.runner = runner = thinning_run.Runner(thinning_run.parse_args(thin_args))
        self.suite, self.layout, self.settings = runner.suite, runner.layout, runner.settings
        self.key = thinning_run.SUITE_KEYS[args.modell] if self.moflow else None
        self.worlds = (args.welten or (WORLDS["haupt"][args.modell] if args.satz == "haupt" else WORLDS["neben"])
                       if self.moflow else 1)
        numbers = list(range(len(runner.indices)))[::args.jede]
        self.numbers = numbers
        self.mine = numbers[args.part::args.parts]
        self.sources = [{"name": name, "k": k, "rauschen": noise} for name, k, noise in SETS[args.satz]]
        self.stamp = {
            "format": FORMAT, "modell": args.modell, "satz": args.satz, "quellen": self.sources,
            "bezugsmodelle": None if self.moflow else list(REFERENCE), "welten": self.worlds, "jede": args.jede,
            "stride": args.stride, "indizes": runner.indices, "auswahl": [runner.indices[n] for n in numbers],
            "model_seed": thinning_run.MODEL_SEED, "frisch_schritt": FRESH_SEED_STEP, "kontakt_m": runner.contact_m,
            "passage_m": runner.pass_margin_m, "szenen": runner.stamp["szenen"],
            "checkpoints": runner.stamp["checkpoints"], "daten_sha256": runner.stamp["daten_sha256"],
        }
        self.stamp_id = sha256_text(self.stamp)

    # Messen -------------------------------------------------------------------------------------

    def observed(self, number: int) -> np.ndarray:
        """Beobachtetes Tempo [n] der Kohorte; NaN ohne Laufrichtung (wie ``behavior.measure_tracks``)."""
        layout = self.layout
        span = slice(int(layout.offsets[number]), int(layout.offsets[number + 1]))
        speed = layout.person["tempo_beobachtet_mps"][span].astype(np.float64)
        return np.where(np.isfinite(layout.person["links"][span][:, 0]), speed, np.nan)

    def store(self, output: dict[str, np.ndarray], name: str, future: np.ndarray, number: int, recording: str, *,
              open_tracks: np.ndarray | None = None, plans: list | None = None, k: int | None = None,
              seconds: float = 0.0, keep_tracks: bool = True) -> None:
        """Maße einer Quelle; ``future`` [J,n,H,2] sind die Bahnen der Kohorte (ohne Anker)."""
        layout, dt = self.layout, self.settings.dt
        rows, pairs = layout.rows[number], layout.pairs[number]
        anchor = layout.anchors[number]
        worlds, persons = future.shape[:2]
        start = np.broadcast_to(anchor[None, :, None], (1, persons, 1, 2))
        measured = []
        for world in range(worlds):  # je Welt einzeln, damit der Bericht beliebige Welten mitteln kann
            values, outcome = self.runner.measure(np.concatenate([start, future[world:world + 1]], axis=2), number,
                                                  np.arange(persons), pairs, recording)
            fractions = (np.stack([(outcome == code).mean(0) for code in range(3)]) if outcome.shape[1]
                         else np.zeros((3, 0)))
            measured.append((values, fractions))
        for key in measured[0][0]:
            if key in ("ade_min_m", "fde_min_m"):  # je Welt dasselbe wie ADE/FDE
                continue
            parts = [values[key] for values, _ in measured]
            stacked = np.concatenate(parts, axis=0) if key.startswith("k_") else np.stack(parts)
            output[f"{name}|{key}"] = stacked.astype(np.float32)
        output[f"{name}|ausgang"] = np.stack([fractions for _, fractions in measured]).astype(np.float32)
        observed = self.observed(number)
        tracks = np.concatenate([np.broadcast_to(anchor[None, :, None], (worlds, persons, 1, 2)), future], axis=2)
        speed = np.linalg.norm(np.diff(tracks, axis=2), axis=-1) / dt  # [J,n,H]
        output[f"{name}|k_tempo_ende_rel"] = (speed[..., -self.end_steps:].mean(-1) / observed).astype(np.float32)
        span = slice(int(layout.offsets[number]), int(layout.offsets[number + 1]))
        for key, value in jumps(tracks, layout.person["links"][span].astype(np.float64), dt).items():
            output[f"{name}|{key}"] = value.astype(np.float32)
        if open_tracks is not None:
            shift = np.linalg.norm(future - open_tracks, axis=-1)  # [J,n,H]
            output[f"{name}|abw_offen_mittel_m"] = shift.mean(-1).astype(np.float32)
            output[f"{name}|abw_offen_ende_m"] = shift[..., -1].astype(np.float32)
        if plans is not None:
            output[f"{name}|umplanen_cm"] = np.stack([100 * replan_change(world, k)[rows] for world in plans]).astype(np.float32)
            planned = [[np.linalg.norm(np.diff(plan[rows], axis=1), axis=-1)[:, -self.end_steps:].mean(-1) / dt / observed
                        for plan in world] for world in plans]  # je Welt, Plan und Person
            output[f"{name}|plan_tempo_ende_rel"] = np.asarray(planned, dtype=np.float32)  # [J,R,n]
        if keep_tracks:
            output[f"{name}|bahnen"] = future.astype(np.float32)
        output[f"{name}|sekunden"] = np.asarray(seconds, dtype=np.float64)

    # Szene --------------------------------------------------------------------------------------

    def scene(self, number: int) -> dict[str, np.ndarray]:
        layout, settings = self.layout, self.settings
        index = int(layout.scenes[number]["index"])
        item = self.runner.wrapped[index]
        ids = item["agent_ids"].numpy()
        raw0 = self.runner.raw_scenes[index]
        if not np.array_equal(np.asarray(raw0["agent_ids"]), ids) or not bool(item["context_mask"].all()):
            raise ValueError(f"Szene {index}: Rohszene und Datensatz passen nicht zusammen")
        rows, pairs = layout.rows[number], layout.pairs[number]
        recording = str(item["recording_name"])
        seed = thinning_run.MODEL_SEED + index
        output: dict[str, np.ndarray] = {
            "r_person": ids[rows], "r_zeile": np.asarray(rows, dtype=np.int64),
            "p_a": ids[rows[pairs[:, 0]]] if len(pairs) else np.zeros(0, dtype=ids.dtype),
            "p_b": ids[rows[pairs[:, 1]]] if len(pairs) else np.zeros(0, dtype=ids.dtype),
            "p_art": layout.pair["art"][layout.pair["szene"] == number],
        }
        names: list[str] = []
        if len(rows):
            if self.moflow:
                names = self._moflow(output, raw0, number, recording, seed)
            else:
                names = self._reference(output, index, ids, number, recording, seed)
        output["meta"] = np.array(json.dumps({
            "stamp": self.stamp_id, "index": index, "aufnahme": recording, "leer": not len(rows),
            "start_frame": int(layout.scenes[number]["start_frame"]), "personen": int(len(ids)),
            "kohorte": int(len(rows)), "quellen": names, "welten": self.worlds}))
        return output

    def _moflow(self, output, raw0, number, recording, seed) -> list[str]:
        rows, horizon = self.layout.rows[number], self.settings.future_frames
        predict = SuitePredictor(self.suite, self.key)
        began = time.perf_counter()
        first = predict(raw0, seed)  # Runde 0 = offen, alle 20 Zukünfte
        spent = time.perf_counter() - began
        if self.worlds > first.shape[0]:
            raise ValueError(f"{self.worlds} Welten, aber nur {first.shape[0]} Zukünfte")
        names = []
        if self.args.satz == "haupt":
            self.store(output, "offen20", first[:, rows], number, recording, seconds=spent, keep_tracks=False)
            names.append("offen20")
        open_tracks = first[:self.worlds, rows]
        self.store(output, "offen", open_tracks, number, recording, seconds=spent)
        names.append("offen")
        for source in self.sources:
            seeds = (fixed_seed if source["rauschen"] == "fest" else fresh_seed)(seed)
            began = time.perf_counter()
            tracks, plans = rollout(raw0, predict, k=source["k"], worlds=range(self.worlds), seed_of_round=seeds,
                                    horizon=horizon, first=first)
            self.store(output, source["name"], tracks[:, rows], number, recording, open_tracks=open_tracks,
                       plans=plans, k=source["k"], seconds=time.perf_counter() - began)
            names.append(source["name"])
        return names

    def _reference(self, output, index, ids, number, recording, seed) -> list[str]:
        rows = self.layout.rows[number]
        batches = self.runner.batches(index, ids)
        for name in REFERENCE:
            began = time.perf_counter()
            if name == "echt":
                future = self.layout.truth[number][None]
            else:
                future = self.runner.predict(name, batches, seed, None, {})[:, rows]
            self.store(output, name, future, number, recording, seconds=time.perf_counter() - began)
        return list(REFERENCE)

    # Gegenprobe ---------------------------------------------------------------------------------

    def check(self, number: int) -> dict[str, Any]:
        """D, E (nur MoFlow) und G an einer Szene; bricht ab, wenn etwas nicht stimmt."""
        layout = self.layout
        index = int(layout.scenes[number]["index"])
        raw0, seed = self.runner.raw_scenes[index], thinning_run.MODEL_SEED + index
        result: dict[str, Any] = {"index": index, "personen": int(len(raw0["agent_ids"]))}
        first = None
        if self.moflow:
            predict = SuitePredictor(self.suite, self.key, record=True)
            first = predict(raw0, seed)
            tape = predict.last_tape
            garbage = dict(raw0)
            garbage["fut_traj"] = np.random.default_rng(index).normal(0.0, 5.0, np.asarray(raw0["fut_traj"]).shape)
            garbage["future_valid_mask"] = np.ones(np.asarray(raw0["future_valid_mask"]).shape, dtype=bool)
            garbage["target_mask"] = np.asarray(raw0["past_valid_mask"], dtype=bool).all(1)
            result["D_zukunft_egal_m"] = float(np.abs(predict(garbage, seed) - first).max())
            predict(advance_raw(raw0, first[0][:, :1]), fixed_seed(seed)(1))
            result["E_band_gleich"] = bool(len(tape) == len(predict.last_tape) and
                                           all(torch.equal(a, b) for a, b in zip(tape, predict.last_tape)))
            if result["D_zukunft_egal_m"] > thinning_run.CHECK_TOLERANCE_M or not result["E_band_gleich"]:
                raise RuntimeError(f"Gegenprobe D/E fehlgeschlagen: {result}")
        result["G_auftrag1"] = self.check_thinning(number, first)
        return result

    def check_thinning(self, number: int, first: np.ndarray | None = None) -> dict[str, Any]:
        """G: offen mit allen 20 Zukünften (bzw. die Bezugsmodelle) gegen Auftrag 1, Stufe 0, dieselbe Szene."""
        index = int(self.layout.scenes[number]["index"])
        folder = Path(self.args.auftrag1)
        folder = folder if folder.is_absolute() else ROOT / folder
        path = folder / "teile" / "schnell" / f"szene_{index:04d}.npz"
        if not path.exists():
            return {"fehlt": str(path)}
        thin = np.load(path)
        output: dict[str, np.ndarray] = {}
        output_rows = self.layout.rows[number]
        item = self.runner.wrapped[index]
        recording = str(item["recording_name"])
        if self.moflow:
            if first is None:
                first = SuitePredictor(self.suite, self.key)(self.runner.raw_scenes[index], thinning_run.MODEL_SEED + index)
            self.store(output, self.args.modell, first[:, output_rows], number, recording, keep_tracks=False)
            names = [self.args.modell]
        else:
            self._reference(output, index, item["agent_ids"].numpy(), number, recording, thinning_run.MODEL_SEED + index)
            names = list(REFERENCE)
        level, pair_level = thin["r_stufe"] == 0, thin["p_stufe"] == 0
        if not np.array_equal(thin["r_person"][level], item["agent_ids"].numpy()[output_rows]):
            raise RuntimeError(f"Szene {index}: Kohorte weicht von Auftrag 1 ab")
        tolerance = self.args.toleranz_g
        strict = tolerance <= CHECK_TOLERANCE  # derselbe Rechner: auch die Zählmaße genau
        worst: dict[str, float] = {}
        counts = {"verschieden": 0, "werte": 0, "groesste": 0.0}
        for name in names:
            for key in CHECK_KEYS:
                mine = output[f"{name}|{key}"].astype(np.float64)
                theirs = thin[f"{name}|{key}"][..., pair_level if key == "ausgang" else level].astype(np.float64)
                if not key.startswith("k_"):  # dort gemittelt über die Zukünfte, hier je Welt gespeichert
                    mine = np.float32(mine.mean(0)).astype(np.float64)
                if mine.shape != theirs.shape:
                    raise RuntimeError(f"G {name}|{key}: Form {mine.shape} gegen {theirs.shape}")
                if not np.array_equal(np.isfinite(mine), np.isfinite(theirs)):
                    raise RuntimeError(f"G {name}|{key}: fehlende Werte an verschiedenen Stellen")
                gap = np.abs(np.nan_to_num(mine, nan=0.0) - np.nan_to_num(theirs, nan=0.0))
                if key in CHECK_COUNTS and not strict:
                    counts["verschieden"] += int((gap > CHECK_TOLERANCE).sum())
                    counts["werte"] += int(gap.size)
                    counts["groesste"] = max(counts["groesste"], float(gap.max()) if gap.size else 0.0)
                    continue
                worst[f"{name}|{key}"] = float(gap.max()) if gap.size else 0.0
        result = {"groesste_abweichung": max(worst.values()), "schluessel": max(worst, key=worst.get),
                  "toleranz": tolerance, "zaehlmasse_genau": strict}
        if not strict:  # anderer Rechner: Zählmaße nur melden
            result.update({"zaehlmasse_verschieden": counts["verschieden"], "zaehlmasse_werte": counts["werte"],
                           "zaehlmasse_groesste": counts["groesste"]})
        if result["groesste_abweichung"] > tolerance:
            raise RuntimeError(f"Gegenprobe G (Auftrag 1) fehlgeschlagen: {result}")
        return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="MoFlow im geschlossenen Kreis auf val: Bahnen und Maße je Szene.")
    parser.add_argument("--modell", choices=[*MOFLOW, "bezug"], required=True)
    parser.add_argument("--satz", choices=sorted(SETS), required=True)
    parser.add_argument("--welten", type=int, help="Welten j = 0 … J−1 (Standard: Bauanleitung, Abschnitt 3)")
    parser.add_argument("--jede", type=int, default=1, help="nur jede N-te der Szenen (Nebensatz beim Teacher: 2)")
    parser.add_argument("--output-dir", default="outputs/abschluss_20261115/kreis")
    parser.add_argument("--auftrag1", default=THINNING, help="Ordner von Auftrag 1 für die Gegenprobe G")
    parser.add_argument("--stride", type=int, default=3, help="jede wievielte val-Szene (wie Auftrag 1)")
    parser.add_argument("--teil", default="0/1", help="i/n: dieser Prozess rechnet jede n-te Szene der Liste ab der i-ten")
    parser.add_argument("--max-szenen", type=int, help="nur die ersten Szenen (Probelauf)")
    parser.add_argument("--pruefen", type=int, default=1, help="so viele Szenen zuerst gegenprüfen (D, E, G)")
    parser.add_argument("--toleranz-g", type=float, default=CHECK_TOLERANCE,
                        help="G: größte erlaubte Abweichung der stetigen Maße zu Auftrag 1. Standard 1e-6 (derselbe "
                             "Rechner, dann auch Zählmaße genau). Auf einem anderen Rechner (Server) 1e-4 wie "
                             "server/probe_check.py; Zählmaße (Kontakt, Stillstand, Wand, Ausgang) werden dann nur "
                             "gemeldet, weil eine Bahn genau an einer Grenze kippen kann")
    parser.add_argument("--nur-stempel", action="store_true",
                        help="nur lauf_<modell>_<satz>.json schreiben (oder prüfen) und beenden (vor parallelen Prozessen)")
    parser.add_argument("--num-threads", type=int, default=1)
    args = parser.parse_args(argv)
    if not 0 < args.toleranz_g <= thinning_run.CHECK_TOLERANCE_M:
        parser.error(f"--toleranz-g zwischen 0 und {thinning_run.CHECK_TOLERANCE_M}")
    if (args.modell == "bezug") != (args.satz == "bezug"):
        parser.error("--modell bezug gehört zu --satz bezug und umgekehrt")
    if args.jede < 1 or (args.welten is not None and not 1 <= args.welten <= 20):
        parser.error("--jede mindestens 1, --welten zwischen 1 und 20")
    part, parts = (int(value) for value in args.teil.split("/"))
    if not 0 <= part < parts:
        parser.error("--teil i/n mit 0 <= i < n")
    args.part, args.parts = part, parts
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    torch.set_num_threads(args.num_threads)
    output = Path(args.output_dir)
    output = output if output.is_absolute() else ROOT / output
    folder = output / "teile" / args.modell / args.satz
    folder.mkdir(parents=True, exist_ok=True)
    began = time.time()
    runner = ClosedLoopRunner(args)
    stamp_file = output / f"lauf_{args.modell}_{args.satz}.json"
    if stamp_file.exists():
        if json.loads(stamp_file.read_text(encoding="utf-8"))["stamp_id"] != runner.stamp_id:
            raise SystemExit(f"{stamp_file} gehört zu einem Lauf mit anderen Einstellungen; anderen Ausgabeordner wählen")
    else:
        stamp_file.write_text(json.dumps({"stamp_id": runner.stamp_id, **runner.stamp}, indent=2, ensure_ascii=False),
                              encoding="utf-8")
    if args.nur_stempel:
        print(f"{stamp_file.name}: Stempel {runner.stamp_id} ({len(runner.numbers)} Szenen, Welten {runner.worlds})",
              flush=True)
        return
    label = f"[{args.modell} {args.satz} {args.teil}]"
    print(f"{label} {len(runner.mine)} von {len(runner.numbers)} Szenen, Welten {runner.worlds}, Quellen "
          f"{[source['name'] for source in runner.sources] or list(REFERENCE)}, geladen in {time.time() - began:.0f} s",
          flush=True)
    sizes = np.array([runner.layout.scenes[number]["personen"] for number in runner.mine])
    checks = []
    filled = np.array([len(runner.layout.rows[number]) > 0 for number in runner.mine], dtype=bool)  # mit Kohorte
    order = [position for position in np.argsort(np.abs(sizes - np.median(sizes[filled] if filled.any() else sizes)),
                                                 kind="stable") if filled[position]]
    for position in order[:args.pruefen]:
        checks.append(runner.check(runner.mine[int(position)]))  # bricht ab, wenn etwas nicht stimmt
        print(f"{label} Gegenprobe: {json.dumps(checks[-1], ensure_ascii=False)}", flush=True)
    if checks:  # für den Bericht
        (output / "pruefungen").mkdir(exist_ok=True)
        (output / "pruefungen" / f"{args.modell}_{args.satz}_{args.part}von{args.parts}.json").write_text(
            json.dumps({"stamp_id": runner.stamp_id, "modell": args.modell, "satz": args.satz, "teil": args.teil,
                        "rechner": f"{platform.system()} {platform.machine()}", "gegenproben": checks},
                       indent=1, ensure_ascii=False), encoding="utf-8")
    for count, number in enumerate(runner.mine, start=1):
        index = runner.runner.indices[number]
        target = folder / f"szene_{index:04d}.npz"
        if target.exists():
            continue
        start = time.time()
        result = runner.scene(number)
        temporary = target.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **result)
        temporary.replace(target)
        print(f"{label} Szene {index} ({count}/{len(runner.mine)}, {runner.layout.scenes[number]['personen']} Personen) "
              f"in {time.time() - start:.1f} s; seit Start {(time.time() - began) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
