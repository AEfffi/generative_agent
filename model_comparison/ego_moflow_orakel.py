"""Orakel-Wahl im Fächer von Ego-MoFlow (11.12.2026): Diagnose, kein Modell, nichts trainiert, nur val.

Vorabfestlegung: ``docs/Orakel_Vorabfestlegung_2026-12-11.md``. Frage: Wie viel Kontakt lässt sich allein durch die
Wahl unter den 20 Kandidaten vermeiden, wenn die Wahl die Nachbarn kennt und vorausschaut? Der Generator (Student mit
festem z) bleibt unverändert; geändert wird nur, welcher Kandidat je Person und Schritt gegangen wird.

Vorausschau: Jeder Kandidat wird als Geschwindigkeit genommen (Schritt / Δt), jeder Nachbar geht mit konstanter
Geschwindigkeit weiter (letzter Schritt / Δt wie ``agent_based_pedestrians.run_evaluate.cv_step``; unbekannt: steht).
d = kleinster Abstand zu irgendeinem anderen Agenten, stetig über die nächsten H Sekunden; ein Paar, das jetzt schon
näher als die Kontaktgrenze ist, zählt erst ab t+1. Sicher heißt d ≥ Kontaktgrenze (die Messung zählt Kontakt bei <).

Regeln je Person und Schritt, in der Menge der ``top`` mittigsten Kandidaten (Rangfolge „Mitte“,
``ego_moflow.finetune.rank_order``, Platz 1 = Medoid):
* ``schonend``: der mittigste sichere Kandidat; gibt es keinen, der mit dem größten d.
* ``argmax``: immer der mit dem größten d (obere Grenze).
* ``medoid``: Platz 1 (Gegenprobe; d wird nur für die Auswertung mitgerechnet).
Bei Gleichstand im größten d gewinnt der mittigere Kandidat, ohne Nachbarn also der Medoid. Wände kennt das Orakel
nicht (Vorabfestlegung: Die Wand zeigt die Nebenwirkung).

Eingefrorener Code bleibt unverändert: Der Entscheider erbt von ``ego_moflow.decide.StudentChooser``, der Lauf vom
Runner der Ausdünnung (``model_comparison.thinning_run``), die neuen Namen werden nur zur Laufzeit eingetragen. Je
Person und Schritt werden zusätzlich gespeichert (``<modell>|o_<maß>``, Form [12, Personen]): Eingriff, kein sicherer
Kandidat, Medoid unsicher, d des gewählten Kandidaten und des Medoids, Fächerform längs/quer und Lage des gewählten
Kandidaten gegen den Medoid.

Aufruf aus dem Repo-Ordner (CPU, ein Kern):
  .venv/bin/python -m model_comparison.ego_moflow_orakel --gruppe orakel_probe   # Gegenprobe: Medoid über das Orakel
  .venv/bin/python -m model_comparison.ego_moflow_orakel --gruppe orakel         # 2 Modelle × 3 Regeln × 2 Mengen
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from agent_based_pedestrians.data import Observation
from agent_based_pedestrians.run_evaluate import cv_step
from ego_moflow.decide import StudentChooser, _only_agents, gather_mode
from ego_moflow.decide import rollout as ego_rollout
from ego_moflow.finetune import rank_order
from model_comparison import ego_moflow_welten as welten
from model_comparison import thinning_run as base_run

OUTPUT = "outputs/ego_moflow/ego_moflow_orakel_20261211/volle_szene"
HORIZON_STEPS = 5      # Vorabfestlegung: 2 s Vorausschau bei 0,4 s je Schritt
STANDING_MPS = 0.1     # Stehgrenze wie moflow_objectives.behavior: Gehrichtung der Fächermitte erst ab 0,1 m/s
BASES = {"egomf_w6b_a": "CAT-K A", "egomf_student": "Ego-MoFlow alt"}  # je last.pt, Student mit Medoid-Wahl
RULES = {"o2s": ("schonend", HORIZON_STEPS, "O2-schonend"), "o1s": ("schonend", 1, "O1-schonend"),
         "o2max": ("argmax", HORIZON_STEPS, "O2-argmax")}
SETS = {"top15": 15, "alle20": 20}
# Name -> (Modell, Regel, Vorausschau in Schritten, Menge)
MODELS: dict[str, tuple[str, str, int, int]] = {
    f"{base}_{rule}_{group}": (base, RULES[rule][0], RULES[rule][1], top)
    for base in BASES for rule in RULES for group, top in SETS.items()}
MODELS.update({f"{base}_orakel_medoid": (base, "medoid", HORIZON_STEPS, 1) for base in BASES})
GROUPS = {"orakel": tuple(f"{base}_{rule}_{group}" for base in BASES for rule in RULES for group in SETS),
          "orakel_probe": tuple(f"{base}_orakel_medoid" for base in BASES)}
RULE_TEXT = ("Orakel-Wahl (Vorabfestlegung 11.12.2026): Kandidat als Geschwindigkeit, Nachbarn mit konstanter "
             "Geschwindigkeit (cv_step); d = kleinster Abstand über die nächsten H s, stetig, Paare schon unter der "
             "Grenze ab t+1; sicher: d >= Kontaktgrenze; schonend = mittigster sicherer, sonst größtes d; argmax = "
             "größtes d; Gleichstand: mittigerer; Rangfolge Mitte = ego_moflow.finetune.rank_order")
LOG_KEYS = ("eingriff", "kein_sicherer", "medoid_unsicher", "abstand_wahl_m", "abstand_medoid_m",
            "faecher_laengs_m", "faecher_quer_m", "wahl_laengs_m", "wahl_quer_m")


def label(name: str) -> str:
    base, rule, steps, top = MODELS[name]
    if rule == "medoid":
        return f"{BASES[base]}, Medoid über das Orakel (Gegenprobe)"
    key = next(key for key, (r, s, _) in RULES.items() if (r, s) == (rule, steps))
    return f"{BASES[base]}, {RULES[key][2]}, {'Top-15' if top == 15 else 'alle 20'}"


def register() -> None:
    """Die neuen Namen in die Tabellen des Ausdünnungslaufs eintragen (nur zur Laufzeit; die Datei bleibt)."""
    for name, (base, *_rest) in MODELS.items():
        base_run.CHECKPOINTS[name] = base_run.CHECKPOINTS[base]
        base_run.EGO_MOFLOW[name] = base_run.EGO_MOFLOW[base]
        base_run.LABELS[name] = label(name)
    base_run.GROUPS.update(GROUPS)


# Geometrie und Wahl ------------------------------------------------------------------------------------------------

def closest_distance(candidates: Tensor, obs: Observation, dt: float, horizon_s: float, contact_m: float) -> Tensor:
    """Kleinster Abstand d ``[B,K,A]`` je Kandidat zu irgendeinem anderen Agenten über die nächsten ``horizon_s``.

    Eigene Bahn: Anker + (Kandidat / Δt) · τ; Nachbar: Anker + (letzter Schritt / Δt) · τ. Der Abstandsvektor ändert
    sich linear, sein Minimum liegt am Lotfußpunkt, begrenzt auf [0, H]; Paare, die jetzt schon näher als
    ``contact_m`` sind, auf [Δt, H] (sonst wären alle Kandidaten gleich unsicher). Ohne andere Agenten: inf.
    """
    agents = obs.agents
    anchor = torch.where(agents[..., None], obs.history[:, :, -1], torch.zeros_like(obs.history[:, :, -1]))
    anchor = anchor.to(candidates.dtype)
    neighbour = cv_step(obs).to(candidates.dtype) / dt                     # [B,A,2]
    own = candidates / dt                                                  # [B,K,A,2]
    start = (anchor[:, :, None] - anchor[:, None])[:, None]                # [B,1,A,A,2]: i minus j
    drift = own[:, :, :, None] - neighbour[:, None, None]                  # [B,K,A,A,2]
    now = start.norm(dim=-1)                                               # [B,1,A,A]
    begin = torch.where(now < contact_m, torch.full_like(now, dt), torch.zeros_like(now))
    speed2 = (drift * drift).sum(-1)                                       # [B,K,A,A]
    toward = (start * drift).sum(-1)
    tau = torch.where(speed2 > 0, -toward / speed2.clamp_min(1e-12), begin.expand_as(speed2))
    tau = torch.minimum(torch.maximum(tau, begin), torch.full_like(tau, float(horizon_s)))
    gap = (start + drift * tau[..., None]).norm(dim=-1)                    # [B,K,A,A]
    count = agents.shape[1]
    other = agents[:, None, :] & ~torch.eye(count, dtype=torch.bool, device=agents.device)[None]  # [B,A(i),A(j)]
    gap = torch.where(other[:, None], gap, torch.full_like(gap, float("inf")))
    return gap.min(-1).values


def oracle_choice(candidates: Tensor, distance: Tensor, rule: str, top: int,
                  contact_m: float) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
    """Gewählter Kandidat ``[B,A]``, der Medoid ``[B,A]`` und Angaben zur Wahl je Person ``[B,A]``."""
    batch, count, agents, _ = candidates.shape
    if not 1 <= top <= count:
        raise ValueError(f"Menge {top} bei {count} Kandidaten")
    points = candidates.permute(0, 2, 1, 3).reshape(batch * agents, count, candidates.shape[-1])
    order = rank_order(points)[:, :top]                                    # [N,top], Platz 1 = Medoid
    gap = distance.permute(0, 2, 1).reshape(batch * agents, count).gather(1, order)  # in der Rangfolge
    safe = gap >= contact_m
    widest = gap.argmax(1)                                                 # erster Höchstwert: der mittigere
    if rule == "medoid":
        place = torch.zeros_like(widest)
    elif rule == "schonend":
        place = torch.where(safe.any(1), safe.float().argmax(1), widest)   # erster sicherer in der Rangfolge
    elif rule == "argmax":
        place = widest
    else:
        raise ValueError(f"Unbekannte Regel {rule}")
    index = order.gather(1, place[:, None])[:, 0]
    info = {"eingriff": place != 0, "kein_sicherer": ~safe.any(1), "medoid_unsicher": ~safe[:, 0],
            "abstand_wahl_m": gap.gather(1, place[:, None])[:, 0], "abstand_medoid_m": gap[:, 0]}
    shape = (batch, agents)
    return index.reshape(shape), order[:, 0].reshape(shape), {key: value.reshape(shape) for key, value in info.items()}


def fan_shape(candidates: Tensor, index: Tensor, medoid: Tensor, dt: float) -> dict[str, Tensor]:
    """Streuung der 20 Kandidaten um ihre Mitte (RMS) längs und quer zur Gehrichtung ``[B,A]`` und die Lage des
    gewählten Kandidaten gegen den Medoid (längs mit Vorzeichen, negativ = kürzerer Schritt; quer nach links positiv).
    Gehrichtung = Richtung der Fächermitte, nur ab 0,1 m/s, sonst NaN."""
    centre = candidates.mean(1)                                            # [B,A,2]
    length = centre.norm(dim=-1)
    heading = centre / length.clamp_min(1e-12)[..., None]
    normal = torch.stack((-heading[..., 1], heading[..., 0]), -1)
    offset = candidates - centre[:, None]                                  # [B,K,A,2]
    along = (offset * heading[:, None]).sum(-1)                            # [B,K,A]
    across = (offset * normal[:, None]).sum(-1)
    shift = gather_mode(candidates, index) - gather_mode(candidates, medoid)  # [B,A,2]
    moving = length >= STANDING_MPS * dt
    nan = torch.full_like(length, float("nan"))
    values = {"faecher_laengs_m": along.square().mean(1).sqrt(), "faecher_quer_m": across.square().mean(1).sqrt(),
              "wahl_laengs_m": (shift * heading).sum(-1), "wahl_quer_m": (shift * normal).sum(-1)}
    return {key: torch.where(moving, value, nan) for key, value in values.items()}


class OracleChooser(StudentChooser):
    """Student mit festem z wie im Original; gegangen wird der Kandidat, den die Orakel-Regel wählt."""

    def __init__(self, base: Any, rule: str, steps: int, top: int, contact_m: float):
        if getattr(base, "rule", None) != "medoid" or getattr(base, "score_head", None) is not None:
            raise ValueError("Nur der Student mit Medoid-Wahl")
        if rule not in ("schonend", "argmax", "medoid") or steps < 1 or top < 1:
            raise ValueError("Regel schonend, argmax oder medoid; Vorausschau und Menge mindestens 1")
        super().__init__(base.student, base.scales, base.z, base.dt)
        self.oracle, self.steps, self.top, self.contact_m = rule, int(steps), int(top), float(contact_m)
        self.log: list[dict[str, Tensor]] = []

    def decide(self, obs: Observation, differentiable: bool = False) -> tuple[Tensor, Tensor]:
        if differentiable:
            raise ValueError("Das Orakel rechnet ohne Gradienten")
        candidates, _, _ = self.candidates(obs)
        distance = closest_distance(candidates, obs, self.dt, self.steps * self.dt, self.contact_m)
        index, medoid, info = oracle_choice(candidates, distance, self.oracle, self.top, self.contact_m)
        info.update(fan_shape(candidates, index, medoid, self.dt))
        nan = torch.tensor(float("nan"))
        self.log.append({key: torch.where(obs.agents, value.float(), nan) for key, value in info.items()})
        return _only_agents(gather_mode(candidates, index), obs), index


# Lauf ----------------------------------------------------------------------------------------------------------------

class OracleRunner(base_run.Runner):
    """Runner der Ausdünnung, nur volle Szene, Ego-MoFlow mit Orakel-Wahl (eine Welt)."""

    def __init__(self, args):
        if list(args.stufen) != [0.0] or list(args.ziehungen) != [1]:
            raise ValueError("Nur die volle Szene (Stufe 0, eine Ziehung)")
        super().__init__(args)
        if abs(HORIZON_STEPS * self.settings.dt - 2.0) > 1e-9:
            raise ValueError("Die Vorabfestlegung verlangt 2 s Vorausschau bei 0,4 s je Schritt")
        self.behavior = welten._Capture(self.behavior)
        self.choosers = {name: OracleChooser(self.ego_moflows[name][0], *MODELS[name][1:], contact_m=self.contact_m)
                         for name in self.names}
        self.stamp["orakel"] = {name: {"modell": MODELS[name][0], "regel": MODELS[name][1],
                                       "vorausschau_s": MODELS[name][2] * self.settings.dt, "menge": MODELS[name][3]}
                                for name in self.names}
        self.stamp["orakel_regel"] = RULE_TEXT
        self.stamp_id = hashlib.sha256(json.dumps(self.stamp, sort_keys=True).encode()).hexdigest()[:16]
        self.logs: dict[str, dict[str, np.ndarray]] = {}

    @torch.no_grad()
    def predict(self, name: str, batches: dict, seed: int, keep: np.ndarray | None, memory: dict) -> np.ndarray:
        """[1,A,H,2] in Metern; merkt sich die Angaben zur Wahl je Schritt und Agent ([H,A])."""
        from agent_based_pedestrians.scenes import to_observation

        if keep is not None:
            raise RuntimeError("Nur die volle Szene")
        chooser = self.choosers[name]
        obs, _ = to_observation(batches["base"][0], self.bands)
        chooser.log = []
        positions, _ = ego_rollout(chooser, obs, self.settings.future_frames)
        self.logs[name] = {key: torch.stack([step[key][0] for step in chooser.log]).numpy() for key in LOG_KEYS}
        return positions[0][None].numpy().astype(np.float64)

    def measure(self, tracks, number, selected, pairs, recording):
        result, outcome = super().measure(tracks, number, selected, pairs, recording)
        for key in ("a_rms", "rest_cm"):  # Nebenmaße (Zickzack), je Zukunft [K,n]
            result[f"k_{key}"] = np.asarray(self.behavior.last[key], dtype=np.float32)
        return result, outcome

    def scene(self, number: int) -> dict[str, np.ndarray]:
        self.logs = {}
        output = super().scene(number)
        if not json.loads(str(output["meta"]))["leer"]:
            rows = self.layout.rows[number]  # gemessene Personen, in der Reihenfolge der übrigen Maße
            for name, log in self.logs.items():
                for key, value in log.items():
                    output[f"{name}|o_{key}"] = value[:, rows].astype(np.float32)
        return output


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Ego-MoFlow mit Orakel-Wahl, volle Szene der Ausdünnung (val).")
    parser.add_argument("--gruppe", choices=sorted(GROUPS), required=True)
    parser.add_argument("--modelle", nargs="+", help="nur diese Modelle der Gruppe (Probelauf)")
    parser.add_argument("--output-dir", default=OUTPUT)
    parser.add_argument("--max-szenen", type=int, help="nur die ersten Szenen (Probelauf)")
    parser.add_argument("--num-threads", type=int, default=1)
    own = parser.parse_args(argv)
    register()
    forwarded = ["--gruppe", own.gruppe, "--output-dir", own.output_dir, "--stufen", "0", "--ziehungen", "1",
                 "--pruefen", "0", "--num-threads", str(own.num_threads)]
    if own.modelle:
        forwarded += ["--modelle", *own.modelle]
    if own.max_szenen:
        forwarded += ["--max-szenen", str(own.max_szenen)]
    return base_run.parse_args(forwarded)


def main(argv=None) -> None:
    args = parse_args(argv)
    torch.set_num_threads(args.num_threads)
    output = Path(args.output_dir)
    output = output if output.is_absolute() else base_run.ROOT / output
    folder = output / "teile" / args.gruppe
    folder.mkdir(parents=True, exist_ok=True)
    began = time.time()
    runner = OracleRunner(args)
    stamp_file = output / f"lauf_{args.gruppe}.json"
    if stamp_file.exists():
        if json.loads(stamp_file.read_text(encoding="utf-8"))["stamp_id"] != runner.stamp_id:
            raise SystemExit(f"{stamp_file} gehört zu einem Lauf mit anderen Einstellungen; anderen Ausgabeordner wählen")
    else:
        stamp_file.write_text(json.dumps({"stamp_id": runner.stamp_id, **runner.stamp}, indent=2, ensure_ascii=False),
                              encoding="utf-8")
    print(f"[{args.gruppe}] {len(runner.indices)} Szenen, Modelle {runner.names}, geladen in {time.time() - began:.0f} s",
          flush=True)
    done = 0
    for number, index in enumerate(runner.indices):
        target = folder / f"szene_{index:04d}.npz"
        if target.exists():
            continue
        start = time.time()
        result = runner.scene(number)
        temporary = target.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **result)
        temporary.replace(target)
        done += 1
        print(f"[{args.gruppe}] Szene {index} ({number + 1}/{len(runner.indices)}) in {time.time() - start:.1f} s; "
              f"seit Start {(time.time() - began) / 60:.1f} min", flush=True)
    print(f"[{args.gruppe}] fertig: {done} Szenen neu gerechnet, {(time.time() - began) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
