"""Orakel-Wahl mit 20 Welten (11.12.2026, abends): Diagnose, kein Modell, nichts trainiert, nur val.

Frage des Verfassers: Hat CAT-K A mit Orakel-Wahl weniger Kontakt *und* einen gleich guten Energy Score? Der
Energy Score von CAT-K A (0,278 m) stammt aus 20 Welten: Ziehen unter den 15 mittigsten Kandidaten
(``model_comparison.ego_moflow_welten``). Das Orakel vom Nachmittag wählt fest (eine Welt, Energy Score = ADE). Hier
deshalb dieselbe Ziehung, nur unter den sicheren Kandidaten.

Regel je Person und Schritt (Vorabfestlegung: ``docs/Orakel_Vorabfestlegung_2026-12-11.md``, Nachtrag 20 Welten):
* Ziehung wie in ``ego_moflow_welten`` (derselbe Generator, dieselbe Zahl): Platz u unter den ``top`` mittigsten.
* Ist dieser Kandidat sicher (kleinster Abstand über 2 s ≥ Kontaktgrenze, wie ``ego_moflow_orakel``), bleibt es dabei.
* Sonst wird gleichverteilt unter den sicheren der ``top`` neu gezogen (zweiter Generator, Seed der Welt + 10⁸).
  Zusammen ist das genau gleichverteilt unter den sicheren: 1/top + (top − s)/top · 1/s = 1/s.
* Gibt es keinen sicheren, der mit dem größten Abstand (wie O2-schonend).
Sind alle Kandidaten sicher, entsteht genau die Welt von ``ego_moflow_welten``. Die Gegenprobe nutzt das: Mit der
Grenze −∞ muss der Lauf die gespeicherten Welten von CAT-K A, Top-15, bitgleich wiedergeben.

Eingefrorener Code bleibt unverändert (Erben und Eintragen zur Laufzeit wie in den beiden Vorlagen).

Aufruf aus dem Repo-Ordner (CPU, ein Kern):
  .venv/bin/python -m model_comparison.ego_moflow_orakel_welten --gruppe welten_probe --max-szenen 12
  .venv/bin/python -m model_comparison.ego_moflow_orakel_welten --gruppe welten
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
from ego_moflow.decide import _only_agents, gather_mode
from ego_moflow.decide import rollout as ego_rollout
from ego_moflow.finetune import rank_order
from model_comparison import ego_moflow_orakel as orakel
from model_comparison import ego_moflow_welten as welten
from model_comparison import thinning_run as base_run

OUTPUT = "outputs/ego_moflow/ego_moflow_orakel_20261211/welten"
SECOND_OFFSET = 10 ** 8
# Name -> (Modell, Menge, Grenze sicher: None = Kontaktgrenze, -inf = alle sicher (Gegenprobe))
MODELS: dict[str, tuple[str, int, float | None]] = {
    "egomf_w6b_a_o2z_top15": ("egomf_w6b_a", 15, None),
    "egomf_w6b_a_o2z_alle20": ("egomf_w6b_a", 20, None),
    "egomf_w6b_a_o2z_top15_ohne": ("egomf_w6b_a", 15, float("-inf")),
}
GROUPS = {"welten": ("egomf_w6b_a_o2z_top15", "egomf_w6b_a_o2z_alle20"),
          "welten_probe": ("egomf_w6b_a_o2z_top15_ohne",)}
LOG_KEYS = ("gezogen_unsicher", "neu_gezogen", "kein_sicherer")
RULE_TEXT = ("Ziehen unter den sicheren der top mittigsten (Nachtrag 20 Welten zur Vorabfestlegung 11.12.2026): "
             "erste Ziehung wie ego_moflow_welten, unsicher -> gleichverteilt neu unter den sicheren (Seed + 1e8), "
             "keiner sicher -> größter Abstand; Abstand wie ego_moflow_orakel, 2 s")


def label(name: str) -> str:
    _, top, limit = MODELS[name]
    text = f"CAT-K A, Ziehen unter den sicheren {'Top-15' if top == 15 else 'alle 20'} (O2)"
    return text + " – Gegenprobe ohne Grenze" if limit is not None else text


def register() -> None:
    for name, (base, _, _) in MODELS.items():
        base_run.CHECKPOINTS[name] = base_run.CHECKPOINTS[base]
        base_run.EGO_MOFLOW[name] = base_run.EGO_MOFLOW[base]
        base_run.LABELS[name] = label(name)
    base_run.GROUPS.update(GROUPS)


def safe_draw(order: Tensor, gap: Tensor, pick: Tensor, keys: Tensor, safe_m: float) -> tuple[Tensor, dict[str, Tensor]]:
    """Platz in der Rangfolge ``[N]``. ``order``/``gap``/``keys`` ``[N,top]`` (Abstand in der Rangfolge), ``pick`` ``[N,1]``
    die erste Ziehung. Erste Ziehung sicher -> bleibt; sonst gleichverteilt unter den sicheren (kleinster Schlüssel);
    keiner sicher -> größter Abstand (bei Gleichstand der mittigere)."""
    safe = gap >= safe_m
    any_safe = safe.any(1)
    drawn_safe = safe.gather(1, pick)[:, 0]
    redraw = keys.masked_fill(~safe, float("inf")).argmin(1)
    widest = gap.argmax(1)
    place = torch.where(drawn_safe, pick[:, 0], torch.where(any_safe, redraw, widest))
    return place, {"gezogen_unsicher": ~drawn_safe, "neu_gezogen": ~drawn_safe & any_safe, "kein_sicherer": ~any_safe}


class SafeDrawChooser(welten.SampledChooser):
    """Wie ``SampledChooser`` (Ziehen unter den ``top`` mittigsten), aber nur unter den sicheren Kandidaten."""

    def __init__(self, base: Any, top: int, steps: int, contact_m: float, safe_m: float):
        super().__init__(base, top)
        self.steps, self.contact_m, self.safe_m = int(steps), float(contact_m), float(safe_m)
        self.second: torch.Generator | None = None
        self.log: list[dict[str, Tensor]] = []

    def reseed(self, seed: int) -> None:
        super().reseed(seed)
        self.second = torch.Generator().manual_seed(int(seed) + SECOND_OFFSET)

    def decide(self, obs: Observation, differentiable: bool = False) -> tuple[Tensor, Tensor]:
        if differentiable:
            raise ValueError("Das Orakel rechnet ohne Gradienten")
        if self.generator is None or self.second is None:
            raise RuntimeError("Erst reseed(seed) aufrufen")
        candidates, _, _ = self.candidates(obs)
        batch, count, agents, _ = candidates.shape
        if self.top > count:
            raise ValueError(f"top = {self.top} bei nur {count} Kandidaten")
        points = candidates.permute(0, 2, 1, 3).reshape(batch * agents, count, candidates.shape[-1])
        order = rank_order(points)[:, :self.top]                                    # [N,top], Platz 1 = Medoid
        pick = torch.randint(0, self.top, (batch * agents, 1), generator=self.generator)  # wie SampledChooser
        keys = torch.rand((batch * agents, self.top), generator=self.second)
        distance = orakel.closest_distance(candidates, obs, self.dt, self.steps * self.dt, self.contact_m)
        gap = distance.permute(0, 2, 1).reshape(batch * agents, count).gather(1, order)
        place, info = safe_draw(order, gap, pick, keys, self.safe_m)
        index = order.gather(1, place[:, None])[:, 0].reshape(batch, agents)
        nan = torch.tensor(float("nan"))
        self.log.append({key: torch.where(obs.agents, value.reshape(batch, agents).float(), nan)
                         for key, value in info.items()})
        return _only_agents(gather_mode(candidates, index), obs), index


class SafeWorldsRunner(base_run.Runner):
    """Runner der Ausdünnung, nur volle Szene, 20 Welten mit Ziehen unter den sicheren Kandidaten."""

    def __init__(self, args):
        if list(args.stufen) != [0.0] or list(args.ziehungen) != [1]:
            raise ValueError("Nur die volle Szene (Stufe 0, eine Ziehung)")
        super().__init__(args)
        if abs(orakel.HORIZON_STEPS * self.settings.dt - 2.0) > 1e-9:
            raise ValueError("Die Vorabfestlegung verlangt 2 s Vorausschau bei 0,4 s je Schritt")
        self.behavior = welten._Capture(self.behavior)
        self.choosers = {}
        for name in self.names:
            _, top, limit = MODELS[name]
            self.choosers[name] = SafeDrawChooser(self.ego_moflows[name][0], top, orakel.HORIZON_STEPS,
                                                  self.contact_m, self.contact_m if limit is None else limit)
        self.stamp["orakel_welten"] = {name: {"modell": MODELS[name][0], "menge": MODELS[name][1],
                                              "grenze_sicher": "kontakt_m" if MODELS[name][2] is None else "-inf",
                                              "welten": welten.WORLDS, "vorausschau_s": 2.0} for name in self.names}
        self.stamp["regel"] = RULE_TEXT
        self.stamp_id = hashlib.sha256(json.dumps(self.stamp, sort_keys=True).encode()).hexdigest()[:16]
        self.logs: dict[str, dict[str, np.ndarray]] = {}

    @torch.no_grad()
    def predict(self, name: str, batches: dict, seed: int, keep: np.ndarray | None, memory: dict) -> np.ndarray:
        """[K,A,H,2] in Metern, K = 20 Welten; merkt sich die Angaben zur Wahl, gemittelt über die Welten ([H,A])."""
        from agent_based_pedestrians.scenes import to_observation

        if keep is not None:
            raise RuntimeError("Nur die volle Szene")
        chooser = self.choosers[name]
        obs, _ = to_observation(batches["base"][0], self.bands)
        futures, logs = [], []
        for world in range(welten.WORLDS):
            chooser.reseed(welten.world_seed(seed, world))
            chooser.log = []
            positions, _ = ego_rollout(chooser, obs, self.settings.future_frames)
            futures.append(positions[0].numpy().astype(np.float64))
            logs.append({key: torch.stack([step[key][0] for step in chooser.log]).numpy() for key in LOG_KEYS})
        self.logs[name] = {key: np.mean([log[key] for log in logs], axis=0) for key in LOG_KEYS}
        return np.stack(futures)

    def measure(self, tracks, number, selected, pairs, recording):
        result, outcome = super().measure(tracks, number, selected, pairs, recording)
        result["k_kontakt"] = np.asarray(self.behavior.last["kontakt"], dtype=np.float32)  # [K,n]
        return result, outcome

    def scene(self, number: int) -> dict[str, np.ndarray]:
        self.logs = {}
        output = super().scene(number)
        if not json.loads(str(output["meta"]))["leer"]:
            rows = self.layout.rows[number]
            for name, log in self.logs.items():
                for key, value in log.items():
                    output[f"{name}|o_{key}"] = value[:, rows].astype(np.float32)
        return output


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="CAT-K A mit 20 Welten, Ziehen unter den sicheren Kandidaten (val).")
    parser.add_argument("--gruppe", choices=sorted(GROUPS), required=True)
    parser.add_argument("--modelle", nargs="+")
    parser.add_argument("--output-dir", default=OUTPUT)
    parser.add_argument("--max-szenen", type=int)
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
    runner = SafeWorldsRunner(args)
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
