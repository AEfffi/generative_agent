"""Ego-MoFlow mit 20 Welten: Ziehen unter den mittigsten Kandidaten (07.12.2026, nachträglich, beschreibend).

Ego-MoFlow (Student mit festem z) geht sonst den Medoid seiner 20 Kandidaten: eine Welt, Energy Score = ADE. Hier wird
je Person und Schritt unter den k mittigsten Kandidaten gleichverteilt gezogen (Rangfolge „Mitte“ wie im Training von
W6b, ``ego_moflow.finetune.rank_order``, Platz 1 = Medoid). 20 Ziehungen ergeben 20 Welten. Gemessen wird nur die
volle Szene (Stufe 0) der Ausdünnung, wie bei MoFlow, SPDiff und Ego-Agent V1/V3 (K = 20).

Festlegung vor dem Lauf: ``outputs/ego_moflow/ego_moflow_w6b_20261205/bandbreite_katze/FESTLEGUNG.md``
- Hauptregel k = 15 (die Menge, aus der W6b im Training wählt), Gegenprobe k = 20 (alle Kandidaten);
- Prüfregel k = 1 (eine Welt) muss die gespeicherten Medoid-Maße genau wiedergeben.
Zufall: je Szene und Welt ein eigener ``torch.Generator`` mit dem Seed (42 + Index) · 100 + Welt, für alle Modelle und
Regeln gleich.

Eingefrorener Code bleibt unverändert: Der Entscheider erbt von ``ego_moflow.decide.StudentChooser``, der Lauf vom
Runner der Ausdünnung (``model_comparison.thinning_run``). Die neuen Namen werden nur zur Laufzeit in dessen Tabellen
eingetragen. Zusätzlich zu den üblichen Maßen wird der Kontakt je Welt gespeichert (``k_kontakt``).

Aufruf aus dem Repo-Ordner (CPU, wenige Minuten je Gruppe):
  .venv/bin/python -m model_comparison.ego_moflow_welten --gruppe katze_probe    # Prüfregel k = 1
  .venv/bin/python -m model_comparison.ego_moflow_welten --gruppe katze_welten   # k = 15 und k = 20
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

from model_comparison import thinning_run as base_run
from ego_moflow.decide import StudentChooser
from ego_moflow.decide import rollout as ego_rollout
from ego_moflow.finetune import rank_order

OUTPUT = "outputs/ego_moflow/ego_moflow_w6b_20261205/bandbreite_katze"
WORLDS = 20
BASES = ("egomf_student", "egomf_w6b_a", "egomf_w6b_b")  # alt, W6b-A, W6b-B (je last.pt, Medoid-Student)
RULES = {"top15": 15, "alle20": 20, "top1": 1}
MODELS = {f"{name}_{rule}": (name, top) for name in BASES for rule, top in RULES.items()}
GROUPS = {"katze_welten": tuple(f"{name}_{rule}" for name in BASES for rule in ("top15", "alle20")),
          "katze_probe": tuple(f"{name}_top1" for name in BASES)}
RULE_TEXT = ("je Person und Schritt gleichverteilt unter den k mittigsten der 20 Kandidaten "
             "(ego_moflow.finetune.rank_order, Platz 1 = Medoid); Seed (42 + Index) * 100 + Welt")


def worlds(top: int) -> int:
    """Platz 1 ist fest (eine Welt); sonst 20 Welten."""
    return 1 if top == 1 else WORLDS


def world_seed(scene_seed: int, world: int) -> int:
    return int(scene_seed) * 100 + int(world)


def register() -> None:
    """Die neuen Namen in die Tabellen des Ausdünnungslaufs eintragen (nur zur Laufzeit; die Datei bleibt, wie sie ist)."""
    for name, (model, top) in MODELS.items():
        base_run.CHECKPOINTS[name] = base_run.CHECKPOINTS[model]
        base_run.EGO_MOFLOW[name] = base_run.EGO_MOFLOW[model]
        base_run.LABELS[name] = f"{base_run.LABELS[model]}, Ziehen unter den {top} mittigsten"
    base_run.GROUPS.update(GROUPS)


class SampledChooser(StudentChooser):
    """Student mit festem z wie im Original, gewählt wird aber je Person und Schritt zufällig unter den ``top``
    mittigsten Kandidaten (gleichverteilt). ``top = 1`` ist genau der Medoid."""

    def __init__(self, base: Any, top: int):
        if getattr(base, "rule", None) != "medoid" or getattr(base, "score_head", None) is not None:
            raise ValueError("Nur der Student mit Medoid-Wahl")
        if top < 1:
            raise ValueError("top muss mindestens 1 sein")
        super().__init__(base.student, base.scales, base.z, base.dt)
        self.top = int(top)
        self.generator: torch.Generator | None = None

    def reseed(self, seed: int) -> None:
        self.generator = torch.Generator().manual_seed(int(seed))

    def choose(self, candidates: torch.Tensor, score: torch.Tensor | None) -> torch.Tensor:
        """Kandidaten ``[B,K,A,2]`` -> gewählter Index ``[B,A]``."""
        if self.generator is None:
            raise RuntimeError("Erst reseed(seed) aufrufen: ohne eigenen Generator kein Ziehen")
        batch, count, agents, _ = candidates.shape
        if self.top > count:
            raise ValueError(f"top = {self.top} bei nur {count} Kandidaten")
        points = candidates.permute(0, 2, 1, 3).reshape(batch * agents, count, candidates.shape[-1])
        order = rank_order(points)                                           # [B*A, K], Platz 1 = Medoid
        pick = torch.randint(0, self.top, (batch * agents, 1), generator=self.generator)
        return order.gather(1, pick).reshape(batch, agents)


class _Capture:
    """Reicht ``behavior`` durch und merkt sich die Maße je Welt der letzten Messung (für den Kontakt je Welt)."""

    def __init__(self, behavior: Any):
        self._behavior, self.last = behavior, None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._behavior, name)

    def measure_tracks(self, *args, **kwargs):
        values, outcome = self._behavior.measure_tracks(*args, **kwargs)
        self.last = values
        return values, outcome


class WorldsRunner(base_run.Runner):
    """Runner der Ausdünnung, nur volle Szene, Ego-MoFlow mit gezogenen Welten."""

    def __init__(self, args):
        if list(args.stufen) != [0.0] or list(args.ziehungen) != [1]:
            raise ValueError("Nur die volle Szene (Stufe 0, eine Ziehung)")
        super().__init__(args)
        self.behavior = _Capture(self.behavior)
        self.samplers = {name: SampledChooser(self.ego_moflows[name][0], MODELS[name][1]) for name in self.names}
        self.stamp["welten"] = {name: {"modell": MODELS[name][0], "k": MODELS[name][1], "welten": worlds(MODELS[name][1])}
                                for name in self.names}
        self.stamp["regel"] = RULE_TEXT
        self.stamp_id = hashlib.sha256(json.dumps(self.stamp, sort_keys=True).encode()).hexdigest()[:16]

    @torch.no_grad()
    def predict(self, name: str, batches: dict, seed: int, keep: np.ndarray | None, memory: dict) -> np.ndarray:
        """[K,A,H,2] in Metern; K = 20 Welten (eine bei Platz 1)."""
        from agent_based_pedestrians.scenes import to_observation

        if keep is not None:
            raise RuntimeError("Nur die volle Szene")
        sampler = self.samplers[name]
        obs, _ = to_observation(batches["base"][0], self.bands)
        futures = []
        for world in range(worlds(sampler.top)):
            sampler.reseed(world_seed(seed, world))
            positions, _ = ego_rollout(sampler, obs, self.settings.future_frames)
            futures.append(positions[0].numpy().astype(np.float64))
        return np.stack(futures)

    def measure(self, tracks, number, selected, pairs, recording):
        result, outcome = super().measure(tracks, number, selected, pairs, recording)
        result["k_kontakt"] = np.asarray(self.behavior.last["kontakt"], dtype=np.float32)  # [K,n], Mittel = kontakt
        return result, outcome


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Ego-MoFlow mit 20 gezogenen Welten, volle Szene der Ausdünnung (val).")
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
    runner = WorldsRunner(args)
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
