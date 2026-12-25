"""W7 (11.12.2026): Nachbarrose t+1 und volle Szene (ADE, Energy Score) der zwei W7-Läufe; nachträglich, nur val.

Wunsch (11.12.): Die Ausdünnung wartet. Zuerst soll sichtbar werden, wie W7 auf verschobene Nachbarn
reagiert, dazu ADE und Energy Score. Die Vorabfestlegung (``docs/W7_Vorabfestlegung_2026-12-11.md``) sah die Rose erst
nach einem erfüllten Hauptkriterium vor; die Abweichung steht dort im Nachtrag.

Modelle (nur zur Laufzeit in die Tabellen von ``thinning_run`` eingetragen, wie ``ego_moflow_welten``; die Datei bleibt):
* ``egomf_w7_k15`` und ``egomf_w7_k10``: W7 ``last.pt`` nach Epoche 16, gegangen wird der Medoid (wie alt und W6b).
* ``<name>_mitte``: derselbe Student, gegangen wird die Mitte der 20 Kandidaten (``StudentChooser(rule="mean")``), das
  Ziel, auf das W7 trainiert wurde. ``egomf_student_mitte`` und ``egomf_w6b_a_mitte`` trennen die Wirkung der Regel
  von der des Trainings.

Befehle (aus dem Repo-Ordner, CPU):
  .venv/bin/python -m model_comparison.ego_moflow_w7 welten [--max-szenen N] [--output-dir ...]
      Volle Szene der Ausdünnung (Stufe 0, 125 val-Szenen), Maße wie ``ego_moflow_welten``: je W7-Lauf Medoid
      (``top1``, eine Welt), 20 Welten unter den 15 mittigsten (``top15``) und unter allen 20 (``alle20``); die Mitte je
      eine Welt; ``egomf_student_top1`` als Gegenprobe (muss den Lauf vom 07.12. genau treffen).
  .venv/bin/python -m model_comparison.ego_moflow_w7 rose --modelle ... [--szenen ...] [weitere Schalter]
      Nachbarrose t+1 wie am 10.12. (``explain_t1_ego_moflow``): 63 Szenen, 24 Richtungen, 10/30/50 cm, nur der letzte
      beobachtete Punkt; gleicher Stempel wie der Hauptlauf (48f8d911ca5d123a), eigener Ausgabeordner.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from ego_moflow.decide import StudentChooser
from ego_moflow.decide import rollout as ego_rollout
from model_comparison import ego_moflow_welten as welten
from model_comparison import explain_t1_ego_moflow as rose
from model_comparison import thinning_run as base_run

RUN = "outputs/ego_moflow/ego_moflow_w7_20261211"
W7 = {"egomf_w7_k15": f"{RUN}/w7_h1_seed42/checkpoints/last.pt",
      "egomf_w7_k10": f"{RUN}/w7_h1_k10_seed42/checkpoints/last.pt"}
W7_LABELS = {"egomf_w7_k15": "Ego-MoFlow W7 (Mitte gelernt, k = 15), Medoid, Seed 42",
             "egomf_w7_k10": "Ego-MoFlow W7 (Mitte gelernt, k = 10), Medoid, Seed 42"}
MEAN = {f"{base}_mitte": base for base in ("egomf_w7_k15", "egomf_w7_k10", "egomf_student", "egomf_w6b_a")}
MEAN_TEXT = "Mitte (Mittel) der 20 Kandidaten je Person und Schritt (ego_moflow.decide.StudentChooser, rule mean)"

WORLD_BASES = ("egomf_w7_k15", "egomf_w7_k10")
WORLD_MODELS = {f"{base}_{rule}": (base, top) for base in WORLD_BASES for rule, top in welten.RULES.items()}
WORLD_MODELS["egomf_student_top1"] = ("egomf_student", 1)  # Gegenprobe zum Lauf vom 07.12. (katze_probe)
WELTEN_GROUP = "w7_volle_szene"
WELTEN_ORDER = (*(f"{base}_{rule}" for base in WORLD_BASES for rule in ("top1", "top15", "alle20")), *MEAN,
                "egomf_student_top1")
OUTPUT_WELTEN = f"{RUN}/volle_szene"

ROSE_MODELS = ("egomf_w7_k15", "egomf_w7_k10", "egomf_w7_k15_mitte", "egomf_w7_k10_mitte", "egomf_student_mitte")
ROSE_GROUP = "ego_moflow_w7_rose"
OUTPUT_ROSE = f"{RUN}/nachbarrose_t1_punkt"
PROBE_SCENES = (12, 18, 54, 84, 126, 192)  # dieselben sechs Szenen wie die Probe vom 10.12.

_original_loader = base_run.load_ego_moflow


def load_ego_moflow(name: str, path: Path):
    """Wie ``thinning_run.load_ego_moflow``; die ``_mitte``-Namen gehen die Mitte statt des Medoids."""
    chooser, cfg = _original_loader(name, path)
    if name in MEAN:
        chooser = StudentChooser(chooser.student, chooser.scales, chooser.z, chooser.dt, rule="mean")
    return chooser, cfg


def register() -> None:
    """Die W7-Namen in die Tabellen des Ausdünnungslaufs eintragen (nur zur Laufzeit)."""
    for name, path in W7.items():
        base_run.CHECKPOINTS[name] = base_run.EGO_MOFLOW[name] = path
        base_run.LABELS[name] = W7_LABELS[name]
    for name, base in MEAN.items():
        base_run.CHECKPOINTS[name] = base_run.EGO_MOFLOW[name] = base_run.EGO_MOFLOW[base]
        base_run.LABELS[name] = base_run.LABELS[base].replace("Medoid", "Mitte")
    for name, (base, top) in WORLD_MODELS.items():
        base_run.CHECKPOINTS[name] = base_run.EGO_MOFLOW[name] = base_run.EGO_MOFLOW[base]
        base_run.LABELS[name] = f"{base_run.LABELS[base]}, Ziehen unter den {top} mittigsten"
    base_run.GROUPS[WELTEN_GROUP] = WELTEN_ORDER
    base_run.GROUPS[ROSE_GROUP] = ROSE_MODELS
    base_run.load_ego_moflow = load_ego_moflow


class W7Runner(base_run.Runner):
    """Runner der Ausdünnung, nur volle Szene: gezogene Welten wie ``ego_moflow_welten``, die Mitte als eine Welt."""

    def __init__(self, args):
        if list(args.stufen) != [0.0] or list(args.ziehungen) != [1]:
            raise ValueError("Nur die volle Szene (Stufe 0, eine Ziehung)")
        super().__init__(args)
        self.behavior = welten._Capture(self.behavior)
        self.samplers = {name: welten.SampledChooser(self.ego_moflows[name][0], WORLD_MODELS[name][1])
                         for name in self.names if name in WORLD_MODELS}
        for name in self.names:
            rule = self.ego_moflows[name][0].rule
            if rule != ("mean" if name in MEAN else "medoid"):
                raise ValueError(f"{name}: Wahlregel {rule}")
        self.stamp["welten"] = {
            name: ({"modell": WORLD_MODELS[name][0], "k": WORLD_MODELS[name][1],
                    "welten": welten.worlds(WORLD_MODELS[name][1])} if name in WORLD_MODELS
                   else {"modell": MEAN[name], "regel": "mitte", "welten": 1})
            for name in self.names}
        self.stamp["regel"] = welten.RULE_TEXT
        self.stamp["mitte"] = MEAN_TEXT
        self.stamp_id = hashlib.sha256(json.dumps(self.stamp, sort_keys=True).encode()).hexdigest()[:16]

    @torch.no_grad()
    def predict(self, name: str, batches: dict, seed: int, keep: np.ndarray | None, memory: dict) -> np.ndarray:
        """[K,A,H,2] in Metern; K = 20 Welten (eine bei Platz 1 und bei der Mitte)."""
        from agent_based_pedestrians.scenes import to_observation

        if keep is not None:
            raise RuntimeError("Nur die volle Szene")
        if name not in self.samplers:  # Mitte: feste Wahl, eine Welt, derselbe Weg wie im Runner
            return super().predict(name, batches, seed, keep, memory)
        sampler = self.samplers[name]
        obs, _ = to_observation(batches["base"][0], self.bands)
        futures = []
        for world in range(welten.worlds(sampler.top)):
            sampler.reseed(welten.world_seed(seed, world))
            positions, _ = ego_rollout(sampler, obs, self.settings.future_frames)
            futures.append(positions[0].numpy().astype(np.float64))
        return np.stack(futures)

    def measure(self, tracks, number, selected, pairs, recording):
        result, outcome = super().measure(tracks, number, selected, pairs, recording)
        result["k_kontakt"] = np.asarray(self.behavior.last["kontakt"], dtype=np.float32)  # [K,n]
        return result, outcome


def main_welten(argv) -> None:
    parser = argparse.ArgumentParser(description="W7: volle Szene mit Medoid, 20 Welten und Mitte (val).")
    parser.add_argument("--modelle", nargs="+", help="nur diese Modelle der Gruppe")
    parser.add_argument("--output-dir", default=OUTPUT_WELTEN)
    parser.add_argument("--max-szenen", type=int, help="nur die ersten Szenen (Probelauf; anderer Stempel)")
    parser.add_argument("--num-threads", type=int, default=1)
    own = parser.parse_args(argv)
    register()
    forwarded = ["--gruppe", WELTEN_GROUP, "--output-dir", own.output_dir, "--stufen", "0", "--ziehungen", "1",
                 "--pruefen", "0", "--num-threads", str(own.num_threads)]
    if own.modelle:
        forwarded += ["--modelle", *own.modelle]
    if own.max_szenen:
        forwarded += ["--max-szenen", str(own.max_szenen)]
    args = base_run.parse_args(forwarded)
    torch.set_num_threads(args.num_threads)
    output = Path(args.output_dir)
    output = output if output.is_absolute() else base_run.ROOT / output
    folder = output / "teile" / WELTEN_GROUP
    folder.mkdir(parents=True, exist_ok=True)
    began = time.time()
    runner = W7Runner(args)
    stamp_file = output / f"lauf_{WELTEN_GROUP}.json"
    if stamp_file.exists():
        if json.loads(stamp_file.read_text(encoding="utf-8"))["stamp_id"] != runner.stamp_id:
            raise SystemExit(f"{stamp_file} gehört zu einem Lauf mit anderen Einstellungen; anderen Ausgabeordner wählen")
    else:
        stamp_file.write_text(json.dumps({"stamp_id": runner.stamp_id, **runner.stamp}, indent=2, ensure_ascii=False),
                              encoding="utf-8")
    print(f"[W7 volle Szene] {len(runner.indices)} Szenen, Modelle {runner.names}, geladen in "
          f"{time.time() - began:.0f} s", flush=True)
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
        print(f"[W7 volle Szene] Szene {index} ({number + 1}/{len(runner.indices)}) in {time.time() - start:.1f} s; "
              f"seit Start {(time.time() - began) / 60:.1f} min", flush=True)
    print(f"[W7 volle Szene] fertig: {done} Szenen neu gerechnet, {(time.time() - began) / 60:.1f} min", flush=True)


def main_rose(argv) -> None:
    """Rose wie ``explain_t1_ego_moflow`` (Medoid oder Mitte), mit den W7-Namen und eigenem Ausgabeordner."""
    register()
    argv = rose._with_default(list(argv), "--output-dir", OUTPUT_ROSE)
    with mock.patch.object(rose, "MODELS", ROSE_MODELS), mock.patch.object(rose, "GROUP", ROSE_GROUP):
        rose.main(argv)


def main(argv=None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    commands = {"welten": main_welten, "rose": main_rose}
    if not argv or argv[0] not in commands:
        raise SystemExit(f"Befehl: {' | '.join(commands)}")
    commands[argv[0]](argv[1:])


if __name__ == "__main__":
    main()
