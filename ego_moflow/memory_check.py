"""Speicherbedarf eines Optimierungsschritts auf dem dichtesten Batch (Prüfung vor dem Einreichen, 05.12.).

    .venv/bin/python -m ego_moflow.memory_check --model student --scenes 1 --anchors 1     # lokal: klein, hochrechnen
    python -m ego_moflow.memory_check --model student --device cuda --anchor-groups 1 2 3 4   # auf einer GPU: echte Spitze

Der Batch besteht aus den ``--scenes`` größten train-Szenen (die größte hat 143 Personen) und den ersten
``--anchors`` Ankern. Gerechnet wird ein voller Vorwärts- und Rückwärtslauf wie im Training.

* CPU: Summe der für die Rückwärtsrechnung gespeicherten Tensoren (je Speicherblock einmal gezählt) und daraus
  hochgerechnet auf 2 Szenen × 12 Anker. Die Hochrechnung ist eher zu hoch (spätere Anker haben weniger Personen),
  unterschätzt aber den Verschnitt des GPU-Allokators (Lehre aus V3, 03.12.).
* CUDA: Spitze des Allokators (belegt und reserviert) je Gruppenzahl. Dasselbe misst der Job zu Beginn selbst
  (``--anchor-groups 0``) und wählt die kleinste Gruppenzahl unter der Grenze.
"""
from __future__ import annotations

import argparse
import time

import torch

from agent_based_pedestrians.data import Targets
from agent_based_pedestrians.scenes import load_real_data

from .config import Scales, StudentConfig, TeacherConfig, student_cfg, teacher_cfg
from .model import build_student, build_teacher
from .train_student import _persons, student_step
from .train_teacher import teacher_step
from .training import GIB, densest_batch

PLACEHOLDER = Scales((-1.0,) * 6, (1.0,) * 6, (-1.0, -1.0), (1.0, 1.0), 0.5, "min_max")  # Werte egal für den Speicher


def saved_bytes(run) -> int:
    seen: dict[tuple, int] = {}

    def pack(tensor):
        storage = tensor.untyped_storage()
        seen[(tensor.device.type, storage.data_ptr())] = storage.nbytes()
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        run()
    return sum(seen.values())


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", choices=("teacher", "student"), default="student")
    parser.add_argument("--scenes", type=int, default=2)
    parser.add_argument("--anchors", type=int, default=12)
    parser.add_argument("--num-to-gen", type=int, default=StudentConfig().num_to_gen)
    parser.add_argument("--anchor-groups", type=int, nargs="+", default=[1])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-threads", type=int, default=4)
    args = parser.parse_args(argv)
    torch.set_num_threads(args.num_threads)
    device = torch.device(args.device)
    data = load_real_data(TeacherConfig().directory, TeacherConfig().subset)
    obs, targets, persons = densest_batch(data, args.scenes)
    targets = Targets(targets.position[:, :, :args.anchors], targets.valid[:, :, :args.anchors], targets.strict)
    obs, targets = obs.to(device), targets.to(device)
    torch.manual_seed(0)
    if args.model == "teacher":
        model = build_teacher(teacher_cfg(TeacherConfig(), PLACEHOLDER, device)).to(device).train()
        step = lambda groups: teacher_step(model, obs, targets, PLACEHOLDER, 0.4, groups, 0)  # noqa: E731
    else:
        model = build_student(student_cfg(StudentConfig(num_to_gen=args.num_to_gen), PLACEHOLDER, device)).to(device)
        model.train()
        tables = [torch.zeros((12, 20, _persons(obs.agents[b]), 2)) for b in range(obs.agents.shape[0])]
        step = lambda groups: student_step(model, obs, targets, tables, PLACEHOLDER, 0.4, groups)  # noqa: E731
    print(f"{args.model}: {len(persons)} Szene(n) mit {persons} Personen, {args.anchors} Anker, Gerät {device}"
          + (f", M = {args.num_to_gen}" if args.model == "student" else ""), flush=True)
    for groups in args.anchor_groups:
        model.zero_grad(set_to_none=True)
        begin = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            step(groups)
            torch.cuda.synchronize(device)
            print(f"  Ankergruppen {groups}: belegt höchstens {torch.cuda.max_memory_allocated(device) / GIB:.2f} GiB, "
                  f"reserviert {torch.cuda.max_memory_reserved(device) / GIB:.2f} GiB, "
                  f"{time.perf_counter() - begin:.1f} s", flush=True)
        else:
            size = saved_bytes(lambda: step(groups))
            windows = args.scenes * args.anchors
            scale = (2 * 12) / windows
            print(f"  Ankergruppen {groups}: gespeichert {size / GIB:.3f} GiB für {windows} Fenster, "
                  f"{time.perf_counter() - begin:.1f} s; hochgerechnet auf 2 Szenen × 12 Anker "
                  f"{size * scale / GIB:.2f} GiB ohne Gruppen", flush=True)


if __name__ == "__main__":
    main()
