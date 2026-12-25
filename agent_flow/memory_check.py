"""Speicherbedarf eines Optimierungsschritts auf dem dichtesten Batch (Prüfung vor dem Einreichen, 03.12.).

    .venv/bin/python -m agent_flow.memory_check --variant V3 --scenes 1                # lokal auf der CPU, hochrechnen
    python -m agent_flow.memory_check --variant V3 --scenes 8 --device cuda            # auf einer GPU: echte Spitze

Der Batch besteht aus den ``--scenes`` größten train-Szenen; die größte hat 143 Personen. Ein Batch wird auf die
größte Szene darin aufgefüllt, deshalb kostet jeder Batch mit dieser Szene so viel wie 8 Szenen mit 143 Personen,
und der Bedarf wächst linear mit der Zahl der Szenen. Gerechnet wird ein voller Optimierungsschritt (Vorwärts und
Rückwärts über alle 12 Anker, wahlweise in Ankergruppen) wie im Training. Gemeldet werden:

- die für die Rückwärtsrechnung gespeicherten Tensoren (``saved_tensors_hooks``, je Speicherblock einmal gezählt;
  geräteunabhängig, ohne Gruppen),
- auf CUDA die Spitze des Allokators, auf der CPU der höchste Anstieg des Prozessspeichers (RSS, alle 2 ms gemessen).
  Auf der CPU ist nur die erste Angabe eines Aufrufs sauber (danach hält der Prozess schon Speicher): je Gruppenzahl
  einen eigenen Aufruf.
"""
from __future__ import annotations

import argparse
import threading
import time

import torch

from agent_based_pedestrians.scenes import load_real_data, load_split, make_loader, to_observation

from .model import AgentFlowConfig, EgoAgentFlow
from .run_train import POLICY_CORE, VARIANTS, TrainConfig, backward_batch

GIB = 2 ** 30


class RssPeak:
    """Höchster Prozessspeicher (RSS) während eines Blocks, in einem Nebenfaden abgetastet."""

    def __init__(self, interval: float = 0.002):
        import psutil

        self.process, self.interval = psutil.Process(), interval
        self.base = self.peak = 0
        self._stop = threading.Event()

    def _watch(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.process.memory_info().rss)
            time.sleep(self.interval)

    def __enter__(self):
        self.base = self.peak = self.process.memory_info().rss
        self._thread = threading.Thread(target=self._watch, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)


def saved_bytes(model, obs, targets, settings, groups: int = 1) -> int:
    """Summe der für die Rückwärtsrechnung gespeicherten Tensoren (ohne Gruppen: alle 12 Anker auf einmal)."""
    seen: dict[tuple, int] = {}

    def pack(tensor):
        storage = tensor.untyped_storage()
        seen[(tensor.device.type, storage.data_ptr())] = storage.nbytes()
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        model.zero_grad(set_to_none=True)
        backward_batch(model, obs, targets, settings, torch.Generator().manual_seed(0), groups)
    return sum(seen.values())


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--variant", default="V3", choices=sorted(VARIANTS))
    parser.add_argument("--scenes", type=int, default=1, help="so viele der größten train-Szenen im Batch")
    parser.add_argument("--anchor-groups", type=int, nargs="+", default=[1])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-threads", type=int, default=4)
    args = parser.parse_args(argv)
    torch.set_num_threads(args.num_threads)
    device = torch.device(args.device)
    defaults = TrainConfig(variant=args.variant)
    data = load_real_data(defaults.directory, defaults.subset)
    dataset = load_split(data, "train")
    persons = [len(scene["past_traj_original_scale"]) for scene in dataset.scenes]
    largest = sorted(range(len(persons)), key=lambda index: -persons[index])[:args.scenes]
    batch = next(iter(make_loader(dataset, len(largest), False, indices=sorted(largest))))
    obs, targets = to_observation(batch, data.bands)
    obs, targets = obs.to(device), targets.to(device)
    core, head = VARIANTS[args.variant]
    policy = None
    if core == "policy":
        policy = {**POLICY_CORE, "position_scale_m": data.position_scale_m, "velocity_scale_mps": data.velocity_scale_mps}
    model = EgoAgentFlow(AgentFlowConfig(core=core, head=head, velocity_scale_mps=data.velocity_scale_mps,
                                         policy=policy)).to(device).train()
    slots = obs.agents.shape[1]
    print(f"{args.variant}: {len(largest)} Szene(n) mit {[persons[index] for index in sorted(largest)]} Personen, "
          f"aufgefüllt auf {slots}; {targets.position.shape[2]} Anker, Gerät {device}")
    for groups in args.anchor_groups:  # zuerst die Spitze: Ein früherer Durchlauf hielte sonst schon Speicher
        model.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            begin = time.perf_counter()
            backward_batch(model, obs, targets, defaults.flow, torch.Generator().manual_seed(0), groups)
            torch.cuda.synchronize(device)
            seconds = time.perf_counter() - begin
            peak = (f"Allokator höchstens {torch.cuda.max_memory_allocated(device) / GIB:.2f} GiB, "
                    f"reserviert {torch.cuda.max_memory_reserved(device) / GIB:.2f} GiB")
        else:
            with RssPeak() as watch:
                begin = time.perf_counter()
                backward_batch(model, obs, targets, defaults.flow, torch.Generator().manual_seed(0), groups)
                seconds = time.perf_counter() - begin
            peak = f"Prozessspeicher höchstens {(watch.peak - watch.base) / GIB:.2f} GiB über dem Stand davor"
        print(f"  Ankergruppen {groups}: {peak}, {seconds:.1f} s")
    saved = saved_bytes(model, obs, targets, defaults.flow)
    print(f"  für die Rückwärtsrechnung gespeichert (alle Anker auf einmal): {saved / GIB:.2f} GiB")


if __name__ == "__main__":
    main()
