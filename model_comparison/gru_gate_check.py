"""Auf wen hört die Social-GRU? Distanzgewicht gegen gelerntes Tor auf allen val-Szenen (nur lesen, nichts trainiert).

    PYTHONPATH=$PWD:$PWD/src .venv/bin/python -m model_comparison.gru_gate_check \
        --output outputs/abschluss_20261115/gru_tor_20261124/ergebnis.txt

Das Paargewicht der Social-GRU (``simple_social_step/model.py``) ist exp(−d²/2b²) · sigmoid(Tor), b = 1,5 m; das
Tor ist ein kleines Netz auf Lage, Geschwindigkeit und Zustand beider Personen. Hier wird für jedes Paar (Empfänger
i geht mindestens 0,3 m/s) das Tor = Gewicht ÷ Gauß ausgerechnet und nach Abstand, Lage (vorn/seitlich/hinten in
Gehrichtung von i, Grenze 0,3 m) und Richtung von j (gleich: cos > 0,5, entgegen: cos < −0,5) aufgeteilt; dazu das
mittlere Tor je Vorhersageschritt. Alle Schwellen sind von Hand gesetzt und stehen unten als Konstanten.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

MOVING_MPS = 0.3  # von Hand gesetzt: ab hier zählt eine Person als gehend
FRONT_M = 0.3  # von Hand gesetzt: vorn/hinten ab 0,3 m entlang der Gehrichtung des Empfängers
REACH_M = 3.0  # von Hand gesetzt: Paare bis 3 m
OPEN = 0.5  # von Hand gesetzt: Tor gilt als offen über 0,5
DISTANCE_BINS = ((0.0, 1.0), (1.0, 2.0), (2.0, 3.0))


def pairs_of(model, inputs, horizon: int) -> list[np.ndarray]:
    """Je Vorhersageschritt ein Feld [n, 6]: Abstand, Lage vorn, cos Richtung, Gauß, Tor, j geht."""
    with torch.no_grad():
        out = model.rollout(inputs.past_position, inputs.past_valid, inputs.agent_mask, horizon=horizon,
                            return_trace=True, trace_pairs=True)
    mask = inputs.agent_mask[0].numpy().astype(bool)
    bandwidth = float(model.config.bandwidth_m)
    steps = []
    for trace in out.trace:
        weight = trace["pair_weight"][0].numpy()
        position, velocity = trace["position_in"][0].numpy(), trace["velocity_in"][0].numpy()
        known = trace["velocity_known_in"][0].numpy().astype(bool)
        offset = position[None] - position[:, None]  # [i,j]: Sicht von i auf j
        distance = np.linalg.norm(offset, axis=-1)
        gauss = np.exp(-0.5 * distance ** 2 / bandwidth ** 2)
        speed = np.linalg.norm(velocity, axis=-1)
        rows = []
        for i in np.flatnonzero(mask & known & (speed >= MOVING_MPS)):
            heading = velocity[i] / speed[i]
            for j in np.flatnonzero(mask):
                if j == i or distance[i, j] > REACH_M:
                    continue
                moving = bool(known[j] and speed[j] >= MOVING_MPS)
                cosine = float(velocity[j] @ heading / speed[j]) if moving else np.nan
                rows.append((distance[i, j], offset[i, j] @ heading, cosine, gauss[i, j],
                             weight[i, j] / max(gauss[i, j], 1e-12), float(moving)))
        steps.append(np.array(rows, dtype=np.float64).reshape(-1, 6))
    return steps


def report(steps: list[np.ndarray]) -> str:
    lines = ["Social-GRU: Tor (sigmoid) = Paargewicht ÷ Gauß-Distanzgewicht, alle val-Szenen, Paare bis 3 m",
             "", "1) Erster Vorhersageschritt nach Abstand (Empfänger geht):"]
    first = steps[0]
    for low, high in DISTANCE_BINS:
        part = first[(first[:, 0] >= low) & (first[:, 0] < high)]
        if not len(part):
            lines.append(f"   {low:.0f}–{high:.0f} m: keine Paare")
            continue
        lines.append(f"   {low:.0f}–{high:.0f} m: {len(part):7d} Paare, Gauß im Median {np.median(part[:, 3]):.2f}, "
                     f"Tor im Median {np.median(part[:, 4]):.3f}, Tor offen (> {OPEN}) {100 * np.mean(part[:, 4] > OPEN):4.1f} %")
    lines += ["", "2) Erster Vorhersageschritt nach Lage und Richtung (beide gehen), Anteil Tor offen:"]
    moving = first[first[:, 5] > 0]
    places = (("vorn", moving[:, 1] > FRONT_M), ("seitlich", np.abs(moving[:, 1]) <= FRONT_M),
              ("hinten", moving[:, 1] < -FRONT_M))
    kinds = (("gleiche Richtung", moving[:, 2] > 0.5), ("entgegen", moving[:, 2] < -0.5),
             ("kreuzend", np.abs(moving[:, 2]) <= 0.5))
    for place, where in places:
        cells = []
        for kind, how in kinds:
            part = moving[where & how]
            cells.append(f"{kind} {100 * np.mean(part[:, 4] > OPEN):4.1f} % (n={len(part)})" if len(part) >= 30
                         else f"{kind} – (n={len(part)})")
        lines.append(f"   {place:9s}: " + " | ".join(cells))
    lines += ["", "3) Tor je Vorhersageschritt (alle Paare bis 3 m): Mittel, 99-%-Wert, Anteil über 0,1"]
    for number, step in enumerate(steps, start=1):
        if not len(step):
            lines.append(f"   Schritt {number:2d}: keine Paare")
            continue
        lines.append(f"   Schritt {number:2d}: {step[:, 4].mean():.4f}  {np.quantile(step[:, 4], 0.99):.4f}  "
                     f"{100 * np.mean(step[:, 4] > 0.1):5.2f} %")
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    from model_comparison import explain_t1_run

    parser = argparse.ArgumentParser(description="Auf wen hört die Social-GRU? (val, nur lesen)")
    parser.add_argument("--output", default="outputs/abschluss_20261115/gru_tor_20261124/ergebnis.txt")
    parser.add_argument("--schritte", type=int, default=12)
    args = parser.parse_args(argv)
    began = time.perf_counter()
    explainer = explain_t1_run.Explainer(SimpleNamespace(
        modelle=["gru"], richtungen=5, verschiebungen=[0.3], stride=1, max_szenen=10_000, max_ziele=1, naechste=6,
        nur_stempel=False, referenz="", streng=False))
    runner, model = explainer.runner, explainer.adapters["gru"].model
    collected: list[list[np.ndarray]] = [[] for _ in range(args.schritte)]
    for index in range(len(runner.wrapped)):
        inputs = runner.batches(index, runner.wrapped[index]["agent_ids"].numpy())["base"][0].inputs
        for number, step in enumerate(pairs_of(model, inputs, args.schritte)):
            collected[number].append(step)
    text = report([np.concatenate(step) for step in collected])
    text += (f"\nCheckpoint: {runner.stamp['checkpoints']['gru']['pfad']} (b = {model.config.bandwidth_m} m, "
             f"Tor {'an' if model.config.pair_gate else 'aus'}); {len(runner.wrapped)} val-Szenen; "
             f"{time.perf_counter() - began:.0f} s\n")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
