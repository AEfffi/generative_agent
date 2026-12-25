"""Auswertung auf ``last.pt``: Genauigkeit auf val mit K Welten, 10 gegen 40 Euler-Schritte mit gleichem Rauschen.

    .venv/bin/python -m agent_flow.evaluate_steps outputs/agent_flow/ego_flow_20261203 --worlds 20 --steps 10 40

Für jeden Lauf (Ordner mit ``checkpoints/last.pt``) und jede Schrittzahl: JADE_avg, minJADE, JFDE_avg, minJFDE auf
der strengen Kohorte (wie im Training, ``rollout.world_errors``) und die Streuung des ersten gezogenen Schritts über
die Welten (Standardabweichung je Person und Achse, gemittelt; zeigt, ob 10 Schritte die Verteilung verengen).
Das Rauschen hängt nur vom Datensatzindex der Szene ab, ist also für beide Schrittzahlen dasselbe. Der feste Kopf
(V2) hat kein Rauschen und keine Schritte: eine Welt, einmal gerechnet. Ergebnis: ``auswertung_schritte.json`` im
Reihenordner. Nur val, kein test.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from agent_based_pedestrians.scenes import load_real_data

from .flow import FlowSettings, time_grid
from .rollout import sample_futures, world_errors
from .run_train import RealSource, TrainConfig, load_model


@torch.no_grad()
def evaluate(model, source, worlds: int, steps: int | None, batch_size: int, limit: int | None) -> dict:
    flow = model.config.head == "flow"
    grid = time_grid(FlowSettings(schedule="uniform", steps=steps)) if flow else None
    sums: dict[str, float] = {}
    spread_sum, spread_count = 0.0, 0
    for obs, targets, meta in source.batches("val", batch_size, limit=limit):
        positions = sample_futures(model, obs, targets.position.shape[2], worlds if flow else 1,
                                   list(meta.dataset_index), grid)
        for key, value in world_errors(positions, targets, obs.agents).items():
            sums[key] = sums.get(key, 0) + value
        if flow and worlds > 1:
            first = positions[:, :, :, 0] - obs.history[:, None, :, -1]            # [B,K,A,2]
            spread = first.std(1)                                                   # [B,A,2]
            spread_sum += float(spread[obs.agents].sum())
            spread_count += int(obs.agents.sum()) * 2
    scenes = max(sums.get("scenes", 0), 1)
    result = {key.replace("_sum", "_m"): sums[key] / scenes for key in sums if key.endswith("_sum")}
    result.update(scenes=sums.get("scenes", 0), persons=sums.get("persons", 0), worlds=worlds if flow else 1)
    if spread_count:
        result["first_step_spread_cm"] = 100 * spread_sum / spread_count
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("series", help="Reihenordner mit den Läufen, z. B. outputs/agent_flow/ego_flow_20261203")
    parser.add_argument("--worlds", type=int, default=20)
    parser.add_argument("--steps", type=int, nargs="+", default=[10, 40])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-val-scenes", type=int)
    parser.add_argument("--runs", nargs="*", help="nur diese Läufe (Ordnernamen)")
    parser.add_argument("--num-threads", type=int, default=4)
    args = parser.parse_args(argv)
    torch.set_num_threads(args.num_threads)
    series = Path(args.series)
    defaults = TrainConfig()
    source = RealSource(load_real_data(defaults.directory, defaults.subset))
    output = series / ("auswertung_schritte.json" if args.max_val_scenes is None else "auswertung_schritte_probe.json")
    results = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {}
    runs = sorted(path for path in series.iterdir() if (path / "checkpoints" / "last.pt").is_file())
    for run in runs:
        if args.runs and run.name not in args.runs:
            continue
        model, _ = load_model(run / "checkpoints" / "last.pt")
        for steps in (args.steps if model.config.head == "flow" else [None]):
            key = f"{run.name}/{'fest' if steps is None else f'{steps}_schritte'}"
            if key in results:
                continue
            began = time.perf_counter()
            result = evaluate(model, source, args.worlds, steps, args.batch_size, args.max_val_scenes)
            result["seconds"] = time.perf_counter() - began
            results[key] = result
            output.write_text(json.dumps(results, indent=2), encoding="utf-8")
            spread = f", Streuung erster Schritt {result['first_step_spread_cm']:.2f} cm" if "first_step_spread_cm" in result else ""
            print(f"{key}: JADE_avg {result['JADE_avg_m']:.4f} m, minJADE {result['minJADE_m']:.4f} m, "
                  f"JFDE_avg {result['JFDE_avg_m']:.4f} m (K = {result['worlds']}){spread}, {result['seconds']:.0f} s",
                  flush=True)
    print(f"Gespeichert: {output}")


if __name__ == "__main__":
    main()
