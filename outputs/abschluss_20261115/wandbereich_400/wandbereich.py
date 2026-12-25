"""Wandanteil bis |x| <= 4,00 m neben 4,25 m, auf allen val-Szenen (Gegenprobe zu Kapitel 4.2.2, 23.12.2026).

Die Endtabelle speichert keine Bahnen und zählt nur bis 4,25 m. Dieses Skript ruft dieselben Modelle mit denselben Seeds
noch einmal auf, zählt je Welt und Person beide Bereiche und legt die Bahnen ab. Am Code der Endtabelle ändert sich nichts.
Je Szene wird geprüft: Treffer bei 4,25 m und ADE müssen mit der gespeicherten Endtabelle übereinstimmen.

    PYTHONPATH=. .venv/bin/python -W ignore outputs/abschluss_20261115/wandbereich_400/wandbereich.py \
        --gruppe spdiff --modelle spdiff

Ergebnis: bahnen/<modell>/szene_<index>.npz mit tracks [K,n,13,2] (Anker und 12 Schritte), ids, wand_425 und wand_400 [K,n].
Vorhandene Szenen werden übersprungen, ein abgebrochener Lauf lässt sich neu starten. Nur val, kein Training.
"""
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from model_comparison.endtabelle_run import Table, resolve
from agent_based_pedestrians.scenes import wall_boxes
from moflow_objectives.losses import wall_crossing

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--gruppe", required=True)
parser.add_argument("--modelle", nargs="+", required=True)
parser.add_argument("--max-szenen", type=int, help="nur zur Probe")
args = parser.parse_args()
torch.set_num_threads(1)

stored = resolve(f"outputs/abschluss_20261115/endtabelle/teile/{args.gruppe}")
table = Table(SimpleNamespace(gruppe=args.gruppe, modelle=args.modelle, max_szenen=None, nur_stempel=False, device="cpu",
                              split="val", referenz=None, endstand_manifest=None), 1)
runner, layout = table.runner, table.runner.layout
names = [name for name in table.names if name in args.modelle]
assert set(names) == set(args.modelle), (names, args.modelle)
for name in names:
    folder = HERE / "bahnen" / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "lauf.json").write_text(json.dumps(
        {"gruppe": args.gruppe, "split": "val", "checkpoint": table.stamp["checkpoints"].get(name),
         "model_seed": table.stamp["model_seed"], "daten_sha256": table.stamp["daten_sha256"]}, indent=1), encoding="utf-8")

began, done = time.time(), 0
for number in range(len(layout.scenes)):
    index, rows = int(layout.scenes[number]["index"]), layout.rows[number]
    if not len(rows):
        continue
    targets = {name: HERE / "bahnen" / name / f"szene_{index:04d}.npz" for name in names}
    if all(path.exists() for path in targets.values()):
        continue
    if args.max_szenen and done >= args.max_szenen:
        break
    item = runner.wrapped[index]
    ids = item["agent_ids"].numpy()
    batches, memory = runner.batches(index, ids), {}
    wide = wall_boxes([str(item["recording_name"])], runner.bands)
    assert torch.allclose(wide[0, :2], torch.tensor([-4.25, 4.25], dtype=wide.dtype)), wide
    slim = wide.clone()
    slim[:, 0], slim[:, 1] = -4.0, 4.0
    anchor, truth = layout.anchors[number], layout.truth[number]
    with np.load(stored / f"szene_{index:04d}.npz") as old:
        known = {name: (old[f"{name}|wand"].astype(bool), old[f"{name}|ade_m"]) for name in names}
    for name in names:
        if name == "echt":
            future = truth[None]
        else:
            future = runner.predict(name, batches, runner.stamp["model_seed"] + index, None, memory)[:, rows]
        assert np.isfinite(future).all(), (name, index)
        start = np.broadcast_to(anchor[None, :, None], (len(future), len(rows), 1, 2))
        tracks = np.concatenate([start, future], axis=2)
        relative = torch.as_tensor(tracks[None, :, :, 1:] - tracks[None, :, :, :1], dtype=torch.float32)
        origin = torch.as_tensor(tracks[0, :, 0], dtype=torch.float32)[None]
        mask = torch.ones(1, len(rows), dtype=torch.bool)
        hits = [wall_crossing(relative, origin, mask, box)[0].numpy().astype(bool) for box in (wide, slim)]
        ade = np.linalg.norm(future - truth[None], axis=-1).mean(-1)
        assert (hits[0] == known[name][0]).all(), (name, index, "Wandtreffer weichen von der Endtabelle ab")
        assert np.abs(ade - known[name][1]).max() < 1e-5, (name, index, "ADE weicht von der Endtabelle ab")
        temporary = targets[name].with_suffix(".tmp.npz")
        np.savez_compressed(temporary, tracks=tracks.astype(np.float32), ids=ids[rows], wand_425=hits[0], wand_400=hits[1])
        temporary.replace(targets[name])
    done += 1
    if done in (1, 5) or done % 25 == 0:
        print(f"{time.strftime('%H:%M:%S')} {args.gruppe}: {done} Szenen neu, zuletzt {index}, {(time.time() - began) / 60:.1f} min",
              flush=True)

for name in names:
    files = sorted((HERE / "bahnen" / name).glob("szene_*.npz"))
    both = [(data["wand_425"].mean(0), data["wand_400"].mean(0)) for data in map(np.load, files)]
    wide, slim = (100 * float(np.concatenate(part).mean()) for part in zip(*both))
    print(f"{name}: {len(files)} Szenen, {sum(len(a) for a, _ in both)} Personenfenster | Wand bis 4,25 m {wide:.2f} % | "
          f"bis 4,00 m {slim:.2f} %", flush=True)
print(f"{time.strftime('%H:%M:%S')} {args.gruppe} fertig: {done} Szenen neu, {(time.time() - began) / 60:.1f} min", flush=True)
