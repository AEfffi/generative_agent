"""Kontrolle zu H6: Wie genau lässt sich eine Verschiebung der Zielbahn messen?

    .venv/bin/python -m model_comparison.explain_repeat

``explain_run`` misst jede Änderung gegen die unveränderte Szene im selben Stapel (Zeile 0). Diese Kontrolle
rechnet einen Stapel aus lauter unveränderten Zeilen und fragt, wie weit gleiche Zeilen auseinanderliegen:
einmal über alle Koordinaten aller Personen, einmal im Maß der Auswertung (Mittelpunkt der Zielbahnen).
Geprüft werden je Modell die Szenen, in denen der Stapel am weitesten vom Einzellauf abwich (``null_m``), dazu
ein Stapel, in dem eine Zeile verschoben ist (ändert das die unveränderten Zeilen?).

Ergebnis: ``wiederholgenauigkeit.json`` im Ausgabeordner; ``explain_report`` nennt die Zahlen neben der Messgrenze.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from model_comparison.explain_run import MODELS, Explainer
from simple_social_step import ROOT

ROWS = 8  # von Hand gesetzt: Zeilen im Prüfstapel


def worst_scenes(folder: Path, name: str, count: int) -> list[int]:
    found = []
    for path in sorted((folder / "teile" / name).glob("szene_*.npz")):
        data = np.load(path)
        if not json.loads(str(data["meta"]))["leer"]:
            found.append((float(data["null_m"]), int(path.stem.split("_")[1])))
    return [index for _, index in sorted(found, reverse=True)[:count]]


@torch.no_grad()
def repeatability(explainer: Explainer, name: str, wanted: int) -> dict[str, float]:
    runner, adapter = explainer.runner, explainer.adapters[name]
    number = runner.indices.index(wanted)
    index, item, ids, _, future, targets, senders, *_ = explainer.selection(number)
    seed, memory = explainer.model_seed(index), {}
    batches = runner.batches(index, ids)
    official = runner.predict(name, batches, seed, None, memory)
    position0 = adapter.setup(batches, memory.get(name), seed, future if official.shape[0] > 1 else 0,
                              str(item["recording_name"]))
    off = torch.zeros((ROWS, len(ids)), dtype=torch.bool)
    single = adapter.run(position0, None)[0][0]
    same = adapter.run(position0.expand(ROWS, -1, -1, -1).clone(), off)[0]
    moved = position0.expand(ROWS, -1, -1, -1).clone()
    moved[3, int(senders[0])] += 0.3  # eine Zeile mit verschobenem Sender zwischen lauter unveränderten
    mixed = adapter.run(moved, off)[0][[0, 1, 2, 4, 5, 6, 7]]
    rows = torch.as_tensor(targets, dtype=torch.long)

    def spread(stack: torch.Tensor) -> tuple[float, float]:
        centre = (stack[1:, rows].mean(2) - stack[:1, rows].mean(2)).norm(dim=-1)
        return float((stack[1:] - stack[:1]).abs().max()), float(centre.max())

    everything, centre = spread(same)
    mixed_everything, mixed_centre = spread(mixed)
    return {"szene": index, "personen": int(len(ids)), "stapel_gegen_einzellauf_m": float((same[0] - single).abs().max()),
            "gleiche_zeilen_m": max(everything, mixed_everything), "gleiche_zeilen_mittelpunkt_m": max(centre, mixed_centre)}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="H6-Kontrolle: Wiederholgenauigkeit im Stapel.")
    parser.add_argument("--output-dir", default="outputs/abschluss_20261115/erklaerung")
    parser.add_argument("--modelle", nargs="+", default=None)
    parser.add_argument("--szenen", type=int, default=3, help="je Modell die Szenen mit der größten Nullzeilen-Abweichung")
    parser.add_argument("--num-threads", type=int, default=2)
    args = parser.parse_args(argv)
    torch.set_num_threads(args.num_threads)
    folder = Path(args.output_dir)
    folder = folder if folder.is_absolute() else ROOT / folder
    stamp = json.loads((folder / "lauf.json").read_text(encoding="utf-8"))
    names = [name for name in MODELS if (folder / "teile" / name).is_dir() and (args.modelle is None or name in args.modelle)]
    result: dict[str, list] = {}
    for group in ([name for name in names if name != "spdiff"], [name for name in names if name == "spdiff"]):
        if not group:
            continue
        explainer = Explainer(SimpleNamespace(
            modelle=group, stride=stamp["stride"], max_szenen=None, max_ziele=stamp["max_ziele"],
            naechste=stamp["naechste"], variante=stamp.get("variante", 0), verschiebungen=stamp["verschiebungen_m"]))
        if explainer.stamp_id != stamp["stamp_id"]:
            raise SystemExit("Einstellungen passen nicht zum Lauf im Ausgabeordner")
        for name in group:
            result[name] = [repeatability(explainer, name, index) for index in worst_scenes(folder, name, args.szenen)]
            worst = max(result[name], key=lambda entry: entry["gleiche_zeilen_mittelpunkt_m"])
            print(f"{name}: gleiche Zeilen im Stapel höchstens {1e6 * max(e['gleiche_zeilen_m'] for e in result[name]):.2f} µm, "
                  f"im Mittelpunkt der Zielbahnen {1e6 * worst['gleiche_zeilen_mittelpunkt_m']:.2f} µm "
                  f"(Szenen {[entry['szene'] for entry in result[name]]})", flush=True)
    (folder / "wiederholgenauigkeit.json").write_text(json.dumps(
        {"lauf": stamp["stamp_id"], "zeilen": ROWS, "modelle": result}, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
