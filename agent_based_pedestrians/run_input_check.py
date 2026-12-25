"""Welche Eingaben benutzt eine trainierte Ego-Policy? Gezielte Änderungen, Wirkung auf den nächsten Schritt.

    .venv/bin/python -m agent_based_pedestrians.run_input_check \\
        --run outputs/agent_based_pedestrians/schritt_20261114/ego_first_distance_track_fill_seed42 \\
        --output-dir outputs/agent_based_pedestrians/schritt_20261114/eingaben_seed42

Je Szene des Validierungssplits wird genau eine Eingabe geändert und der vorhergesagte nächste Schritt neu
berechnet. Berichtet wird die mittlere Änderung |Δ Schritt| in cm; bei Nachbarn getrennt nach deren Abstand zur
Person, deren Schritt gemessen wird, bei Wänden nach dem Abstand dieser Person zur nächsten Wand. Eine Eingabe, die
das Modell gar nicht bekommt, ergibt genau 0.

Änderungen (gemessen werden nur Personen mit bekannter Geschwindigkeit, also zwei gültigen letzten Punkten):

* eigene Geschwindigkeit: die eigene Bahn um den Anker um 20 % gestreckt, nur diese Person;
* Ort im Gang: die ganze Szene 1 m entlang des Gangs verschoben, Wände fest; nur Personen, deren Punkte vorher
  und nachher im Wandbereich liegen (dort ändern sich die Wandmerkmale nicht);
* alle Nachbarn: die Nachrichten aller anderen abgeschaltet (Eingriff wie in ``run_interventions``);
* Nachbar entfernt: eine Person aus der Szene genommen;
* Nachbar seitlich: eine Person samt ganzer Bahn 0,5 m quer zum Gang verschoben;
* Nachbar Gegenrichtung: die Bahn einer Person am Anker gespiegelt, gleicher Ort, entgegengesetzte Gehrichtung;
* Nachbar frühere Punkte: nur die ersten sechs ihrer acht Punkte 0,5 m quer verschoben; jetziger Ort und
  jetzige Geschwindigkeit bleiben, es ändert sich nur, was über die acht Punkte je Nachbar hineingeht;
* Wände weg: Wandmerkmale ungültig;
* Wände 0,3 m weiter: beide Wände 0,3 m nach außen.

Je Szene werden bis zu acht Personen (fester Zufall) als „veränderte Person“ gewählt.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .data import Observation
from .geometry import Walls
from .run_train import ROOT, RealSource, load_policy
from .scenes import load_real_data

NEIGHBOR_BINS = (0.0, 0.75, 1.5, 3.0, 4.5, 6.0, float("inf"))
WALL_BINS = (0.0, 0.3, 0.6, 1.0, float("inf"))
PER_SCENE = 8
SIDE_M, SHIFT_M, STRETCH, WALL_M, EARLY = 0.5, 1.0, 1.2, 0.3, 6
OWN = ("eigene Geschwindigkeit", "Ort im Gang")
NEIGHBOR = ("alle Nachbarn", "Nachbar entfernt", "Nachbar seitlich", "Nachbar Gegenrichtung", "Nachbar frühere Punkte")
WALL = ("Wände weg", "Wände 0,3 m weiter")


class Tally:
    """Summe und Anzahl der Änderungen je Abstandsbereich."""

    def __init__(self, edges):
        self.edges = edges
        self.total = [0.0] * (len(edges) - 1)
        self.count = [0] * (len(edges) - 1)
        self.visible = [0] * (len(edges) - 1)  # Änderungen über 1 mm

    def add(self, change: torch.Tensor, key: torch.Tensor) -> None:
        for index in range(len(self.edges) - 1):
            mask = (key >= self.edges[index]) & (key < self.edges[index + 1])
            self.total[index] += float(change[mask].sum())
            self.count[index] += int(mask.sum())
            self.visible[index] += int((change[mask] > 1e-3).sum())

    def rows(self) -> list[dict]:
        return [{"von_m": low, "bis_m": high, "personen": count,
                 "mittel_cm": 100 * total / count if count else None, "sichtbar": visible / count if count else None}
                for low, high, total, count, visible in zip(self.edges[:-1], self.edges[1:], self.total, self.count,
                                                            self.visible)]


def replaced(obs: Observation, history=None, valid=None, agents=None, walls=None) -> Observation:
    return Observation(obs.history if history is None else history, obs.valid if valid is None else valid,
                       obs.agents if agents is None else agents, obs.walls if walls is None else walls)


@torch.no_grad()
def check(model, source, split: str = "val", limit: int | None = None, seed: int = 0) -> dict:
    """Mittlere Änderung des nächsten Schritts je Eingabeänderung; Szenen einzeln."""
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    tallies = {**{name: Tally((0.0, float("inf"))) for name in OWN},
               **{name: Tally(NEIGHBOR_BINS) for name in NEIGHBOR}, **{name: Tally(WALL_BINS) for name in WALL}}
    x_min = max(band.x_min for band in source.data.bands.values())
    x_max = min(band.x_max for band in source.data.bands.values())
    error, step, expected, scenes = [0.0, 0], [0.0, 0], [0.0, 0], 0
    for obs, targets, _ in source.batches(split, 1, limit=limit):
        known = obs.agents[0] & obs.valid[0, :, -1] & obs.valid[0, :, -2]
        if int(known.sum()) < 2:
            continue
        scenes += 1
        count = obs.agents.shape[1]
        base = model(obs).displacement[0]
        anchor = obs.history[0, :, -1]
        last = anchor - obs.history[0, :, -2]
        distance = (anchor[:, None] - anchor[None]).norm(dim=-1)
        measured = known & targets.valid[0, :, 0]
        error[0] += float((base - (targets.position[0, :, 0] - anchor)).norm(dim=-1)[measured].sum())
        error[1] += int(measured.sum())
        step[0] += float(base.norm(dim=-1)[known].sum())
        step[1] += int(known.sum())

        def change(changed: Observation, gate=None) -> torch.Tensor:
            return (model(changed, gate).displacement[0] - base).norm(dim=-1)

        others = obs.agents[0][None] & ~torch.eye(count, dtype=torch.bool)
        nearest = torch.where(others, distance, torch.full_like(distance, float("inf"))).min(-1).values
        tallies["alle Nachbarn"].add(change(obs, obs.history.new_zeros(1, count, count))[known], nearest[known])

        seen = obs.valid[0] & obs.agents[0][:, None]
        x = torch.where(seen, obs.history[0, :, :, 0], torch.zeros_like(obs.history[0, :, :, 0]))
        inside = (((x >= x_min + 0.3) & (x <= x_max - 0.3 - SHIFT_M)) | ~seen).all(-1) & known
        shifted = replaced(obs, history=obs.history + obs.history.new_tensor([SHIFT_M, 0.0]))
        tallies["Ort im Gang"].add(change(shifted)[inside], torch.zeros(int(inside.sum())))

        if bool(obs.walls.valid.all()):
            width = float(obs.walls.segments[0, 1, 0, 1])
            within = known & (anchor[:, 0] >= x_min) & (anchor[:, 0] <= x_max)
            to_wall = torch.minimum(anchor[:, 1], width - anchor[:, 1]).clamp_min(0.0)
            off = Walls(obs.walls.segments, obs.walls.normals, torch.zeros_like(obs.walls.valid))
            tallies["Wände weg"].add(change(replaced(obs, walls=off))[within], to_wall[within])
            segments = obs.walls.segments.clone()
            segments[:, 0, :, 1] -= WALL_M
            segments[:, 1, :, 1] += WALL_M
            wider = Walls(segments, obs.walls.normals, obs.walls.valid)
            tallies["Wände 0,3 m weiter"].add(change(replaced(obs, walls=wider))[within], to_wall[within])

        candidates = known.nonzero().flatten()
        chosen = candidates[torch.randperm(len(candidates), generator=generator)[:PER_SCENE]]
        for person in chosen.tolist():
            rest = known.clone()
            rest[person] = False
            own = obs.valid[0, person]

            history = obs.history.clone()
            history[0, person] = torch.where(own[:, None], anchor[person] + STRETCH * (obs.history[0, person] - anchor[person]),
                                             obs.history[0, person])
            tallies["eigene Geschwindigkeit"].add(change(replaced(obs, history=history))[person:person + 1], torch.zeros(1))
            expected[0] += (STRETCH - 1) * float(last[person].norm())
            expected[1] += 1

            agents, valid = obs.agents.clone(), obs.valid.clone()
            agents[0, person], valid[0, person] = False, False
            tallies["Nachbar entfernt"].add(change(replaced(obs, valid=valid, agents=agents))[rest], distance[person][rest])

            history = obs.history.clone()
            history[0, person, :, 1] = torch.where(own, history[0, person, :, 1] + SIDE_M, history[0, person, :, 1])
            tallies["Nachbar seitlich"].add(change(replaced(obs, history=history))[rest], distance[person][rest])

            history = obs.history.clone()
            history[0, person, :, 0] = torch.where(own, 2 * anchor[person, 0] - history[0, person, :, 0], history[0, person, :, 0])
            tallies["Nachbar Gegenrichtung"].add(change(replaced(obs, history=history))[rest], distance[person][rest])

            history = obs.history.clone()
            early = own.clone()
            early[EARLY:] = False
            history[0, person, :, 1] = torch.where(early, history[0, person, :, 1] + SIDE_M, history[0, person, :, 1])
            tallies["Nachbar frühere Punkte"].add(change(replaced(obs, history=history))[rest], distance[person][rest])
    config = model.config
    return {"szenen": scenes, "split": split,
            "bezug": {"ein_schritt_fehler_cm": 100 * error[0] / max(error[1], 1),
                      "schrittlaenge_cm": 100 * step[0] / max(step[1], 1),
                      "eigene_geschwindigkeit_bei_konstanter_geschwindigkeit_cm": 100 * expected[0] / max(expected[1], 1)},
            "modell": {"neighbor_track": config.neighbor_track, "neighbor_history": config.neighbor_history,
                       "fill_history": config.fill_history, "use_social": config.use_social, "use_walls": config.use_walls,
                       "bandwidth_m": config.bandwidth_m, "parameter": sum(p.numel() for p in model.parameters()),
                       "paar_eingang": model.pair[0].in_features, "kopf_eingang": model.head[0].in_features},
            "aenderungen": {name: tally.rows() for name, tally in tallies.items()}}


def _cm(value) -> str:
    return "–" if value is None else f"{value:.2f}".replace(".", ",")


def _range(low: float, high: float) -> str:
    text = f"{low:g}–{high:g} m" if high != float("inf") else f"ab {low:g} m"
    return text.replace(".", ",")


def write_report(path: Path, results: dict[str, dict]) -> None:
    lines = ["# Welche Eingaben benutzt die Policy?", "",
             f"Split `{next(iter(results.values()))['split']}`. Je Änderung die mittlere Änderung des nächsten Schritts "
             "in cm (Definitionen im Kopf von `agent_based_pedestrians/run_input_check.py`). 0,00 heißt: Diese "
             "Eingabe bekommt das Modell nicht.", ""]
    for name, result in results.items():
        model, reference, changes = result["modell"], result["bezug"], result["aenderungen"]
        lines += [f"## {name}", "",
                  f"{result['szenen']} Szenen; {model['parameter']} Parameter; Paar-Eingang {model['paar_eingang']} "
                  f"Zahlen, Kopf-Eingang {model['kopf_eingang']}; acht Punkte je Nachbar: "
                  f"{'ja' if model['neighbor_track'] else 'nein'}; Auffüllen: {'ja' if model['fill_history'] else 'nein'}. "
                  f"Bezug: Schrittlänge {_cm(reference['schrittlaenge_cm'])} cm, Ein-Schritt-Fehler "
                  f"{_cm(reference['ein_schritt_fehler_cm'])} cm.", "",
                  "| eigene Eingabe | Änderung [cm] | bei konstanter Geschwindigkeit [cm] |", "|---|---|---|",
                  f"| eigene Geschwindigkeit +20 % | {_cm(changes['eigene Geschwindigkeit'][0]['mittel_cm'])} | "
                  f"{_cm(reference['eigene_geschwindigkeit_bei_konstanter_geschwindigkeit_cm'])} |",
                  f"| Ort im Gang +1 m | {_cm(changes['Ort im Gang'][0]['mittel_cm'])} | 0,00 |", ""]
        bins = changes[NEIGHBOR[0]]
        lines += ["| Nachbar, Abstand | " + " | ".join(_range(row["von_m"], row["bis_m"]) for row in bins) + " |",
                  "|---|" + "---|" * len(bins)]
        for change in NEIGHBOR:
            lines.append(f"| {change} | " + " | ".join(_cm(row["mittel_cm"]) for row in changes[change]) + " |")
        lines.append("| Personen (Nachbar entfernt) | " + " | ".join(str(row["personen"]) for row in changes["Nachbar entfernt"]) + " |")
        bins = changes[WALL[0]]
        lines += ["", "| Wand, Abstand der Person | " + " | ".join(_range(row["von_m"], row["bis_m"]) for row in bins) + " |",
                  "|---|" + "---|" * len(bins)]
        for change in WALL:
            lines.append(f"| {change} | " + " | ".join(_cm(row["mittel_cm"]) for row in changes[change]) + " |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", nargs="+", required=True, help="Laufordner, wahlweise NAME=Laufordner")
    parser.add_argument("--checkpoint", default="best", choices=("best", "last"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", default="val", choices=("train", "val"))
    parser.add_argument("--max-scenes", type=int, help="nur für Probeläufe")
    parser.add_argument("--num-threads", type=int, default=4)
    args = parser.parse_args(argv)
    torch.set_num_threads(args.num_threads)
    source = RealSource(load_real_data())
    results = {}
    for entry in args.run:
        name, _, folder = entry.rpartition("=") if "=" in entry else ("", "", entry)
        path = Path(folder) if Path(folder).is_absolute() else ROOT / folder
        model, _ = load_policy(path / "checkpoints" / f"{args.checkpoint}.pt")
        results[name or path.name] = check(model, source, args.split, args.max_scenes)
    output = Path(args.output_dir) if Path(args.output_dir).is_absolute() else ROOT / args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    (output / "eingaben.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    write_report(output / "EINGABEN.md", results)
    print(f"Geschrieben: {output / 'EINGABEN.md'}")


if __name__ == "__main__":
    main()
