"""Korridorwände von bi2009: Lage aus dem Aufnahmenamen, Abstände aus den echten Bahnen.

Der Gang läuft entlang x, die Wände liegen bei y = 0 und y = Breite. Die Breite steht im
Aufnahmenamen (``bot-300-…`` = 3,00 m, ``bot-360-…`` = 3,60 m). Alles andere wird aus den
Trainingsdaten gemessen, je Gangbreite getrennt:

* **Wandbereich in x:** Die Wand steht nicht über die ganze Aufnahme; an den Enden laufen
  Menschen auch außerhalb. Gezählt wird der zusammenhängende Bereich um die Mitte, in dem
  (fast) kein echter Punkt hinter einer Wandlinie liegt (dieselbe Regel wie im
  Weltbaukasten, ``model_comparison/worldbuilder/findings.py``).
* **Randlinie:** In diesem Bereich kommen echte Menschen der Wand nur bis auf einen kleinen
  Abstand nahe (Körpermitte, nicht Schulter). Die Randlinie ist das 0,1-%- bzw.
  99,9-%-Quantil von y. Erst jenseits davon beginnt die Strafe.

Eine Szene bekommt dann eine Zeile ``[x_min, x_max, wand_unten, rand_unten, rand_oben,
wand_oben]``; Szenen ohne bekannte Breite bekommen NaN und damit keine Strafe.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

import numpy as np
import torch

WALL_BIN_M = 0.25  # von Hand gesetzt wie im Weltbaukasten: Rasterbreite, mit der die Wand in x abgetastet wird
WALL_TOLERANCE = 1e-3  # von Hand gesetzt wie im Weltbaukasten: bis zu 0,1 % der Punkte hinter der Wand gelten als Rauschen
WALL_MIN_POINTS = 200  # von Hand gesetzt wie im Weltbaukasten: weniger Punkte in einem Raster sagen nichts über die Wand
EDGE_QUANTILE = 1e-3  # von Hand gesetzt: Randlinie = 0,1-%-Quantil des Wandabstands echter Punkte
WALL_COLUMNS = ("x_min", "x_max", "wall_low", "edge_low", "edge_high", "wall_high")
_WIDTH = re.compile(r"^bot-(\d{3})-")


def corridor_width_m(recording: str) -> float | None:
    """Gangbreite aus dem Aufnahmenamen (``bot-360-…`` → 3,6 m), sonst ``None``."""
    match = _WIDTH.match(str(recording))
    return None if match is None else int(match.group(1)) / 100.0


@dataclass(frozen=True)
class WallBand:
    """Gemessene Wandgeometrie einer Gangbreite (alles in Metern)."""

    width_m: float
    x_min: float
    x_max: float
    edge_low: float
    edge_high: float
    points: int
    recordings: tuple[str, ...]

    def row(self) -> list[float]:
        return [self.x_min, self.x_max, 0.0, self.edge_low, self.edge_high, self.width_m]

    def to_dict(self) -> dict:
        return asdict(self)


def scene_points(scene: dict) -> np.ndarray:
    """Alle gültigen echten Positionen einer Szene (Vergangenheit und Zukunft) als ``[N,2]``."""
    past = scene["past_traj_original_scale"][..., :2]
    anchor = past[:, -1:]
    future = scene["fut_traj_original_scale"][..., :2] + anchor
    # Zukunft nur mit beobachtetem Anker: sonst steht dort 0 und die Punkte lägen falsch.
    future_ok = scene["future_valid_mask"] & scene["past_valid_mask"][:, -1:]
    chunks = [past[scene["past_valid_mask"]], future[future_ok]]
    return torch.cat([chunk.reshape(-1, 2) for chunk in chunks]).double().numpy()


def wall_span(points: np.ndarray, width_m: float) -> tuple[float, float] | None:
    """Zusammenhängender x-Bereich um die Mitte, in dem (fast) kein Punkt hinter einer Wand liegt."""
    x, y = points[:, 0], points[:, 1]
    outside = (y < 0.0) | (y > width_m)
    start = np.floor(x.min() / WALL_BIN_M) * WALL_BIN_M
    index = ((x - start) // WALL_BIN_M).astype(int)
    count = np.bincount(index)
    bad = np.bincount(index, weights=outside, minlength=len(count))
    fine = (count >= WALL_MIN_POINTS) & (bad <= WALL_TOLERANCE * count)
    center = int((np.median(x) - start) // WALL_BIN_M)
    if not fine[center]:
        return None
    low = high = center
    while low > 0 and fine[low - 1]:
        low -= 1
    while high + 1 < len(fine) and fine[high + 1]:
        high += 1
    return float(start + low * WALL_BIN_M), float(start + (high + 1) * WALL_BIN_M)


def measure_wall_bands(scenes) -> dict[str, WallBand]:
    """Wandgeometrie je Gangbreite aus den (Trainings-)Szenen; Schlüssel wie ``"3.6"``."""
    groups: dict[float, list[np.ndarray]] = {}
    names: dict[float, set[str]] = {}
    for scene in scenes:
        width = corridor_width_m(scene.get("recording_name", ""))
        if width is None:
            continue
        groups.setdefault(width, []).append(scene_points(scene))
        names.setdefault(width, set()).add(str(scene["recording_name"]))
    bands = {}
    for width, chunks in sorted(groups.items()):
        points = np.concatenate(chunks)
        span = wall_span(points, width)
        if span is None:
            continue
        inside = points[(points[:, 0] >= span[0]) & (points[:, 0] <= span[1])]
        edge_low, edge_high = np.quantile(inside[:, 1], [EDGE_QUANTILE, 1.0 - EDGE_QUANTILE])
        if not 0.0 < edge_low < edge_high < width:
            raise ValueError(f"Randlinien {edge_low:.3f}/{edge_high:.3f} m passen nicht in den {width} m breiten Gang")
        bands[f"{width:.1f}"] = WallBand(width_m=width, x_min=span[0], x_max=span[1], edge_low=float(edge_low),
                                         edge_high=float(edge_high), points=int(len(inside)),
                                         recordings=tuple(sorted(names[width])))
    return bands


def wall_table(scenes, bands: dict[str, WallBand]) -> torch.Tensor:
    """Eine Zeile je Szene (Reihenfolge wie ``scenes``), NaN ohne bekannte Wand."""
    table = torch.full((len(scenes), len(WALL_COLUMNS)), float("nan"))
    for index, scene in enumerate(scenes):
        width = corridor_width_m(scene.get("recording_name", ""))
        band = None if width is None else bands.get(f"{width:.1f}")
        if band is not None:
            table[index] = torch.tensor(band.row())
    return table


class WallCollate:
    """Hängt an jeden Batch ``wall_box`` ``[B,6]`` an; Zeile über den Szenenindex des Datensatzes."""

    def __init__(self, collate, table: torch.Tensor):
        self.collate = collate
        self.table = table

    def __call__(self, items):
        batch = self.collate(items)
        index = batch["indexes"].reshape(-1).long()
        batch["wall_box"] = self.table[index].clone()
        return batch


def attach_walls(loader, bands: dict[str, WallBand]) -> int:
    """``wall_box`` an die Batches eines DataLoaders hängen; Rückgabe: Szenen mit Wand."""
    dataset = loader.dataset
    base = getattr(dataset, "dataset", dataset)  # Subset aus Probeläufen: Indizes zeigen in den Grunddatensatz
    table = wall_table(base.scenes, bands)
    loader.collate_fn = WallCollate(loader.collate_fn, table)
    return int(torch.isfinite(table[:, 0]).sum())


__all__ = ["WALL_COLUMNS", "WallBand", "WallCollate", "attach_walls", "corridor_width_m", "measure_wall_bands",
           "scene_points", "wall_table"]
