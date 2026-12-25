"""Einlesen der rohen Juelich-Fussgaenger-Trajektoriendateien.

Die Rohdateien (z. B. ``bi_corr_400_b_01.txt``) enthalten eine Messung pro
Zeile, durch Leerzeichen getrennt. Einige haben einen ``#``-Kommentarheader::

    <agent_id> <frame> <x> <y> <z>

* ``agent_id`` -- ganzzahlige ID des Fussgaengers (gruppiert, 1..N pro Datei)
* ``frame``    -- ganzzahliger Frame-Index; die Bildrate ist aufnahmespezifisch
* ``x`` / ``y`` -- Position in der Ebene in der jeweiligen Rohdatei-Einheit
* ``z``        -- Koerperhoehe, fuer 2D ignoriert

Die Koordinaten bleiben hier in ihrer Roheinheit. Bidirektionale Dateien
liegen im aktuellen Bestand in Zentimetern, unidirektionale in Metern;
Einheitenumrechnung und Normalisierung passieren spaeter.
Crossing A-C sind headerlose Zentimeterdateien. D-G dokumentieren Meter
im Header und fuehren nach den ersten fuenf Spalten noch Rotation, Marker-ID
und Tracking-Flag; hier werden die ersten vier Spalten verwendet.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np

# Spaltenaufteilung der rohen txt-Dateien.
_COL_ID, _COL_FRAME, _COL_X, _COL_Y = 0, 1, 2, 3
_FRAMERATE_RE = re.compile(
    r"framerate\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*fps",
    flags=re.IGNORECASE,
)
_POSITION_UNIT_RE = re.compile(r"<([xy])>\s*\[\s*(?:in\s+)?(mm|cm|m)\s*\]", re.IGNORECASE)


@dataclass(frozen=True)
class AgentTrack:
    """Die Trajektorie eines einzelnen Fussgaengers innerhalb einer Aufnahme.

    Attribute
    ---------
    agent_id:
        Ganzzahlige ID des Fussgaengers innerhalb der Aufnahme.
    frames:
        Sortiertes 1-D-Array der Frame-Indizes, Form ``[T]``.
    xy:
        Positionen in Roheinheiten, Form ``[T, 2]``, passend zu ``frames``.
    """

    agent_id: int
    frames: np.ndarray
    xy: np.ndarray

    @property
    def start_frame(self) -> int:
        return int(self.frames[0])

    @property
    def end_frame(self) -> int:
        return int(self.frames[-1])

    def __len__(self) -> int:  # Anzahl der Zeitschritte
        return int(self.frames.shape[0])

    def sample_frames(self, wanted: np.ndarray) -> np.ndarray | None:
        """Positionen an den ``wanted``-Frames zurueckgeben, sonst ``None``.

        Gibt ``None`` zurueck, sobald einer der gewuenschten Frames fehlt.
        Robust gegen Luecken und Downsampling: nutzt ``searchsorted`` und
        funktioniert daher auch, wenn die Spur nicht perfekt lueckenlos ist.
        """
        idx = np.searchsorted(self.frames, wanted)
        # Vor dem Gleichheitsvergleich Indizes gegen Ueberlauf absichern.
        idx = np.clip(idx, 0, self.frames.shape[0] - 1)
        if not np.array_equal(self.frames[idx], wanted):
            return None
        return self.xy[idx]


@dataclass(frozen=True)
class Recording:
    """Alle Trajektorien, die aus einer einzelnen Rohdatei geparst wurden."""

    name: str
    tracks: dict[int, AgentTrack]
    frame_min: int
    frame_max: int

    @property
    def agent_ids(self) -> list[int]:
        return sorted(self.tracks)

    @property
    def num_agents(self) -> int:
        return len(self.tracks)

    def __iter__(self):
        for aid in self.agent_ids:
            yield self.tracks[aid]


def read_header_framerate(
    path: str | Path, fallback: float | None = None
) -> float | None:
    """Bildrate aus einem ``# framerate: ... fps``-Header lesen.

    Einige Juelich-Dateien weichen von der Datensatz-Standardrate ab, etwa
    ``uni_corr_500_02`` mit 25 statt 16 fps. Dateien ohne solchen Header
    liefern ``fallback``; die Trajektorientabelle selbst wird nicht gelesen.
    """
    with open(path, encoding="utf-8", errors="replace") as file:
        for _ in range(64):
            line = file.readline()
            if not line or not line.lstrip().startswith("#"):
                break
            match = _FRAMERATE_RE.search(line)
            if match:
                fps = float(match.group(1))
                if fps <= 0:
                    raise ValueError(f"Ungueltige Bildrate in {path}: {fps}")
                return fps
    return fallback


def read_header_scale(path: str | Path, fallback: float | None = None) -> float | None:
    """Positionsfaktor nach Metern aus ``<x> [in m] <y> [in m]`` lesen.

    Crossing D-G dokumentieren Meter direkt im TXT-Header, waehrend die
    alten A-C-Dateien headerlose Zentimeterwerte enthalten. Unterschiedliche
    x/y-Einheiten werden als Fehler gemeldet, statt still skaliert zu werden.
    """
    units = {}
    with open(path, encoding="utf-8", errors="replace") as file:
        for _ in range(64):
            line = file.readline()
            if not line or not line.lstrip().startswith("#"):
                break
            units.update((axis.lower(), unit.lower()) for axis, unit in _POSITION_UNIT_RE.findall(line))
    if "x" not in units or "y" not in units:
        return fallback
    if units["x"] != units["y"]:
        raise ValueError(f"Unterschiedliche x/y-Positionseinheiten in {path}: {units}")
    return {"m": 1.0, "cm": 0.01, "mm": 0.001}[units["x"]]


def parse_file(path: str | Path) -> Recording:
    """Eine rohe Trajektorien-``.txt`` in ein :class:`Recording` parsen.

    Parameter
    ---------
    path:
        Pfad zu einer durch Leerzeichen getrennten ``id frame x y z``-Datei.
    """
    path = Path(path)
    raw = _read_columns(path)

    ids = raw[:, _COL_ID].astype(np.int64)
    frames = raw[:, _COL_FRAME].astype(np.int64)
    xy = raw[:, [_COL_X, _COL_Y]].astype(np.float64)

    tracks: dict[int, AgentTrack] = {}
    # Zeilen nach Agenten-ID gruppieren. np.unique liefert die IDs sortiert;
    # pro ID werden mit einer Booleschen Maske die passenden Zeilen ausgewaehlt.
    for aid in np.unique(ids):
        mask = ids == aid
        a_frames = frames[mask]
        a_xy = xy[mask]
        order = np.argsort(a_frames, kind="stable")
        tracks[int(aid)] = AgentTrack(
            agent_id=int(aid),
            frames=a_frames[order],
            xy=a_xy[order],
        )

    return Recording(
        name=path.stem,
        tracks=tracks,
        frame_min=int(frames.min()),
        frame_max=int(frames.max()),
    )


def parse_dir(
    directory: str | Path, pattern: str = "*.txt"
) -> dict[str, Recording]:
    """Jede zum ``pattern`` passende Datei in ``directory`` parsen.

    Gibt eine nach Namen sortierte Zuordnung ``aufnahme_name -> Recording``
    zurueck.
    """
    directory = Path(directory)
    files = sorted(directory.glob(pattern))
    if not files:
        raise FileNotFoundError(
            f"No files matching {pattern!r} in {directory}"
        )
    return {p.stem: parse_file(p) for p in files}


def _read_columns(path: Path) -> np.ndarray:
    """Die Zahlentabelle aus ``path`` als ``[zeilen, 4]``-Float-Array lesen.

    Nutzt pandas, wenn verfuegbar (schneller C-Parser); faellt sonst auf
    ``numpy.loadtxt`` zurueck. Es werden nur die ersten vier Spalten
    (id, frame, x, y) behalten.
    """
    try:
        import pandas as pd

        df = pd.read_csv(
            path,
            sep=r"\s+",
            header=None,
            usecols=[_COL_ID, _COL_FRAME, _COL_X, _COL_Y],
            comment="#",
            dtype=np.float64,
        )
        return df.to_numpy()
    except ImportError:
        data = np.loadtxt(path, comments="#", dtype=np.float64)
        return data[:, [_COL_ID, _COL_FRAME, _COL_X, _COL_Y]]
