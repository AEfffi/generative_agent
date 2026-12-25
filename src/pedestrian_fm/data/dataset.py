"""PyTorch-Dataset fuer Multi-Agent-Fussgaengerszenen.

Jedes Element ist ein :class:`~pedestrian_fm.data.windows.SceneWindow`, in
Tensoren umgewandelt: MoFlow-Beobachtungs-Features, absolute/relative Zukunft
und das per Min-Max normalisierte Ziel. Da Szenen eine **variable** Anzahl von
Agenten enthalten, erfolgt das Batching mit
:func:`pedestrian_fm.data.collate.collate_scenes`, das paddet und eine
Agenten-Maske zurueckgibt.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from . import preprocessing as pp
from .parser import parse_file
from .windows import SceneWindow, collect_scene_windows


class PedestrianSceneDataset(Dataset):
    """Multi-Agent-Szenen fuer die bedingte Trajektorienvorhersage.

    Parameter
    ---------
    windows:
        Vorab extrahierte Szenen-Fenster (siehe :func:`build_datasets`).
    obs_len, pred_len:
        Horizontlaengen; muessen zu denen passen, mit denen ``windows`` gebaut
        wurde.
    stats:
        Gefittete :class:`~pedestrian_fm.data.preprocessing.NormStats` zum
        Normalisieren des zukuenftigen relativen Ziels. ``None`` deaktiviert die
        Normalisierung (``target`` entspricht dann ``future_rel``).
    scale:
        Faktor auf die rohen Positionen (``0.01`` fuer cm -> m).
    dt:
        Sekunden zwischen aufeinanderfolgenden (heruntergetakteten) Zeitschritten;
        wird zur Bequemlichkeit an jedem Sample gespeichert (z. B. um
        Verschiebungen in m/s umzurechnen).
    dtype:
        Float-Datentyp der erzeugten Tensoren.
    """

    def __init__(
        self,
        windows: list[SceneWindow],
        obs_len: int,
        pred_len: int,
        stats: pp.NormStats | None = None,
        scale: float = 0.01,
        dt: float = 1.0,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.windows = windows
        self.obs_len = obs_len
        self.pred_len = pred_len
        self.stats = stats
        self.scale = scale
        self.dt = dt
        self.dtype = dtype

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict:
        win = self.windows[index]
        xy = pp.to_metres(win.xy, self.scale)  # [N, T, 2] Meter

        obs_feat = pp.build_observation_features(xy, self.obs_len)  # [N,obs,6]
        obs_xy, fut_xy = pp.split_obs_future(xy, self.obs_len)
        fut_rel = pp.future_relative(xy, self.obs_len)  # [N, pred, 2]
        target = self.stats.transform(fut_rel) if self.stats else fut_rel

        to = lambda a: torch.as_tensor(a, dtype=self.dtype)  # noqa: E731
        return {
            "obs_feat": to(obs_feat),  # [N, obs_len, 6]
            "obs_xy": to(obs_xy),  # [N, obs_len, 2] absolut (m)
            "fut_xy": to(fut_xy),  # [N, pred_len, 2] absolut (m)
            "fut_rel": to(fut_rel),  # [N, pred_len, 2] relativ zur letzten Beob.
            "target": to(target),  # [N, pred_len, 2] normalisiertes Ziel
            "num_agents": win.num_agents,
            "agent_ids": torch.as_tensor(win.agent_ids, dtype=torch.long),
            "recording": win.recording,
            "start_frame": win.start_frame,
            "dt": self.dt,
        }


# --------------------------------------------------------------------------- #
# Datasets aus Rohdateien mit einem Train/Val/Test-Split bauen.
# --------------------------------------------------------------------------- #


def _resolve_splits(
    files: list[Path],
    splits: dict[str, list[str]] | None,
    ratios: tuple[float, float, float],
    seed: int,
) -> dict[str, list[Path]]:
    """Rohdateien den Splits train/val/test zuordnen.

    Falls ``splits`` split-name -> Liste von Aufnahme-Stems zuordnet, werden diese
    woertlich uebernommen. Andernfalls werden die Dateien deterministisch gemischt
    und nach ``ratios`` (train, val, test) aufgeteilt.
    """
    by_stem = {p.stem: p for p in files}

    if splits:
        resolved: dict[str, list[Path]] = {}
        for name, stems in splits.items():
            missing = [s for s in stems if s not in by_stem]
            if missing:
                raise KeyError(f"Unknown recordings for split {name!r}: {missing}")
            resolved[name] = [by_stem[s] for s in stems]
        return resolved

    order = list(files)
    rng = np.random.default_rng(seed)
    rng.shuffle(order)
    n = len(order)
    n_train = int(round(ratios[0] * n))
    n_val = int(round(ratios[1] * n))
    return {
        "train": order[:n_train],
        "val": order[n_train : n_train + n_val],
        "test": order[n_train + n_val :],
    }


def build_datasets(
    raw_dir: str | Path,
    obs_len: int = 8,
    pred_len: int = 12,
    frame_skip: int = 10,
    stride: int = 1,
    min_agents: int = 1,
    scale: float = 0.01,
    fps_raw: float = 25.0,
    pattern: str = "*.txt",
    splits: dict[str, list[str]] | None = None,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 0,
    stats: pp.NormStats | None = None,
    dtype: torch.dtype = torch.float32,
) -> dict[str, PedestrianSceneDataset]:
    """``raw_dir`` parsen und train/val/test-:class:`PedestrianSceneDataset` bauen.

    Die Normalisierungs-Statistik wird auf dem **Train**-Split gefittet (sofern
    ``stats`` nicht uebergeben wird) und ueber alle Splits geteilt. Gibt ein Dict
    mit dem Split-Namen als Schluessel zurueck; leere Splits werden weggelassen.
    """
    raw_dir = Path(raw_dir)
    files = sorted(raw_dir.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matching {pattern!r} in {raw_dir}")

    split_files = _resolve_splits(files, splits, ratios, seed)

    win_kwargs = dict(
        obs_len=obs_len,
        pred_len=pred_len,
        frame_skip=frame_skip,
        stride=stride,
        min_agents=min_agents,
    )
    split_windows = {
        name: collect_scene_windows(
            {p.stem: parse_file(p) for p in paths}, **win_kwargs
        )
        for name, paths in split_files.items()
        if paths
    }

    if stats is None and split_windows.get("train"):
        fut_rel = [
            pp.future_relative(pp.to_metres(w.xy, scale), obs_len)
            for w in split_windows["train"]
        ]
        stats = pp.NormStats.fit(fut_rel)

    dt = frame_skip / fps_raw
    return {
        name: PedestrianSceneDataset(
            windows=wins,
            obs_len=obs_len,
            pred_len=pred_len,
            stats=stats,
            scale=scale,
            dt=dt,
            dtype=dtype,
        )
        for name, wins in split_windows.items()
    }
