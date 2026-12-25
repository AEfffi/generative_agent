"""Echte Daten für die Ego-Policy: vorhandener Loader, Wandgeometrie, Skalen, Ego-Anker.

Keine zweite Rohdatenpipeline: Szenen, Masken und Splits kommen aus ``JuelichDataset``
(``moflow_official``), die Wandlage aus ``moflow_objectives.walls``. Das Bündeln der Szenen
(``collate``) folgt Zeile für Zeile ``simple_social_step.data.collate_scenes``; ein Test prüft, dass
beide dieselben Tensoren in derselben Reihenfolge liefern. Das Paket selbst braucht
``simple_social_step`` nicht (auf dem Cluster liegt davon eine ältere Fassung).

Koordinaten: Der Loader liefert absolute Weltkoordinaten in Metern ohne Drehung oder Verschiebung
(``rotate=False``, ``data_norm='original'``). Die Wände stehen in denselben Koordinaten: Der Gang
läuft entlang x, die Wandlinien liegen bei y = 0 und y = Gangbreite. ``geometry_report`` prüft das
an den echten Punkten.

Was woher kommt:

* Gangbreite: aus dem Aufnahmenamen (``bot-360-…`` = 3,60 m), also bekannte Geometrie.
* Wandbereich in x: aus den **Trainings**bahnen gemessen (``measure_wall_bands``) und eingefroren.
  Außerhalb davon ist der Gang offen; die Segmente sind deshalb endlich.
* Skalen für Position und Geschwindigkeit: Streuung im Trainingssplit (``measure_scales``).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from .data import Observation, Targets, from_scene_batch
from .geometry import Walls


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    """Datenrahmen wie ``simple_social_step.data.DataSettings`` (gleiche Felder und Standardwerte)."""
    directory: str = "data/interim/moflow_bi2009"
    subset: str = "bi2009"
    past_frames: int = 8
    future_frames: int = 12
    dt: float = 0.4

    @property
    def path(self) -> Path:
        path = Path(self.directory)
        return path if path.is_absolute() else ROOT / path


def build_split(settings: Settings, split: str):
    """Einen Split als ``JuelichDataset`` in Metern, ohne Drehung; Statistik nur beim Trainingssplit."""
    import moflow_objectives  # noqa: F401  (setzt den Suchpfad für moflow_official)
    from data.dataloader_juelich import JuelichDataset

    cfg = SimpleNamespace(past_frames=int(settings.past_frames), future_frames=int(settings.future_frames),
                          target_dt=float(settings.dt), data_norm="original", rotate=False, rotate_aug=False)
    return JuelichDataset(cfg, training=(split == "train"), data_dir=str(settings.path), subset=settings.subset,
                          split=split)


class _Scenes(Dataset):
    """Szenen mit Aufnahmename und Datensatzindex, wahlweise nur eine Auswahl."""

    def __init__(self, dataset, indices=None):
        self.dataset = dataset
        self.indices = list(range(len(dataset))) if indices is None else list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        index = self.indices[item]
        output = dict(self.dataset[index])
        output["recording_name"] = self.dataset.scenes[index]["recording_name"]
        output["dataset_index"] = index
        return output


def collate(items: list[dict]):
    """Szenen bündeln wie ``simple_social_step.data.collate_scenes``: absolute Meter, Masken unverändert."""
    from data.dataloader_juelich import seq_collate_juelich

    batch = seq_collate_juelich(items)
    context = batch["context_mask"]
    prediction = batch["prediction_mask"] & context
    past_position = batch["past_traj_original_scale"][..., :2].clone()
    past_valid = batch["past_valid_mask"] & context[..., None]
    past_position[~past_valid] = 0.0
    anchor = past_position[:, :, -1]
    future_position = anchor[:, :, None] + batch["fut_traj_original_scale"]
    future_valid = batch["future_valid_mask"] & prediction[..., None]
    future_position = torch.where(prediction[..., None, None], future_position, torch.zeros_like(future_position))
    if bool((context & ~past_valid[:, :, -1]).any()):
        raise ValueError("Jede Kontextperson braucht einen gültigen Ankerpunkt.")
    return SimpleNamespace(
        inputs=SimpleNamespace(past_position=past_position, past_valid=past_valid, agent_mask=context),
        targets=SimpleNamespace(future_position=future_position, future_valid=future_valid,
                                target_mask=batch["target_mask"] & context, prediction_mask=prediction),
        meta=SimpleNamespace(dataset_index=[int(item["dataset_index"]) for item in items],
                             recording_name=[str(item["recording_name"]) for item in items],
                             scene_id=[int(value) for value in batch["scene_id"].tolist()],
                             start_frame=[int(value) for value in batch["start_frame"].tolist()],
                             agent_ids=batch["agent_ids"]))


def make_loader(dataset, batch_size: int, shuffle: bool, seed: int = 0, indices=None) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return DataLoader(_Scenes(dataset, indices), batch_size=int(batch_size), shuffle=bool(shuffle), collate_fn=collate,
                      num_workers=0, generator=generator)


def subset_indices(length: int, limit: int | None, seed: int):
    """Feste Teilmenge ganzer Szenen für Probeläufe (wie in ``simple_social_step.data``)."""
    if limit is None or limit >= length:
        return None
    return sorted(int(index) for index in np.random.default_rng(seed).choice(length, size=limit, replace=False))


def file_sha256(path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class RealData:
    settings: object
    train: object
    val: object
    bands: dict  # Gangbreite ("3.0", "3.6") -> moflow_objectives.walls.WallBand, nur aus dem Training
    contact_m: float  # 1-%-Quantil des nächsten Nachbarn im Training (wie Messung A)
    position_scale_m: float
    velocity_scale_mps: float


def measure_scales(train, dt: float) -> tuple[float, float]:
    """Streuung der beobachteten Positionen und Schrittgeschwindigkeiten im Trainingssplit.

    Position: Wurzel aus dem Mittel der Varianzen von x und y. Geschwindigkeit: Wurzel aus dem
    mittleren Quadrat der Komponenten zwischen zwei aufeinanderfolgenden gültigen Punkten.
    """
    positions, velocities = [], []
    for scene in train.scenes:
        past = scene["past_traj_original_scale"][..., :2].double()
        valid = scene["past_valid_mask"].bool()
        positions.append(past[valid])
        both = valid[:, 1:] & valid[:, :-1]
        velocities.append(((past[:, 1:] - past[:, :-1]) / dt)[both])
    position = torch.cat(positions)
    velocity = torch.cat(velocities)
    return float(position.var(dim=0, unbiased=False).mean().sqrt()), float(velocity.square().mean().sqrt())


def load_real_data(directory: str = "data/interim/moflow_bi2009", subset: str = "bi2009") -> RealData:
    """Trainings- und Validierungssplit laden; Geometrie, Kontaktgrenze und Skalen nur aus dem Training."""
    from moflow_objectives.losses import anchor_nearest_neighbour
    from moflow_objectives.walls import measure_wall_bands

    settings = Settings(directory=directory, subset=subset)
    train = build_split(settings, "train")
    val = build_split(settings, "val")
    position, velocity = measure_scales(train, settings.dt)
    contact = float(torch.quantile(anchor_nearest_neighbour(train.scenes), 0.01))
    return RealData(settings, train, val, measure_wall_bands(train.scenes), contact, position, velocity)


def load_split(data: RealData, split: str):
    """Ein Split als Datensatz. Der Testsplit wird nur auf ausdrücklichen Wunsch geladen."""
    if split in ("train", "val"):
        return getattr(data, split)
    if split != "test":
        raise ValueError(f"Unbekannter Split: {split}")
    return build_split(data.settings, "test")


def _band(recording: str, bands: dict):
    from moflow_objectives.walls import corridor_width_m

    width = corridor_width_m(recording)
    return None if width is None else bands.get(f"{width:.1f}")


def walls_for(recordings: list[str], bands: dict, device=None, dtype=torch.float32) -> Walls:
    """Zwei endliche Wandsegmente je Szene in Weltkoordinaten; unbekannte Aufnahme = ungültige Wände.

    Wand 0: y = 0, Innennormale (0, +1). Wand 1: y = Gangbreite, Innennormale (0, −1).
    Beide reichen von ``x_min`` bis ``x_max`` des im Training gemessenen Wandbereichs.
    """
    segments = torch.zeros(len(recordings), 2, 2, 2, dtype=dtype)
    segments[:, :, 1, 0] = 1.0  # Platzhalter mit Länge 1 für ungültige Wände
    normals = torch.tensor([[0.0, 1.0], [0.0, -1.0]], dtype=dtype).repeat(len(recordings), 1, 1)
    valid = torch.zeros(len(recordings), 2, dtype=torch.bool)
    for index, recording in enumerate(recordings):
        band = _band(recording, bands)
        if band is None:
            continue
        segments[index, 0] = torch.tensor([[band.x_min, 0.0], [band.x_max, 0.0]], dtype=dtype)
        segments[index, 1] = torch.tensor([[band.x_min, band.width_m], [band.x_max, band.width_m]], dtype=dtype)
        valid[index] = True
    walls = Walls(segments, normals, valid)
    return walls if device is None else walls.to(device)


def wall_boxes(recordings: list[str], bands: dict) -> Tensor:
    """``[B,6]`` wie ``moflow_objectives.walls.WALL_COLUMNS`` für die Wandprüfung; NaN ohne bekannte Wand."""
    table = torch.full((len(recordings), 6), float("nan"))
    for index, recording in enumerate(recordings):
        band = _band(recording, bands)
        if band is not None:
            table[index] = torch.tensor(band.row())
    return table


def to_observation(batch, bands: dict, device=None) -> tuple[Observation, Targets]:
    """``SceneBatch`` des vorhandenen Loaders -> Beobachtung und Ziele mit Wänden der jeweiligen Aufnahme."""
    obs, targets = from_scene_batch(batch, walls_for(batch.meta.recording_name, bands))
    return (obs, targets) if device is None else (obs.to(device), targets.to(device))


def ego_anchor_view(obs: Observation, targets: Targets, offset: int) -> tuple[Observation, Targets]:
    """Ein-Schritt-Beispiel am Anker ``offset`` Schritte nach dem Szenenanker, nur aus echten Messungen.

    Beobachtung: die acht echten Rasterpunkte bis zum neuen Anker (Vergangenheit und, für
    ``offset > 0``, die inzwischen gemessenen Punkte). Ziel: der nächste echte Punkt. Die Kohorte bleibt
    die feste Startkohorte; wer am neuen Anker nicht gemessen ist, fällt für dieses Beispiel heraus.
    Aufgefüllte, ungültige Punkte tragen weder zur Historie noch zum Ziel bei. Bei ``offset = 0`` ist das
    genau die ursprüngliche Szene mit dem ersten Zukunftspunkt als Ziel.
    """
    frames = obs.history.shape[2]
    if not 0 <= offset < targets.position.shape[2]:
        raise ValueError("Anker außerhalb der gemessenen Zukunft")
    position = torch.cat((torch.where(obs.valid[..., None], obs.history, 0.0), targets.position), 2)
    valid = torch.cat((obs.valid, targets.valid), 2)
    window = slice(offset, offset + frames)
    agents = obs.agents & valid[:, :, offset + frames - 1]
    view = Observation(position[:, :, window], valid[:, :, window] & agents[..., None], agents, obs.walls)
    target = slice(offset + frames, offset + frames + 1)
    return view, Targets(position[:, :, target], valid[:, :, target] & agents[..., None], targets.strict & agents)


def geometry_report(data: RealData, split: str = "train") -> dict:
    """Wie viele echte Punkte liegen im Wandbereich hinter einer Wandlinie? Je Aufnahme.

    Stimmen Personen- und Wandkoordinaten überein, ist der Anteil praktisch null; eine verdrehte oder
    verschobene Geometrie fiele hier sofort auf.
    """
    from moflow_objectives.walls import scene_points

    rows: dict[str, dict] = {}
    for scene in load_split(data, split).scenes:
        recording = str(scene.get("recording_name", ""))
        band = _band(recording, data.bands)
        entry = rows.setdefault(recording, {"aufnahme": recording, "breite_m": None if band is None else band.width_m,
                                            "punkte_im_wandbereich": 0, "hinter_wand": 0, "y_min": float("inf"),
                                            "y_max": float("-inf"), "szenen": 0})
        entry["szenen"] += 1
        if band is None:
            continue
        points = scene_points(scene)
        inside = points[(points[:, 0] >= band.x_min) & (points[:, 0] <= band.x_max)]
        if len(inside):
            entry["punkte_im_wandbereich"] += int(len(inside))
            entry["hinter_wand"] += int(((inside[:, 1] < 0.0) | (inside[:, 1] > band.width_m)).sum())
            entry["y_min"] = min(entry["y_min"], float(inside[:, 1].min()))
            entry["y_max"] = max(entry["y_max"], float(inside[:, 1].max()))
    for entry in rows.values():
        entry["anteil_hinter_wand"] = entry["hinter_wand"] / max(entry["punkte_im_wandbereich"], 1)
    return {"split": split, "wandbereiche": {key: band.to_dict() for key, band in data.bands.items()},
            "aufnahmen": sorted(rows.values(), key=lambda entry: entry["aufnahme"])}


def plot_geometry(data: RealData, path, split: str = "val", count: int = 4) -> list[int]:
    """Echte Szenen mit Wandsegmenten zeichnen (Kontrolle von Raster, Einheiten und Wandlage)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dataset = load_split(data, split)
    indices = [int(round(value)) for value in torch.linspace(0, len(dataset) - 1, count + 2)[1:-1].tolist()]
    figure, axes = plt.subplots(len(indices), 1, figsize=(11, 2.9 * len(indices)), squeeze=False)
    for axis, batch in zip(axes[:, 0], make_loader(dataset, 1, False, indices=indices)):
        obs, targets = to_observation(batch, data.bands)
        for wall in range(2):
            if bool(obs.walls.valid[0, wall]):
                segment = obs.walls.segments[0, wall]
                axis.plot(segment[:, 0], segment[:, 1], color="black", linewidth=2.5)
                middle = segment.mean(0)
                axis.annotate("", xy=(middle + 0.35 * obs.walls.normals[0, wall]).tolist(), xytext=middle.tolist(),
                              arrowprops={"arrowstyle": "->", "color": "black"})
        for agent in torch.nonzero(obs.agents[0]).flatten().tolist():
            past = obs.history[0, agent][obs.valid[0, agent]]
            future = targets.position[0, agent][targets.valid[0, agent]]
            axis.plot(past[:, 0], past[:, 1], color="#7a7a7a", linewidth=1)
            axis.plot(future[:, 0], future[:, 1], color="#2a78d6", linewidth=1)
            axis.plot(past[-1, 0], past[-1, 1], "o", color="#eb6834", markersize=3)
        axis.set_aspect("equal")
        axis.set_title(f"{split}, Szene {batch.meta.dataset_index[0]}, {batch.meta.recording_name[0]}: "
                       f"{int(obs.agents.sum())} Personen; grau = beobachtet (3,2 s), blau = echte Zukunft, "
                       "schwarz = Wand mit Innennormale", fontsize=9)
        axis.set_xlabel("x [m]")
        axis.set_ylabel("y [m]")
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)
    return indices
