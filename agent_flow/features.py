"""MoFlow-Eingabe aus den Fenstern der Policy: dieselben sechs Merkmale je Punkt wie der MoFlow-Loader.

Je Person und Rasterpunkt (``moflow_official/data/dataloader_juelich.py``, ``_prepare_scene``):

* absolute Position (2), in Metern, ohne Drehung (``rotate=False`` wie bei allen Läufen hier),
* Position relativ zum eigenen jetzigen Punkt, dem Anker (2),
* Geschwindigkeit (2) wie ``_velocity``: v[0] = 0, sonst Schritt durch dt; null, wenn einer der beiden Punkte fehlt.

Ungültige Punkte sind null. Normiert wird wie bei MoFlow mit Min-Max auf [−1, 1] und den Werten
``past_traj_min/max`` aus train (``_fit_channel_stats``, dieselbe Funktion, die der Loader nutzt). Danach bekommt
jeder fehlende Punkt einer Person der Kohorte den Wert −2 und jeder Füllplatz 0, wie in ``SocialTransformer``.

Am Szenenanker sind die Merkmale damit bitgleich zu ``past_traj`` des Loaders mit ``data_norm='min_max'``
(Test ``test_features_match_the_moflow_loader``). An späteren Ankern und im geschlossenen Kreis entstehen sie auf
dieselbe Weise aus dem jeweiligen Fenster.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import Tensor

MISSING_VALUE = -2.0  # wie SocialTransformer.missing_value: außerhalb von [−1, 1], ohne Parameter
CHANNELS = 6


@dataclass(frozen=True)
class FeatureStats:
    """Min-Max-Werte der sechs Merkmale, nur aus train."""
    minimum: tuple[float, ...]
    maximum: tuple[float, ...]

    def __post_init__(self):
        if len(self.minimum) != CHANNELS or len(self.maximum) != CHANNELS:
            raise ValueError("Je sechs Werte für Minimum und Maximum")

    def to_dict(self) -> dict:
        return asdict(self)


def fit_stats(train_dataset) -> FeatureStats:
    """``past_traj_min/max`` wie der MoFlow-Loader: ``_fit_channel_stats`` über die gültigen Punkte aus train."""
    import moflow_objectives  # noqa: F401  (setzt den Suchpfad für moflow_official)
    from data.dataloader_juelich import _fit_channel_stats

    minimum, maximum, _, _ = _fit_channel_stats(train_dataset.scenes)
    return FeatureStats(tuple(float(value) for value in minimum), tuple(float(value) for value in maximum))


def raw_features(history: Tensor, valid: Tensor, dt: float) -> Tensor:
    """``[B,A,P,6]`` in Metern und m/s wie ``past_traj_original_scale``; ungültige Punkte null.

    ``valid`` muss die Kohorte schon enthalten. Der Anker (letzter Punkt) ist für jede Person der Kohorte gültig.
    """
    zero = torch.zeros_like(history)
    position = torch.where(valid[..., None], history, zero)
    relative = torch.where(valid[..., None], position - position[:, :, -1:], zero)
    velocity = torch.zeros_like(relative)
    velocity[:, :, 1:] = (relative[:, :, 1:] - relative[:, :, :-1]) / float(dt)
    pair = torch.zeros_like(valid)
    pair[:, :, 1:] = valid[:, :, :-1] & valid[:, :, 1:]
    velocity = velocity.masked_fill(~pair[..., None], 0)
    features = torch.cat((position, relative, velocity), -1)
    return features.masked_fill(~valid[..., None], 0)


def normalize(raw: Tensor, valid: Tensor, agents: Tensor, minimum: Tensor, maximum: Tensor) -> Tensor:
    """Min-Max auf [−1, 1] wie ``_normalize_scenes``, dann −2 für fehlende Punkte der Kohorte, 0 für Füllplätze."""
    import moflow_objectives  # noqa: F401
    from utils.normalization import normalize_min_max

    seen = valid & agents[..., None]
    scaled = normalize_min_max(raw, minimum, maximum, -1, 1).masked_fill(~seen[..., None], 0)
    missing = agents[..., None] & ~seen
    return scaled.masked_fill(missing[..., None], MISSING_VALUE)


def anchor_state(history: Tensor, valid: Tensor, agents: Tensor, dt: float) -> tuple[Tensor, Tensor, Tensor]:
    """Merkmale ``[B,A,P,6]`` (Meter), jetziger Punkt ``[B,A,2]`` und letzte Geschwindigkeit ``[B,A,2]`` (m/s).

    Die letzte Geschwindigkeit ist der Geschwindigkeitskanal am Anker, also null, wenn der vorletzte Punkt fehlt.
    Mit ihr rechnen die konstante Geschwindigkeit (Δp = v·Δt + r) und die Paargrößen.
    """
    seen = valid & agents[..., None]
    raw = raw_features(history, seen, dt)
    position = torch.where(agents[..., None], history[:, :, -1], torch.zeros_like(history[:, :, -1]))
    return raw, position, raw[:, :, -1, 4:6]
