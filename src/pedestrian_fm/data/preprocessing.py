"""Feature-Erzeugung und Normalisierung (im MoFlow-Stil).

MoFlow uebergibt dem Netz pro Agent und pro Vergangenheits-Frame einen
Kontextvektor aus drei Teilen (gemaess der Kontextmatrix ``C`` im Paper):

    [ absolute Position, Position relativ zum letzten beobachteten Frame,
      Geschwindigkeit ]

also 6 Features pro beobachtetem Zeitschritt. Das Vorhersageziel ist die
*zukuenftige relative* Bewegung (Zukunftspositionen minus letzte beobachtete
Position), per Min-Max auf ``[-1, 1]`` normalisiert fuer stabileres Training.

Alle Funktionen arbeiten auf absoluten Positionen der Form ``[N, T, 2]``, die
bereits in Metern vorliegen (siehe :func:`to_metres`). Der Split-Punkt zwischen
Beobachtung und Zukunft ist ``obs_len`` (``T = obs_len + pred_len``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Index jedes Kanals im 6-dimensionalen Beobachtungs-Feature-Vektor.
FEATURE_NAMES = ("abs_x", "abs_y", "rel_x", "rel_y", "vel_x", "vel_y")
FEATURE_DIM = len(FEATURE_NAMES)


def to_metres(xy_cm: np.ndarray, scale: float = 0.01) -> np.ndarray:
    """Rohe Zentimeter-Koordinaten in Meter umrechnen (``scale = 0.01``)."""
    return xy_cm * scale


def rotate_xy(xy: np.ndarray, rotation_deg: float) -> np.ndarray:
    """Positionen um den Ursprung drehen (mathematisch positiv, in Grad).

    Noetig, weil nicht alle Juelich-Aufnahmen dieselbe Achsenlage haben: die
    2013er Korridore verlaufen entlang x, die 2009er entlang y. Gedreht wird
    bewusst statt gespiegelt -- eine Spiegelung wuerde die Haendigkeit
    umkehren und damit die Rechts-vor-Links-Asymmetrie im Ausweichverhalten
    verfaelschen.
    """
    if not rotation_deg:
        return np.asarray(xy, dtype=np.float64)
    angle = np.radians(float(rotation_deg))
    cos, sin = float(np.cos(angle)), float(np.sin(angle))
    xy = np.asarray(xy, dtype=np.float64)
    return np.stack(
        (
            xy[:, 0] * cos - xy[:, 1] * sin,
            xy[:, 0] * sin + xy[:, 1] * cos,
        ),
        axis=1,
    )


def split_obs_future(
    xy: np.ndarray, obs_len: int
) -> tuple[np.ndarray, np.ndarray]:
    """``[N, T, 2]``-Positionen in Beobachtungs- und Zukunftsteil aufteilen."""
    return xy[:, :obs_len], xy[:, obs_len:]


def velocity(xy: np.ndarray) -> np.ndarray:
    """Verschiebung pro Schritt einer ``[N, T, 2]``-Trajektorie (gleiche Form).

    Der erste Schritt wird mit dem zweiten aufgefuellt, damit das Array die Laenge
    ``T`` behaelt (uebliche Konvention; die erste Geschwindigkeit ist sonst
    undefiniert).
    """
    vel = np.empty_like(xy)
    vel[:, 1:] = xy[:, 1:] - xy[:, :-1]
    if xy.shape[1] > 1:
        vel[:, 0] = vel[:, 1]
    else:
        vel[:, 0] = 0.0
    return vel


def build_observation_features(xy: np.ndarray, obs_len: int) -> np.ndarray:
    """Die ``[N, obs_len, 6]``-Kontext-Features im MoFlow-Stil bauen.

    Die Kanaele sind ``[abs_x, abs_y, rel_x, rel_y, vel_x, vel_y]``, wobei
    "relativ" sich auf die letzte beobachtete Position bezieht und die
    Geschwindigkeit die Verschiebung pro Schritt ist.
    """
    obs = xy[:, :obs_len]  # [N, obs_len, 2]
    last = obs[:, obs_len - 1 : obs_len]  # [N, 1, 2] -> letzter beob. Frame
    rel = obs - last
    vel = velocity(obs)
    return np.concatenate([obs, rel, vel], axis=-1)


def future_relative(xy: np.ndarray, obs_len: int) -> np.ndarray:
    """Zukunftspositionen relativ zur letzten beobachteten Position.

    Form ``[N, pred_len, 2]``. Das ist die Groesse, die das Modell regressiert
    und die per Min-Max normalisiert wird.
    """
    obs, fut = split_obs_future(xy, obs_len)
    last = obs[:, obs_len - 1 : obs_len]  # [N, 1, 2]
    return fut - last


@dataclass
class NormStats:
    """Min-Max-Statistik pro Koordinate fuer das zukuenftige relative Ziel.

    ``transform`` bildet Werte in ``[-1, 1]`` ab; ``inverse`` bildet zurueck.
    Funktioniert sowohl mit NumPy-Arrays als auch mit Objekten, die dieselbe
    Arithmetik anbieten (z. B. torch-Tensoren), und arbeitet auf der letzten
    Achse (den x/y-Kanaelen).
    """

    min: np.ndarray  # Form [2]
    max: np.ndarray  # Form [2]

    @property
    def range(self) -> np.ndarray:
        rng = self.max - self.min
        # Division durch Null auf einer entarteten (konstanten) Koordinate meiden.
        return np.where(rng == 0, 1.0, rng)

    def transform(self, x):
        return 2.0 * (x - self.min) / self.range - 1.0

    def inverse(self, x):
        return (x + 1.0) * 0.5 * self.range + self.min

    def to_dict(self) -> dict:
        return {"min": self.min.tolist(), "max": self.max.tolist()}

    @classmethod
    def fit(cls, future_rel_list: list[np.ndarray]) -> "NormStats":
        """Min/Max pro Koordinate ueber eine Liste von ``[N, pred_len, 2]`` fitten.

        Wird ueblicherweise nur auf dem **Trainings**-Split aufgerufen; die
        resultierende Statistik wird dann mit Validierung und Test geteilt, um
        Leakage zu vermeiden.
        """
        if not future_rel_list:
            raise ValueError("Cannot fit NormStats on an empty list")
        stacked = np.concatenate(
            [fr.reshape(-1, 2) for fr in future_rel_list], axis=0
        )
        return cls(min=stacked.min(axis=0), max=stacked.max(axis=0))
