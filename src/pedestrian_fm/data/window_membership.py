"""Rollen aller Personen relativ zu einem Vorhersagefenster bestimmen.

Der aktive Trainingspfad in :mod:`pedestrian_fm.data.windows` behaelt bereits
alle am Anker sichtbaren Kontext-/Prediction-Agenten. Die strikte
Vollhorizont-Kohorte ist nur eine Rolle fuer Standardmetriken. Fuer eine
vollstaendige Korridoranalyse muessen darueber hinaus auch Personen
klassifiziert werden, die vor dem Anker austreten oder erst danach eintreten;
hierfuer dient dieses Modul zusammen mit ``iter_all_anchor_windows``.

Dieses Modul trennt deshalb vier Fragen:

* Ist die Person irgendwann im betrachteten Zeitfenster sichtbar?
* Ist sie am letzten Beobachtungszeitpunkt sichtbar?
* Sind alle Beobachtungspunkte vorhanden?
* Sind alle Zukunftspunkte vorhanden?

Die resultierende Rolle steuert nur Darstellung und Coverage. Sie ist kein
zusatzliches Modellfeature und darf insbesondere spaetere Eintritte nicht an
einem frueheren Vorhersageanker sichtbar machen.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from .parser import AgentTrack, Recording


class WindowRole(str, Enum):
    """Rolle einer Person relativ zu einem festen Vorhersageanker."""

    TARGET = "full_target"
    CONTEXT_ONLY = "context_only"
    PRESENCE_ONLY = "presence_only"
    WINDOW_ONLY = "window_only"
    OUTSIDE_WINDOW = "outside_window"


@dataclass(frozen=True)
class AgentWindowMembership:
    """Vollstaendig nachvollziehbare Fensterzuordnung einer Person."""

    agent_id: int
    role: WindowRole
    reason: str
    start_step: int
    end_step: int
    visible_at_anchor: bool
    observation_complete: bool
    future_complete: bool
    intersects_window: bool


def _contains_all(track: AgentTrack, steps: np.ndarray) -> bool:
    """Ob ``track`` jeden Schritt aus ``steps`` exakt enthaelt."""
    return track.sample_frames(steps) is not None


def classify_track_at_anchor(
    track: AgentTrack,
    anchor_step: int,
    obs_len: int = 8,
    pred_len: int = 12,
) -> AgentWindowMembership:
    """Eine einzelne Spur relativ zum letzten Beobachtungsschritt klassifizieren.

    ``anchor_step`` ist der letzte der ``obs_len`` Beobachtungspunkte. Die
    Zukunft beginnt einen Schritt spaeter und enthaelt ``pred_len`` Punkte.
    """
    if obs_len < 1 or pred_len < 1:
        raise ValueError("obs_len und pred_len muessen >= 1 sein")

    obs_steps = np.arange(
        anchor_step - obs_len + 1,
        anchor_step + 1,
        dtype=np.int64,
    )
    future_steps = np.arange(
        anchor_step + 1,
        anchor_step + pred_len + 1,
        dtype=np.int64,
    )
    window_start = int(obs_steps[0])
    window_end = int(future_steps[-1])

    intersects = (
        track.end_frame >= window_start and track.start_frame <= window_end
    )
    visible_at_anchor = _contains_all(
        track, np.asarray([anchor_step], dtype=np.int64)
    )
    observation_complete = _contains_all(track, obs_steps)
    future_complete = _contains_all(track, future_steps)

    if observation_complete and future_complete:
        role = WindowRole.TARGET
        reason = "full_window"
    elif observation_complete:
        role = WindowRole.CONTEXT_ONLY
        reason = (
            "early_exit"
            if track.end_frame < window_end
            else "future_gap"
        )
    elif visible_at_anchor:
        role = WindowRole.PRESENCE_ONLY
        reason = (
            "late_entry"
            if track.start_frame > window_start
            else "history_gap"
        )
    elif intersects:
        role = WindowRole.WINDOW_ONLY
        if track.end_frame < anchor_step:
            reason = "exited_before_anchor"
        elif track.start_frame > anchor_step:
            reason = "enters_after_anchor"
        else:
            reason = "gap_at_anchor"
    else:
        role = WindowRole.OUTSIDE_WINDOW
        reason = "outside_window"

    return AgentWindowMembership(
        agent_id=track.agent_id,
        role=role,
        reason=reason,
        start_step=track.start_frame,
        end_step=track.end_frame,
        visible_at_anchor=visible_at_anchor,
        observation_complete=observation_complete,
        future_complete=future_complete,
        intersects_window=intersects,
    )


def classify_recording_at_anchor(
    recording: Recording,
    anchor_step: int,
    obs_len: int = 8,
    pred_len: int = 12,
) -> dict[int, AgentWindowMembership]:
    """Alle Personen einer Aufnahme relativ zu demselben Anker klassifizieren."""
    return {
        track.agent_id: classify_track_at_anchor(
            track,
            anchor_step=anchor_step,
            obs_len=obs_len,
            pred_len=pred_len,
        )
        for track in recording
    }
