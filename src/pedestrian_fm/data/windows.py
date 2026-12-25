"""Extraktion von Multi-Agent-Szenen per Schiebefenster.

Ein *Szenen-Fenster* ist ein Ausschnitt fester Laenge aus einer Aufnahme. Im
neuen Context-/Target-Schema bleiben alle Personen am Vorhersageanker erhalten,
die mindestens einen kurzen zusammenhaengenden Beobachtungs-Suffix besitzen;
nur Targets brauchen die vollstaendige Vergangenheit und Zukunft. Der
historische ``SceneWindow``-Iterator bleibt rueckwaertskompatibel und liefert
weiterhin nur Agenten mit vollstaendiger Beobachtung *und* Zukunft.

Die Frames werden auf einem heruntergetakteten Gitter abgetastet, gesteuert
ueber ``frame_skip`` (die rohen Juelich-Daten sind 25 fps; ``frame_skip=10``
ergibt 2,5 fps, die ETH/UCY-Konvention, die MoFlow verwendet).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np

from .parser import Recording


@dataclass(frozen=True)
class SceneWindow:
    """Eine Multi-Agent-Szene ueber ``obs_len + pred_len`` Zeitschritte.

    Attribute
    ---------
    recording:
        Name der Quell-Aufnahme.
    start_frame:
        Roher Frame-Index des ersten (aeltesten) beobachteten Zeitschritts.
    frame_skip:
        Schrittweite in rohen Frames zwischen aufeinanderfolgenden Zeitschritten.
    obs_len / pred_len:
        Anzahl der beobachteten und der zukuenftigen Zeitschritte.
    agent_ids:
        Agenten-IDs, die im ganzen Fenster vorhanden sind, Form ``[N]``.
    xy:
        Absolute Positionen in Roheinheiten (cm), Form ``[N, T, 2]`` mit
        ``T = obs_len + pred_len``, geordnet aeltester-Frame-zuerst.
    """

    recording: str
    start_frame: int
    frame_skip: int
    obs_len: int
    pred_len: int
    agent_ids: np.ndarray
    xy: np.ndarray

    @property
    def num_agents(self) -> int:
        return int(self.agent_ids.shape[0])


@dataclass(frozen=True)
class ContextTargetWindow:
    """Eine Szene mit getrennten Kontext- und Vorhersageagenten.

    Alle ``agent_ids`` sind am letzten Beobachtungsframe (Anchor) sichtbar und
    besitzen mindestens einen zusammenhaengenden Past-Suffix. Fehlende
    Prefixpunkte in ``obs_xy`` sind ``NaN`` und werden durch
    ``past_valid_mask`` markiert. ``prediction_mask`` markiert die Agenten, fuer
    die am Anchor kausal eine Vorhersage gestartet wird (zunaechst alle
    Kontextagenten). ``future_valid_mask`` markiert jeden tatsaechlich
    beobachteten Zukunftspunkt; ``fut_xy`` behaelt deshalb auch Teilzukuenfte.
    ``target_mask`` ist davon getrennt und bezeichnet nur die strikte Kohorte
    mit vollstaendiger Vergangenheit und Zukunft fuer die Standardmetrik. Die
    Agenten sind immer stabil nach ``agent_id`` sortiert.
    """

    recording: str
    start_frame: int
    frame_skip: int
    obs_len: int
    pred_len: int
    agent_ids: np.ndarray
    obs_xy: np.ndarray
    past_valid_mask: np.ndarray
    fut_xy: np.ndarray
    future_valid_mask: np.ndarray
    prediction_mask: np.ndarray
    target_mask: np.ndarray

    @property
    def context_mask(self) -> np.ndarray:
        """Gueltige Kontextplaetze; ungepaddete Fenster sind voll belegt."""
        return np.ones(self.agent_ids.shape, dtype=bool)

    @property
    def num_context_agents(self) -> int:
        return int(self.agent_ids.shape[0])

    @property
    def num_target_agents(self) -> int:
        return int(self.target_mask.sum())

    @property
    def num_prediction_agents(self) -> int:
        return int(self.prediction_mask.sum())

    @property
    def anchor_frame(self) -> int:
        """Roher Frame-Index des kausalen Vorhersageankers ``t0``."""
        return int(self.start_frame + (self.obs_len - 1) * self.frame_skip)


def iter_scene_windows(
    recording: Recording,
    obs_len: int,
    pred_len: int,
    frame_skip: int = 1,
    stride: int = 1,
    min_agents: int = 1,
) -> Iterator[SceneWindow]:
    """:class:`SceneWindow`-Objekte per Schiebefenster ueber ``recording`` liefern.

    Parameter
    ---------
    obs_len, pred_len:
        Laenge des Beobachtungs- und Vorhersage-Horizonts (in heruntergetakteten
        Schritten).
    frame_skip:
        Schrittweite in rohen Frames zwischen aufeinanderfolgenden Zeitschritten
        (zeitliches Downsampling).
    stride:
        Abstand zwischen aufeinanderfolgenden Fensterstarts, gemessen in
        heruntergetakteten Schritten. ``stride=1`` liefert maximal ueberlappende
        Fenster.
    min_agents:
        Fenster mit weniger als so vielen vollstaendig vorhandenen Agenten werden
        uebersprungen.
    """
    if obs_len < 1 or pred_len < 1:
        raise ValueError("obs_len and pred_len must be >= 1")
    if frame_skip < 1 or stride < 1:
        raise ValueError("frame_skip and stride must be >= 1")

    total_len = obs_len + pred_len
    span = (total_len - 1) * frame_skip  # rohe Frames, die ein Fenster abdeckt
    step = stride * frame_skip

    tracks = list(recording.tracks.values())

    last_start = recording.frame_max - span
    for start in range(recording.frame_min, last_start + 1, step):
        wanted = start + frame_skip * np.arange(total_len, dtype=np.int64)

        ids: list[int] = []
        positions: list[np.ndarray] = []
        for track in tracks:
            # Schnelle Ablehnung: Spur kann den Frame-Bereich nicht abdecken.
            if track.start_frame > start or track.end_frame < wanted[-1]:
                continue
            xy = track.sample_frames(wanted)
            if xy is None:
                continue
            ids.append(track.agent_id)
            positions.append(xy)

        if len(ids) < min_agents:
            continue

        yield SceneWindow(
            recording=recording.name,
            start_frame=int(start),
            frame_skip=frame_skip,
            obs_len=obs_len,
            pred_len=pred_len,
            agent_ids=np.asarray(ids, dtype=np.int64),
            xy=np.stack(positions, axis=0),  # [N, T, 2]
        )


def iter_context_target_windows(
    recording: Recording,
    obs_len: int,
    pred_len: int,
    frame_skip: int = 1,
    stride: int = 1,
    min_targets: int = 1,
    min_future_points: int = 0,
    min_context_points: int = 1,
) -> Iterator[ContextTargetWindow]:
    """Fenster mit allen am Anker ausreichend beobachteten Kontextagenten liefern.

    Ein Agent wird Kontext, wenn er am Anchor sichtbar ist und mindestens
    ``min_context_points`` zusammenhaengende Beobachtungen bis zum Anchor
    besitzt. Er wird zusaetzlich Target, wenn der komplette Beobachtungs- und
    Zukunftshorizont vorhanden ist. Damit gehen weder spaet eintretende noch
    vor Ende der Zukunft austretende Personen als sozialer Kontext verloren.
    ``min_targets`` filtert nach der strikten Vollhorizont-Kohorte.
    ``min_future_points`` filtert unabhaengig davon nach der Gesamtzahl
    tatsaechlich beobachteter Zukunftspunkte. Fuer zensierte Supervision ist
    daher ``min_targets=0, min_future_points=1`` sinnvoll.
    """
    if obs_len < 1 or pred_len < 1:
        raise ValueError("obs_len and pred_len must be >= 1")
    if frame_skip < 1 or stride < 1:
        raise ValueError("frame_skip and stride must be >= 1")
    if min_targets < 0:
        raise ValueError("min_targets must be >= 0")
    if min_future_points < 0:
        raise ValueError("min_future_points must be >= 0")
    if min_context_points < 1 or min_context_points > obs_len:
        raise ValueError(
            "min_context_points must be between 1 and obs_len"
        )

    step = stride * frame_skip
    # Supervision wird auf demselben kausalen Anchor-Raster wie die
    # All-Anchor-Sicht erzeugt. Fehlender Past-Prefix und eine abgeschnittene
    # Zukunft werden ueber ihre Zeitmasken beschrieben, nicht durch ein
    # recording-weites Full-Span-Cropping. Nur der letzte 0-Future-Anker ist
    # hier unnoetig; bei min_future_points=1 wuerde er ohnehin herausfallen.
    last_anchor = recording.frame_max - frame_skip

    # Recording.agent_ids ist sortiert. Die explizite Reihenfolge macht das
    # Ergebnis unabhaengig von der Einfuegereihenfolge des Track-Dicts.
    tracks = [recording.tracks[aid] for aid in recording.agent_ids]
    for anchor in range(recording.frame_min, last_anchor + 1, step):
        start = anchor - (obs_len - 1) * frame_skip
        window = _context_target_window_at_start(
            recording=recording,
            tracks=tracks,
            start=int(start),
            obs_len=obs_len,
            pred_len=pred_len,
            frame_skip=frame_skip,
            min_context_points=min_context_points,
        )
        # Supervised Fenster benoetigen mindestens einen Kontextagenten. Der
        # separate All-Anchor-Iterator darf dagegen auch leere Anker abbilden.
        if window.num_context_agents == 0:
            continue
        if window.num_target_agents < min_targets:
            continue
        if int(window.future_valid_mask.sum()) < min_future_points:
            continue
        yield window


def iter_all_anchor_windows(
    recording: Recording,
    obs_len: int,
    pred_len: int,
    frame_skip: int = 1,
    stride: int = 1,
    min_context_points: int = 1,
) -> Iterator[ContextTargetWindow]:
    """Kausale Anker der Aufnahme fuer Analyse/Inference liefern.

    Anders als :func:`iter_context_target_windows` schneidet diese API weder
    die ersten Anker wegen fehlender Vergangenheit noch die letzten Anker
    wegen fehlender Zukunft ab. Sie laeuft vom ersten bis zum letzten
    Rasterzeitpunkt der Aufnahme; ``stride=1`` liefert jeden davon, ein
    groesserer Stride immer noch garantiert den ersten und letzten. Agenten
    werden ausschliesslich aufgenommen, wenn sie am jeweiligen Anker sichtbar
    sind; zukuenftige Eintritte sind damit kausal ausgeschlossen und
    erscheinen erst an ihrem eigenen Anker.

    Tail-Anker duerfen null beobachtete Zukunftspunkte und null strikte Targets
    besitzen. Auch ein zwischenzeitlich leerer Rasterzeitpunkt wird als leeres
    Fenster ausgegeben. Diese vollstaendige Presence-/Coverage-Sicht ist nicht
    fuer den supervised Pickle- oder Loss-Pfad gedacht.
    """
    if obs_len < 1 or pred_len < 1:
        raise ValueError("obs_len and pred_len must be >= 1")
    if frame_skip < 1 or stride < 1:
        raise ValueError("frame_skip and stride must be >= 1")
    if min_context_points < 1 or min_context_points > obs_len:
        raise ValueError(
            "min_context_points must be between 1 and obs_len"
        )
    if not recording.tracks:
        return

    tracks = [recording.tracks[aid] for aid in recording.agent_ids]
    step = stride * frame_skip
    anchors = list(
        range(recording.frame_min, recording.frame_max + 1, step)
    )
    # Der letzte echte Rasterzeitpunkt bleibt auch bei einem nicht exakt
    # teilbaren Stride sichtbar; der abschliessende Abstand darf kuerzer sein.
    if anchors[-1] != recording.frame_max:
        anchors.append(recording.frame_max)
    for anchor in anchors:
        start = anchor - (obs_len - 1) * frame_skip
        yield _context_target_window_at_start(
            recording=recording,
            tracks=tracks,
            start=int(start),
            obs_len=obs_len,
            pred_len=pred_len,
            frame_skip=frame_skip,
            min_context_points=min_context_points,
        )


def _context_target_window_at_start(
    recording: Recording,
    tracks: list,
    start: int,
    obs_len: int,
    pred_len: int,
    frame_skip: int,
    min_context_points: int,
) -> ContextTargetWindow:
    """Ein maskiertes Fenster bauen; Filterung bleibt Sache der Iteratoren."""
    total_len = obs_len + pred_len
    obs_frames = start + frame_skip * np.arange(obs_len, dtype=np.int64)
    fut_frames = start + frame_skip * np.arange(
        obs_len, total_len, dtype=np.int64
    )

    ids: list[int] = []
    observations: list[np.ndarray] = []
    past_masks: list[np.ndarray] = []
    futures: list[np.ndarray] = []
    future_masks: list[np.ndarray] = []
    target_mask: list[bool] = []
    for track in tracks:
        if (
            track.start_frame > obs_frames[-1]
            or track.end_frame < obs_frames[-1]
        ):
            continue

        frame_indices = np.searchsorted(track.frames, obs_frames)
        in_bounds = frame_indices < len(track.frames)
        safe_indices = np.clip(frame_indices, 0, len(track.frames) - 1)
        present = in_bounds & (track.frames[safe_indices] == obs_frames)
        if not present[-1]:
            continue
        suffix_start = obs_len - 1
        while suffix_start > 0 and present[suffix_start - 1]:
            suffix_start -= 1
        if obs_len - suffix_start < min_context_points:
            continue

        past_valid = np.zeros(obs_len, dtype=bool)
        past_valid[suffix_start:] = True
        coordinate_dtype = np.result_type(track.xy.dtype, np.float32)
        obs_xy = np.full((obs_len, 2), np.nan, dtype=coordinate_dtype)
        obs_xy[past_valid] = track.xy[safe_indices[past_valid]]

        future_indices = np.searchsorted(track.frames, fut_frames)
        future_in_bounds = future_indices < len(track.frames)
        safe_future_indices = np.clip(
            future_indices, 0, len(track.frames) - 1
        )
        future_valid = future_in_bounds & (
            track.frames[safe_future_indices] == fut_frames
        )
        fut_xy = np.full(
            (pred_len, 2), np.nan, dtype=coordinate_dtype
        )
        fut_xy[future_valid] = track.xy[safe_future_indices[future_valid]]

        ids.append(track.agent_id)
        observations.append(obs_xy)
        past_masks.append(past_valid)
        futures.append(fut_xy)
        future_masks.append(future_valid)
        target_mask.append(bool(past_valid.all() and future_valid.all()))

    num_agents = len(ids)
    if num_agents:
        obs_array = np.stack(observations, axis=0)
        past_array = np.stack(past_masks, axis=0)
        future_array = np.stack(futures, axis=0)
        future_mask_array = np.stack(future_masks, axis=0)
    else:
        obs_array = np.empty((0, obs_len, 2), dtype=np.float32)
        past_array = np.empty((0, obs_len), dtype=bool)
        future_array = np.empty((0, pred_len, 2), dtype=np.float32)
        future_mask_array = np.empty((0, pred_len), dtype=bool)

    return ContextTargetWindow(
        recording=recording.name,
        start_frame=int(start),
        frame_skip=frame_skip,
        obs_len=obs_len,
        pred_len=pred_len,
        agent_ids=np.asarray(ids, dtype=np.int64),
        obs_xy=obs_array,
        past_valid_mask=past_array,
        fut_xy=future_array,
        future_valid_mask=future_mask_array,
        prediction_mask=np.ones(num_agents, dtype=bool),
        target_mask=np.asarray(target_mask, dtype=bool),
    )


def collect_scene_windows(
    recordings: dict[str, Recording],
    obs_len: int,
    pred_len: int,
    frame_skip: int = 1,
    stride: int = 1,
    min_agents: int = 1,
) -> list[SceneWindow]:
    """Alle Fenster aus mehreren Aufnahmen sofort in eine Liste sammeln."""
    windows: list[SceneWindow] = []
    for rec in recordings.values():
        windows.extend(
            iter_scene_windows(
                rec,
                obs_len=obs_len,
                pred_len=pred_len,
                frame_skip=frame_skip,
                stride=stride,
                min_agents=min_agents,
            )
        )
    return windows
