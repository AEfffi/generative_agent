"""Vereinheitlichung der Rohdatensaetze auf ein gemeinsames Zeitraster und Format.

Die Juelich-Aufnahmen sind untereinander nicht einheitlich:

* ``bidirectional``:  25 fps, Positionen in Zentimetern
* ``unidirectional``: 16 fps, Positionen in Metern

MoFlow erwartet dagegen ueberall dasselbe: Meter und einen festen Zeitschritt
von 0,4 s (ETH/UCY-Konvention). 25 fps lassen sich mit ``frame_skip=10`` exakt
heruntertakten, bei 16 fps waere der Faktor 6,4 -- nicht ganzzahlig. Deshalb
wird hier jede Trajektorie per linearer Interpolation auf das gemeinsame
Zeitraster abgetastet; das funktioniert fuer beide Bildraten (und jede
kuenftige) gleich. Luecken innerhalb einer Spur werden dabei linear
ueberbrueckt (die Juelich-Spuren sind praktisch lueckenlos).

Die vereinheitlichten Spuren sind gewoehnliche :class:`AgentTrack`- und
:class:`Recording`-Objekte, nur mit anderem Massstab: ``frames`` traegt danach
lueckenlose Rasterschritte (Schritt ``s`` = Zeitpunkt ``s * dt``) und ``xy``
Meter. Dadurch funktioniert die vorhandene Fensterung aus
:mod:`pedestrian_fm.data.windows` unveraendert (``frame_skip=1``).

Zwei Ausgabeformate, beide kompatibel zur Juelich-Pipeline in
``moflow_official/``:

* SocialGAN-Textdateien: eine Datei pro Aufnahme, eine Zeile pro Messung
  (``schritt <TAB> agent_id <TAB> x <TAB> y``), nach Schritt sortiert.
* Ein Pickle pro Split mit den Schluesseln ``traj``, ``frame_list``,
  ``num_peds_in_seq`` und ``seq_start_end`` -- direkt ladbar von
  ``moflow_official``s ``JuelichDataset`` mit ``type='original'``.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Iterable

import numpy as np

from .parser import AgentTrack, Recording, parse_file, read_header_framerate, read_header_scale
from .preprocessing import rotate_xy, to_metres
from .windows import iter_context_target_windows


def resample_track(
    track: AgentTrack,
    fps_raw: float,
    scale: float,
    dt: float = 0.4,
    min_steps: int = 1,
    rotation_deg: float = 0.0,
) -> AgentTrack | None:
    """``track`` in Meter umrechnen und auf das ``dt``-Raster interpolieren.

    Das Raster liegt bei den Zeitpunkten ``0, dt, 2*dt, ...`` der Aufnahme;
    uebernommen werden nur Rasterpunkte, die innerhalb der beobachteten
    Zeitspanne der Spur liegen (keine Extrapolation). Ein Rohtrack mit nur
    einem Punkt bleibt daher genau dann erhalten, wenn sein Zeitpunkt exakt
    auf dem Modellraster liegt. Gibt ``None`` zurueck, wenn dabei weniger als
    ``min_steps`` Schritte uebrig bleiben. Im Ergebnis sind ``frames``
    Rasterschritte und ``xy`` Meter.
    """
    if fps_raw <= 0 or scale <= 0 or dt <= 0:
        raise ValueError("fps_raw, scale und dt muessen > 0 sein")
    if min_steps < 1:
        raise ValueError("min_steps muss >= 1 sein")
    if len(track) < 1:
        return None

    t = track.frames.astype(np.float64) / fps_raw
    xy = rotate_xy(to_metres(track.xy, scale), rotation_deg)

    # Erster/letzter Rasterpunkt innerhalb der Spur; das Epsilon faengt
    # Gleitkomma-Faelle wie t[0]/dt = 2.0000000001 ab.
    first = int(np.ceil(t[0] / dt - 1e-9))
    last = int(np.floor(t[-1] / dt + 1e-9))
    if last - first + 1 < min_steps:
        return None

    steps = np.arange(first, last + 1, dtype=np.int64)
    grid = steps.astype(np.float64) * dt
    return AgentTrack(
        agent_id=track.agent_id,
        frames=steps,
        xy=np.stack(
            [np.interp(grid, t, xy[:, 0]), np.interp(grid, t, xy[:, 1])],
            axis=1,
        ),
    )


def unify_recording(
    recording: Recording,
    fps_raw: float,
    scale: float,
    dt: float = 0.4,
    min_steps: int = 1,
    rotation_deg: float = 0.0,
) -> Recording:
    """Alle Spuren einer Aufnahme vereinheitlichen (zu kurze fallen weg).

    Das Ergebnis ist ein :class:`Recording` auf dem Rasterschritt-Zeitmass,
    direkt geeignet fuer ``iter_scene_windows(..., frame_skip=1)``.
    """
    tracks: dict[int, AgentTrack] = {}
    for track in recording:
        resampled = resample_track(
            track,
            fps_raw=fps_raw,
            scale=scale,
            dt=dt,
            min_steps=min_steps,
            rotation_deg=rotation_deg,
        )
        if resampled is not None:
            tracks[resampled.agent_id] = resampled
    return Recording(
        name=recording.name,
        tracks=tracks,
        frame_min=min((t.start_frame for t in tracks.values()), default=0),
        frame_max=max((t.end_frame for t in tracks.values()), default=0),
    )


def unify_dataset_splits(
    profile,
    splits: dict[str, list[str]],
    data_root: str | Path,
    dt: float = 0.4,
    min_steps: int = 1,
    allow_inferred_metadata: bool = False,
) -> dict[str, dict[str, Recording]]:
    """Alle Aufnahmen eines Datensatzprofils vereinheitlichen und aufteilen.

    ``profile`` ist ein ``DatasetProfile`` (directory, fps_raw, scale, label),
    ``splits`` die Zuordnung ``split -> [aufnahme, ...]`` (siehe
    ``DATASET_SPLITS`` im Paket). Druckt pro Aufnahme eine kurze Bilanz und
    meldet Aufnahmen ohne Split-Zuordnung sowie gelistete ohne Rohdatei.
    Aufnahmespezifische Bildraten ueberschreiben die Profil-Standardrate,
    ein Dateiheader hat Vorrang. Abgeleitete Raten verlangen ein explizites
    ``allow_inferred_metadata=True``; belegte Teilmengen bleiben nutzbar.
    """
    split_of = {name: split for split, names in splits.items() for name in names}
    raw_dir = Path(data_root) / profile.directory
    files = sorted(raw_dir.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No files matching '*.txt' in {raw_dir}")
    inferred = {
        name for name in set(getattr(profile, "inferred_fps_recordings", ())) & split_of.keys()
        if (raw_dir / f"{name}.txt").exists()
        and read_header_framerate(raw_dir / f"{name}.txt") is None
    }
    if inferred and not allow_inferred_metadata:
        raise ValueError(
            "Nicht verifizierte Rohbildraten fuer " + ", ".join(sorted(inferred))
            + ". Nur mit allow_inferred_metadata=True bzw. --allow-inferred-metadata "
            "explizit vorlaeufig vorbereiten, oder ausschliesslich belegte Aufnahmen verwenden."
        )
    per_split: dict[str, dict[str, Recording]] = {split: {} for split in splits}

    print(
        f"{profile.label} (Standard {profile.fps_raw:g} fps, "
        f"scale {profile.scale:g}):"
    )
    for path in files:
        name = path.stem
        split = split_of.pop(name, None)
        if split is None:
            print(f"  {name}: kein Split zugeordnet -> uebersprungen")
            continue
        recording = parse_file(path)
        fps_raw = read_header_framerate(
            raw_dir / f"{name}.txt",
            fallback=(getattr(profile, "fps_by_recording", None) or {}).get(name, profile.fps_raw),
        )
        scale = read_header_scale(
            path, fallback=(getattr(profile, "scale_by_recording", None) or {}).get(name, profile.scale)
        )
        unified = unify_recording(
            recording, fps_raw=fps_raw, scale=scale,
            dt=dt, min_steps=min_steps,
            rotation_deg=getattr(profile, "rotation_deg", 0.0),
        )
        per_split[split][name] = unified
        steps = sum(len(track) for track in unified)
        print(
            f"  {name}: {unified.num_agents}/{recording.num_agents} Personen, "
            f"{steps} Schritte, {fps_raw:g} fps, scale={scale:g} -> {split}"
        )
    for name in split_of:
        print(f"  {name}: in den Splits gelistet, aber keine Rohdatei gefunden")
    return per_split


def write_socialgan_txt(tracks: Iterable[AgentTrack], path: str | Path) -> int:
    """``tracks`` als SocialGAN-Textdatei schreiben; gibt die Zeilenzahl zurueck.

    Format pro Zeile: ``schritt <TAB> agent_id <TAB> x <TAB> y``, sortiert nach
    Schritt, dann Agent -- dasselbe Layout wie die ETH/UCY-Rohdateien
    (SocialGAN-Format). Ein :class:`Recording` kann direkt uebergeben werden.
    """
    rows: list[tuple[int, int, float, float]] = []
    for track in tracks:
        for step, (x, y) in zip(track.frames, track.xy):
            rows.append((int(step), track.agent_id, float(x), float(y)))
    rows.sort()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for step, agent_id, x, y in rows:
            f.write(f"{step}\t{agent_id}\t{x:.6f}\t{y:.6f}\n")
    return len(rows)


def build_socialgan_pickle(
    recordings: dict[str, Recording],
    obs_len: int = 8,
    pred_len: int = 12,
    stride: int = 1,
    min_agents: int = 0,
    min_future_points: int = 1,
) -> dict:
    """Szenen in das rueckwaertskompatible ``JuelichDataset``-Layout packen.

    ``min_agents`` ist ein historischer Parametername und bezeichnet im neuen
    Schema die Mindestzahl vollstaendiger **strikter Targets**, nicht die Zahl
    aller Kontextagenten. Der aktive Default ``0`` behaelt auch Szenen ohne
    Vollhorizont-Target. ``min_future_points=1`` stellt separat sicher, dass
    jede serialisierte supervised Szene wenigstens einen tatsaechlich
    beobachteten Zukunftspunkt fuer einen maskierten Loss besitzt.

    Schema v2 enthaelt pro Szene:

    * ``obs_traj`` ``[A_context, obs_len, 2]``
    * ``past_valid_mask`` ``[A_context, obs_len]`` fuer spaete Eintritte
    * ``fut_traj`` ``[A_context, pred_len, 2]``; ``NaN`` nur an nicht
      beobachteten Zukunftspunkten
    * ``future_valid_mask`` ``[A_context, pred_len]`` fuer Teilzukuenfte
    * ``context_mask`` / ``prediction_mask`` / ``target_mask`` ``[A_context]``
      (Kontext am Anchor, kausale Vorhersage, strikte Auswertungskohorte)
    * sortierte ``agent_ids`` sowie stabile ``scene_id`` und ``start_frame``.

    Die historischen Top-Level-Felder ``traj``, ``frame_list``,
    ``num_peds_in_seq`` und ``seq_start_end`` enthalten weiterhin nur
    vollstaendige Target-Trajektorien. Alte Loader koennen dasselbe Pickle
    daher ohne Aenderung lesen.
    """
    seq_list: list[np.ndarray] = []
    frame_list: list[int] = []
    num_peds: list[int] = []
    scenes: list[dict] = []
    for name in sorted(recordings):
        for window in iter_context_target_windows(
            recordings[name],
            obs_len=obs_len,
            pred_len=pred_len,
            frame_skip=1,
            stride=stride,
            min_targets=min_agents,
            min_future_points=min_future_points,
        ):
            target_idx = window.target_mask
            seq_list.append(
                np.concatenate(
                    [window.obs_xy[target_idx], window.fut_xy[target_idx]],
                    axis=1,
                )
            )
            frame_list.append(window.start_frame)
            num_peds.append(window.num_target_agents)
            scenes.append(
                {
                    "scene_id": np.int64(len(scenes)),
                    "recording_name": window.recording,
                    "start_frame": np.int64(window.start_frame),
                    "obs_traj": np.asarray(window.obs_xy, dtype=np.float32),
                    "past_valid_mask": np.asarray(
                        window.past_valid_mask, dtype=bool
                    ),
                    "fut_traj": np.asarray(window.fut_xy, dtype=np.float32),
                    "future_valid_mask": np.asarray(
                        window.future_valid_mask, dtype=bool
                    ),
                    "context_mask": window.context_mask,
                    "prediction_mask": np.asarray(
                        window.prediction_mask, dtype=bool
                    ),
                    "target_mask": np.asarray(window.target_mask, dtype=bool),
                    "agent_ids": np.asarray(window.agent_ids, dtype=np.int64),
                }
            )

    if not seq_list:
        raise ValueError(
            "Keine einzige supervised Szene gefunden -- gibt es am Anchor "
            "Kontext und die angeforderte Zahl beobachteter Zukunftspunkte "
            f"fuer obs_len+pred_len={obs_len + pred_len}, "
            f"min_targets={min_agents}, "
            f"min_future_points={min_future_points}?"
        )

    cum = [0] + np.cumsum(num_peds).tolist()
    return {
        "schema_version": 2,
        "obs_len": int(obs_len),
        "pred_len": int(pred_len),
        "scenes": scenes,
        "traj": np.concatenate(seq_list, axis=0),
        "frame_list": np.asarray(frame_list, dtype=np.int32),
        "num_peds_in_seq": num_peds,
        "seq_start_end": list(zip(cum[:-1], cum[1:])),
    }


def subsample_scenes(
    data: dict,
    max_scenes: int | None = None,
    max_agents: int | None = None,
) -> dict:
    """Szenen eines Pickles gleichmaessig ausduennen (fuer schnelle Testlaeufe).

    Waehlt deterministisch gleichmaessig verteilte Szenen aus, bis hoechstens
    ``max_scenes`` Szenen bzw. ``max_agents`` echte Kontext-/Prediction-Slots
    uebrig sind. Im Schema v2 ist das die fuer Speicher und Attention relevante
    Groesse; ``num_peds_in_seq`` zaehlt dagegen nur strikte Legacy-Targets und
    wuerde das Budget unterschaetzen. Mindestens eine Szene bleibt immer
    erhalten, auch wenn sie allein ueber ``max_agents`` liegt. Ohne Obergrenzen
    wird ``data`` unveraendert zurueckgegeben.
    """
    num_peds = np.asarray(data["num_peds_in_seq"], dtype=np.int64)
    if "scenes" in data:
        agent_costs = np.asarray(
            [len(scene["agent_ids"]) for scene in data["scenes"]],
            dtype=np.int64,
        )
        if len(agent_costs) != len(num_peds):
            raise ValueError(
                "scenes and num_peds_in_seq must have the same length"
            )
    else:
        agent_costs = num_peds
    idx = np.arange(len(num_peds))

    def _evenly(count: int) -> np.ndarray:
        return np.unique(np.linspace(0, len(num_peds) - 1, count).round().astype(int))

    if max_scenes is not None and len(idx) > max_scenes:
        idx = _evenly(max_scenes)

    if max_agents is not None and agent_costs[idx].sum() > max_agents:
        # Proportional schaetzen und dann verkleinern, bis das Budget passt.
        count = max(1, int(len(idx) * max_agents / agent_costs[idx].sum()))
        while count > 1 and agent_costs[_evenly(count)].sum() > max_agents:
            count -= max(1, count // 20)
        idx = _evenly(count)

    if len(idx) == len(num_peds):
        return data

    kept_peds = [int(n) for n in num_peds[idx]]
    cum = [0] + np.cumsum(kept_peds).tolist()
    rebuilt = {
        "traj": np.concatenate(
            [data["traj"][s:e] for s, e in (data["seq_start_end"][i] for i in idx)],
            axis=0,
        ),
        "frame_list": np.asarray(data["frame_list"])[idx],
        "num_peds_in_seq": kept_peds,
        "seq_start_end": list(zip(cum[:-1], cum[1:])),
    }
    if "scenes" in data:
        rebuilt["scenes"] = [data["scenes"][int(i)] for i in idx]

    # Schema-Marker und sonstige Metadaten erhalten, waehrend die
    # szenenabhaengigen Felder oben konsistent neu aufgebaut werden.
    scene_keys = {
        "traj",
        "frame_list",
        "num_peds_in_seq",
        "seq_start_end",
        "scenes",
    }
    return {
        **{key: value for key, value in data.items() if key not in scene_keys},
        **rebuilt,
    }


def save_socialgan_pickle(data: dict, path: str | Path) -> None:
    """Das Ergebnis von :func:`build_socialgan_pickle` auf die Platte schreiben."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(data, f)
