#!/usr/bin/env python
"""Eine vollstaendige Korridoraufnahme als GIF in Weltkoordinaten rendern.

Die Darstellung trennt bewusst drei Ebenen:

* Weltansicht: alle Personen, die am aktuellen Zeitpunkt wirklich vorhanden
  sind, werden in Metern gezeigt.
* Modellraster: optional werden die Spuren auf dasselbe 0,4-s-Raster wie
  MoFlow gebracht.
* Fensterrolle: Farbe zeigt, ob eine Person am festen Vorhersageanker ein
  vollstaendiges Target, nur Kontext oder nur zeitweise sichtbar ist.

Fruehe Austritte und spaete Eintritte verschwinden damit nicht kommentarlos.
Eine CSV neben dem GIF dokumentiert fuer jede Person den Ausschlussgrund.

Beispiele
---------
    python scripts/animate_scene.py --dataset bidirectional
    python scripts/animate_scene.py --dataset unidirectional \
        --recording uni_corr_500_05 --start-seconds 12 \
        --duration-seconds 12 --time-base model
    python scripts/animate_scene.py --recording bi_corr_400_b_10 \
        --anchor-seconds 20 --view-mode geometry --show-ids
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pedestrian_fm.data import (  # noqa: E402
    DATASET_PROFILES,
    VISUALIZATION,
    WindowRole,
    classify_recording_at_anchor,
    parse_dir,
    to_metres,
)
from pedestrian_fm.data.parser import Recording  # noqa: E402
from pedestrian_fm.data.unify import unify_recording  # noqa: E402
from dataset_catalog import (  # noqa: E402
    add_dataset_arguments,
    resolve_recording_framerate,
    resolve_recording_scale,
    print_datasets,
    resolve_dataset,
)


ROLE_COLOURS: dict[WindowRole, np.ndarray] = {
    WindowRole.TARGET: np.array([0.16, 0.62, 0.35]),
    WindowRole.CONTEXT_ONLY: np.array([0.94, 0.52, 0.12]),
    WindowRole.PRESENCE_ONLY: np.array([0.48, 0.35, 0.75]),
    WindowRole.WINDOW_ONLY: np.array([0.42, 0.46, 0.52]),
    WindowRole.OUTSIDE_WINDOW: np.array([0.72, 0.74, 0.77]),
}
ROLE_LABELS = {
    WindowRole.TARGET: "Target: Beobachtung + Zukunft vollstaendig",
    WindowRole.CONTEXT_ONLY: "Kontext: Beobachtung voll, Zukunft unvollstaendig",
    WindowRole.PRESENCE_ONLY: "Praesenz: am Anker da, Historie unvollstaendig",
    WindowRole.WINDOW_ONLY: "Nur zeitweise im 7,6-s-Fenster",
    WindowRole.OUTSIDE_WINDOW: "Ausserhalb des Ankerfensters",
}
RIGHT = np.array([0.72, 0.12, 0.15])
LEFT = np.array([0.10, 0.33, 0.72])


def load_config(path: Path) -> dict:
    with open(path) as file:
        return yaml.safe_load(file)["data"]


def frame_counts(rec: Recording) -> tuple[np.ndarray, int]:
    """Anzahl gleichzeitig vorhandener Personen und belebtesten Frame liefern."""
    all_frames = np.concatenate([track.frames for track in rec])
    counts = np.bincount(all_frames - rec.frame_min)
    return counts, int(rec.frame_min + counts.argmax())


def pick_recording(recordings: dict[str, Recording]) -> tuple[str, int]:
    """Aufnahme und Frame mit der groessten momentanen Belegung liefern."""
    best_name, best_frame, best_count = "", 0, -1
    for name, rec in recordings.items():
        counts, peak = frame_counts(rec)
        if counts.max() > best_count:
            best_name, best_frame, best_count = name, peak, int(counts.max())
    return best_name, best_frame


def agent_edge_colours(rec: Recording) -> dict[int, np.ndarray]:
    """Randfarbe jedes Kopfes aus seiner Netto-Laufrichtung ableiten."""
    colours = {}
    for track in rec:
        net_dx = track.xy[-1, 0] - track.xy[0, 0]
        colours[track.agent_id] = RIGHT if net_dx >= 0 else LEFT
    return colours


def frame_snapshot(
    rec: Recording, frame: int, scale: float
) -> tuple[np.ndarray, np.ndarray]:
    """IDs und Positionen aller exakt bei ``frame`` vorhandenen Personen."""
    ids: list[int] = []
    xy: list[np.ndarray] = []
    wanted = np.asarray([frame], dtype=np.int64)
    for track in rec:
        pos = track.sample_frames(wanted)
        if pos is not None:
            ids.append(track.agent_id)
            xy.append(pos[0])
    if not ids:
        return np.empty(0, dtype=np.int64), np.empty((0, 2), dtype=float)
    return np.asarray(ids, dtype=np.int64), to_metres(np.asarray(xy), scale)


def _relative_seconds(
    step: int, rec: Recording, fps_raw: float, step_seconds: float
) -> float:
    """Absoluten Modell-/Rohschritt in Sekunden seit Aufnahmebeginn umrechnen."""
    absolute = step * step_seconds
    recording_start = rec.frame_min / fps_raw
    return absolute - recording_start


def _model_step(
    relative_seconds: float,
    rec: Recording,
    fps_raw: float,
    target_dt: float,
) -> int:
    absolute = rec.frame_min / fps_raw + relative_seconds
    return int(np.rint(absolute / target_dt))


def _render_schedule(
    *,
    time_base: str,
    raw_rec: Recording,
    model_rec: Recording,
    fps_raw: float,
    raw_scale: float,
    target_dt: float,
    start_seconds: float,
    duration_seconds: float,
    step: int,
) -> tuple[Recording, float, float, list[int]]:
    """Ansichtsaufnahme, Skalierung, Schrittzeit und Renderindizes liefern."""
    if time_base == "raw":
        start = raw_rec.frame_min + round(start_seconds * fps_raw)
        end = min(
            raw_rec.frame_max,
            start + round(duration_seconds * fps_raw),
        )
        frames = list(range(start, end + 1, step))
        return raw_rec, 1.0 / fps_raw, raw_scale, frames

    start_absolute = raw_rec.frame_min / fps_raw + start_seconds
    end_absolute = start_absolute + duration_seconds
    first = max(
        model_rec.frame_min,
        int(np.ceil(start_absolute / target_dt - 1e-9)),
    )
    last = min(
        model_rec.frame_max,
        int(np.floor(end_absolute / target_dt + 1e-9)),
    )
    frames = list(range(first, last + 1, step))
    return model_rec, target_dt, 1.0, frames


def _write_membership_csv(
    path: Path,
    memberships,
    *,
    raw_rec: Recording,
    fps_raw: float,
    target_dt: float,
) -> None:
    """Alle Personen des Ankerfensters und ihren Ausschlussgrund speichern."""
    path.parent.mkdir(parents=True, exist_ok=True)
    recording_start = raw_rec.frame_min / fps_raw
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "agent_id",
                "role",
                "reason",
                "start_seconds",
                "end_seconds",
                "visible_at_anchor",
                "observation_complete",
                "future_complete",
            ]
        )
        for membership in memberships.values():
            if not membership.intersects_window:
                continue
            writer.writerow(
                [
                    membership.agent_id,
                    membership.role.value,
                    membership.reason,
                    f"{membership.start_step * target_dt - recording_start:.3f}",
                    f"{membership.end_step * target_dt - recording_start:.3f}",
                    int(membership.visible_at_anchor),
                    int(membership.observation_complete),
                    int(membership.future_complete),
                ]
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs/data.yaml"))
    add_dataset_arguments(parser)
    parser.add_argument(
        "--recording",
        default=VISUALIZATION.recording,
        help="Aufnahme-Stem",
    )
    parser.add_argument(
        "--start-seconds",
        type=float,
        default=VISUALIZATION.start_seconds,
        help="Startzeit in Sekunden seit Beginn der Aufnahme",
    )
    parser.add_argument(
        "--duration-seconds",
        type=float,
        default=VISUALIZATION.duration_seconds,
        help="Laenge des sichtbaren Ausschnitts in Sekunden",
    )
    parser.add_argument(
        "--anchor-seconds",
        type=float,
        default=None,
        help=(
            "letzter Beobachtungszeitpunkt; Standard ist Start + "
            "(obs_len-1)*target_dt"
        ),
    )
    parser.add_argument(
        "--target-dt",
        type=float,
        default=0.4,
        help="Zeitraster des Modells in Sekunden",
    )
    parser.add_argument(
        "--time-base",
        choices=("model", "raw"),
        default="model",
        help="0,4-s-Modellraster oder native Rohframes darstellen",
    )
    parser.add_argument(
        "--view-mode",
        choices=("recording", "geometry"),
        default="recording",
        help=(
            "alle Koordinaten der Aufnahme zeigen oder einen festen, "
            "aufnahmeuebergreifend vergleichbaren Geometrieausschnitt"
        ),
    )
    parser.add_argument(
        "--step",
        type=int,
        default=None,
        help="nur jeden n-ten Schritt der gewaehlten Zeitbasis rendern",
    )
    parser.add_argument(
        "--tail-seconds",
        type=float,
        default=2.0,
        help="Laenge der ID-verbundenen Bewegungsspur in Sekunden",
    )
    parser.add_argument("--show-ids", action="store_true")
    parser.add_argument(
        "--no-status-overlay",
        action="store_true",
        help="alle Personen neutral statt nach Fensterrolle faerben",
    )
    parser.add_argument("--summary-out", default=None)
    parser.add_argument("--out", default=str(ROOT / VISUALIZATION.animation_output))
    args = parser.parse_args()

    if args.list_datasets:
        print_datasets()
        return
    if args.duration_seconds <= 0 or args.target_dt <= 0:
        parser.error("--duration-seconds und --target-dt muessen > 0 sein.")
    if args.tail_seconds < 0:
        parser.error("--tail-seconds darf nicht negativ sein.")
    step = args.step if args.step is not None else (1 if args.time_base == "model" else 2)
    if step < 1:
        parser.error("--step muss >= 1 sein.")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    cfg = load_config(Path(args.config))
    raw_dir, profile_fps, scale, dataset_label = resolve_dataset(args, ROOT)
    recordings = parse_dir(raw_dir, cfg.get("pattern", "*.txt"))

    if args.recording:
        if args.recording not in recordings:
            parser.error(f"Aufnahme {args.recording!r} nicht gefunden in {raw_dir}")
        name = args.recording
        raw_rec = recordings[name]
        peak = frame_counts(raw_rec)[1]
    else:
        name, peak = pick_recording(recordings)
        raw_rec = recordings[name]

    recording_file = raw_dir / f"{name}.txt"
    fps_raw = resolve_recording_framerate(args, recording_file, profile_fps)
    scale = resolve_recording_scale(args, recording_file, scale)
    if fps_raw is None or fps_raw <= 0:
        parser.error(f"Keine gueltige Bildrate fuer {name} gefunden.")

    model_rec = unify_recording(
        raw_rec,
        fps_raw=fps_raw,
        scale=scale,
        dt=args.target_dt,
        min_steps=1,
    )
    if not model_rec.tracks:
        parser.error("Keine Spur erreicht das Modellraster.")

    if args.start_seconds is None:
        start_seconds = max(
            0.0,
            (peak - raw_rec.frame_min) / fps_raw - args.duration_seconds / 2,
        )
    else:
        start_seconds = args.start_seconds
    if start_seconds < 0:
        parser.error("--start-seconds darf nicht negativ sein.")

    obs_len = int(cfg["obs_len"])
    pred_len = int(cfg["pred_len"])
    anchor_seconds = (
        args.anchor_seconds
        if args.anchor_seconds is not None
        else start_seconds + (obs_len - 1) * args.target_dt
    )
    anchor_step = _model_step(
        anchor_seconds,
        raw_rec,
        fps_raw,
        args.target_dt,
    )
    actual_anchor_seconds = _relative_seconds(
        anchor_step,
        raw_rec,
        fps_raw,
        args.target_dt,
    )
    memberships = classify_recording_at_anchor(
        model_rec,
        anchor_step=anchor_step,
        obs_len=obs_len,
        pred_len=pred_len,
    )

    view_rec, view_dt, view_scale, render_frames = _render_schedule(
        time_base=args.time_base,
        raw_rec=raw_rec,
        model_rec=model_rec,
        fps_raw=fps_raw,
        raw_scale=scale,
        target_dt=args.target_dt,
        start_seconds=start_seconds,
        duration_seconds=args.duration_seconds,
        step=step,
    )
    if not render_frames:
        parser.error("Der ausgewaehlte Zeitausschnitt enthaelt keine Rasterpunkte.")

    snapshots = [
        frame_snapshot(view_rec, frame, view_scale) for frame in render_frames
    ]
    snapshot_maps = [
        {int(agent_id): pos for agent_id, pos in zip(ids, xy)}
        for ids, xy in snapshots
    ]
    edge_colours = agent_edge_colours(raw_rec)

    profile = DATASET_PROFILES[args.dataset]
    geometry = None if args.data_dir else profile.geometry
    all_xy = to_metres(
        np.concatenate([track.xy for track in raw_rec]),
        scale,
    )
    if args.view_mode == "geometry":
        if geometry is None:
            parser.error("--view-mode geometry braucht ein Datenprofil mit Geometrie.")
        x_min, x_max, y_min, y_max = geometry.view_bounds_m
    else:
        x_min = float(all_xy[:, 0].min() - 0.3)
        x_max = float(all_xy[:, 0].max() + 0.3)
        y_min = float(all_xy[:, 1].min() - 0.3)
        y_max = float(all_xy[:, 1].max() + 0.3)

    fig, ax = plt.subplots(figsize=(12, 6.2))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.17, top=0.78)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect("equal")
    ax.set_xlabel("Laengsposition x [m]")
    ax.set_ylabel("Querposition y [m]")
    ax.grid(alpha=0.16, linewidth=0.6)

    if geometry is not None:
        ax.fill_between(
            [geometry.wall_x_min_m, geometry.wall_x_max_m],
            geometry.wall_y_min_m,
            geometry.wall_y_max_m,
            color="#EAF3F4",
            alpha=0.65,
            zorder=0,
        )
        for wall_y in (geometry.wall_y_min_m, geometry.wall_y_max_m):
            ax.plot(
                [geometry.wall_x_min_m, geometry.wall_x_max_m],
                [wall_y, wall_y],
                color="#202A35",
                linewidth=2.2,
                zorder=1,
            )

    trail = LineCollection([], linewidths=1.35, zorder=3)
    ax.add_collection(trail)
    heads = ax.scatter(
        [],
        [],
        s=38,
        linewidths=0.9,
        zorder=5,
    )
    title = ax.set_title("", fontsize=11, pad=8)
    id_labels = []

    legend_handles = [
        Patch(color=ROLE_COLOURS[role], label=ROLE_LABELS[role])
        for role in (
            WindowRole.TARGET,
            WindowRole.CONTEXT_ONLY,
            WindowRole.PRESENCE_ONLY,
            WindowRole.WINDOW_ONLY,
            WindowRole.OUTSIDE_WINDOW,
        )
    ]
    legend_handles.extend(
        [
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="white",
                markeredgecolor=RIGHT,
                markeredgewidth=2,
                label="roter Rand: Bewegung nach +x",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="white",
                markeredgecolor=LEFT,
                markeredgewidth=2,
                label="blauer Rand: Bewegung nach -x",
            ),
        ]
    )
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=4,
        frameon=False,
        fontsize=8,
    )

    anchor_counts = Counter(
        membership.role
        for membership in memberships.values()
        if membership.intersects_window
    )
    obs_start = actual_anchor_seconds - (obs_len - 1) * args.target_dt
    future_end = actual_anchor_seconds + pred_len * args.target_dt
    fig.text(
        0.5,
        0.94,
        (
            f"Anker t0={actual_anchor_seconds:.1f} s | "
            f"Beobachtung {obs_start:.1f}..{actual_anchor_seconds:.1f} s | "
            f"Zukunft {actual_anchor_seconds + args.target_dt:.1f}.."
            f"{future_end:.1f} s | Raster {args.target_dt:g} s"
        ),
        ha="center",
        va="center",
        fontsize=10,
        color="#334155",
    )
    fig.text(
        0.5,
        0.895,
        (
            f"Ankerfenster: {anchor_counts[WindowRole.TARGET]} Targets, "
            f"{anchor_counts[WindowRole.CONTEXT_ONLY]} Kontext-only, "
            f"{anchor_counts[WindowRole.PRESENCE_ONLY]} spaete Praesenz, "
            f"{anchor_counts[WindowRole.WINDOW_ONLY]} nur zeitweise"
        ),
        ha="center",
        va="center",
        fontsize=9,
        color="#475569",
    )

    sample_period = view_dt * step
    tail_steps = (
        0
        if args.tail_seconds == 0
        else max(1, int(np.ceil(args.tail_seconds / sample_period)))
    )

    def role_for(agent_id: int) -> WindowRole:
        if args.no_status_overlay:
            return WindowRole.OUTSIDE_WINDOW
        membership = memberships.get(agent_id)
        return (
            membership.role
            if membership is not None
            else WindowRole.OUTSIDE_WINDOW
        )

    def update(index: int):
        nonlocal id_labels
        ids, xy = snapshots[index]
        visible_ids = [int(agent_id) for agent_id in ids]

        segments = []
        segment_colours = []
        if tail_steps:
            first = max(0, index - tail_steps)
            for agent_id in visible_ids:
                previous = None
                for history_index in range(first, index + 1):
                    position = snapshot_maps[history_index].get(agent_id)
                    if position is None:
                        previous = None
                        continue
                    if previous is not None:
                        age = (history_index - first + 1) / (index - first + 1)
                        rgba = np.append(
                            ROLE_COLOURS[role_for(agent_id)],
                            0.12 + 0.72 * age,
                        )
                        segments.append([previous, position])
                        segment_colours.append(rgba)
                    previous = position
        trail.set_segments(segments)
        trail.set_colors(segment_colours)

        face_colours = (
            np.asarray(
                [ROLE_COLOURS[role_for(agent_id)] for agent_id in visible_ids]
            )
            if visible_ids
            else np.empty((0, 3))
        )
        outline_colours = (
            np.asarray(
                [
                    edge_colours.get(agent_id, np.array([0.2, 0.2, 0.2]))
                    for agent_id in visible_ids
                ]
            )
            if visible_ids
            else np.empty((0, 3))
        )
        heads.set_offsets(xy)
        heads.set_facecolors(face_colours)
        heads.set_edgecolors(outline_colours)

        for label in id_labels:
            label.remove()
        id_labels = []
        if args.show_ids:
            id_labels = [
                ax.text(
                    pos[0] + 0.05,
                    pos[1] + 0.05,
                    str(agent_id),
                    fontsize=6,
                    color="#111827",
                    zorder=6,
                )
                for agent_id, pos in zip(visible_ids, xy)
            ]

        counts = Counter(role_for(agent_id) for agent_id in visible_ids)
        frame = render_frames[index]
        if args.time_base == "raw":
            time_seconds = (frame - raw_rec.frame_min) / fps_raw
        else:
            time_seconds = _relative_seconds(
                frame,
                raw_rec,
                fps_raw,
                args.target_dt,
            )
        offscreen = int(
            (
                (xy[:, 0] < x_min)
                | (xy[:, 0] > x_max)
                | (xy[:, 1] < y_min)
                | (xy[:, 1] > y_max)
            ).sum()
        ) if len(xy) else 0
        title.set_text(
            f"{dataset_label}: {name} | t={time_seconds:5.1f} s | "
            f"alle={len(xy)} | Target={counts[WindowRole.TARGET]} | "
            f"Kontext={counts[WindowRole.CONTEXT_ONLY]} | "
            f"neu={counts[WindowRole.PRESENCE_ONLY]} | "
            f"zeitweise={counts[WindowRole.WINDOW_ONLY]} | "
            f"sonstige={counts[WindowRole.OUTSIDE_WINDOW]}"
            + (f" | ausserhalb Ansicht={offscreen}" if offscreen else "")
        )
        return [trail, heads, title, *id_labels]

    animation = FuncAnimation(
        fig,
        update,
        frames=len(snapshots),
        interval=1000 * sample_period,
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    summary_out = (
        Path(args.summary_out)
        if args.summary_out
        else out.with_name(f"{out.stem}_agents.csv")
    )
    _write_membership_csv(
        summary_out,
        memberships,
        raw_rec=raw_rec,
        fps_raw=fps_raw,
        target_dt=args.target_dt,
    )

    playback_fps = 1.0 / sample_period
    print(
        f"Rendere {len(snapshots)} Bilder aus {name} auf {args.time_base}-Zeitbasis "
        f"({fps_raw:g} Roh-fps, dt={args.target_dt:g}s) -> {out}"
    )
    animation.save(out, writer=PillowWriter(fps=playback_fps))
    plt.close(fig)
    print(f"Gespeichert: {out}")
    print(f"Agentenstatus: {summary_out}")


if __name__ == "__main__":
    main()
