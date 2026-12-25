#!/usr/bin/env python
"""Zeigen, was der Dataloader tatsaechlich laedt.

Parst die Rohaufnahmen einmal, baut die Szenen-Fenster mit den Einstellungen aus
``configs/data.yaml`` und rendert eine einzelne Uebersichts-Abbildung plus eine
Text-Zusammenfassung, damit du die Daten vor dem Training in Augenschein nehmen
kannst.

    python scripts/visualize_data.py --dataset bidirectional
    python scripts/visualize_data.py --dataset unidirectional --out outputs/uni.png
    python scripts/visualize_data.py --dataset unidirectional --recording uni_corr_500_01

Panels
------
1. Eine dichte Szene: Beobachtung (blau) -> Zukunft (rot), MoFlow-obs/pred-Split.
2. Belegungs-Heatmap des Korridors (alle Positionen, Meter).
3. Histogramm Agenten-pro-Szene (wie voll jedes Trainings-Sample ist).
4. Verteilung der Gehgeschwindigkeit (m/s), ein physikalischer Check.
5. Richtungsaufteilung: nach links vs. nach rechts (bidirektionale Stroemung).
6. Die 6 MoFlow-Eingabekanaele eines Agenten ueber das Beobachtungsfenster.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pedestrian_fm.data import (  # noqa: E402
    DATASET_PROFILES,
    VISUALIZATION,
    build_observation_features,
    collect_scene_windows,
    parse_dir,
    to_metres,
)
from pedestrian_fm.data.preprocessing import FEATURE_NAMES  # noqa: E402
from pedestrian_fm.data.unify import unify_recording  # noqa: E402
from dataset_catalog import (  # noqa: E402
    add_dataset_arguments,
    resolve_recording_framerate,
    resolve_recording_scale,
    print_datasets,
    resolve_dataset,
)


def load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)["data"]


# --------------------------------------------------------------------------- #
# Statistik auf Rohebene (Eigenschaften der Aufnahmen, fensterunabhaengig).
# --------------------------------------------------------------------------- #


def raw_stats(recordings, scale, fps_by_recording, max_points=300_000):
    """Positionen, Geschwindigkeiten pro Schritt und Netto-Richtungen sammeln."""
    points, speeds, net_dx, durations = [], [], [], []
    for name, rec in recordings.items():
        fps_raw = fps_by_recording[name]
        for track in rec:
            xy_m = to_metres(track.xy, scale[name] if isinstance(scale, dict) else scale)
            points.append(xy_m)
            durations.append(len(track) / fps_raw)
            net_dx.append(xy_m[-1, 0] - xy_m[0, 0])
            if len(track) > 1:
                # Nur aufeinanderfolgende Frames nutzen, damit dt wohldefiniert ist.
                consec = np.diff(track.frames) == 1
                disp = np.linalg.norm(np.diff(xy_m, axis=0), axis=1)
                speeds.append(disp[consec] * fps_raw)

    points = np.concatenate(points, axis=0)
    if points.shape[0] > max_points:
        idx = np.random.default_rng(0).choice(
            points.shape[0], max_points, replace=False
        )
        points = points[idx]
    return {
        "points": points,
        "speeds": np.concatenate(speeds) if speeds else np.zeros(0),
        "net_dx": np.asarray(net_dx),
        "durations": np.asarray(durations),
    }


# --------------------------------------------------------------------------- #
# Plotten
# --------------------------------------------------------------------------- #


def _draw_corridor(ax, geometry) -> None:
    if geometry is None:
        return
    for wall_y in (geometry.wall_y_min_m, geometry.wall_y_max_m):
        ax.plot(
            [geometry.wall_x_min_m, geometry.wall_x_max_m],
            [wall_y, wall_y],
            color="#26313D",
            linewidth=1.7,
            zorder=4,
        )


def make_figure(
    recordings,
    windows,
    cfg,
    outfile: Path,
    title: str,
    *,
    raw_scale: float | dict[str, float],
    fps_by_recording: dict[str, float],
    geometry,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    obs_len = cfg["obs_len"]
    stats = raw_stats(recordings, raw_scale, fps_by_recording)

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle(
        f"{title} — Rohsicht und vollstaendige Trainingsziele",
        fontsize=14,
    )

    # 1) Dichteste Szene: Beobachtung -> Zukunft.
    ax = axes[0, 0]
    win = max(windows, key=lambda w: w.num_agents)
    xy = win.xy  # vereinheitlichte Aufnahme: bereits Meter, [N, T, 2]
    obs, fut = xy[:, :obs_len], xy[:, obs_len:]
    for i in range(xy.shape[0]):
        ax.plot(obs[i, :, 0], obs[i, :, 1], "-", color="tab:blue", alpha=0.6, lw=1)
        ax.plot(fut[i, :, 0], fut[i, :, 1], "--", color="tab:red", alpha=0.6, lw=1)
        ax.plot(obs[i, -1, 0], obs[i, -1, 1], "k.", ms=3)
    ax.set_title(f"Vollstaendige Target-Szene {win.recording} — "
                 f"{win.num_agents} Agenten\nblau = Beob., rot = Zukunft")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal")
    _draw_corridor(ax, geometry)

    # 2) Belegungs-Heatmap.
    ax = axes[0, 1]
    p = stats["points"]
    h = ax.hist2d(p[:, 0], p[:, 1], bins=(120, 40), cmap="magma")
    fig.colorbar(h[3], ax=ax, label="Anzahl")
    ax.set_title("Korridor-Belegung (alle Positionen)")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal")
    _draw_corridor(ax, geometry)

    # 3) Agenten pro Szene.
    ax = axes[0, 2]
    counts = np.array([w.num_agents for w in windows])
    ax.hist(counts, bins=40, color="tab:green", alpha=0.85)
    ax.axvline(counts.mean(), color="k", ls="--",
               label=f"Mittel {counts.mean():.0f}")
    ax.set_title(f"Vollstaendige Targets pro Fenster ({len(windows)} Fenster)")
    ax.set_xlabel("Target-Agenten")
    ax.set_ylabel("Szenen")
    ax.legend()

    # 4) Geschwindigkeitsverteilung.
    ax = axes[1, 0]
    sp = stats["speeds"]
    sp = sp[sp < np.percentile(sp, 99.5)] if sp.size else sp  # Ausreisser weg
    ax.hist(sp, bins=60, color="tab:purple", alpha=0.85)
    ax.axvline(np.median(sp), color="k", ls="--",
               label=f"Median {np.median(sp):.2f} m/s")
    ax.set_title("Gehgeschwindigkeit")
    ax.set_xlabel("Geschwindigkeit [m/s]")
    ax.set_ylabel("Schritte")
    ax.legend()

    # 5) Richtungsaufteilung (bidirektionale Stroemung).
    ax = axes[1, 1]
    dx = stats["net_dx"]
    right = int((dx > 0).sum())
    left = int((dx < 0).sum())
    ax.bar(["→ +x", "← −x"], [right, left],
           color=["tab:red", "tab:blue"], alpha=0.85)
    ax.set_title(f"Laufrichtung ({right + left} Spuren)")
    ax.set_ylabel("Fussgaenger")

    # 6) Die 6 MoFlow-Eingabekanaele fuer einen Agenten.
    ax = axes[1, 2]
    feat = build_observation_features(xy, obs_len)  # [N, obs, 6]
    a = feat[0]  # erster Agent in der dichtesten Szene
    steps = np.arange(obs_len)
    for c in range(a.shape[1]):
        ax.plot(steps, a[:, c], marker="o", ms=3, label=FEATURE_NAMES[c])
    ax.set_title("obs_feat-Kanaele (ein Agent)")
    ax.set_xlabel("Beobachtungsschritt")
    ax.set_ylabel("Wert")
    ax.legend(fontsize=8, ncol=2)

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    outfile.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outfile, dpi=120)
    return stats


def print_summary(recordings, windows, cfg, stats, fps_by_recording) -> None:
    counts = np.array([w.num_agents for w in windows])
    p = stats["points"]
    n_tracks = sum(r.num_agents for r in recordings.values())
    dt = cfg["target_dt"]
    print("=" * 60)
    print("ZUSAMMENFASSUNG DER GELADENEN DATEN")
    print("=" * 60)
    print(f"Aufnahmen            : {len(recordings)}")
    print(f"Fussgaenger-Spuren   : {n_tracks}")
    print(f"Szenen-Fenster       : {len(windows)}")
    print(f"obs/pred-Laenge      : {cfg['obs_len']} / {cfg['pred_len']} "
          f"(dt={dt:.3f}s, vereinheitlichtes Raster)")
    fps_values = sorted(set(fps_by_recording.values()))
    print(
        "Roh-Bildrate(n)      : "
        + ", ".join(f"{fps:g} fps" for fps in fps_values)
    )
    print(f"Agenten/Szene        : min={counts.min()} "
          f"mean={counts.mean():.1f} max={counts.max()}")
    print(f"Korridor-Ausdehnung x: [{p[:,0].min():.1f}, {p[:,0].max():.1f}] m")
    print(f"Korridor-Ausdehnung y: [{p[:,1].min():.1f}, {p[:,1].max():.1f}] m")
    if stats["speeds"].size:
        sp = stats["speeds"]
        print(f"Geschwindigkeit (m/s): median={np.median(sp):.2f} "
              f"mean={sp.mean():.2f}")
    dx = stats["net_dx"]
    print(f"Richtungsaufteilung  : +x {int((dx>0).sum())} | "
          f"−x {int((dx<0).sum())}")
    print("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs/data.yaml"))
    add_dataset_arguments(parser)
    parser.add_argument(
        "--recording",
        default=VISUALIZATION.recording,
        help="nur diese Aufnahme visualisieren",
    )
    parser.add_argument(
        "--target-dt",
        type=float,
        default=0.4,
        help="gemeinsames Zeitraster fuer Fenster und Modell",
    )
    parser.add_argument("--out", default=str(ROOT / VISUALIZATION.overview_output))
    args = parser.parse_args()
    if args.list_datasets:
        print_datasets()
        return
    if args.target_dt <= 0:
        parser.error("--target-dt muss groesser als 0 sein.")

    cfg = load_config(Path(args.config))
    raw_dir, fps_raw, scale, dataset_label = resolve_dataset(args, ROOT)
    cfg["target_dt"] = args.target_dt

    print(f"Parse Aufnahmen in {raw_dir} ...")
    recordings = parse_dir(raw_dir, cfg.get("pattern", "*.txt"))
    if args.recording:
        if args.recording not in recordings:
            parser.error(f"Aufnahme {args.recording!r} nicht gefunden in {raw_dir}")
        recordings = {args.recording: recordings[args.recording]}
    fps_by_recording = {}
    scale_by_recording = {}
    unified_recordings = {}
    for name, recording in recordings.items():
        path = raw_dir / f"{name}.txt"
        recording_fps = resolve_recording_framerate(args, path, fps_raw)
        recording_scale = resolve_recording_scale(args, path, scale)
        fps_by_recording[name] = recording_fps
        scale_by_recording[name] = recording_scale
        unified_recordings[name] = unify_recording(
            recording,
            fps_raw=recording_fps,
            scale=recording_scale,
            dt=args.target_dt,
            min_steps=2,
        )
    windows = collect_scene_windows(
        unified_recordings,
        obs_len=cfg["obs_len"],
        pred_len=cfg["pred_len"],
        frame_skip=1,
        stride=cfg["stride"],
        min_agents=cfg["min_agents"],
    )
    if not windows:
        parser.error("Keine vollstaendigen Trainingsfenster im gewaehlten Ausschnitt.")

    geometry = None if args.data_dir else DATASET_PROFILES[args.dataset].geometry
    stats = make_figure(
        recordings,
        windows,
        cfg,
        Path(args.out),
        dataset_label,
        raw_scale=scale_by_recording,
        fps_by_recording=fps_by_recording,
        geometry=geometry,
    )
    print_summary(recordings, windows, cfg, stats, fps_by_recording)
    print(f"\nUebersichts-Abbildung gespeichert unter {args.out}")


if __name__ == "__main__":
    main()
