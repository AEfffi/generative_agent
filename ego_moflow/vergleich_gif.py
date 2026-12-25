"""W6b im Bild: echte Bahnen und Modelle im geschlossenen Kreis auf einer val-Szene, als GIF.

    .venv/bin/python -m ego_moflow.vergleich_gif --szene 103            # echt, Ego-MoFlow alt, W6b-A, W6b-B (Medoid)
    .venv/bin/python -m ego_moflow.vergleich_gif --szene 103 --kopf     # dasselbe mit dem Bewertungskopf
    .venv/bin/python -m ego_moflow.vergleich_gif --szene 257 --modelle policy alt b   # mit der Agenten-Policy

Nur val und Auswertungsmodus: Es wird nichts trainiert, und an den Läufen ändert sich nichts. Alle Personen gehen
gleichzeitig 12 Schritte (4,8 s), jede mit dem gewählten Kandidaten, wie in der Ausdünnung bei 0 %.

Im Bild ist jede Person ein Kreis mit dem Durchmesser der Kontaktgrenze. Zwei Kreise überlappen also genau dann, wenn
die beiden einander näher sind als die Kontaktgrenze; dann ist der Rand rot. Die Farbe zeigt die Laufrichtung (aus
den letzten beiden beobachteten Punkten). In den Modellbildern zeigt ein schwarzer Ring, wo die Person in Wirklichkeit
gerade ist, ein dünner Strich den Abstand dazu.
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np
import torch

from .training import ROOT

RIGHT, LEFT = "#257de0", "#f47230"  # Laufrichtung; Farbpaar aus den dataviz-Vorgaben (Platz 1 und 2)
PAST, WALL, CONTACT, TRUTH = "#b5b3ad", "#191919", "#d62728", "#191919"
SUBSTEPS = 4                         # Zwischenbilder je Schritt, linear zwischen den 0,4-s-Punkten
FRAME_MS, HOLD_MS = 90, 2500         # Dauer eines Bildes; das letzte bleibt länger stehen
HORIZON = 12
MODELS = {  # Schlüssel: (Titel, Art, Pfad); Ego-MoFlow: Ordner mit last.pt und score_last.pt
    "policy": ("Agenten-Policy 6 m, Seed 42", "policy",  # wie agent_s42 in model_comparison/thinning_run.py
               "outputs/agent_based_pedestrians/schritt_20261114/ego_all_distance_track_fill_bw6_seed42/checkpoints/last.pt"),
    "alt": ("Ego-MoFlow alt", "student", "outputs/ego_moflow/ego_moflow_20261205/student_seed42/checkpoints"),
    "a": ("CAT-K A (W6b-A), mit Anker", "student", "outputs/ego_moflow/ego_moflow_w6b_20261205/w6b_a_seed42/checkpoints"),
    "b": ("CAT-K B (W6b-B), ohne Anker", "student", "outputs/ego_moflow/ego_moflow_w6b_20261205/w6b_b_seed42/checkpoints"),
}
DEFAULT = ("alt", "a", "b")
OUTPUT = "outputs/ego_moflow/ego_moflow_w6b_20261205/gifs"


def de(value: float, digits: int = 0) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def make_chooser(folder: Path, with_head: bool):
    from .decide import StudentChooser
    from .train_student import load_score_head, load_student

    student, scales, z, payload = load_student(folder / "last.pt")
    if not with_head:
        return StudentChooser(student, scales, z, payload["cfg"]["target_dt"])
    head = load_score_head(folder / "score_last.pt", student)
    return StudentChooser(student, scales, z, payload["cfg"]["target_dt"], rule="score", score_head=head)


def policy_positions(path: Path, obs) -> np.ndarray:
    """Agenten-Policy im geschlossenen Kreis wie in der Ausdünnung: alle gleichzeitig, 12 Schritte, [A,12,2]."""
    from agent_based_pedestrians.rollout import rollout as policy_rollout
    from agent_based_pedestrians.run_train import load_policy

    return policy_rollout(load_policy(path)[0], obs, HORIZON).positions[0].numpy()


def load_scene(index: int):
    """Beobachtung, echte Zukunft, Wände und Kontaktgrenze einer val-Szene (Geometrie und Grenze aus train)."""
    from agent_based_pedestrians.scenes import load_real_data, load_split, make_loader, to_observation

    data = load_real_data()
    batch = next(iter(make_loader(load_split(data, "val"), 1, False, indices=[index])))
    obs, targets = to_observation(batch, data.bands)
    return data, batch, obs, targets


class Track:
    """Bahnen ``[A,13,2]`` ab dem letzten beobachteten Punkt, mit Gültigkeit ``[A,13]``."""

    def __init__(self, points: np.ndarray, valid: np.ndarray):
        self.points, self.valid = points, valid

    def at(self, time: float) -> tuple[np.ndarray, np.ndarray]:
        step = min(int(np.floor(time)), HORIZON - 1)
        share = time - step
        points = (1 - share) * self.points[:, step] + share * self.points[:, step + 1]
        valid = self.valid[:, step] & (self.valid[:, step + 1] if share > 0 else True)
        return points, valid

    def until(self, time: float) -> list[np.ndarray]:
        """Je Person die Bahn bis ``time`` (nur gültige Punkte)."""
        step = min(int(np.floor(time)), HORIZON)
        current, current_valid = self.at(time) if time < HORIZON else (self.points[:, -1], self.valid[:, -1])
        paths = []
        for person in range(len(self.points)):
            keep = self.valid[person, : step + 1]
            path = self.points[person, : step + 1][keep]
            if current_valid[person] and time > step:
                path = np.vstack([path, current[person]])
            paths.append(path)
        return paths


def in_contact(points: np.ndarray, present: np.ndarray, limit: float) -> np.ndarray:
    """Wer ist gerade einer anderen anwesenden Person näher als ``limit``?"""
    result = np.zeros(len(points), dtype=bool)
    rows = np.flatnonzero(present)
    if len(rows) < 2:
        return result
    distance = np.linalg.norm(points[rows, None] - points[None, rows], axis=-1)
    np.fill_diagonal(distance, np.inf)
    result[rows] = distance.min(axis=1) < limit
    return result


def scene_numbers(truth: Track, track: Track, strict: np.ndarray, limit: float) -> dict[str, float]:
    """ADE/FDE gegen die echte Zukunft (Kohorte ``strict``) und Anteil mit Kontakt irgendwann in den 12 Schritten."""
    error = np.linalg.norm(track.points[:, 1:] - truth.points[:, 1:], axis=-1)
    contact = np.zeros(len(track.points), dtype=bool)
    for step in range(1, HORIZON + 1):
        contact |= in_contact(track.points[:, step], track.valid[:, step], limit)
    return {"ade_m": float(error[strict].mean()), "fde_m": float(error[strict, -1].mean()),
            "kontakt": float(contact[strict].mean())}


def render(index: int, with_head: bool, output: Path, keys: tuple[str, ...] = DEFAULT) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from PIL import Image

    from .decide import rollout

    data, batch, obs, targets = load_scene(index)
    agents = obs.agents[0].numpy()
    people = np.flatnonzero(agents)
    anchor = obs.history[0, :, -1].numpy()
    anchor_valid = obs.valid[0, :, -1].numpy() & agents
    truth = Track(np.concatenate([anchor[:, None], targets.position[0].numpy()], axis=1),
                  np.concatenate([anchor_valid[:, None], targets.valid[0].numpy() & agents[:, None]], axis=1))
    strict = targets.strict[0].numpy() & agents
    heading = obs.history[0, :, -1, 0] - obs.history[0, :, -2, 0]
    colors = np.where(heading.numpy() >= 0, RIGHT, LEFT)
    rule = "Bewertungskopf" if with_head else "Medoid"
    panels = [("echt", "echte Bahnen", truth)]
    with torch.no_grad():
        for key in keys:
            title, kind, place = MODELS[key]
            if kind == "policy":
                positions = policy_positions(ROOT / place, obs)
            else:
                positions = rollout(make_chooser(ROOT / place, with_head), obs, HORIZON)[0][0].numpy()
                title = f"{title} ({rule})"
            points = np.concatenate([anchor[:, None], positions], axis=1)
            valid = np.repeat(agents[:, None], HORIZON + 1, axis=1)
            panels.append((key, title, Track(points, valid)))
    limit = float(data.contact_m)
    numbers = {key: scene_numbers(truth, track, strict, limit) for key, _, track in panels[1:]}
    numbers["echt"] = {"kontakt": float(np.mean([
        any(in_contact(truth.points[:, step], truth.valid[:, step], limit)[person] for step in range(1, HORIZON + 1))
        for person in np.flatnonzero(strict)]))}

    # Kontakt bisher (Kohorte wie die Zahl unten): an den 12 Schrittpunkten bis zur aktuellen Zeit
    at_step = {key: np.stack([np.zeros(len(track.points), dtype=bool)] + [
        in_contact(track.points[:, step], track.valid[:, step], limit) for step in range(1, HORIZON + 1)])
        for key, _, track in panels}
    cohort = int(strict.sum())

    walls = [obs.walls.segments[0, wall].numpy() for wall in range(obs.walls.segments.shape[1])
             if bool(obs.walls.valid[0, wall])]
    everything = [track.points[track.valid] for _, _, track in panels]
    everything.append(obs.history[0][obs.valid[0] & obs.agents[0][:, None]].numpy())
    cloud = np.vstack(everything)  # Ausschnitt: 0,5- bis 99,5-%-Quantil, damit einzelne Ausreißer ihn nicht aufblähen
    x_low, x_high = np.quantile(cloud[:, 0], [0.005, 0.995]) + np.array([-0.5, 0.5])
    y_low, y_high = np.quantile(cloud[:, 1], [0.005, 0.995]) + np.array([-0.4, 0.4])
    for wall in walls:
        x_low, x_high = min(x_low, wall[:, 0].min() - 0.5), max(x_high, wall[:, 0].max() + 0.5)
        y_low, y_high = min(y_low, wall[:, 1].min() - 0.3), max(y_high, wall[:, 1].max() + 0.3)

    recording = str(batch.meta.recording_name[0])
    columns = -(-len(panels) // 2)  # zwei Reihen; bis 4 Bilder 2 × 2, bis 6 Bilder 2 × 3
    width = 6.0 * columns
    panel_height = max(1.2, 6.0 * (y_high - y_low) / (x_high - x_low)) + 0.75
    frames, durations = [], []
    times = np.arange(HORIZON * SUBSTEPS + 1) / SUBSTEPS
    for time in times:
        figure, axes = plt.subplots(2, columns, figsize=(width, 2 * panel_height + 0.9), squeeze=False)
        for axis in axes.ravel()[len(panels):]:
            axis.set_visible(False)
        true_now, true_valid = truth.at(time)
        for axis, (key, title, track) in zip(axes.ravel(), panels):
            for wall in walls:
                axis.plot(wall[:, 0], wall[:, 1], color=WALL, linewidth=2.2, solid_capstyle="butt", zorder=1)
            for person in people:  # beobachtete 3,2 s
                past = obs.history[0, person][obs.valid[0, person]].numpy()
                axis.plot(past[:, 0], past[:, 1], color=PAST, linewidth=0.8, zorder=2)
            now, present = track.at(time)
            for person, path in zip(range(len(track.points)), track.until(time)):
                if agents[person] and len(path) > 1:
                    axis.plot(path[:, 0], path[:, 1], color=colors[person], linewidth=1.1, alpha=0.9, zorder=3)
            touching = in_contact(now, present, limit)
            if key != "echt":  # wo die Person in Wirklichkeit gerade ist
                both = present & true_valid
                for person in np.flatnonzero(both):
                    axis.plot([now[person, 0], true_now[person, 0]], [now[person, 1], true_now[person, 1]],
                              color=TRUTH, linewidth=0.6, alpha=0.7, zorder=4)
                axis.scatter(true_now[both, 0], true_now[both, 1], s=9, facecolors="none", edgecolors=TRUTH,
                             linewidths=0.8, zorder=6)
            for person in np.flatnonzero(present):
                axis.add_patch(Circle(now[person], limit / 2, facecolor=colors[person], alpha=0.85,
                                      edgecolor=CONTACT if touching[person] else "white",
                                      linewidth=1.4 if touching[person] else 0.5, zorder=5))
            so_far = int((at_step[key][: int(np.floor(time)) + 1].any(0) & strict).sum())
            tally = f"Kontakt bisher: {so_far} von {cohort} Personen ({de(100 * so_far / cohort)} %)"
            if key == "echt":
                text = f"echte Bahnen\nKontakt gerade: {int(touching.sum())} Personen\n{tally}"
            else:
                both = present & true_valid & strict
                gap = 100 * np.linalg.norm(now[both] - true_now[both], axis=-1).mean() if both.any() else 0.0
                text = (f"{title}\nAbstand zur echten Position im Mittel {de(gap)} cm"
                        f" · Kontakt gerade: {int(touching.sum())} Personen\n{tally}")
            axis.set_title(text, loc="left", fontsize=9.5)
            axis.set_xlim(x_low, x_high)
            axis.set_ylim(y_low, y_high)
            axis.set_aspect("equal")
            axis.set_xticks([])
            axis.set_yticks([])
            for side in axis.spines.values():
                side.set_visible(False)
        figure.suptitle(f"val-Szene {index} ({recording}), {len(people)} Personen · "
                        f"t = {de(time * 0.4, 1)} s von 4,8 s", fontsize=11, x=0.01, ha="left")
        figure.text(0.01, 0.008, "Kreis = Person, Durchmesser = Kontaktgrenze (0,275 m), rot umrandet = Kontakt · "
                    "blau: geht nach rechts, orange: nach links\ngrau: beobachtet (3,2 s) · "
                    "schwarzer Ring: echte Position, Strich: Abstand dazu", fontsize=8.5, color="#555555")
        figure.tight_layout(rect=(0, 0.045, 1, 0.97))
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", dpi=90)
        plt.close(figure)
        buffer.seek(0)
        frames.append(Image.open(buffer).convert("RGB").convert("P", palette=Image.Palette.ADAPTIVE, colors=128))
        durations.append(FRAME_MS)
    durations[-1] = HOLD_MS
    output.mkdir(parents=True, exist_ok=True)
    name = f"w6b_szene_{index}_{'kopf' if with_head else 'medoid'}"
    path = output / f"{name if tuple(keys) == DEFAULT else name + '_' + '_'.join(keys)}.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0)
    print(f"{path.relative_to(ROOT)}: {len(frames)} Bilder")
    for key, title, _ in panels:
        values = numbers[key]
        line = f"  {title:<34} Kontakt (Kohorte, irgendwann in 4,8 s) {de(100 * values['kontakt'], 1)} %"
        if "ade_m" in values:
            line += f" · ADE {de(values['ade_m'], 3)} m · FDE {de(values['fde_m'], 3)} m"
        print(line)
    return path


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="GIF: echte Bahnen und Modelle im geschlossenen Kreis auf einer val-Szene.")
    parser.add_argument("--szene", type=int, default=103, help="Index der val-Szene")
    parser.add_argument("--kopf", action="store_true", help="Ego-MoFlow wählt mit dem Bewertungskopf statt mit dem Medoid")
    parser.add_argument("--modelle", nargs="+", choices=sorted(MODELS), default=list(DEFAULT),
                        help="Modelle neben den echten Bahnen, höchstens 5 (Standard: alt a b)")
    parser.add_argument("--ausgabe", default=OUTPUT)
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    output = Path(args.ausgabe)
    if len(args.modelle) > 5:
        parser.error("höchstens 5 Modelle (mit den echten Bahnen 6 Bilder)")
    render(args.szene, args.kopf, output if output.is_absolute() else ROOT / output, tuple(args.modelle))


if __name__ == "__main__":
    main()
