"""Nachbarrosen einer Zielperson über mehrere Zeitschritte: der Rechenteil (Bilder und GIF: ``rose_scene_draw.py``).

    PYTHONPATH=$PWD:$PWD/src .venv/bin/python -m model_comparison.rose_scene_run --vorschlaege   # Zielperson suchen
    PYTHONPATH=$PWD:$PWD/src .venv/bin/python -m model_comparison.rose_scene_run --modelle gru \
        --szene 103 --ziel-id 120 --von 103 --bis 112 --output-dir outputs/abschluss_20261115/rosen_szene_103

Was gerechnet wird
------------------
Eine Zielperson Z wird über aufeinanderfolgende val-Szenen verfolgt; die Szenen liegen je 0,4 s auseinander.
Standardmäßig alle Szenen um ``--szene`` herum, in denen Z mit allen 8 beobachteten Punkten da ist. In jeder Szene:

* **Nachbarn:** ``--sender alle`` (Standard): jede Person mit beobachtetem Anker. Welche davon eine Rose bekommen
  (z. B. die 10 stärksten), entscheidet erst das Zeichnen. ``--sender h6``: wie in H6 nur die 6 nächsten Personen am
  Anker und alle Begegnungspartner aus dem Layout. Die H6-Auswahl wird in beiden Fällen mitgespeichert (``h6``).
* **Schübe:** die ganze beobachtete Bahn eines Nachbarn starr verschoben (er steht woanders, geht aber gleich),
  in 24 Richtungen (alle 15°) und mehreren Weiten (Standard 10, 15, 20, 25, 30, 50 und 100 cm). Die Richtungen
  liegen im Weltsystem (x = Gangrichtung, y = quer). Deshalb lässt sich das Achsenkreuz (Linie N→Z, Laufrichtung
  von Z oder Wände) erst beim Zeichnen wählen, ohne neu zu rechnen. Gespeichert wird die Änderung der ganzen
  vorhergesagten Bahn von Z (12 Schritte), also auch t+2 bis t+12.
* **Nur letzter Punkt (27.11.):** ``--verschiebungsart punkt`` verschiebt statt der ganzen Bahn nur den letzten
  beobachteten Punkt des Nachbarn (die sieben davor bleiben echt), wie ``explain_t1_run.py --verschiebungsart punkt``.
  Gespeichert wird dann als Gradient die Spalte des letzten Punkts (nicht die Summe), und ``Frame.blocked`` prüft nur
  diesen Punkt. Eigener Ausgabeordner nötig (anderer Stempel); der Stempel der ganzen Bahn bleibt wie bisher.
* **Weglassen:** der Nachbar wird aus allen Masken genommen.
* **Gradient:** Ableitung jedes der 12 vorhergesagten Punkte von Z nach jedem beobachteten Punkt jeder Person;
  gespeichert wird die Summe über die Punkte eines Nachbarn, also die Ableitung nach seiner starren Verschiebung
  (bei ``--verschiebungsart punkt`` nur die Ableitung nach seinem letzten Punkt).
* **Gewicht:** das Mischgewicht des Modells je Vorhersageschritt (wie in H6).
* **Gemessene Zukunft:** die echten nächsten 12 Punkte aller Personen (nur zum Zeichnen, die Modelle sehen sie nicht).

Zielperson suchen (``--vorschlaege``)
-------------------------------------
Listet Zielpersonen, die ``--bilder`` aufeinanderfolgende Szenen lang ganz im Gang bleiben: alle 8 beobachteten
Punkte zwischen den Wänden und innerhalb des gemessenen Wandbereichs, der Anker zusätzlich ``--rand`` vom Gangende
entfernt. Dazu gehen muss sie (mindestens 0,7 m/s), um sie herum mittlere Dichte (im Mittel 4–10 Personen bis
2,5 m) und vorn bis 3 m sowohl Entgegenkommende als auch Vorausgehende. Sortiert nach der kleineren dieser beiden
Zahlen; so kommen beide Arten von Begegnung vor.

Rauschen (nur MoFlow)
---------------------
``--rauschen fest`` (Standard): Zukunft k und Rauschen bleiben in allen Bildern gleich, damit das GIF nicht
zwischen verschiedenen Zukünften springt. Bezug ist die Szene ``--bezug`` (Standard: ``--szene``). Dort ist die
Rechnung genau die von H6 bei t+1 (gleiche Zukunft, gleiches Rauschen) und damit auch die des Probelaufs; das
prüft ``--referenz``. Der Student zieht ein Rauschen je Szene ohne Personenachse; es bleibt mit dem Seed der
Bezugsszene gleich. Der Teacher zieht eine Rauschzeile je Person. Jede Person behält ihre Zeile aus der
Bezugsszene; wer später dazukommt, bekommt eine feste Zeile aus [Modell-Seed, Bezugsszene, Personennummer].
``--rauschen szene`` rechnet jede Szene wie H6 (eigene Zukunft, eigenes Rauschen).

Ergebnis: ``teile/<modell>/bild_<index>.npz`` je Szene und ``lauf.json``. Vorhandene Bilder werden übersprungen;
ein abgebrochener Lauf lässt sich also neu starten. Es wird nichts trainiert; gerechnet wird nur auf val.
Den Rang jedes Nachbarn aus Schubmessungen, Gradient, Modellgewicht und Weglassen liefert
``.venv/bin/python -m model_comparison.rose_scene_rank <Ausgabeordner>`` aus den gespeicherten Bildern.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import simple_social_step  # noqa: F401  richtet den Importpfad auf moflow_official ein
from model_comparison import explain_run, explain_t1_run
from model_comparison.explain_run import BASE_TOLERANCE_M, MODELS, SEED, SHIFT_KINDS
from model_comparison.thinning_run import MODEL_SEED
from simple_social_step import ROOT
from simple_social_step.data import DataSettings

FORMAT = "rose_scene/v2"  # v2: alle Personen als Sender möglich, H6-Kennung und gemessene Zukunft gespeichert
SHIFTS_M = (0.10, 0.15, 0.20, 0.25, 0.30, 0.50, 1.00)  # 10–30 cm in 5-cm-Stufen, dazu 50 und 100 cm
NOISE_ROWS = 4  # Teacher: Rauschen [K, 1, Personen, D], die Personenachse ist Achse 2
DEFAULT_REFERENCE = "outputs/abschluss_20261115/naeher_weiter_erster_blick_20261123/probe_24richtungen"
SUGGEST_SPEED_MPS = 0.7  # von Hand gesetzt: die Zielperson geht
SUGGEST_MOVING_MPS = 0.3  # von Hand gesetzt: andere zählen als gehend ab 0,3 m/s
SUGGEST_NEAR_M = 2.5  # von Hand gesetzt: Dichte = Personen bis 2,5 m um Z
SUGGEST_DENSITY = (4.0, 10.0)  # von Hand gesetzt: mittlere Dichte, damit sich die Rosen nicht völlig überdecken
SUGGEST_FRONT_M = 3.0  # von Hand gesetzt: Begegnungen vorn bis 3 m


def directions(count: int) -> np.ndarray:
    """``count`` Richtungen gleichmäßig um den Kreis im Weltsystem, beginnend bei +x (24 = alle 15°, wie im Probelauf)."""
    theta = np.radians(np.arange(count) * (360.0 / count))
    grid = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    grid[np.abs(grid) < 1e-12] = 0.0
    return grid


def raw_val_scenes() -> list[dict]:
    settings = DataSettings()
    with open(settings.path / "original" / settings.subset / f"{settings.subset}_val.pkl", "rb") as handle:
        return pickle.load(handle)["scenes"]


def present(scene: dict, person: int) -> bool:
    """Ist die Person in der Szene und sind alle ihre beobachteten Punkte gültig?"""
    rows = np.flatnonzero(np.asarray(scene["agent_ids"]) == person)
    return len(rows) == 1 and bool(np.asarray(scene["past_valid_mask"])[rows[0]].all())


def window(scenes: list[dict], reference: int, person: int, limit: int) -> tuple[int, int]:
    """Längstes zusammenhängendes Stück um ``reference``, in dem ``person`` voll beobachtet ist (gleiche Aufnahme)."""
    recording = str(scenes[reference]["recording_name"])

    def usable(index: int) -> bool:
        return (0 <= index < len(scenes) and str(scenes[index]["recording_name"]) == recording
                and present(scenes[index], person))

    if not usable(reference):
        raise SystemExit(f"Person {person} ist in Szene {reference} nicht mit allen 8 Punkten beobachtet")
    first = last = reference
    while usable(first - 1) and last - first + 1 < limit:
        first -= 1
    while usable(last + 1) and last - first + 1 < limit:
        last += 1
    return first, last


def choose_target(scenes: list[dict], reference: int, limit: int) -> int:
    """Ohne ``--ziel-id``: die Person der Bezugsszene, die am längsten voll beobachtet bleibt (dann kleinste Nummer)."""
    ids = [int(person) for person in np.asarray(scenes[reference]["agent_ids"]) if present(scenes[reference], int(person))]
    if not ids:
        raise SystemExit(f"Szene {reference}: niemand ist mit allen 8 Punkten beobachtet")
    length = {person: np.subtract(*window(scenes, reference, person, limit)[::-1]) for person in ids}
    return max(ids, key=lambda person: (length[person], -person))


def wall_bands() -> dict:
    """Wandbereiche je Gangbreite, gemessen auf train (wie in allen Läufen)."""
    from moflow_objectives.walls import measure_wall_bands
    from simple_social_step.data import build_split, loader_config

    settings = DataSettings()
    return measure_wall_bands(build_split(settings, "train", loader_config(settings)).scenes)


def inside(points: np.ndarray, band, margin: float) -> np.ndarray:
    """Liegen die Punkte [..., 2] im Gang: zwischen den Wänden und mindestens ``margin`` vor den Gangenden?"""
    x, y = points[..., 0], points[..., 1]
    return (x >= band.x_min + margin) & (x <= band.x_max - margin) & (y > 0.0) & (y < band.width_m)


def suggestions(scenes: list[dict], bands: dict, frames: int, margin: float, dt: float) -> list[dict]:
    """Zielpersonen, die ``frames`` Szenen lang ganz im Gang bleiben (Regeln im Kopf der Datei), beste zuerst.

    Je Person nur ihr bestes Fenster.
    """
    from agent_based_pedestrians.scenes import _band

    best: dict[int, dict] = {}
    for start in range(len(scenes) - frames + 1):
        chunk = scenes[start:start + frames]
        recording = str(chunk[0]["recording_name"])
        band = _band(recording, bands)
        if band is None or any(str(scene["recording_name"]) != recording for scene in chunk):
            continue
        for person in (int(value) for value in np.asarray(chunk[0]["agent_ids"])):
            if not all(present(scene, person) for scene in chunk):
                continue
            rows = [int(np.flatnonzero(np.asarray(scene["agent_ids"]) == person)[0]) for scene in chunk]
            past = np.stack([np.asarray(scene["obs_traj"], dtype=np.float64)[row] for scene, row in zip(chunk, rows)])
            if not (inside(past, band, 0.0).all() and inside(past[:, -1], band, margin).all()):
                continue
            speed = float(np.linalg.norm(past[:, -1] - past[:, -2], axis=-1).mean() / dt)
            near, oncoming, ahead = [], 0, 0
            for scene, row in zip(chunk, rows):
                position = np.asarray(scene["obs_traj"], dtype=np.float64)
                valid = np.asarray(scene["past_valid_mask"], dtype=bool)
                offset = position[:, -1] - position[row, -1]
                distance = np.linalg.norm(offset, axis=-1)
                distance[row] = np.inf
                near.append(int(np.sum(valid[:, -1] & (distance <= SUGGEST_NEAR_M))))
                step = position[:, -1] - position[:, -2]
                pace = np.linalg.norm(step, axis=-1)
                heading = step[row] / max(pace[row], 1e-9)
                cosine = step @ heading / np.maximum(pace, 1e-9)
                front = (valid[:, -1] & valid[:, -2] & (pace / dt >= SUGGEST_MOVING_MPS) & (offset @ heading > 0.3)
                         & (distance <= SUGGEST_FRONT_M))
                oncoming += int(np.sum(front & (cosine < -0.5)))
                ahead += int(np.sum(front & (cosine > 0.5)))
            density = float(np.mean(near))
            if speed < SUGGEST_SPEED_MPS or not SUGGEST_DENSITY[0] <= density <= SUGGEST_DENSITY[1]:
                continue
            entry = {"start": start, "bis": start + frames - 1, "person": person, "aufnahme": recording,
                     "tempo_mps": speed, "nah": density, "entgegen": oncoming / frames, "voraus": ahead / frames,
                     "x_von": float(past[0, -1, 0]), "x_bis": float(past[-1, -1, 0]),
                     "personen": int(len(np.asarray(chunk[0]["agent_ids"])))}
            entry["wert"] = (min(entry["entgegen"], entry["voraus"]), density)
            if person not in best or entry["wert"] > best[person]["wert"]:
                best[person] = entry
    return sorted(best.values(), key=lambda entry: entry["wert"], reverse=True)


def gradients_path(adapter, position0: torch.Tensor, target: int):
    """Grundlauf mit Gradient: Bahnen [A,F,2], Gewichte [F,i,j] und J [Schritt, Δx/Δy, Person, Punkt, x/y] der Zielbahn."""
    position = position0.clone().requires_grad_(True)
    with torch.enable_grad():
        trajectory, weights = adapter.run(position, None)
        path = trajectory[0][int(target)]  # [F,2]
        jacobian = np.zeros((path.shape[0], 2, *position0.shape[1:]), np.float32)
        for step in range(path.shape[0]):
            for coordinate in range(2):
                grad = torch.autograd.grad(path[step, coordinate], position, retain_graph=True)[0]
                jacobian[step, coordinate] = grad[0].cpu().numpy()
    return trajectory[0].detach(), None if weights is None else weights[0].detach(), jacobian


def frozen_noise(drawn: torch.Tensor, ids: np.ndarray, rows: dict[int, torch.Tensor], salt: tuple[int, ...]) -> torch.Tensor:
    """Rauschen [K,1,A,D] mit der festgehaltenen Zeile jeder Person; neue Personen bekommen eine feste neue Zeile.

    ``rows`` wird ergänzt. Die neue Zeile hängt nur an ``salt`` und der Personennummer, nicht an der Reihenfolge.
    """
    if drawn.ndim != NOISE_ROWS or drawn.shape[2] != len(ids):
        raise ValueError(f"Rauschen der Form {tuple(drawn.shape)} passt nicht zu {len(ids)} Personen")
    output = drawn.clone()
    for row, person in enumerate(int(value) for value in ids):
        if person not in rows:
            seed = int(np.random.SeedSequence([*salt, person]).generate_state(1)[0])
            generator = torch.Generator().manual_seed(seed)
            rows[person] = torch.randn((drawn.shape[0], drawn.shape[1], drawn.shape[3]), generator=generator,
                                       dtype=drawn.dtype)
        output[:, :, row] = rows[person]
    return output


class SceneRoses:
    def __init__(self, args, scenes: list[dict], first: int, last: int, person: int):
        self.args, self.first, self.last, self.person = args, first, last, person
        self.reference = int(args.bezug if args.bezug is not None else args.szene)
        self.kind = getattr(args, "verschiebungsart", "bahn")  # was_waere_wenn.py u. a. übergeben sie nicht
        if self.kind not in SHIFT_KINDS:
            raise SystemExit(f"Verschiebungsart {self.kind!r}; möglich: {', '.join(SHIFT_KINDS)}")
        if not first <= self.reference <= last:
            raise SystemExit(f"Bezugsszene {self.reference} liegt nicht in {first}–{last}")
        # Modelle, Adapter und Daten genau wie in H6 bei t+1 (nur ohne dessen Szenenauswahl und Stempel)
        self.explainer = explain_t1_run.Explainer(SimpleNamespace(
            modelle=args.modelle, richtungen=5, verschiebungen=list(args.verschiebungen), stride=1,
            max_szenen=last + 1, max_ziele=1, naechste=args.naechste, nur_stempel=False, referenz="", streng=False))
        self.runner, self.adapters, self.names = self.explainer.runner, self.explainer.adapters, self.explainer.names
        if any(int(self.runner.layout.scenes[number]["index"]) != number for number in range(first, last + 1)):
            raise ValueError("Szenennummer und Datensatzindex stimmen nicht überein")
        self.directions, self.shifts = directions(args.richtungen), tuple(float(value) for value in args.verschiebungen)
        self.future = int(np.random.default_rng([SEED, self.reference]).integers(20))  # wie explain_run.choose
        self.frozen: dict[str, dict[int, torch.Tensor]] = {}
        self.stamp = {
            "format": FORMAT, "ziel_id": person, "von": first, "bis": last, "bezug": self.reference,
            "rauschen": args.rauschen, "naechste": args.naechste, "sender": args.sender,
            "richtungen": self.directions.tolist(),
            "verschiebungen_m": list(self.shifts), "seed": SEED, "model_seed": MODEL_SEED,
            "aufnahme": str(scenes[self.reference]["recording_name"]),
            "daten_sha256": self.runner.stamp["daten_sha256"], "kontakt_m": self.runner.contact_m,
        }
        if self.kind != "bahn":  # nur dann im Stempel, damit die Läufe mit der ganzen Bahn ihren Stempel behalten
            self.stamp["verschiebungsart"] = self.kind
        self.stamp_id = hashlib.sha256(json.dumps(self.stamp, sort_keys=True).encode()).hexdigest()[:16]

    def selection(self, number: int):
        """Wie ``explain_run.Explainer.selection``, aber für die feste Zielperson (Nachbarn wie in H6)."""
        runner, layout = self.runner, self.runner.layout
        index = int(layout.scenes[number]["index"])
        item = runner.wrapped[index]
        ids = item["agent_ids"].numpy()
        if not bool(item["context_mask"].all()):
            raise ValueError(f"Szene {index}: Datensatzzeilen ohne Kontext")
        found = np.flatnonzero(ids == self.person)
        if len(found) != 1:
            raise ValueError(f"Szene {index}: Person {self.person} fehlt")
        target = int(found[0])
        rows = layout.rows[number]
        anchor = item["past_traj_original_scale"][:, -1, :2].double().numpy()
        kinds = layout.pair["art"][layout.pair["szene"] == number]
        partners: dict[int, set[int]] = {}
        kind_of: dict[tuple[int, int], int] = {}
        for (first, second), kind in zip(layout.pairs[number], kinds):
            a, b = int(rows[first]), int(rows[second])
            partners.setdefault(a, set()).add(b)
            partners.setdefault(b, set()).add(a)
            kind_of[(a, b)] = kind_of[(b, a)] = int(kind)
        future, _, chosen = explain_run.choose(index, np.array([target]), anchor, partners, samples=20,
                                               max_targets=1, nearest=self.args.naechste)
        if self.args.sender == "alle":  # jede Person mit beobachtetem Anker (ohne Anker kein Ort für die Rose)
            seen = item["past_valid_mask"][:, -1].numpy().astype(bool)
            senders = np.flatnonzero(seen & (np.arange(len(ids)) != target)).astype(np.int64)
        else:
            senders = chosen
        h6 = np.isin(senders, chosen)
        distance = np.linalg.norm(anchor[senders] - anchor[target], axis=-1)
        everyone = np.linalg.norm(anchor - anchor[target], axis=-1)
        everyone[target] = np.inf
        rank = (everyone[:, None] < distance[None, :]).sum(0)  # 0 = nächster Nachbar von Z
        encounter = np.array([kind_of.get((target, int(sender)), -1) for sender in senders], dtype=np.int8)
        return index, item, ids, anchor, future, target, senders, distance, rank, encounter, h6

    def prepare(self, name: str) -> None:
        """Teacher mit festem Rauschen: die Rauschzeile jeder Person der Bezugsszene merken."""
        if self.args.rauschen != "fest":
            return
        index, item, ids = self.selection(self.reference)[:3]
        memory: dict = {}
        self.runner.predict(name, self.runner.batches(index, ids), MODEL_SEED + self.reference, None, memory)
        tape = memory.get(name)
        if tape and tape[0].ndim == NOISE_ROWS:
            if len(tape) != 1:
                raise RuntimeError(f"{name}: erwartet genau eine Rauschziehung, gefunden {len(tape)}")
            self.frozen[name] = {int(person): tape[0][:, :, row].clone() for row, person in enumerate(ids)}

    def frame(self, number: int, name: str) -> dict[str, np.ndarray]:
        runner, adapter = self.runner, self.adapters[name]
        index, item, ids, anchor, future, target, senders, distance, rank, encounter, h6 = self.selection(number)
        fixed = self.args.rauschen == "fest"
        seed = MODEL_SEED + (self.reference if fixed else index)
        memory: dict = {}
        batches = runner.batches(index, ids)
        official = runner.predict(name, batches, seed, None, memory)
        if fixed and name in self.frozen:
            memory[name] = [frozen_noise(memory[name][0], ids, self.frozen[name], (MODEL_SEED, self.reference))]
            official = runner.predict(name, batches, seed, np.arange(len(ids)), memory)
        k = (self.future if fixed else future) if official.shape[0] > 1 else 0
        position0 = adapter.setup(batches, memory.get(name), seed, k, str(item["recording_name"]))
        began = time.perf_counter()
        base, weights, jacobian = gradients_path(adapter, position0, target)
        seconds = [time.perf_counter() - began]
        gap = float(np.abs(base.double().cpu().numpy() - official[k]).max())
        if gap > BASE_TOLERANCE_M:
            raise ValueError(f"{name}, Szene {index}: Grundlauf weicht um {gap:.2e} m von der normalen Vorhersage ab")
        began = time.perf_counter()
        result = explain_t1_run.interventions(adapter, position0, base, np.array([target]), senders, self.directions,
                                              self.shifts, self.kind)
        seconds.append(time.perf_counter() - began)
        from agent_based_pedestrians.scenes import walls_for

        walls = walls_for([str(item["recording_name"])], runner.bands)
        meta = {"stamp": self.stamp_id, "modell": name, "index": index, "aufnahme": str(item["recording_name"]),
                "start_frame": int(runner.layout.scenes[number]["start_frame"]), "personen": int(len(ids)),
                "zukunft": k, "zukunft_h6": future, "modell_seed": seed, "rauschen": self.args.rauschen,
                "bezug": self.reference, "checkpoint": runner.stamp["checkpoints"][name],
                "rechner": explain_t1_run.machine(), "verschiebungsart": self.kind}
        output = {
            "ids": ids, "ziel": np.array(target), "ziel_id": np.array(self.person), "sender": senders,
            "sender_id": ids[senders], "abstand_m": distance, "rang": rank, "begegnung": encounter, "h6": h6,
            "beobachtet": item["past_traj_original_scale"][..., :2].double().numpy().astype(np.float32),
            "gueltig": item["past_valid_mask"].numpy().astype(bool),
            # gemessene Zukunft (nur zum Zeichnen): relativ zum Anker gespeichert, hier in Weltkoordinaten
            "zukunft_echt": (item["fut_traj_original_scale"][..., :2].double().numpy()
                             + anchor[:, None, :]).astype(np.float32),
            "zukunft_gueltig": (item["future_valid_mask"].numpy().astype(bool)
                                & item["past_valid_mask"][:, -1:].numpy().astype(bool)),
            "vorhersage": base.cpu().numpy().astype(np.float32),  # alle Personen [A,F,2], Grundlauf
            "weg": result["weg"][0], "schub": result["schub"][0],  # [S,F,2] und [S,Richtung,Weite,F,2]
            # [Schritt, Δx/Δy, Sender, x/y]: starre Verschiebung (Summe über die Punkte) bzw. nur der letzte Punkt
            "jacobi": (jacobian[:, :, senders].sum(axis=3) if self.kind == "bahn"
                       else jacobian[:, :, senders][:, :, :, -1]),
            "gewicht": (np.full((base.shape[1], len(senders)), np.nan, np.float32) if weights is None
                        else weights.cpu().numpy()[:, target][:, senders].astype(np.float32)),
            "waende": walls.segments[0].numpy(), "waende_gueltig": walls.valid[0].numpy(),
            "richtungen": self.directions, "verschiebungen_m": np.array(self.shifts),
            "grundlauf_abweichung_m": np.array(gap), "null_m": result["null_m"], "sekunden": np.array(seconds),
        }
        meta["abgleich"] = self.compare(output, name, index)
        output["meta"] = np.array(json.dumps(meta))
        return output

    def compare(self, output: dict[str, np.ndarray], name: str, index: int) -> dict | None:
        """Größte Abweichung (m) zu einem Lauf im Format von H6 bei t+1 (z. B. Probelauf), falls er die Szene hat."""
        if not self.args.referenz:
            return None
        folder = Path(self.args.referenz)
        folder = folder if folder.is_absolute() else ROOT / folder
        path = folder / "teile" / name / f"szene_{index:04d}.npz"
        if not path.is_file():
            return None
        with np.load(path) as file:
            old = {key: file[key] for key in ("ziel_id", "sender_id", "schub", "weg")}
        if json.loads((folder / "lauf.json").read_text(encoding="utf-8")).get("verschiebungsart", "bahn") != self.kind:
            return None  # andere Art zu schieben: nichts zu vergleichen
        old_directions = np.asarray(json.loads((folder / "lauf.json").read_text(encoding="utf-8"))["richtungen"])
        old_shifts = np.asarray(json.loads((folder / "lauf.json").read_text(encoding="utf-8"))["verschiebungen_m"])
        slots = np.flatnonzero(old["ziel_id"] == self.person)
        if len(slots) != 1:
            return None
        slot, worst, compared = int(slots[0]), 0.0, 0
        for sender, person in enumerate(output["sender_id"]):
            match = np.flatnonzero(old["sender_id"] == person)
            if not len(match):
                continue
            worst = max(worst, float(np.nanmax(np.abs(output["weg"][sender] - old["weg"][slot, match[0]]))))
            for direction, vector in enumerate(self.directions):
                rows = np.flatnonzero(np.all(np.isclose(old_directions, vector), axis=1))
                for level, shift in enumerate(self.shifts):
                    levels = np.flatnonzero(np.isclose(old_shifts, shift))
                    if len(rows) and len(levels):
                        difference = output["schub"][sender, direction, level] - old["schub"][slot, match[0], rows[0], levels[0]]
                        worst = max(worst, float(np.nanmax(np.abs(difference))))
                        compared += 1
        return {"abweichung_m": worst, "schuebe": compared, "lauf": str(path.relative_to(ROOT))}


def write_stamp(roses: SceneRoses, output: Path) -> None:
    stamp_file = output / "lauf.json"
    output.mkdir(parents=True, exist_ok=True)
    if stamp_file.exists():
        if json.loads(stamp_file.read_text(encoding="utf-8"))["stamp_id"] != roses.stamp_id:
            raise SystemExit(f"{stamp_file} gehört zu anderen Einstellungen; anderen Ausgabeordner wählen")
        return
    temporary = stamp_file.with_suffix(f".{np.random.default_rng().integers(1 << 30)}.tmp")
    temporary.write_text(json.dumps({"stamp_id": roses.stamp_id, **roses.stamp}, indent=2, ensure_ascii=False),
                         encoding="utf-8")
    temporary.replace(stamp_file)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Nachbarrosen einer Zielperson über mehrere Zeitschritte (nur val).")
    parser.add_argument("--vorschlaege", type=int, nargs="?", const=15, metavar="ANZAHL",
                        help="nur Zielpersonen vorschlagen, die ganz im Gang bleiben (Standard 15), dann Ende")
    parser.add_argument("--bilder", type=int, default=10, help="mit --vorschlaege: so viele Szenen lang im Gang")
    parser.add_argument("--rand", type=float, default=0.5, help="mit --vorschlaege: Anker so weit (m) vor dem Gangende")
    parser.add_argument("--modelle", nargs="+", help=f"aus: {', '.join(MODELS[:-1])}")
    parser.add_argument("--szene", type=int, help="Datensatzindex, um den herum gerechnet wird")
    parser.add_argument("--sender", choices=("alle", "h6"), default="alle",
                        help="wer geschoben wird: alle Personen mit Anker (Standard) oder nur die H6-Nachbarn")
    parser.add_argument("--ziel-id", type=int, help="Personennummer der Zielperson (ohne: am längsten beobachtete)")
    parser.add_argument("--von", type=int, help="erste Szene (Standard: so früh, wie Z voll beobachtet ist)")
    parser.add_argument("--bis", type=int, help="letzte Szene (Standard: so spät, wie Z voll beobachtet ist)")
    parser.add_argument("--nur", type=int, nargs="+",
                        help="nur diese Szenen rechnen, in dieser Reihenfolge (zum Aufteilen auf mehrere Prozesse)")
    parser.add_argument("--max-bilder", type=int, default=40)
    parser.add_argument("--richtungen", type=int, default=24, help="Schubrichtungen gleichmäßig um den Kreis")
    parser.add_argument("--verschiebungen", type=float, nargs="+", default=list(SHIFTS_M),
                        help="feste Radien in Metern für jeden Nachbarn und jede Richtung (z. B. 0.01 0.10 0.30)")
    parser.add_argument("--naechste", type=int, default=6, help="nächste Nachbarn (wie H6)")
    parser.add_argument("--rauschen", choices=("fest", "szene"), default="fest")
    parser.add_argument("--verschiebungsart", choices=SHIFT_KINDS, default="bahn",
                        help="bahn: ganze beobachtete Bahn starr; punkt: nur der letzte beobachtete Punkt (27.11.)")
    parser.add_argument("--bezug", type=int, help="Szene, deren Zukunft und Rauschen gelten (Standard: --szene)")
    parser.add_argument("--output-dir", help="Standard: outputs/abschluss_20261115/rosen_szene_<szene>")
    parser.add_argument("--referenz", default=DEFAULT_REFERENCE, help="Lauf im Format H6 t+1 zum Abgleich ('' = aus)")
    parser.add_argument("--num-threads", type=int, default=1)
    args = parser.parse_args(argv)
    if args.vorschlaege is not None:
        settings = DataSettings()
        found = suggestions(raw_val_scenes(), wall_bands(), args.bilder, args.rand, float(settings.dt))
        print(f"{len(found)} Zielpersonen bleiben {args.bilder} Szenen lang ganz im Gang (Regeln im Kopf von "
              f"rose_scene_run.py); die besten {min(args.vorschlaege, len(found))}:")
        print(f"  {'Szenen':>9s} {'Person':>6s} {'Aufnahme':16s} {'Tempo':>6s} {'bis 2,5 m':>9s} {'entgegen':>8s} "
              f"{'voraus':>6s} {'x Anker':>15s} {'Personen':>8s}")
        for entry in found[:args.vorschlaege]:
            print(f"  {entry['start']:4d}–{entry['bis']:<4d} {entry['person']:6d} {entry['aufnahme']:16s} "
                  f"{entry['tempo_mps']:6.2f} {entry['nah']:9.1f} {entry['entgegen']:8.1f} {entry['voraus']:6.1f} "
                  f"{entry['x_von']:6.2f} → {entry['x_bis']:5.2f} {entry['personen']:8d}")
        return
    if not args.modelle or args.szene is None:
        parser.error("--modelle und --szene sind nötig (oder --vorschlaege)")
    if args.richtungen < 1:
        parser.error("--richtungen muss positiv sein")
    shifts = np.asarray(args.verschiebungen)
    if not (np.isfinite(shifts) & (shifts > 0)).all() or len(np.unique(shifts)) != len(shifts):
        parser.error("--verschiebungen erwartet unterschiedliche, endliche Radien größer als null (Meter)")
    if "spdiff" in args.modelle:
        raise SystemExit("SPDiff ist hier zu teuer; bitte ohne SPDiff")
    torch.set_num_threads(args.num_threads)
    began = time.perf_counter()
    scenes = raw_val_scenes()
    person = args.ziel_id if args.ziel_id is not None else choose_target(scenes, args.szene, args.max_bilder)
    first, last = window(scenes, args.szene, person, args.max_bilder)
    first, last = max(first, args.von if args.von is not None else first), min(last, args.bis if args.bis is not None else last)
    roses = SceneRoses(args, scenes, first, last, person)
    output = Path(args.output_dir or f"outputs/abschluss_20261115/rosen_szene_{args.szene}")
    output = output if output.is_absolute() else ROOT / output
    write_stamp(roses, output)
    label = f"[{'+'.join(roses.names)}]"
    print(f"{label} Zielperson {person}, Szenen {first}–{last} ({last - first + 1} Bilder), Bezug {roses.reference}, "
          f"Rauschen {args.rauschen}; geladen in {time.perf_counter() - began:.0f} s", flush=True)
    for name in roses.names:
        folder = output / "teile" / name
        folder.mkdir(parents=True, exist_ok=True)
        roses.prepare(name)
        numbers = args.nur if args.nur else range(first, last + 1)
        if any(not first <= number <= last for number in numbers):
            raise SystemExit(f"--nur muss in {first}–{last} liegen")
        for number in numbers:
            path = folder / f"bild_{number:04d}.npz"
            if path.exists():
                continue
            started = time.perf_counter()
            result = roses.frame(number, name)
            temporary = path.with_suffix(f".{os.getpid()}.tmp.npz")  # je Prozess eigen, falls zwei dasselbe Bild rechnen
            np.savez_compressed(temporary, **result)
            temporary.replace(path)
            check = json.loads(str(result["meta"]))["abgleich"]
            note = "" if not check else f"; Abgleich mit {check['lauf']}: {1e6 * check['abweichung_m']:.1f} µm"
            print(f"{label} {name} Szene {number}: {len(result['sender'])} Nachbarn in "
                  f"{time.perf_counter() - started:.1f} s{note}", flush=True)
        print(f"{label} {name} fertig", flush=True)


if __name__ == "__main__":
    main()
