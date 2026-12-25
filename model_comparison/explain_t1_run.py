"""H6 bei t+1: Wie antwortet die Zielperson im nächsten Schritt, wenn ein Nachbar verschoben oder weggelassen wird?

    .venv/bin/python -m model_comparison.explain_t1_run --modelle student gru agent_s42
    .venv/bin/python -m model_comparison.explain_t1_run --modelle gru --nur-stempel     # nur lauf.json

Festlegung vom 19.11.2026: Ausgewertet wird die Antwort im nächsten Schritt (t+1, nach 0,4 s). Nur dort
beantworten alle Modelle dieselbe Frage; die Agenten-Policy sagt nur den nächsten Schritt voraus, MoFlow alle
zwölf Punkte auf einmal. Gespeichert wird trotzdem die ganze vorhergesagte Bahn, damit t+12 (Ausblick) später
ohne neuen Lauf geht. Es wird nichts trainiert; alle Gewichte bleiben, wie sie sind. Gerechnet wird nur auf val.

Was gleich bleibt wie im H6-Hauptlauf (``explain_run``, Ordner ``erklaerung/``)
------------------------------------------------------------------------------
Dieselben Szenen (jede 6. val-Szene), dieselben Zielpersonen und Sender, dieselbe feste Zukunft k und dasselbe
Rauschen (Modell-Seed 42 + Datensatzindex). Die Auswahl kommt aus derselben Funktion
(``explain_run.Explainer.selection``). Die Ergebnisse lassen sich deshalb Fall für Fall mit dem alten Lauf
vergleichen: Bei +x und +y um 1, 10 und 30 cm müssen Endpunkt und Mittelpunkt der Bahn genau die alten Werte
ergeben, ebenso Weglassen und Grundlauf. ``--referenz`` vergleicht das je Szene und schreibt die größte
Abweichung in die Datei; mit ``--streng`` bricht der Lauf ab, wenn sie über ``REFERENCE_TOLERANCE_M`` liegt.

Was neu ist
-----------
* **Schübe:** die ganze beobachtete Bahn des Nachbarn, starr (er steht woanders, geht aber gleich), in fünf
  Richtungen: +x, −x, +y, −y und schräg (+x+y)/√2; mit ``--richtungen 6`` auch die andere Schräge (−x+y)/√2.
  Je Richtung 1, 10 und 30 cm. Aus den fünf Richtungen folgen je Schubweite genau die Jacobi-Matrix und die
  beiden Hesse-Matrizen der Antwort (zweite Ordnung); die sechste prüft diese Näherung.
* **Nachbarrose (25.11.):** ``--richtungen 24`` schiebt in 24 Richtungen im Weltsystem (alle 15°, ab +x; die fünf
  Richtungen oben sind dabei), zusammen mit ``--verschiebungen 0.1 0.3 0.5`` (Entscheidung vom 24.11.:
  10, 30 und 50 cm, Antwort bei t+1). Die Achse N→Z kommt erst in der Auswertung dazu; ebenso die Prüfung, welche
  Richtungen gültig sind (niemand landet in einem anderen oder in der Wand). Gerechnet werden alle Richtungen.
* **Nur letzter Punkt (27.11.):** ``--verschiebungsart punkt`` verschiebt nur den letzten beobachteten Punkt des
  Nachbarn (seinen Anker); die sieben Punkte davor bleiben echt. Entscheidung vom 27.11.: Nur so bleibt
  die beobachtete Vergangenheit aller Personen echt (hätte N von Anfang an woanders gestanden, wäre auch Z anders
  gegangen). Damit ändern sich Ort und letzter Schritt von N zugleich (30 cm Schub = 0,75 m/s mehr im letzten
  Schritt). Gerechnet wie die Art „punkt“ im H6-Hauptlauf; ``--referenz`` vergleicht dann mit dessen Punkt-Schüben.
  Der passende Gradient ist die Spalte des letzten Punkts in ``jacobi`` (``jacobi[..., -1, :]``), nicht die Summe.
  Eine andere Art braucht einen eigenen Ausgabeordner (anderer Stempel).
* **Weglassen:** der Nachbar wird aus allen Masken genommen, wie bisher.
* **Gradient:** Ableitung des nächsten Punkts der Zielperson (x, y) nach jedem beobachteten Punkt jeder
  Person, mit Autograd durch den ganzen Vorhersageweg.
* **Gewicht:** das Mischgewicht des Modells je Vorhersageschritt, wie bisher (t+1 ist der erste Schritt).

Ergebnis: je Modell und Szene eine Datei ``teile/<modell>/szene_<index>.npz``. Vorhandene Dateien werden
übersprungen, ein abgebrochener Lauf lässt sich also einfach neu starten. ``--teil i/n`` verteilt die Szenen
nach Größe (die größte zuerst, reihum), damit alle Teile etwa gleich lange rechnen.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import simple_social_step  # noqa: F401  richtet den Importpfad auf moflow_official ein
from model_comparison import explain_run, thinning_run
from model_comparison.explain_run import (BASE_TOLERANCE_M, MODELS, SEED, SHIFT_KINDS, AgentAdapter, EgoFlowAdapter,
                                          GruAdapter, MoFlowAdapter, SpdiffAdapter)
from model_comparison.thinning_run import MODEL_SEED, SUITE_KEYS
from simple_social_step import ROOT

FORMAT = "explain_t1/v1"
SHIFTS_M = (0.01, 0.1, 0.3)  # 1, 10 und 30 cm (Plan vom 19.11.)
_DIAGONAL = 1.0 / np.sqrt(2.0)
_ROSE = np.radians(15.0 * np.arange(24))  # Nachbarrose: alle 15°, ab +x gegen den Uhrzeigersinn
DIRECTIONS = {  # Schubrichtungen im Weltsystem (x = Gangrichtung im Korridor, y = quer)
    5: np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0], [_DIAGONAL, _DIAGONAL]]),
    6: np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0], [_DIAGONAL, _DIAGONAL], [-_DIAGONAL, _DIAGONAL]]),
    # auf 12 Stellen gerundet (+ 0.0 macht aus −0,0 eine 0): gleicher Stempel auf jedem Rechner
    24: np.round(np.stack([np.cos(_ROSE), np.sin(_ROSE)], axis=1), 12) + 0.0,
}
REFERENCE_TOLERANCE_M = 1e-4  # wie BASE_TOLERANCE_M; float32 auf anderem Prozessor liegt bei etwa 1e-5 m


def machine() -> str:
    """Rechnertyp für die Protokolle (nicht im Stempel: der muss auf allen Rechnern gleich sein)."""
    name = platform.processor() or platform.machine()
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                name = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return f"{platform.system()} {name}, torch {torch.__version__}"


def assign(persons: list[int], part: int, parts: int) -> list[int]:
    """Szenennummern für Teil ``part`` von ``parts``: nach Personenzahl absteigend sortiert, dann reihum."""
    order = sorted(range(len(persons)), key=lambda number: (-persons[number], number))
    return order[part::parts]


# Rechnen ---------------------------------------------------------------------------------------

def gradients_t1(adapter, position0: torch.Tensor, targets: np.ndarray):
    """Grundlauf mit Gradient: Bahnen [A,F,2], Gewichte [F,i,j] und J [Ziel, Δx/Δy, Person, Punkt, x/y] für t+1."""
    position = position0.clone().requires_grad_(True)
    with torch.enable_grad():
        trajectory, weights = adapter.run(position, None)
        step = trajectory[0][:, 0]  # nächster Punkt jeder Person [A,2]
        jacobian = np.zeros((len(targets), 2, *position0.shape[1:]), np.float32)
        for slot, row in enumerate(targets):
            for coordinate in range(2):
                grad = torch.autograd.grad(step[int(row), coordinate], position, retain_graph=True)[0]
                jacobian[slot, coordinate] = grad[0].cpu().numpy()
    return trajectory[0].detach(), None if weights is None else weights[0].detach(), jacobian


@torch.no_grad()
def interventions(adapter, position0: torch.Tensor, base: torch.Tensor, targets: np.ndarray, senders: np.ndarray,
                  directions: np.ndarray, shifts: tuple[float, ...], kind: str = "bahn") -> dict[str, np.ndarray]:
    """Weglassen und Verschieben jedes Senders; Änderung der ganzen Zielbahnen gegen Zeile 0 desselben Stapels.

    ``kind``: „bahn“ = alle beobachteten Punkte um denselben Vektor (starr), „punkt“ = nur der letzte (der Anker).
    ``weg`` [Ziel, Sender, Schritt, x/y], ``schub`` [Ziel, Sender, Richtung, Weite, Schritt, x/y] in Metern.
    """
    if kind not in SHIFT_KINDS:
        raise ValueError(f"Verschiebungsart {kind!r}; möglich: {', '.join(SHIFT_KINDS)}")
    agents, horizon = position0.shape[1], base.shape[1]
    plan = [(sender, None, None) for sender in range(len(senders))]
    plan += [(sender, direction, level) for sender in range(len(senders)) for direction in range(len(directions))
             for level in range(len(shifts))]
    chunk = int(max(2, min(96, adapter.budget // max(agents * agents, 1))))
    target_rows = torch.as_tensor(targets, dtype=torch.long)
    size = (len(targets), len(senders))
    out = {"weg": np.full((*size, horizon, 2), np.nan, np.float32),
           "schub": np.full((*size, len(directions), len(shifts), horizon, 2), np.nan, np.float32)}
    null = 0.0
    for start in range(0, len(plan), chunk - 1):
        part = plan[start:start + chunk - 1]
        position = position0.expand(len(part) + 1, -1, -1, -1).clone()
        off = torch.zeros((len(part) + 1, agents), dtype=torch.bool)
        for row, (sender, direction, level) in enumerate(part, start=1):
            person = int(senders[sender])
            if direction is None:
                off[row, person] = True
                continue
            step = torch.as_tensor(directions[direction] * shifts[level], dtype=position.dtype)
            if kind == "bahn":
                position[row, person] += step
            else:
                position[row, person, -1] += step
        trajectory, _ = adapter.run(position, off)
        null = max(null, float((trajectory[0] - base).abs().max()))
        delta = (trajectory[1:, target_rows] - trajectory[:1, target_rows]).double().cpu().numpy()  # [n,Z,F,2]
        for row, (sender, direction, level) in enumerate(part):
            if direction is None:
                out["weg"][:, sender] = delta[row]
            else:
                out["schub"][:, sender, direction, level] = delta[row]
    own = targets[:, None] == senders[None]  # die Zielperson selbst: kein Nachbar
    for value in out.values():
        value[own] = np.nan
    out["null_m"] = np.array(null)
    return out


def reference_gaps(new: dict[str, np.ndarray], meta: dict, directions: np.ndarray, shifts: tuple[float, ...],
                   old_path: Path, old_stamp: dict, kind: str = "bahn") -> dict[str, float]:
    """Größte Abweichung zum alten H6-Lauf in Metern, auf allem, was beide Läufe rechnen (bei t+12 und im Mittel).

    Die Schübe werden mit derselben Verschiebungsart des alten Laufs verglichen (``kind``: „bahn“ oder „punkt“).
    """
    with np.load(old_path) as file:
        old = {key: file[key] for key in file.files}
    old_meta = json.loads(str(old["meta"]))
    if old_meta["leer"] or meta["leer"]:
        if old_meta["leer"] != meta["leer"]:
            raise ValueError(f"Szene {meta['index']}: im alten Lauf {'leer' if old_meta['leer'] else 'nicht leer'}")
        return {"paare": 0}
    for key in ("ziel_id", "sender_id"):
        if not np.array_equal(old[key], new[key]):
            raise ValueError(f"Szene {meta['index']}: {key} weicht vom alten Lauf ab")
    for key in ("zukunft", "modell_seed"):
        if old_meta[key] != meta[key]:
            raise ValueError(f"Szene {meta['index']}: {key} {meta[key]} statt {old_meta[key]} wie im alten Lauf")

    def gap(first: np.ndarray, second: np.ndarray) -> float:
        first, second = first.astype(np.float64), second.astype(np.float64)
        if not np.array_equal(np.isnan(first), np.isnan(second)):
            raise ValueError(f"Szene {meta['index']}: fehlende Werte liegen anders als im alten Lauf")
        return float(np.nanmax(np.abs(first - second))) if np.isfinite(first).any() else 0.0

    result = {"bahn_m": gap(new["bahn"], old["bahn"]),
              "weg_m": max(gap(new["weg"][..., -1, :], old["weg_ende"]), gap(new["weg"].mean(-2), old["weg_mittel"]))}
    column = old_stamp["verschiebungsarten"].index(kind)  # Spalte dieser Art im alten Lauf
    old_directions, old_shifts = np.asarray(old_stamp["richtungen"]), np.asarray(old_stamp["verschiebungen_m"])
    worst, compared = 0.0, 0
    for direction, vector in enumerate(directions):
        matches = np.flatnonzero(np.all(np.isclose(old_directions, vector), axis=1))
        for level, shift in enumerate(shifts):
            levels = np.flatnonzero(np.isclose(old_shifts, shift))
            if not len(matches) or not len(levels):
                continue
            moved = new["schub"][:, :, direction, level]
            worst = max(worst, gap(moved[..., -1, :], old["schub_ende"][:, :, column, matches[0], levels[0]]),
                        gap(moved.mean(-2), old["schub_mittel"][:, :, column, matches[0], levels[0]]))
            compared += 1
    if not compared:
        raise ValueError("Keine gemeinsamen Schübe mit dem alten Lauf")
    result.update({"schub_m": worst, "schuebe": compared, "paare": int(np.isfinite(new["abstand_m"]).sum())})
    return result


class Explainer(explain_run.Explainer):
    """Wie ``explain_run.Explainer`` (dieselbe Auswahl, derselbe Modell-Seed), aber mit Ausgabe t+1."""

    def __init__(self, args):
        names = [name for name in MODELS if name in args.modelle]
        if not names or len(names) != len(args.modelle):
            raise SystemExit(f"Unbekanntes Modell; möglich: {', '.join(MODELS)}")
        if "spdiff" in names and len(names) > 1:
            raise SystemExit("SPDiff bitte in einem eigenen Prozess rechnen")
        ego = [name for name in names if name in thinning_run.EGO_FLOW]
        if ego and len(ego) != len(names):
            raise SystemExit("Ego-Agenten (agent_flow) bitte in einem eigenen Prozess rechnen")
        # Die geerbte Auswahl fragt nach der Variante; dieser Lauf rechnet nur den Hauptlauf (Variante 0).
        self.args, self.names = SimpleNamespace(**dict(vars(args), variante=0)), names
        self.directions, self.shifts = DIRECTIONS[args.richtungen], tuple(float(value) for value in args.verschiebungen)
        self.kind = getattr(args, "verschiebungsart", "bahn")  # rose_scene_run und gru_gate_check: immer starr
        if self.kind not in SHIFT_KINDS:
            raise SystemExit(f"Verschiebungsart {self.kind!r}; möglich: {', '.join(SHIFT_KINDS)}")
        device = getattr(args, "device", "cpu")  # andere Aufrufer (rose_scene_run, gru_gate_check): immer CPU
        if device != "cpu" and names != ["spdiff"]:
            raise SystemExit("Ein anderes Gerät als die CPU gilt nur für SPDiff allein")
        group = "spdiff" if names == ["spdiff"] else "ego_flow" if ego else "schnell"
        self.runner = runner = thinning_run.Runner(SimpleNamespace(
            gruppe=group, modelle=names, stride=args.stride,
            max_szenen=args.max_szenen, stufen=[0.0], ziehungen=[1], nur_stempel=args.nur_stempel, device=device))
        horizon = runner.settings.future_frames
        self.adapters = {}
        for name in names:
            if name in runner.agents:
                self.adapters[name] = AgentAdapter(runner.agents[name], runner.bands, horizon)
                continue
            if name in runner.agent_flows:  # nur t+1: der erste Schritt hängt nicht von den späteren ab
                self.adapters[name] = EgoFlowAdapter(runner.agent_flows[name], runner.bands, 1)
                continue
            model = runner.suite.models[SUITE_KEYS[name]]
            if name == "gru":
                self.adapters[name] = GruAdapter(model.handle, horizon)
            elif name == "spdiff":
                self.adapters[name] = SpdiffAdapter(model.handle, runner.spdiff_options(0), horizon)
            else:
                self.adapters[name] = MoFlowAdapter(model.handle, model.kind, SUITE_KEYS[name], horizon)
        for adapter in self.adapters.values():  # abgeleitet wird nur nach den Eingaben, nie nach den Gewichten
            network = adapter.runtime.model if isinstance(adapter, MoFlowAdapter) else adapter.model
            network.requires_grad_(False)
        self.stamp = {
            "format": FORMAT, "ausgabe": "t+1", "stride": args.stride, "max_ziele": args.max_ziele,
            "naechste": args.naechste, "verschiebungen_m": list(self.shifts), "richtungen": self.directions.tolist(),
            "verschiebungsart": self.kind, "seed": SEED, "variante": 0, "model_seed": MODEL_SEED,
            "szenen": runner.layout.fingerprint(), "indizes": runner.indices,
            "daten_sha256": runner.stamp["daten_sha256"], "kontakt_m": runner.contact_m,
        }
        self.stamp_id = hashlib.sha256(json.dumps(self.stamp, sort_keys=True).encode()).hexdigest()[:16]
        self.reference, self.reference_stamp = None, None
        if args.referenz:
            folder = Path(args.referenz)
            folder = folder if folder.is_absolute() else ROOT / folder
            if (folder / "lauf.json").is_file():
                self.reference = folder
                self.reference_stamp = json.loads((folder / "lauf.json").read_text(encoding="utf-8"))
                # Die Auswahl einer Szene hängt nur an diesen Einstellungen, nicht an der Szenenliste.
                same = {key: self.reference_stamp.get(key) == self.stamp[key]
                        for key in ("max_ziele", "naechste", "seed", "variante", "model_seed", "daten_sha256",
                                    "kontakt_m")}
                if not all(same.values()):
                    raise SystemExit(f"Alter Lauf {folder} hat andere Einstellungen: "
                                     f"{[key for key, value in same.items() if not value]}")
            elif args.streng:
                raise SystemExit(f"--streng braucht den alten Lauf, {folder / 'lauf.json'} fehlt")

    def scene(self, number: int, name: str) -> dict[str, np.ndarray]:
        runner, adapter = self.runner, self.adapters[name]
        index, item, ids, anchor, future, targets, senders, distance, rank, encounter = self.selection(number)
        meta = {"stamp": self.stamp_id, "modell": name, "index": index, "aufnahme": str(item["recording_name"]),
                "start_frame": int(runner.layout.scenes[number]["start_frame"]), "personen": int(len(ids)),
                "zukunft": future, "variante": 0, "modell_seed": self.model_seed(index),
                "leer": len(targets) == 0 or len(senders) == 0,
                "checkpoint": runner.stamp["checkpoints"][name], "rechner": machine()}
        if runner.device.type != "cpu":  # nur dann, damit CPU-Läufe ihre Dateien unverändert behalten
            meta["geraet"] = str(runner.device)
        output: dict[str, np.ndarray] = {}
        if not meta["leer"]:
            seed, memory = self.model_seed(index), {}
            batches = runner.batches(index, ids)
            official = runner.predict(name, batches, seed, None, memory)  # [K,A,F,2], der normale Vorhersageweg
            k = future if official.shape[0] > 1 else 0
            position0 = adapter.setup(batches, memory.get(name), seed, k, str(item["recording_name"]))
            began = time.perf_counter()
            base, weights, jacobian = gradients_t1(adapter, position0, targets)
            seconds = [time.perf_counter() - began]
            # Ego-Agent: nur die ersten Schritte (t+1); bei allen anderen Modellen ist das die ganze Bahn
            gap = float(np.abs(base.double().cpu().numpy() - official[k][:, :base.shape[1]]).max())
            if gap > BASE_TOLERANCE_M:
                raise ValueError(f"{name}, Szene {index}: Grundlauf weicht um {gap:.2e} m von der normalen Vorhersage ab")
            began = time.perf_counter()
            result = interventions(adapter, position0, base, targets, senders, self.directions, self.shifts, self.kind)
            seconds.append(time.perf_counter() - began)
            observed = item["past_traj_original_scale"][..., :2].double().numpy()
            valid = item["past_valid_mask"].numpy().astype(bool)
            output = {
                "ziel": targets, "sender": senders, "ziel_id": ids[targets], "sender_id": ids[senders],
                "abstand_m": np.where(targets[:, None] == senders[None], np.nan, distance), "rang": rank,
                "begegnung": encounter, "sender_punkte": valid[senders].sum(1),
                "jacobi": jacobian[:, :, senders],  # [Ziel, Δx/Δy bei t+1, Sender, Punkt, x/y]
                "bahn": base.cpu().numpy()[targets].astype(np.float32), "anker": anchor[targets],
                "beobachtet": observed.astype(np.float32), "gueltig": valid,  # alle Personen [A,P,2] und [A,P]
                "grundlauf_abweichung_m": np.array(gap), "sekunden": np.array(seconds),
                "gewicht": (np.full((len(targets), len(senders), base.shape[1]), np.nan, np.float32) if weights is None
                            else weights.cpu().numpy()[:, targets][:, :, senders].transpose(1, 2, 0).astype(np.float32)),
                **result,
            }
        if self.reference is not None:
            old = self.reference / "teile" / name / f"szene_{index:04d}.npz"
            if old.is_file():
                meta["abgleich"] = reference_gaps(output, meta, self.directions, self.shifts, old, self.reference_stamp,
                                                  self.kind)
                worst = max((value for key, value in meta["abgleich"].items() if key.endswith("_m")), default=0.0)
                if self.args.streng and worst > REFERENCE_TOLERANCE_M:
                    raise ValueError(f"{name}, Szene {index}: weicht um {worst:.2e} m vom alten Lauf ab "
                                     f"({json.dumps(meta['abgleich'])})")
            elif self.args.streng:
                raise ValueError(f"--streng: {old} fehlt")
        output["meta"] = np.array(json.dumps(meta))
        return output


def write_stamp(explainer: Explainer, output: Path) -> str:
    """lauf.json schreiben oder gegen den vorhandenen prüfen; gibt „neu“ oder „vorhanden“ zurück."""
    stamp_file = output / "lauf.json"
    output.mkdir(parents=True, exist_ok=True)
    if stamp_file.exists():
        if json.loads(stamp_file.read_text(encoding="utf-8"))["stamp_id"] != explainer.stamp_id:
            raise SystemExit(f"{stamp_file} gehört zu einem Lauf mit anderen Einstellungen; anderen Ausgabeordner wählen")
        return "vorhanden"
    temporary = stamp_file.with_suffix(f".{np.random.default_rng().integers(1 << 30)}.tmp")
    temporary.write_text(json.dumps({"stamp_id": explainer.stamp_id, **explainer.stamp}, indent=2, ensure_ascii=False),
                         encoding="utf-8")
    temporary.replace(stamp_file)
    return "neu"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="H6 bei t+1: Gradient und Gewicht gegen Schieben und Weglassen (nur val).")
    parser.add_argument("--modelle", nargs="+", required=True, help=f"aus: {', '.join(MODELS)}")
    parser.add_argument("--output-dir", default="outputs/abschluss_20261115/erklaerung_t1")
    parser.add_argument("--stride", type=int, default=6, help="jede n-te val-Szene (wie der H6-Hauptlauf)")
    parser.add_argument("--max-ziele", type=int, default=12, help="Zielpersonen je Szene (wie der H6-Hauptlauf)")
    parser.add_argument("--naechste", type=int, default=6, help="nächste Nachbarn je Zielperson (wie der H6-Hauptlauf)")
    parser.add_argument("--verschiebungen", type=float, nargs="+", default=list(SHIFTS_M), help="in Metern")
    parser.add_argument("--richtungen", type=int, choices=sorted(DIRECTIONS), default=5,
                        help="5: ±x, ±y, schräg; 6: dazu die andere Schräge (prüft die Näherung zweiter Ordnung); "
                             "24: Nachbarrose, alle 15°")
    parser.add_argument("--verschiebungsart", choices=SHIFT_KINDS, default="bahn",
                        help="bahn: ganze beobachtete Bahn starr; punkt: nur der letzte beobachtete Punkt (27.11.)")
    parser.add_argument("--teil", default="0/1", help="i/n: dieser Prozess rechnet den i-ten von n Teilen")
    parser.add_argument("--szenen", type=int, nargs="+", help="nur diese Datensatzindizes (Probe)")
    parser.add_argument("--max-szenen", type=int, help="nur die ersten Szenen (Probelauf; anderer Stempel)")
    parser.add_argument("--referenz", default="outputs/abschluss_20261115/erklaerung",
                        help="alter H6-Lauf zum Abgleich ('' = aus)")
    parser.add_argument("--streng", action="store_true", help="abbrechen, wenn der Abgleich über der Toleranz liegt")
    parser.add_argument("--pruefen", type=int, default=1, help="Zahl der Szenen mit Gegenprobe Maske gegen Streichen")
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--nur-stempel", action="store_true", help="nur lauf.json schreiben oder prüfen, nichts rechnen")
    parser.add_argument("--device", default="cpu",
                        help="cpu (Standard), cuda oder mps; anderes als cpu nur für SPDiff allein (03.12.2026). Nicht im "
                             "Stempel; steht in meta['geraet'] jeder Szene")
    args = parser.parse_args(argv)
    part, parts = (int(value) for value in args.teil.split("/"))
    if not 0 <= part < parts:
        raise SystemExit("--teil i/n braucht 0 <= i < n")
    if args.device != "cpu" and args.modelle != ["spdiff"]:
        raise SystemExit("--device gilt nur für SPDiff allein (die anderen Modelle rechnen auf der CPU)")
    if args.device.startswith("cuda"):  # volle float32-Genauigkeit, keine TF32-Abkürzung (wie thinning_run)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(args.num_threads)
    began = time.perf_counter()
    explainer = Explainer(args)
    output = Path(args.output_dir)
    output = output if output.is_absolute() else ROOT / output
    state = write_stamp(explainer, output)
    if args.nur_stempel:
        print(f"lauf.json: Stempel {explainer.stamp_id} ({state}) in {output}", flush=True)
        return
    runner = explainer.runner
    persons = [int(runner.layout.scenes[number]["personen"]) for number in range(len(runner.indices))]
    numbers = assign(persons, part, parts)
    if args.szenen:
        missing = sorted(set(args.szenen) - set(runner.indices))
        if missing:
            raise SystemExit(f"Szenen {missing} gehören nicht zum Lauf")
        numbers = [number for number in numbers if runner.indices[number] in args.szenen]
    label = f"[{'+'.join(explainer.names)} {args.teil}]"
    print(f"{label} {len(numbers)} Szenen, Modelle geladen in {time.perf_counter() - began:.0f} s, {machine()}",
          flush=True)
    for name in explainer.names:
        folder = output / "teile" / name
        folder.mkdir(parents=True, exist_ok=True)
        if args.pruefen and numbers:
            checks = output / "pruefungen"
            checks.mkdir(exist_ok=True)
            middle = np.median([persons[number] for number in numbers])
            for number in sorted(numbers, key=lambda value: (abs(persons[value] - middle), value))[:args.pruefen]:
                result = explainer.check(int(number), name)
                index = runner.indices[number]
                print(f"{label} {name} Gegenprobe Szene {index}: {json.dumps(result)}", flush=True)
                (checks / f"{name}_szene_{index:04d}.json").write_text(json.dumps(
                    {"modell": name, "szene": index, "teil": args.teil, "rechner": machine(), **result}, indent=1),
                    encoding="utf-8")
        done = 0
        for number in numbers:
            index = runner.indices[number]
            path = folder / f"szene_{index:04d}.npz"
            if path.exists():
                continue
            started = time.perf_counter()
            result = explainer.scene(number, name)
            temporary = path.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, **result)
            temporary.replace(path)
            done += 1
            check = json.loads(str(result["meta"])).get("abgleich")
            note = "" if not check or not check.get("paare") else (
                f"; alter Lauf: Bahn {1e6 * check['bahn_m']:.1f} µm, Weglassen {1e6 * check['weg_m']:.1f} µm, "
                f"Schub {1e6 * check['schub_m']:.1f} µm")
            print(f"{label} {name} Szene {index} in {time.perf_counter() - started:.1f} s{note}; "
                  f"seit Start {(time.perf_counter() - began) / 60:.1f} min", flush=True)
        print(f"{label} {name} fertig: {done} Szenen neu gerechnet", flush=True)


if __name__ == "__main__":
    main()
