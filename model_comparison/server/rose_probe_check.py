"""Probeszene der Nachbarrose vom Server gegen dieselbe Szene aus einem lokalen Lauf vergleichen (t+1-Format).

    python -m model_comparison.server.rose_probe_check \
        --referenz outputs/abschluss_20261115/nachbarrose_t1_punkt_spdiff_referenz \
        --probe outputs/abschluss_20261115/nachbarrose_t1_punkt --modell spdiff --szene 12

Für Modelle ohne alten H6-Lauf (SPDiff): Der Job ``nachbarrose_t1.job`` rechnet mit ``ROSE_PROBE_REFERENZ`` die
Probeszene ohne ``--streng`` und ruft danach dieses Skript. Auswahl (Ziele, Sender, Zukunft, Modell-Seed) und Eingaben
hängen nur an Szene und Stempel, das Rauschen nur am Seed der Szene; auf einem anderen Gerät müssen also dieselben
Fälle mit denselben Werten herauskommen, bis auf Rechenungenauigkeit. Geprüft wird:

* gleicher Laufstempel, gleiches Modell, gleicher Checkpoint (SHA-256), gleiche Zukunft und gleicher Modell-Seed;
* Auswahl und Eingaben genau gleich (Ziele, Sender, Ränge, Begegnungen, gültige Punkte; Abstände und beobachtete
  Punkte bis 1e-9 m);
* Grundlauf, Weglassen und Schübe bis auf ``TOLERANZ_M`` (wie ``probe_check``: SPDiff-Ausdünnung CPU gegen GPU);
* Jacobi und Gewicht werden nur gemeldet.

Exitcode 1, wenn etwas davon abweicht.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

TOLERANZ_M = 1e-4  # wie probe_check.TOLERANZ_M
EXACT = ("ziel", "sender", "ziel_id", "sender_id", "rang", "begegnung", "sender_punkte", "gueltig")
INPUTS = ("abstand_m", "anker", "beobachtet")  # aus den Daten, nicht aus dem Modell
OUTPUTS = ("bahn", "weg", "schub")  # Meter, gegen TOLERANZ_M
REPORTED = ("jacobi", "gewicht", "null_m", "grundlauf_abweichung_m")
META = ("stamp", "modell", "index", "aufnahme", "start_frame", "personen", "zukunft", "variante", "modell_seed", "leer")


def load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as file:
        return {key: file[key] for key in file.files}


def gap(first: np.ndarray, second: np.ndarray) -> float:
    first, second = np.asarray(first, np.float64), np.asarray(second, np.float64)
    if first.shape != second.shape or not np.array_equal(np.isnan(first), np.isnan(second)):
        return float("inf")
    return float(np.nanmax(np.abs(first - second))) if np.isfinite(first).any() else 0.0


def compare(reference: Path, probe: Path, model: str, scene: int) -> list[str]:
    problems = []
    stamps = [json.loads((folder / "lauf.json").read_text(encoding="utf-8"))["stamp_id"] for folder in (reference, probe)]
    if stamps[0] != stamps[1]:
        problems.append(f"Laufstempel {stamps[1]} statt {stamps[0]}")
    old = load(reference / "teile" / model / f"szene_{scene:04d}.npz")
    new = load(probe / "teile" / model / f"szene_{scene:04d}.npz")
    old_meta, new_meta = json.loads(str(old["meta"])), json.loads(str(new["meta"]))
    for key in META:
        if old_meta.get(key) != new_meta.get(key):
            problems.append(f"meta {key}: {new_meta.get(key)!r} statt {old_meta.get(key)!r}")
    if old_meta["checkpoint"]["sha256"] != new_meta["checkpoint"]["sha256"]:
        problems.append("anderer Checkpoint (SHA-256)")
    if old_meta["leer"]:
        return problems
    for key in EXACT:
        if not np.array_equal(old[key], new[key]):
            problems.append(f"{key} weicht ab")
    for key in INPUTS:
        if gap(old[key], new[key]) > 1e-9:
            problems.append(f"{key} weicht um {gap(old[key], new[key]):.1e} ab")
    for key in OUTPUTS:
        value = gap(old[key], new[key])
        print(f"{key:24s} größte Abweichung {value:.2e} m")
        if value > TOLERANZ_M:
            problems.append(f"{key} weicht um {value:.2e} m ab (Grenze {TOLERANZ_M:.0e} m)")
    for key in REPORTED:
        print(f"{key:24s} größte Abweichung {gap(old[key], new[key]):.2e} (nur gemeldet)")
    print(f"Rechner: lokal {old_meta.get('rechner')}, Probe {new_meta.get('rechner')}")
    return problems


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Probeszene der Nachbarrose gegen einen lokalen Lauf prüfen")
    parser.add_argument("--referenz", required=True, help="Ordner mit lauf.json und teile/<modell>/szene_XXXX.npz")
    parser.add_argument("--probe", required=True, help="Ordner des neuen Laufs")
    parser.add_argument("--modell", required=True)
    parser.add_argument("--szene", type=int, default=12)
    args = parser.parse_args(argv)
    problems = compare(Path(args.referenz), Path(args.probe), args.modell, args.szene)
    if problems:
        print(f"Probe {args.modell} Szene {args.szene} NICHT bestanden:", *problems, sep="\n  ")
        sys.exit(1)
    print(f"Probe {args.modell} Szene {args.szene} bestanden (gleiche Auswahl, Ausgaben bis {TOLERANZ_M:.0e} m).")


if __name__ == "__main__":
    main()
