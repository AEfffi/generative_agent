"""Probeszene vom Server gegen denselben Fall aus einem früheren Lauf vergleichen (Ausdünnungskurve).

    python -m model_comparison.server.probe_check \
        --referenz outputs/abschluss_20261115/ausduennung --probe outputs/abschluss_20261115/ausduennung_10_probe \
        --gruppe spdiff --szene 3

Die Auslosung der Entfernten hängt nur an Szene und Ziehung, das Rauschen nur am Seed der Szene. Stufen, die in
beiden Läufen vorkommen, müssen deshalb dieselben Personen entfernen und dieselben Werte liefern, egal auf welchem
Gerät gerechnet wurde. Geprüft wird:

* gleiche Einträge (Stufe, Ziehung, Person) auf den gemeinsamen Stufen, also dieselbe Auslosung;
* stetige Maße (Fehler, Abweichungen, Abstände, Tempo) bis auf ``TOLERANZ_M``;
* Zählmaße (Kontakt, Wand, Stillstand, Ausgang der Begegnungen) werden nur gemeldet: Liegt eine Bahn genau an
  einer Grenze, kann eine Rechenungenauigkeit von 1e-6 m sie kippen.

Exitcode 1, wenn die Auslosung oder ein stetiges Maß abweicht.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

TOLERANZ_M = 1e-4  # wie CHECK_TOLERANCE_M in thinning_run: float32 liegt bei etwa 1e-5 m
COUNTS = ("kontakt", "endstillstand", "stillstand_s", "wand")  # Anteile über die Zukünfte, können kippen
SKIP = ("sekunden", "ausgang")  # Rechenzeit; Ausgang ist je Begegnung und wird eigens verglichen


def load(folder: Path, group: str, scene: int) -> tuple[list[float], dict[str, np.ndarray]]:
    stamp = json.loads((folder / f"lauf_{group}.json").read_text(encoding="utf-8"))
    with np.load(folder / "teile" / group / f"szene_{scene:04d}.npz", allow_pickle=True) as data:
        return [round(float(share), 6) for share in stamp["stufen"]], {key: data[key] for key in data.files}


def keyed(stages: list[float], data: dict[str, np.ndarray], prefix: str) -> dict[tuple, int]:
    share = np.asarray(stages)[data[f"{prefix}_stufe"]]
    columns = ("r_ziehung", "r_person") if prefix == "r" else ("p_ziehung", "p_a", "p_b")
    rows = zip(share, *(data[column] for column in columns))
    return {(round(float(first), 6), *map(int, rest)): position for position, (first, *rest) in enumerate(rows)}


def compare(reference: tuple, probe: tuple, group: str) -> tuple[bool, list[str]]:
    """(in Ordnung, Zeilen für das Protokoll)."""
    (stages_a, a), (stages_b, b) = reference, probe
    common_stages = sorted(set(stages_a) & set(stages_b))
    lines, ok = [f"gemeinsame Stufen: {common_stages}"], True
    rows_a = {key: value for key, value in keyed(stages_a, a, "r").items() if key[0] in common_stages}
    rows_b = {key: value for key, value in keyed(stages_b, b, "r").items() if key[0] in common_stages}
    if set(rows_a) != set(rows_b) or not rows_a:
        lines.append(f"FEHLER: Auslosung weicht ab ({len(set(rows_a) ^ set(rows_b))} Einträge nur in einem Lauf)")
        return False, lines
    keys = sorted(rows_a)
    ia, ib = [rows_a[key] for key in keys], [rows_b[key] for key in keys]
    lines.append(f"Auslosung gleich: {len(keys)} Einträge (Stufe, Ziehung, Person)")
    for name in sorted(key for key in b if key.startswith(f"{group}|")):
        metric = name.split("|", 1)[1]
        if metric in SKIP or name not in a:
            continue
        values_a, values_b = a[name][..., ia].astype(float), b[name][..., ib].astype(float)
        both = np.isfinite(values_a) & np.isfinite(values_b)
        if not np.array_equal(np.isfinite(values_a), np.isfinite(values_b)):
            lines.append(f"FEHLER: {metric}: fehlende Werte an verschiedenen Stellen")
            ok = False
            continue
        worst = float(np.abs(values_a[both] - values_b[both]).max()) if both.any() else 0.0
        if metric in COUNTS:
            changed = int((np.abs(values_a[both] - values_b[both]) > 1e-6).sum())
            lines.append(f"{metric:20s} {changed} von {int(both.sum())} Werten verschieden" + (" (Hinweis)" if changed else ""))
        else:
            bad = worst > TOLERANZ_M
            ok &= not bad
            lines.append(f"{metric:20s} größte Abweichung {worst:.2g}" + ("  FEHLER" if bad else ""))
    pairs_a = {key: value for key, value in keyed(stages_a, a, "p").items() if key[0] in common_stages}
    pairs_b = {key: value for key, value in keyed(stages_b, b, "p").items() if key[0] in common_stages}
    if set(pairs_a) != set(pairs_b):
        lines.append("FEHLER: Begegnungen weichen ab")
        return False, lines
    if pairs_a and f"{group}|ausgang" in a:
        keys = sorted(pairs_a)
        out_a = a[f"{group}|ausgang"][:, [pairs_a[key] for key in keys]]
        out_b = b[f"{group}|ausgang"][:, [pairs_b[key] for key in keys]]
        changed = int((np.abs(out_a - out_b) > 1e-6).any(axis=0).sum())
        lines.append(f"{'ausgang':20s} {changed} von {len(keys)} Begegnungen verschieden" + (" (Hinweis)" if changed else ""))
    return ok, lines


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--referenz", required=True, help="Ordner des früheren Laufs (mit lauf_<gruppe>.json)")
    parser.add_argument("--probe", required=True, help="Ordner der Probe")
    parser.add_argument("--gruppe", default="spdiff")
    parser.add_argument("--szene", type=int, required=True, help="Datensatzindex der Szene")
    args = parser.parse_args(argv)
    reference = load(Path(args.referenz), args.gruppe, args.szene)
    probe = load(Path(args.probe), args.gruppe, args.szene)
    ok, lines = compare(reference, probe, args.gruppe)
    print("\n".join(lines))
    print("Probe in Ordnung" if ok else "Probe weicht ab", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
