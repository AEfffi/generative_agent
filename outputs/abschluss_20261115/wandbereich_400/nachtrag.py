"""Nachtrag zum val-Lauf der Endtabelle (v3): Wandtreffer bis |x| = 4,00 m je Szene (24.12.2026).

Liest die Bahnen aus wandbereich.py (dieselben Vorhersagen wie in der Endtabelle) und schreibt
endtabelle/wand_400/<gruppe>/szene_<index>.npz mit <modell>|wand [K,n], r_person und Laufstempel.
endtabelle_report setzt diese Werte ein. Die Dateien des Laufs selbst bleiben unverändert. Kein Modelllauf.

Je Szene wird geprüft: dieselben Personen, und bei 4,25 m dieselben Treffer wie in der Endtabelle. Die Treffer bis
4,00 m werden hier noch einmal direkt aus den Bahnen gezählt, ohne die Funktionen des Projekts.

    .venv/bin/python outputs/abschluss_20261115/wandbereich_400/nachtrag.py            # alle Gruppen
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TABLE = HERE.parent / "endtabelle"
WIDTH_M = {"bot-300-065-065": 3.0, "bot-360-120-120": 3.6}


def count(tracks: np.ndarray, width: float, limit: float) -> np.ndarray:
    """Treffer [K,n]: ein vorhergesagter Ort mit |x| <= limit und y < 0 oder y > b; der Anker liegt nicht schon dort."""
    behind = (np.abs(tracks[..., 0]) <= limit) & ((tracks[..., 1] < 0) | (tracks[..., 1] > width))
    return behind[:, :, 1:].any(-1) & ~behind[:, :, 0]


if __name__ == "__main__":
    for stamp_file in sorted(TABLE.glob("lauf_*.json")):
        stamp = json.loads(stamp_file.read_text(encoding="utf-8"))
        assert stamp["format"] == "endtabelle_run/v3" and stamp["split"] == "val", stamp_file
        group, names = stamp["gruppe"], stamp["modelle"]
        missing = [name for name in names if len(list((HERE / "bahnen" / name).glob("szene_*.npz"))) != 349]
        if missing:
            print(f"{group}: noch nicht vollständig ({', '.join(missing)}), übersprungen")
            continue
        target = TABLE / "wand_400" / group
        target.mkdir(parents=True, exist_ok=True)
        persons, other, sums = 0, 0, {name: [0.0, 0.0] for name in names}
        for index in stamp["indizes"]:
            with np.load(TABLE / "teile" / group / f"szene_{index:04d}.npz") as handle:
                meta = json.loads(str(handle["meta"]))
                if meta["leer"]:
                    continue
                ids, old = handle["r_person"], {name: handle[f"{name}|wand"].astype(bool) for name in names}
            result = {"stamp": np.array(stamp["stamp_id"]), "r_person": ids}
            for name in names:
                with np.load(HERE / "bahnen" / name / f"szene_{index:04d}.npz") as handle:
                    assert np.array_equal(handle["ids"], ids) and np.array_equal(handle["wand_425"], old[name]), (name, index)
                    wall, tracks = handle["wand_400"], handle["tracks"]
                other += int((count(tracks, WIDTH_M[meta["aufnahme"]], 4.0) != wall).sum())
                sums[name][0] += float(old[name].mean(0).sum())
                sums[name][1] += float(wall.mean(0).sum())
                result[f"{name}|wand"] = wall.astype(np.uint8)
            persons += len(ids)
            temporary = target / f"szene_{index:04d}.tmp.npz"
            np.savez_compressed(temporary, **result)
            temporary.replace(target / f"szene_{index:04d}.npz")
        print(f"{group}: {persons} Personenfenster, zweite Zählung weicht {other}-mal ab; "
              + ", ".join(f"{name} {100 * a / persons:.2f} -> {100 * b / persons:.2f} %" for name, (a, b) in sums.items()))
