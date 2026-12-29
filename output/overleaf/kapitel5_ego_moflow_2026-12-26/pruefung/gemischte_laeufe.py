"""Zahlen aus dem kurzen Test für Kapitel 5, 95-%-Bereiche wie in 4.1.3: Bootstrap über Zeitblöcke von 8 s je Aufnahme (26.12.2026). Kein Modelllauf.

    nice -n 19 .venv/bin/python -B output/overleaf/kapitel5_ego_moflow_2026-12-26/pruefung/gemischte_laeufe.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
TEST = ROOT / "outputs/abschluss_20261115/ausblick_gegeneinander"
BLOCK_FRAMES, DRAWS, SEED = 20, 2000, 42
GROUPS = {"kurztest.npz": {"policy": ("gru", "ego"), "gru": ("policy", "ego"), "ego": ("policy", "gru"), "ego_ohne": ("policy", "gru")},
          "kurztest_moflow.npz": {"moflow": ("policy", "gru"), "policy": ("moflow",), "gru": ("moflow",)},
          "kurztest_spdiff.npz": {"spdiff": ("policy", "gru"), "policy": ("spdiff",), "gru": ("spdiff",)}}


def blocks(scenes: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Block je Szene und Zahl der Blöcke je Aufnahme, Blöcke zu 8 s ab dem ersten Fenster der Aufnahme."""
    meta = [json.loads(str(np.load(ROOT / f"outputs/abschluss_20261115/endtabelle/teile/schnell/szene_{s:04d}.npz", allow_pickle=True)["meta"])) for s in scenes]
    first = {}
    for number in range(373):  # erstes Fenster je Aufnahme über den ganzen Validierungssatz
        m = json.loads(str(np.load(ROOT / f"outputs/abschluss_20261115/endtabelle/teile/schnell/szene_{number:04d}.npz", allow_pickle=True)["meta"]))
        first[m["aufnahme"]] = min(first.get(m["aufnahme"], 10**9), m["start_frame"])
    names = [(m["aufnahme"], (m["start_frame"] - first[m["aufnahme"]]) // BLOCK_FRAMES) for m in meta]
    order = sorted(set(names))
    return np.array([order.index(n) for n in names]), [sum(o[0] == a for o in order) for a in sorted(first) if any(o[0] == a for o in order)]


def main() -> None:
    result = {}
    for file, meets in GROUPS.items():
        if not (TEST / file).exists():
            continue
        d = dict(np.load(TEST / file))
        scenes, index = np.unique(d["szene"], return_inverse=True)
        block, counts = blocks(scenes)
        person, rng = block[index], np.random.default_rng(SEED)
        weight = np.concatenate([rng.multinomial(c, np.full(c, 1 / c), size=DRAWS) for c in counts], axis=1)  # je Aufnahme so viele Blöcke, wie sie enthält
        size = np.bincount(person, minlength=sum(counts))

        def row(values: np.ndarray, scale: float) -> list[float]:
            drawn = weight @ np.bincount(person, weights=values, minlength=sum(counts)) / (weight @ size)
            return [round(scale * float(v), 4) for v in (values.mean(), *np.quantile(drawn, [0.025, 0.975]))]

        for name, others in meets.items():
            get = lambda other, key: d[f"{name}|{other}|{key}"].astype(float)  # noqa: E731
            entry = {"bahn_cm": row(np.mean([get(o, "delta") for o in others], 0), 100), "ade_eigenlauf_m": round(float(get(name, "abstand").mean()), 3),
                     "kontakt_gegenstrom_eigenlauf": round(100 * float(get(name, "gegenstrom").mean()), 1)}
            for o in others:
                entry[f"gegen {o}"] = {"bahn_cm": row(get(o, "delta"), 100), "ade_m": round(float(get(o, "abstand").mean()), 3), "ade_aenderung_cm": row(get(o, "abstand") - get(name, "abstand"), 100),
                                       "kontakt_gegenstrom": round(100 * float(get(o, "gegenstrom").mean()), 1), "kontakt_aenderung_punkte": row(get(o, "gegenstrom") - get(name, "gegenstrom"), 100)}
            result[f"{file[:-4]}: {name}"] = entry
        result[f"{file[:-4]}: Umfang"] = {"szenen": len(scenes), "personen": len(index), "bloecke_je_aufnahme": counts}
    (HERE / "gemischte_laeufe.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    for key, entry in result.items():
        print(key, json.dumps(entry, ensure_ascii=False))


if __name__ == "__main__":
    main()
