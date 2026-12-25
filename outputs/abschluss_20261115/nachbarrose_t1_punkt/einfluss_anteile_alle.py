"""Einfluss-Anteile der Nachbarn über alle 63 val-Szenen und vier Modelle (28.11.2026, zum Gesamtbild der Szene 257).

    PYTHONPATH=.:src .venv/bin/python -W ignore outputs/abschluss_20261115/nachbarrose_t1_punkt/einfluss_anteile_alle.py

Lauf ``nachbarrose_t1_punkt`` (nur der letzte beobachtete Punkt von N verschoben, 24 Richtungen, 10/30/50 cm, Antwort
von Z bei t+1). Je Zielperson und Nachbar: Einfluss = Antwort im Mittel über die gültigen Richtungen (Gültigkeit wie
``vergleich.py`` für den verschobenen Punkt), also dasselbe Maß wie ``Frame.influence`` im Gesamtbild
``rosen_szene_257_punkt/einfluss_anteile.py``. Anteil = Einfluss ÷ Summe über alle Nachbarn der Zielperson (alle
anderen Personen der Szene; Z selbst wird nie verschoben und zählt nicht mit). Gezählt werden Zielpersonen mit
mindestens 3 Nachbarn über der Messgrenze (stärkste gültige Antwort bei 30 cm ab 10 µm), wie in ``attention_rang.py``.

Ausgegeben je Modell:
* wie stark sich der Einfluss bündelt: Anteil des wichtigsten, der drei und der zehn wichtigsten Nachbarn (Median);
* ob die Schubweite die Rangfolge ändert: wichtigster Nachbar bei 10 und 30 cm gleich, Top 3 gleich (Anteil gemeinsamer),
  Spearman über die Nachbarn über der Messgrenze (Median); ebenso 30 gegen 50 cm;
* ob Fläche (Mittel) und Spitze (stärkste gültige Richtung, wie im Rangvergleich) denselben wichtigsten Nachbarn nennen.
Schreibt ``einfluss_anteile_alle.txt`` und ``.json``.
"""
import glob
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
spec = importlib.util.spec_from_file_location(
    "vergleich", ROOT / "outputs/abschluss_20261115/nachbarrose_t1_punkt_probe/vergleich.py")
vg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vg)
eb = vg.eb


def per_target(path, bands, directions, shifts):
    """Je gezählter Zielperson: (Einfluss [S,W], Spitze [S,W]) über alle anderen Personen der Szene."""
    data = vg.load(path)
    meta = json.loads(str(data["meta"]))
    if meta["leer"]:
        return []
    band = bands[f"{(3.0 if '-300-' in meta['aufnahme'] else 3.6):.1f}"]
    obs, valid = data["beobachtet"].astype(np.float64), data["gueltig"].astype(bool)
    weights = np.r_[np.zeros(obs.shape[1] - 1), 1.0]  # nur der letzte Punkt
    ok = vg.validity(obs, valid, band, directions, shifts, weights)  # [A,D,W]
    push = np.linalg.norm(data["schub"][..., 0, :].astype(np.float64), axis=-1)  # [Z,S,D,W]
    out = []
    for z in range(len(data["ziel"])):
        picked = np.flatnonzero(np.isfinite(data["abstand_m"][z]))  # alle außer Z selbst
        gate = ok[data["sender"][picked].astype(int)]  # [S,D,W]
        values = np.where(gate, push[z, picked], np.nan)
        with np.errstate(invalid="ignore"):
            influence = np.nanmean(values, axis=1)  # [S,W], NaN ohne gültige Richtung
        peak = np.where(gate.any(axis=1), np.nanmax(np.where(gate, values, -np.inf), axis=1), 0.0)
        if (peak[:, 1] >= eb.FLOOR_M).sum() >= 3:
            out.append((influence, peak))
    return out


def top(values, k):
    return set(np.argsort(-np.nan_to_num(values, nan=-1.0), kind="stable")[:k].tolist())


def main():
    stamp = json.loads((HERE / "lauf.json").read_text(encoding="utf-8"))
    if stamp.get("verschiebungsart") != "punkt":
        raise SystemExit("nachbarrose_t1_punkt ist nicht mit „nur letzter Punkt“ gerechnet")
    directions, shifts = np.asarray(stamp["richtungen"]), tuple(stamp["verschiebungen_m"])
    cm = [int(round(100 * s)) for s in shifts]
    bands = eb.wall_bands()
    lines = ["Einfluss-Anteile der Nachbarn, alle 63 val-Szenen, nur der letzte beobachtete Punkt von N verschoben, "
             "Antwort von Z bei t+1.",
             "Einfluss = Antwort im Mittel über die gültigen Richtungen; Anteil = Einfluss ÷ Summe über alle Nachbarn "
             "der Zielperson (Z selbst zählt nicht mit).",
             "Zielpersonen mit mindestens 3 Nachbarn über der Messgrenze (10 µm bei 30 cm). Werte: Median über die "
             "Zielpersonen, „gleich“ = Anteil der Zielpersonen.", ""]
    header = (f"{'Modell':12s} {'Ziele':>5s} {'Nachbarn':>8s} | Anteil bei 30 cm: wichtigster / Top 3 / Top 10 | "
              f"10↔30 cm: wichtigster gleich / Top 3 gleich / Spearman | 30↔50 cm: dasselbe | "
              f"Fläche↔Spitze: wichtigster gleich")
    lines.append(header)
    summary = {"verschiebungsart": "punkt", "weiten_cm": cm, "modelle": {}}
    for model, label in eb.MODELS.items():
        rows = []
        for path in sorted(glob.glob(str(HERE / "teile" / model / "szene_*.npz"))):
            rows += per_target(path, bands, directions, shifts)
        concentration, pairs, area_peak, neighbours = [], {(0, 1): [], (1, 2): []}, [], []
        for influence, peak in rows:
            share = influence / np.nansum(influence, axis=0)  # [S,W]
            alive = peak[:, 1] >= eb.FLOOR_M
            neighbours.append(len(influence))
            ordered = np.sort(np.nan_to_num(share[:, 1]))[::-1]
            concentration.append((ordered[0], ordered[:3].sum(), ordered[:10].sum()))
            for (a, b), store in pairs.items():
                first, second = share[:, a], share[:, b]
                store.append((top(first, 1) == top(second, 1), len(top(first, 3) & top(second, 3)) / 3,
                              vg.spearman(np.nan_to_num(first[alive]), np.nan_to_num(second[alive]))))
            area_peak.append(top(share[:, 1], 1) == top(peak[:, 1], 1))
        conc = np.median(np.array(concentration), axis=0)
        cells = {key: (np.mean([v[0] for v in store]), np.mean([v[1] for v in store]),
                       np.median([v[2] for v in store])) for key, store in pairs.items()}
        lines.append(f"{label:12s} {len(rows):5d} {np.median(neighbours):8.0f} | "
                     f"{100 * conc[0]:17.0f} % / {100 * conc[1]:3.0f} % / {100 * conc[2]:4.0f} % | "
                     + " | ".join(f"{100 * c[0]:23.0f} % / {100 * c[1]:5.0f} % / {c[2]:6.2f}".ljust(20)
                                  for c in cells.values())
                     + f" | {100 * np.mean(area_peak):22.0f} %")
        summary["modelle"][model] = {
            "name": label, "ziele": len(rows), "nachbarn_median": float(np.median(neighbours)),
            "anteil_30cm_median": {"wichtigster": float(conc[0]), "top3": float(conc[1]), "top10": float(conc[2])},
            **{f"{cm[a]}~{cm[b]}cm": {"wichtigster_gleich": float(c[0]), "top3_gleich": float(c[1]),
                                     "spearman_median": float(c[2])} for (a, b), c in cells.items()},
            "flaeche~spitze_30cm_wichtigster_gleich": float(np.mean(area_peak))}
        print(lines[-1], flush=True)
    (HERE / "einfluss_anteile_alle.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (HERE / "einfluss_anteile_alle.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                                     encoding="utf-8")


if __name__ == "__main__":
    main()
