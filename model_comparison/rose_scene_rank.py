"""Welchen Nachbarn halten Gradient, Modellgewicht und Nähe für den einflussreichsten?

    .venv/bin/python -m model_comparison.rose_scene_rank outputs/abschluss_20261115/rosen_szene_103

Je Zielperson, Fenster, Modell, Vorhersageschritt und festem Radius werden dieselben Sender geordnet.
Die Rose misst die größte Änderung des Zielpunkts auf den tatsächlich getesteten Richtungen. Der Gradient
schätzt diese Größe auf genau diesem Raster. Das dimensionslose Modellgewicht ist für t+1 das erste,
für t+h das mittlere Grundlaufgewicht bis einschließlich h (wie im bisherigen Szenenvergleich).
Einzelnes Weglassen ist eine eigene Referenz. Die Nähe dient als Kontrolle.

Alle gespeicherten Sender gehen ein, auch bei schwacher Reaktion. Die Personentabelle kennzeichnet die
H6-Nachbarn und ob bei einem Schub direkt auf Z zu mindestens 0,5 m Abstand zum Zielanker bleiben.
Auch wandnahe oder sehr große Schübe sind hier Modellversuche. Die Lage aller verschobenen Punkte
gegen Wände oder Dritte wird nicht geprüft.

Effekte unter der H6-Messgrenze haben in der jeweiligen Eingriffsreferenz gemeinsam den letzten Rang.
Spearman verwendet mittlere Ränge. Top-k ist der erwartete Anteil gemeinsamer Plätze bei unabhängiger
zufälliger Auflösung exakter Gleichstände. Er wird nur bei mindestens k messbaren Referenzeffekten
und mehr als k Kandidaten ausgewiesen. Die zusätzliche H6-Top-1-Zahl verlangt einen Abstand von
mindestens der Messgrenze zwischen den ersten beiden Referenzwerten und eine eindeutige Vorhersage.
Die Übersicht mittelt Trefferanteile pro Fenster und meldet den Median von Spearman.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from model_comparison.rose_scene_draw import STIL, Frame, load_run


def frame_scores(frame: Frame, step: int, shift: float) -> dict[str, np.ndarray]:
    if not 1 <= step <= frame.push.shape[3]:
        raise ValueError(f"Vorhersageschritt {step} liegt außerhalb von 1 bis {frame.push.shape[3]}")
    k = step - 1
    measured = frame.push[:, :, frame.level(shift), k]
    # jacobian[k] ist [Ausgabekoordinate, Sender, Eingabekoordinate].
    predicted = shift * np.einsum("osi,di->sdo", frame.jacobian[k], frame.directions)
    return {"rose": np.linalg.norm(measured, axis=-1).max(axis=1),
            "gradient": np.linalg.norm(predicted, axis=-1).max(axis=1),
            "gewicht": frame.weights[:step].mean(axis=0),
            "weg": np.linalg.norm(frame.removal[:, k], axis=-1), "naehe": -frame.distance}


def reference_levels(values: np.ndarray, floor: float) -> np.ndarray:
    return np.where(values < floor, 0.0, values)


def top_membership(values: np.ndarray, k: int) -> np.ndarray:
    """Wahrscheinlichkeit, bei Gleichstand an der Grenze unter den ersten k zu landen."""
    cutoff = np.partition(values, -k)[-k]
    above, tied = values > cutoff, values == cutoff
    return above + tied * ((k - above.sum()) / tied.sum())


def compare_scores(predicted: np.ndarray, reference: np.ndarray, floor: float) -> dict:
    measured = int((reference >= floor).sum())
    result = dict(messbar=measured, spearman=np.nan, top1=np.nan, top3=np.nan, top1_h6=np.nan)
    if (len(reference) < 2 or not measured or
            not (np.isfinite(reference).all() and np.isfinite(predicted).all())):
        return result
    effect = reference_levels(reference, floor)
    if np.ptp(predicted) > 0 and np.ptp(effect) > 0:
        result["spearman"] = float(np.corrcoef(rankdata(predicted), rankdata(effect))[0, 1])
    for k in (1, 3):
        if measured >= k and len(reference) > k:
            result[f"top{k}"] = float(top_membership(predicted, k) @ top_membership(effect, k) / k)
    ordered = np.sort(reference)
    if ordered[-1] - ordered[-2] >= floor and np.sum(predicted == predicted.max()) == 1:
        result["top1_h6"] = float(np.argmax(predicted) == np.argmax(reference))
    return result


def person_rows(frame, step, shift, scores, floor):
    """Messwerte samt Schub- und Antwortvektor am gemessenen Maximum. Alle Winkel im Weltsystem."""
    ranks = {}
    for key, values in scores.items():
        ranked = reference_levels(values, floor) if key in ("rose", "weg") else values
        ranks[key] = rankdata(-ranked)
    pushes = frame.push[:, :, frame.level(shift), step - 1]
    for sender, person in enumerate(frame.sender_ids):
        row = {"nachbar": int(person), "abstand_m": frame.distance[sender], "h6": int(frame.h6[sender]),
               "mindestabstand_ok": int(frame.distance[sender] - shift >= STIL.mindestabstand_m),
               "rose_mm": 1000 * scores["rose"][sender], "gradient_mm": 1000 * scores["gradient"][sender],
               "gewicht": scores["gewicht"][sender], "weg_mm": 1000 * scores["weg"][sender],
               **{f"rang_{key}": rank[sender] for key, rank in ranks.items()}}
        size = np.linalg.norm(pushes[sender], axis=-1)
        best = np.flatnonzero(size == size.max())
        angle = dx = dy = linear_dx = linear_dy = np.nan
        if len(best) == 1 and size[best[0]] >= floor:
            direction = frame.directions[best[0]]
            angle = np.degrees(np.arctan2(direction[1], direction[0])) % 360
            dx, dy = 1000 * pushes[sender, best[0]]
            linear_dx, linear_dy = 1000 * shift * (frame.jacobian[step - 1, :, sender] @ direction)
        yield dict(row, schubwinkel_welt_grad=angle, ziel_dx_mm=dx, ziel_dy_mm=dy,
                   gradient_dx_beim_selben_schub_mm=linear_dx, gradient_dy_beim_selben_schub_mm=linear_dy)


def summarize(comparisons):
    groups = defaultdict(list)
    keys = ("modell", "ziel", "schritt", "schub_cm", "referenz", "verfahren")
    for row in comparisons:
        groups[tuple(row[k] for k in keys)].append(row)
    for group, rows in groups.items():
        out = dict(zip(keys, group), fenster=len(rows), nachbar_fenster=sum(r["nachbarn"] for r in rows),
                   messbar=sum(r["messbar"] for r in rows))
        for key in ("spearman", "top1", "top3", "top1_h6"):
            values = [r[key] for r in rows if np.isfinite(r[key])]
            aggregate = np.median if key == "spearman" else np.mean
            out[key] = float(aggregate(values)) if values else np.nan
            out[f"n_{key}"] = len(values)
        yield out


def write_table(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), delimiter=";")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "" if isinstance(v, (float, np.floating)) and not np.isfinite(v) else v
                             for k, v in row.items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description="Nachbarränge gegen gemessenen Schub und einzelnes Weglassen prüfen.")
    parser.add_argument("ordner", type=Path, help="Ausgabe von rose_scene_run")
    parser.add_argument("--schritt", type=int, default=1, help="Vorhersageschritt (Standard 1)")
    parser.add_argument("--modelle", nargs="+", help="Auswahl der Modelle (Standard: alle mit fertigen Bildern)")
    parser.add_argument("--ziel", type=Path, help="Ausgabeordner (Standard <ordner>/rangvergleich)")
    args = parser.parse_args(argv)
    stamp, run = load_run(args.ordner, args.modelle, common_only=False)
    if args.modelle and (missing := set(args.modelle) - run.keys()):
        parser.error(f"Keine fertigen Bilder für: {', '.join(sorted(missing))}")
    comparisons, people = [], []
    for model, frames in run.items():
        for index, frame in frames.items():
            if frame.meta.get("stamp") != stamp.get("stamp_id"):
                raise ValueError(f"{model}, Szene {index}: Daten gehören zu einem anderen Lauf")
            common = dict(modell=model, szene=index, ziel=int(frame.ids[frame.target]), schritt=args.schritt)
            for shift in frame.shifts:
                scores = frame_scores(frame, args.schritt, float(shift))
                settings = dict(common, schub_cm=round(100 * float(shift), 6))
                people.extend({**settings, **row} for row in person_rows(
                    frame, args.schritt, shift, scores, STIL.messgrenze_m))
                for ref in ("rose", "weg"):
                    # Das Weglassen ist radiusunabhängig. Positive Skalierung ändert den Gradientenrang nicht.
                    if ref == "weg" and shift != frame.shifts[0]:
                        continue
                    for method in ("gradient", "gewicht", "naehe"):
                        values = compare_scores(scores[method], scores[ref], STIL.messgrenze_m)
                        comparisons.append(dict(settings, schub_cm=settings["schub_cm"] if ref == "rose" else "",
                                                referenz=ref, verfahren=method, nachbarn=len(frame.senders), **values))
    output = args.ziel or args.ordner / "rangvergleich"
    output.mkdir(parents=True, exist_ok=True)
    tables = {"nachbarn": people, "fenster": comparisons, "uebersicht": list(summarize(comparisons))}
    for name, rows in tables.items():
        if rows:
            path = output / f"{name}_t{args.schritt}.csv"
            write_table(path, rows)
            print(f"{path} ({len(rows)} Zeilen)")


if __name__ == "__main__":
    main()
