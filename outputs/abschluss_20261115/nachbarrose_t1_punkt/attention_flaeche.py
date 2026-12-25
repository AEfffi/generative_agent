"""Attention-Test mit dem Flächenanteil (29.11.2026, Schritt 2 der Reihenfolge vom 29.11., zuerst für die Policy).

    PYTHONPATH=.:src .venv/bin/python -W ignore outputs/abschluss_20261115/nachbarrose_t1_punkt/attention_flaeche.py
    PYTHONPATH=.:src .venv/bin/python -W ignore outputs/abschluss_20261115/nachbarrose_t1_punkt/attention_flaeche.py \
        --modell gru          # dasselbe für ein anderes Modell, eigene Ausgabedatei

Frage: Nennt das Gewicht, das ein Modell selbst ausgibt (Attention), dieselben Nachbarn wie die Nachbarrose, also
wie der echte Eingriff? Lauf ``nachbarrose_t1_punkt`` (63 val-Szenen, nur der letzte beobachtete Punkt von N
verschoben, 24 Richtungen, 10/30/50 cm, Antwort von Z bei t+1). Es wird nichts neu gerechnet, nur ausgewertet.

Maßstab (echt) ist der Flächenanteil wie in ``einfluss_anteile_alle.py`` und ``Frame.influence``: Einfluss von N =
echte Antwort von Z im Mittel über die gültigen Richtungen; Anteil = Einfluss ÷ Summe über alle Nachbarn von Z (Z
selbst wird nie verschoben). Hauptweite 10 cm (Festlegung vom 29.11.), 30 cm als Gegenprobe. Nachbarn ohne gültige
Richtung fallen für diese Zielperson ganz heraus (bei allen Ablesungen); ihre Zahl steht in der Ausgabe.

Verglichen werden vier Ablesungen, jede als Anteil über dieselben Nachbarn:
* Attention: das Gewicht des Modells bei t+1. Die Policy mischt die Botschaften der Nachbarn mit
  c_ij = w_ij / (1 + Σ_k w_ik), w_ij = Abstandskern (Kernweite 6 m) × gelerntes Tor zwischen 0 und 1
  (``agent_based_pedestrians/model.py``). Anteil = c_ij ÷ Σ_k c_ik = w_ij ÷ Σ_k w_ik. Der Rest 1 / (1 + Σ w) gehört
  keinem Nachbarn und fällt weg. Bei MoFlow fällt so das Gewicht von Z auf sich selbst weg; es steht extra.
* Gradient: der Flächenanteil mit der Vorhersage des Gradienten s·|J u| statt der echten Antwort (über dieselben
  gültigen Richtungen; J = Spalte des letzten beobachteten Punkts).
* Weglassen: Antwort von Z bei t+1, wenn N ganz fehlt.
* Nähe: 1 / Abstand, ganz ohne Modell (wer näher ist, zählt mehr).
Zum Vergleich „Zufall“: wichtigster gleich bei zufälliger Wahl (Mittel von 1 / Zahl der Nachbarn), Top 3 ebenso
(3 / Zahl), Deckung und Anteil bei gleich verteiltem Anteil (jeder Nachbar 1 / Zahl).

Gezählt werden Zielpersonen mit mindestens 3 Nachbarn über der Messgrenze (stärkste gültige Antwort bei der jeweiligen
Weite ab 10 µm). Je Zielperson und Ablesung:
* wichtigster gleich; Top 3 gleich (Anteil gemeinsamer unter den drei ersten); beide über alle Nachbarn;
* Spearman über die Nachbarn über der Messgrenze;
* Deckung = Σ min(echt, Ablesung) über alle Nachbarn: der Teil der echten Verteilung, den die Ablesung an derselben
  Stelle hat (100 % = genau gleich verteilt, 0 % = nichts gemeinsam);
* Anteil, den die Ablesung dem echten wichtigsten Nachbarn gibt (echt in der ersten Zeile);
* Reichweite: Abstand zu Z, innerhalb dessen 90 % des Anteils liegen;
* von vorn: Teil des Anteils, der von Nachbarn vor Z kommt (vor = in Gehrichtung von Z, erster → letzter gültiger
  beobachteter Punkt wie ``Frame.course``; Zielpersonen, die im Mittel langsamer als 0,3 m/s gehen, zählen hier
  nicht). Zufall = gleich verteilt = Teil der Nachbarn, die vor Z sind (Rundumblick ohne Vorliebe).
Ausgabe: Mittel (wichtigster, Top 3) oder Median (Spearman, Deckung, Anteil, Reichweite, von vorn) über die
Zielpersonen.
Schreibt ``attention_flaeche_<modell>.txt`` und ``.json`` in diesen Ordner.
"""
import argparse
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
READINGS = ("Attention", "Gradient", "Weglassen", "Nähe")
REACH = 0.9  # Reichweite: Abstand, innerhalb dessen 90 % des Anteils liegen
SHORT = {"agent_s42": "policy", "gru": "gru", "teacher_d1_s42": "teacher", "student": "student"}
MAIN_CM, CHECK_CM = 10, 30


def reach(distance, share):
    """Abstand, bis zu dem (nach Abstand sortiert) 90 % des Anteils zusammenkommen."""
    ordered = np.argsort(distance, kind="stable")
    total = np.cumsum(share[ordered])
    return float(distance[ordered][min(np.searchsorted(total, REACH * total[-1]), len(ordered) - 1)])


def targets(path, bands, directions, shifts, level):
    """Je gezählter Zielperson: Abstände, echter Anteil, Anteile der vier Ablesungen, Messgrenze, Eigengewicht."""
    data = vg.load(path)
    meta = json.loads(str(data["meta"]))
    if meta["leer"]:
        return []
    band = bands[f"{(3.0 if '-300-' in meta['aufnahme'] else 3.6):.1f}"]
    obs, valid = data["beobachtet"].astype(np.float64), data["gueltig"].astype(bool)
    weights = np.r_[np.zeros(obs.shape[1] - 1), 1.0]  # nur der letzte Punkt
    ok = vg.validity(obs, valid, band, directions, shifts, weights)[..., level]  # [A,D]
    push = np.linalg.norm(data["schub"][..., level, 0, :].astype(np.float64), axis=-1)  # [Z,S,D]
    jac = data["jacobi"][:, :, :, -1, :].astype(np.float64)  # [Z,Δ,S,xy], Spalte des letzten Punkts
    weight = np.nan_to_num(data["gewicht"][..., 0].astype(np.float64))  # [Z,S] bei t+1
    removal = np.linalg.norm(data["weg"][..., 0, :].astype(np.float64), axis=-1)  # [Z,S]
    out = []
    for z in range(len(data["ziel"])):
        distance = data["abstand_m"][z]
        others = np.isfinite(distance)
        gate = ok[data["sender"][others].astype(int)]  # [S,D]
        usable = gate.any(axis=1)
        picked, gate = np.flatnonzero(others)[usable], gate[usable]
        real = np.where(gate, push[z, picked], np.nan)
        peak = np.nanmax(real, axis=1)
        if (peak >= eb.FLOOR_M).sum() < 3:
            continue
        predicted = shifts[level] * np.linalg.norm(np.einsum("isx,dx->sdi", jac[z][:, picked], directions), axis=-1)
        values = {"echt": np.nanmean(real, axis=1),
                  "Attention": weight[z, picked],
                  "Gradient": np.where(gate, predicted, 0.0).sum(axis=1) / gate.sum(axis=1),
                  "Weglassen": removal[z, picked],
                  "Nähe": 1.0 / distance[picked]}
        own = weight[z, ~others].sum()  # Gewicht von Z auf sich selbst (nur MoFlow)
        me = int(data["ziel"][z])
        points = np.flatnonzero(valid[me])
        course = obs[me, points[-1]] - obs[me, points[0]] if len(points) >= 2 else np.zeros(2)
        walking = len(points) >= 2 and np.linalg.norm(course) >= vg.WALKING_M * (points[-1] - points[0])
        ahead = ((obs[data["sender"][picked].astype(int), -1] - obs[me, -1]) @ course > 0) if walking else None
        out.append({"abstand": distance[picked], "lebt": peak >= eb.FLOOR_M, "ohne_richtung": int((~usable).sum()),
                    "vorn": ahead,
                    "eigen": float(own / (own + values["Attention"].sum())) if own > 0 else 0.0,
                    **{key: value / value.sum() if value.sum() > 0 else np.full(len(value), np.nan)
                       for key, value in values.items()}})
    return out


def top(values, k):
    return set(np.argsort(-np.nan_to_num(values, nan=-1.0), kind="stable")[:k].tolist())


def measures(rows):
    """{Ablesung: Kennzahlen} über die Zielpersonen, dazu Zufall und echt."""
    table = {}
    walking = [row for row in rows if row["vorn"] is not None]
    for name in READINGS:
        same, top3, rank, cover, gift, wide = [], [], [], [], [], []
        for row in rows:
            real, reading = row["echt"], row[name]
            if not np.isfinite(reading).all():
                continue
            same.append(top(real, 1) == top(reading, 1))
            top3.append(len(top(real, 3) & top(reading, 3)) / 3)
            rank.append(vg.spearman(real[row["lebt"]], reading[row["lebt"]]))
            cover.append(np.minimum(real, reading).sum())
            gift.append(reading[np.argmax(real)])
            wide.append(reach(row["abstand"], reading))
        front = [row[name][row["vorn"]].sum() for row in walking if np.isfinite(row[name]).all()]
        table[name] = {"ziele": len(same), "wichtigster_gleich": float(np.mean(same)), "top3_gleich": float(np.mean(top3)),
                       "spearman_median": float(np.nanmedian(rank)), "deckung_median": float(np.median(cover)),
                       "anteil_des_echten_wichtigsten_median": float(np.median(gift)),
                       "reichweite_90_median_m": float(np.median(wide)), "von_vorn_median": float(np.median(front)),
                       "ziele_gehend": len(front)}
    count = np.array([len(row["echt"]) for row in rows], dtype=float)
    table["Zufall"] = {"ziele": len(rows), "wichtigster_gleich": float(np.mean(1 / count)),
                       "top3_gleich": float(np.mean(np.minimum(3, count) / count)), "spearman_median": 0.0,
                       "deckung_median": float(np.median([np.minimum(row["echt"], 1 / len(row["echt"])).sum()
                                                          for row in rows])),
                       "anteil_des_echten_wichtigsten_median": float(np.median(1 / count)),
                       "reichweite_90_median_m": float(np.median([reach(row["abstand"], np.full(len(row["abstand"]), 1.0))
                                                                  for row in rows])),
                       "von_vorn_median": float(np.median([row["vorn"].mean() for row in walking]))}
    table["echt"] = {"ziele": len(rows), "anteil_des_echten_wichtigsten_median": float(np.median(
        [row["echt"].max() for row in rows])), "reichweite_90_median_m": float(np.median(
            [reach(row["abstand"], row["echt"]) for row in rows])),
        "von_vorn_median": float(np.median([row["echt"][row["vorn"]].sum() for row in walking])),
        "ziele_gehend": len(walking),
        "nachbarn_median": float(np.median(count)), "ueber_messgrenze_median": float(np.median(
            [row["lebt"].sum() for row in rows])), "ohne_gueltige_richtung": int(sum(row["ohne_richtung"] for row in rows)),
        "eigengewicht_median": float(np.median([row["eigen"] for row in rows]))}
    return table


def block(table, cm):
    real = table["echt"]
    lines = [f"Weite {cm} cm: {real['ziele']} Zielpersonen, im Median {real['nachbarn_median']:.0f} Nachbarn, davon "
             f"{real['ueber_messgrenze_median']:.0f} über der Messgrenze"
             + (f"; {real['ohne_gueltige_richtung']} Nachbarn ohne gültige Richtung herausgenommen"
                if real["ohne_gueltige_richtung"] else ""),
             f"  {'Ablesung':10s} {'wichtigster gleich':>18s} {'Top 3 gleich':>13s} {'Spearman':>9s} {'Deckung':>8s} "
             f"{'Anteil des echten Wichtigsten':>30s} {'Reichweite 90 %':>16s} {'von vorn':>9s}",
             f"  {'echt':10s} {'':>18s} {'':>13s} {'':>9s} {'':>8s} "
             f"{100 * real['anteil_des_echten_wichtigsten_median']:28.0f} % {vg.de(real['reichweite_90_median_m'], 1):>14s} m"
             f" {100 * real['von_vorn_median']:7.0f} %"]
    for name in (*READINGS, "Zufall"):
        cell = table[name]
        rank = "–" if name == "Zufall" else f"{cell['spearman_median']:.2f}".replace(".", ",")
        lines.append(f"  {name:10s} {100 * cell['wichtigster_gleich']:16.0f} % {100 * cell['top3_gleich']:11.0f} % "
                     f"{rank:>9s} {100 * cell['deckung_median']:6.0f} % "
                     f"{100 * cell['anteil_des_echten_wichtigsten_median']:28.0f} % "
                     f"{vg.de(cell['reichweite_90_median_m'], 1):>14s} m {100 * cell['von_vorn_median']:7.0f} %")
    lines.append(f"  von vorn: nur Zielpersonen, die gehen ({real['ziele_gehend']} von {real['ziele']}); Zufall = Teil der "
                 "Nachbarn vor Z (gleich verteilt)")
    if real["eigengewicht_median"] > 0:
        lines.append(f"  Gewicht von Z auf sich selbst (nicht in den Anteilen): Median "
                     f"{100 * real['eigengewicht_median']:.0f} % der ganzen Attention")
    return lines


def main():
    parser = argparse.ArgumentParser(description="Attention gegen den Flächenanteil der Nachbarrose")
    parser.add_argument("--modell", choices=tuple(eb.MODELS), default="agent_s42")
    model = parser.parse_args().modell
    stamp = json.loads((HERE / "lauf.json").read_text(encoding="utf-8"))
    if stamp.get("verschiebungsart") != "punkt":
        raise SystemExit("nachbarrose_t1_punkt ist nicht mit „nur letzter Punkt“ gerechnet")
    directions, shifts = np.asarray(stamp["richtungen"]), tuple(stamp["verschiebungen_m"])
    cms = [int(round(100 * s)) for s in shifts]
    bands = eb.wall_bands()
    paths = sorted(glob.glob(str(HERE / "teile" / model / "szene_*.npz")))
    label = eb.MODELS[model]
    lines = [f"Attention-Test mit dem Flächenanteil: {label}, {len(paths)} val-Szenen (Lauf {HERE.name}), nur der letzte "
             "beobachtete Punkt von N verschoben, Antwort von Z bei t+1.",
             "Maßstab „echt“ = Flächenanteil (echte Antwort im Mittel über die gültigen Richtungen ÷ Summe über alle "
             "Nachbarn). Jede Ablesung ebenfalls als Anteil über dieselben Nachbarn:",
             "Attention = Gewicht des Modells bei t+1 · Gradient = s·|J u| statt der echten Antwort · Weglassen = "
             "Antwort, wenn N fehlt · Nähe = 1 / Abstand.",
             "wichtigster gleich, Top 3 gleich: Mittel über die Zielpersonen · Spearman (Nachbarn über der Messgrenze), "
             "Deckung = Σ min(echt, Ablesung), Anteil und Reichweite: Median.",
             "Zufall: zufällige Wahl (1 / Zahl der Nachbarn) bzw. gleich verteilter Anteil.", ""]
    summary = {"modell": model, "name": label, "lauf": HERE.name, "verschiebungsart": "punkt", "szenen": len(paths),
               "weiten": {}}
    for cm in (MAIN_CM, CHECK_CM):
        level = cms.index(cm)
        rows = [row for path in paths for row in targets(path, bands, directions, shifts, level)]
        table = measures(rows)
        summary["weiten"][f"{cm}cm"] = table
        lines += block(table, cm) + [""]
        print("\n".join(block(table, cm)), flush=True)
    old = HERE / "attention_rang_ergebnis.json"
    if old.exists():
        earlier = json.loads(old.read_text(encoding="utf-8"))["modelle"].get(model, {}).get("Eingriff~Gewicht")
        if earlier:
            lines.append(f"Zum Vergleich der Rangvergleich vom 27.11. (Spitze statt Fläche, 30 cm, nur Nachbarn über der "
                         f"Messgrenze, ohne Anteile): wichtigster gleich {100 * earlier['wichtigster']:.0f} %, Top 3 "
                         f"{100 * earlier['top3']:.0f} %, Spearman {vg.de(earlier['spearman'], 2)}.")
    name = SHORT.get(model, model)
    (HERE / f"attention_flaeche_{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (HERE / f"attention_flaeche_{name}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                                        encoding="utf-8")
    print(HERE / f"attention_flaeche_{name}.txt")


if __name__ == "__main__":
    main()
