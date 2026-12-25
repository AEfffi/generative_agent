"""Erster Blick: Nennen Eingriff, Gradient und Gewicht (Attention) denselben wichtigsten Nachbarn? (25.11., abends)

    PYTHONPATH=.:src nice -n 10 .venv/bin/python outputs/abschluss_20261115/nachbarrose_erster_blick_20261125/attention_rang.py

Daten und Paare wie ``erster_blick.py`` (63 val-Szenen, H6-Paare, t+1). Je Zielperson werden ihre Nachbarn viermal
geordnet (nur die Rangfolge zählt, weil die Größen nicht vergleichbar sind):
* Eingriff: stärkste gültige Antwort beim 30-cm-Schub (Gültigkeit wie in der Auswertung).
* Gradient: stärkste Vorhersage s·|J u| über alle 24 Richtungen bei 30 cm (abgelesen, ohne Gültigkeit).
* Gewicht: das Mischgewicht des Modells bei t+1 (MoFlow Attention des Decoders, Social-GRU und Policy Paargewicht).
* Weglassen: Änderung bei t+1, wenn der Nachbar ganz fehlt.
Gezählt werden Zielpersonen mit mindestens 3 Nachbarn, deren Eingriff über der Messgrenze liegt. Ausgegeben:
„wichtigster gleich“ (Top-1 stimmt überein), „Top 3 gleich“ (Anteil gemeinsamer Nachbarn unter den drei ersten),
Spearman (Median über die Zielpersonen) und als Bezug „Zufall“: wie oft eine zufällige Rangfolge den wichtigsten
Nachbarn trifft (Mittel von 1 / Zahl der Nachbarn über der Messgrenze; für Top 3 entsprechend 3 / Zahl). Zweite
Tabelle (Pflichtpunkt „Modelle untereinander“, nur erster Blick): Nennen zwei Modelle beim Eingriff denselben
wichtigsten Nachbarn derselben Zielperson? In Klammern der Zufall dafür: |A ∩ B| / (|A| · |B|) mit A, B = Nachbarn
über der Messgrenze bei den beiden Modellen, gemittelt über die gemeinsamen Zielpersonen. Alles zusätzlich als
``attention_rang_ergebnis.json`` (für das Bild in ``attention_rang_bild.py``).

Nur letzter Punkt (27.11.): ``--verschiebungsart punkt`` liest den Lauf ``nachbarrose_t1_punkt`` (nur der letzte
beobachtete Punkt von N verschoben). Eingriff = dessen Schübe, Gültigkeit nur für den verschobenen Punkt
(``vergleich.validity``), Gradient = Spalte des letzten Punkts in ``jacobi`` statt Summe über die 8 Punkte. Gewicht und
Weglassen sind in beiden Läufen gleich (geprüft in ``vergleich.py``). Ausgabe dann in den Ordner des Punkt-Laufs; der
Standard „bahn“ rechnet unverändert wie am 25.11.

    PYTHONPATH=.:src .venv/bin/python outputs/abschluss_20261115/nachbarrose_erster_blick_20261125/attention_rang.py \
        --verschiebungsart punkt
"""
import argparse
import glob
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("erster_blick", HERE / "erster_blick.py")
eb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eb)
spec = importlib.util.spec_from_file_location("vergleich", HERE.parent / "nachbarrose_t1_punkt_probe" / "vergleich.py")
vg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vg)
RUNS = {"bahn": (eb.RUN, HERE), "punkt": (HERE.parent / "nachbarrose_t1_punkt",) * 2}  # (Lauf, Ausgabeordner)
SHIFT_LEVEL = 1  # 30 cm
METHODS = ("Eingriff", "Gradient", "Gewicht", "Weglassen")
PAIRS = (("Eingriff", "Gradient"), ("Eingriff", "Gewicht"), ("Gradient", "Gewicht"), ("Eingriff", "Weglassen"))


def rankings(model, bands, directions, shifts, kind="bahn"):
    """{(Szene, Zielperson): {Methode: Werte je Sender}, 'sender': Sender-IDs}"""
    out = {}
    for path in sorted(glob.glob(str(RUNS[kind][0] / "teile" / model / "szene_*.npz"))):
        with np.load(path) as f:
            meta = json.loads(str(f["meta"]))
            if meta["leer"]:
                continue
            band = bands[f"{(3.0 if '-300-' in meta['aufnahme'] else 3.6):.1f}"]
            obs, valid = f["beobachtet"].astype(np.float64), f["gueltig"].astype(bool)
            keep = ((f["rang"] < 6) | (f["begegnung"] >= 0)) & np.isfinite(f["abstand_m"])
            push = np.linalg.norm(f["schub"][..., 0, :].astype(np.float64), axis=-1)[..., SHIFT_LEVEL]  # [Z,S,D]
            jac = f["jacobi"].astype(np.float64)  # [Z,Δ,S,P,xy]
            jac = jac.sum(axis=3) if kind == "bahn" else jac[:, :, :, -1, :]  # [Z,Δ,S,xy]
            weight = f["gewicht"][..., 0].astype(np.float64)  # [Z,S]
            removal = np.linalg.norm(f["weg"][..., 0, :].astype(np.float64), axis=-1)  # [Z,S]
            targets, senders, target_ids, sender_ids = f["ziel"], f["sender"], f["ziel_id"], f["sender_id"]
        if kind == "bahn":
            ok = eb.validity(obs, valid, band, directions, shifts)[..., SHIFT_LEVEL]  # [A,D]
        else:  # nur der letzte Punkt wird verschoben und geprüft
            weights = np.r_[np.zeros(obs.shape[1] - 1), 1.0]
            ok = vg.validity(obs, valid, band, directions, shifts, weights)[..., SHIFT_LEVEL]
        for z in range(len(targets)):
            picked = np.flatnonzero(keep[z])
            values = {name: [] for name in METHODS}
            for s in picked:
                gate = ok[int(senders[s])]
                values["Eingriff"].append(push[z, s][gate].max() if gate.any() else 0.0)
                values["Gradient"].append(shifts[SHIFT_LEVEL] * np.linalg.norm(directions @ jac[z, :, s].T, axis=-1).max())
                values["Gewicht"].append(weight[z, s])
                values["Weglassen"].append(removal[z, s])
            out[(int(meta["index"]), int(target_ids[z]))] = {"sender": sender_ids[picked],
                                                             **{k: np.array(v) for k, v in values.items()}}
    return out


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(-a)), np.argsort(np.argsort(-b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    parser = argparse.ArgumentParser(description="Rangvergleich Eingriff, Gradient, Gewicht, Weglassen")
    parser.add_argument("--verschiebungsart", choices=tuple(RUNS), default="bahn",
                        help="bahn: Lauf vom 25.11. (ganze Bahn); punkt: nur der letzte beobachtete Punkt (27.11.)")
    kind = parser.parse_args().verschiebungsart
    run, out_dir = RUNS[kind]
    bands = eb.wall_bands()
    stamp = json.loads((run / "lauf.json").read_text(encoding="utf-8"))
    if stamp.get("verschiebungsart", "bahn") != kind:
        raise SystemExit(f"{run.name} ist mit der Art {stamp.get('verschiebungsart')} gerechnet, nicht {kind}")
    directions, shifts = np.asarray(stamp["richtungen"]), tuple(stamp["verschiebungen_m"])
    lines = ([f"Nur letzter Punkt: Eingriff und Gradient für den verschobenen letzten beobachteten Punkt von N "
              f"({run.name}); Gewicht und Weglassen wie bei der ganzen Bahn."] if kind == "punkt" else [])
    lines += ["Erster Blick: Rangfolge der Nachbarn je Zielperson nach Eingriff (30 cm, gültige Richtungen), Gradient",
             "(30 cm, alle Richtungen), Gewicht/Attention (t+1) und Weglassen (t+1). Zielpersonen mit mindestens 3",
             "Nachbarn über der Messgrenze. Werte: wichtigster gleich / Top 3 gleich / Spearman (Median).",
             "Zufall = wichtigster gleich bei zufälliger Rangfolge (Mittel von 1 / Zahl der Nachbarn über der Messgrenze).\n"]
    top, alive_ids, summary = {}, {}, {"modelle": {}, "untereinander": {}}
    if kind != "bahn":
        summary["verschiebungsart"] = kind  # die Datei vom 25.11. bleibt unverändert
    header = f"{'Modell':12s} {'Ziele':>5s} {'Zufall':>6s}  " + "  ".join(f"{a + ' ~ ' + b:>27s}" for a, b in PAIRS)
    lines.append(header)
    for model, label in eb.MODELS.items():
        ranks = rankings(model, bands, directions, shifts, kind)
        cells = {pair: ([], [], []) for pair in PAIRS}
        chance = []
        top[model], alive_ids[model] = {}, {}
        for key, values in ranks.items():
            alive = values["Eingriff"] >= eb.FLOOR_M
            if alive.sum() < 3:
                continue
            chance.append(1.0 / alive.sum())
            top[model][key] = int(values["sender"][np.argmax(values["Eingriff"])])
            alive_ids[model][key] = set(values["sender"][alive].tolist())
            for a, b in PAIRS:
                va, vb = values[a][alive], np.nan_to_num(values[b][alive])
                first, second, third = cells[(a, b)]
                first.append(np.argmax(va) == np.argmax(vb))
                second.append(len(set(np.argsort(-va)[:3]) & set(np.argsort(-vb)[:3])) / 3)
                third.append(spearman(va, vb))
        count = len(chance)
        lines.append(f"{label:12s} {count:5d} {100 * np.mean(chance):4.0f} %  " + "  ".join(
            f"{100 * np.mean(c[0]):5.0f} % / {100 * np.mean(c[1]):3.0f} % / {np.median(c[2]):5.2f}"
            .rjust(27) for c in (cells[pair] for pair in PAIRS)))
        summary["modelle"][model] = {
            "name": label, "ziele": count, "zufall_wichtigster": float(np.mean(chance)),
            "zufall_top3": float(np.mean(3 * np.asarray(chance))),
            **{f"{a}~{b}": {"wichtigster": float(np.mean(c[0])), "top3": float(np.mean(c[1])),
                            "spearman": float(np.median(c[2]))} for (a, b), c in cells.items()}}
    lines.append("\nModelle untereinander (Eingriff, 30 cm): Anteil der gemeinsamen Zielpersonen mit demselben wichtigsten "
                 "Nachbarn (in Klammern: Zufall)")
    names = list(eb.MODELS)
    lines.append(f"{'':12s} " + " ".join(f"{eb.MODELS[name]:>14s}" for name in names))
    for first in names:
        row = []
        summary["untereinander"][first] = {}
        for second in names:
            shared = sorted(set(top[first]) & set(top[second]))
            share = float(np.mean([top[first][k] == top[second][k] for k in shared])) if shared else None
            by_chance = float(np.mean([len(alive_ids[first][k] & alive_ids[second][k])
                                       / (len(alive_ids[first][k]) * len(alive_ids[second][k]))
                                       for k in shared])) if shared else None
            summary["untereinander"][first][second] = {"anteil": share, "zufall": by_chance, "ziele": len(shared)}
            row.append(f"{100 * share:5.0f} % ({100 * by_chance:2.0f} %)" if shared else " " * 14)
        lines.append(f"{eb.MODELS[first]:12s} " + " ".join(row))
    text = "\n".join(lines)
    print(text)
    (out_dir / "attention_rang_ergebnis.txt").write_text(text + "\n", encoding="utf-8")
    (out_dir / "attention_rang_ergebnis.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                                       encoding="utf-8")


if __name__ == "__main__":
    main()
