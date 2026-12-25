"""Probelauf „nur letzter Punkt“ (27.11.2026): Regel R1 für beide Verschiebungsarten auf denselben Szenen und Paaren.

    .venv/bin/python outputs/abschluss_20261115/nachbarrose_t1_punkt_probe/vergleich.py
    .venv/bin/python outputs/abschluss_20261115/nachbarrose_t1_punkt_probe/vergleich.py \
        --ordner outputs/abschluss_20261115/nachbarrose_t1_punkt      # großer Lauf, alle 63 Szenen

Entscheidung vom 27.11.: Geschoben wird nur der letzte beobachtete Punkt von N (sein Anker); die sieben
Punkte davor bleiben echt. Hätte N von Anfang an woanders gestanden, wäre auch Z anders gegangen; nur so bleibt die
beobachtete Vergangenheit aller Personen echt. Dieser Probelauf rechnet das für sechs val-Szenen (16–48 Personen) und
vergleicht mit dem Rosenlauf vom 25.11. (``nachbarrose_t1``, ganze Bahn starr) auf genau denselben Szenen,
Zielpersonen und Nachbarn. Antwort von Z bei t+1, 24 Richtungen, 10/30/50 cm.

Was sich mit der Art ändert:
* Schub: „bahn“ alle 8 Punkte + Δ (alter Lauf), „punkt“ nur Punkt 8 + Δ (dieser Ordner).
* Gradient: „bahn“ Summe der 8 Spalten von J, „punkt“ nur die Spalte des letzten Punkts. Beide kommen aus demselben
  J (Ableitung des ersten Punkts von Z nach jedem beobachteten Punkt von N), das beide Läufe gleich speichern.
* Gültigkeit: wie ``erster_blick.validity``, es zählen aber nur die verschobenen Punkte (bei „punkt“ nur der Anker;
  die anderen sieben sind echt und werden nicht enger als echt).
Alles andere wie ``randfehler.py`` (Regel R1): Paare = 6 nächste Nachbarn + Begegnungspartner, stärkste gültige Antwort
über der Messgrenze 10 µm; Hälften näher/weiter (Schubrichtung weniger/mehr als 90° von der Linie N→Z am Anker);
Gradient über alle Richtungen der Hälfte abgelesen; ist seine Richtung ungültig, wird die Hälfte nicht bewertet;
Treffer = Richtung höchstens 45° daneben und echt ÷ Gradient zwischen ½ und 2.

Dazu: Wie natürlich ist der neue letzte Schritt von N? Abweichung vom geraden Weitergehen |p8 + Δ − (2 p7 − p6)|
gegen die echten Schritte in val+train (``schubweite_aus_daten_20261124``: 95 % bis 19,8 cm, 99 % bis 25,6 cm).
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
    "erster_blick", ROOT / "outputs/abschluss_20261115/nachbarrose_erster_blick_20261125/erster_blick.py")
eb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eb)

OLD = eb.RUN  # nachbarrose_t1 (ganze Bahn), 63 Szenen
KINDS = {"bahn": "ganze Bahn", "punkt": "nur letzter Punkt"}
DEVIATION_95_M, DEVIATION_99_M = 0.198, 0.256  # Abweichung vom geraden Weitergehen in 0,4 s, alle Gehenden
WALKING_M = 0.12  # wie dichte_tempo.py: Schritt ab 12 cm (0,3 m/s) gilt als gehend


def validity(obs, valid, band, directions, shifts, weights):
    """[A,D,W] wie ``erster_blick.validity``; ``weights`` [P]: Anteil der Verschiebung je Punkt (1 … 1 = ganze Bahn).

    Ein Punkt mit Gewicht 0 bleibt, wo er ist; dort kann es nicht enger werden als echt, er sperrt also nie.
    """
    people = len(obs)
    out = np.ones((people, len(directions), len(shifts)), bool)
    for n in range(people):
        if not valid[n].any():
            continue
        others = np.arange(people) != n
        both = valid[n][None] & valid[others]
        old = np.linalg.norm(obs[n][None] - obs[others], axis=-1)
        x, y = obs[n][:, 0], obs[n][:, 1]
        inside = (x >= band.x_min) & (x <= band.x_max)
        old_wall = np.where(inside, np.minimum(y, band.width_m - y), np.nan)
        for w, shift in enumerate(shifts):
            moved = obs[n][None] + shift * weights[None, :, None] * directions[:, None]  # [D,P,2]
            new = np.linalg.norm(moved[:, None] - obs[others][None], axis=-1)  # [D,M,P]
            person = (both[None] & (new < eb.CONTACT_M) & (new < old[None])).any(axis=(1, 2))
            mx, my = moved[..., 0], moved[..., 1]
            new_wall = np.where((mx >= band.x_min) & (mx <= band.x_max), np.minimum(my, band.width_m - my), np.nan)
            wall = (valid[n][None] & (new_wall < eb.WALL_M) & (new_wall < old_wall[None])).any(axis=1)
            out[n, :, w] = ~(person | wall)
    return out


def load(path):
    with np.load(path) as file:
        return {key: file[key] for key in file.files}


def de(value, digits=0):
    return f"{value:.{digits}f}".replace(".", ",")


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(-a)), np.argsort(np.argsort(-b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    parser = argparse.ArgumentParser(description="R1: nur letzter Punkt gegen ganze Bahn")
    parser.add_argument("--ordner", default=str(HERE), help="Lauf mit --verschiebungsart punkt (Standard: Probelauf)")
    run = Path(parser.parse_args().ordner)
    run = run if run.is_absolute() else ROOT / run
    bands = eb.wall_bands()
    stamp = json.loads((run / "lauf.json").read_text(encoding="utf-8"))
    old_stamp = json.loads((OLD / "lauf.json").read_text(encoding="utf-8"))
    differ = sorted(key for key in set(stamp) | set(old_stamp) if stamp.get(key) != old_stamp.get(key))
    if differ != ["stamp_id", "verschiebungsart"] or stamp["verschiebungsart"] != "punkt":
        raise SystemExit(f"Probe und alter Lauf unterscheiden sich in {differ}")
    directions, shifts = np.asarray(stamp["richtungen"]), tuple(stamp["verschiebungen_m"])
    world = np.arctan2(directions[:, 1], directions[:, 0])
    scenes = sorted({int(Path(path).stem.split("_")[1]) for path in glob.glob(str(run / "teile" / "*" / "szene_*.npz"))})
    out = [f"„Nur letzter Punkt“ ({run.name}) gegen „ganze Bahn“ (Lauf vom 25.11.), dieselben {len(scenes)} val-Szenen "
           f"({', '.join(map(str, scenes))}), dieselben Zielpersonen und Nachbarn, Antwort von Z bei t+1.",
           "R1: Hälfte nur bewertet, wenn die Gradientenrichtung gültig ist; Treffer = Richtung ≤ 45° und echt ÷ "
           "Gradient ½–2 (Richtung und Stärke auch einzeln). Stärken als Median über die bewerteten Hälften "
           "(echt: stärkste gültige Richtung, Gradient: stärkste Richtung der Hälfte).\n"]
    checks, summary = [], {}
    for model, label in eb.MODELS.items():
        rows = {(kind, w, half): [] for kind in KINDS for w in range(len(shifts)) for half in ("näher", "weiter")}
        peak = {(kind, w): [] for kind in KINDS for w in range(len(shifts))}  # je Paar: stärkste gültige Antwort
        per_target = []
        natural = {w: [] for w in range(len(shifts))}  # je Paar und gültiger Richtung: neue Abweichung (punkt)
        gaps = {"bahn": 0.0, "weg": 0.0, "jacobi": 0.0, "gueltig_bahn": 0}
        files = sorted(glob.glob(str(run / "teile" / model / "szene_*.npz")))
        for path in files:
            new = load(path)
            meta = json.loads(str(new["meta"]))
            if meta["leer"]:
                continue
            old = load(OLD / "teile" / model / Path(path).name)
            for key in ("ziel_id", "sender_id", "rang", "begegnung"):
                if not np.array_equal(new[key], old[key]):
                    raise SystemExit(f"{model}, Szene {meta['index']}: {key} anders als im Lauf vom 25.11.")
            gaps["bahn"] = max(gaps["bahn"], float(np.abs(new["bahn"] - old["bahn"]).max()))
            gaps["weg"] = max(gaps["weg"], float(np.nanmax(np.abs(new["weg"] - old["weg"]))))
            gaps["jacobi"] = max(gaps["jacobi"], float(np.abs(new["jacobi"] - old["jacobi"]).max()))
            band = bands[f"{(3.0 if '-300-' in meta['aufnahme'] else 3.6):.1f}"]
            obs, valid = new["beobachtet"].astype(np.float64), new["gueltig"].astype(bool)
            points = obs.shape[1]
            weights = {"bahn": np.ones(points), "punkt": np.r_[np.zeros(points - 1), 1.0]}
            ok_dir = {kind: validity(obs, valid, band, directions, shifts, weights[kind]) for kind in KINDS}
            reference = eb.validity(obs, valid, band, directions, shifts)
            gaps["gueltig_bahn"] += int((ok_dir["bahn"] != reference).sum())  # muss 0 bleiben
            push = {"bahn": np.linalg.norm(old["schub"][..., 0, :].astype(np.float64), axis=-1),
                    "punkt": np.linalg.norm(new["schub"][..., 0, :].astype(np.float64), axis=-1)}  # [Z,S,D,W]
            jac = new["jacobi"].astype(np.float64)  # [Z,Δ,S,P,xy]
            jac = {"bahn": jac.sum(axis=3), "punkt": jac[:, :, :, -1, :]}
            keep = ((new["rang"] < 6) | (new["begegnung"] >= 0)) & np.isfinite(new["abstand_m"])
            for z, target in enumerate(new["ziel"]):
                strength = {kind: [] for kind in KINDS}
                for s in np.flatnonzero(keep[z]):
                    n = int(new["sender"][s])
                    line = obs[target, -1] - obs[n, -1]
                    phi = eb.wrap(world - np.arctan2(line[1], line[0]))
                    near = np.abs(phi) < np.pi / 2
                    for kind in KINDS:
                        unit = np.linalg.norm(directions @ jac[kind][z, :, s, :].T, axis=-1)  # |J u|
                        for w, shift in enumerate(shifts):
                            ok = ok_dir[kind][n, :, w]
                            r, g = push[kind][z, s, :, w], shift * unit
                            top = r[ok].max() if ok.any() else 0.0
                            peak[(kind, w)].append(top)
                            if w == 1:
                                strength[kind].append(top)
                            if top < eb.FLOOR_M:
                                continue
                            for half_name, half in (("näher", near), ("weiter", ~near)):
                                pick = ok & half
                                if not pick.any():
                                    continue
                                idx, all_idx = np.flatnonzero(pick), np.flatnonzero(half)
                                best_r, free_g = idx[np.argmax(r[idx])], all_idx[np.argmax(g[all_idx])]
                                gap = abs(np.degrees(eb.wrap(world[best_r] - world[free_g])))
                                ratio = r[best_r] / max(g[free_g], 1e-15)
                                rows[(kind, w, half_name)].append(
                                    (bool(ok[free_g]), gap <= 45, 0.5 <= ratio <= 2, r[best_r], g[free_g], ratio))
                    if valid[n, -3:].all() and np.linalg.norm(obs[n, -1] - obs[n, -2]) >= WALKING_M:
                        straight = 2 * obs[n, -2] - obs[n, -3]
                        for w, shift in enumerate(shifts):
                            moved = obs[n, -1][None] + shift * directions  # [D,2]
                            natural[w].extend(np.linalg.norm(moved - straight, axis=-1)[ok_dir["punkt"][n, :, w]])
                per_target.append({kind: np.array(value) for kind, value in strength.items()})
        checks.append(f"{label}: {len(files)} Szenen; gegen den Lauf vom 25.11.: Grundlauf {1e6 * gaps['bahn']:.2f} µm, "
                      f"Weglassen {1e6 * gaps['weg']:.2f} µm, Gradient J {gaps['jacobi']:.1e}, Gültigkeit „ganze "
                      f"Bahn“ wie erster_blick in allen Fällen: {gaps['gueltig_bahn'] == 0}")
        out.append(f"== {label} ==")
        out.append(f"{'Weite':>6s} {'Hälfte':7s} {'Art':18s} {'Paare':>5s} {'bewertet':>8s} {'Treffer':>7s} "
                   f"{'Richtung':>8s} {'Stärke':>6s}  {'echt mm':>8s} {'Grad. mm':>8s} {'echt÷Grad.':>10s}")
        summary[model] = {}
        for w, shift in enumerate(shifts):
            for half_name in ("näher", "weiter"):
                for kind, kind_label in KINDS.items():
                    v = rows[(kind, w, half_name)]
                    if not v:
                        continue
                    judged, direction_ok, size_ok, real, grad, ratio = (np.array(column) for column in zip(*v))
                    judged = judged.astype(bool)
                    hit = judged & direction_ok.astype(bool) & size_ok.astype(bool)
                    hits = 100 * hit[judged].mean()
                    summary[model][(kind, shift, half_name)] = hits
                    out.append(f"{100 * shift:4.0f}cm {half_name:7s} {kind_label:18s} {len(v):5d} "
                               f"{100 * judged.mean():7.0f}% {hits:6.0f}% "
                               f"{100 * direction_ok[judged].mean():7.0f}% {100 * size_ok[judged].mean():5.0f}%  "
                               f"{1000 * np.median(real[judged]):8.2f} {1000 * np.median(grad[judged]):8.2f} "
                               f"{np.median(ratio[judged]):10.2f}")
            both = np.array(peak[("punkt", w)]), np.array(peak[("bahn", w)])
            alive = (both[0] >= eb.FLOOR_M) & (both[1] >= eb.FLOOR_M)
            deviation = np.array(natural[w])
            out.append(f"{'':6s} stärkste gültige Antwort, letzter Punkt ÷ ganze Bahn (Median über {alive.sum()} Paare): "
                       f"{np.median(both[0][alive] / both[1][alive]):.1f}; neuer letzter Schritt von N weicht "
                       f"mehr ab als 95 % / 99 % der echten Schritte: {100 * (deviation > DEVIATION_95_M).mean():.0f} % / "
                       f"{100 * (deviation > DEVIATION_99_M).mean():.0f} % der gültigen Schübe "
                       f"(Median {100 * np.median(deviation):.0f} cm)")
        same, rho = [], []
        for strength in per_target:
            a, b = strength["punkt"], strength["bahn"]
            alive = (a >= eb.FLOOR_M) & (b >= eb.FLOOR_M)
            if alive.sum() < 3:
                continue
            same.append(np.argmax(a[alive]) == np.argmax(b[alive]))
            rho.append(spearman(a[alive], b[alive]))
        out.append(f"   Rangfolge bei 30 cm ({len(same)} Zielpersonen mit mindestens 3 Nachbarn über der Messgrenze): "
                   f"wichtigster Nachbar gleich wie bei ganzer Bahn {100 * np.mean(same):.0f} %, Spearman (Median) "
                   f"{np.median(rho):.2f}\n")
    out.append("Prüfungen (beide Läufe rechnen Grundlauf, Weglassen und Gradient gleich; nur der Schub unterscheidet sich):")
    out += [f"  {line}" for line in checks]
    text = "\n".join(out)
    print(text)
    (run / "vergleich_ergebnis.txt").write_text(text + "\n", encoding="utf-8")
    (run / "vergleich_ergebnis.json").write_text(json.dumps(
        {model: {f"{kind}|{shift}|{half}": value for (kind, shift, half), value in values.items()}
         for model, values in summary.items()}, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
