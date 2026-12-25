"""Erster Blick auf den großen Rosenlauf (noch nicht die Auswertung): Pfeil aus Maximum oder aus Durchschnitt? Und wie
stark hängt die Rangfolge der Nachbarn an der Schubweite (lohnt es, über die Weiten zu mitteln)?

    .venv/bin/python outputs/abschluss_20261115/nachbarrose_erster_blick_20261125/erster_blick.py

Daten: ``nachbarrose_t1`` (63 val-Szenen, H6-Paare, 24 Richtungen, 10/30/50 cm), Antwort von Z bei t+1.
Gültig ist eine Richtung nach der vorgeschlagenen Regel (wie ``gueltige_richtungen.py``): N kommt an keinem der 8
beobachteten Punkte einer Person näher als die Kontaktgrenze (0,275 m) und keiner Wand näher als 0,177 m, sofern es
dadurch enger wird als echt. Gezählt werden Paare, deren stärkste gültige Antwort über der Messgrenze (10 µm) liegt.

Je Paar, Weite und Halbkreis (näher = Schubrichtung weniger als 90° von der Linie N→Z am Anker):
* Maximum (Bild b): stärkste gültige Richtung, echt und Gradient (s·|J u| auf denselben gültigen Richtungen).
* Durchschnitt: mittlere Stärke über die gültigen Richtungen der Hälfte, nur als Länge. Eine eigene Richtung hat der
  Durchschnitt nicht: Der Schwerpunkt der Hälfte (Summe der Pfeile r·u) taugt nicht, weil der Halbkreis die Rose
  schneidet und sich die seitlichen Teile beider Seiten aufheben; er zeigt dann fast immer zur Mitte der Hälfte
  (geprüft am 25.11., beim Gradienten im Beispiel 25° statt 75°). Gradient genauso.
* Treffer wie H6 Regel 1: Richtung des Maximums höchstens 45° daneben und echt ÷ Gradient (Maximum) zwischen ½ und 2;
  dazu nur die Stärke aus dem Durchschnitt: echt ÷ Gradient (Durchschnitt) zwischen ½ und 2.
Über die Paare: Median, weil Verhältnisse lange Ausläufer haben (kleiner Nenner).
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from model_comparison.rose_scene_run import wall_bands  # noqa: E402

RUN = ROOT / "outputs/abschluss_20261115/nachbarrose_t1"
MODELS = {"agent_s42": "Policy s42", "gru": "Social-GRU", "teacher_d1_s42": "Teacher s42", "student": "Student"}
CONTACT_M = 0.2750649154186249
WALL_M = 0.1773190501332283  # 1-%-Quantil des Wandabstands am Anker in train (gueltige_richtungen.py: 0,177 m)
FLOOR_M = 1e-5


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def validity(obs, valid, band, directions, shifts):
    """[A,D,W]: Richtung d mit Weite w für Person n gültig? (gegen alle anderen Personen und die Wände)"""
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
            moved = obs[n][None] + shift * directions[:, None]  # [D,P,2]
            new = np.linalg.norm(moved[:, None] - obs[others][None], axis=-1)  # [D,M,P]
            person = (both[None] & (new < CONTACT_M) & (new < old[None])).any(axis=(1, 2))
            mx, my = moved[..., 0], moved[..., 1]
            new_wall = np.where((mx >= band.x_min) & (mx <= band.x_max), np.minimum(my, band.width_m - my), np.nan)
            wall = (valid[n][None] & (new_wall < WALL_M) & (new_wall < old_wall[None])).any(axis=1)
            out[n, :, w] = ~(person | wall)
    return out


def half_numbers(r, g, phi, pick):
    """Maximum und Durchschnitt einer Hälfte: (r_max, phi_max, g_max, phi_gmax, r_mean, g_mean)."""
    ri, gi, pi = r[pick], g[pick], phi[pick]
    a, b = int(np.argmax(ri)), int(np.argmax(gi))
    return ri[a], pi[a], gi[b], pi[b], ri.mean(), gi.mean()


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(-a)), np.argsort(np.argsort(-b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    bands = wall_bands()
    stamp = json.loads((RUN / "lauf.json").read_text(encoding="utf-8"))
    directions, shifts = np.asarray(stamp["richtungen"]), tuple(stamp["verschiebungen_m"])
    world = np.arctan2(directions[:, 1], directions[:, 0])
    out = [f"Erster Blick, Antwort bei t+1, nur gültige Richtungen, Paare über der Messgrenze. Median über die Paare.",
           f"echt ÷ Gradient: 1 = Gradient trifft die Stärke; Richtung: Anteil der Paare, deren stärkste Richtung echt "
           f"und Gradient höchstens 45° auseinander liegt; Treffer: Richtung ≤ 45° und Verhältnis (Maximum) ½–2; "
           f"Ø ½–2: nur die Stärke aus dem Durchschnitt im Rahmen.\n"]
    ranks = {}
    for model, label in MODELS.items():
        rows = {(w, h): [] for w in range(len(shifts)) for h in ("näher", "weiter")}
        a_values = {w: [] for w in range(len(shifts))}
        valid_share = {w: [] for w in range(len(shifts))}
        per_target = []  # je Zielperson: Stärke aller Nachbarn je Weite und gewichtet
        for path in sorted(glob.glob(str(RUN / "teile" / model / "szene_*.npz"))):
            with np.load(path) as f:
                meta = json.loads(str(f["meta"]))
                if meta["leer"]:
                    continue
                band = bands[f"{(3.0 if '-300-' in meta['aufnahme'] else 3.6):.1f}"]
                obs, valid = f["beobachtet"].astype(np.float64), f["gueltig"].astype(bool)
                targets, senders = f["ziel"], f["sender"]
                keep = ((f["rang"] < 6) | (f["begegnung"] >= 0)) & np.isfinite(f["abstand_m"])
                push = np.linalg.norm(f["schub"][..., 0, :].astype(np.float64), axis=-1)  # [Z,S,D,W]
                jac = f["jacobi"].astype(np.float64).sum(axis=3)  # [Z,Δ,S,xy] starr
            ok_dir = validity(obs, valid, band, directions, shifts)  # [A,D,W]
            for z, target in enumerate(targets):
                strength = {w: [] for w in range(len(shifts))}
                weighted = []
                for s in np.flatnonzero(keep[z]):
                    n = int(senders[s])
                    line = obs[target, -1] - obs[n, -1]
                    phi = wrap(world - np.arctan2(line[1], line[0]))
                    near = np.abs(phi) < np.pi / 2
                    J = jac[z, :, s, :]
                    grad_unit = np.linalg.norm(directions @ J.T, axis=-1)  # |J u| je Richtung
                    sens, counts = [], []
                    for w, shift in enumerate(shifts):
                        ok = ok_dir[n, :, w]
                        valid_share[w].append(ok.mean())
                        r, g = push[z, s, :, w], shift * grad_unit
                        top = r[ok].max() if ok.any() else 0.0
                        strength[w].append(top / shift if top >= FLOOR_M else np.nan)
                        sens.append(r[ok].mean() / shift if ok.any() else np.nan)
                        counts.append(ok.sum())
                        if top < FLOOR_M:
                            continue
                        halves = {}
                        for name, pick in (("näher", ok & near), ("weiter", ok & ~near)):
                            if pick.any():
                                halves[name] = half_numbers(r, g, phi, pick)
                                rows[(w, name)].append(halves[name])
                        if len(halves) == 2 and halves["weiter"][0] > 0 and halves["weiter"][4] > 0:
                            a_values[w].append((halves["näher"][0] / halves["weiter"][0],
                                                halves["näher"][4] / halves["weiter"][4]))
                    sens, counts = np.array(sens), np.array(counts, float)
                    use = np.isfinite(sens) & (counts > 0)
                    weighted.append((sens[use] * counts[use]).sum() / counts[use].sum() if use.any() else np.nan)
                per_target.append(({w: np.array(v) for w, v in strength.items()}, np.array(weighted)))
        out.append(f"== {label} ==")
        out.append(f"{'Weite':>6s} {'Hälfte':7s} {'gültig':>6s} {'Paare':>6s}  {'echt mm Max/Ø':>15s}  "
                   f"{'echt÷Grad Max/Ø':>17s}  {'Richtung':>8s}  {'Treffer':>7s}  {'Ø ½–2':>6s}")
        for w, shift in enumerate(shifts):
            for name in ("näher", "weiter"):
                v = np.array(rows[(w, name)])
                if not len(v):
                    continue
                ratio_max, ratio_mean = v[:, 0] / np.maximum(v[:, 2], 1e-15), v[:, 4] / np.maximum(v[:, 5], 1e-15)
                dir_max = np.abs(np.degrees(wrap(v[:, 1] - v[:, 3]))) <= 45
                hit_max = dir_max & (ratio_max >= 0.5) & (ratio_max <= 2)
                in_mean = (ratio_mean >= 0.5) & (ratio_mean <= 2)
                out.append(f"{shift * 100:4.0f}cm {name:7s} {100 * np.mean(valid_share[w]):5.0f}% {len(v):6d}  "
                           f"{1000 * np.median(v[:, 0]):6.2f} / {1000 * np.median(v[:, 4]):5.2f}  "
                           f"{np.median(ratio_max):7.2f} / {np.median(ratio_mean):5.2f}  "
                           f"{100 * dir_max.mean():7.0f}%  {100 * hit_max.mean():6.0f}%  {100 * in_mean.mean():5.0f}%")
            a = np.array(a_values[w])
            out.append(f"{'':6s} A = näher ÷ weiter (Median): aus Maximum {np.median(a[:, 0]):.2f}, aus Durchschnitt "
                       f"{np.median(a[:, 1]):.2f}; Durchschnitt ÷ Maximum (echt, näher): "
                       f"{np.median(np.array(rows[(w, 'näher')])[:, 4] / np.array(rows[(w, 'näher')])[:, 0]):.2f}")
        # Rangfolge über die Weiten: dieselbe Reihenfolge der Nachbarn je Zielperson?
        same, rho = {"10↔30": [], "30↔50": [], "gewichtet↔30": []}, {"10↔30": [], "30↔50": []}
        for strength, weighted in per_target:
            alive = np.isfinite(strength[0]) & np.isfinite(strength[1]) & np.isfinite(strength[2]) & np.isfinite(weighted)
            if alive.sum() < 3:
                continue
            s10, s30, s50, sw = strength[0][alive], strength[1][alive], strength[2][alive], weighted[alive]
            same["10↔30"].append(np.argmax(s10) == np.argmax(s30))
            same["30↔50"].append(np.argmax(s30) == np.argmax(s50))
            same["gewichtet↔30"].append(np.argmax(sw) == np.argmax(s30))
            rho["10↔30"].append(spearman(s10, s30))
            rho["30↔50"].append(spearman(s30, s50))
        count = len(same["10↔30"])
        out.append(f"   Rangfolge der Nachbarn ({count} Zielpersonen mit mindestens 3 Nachbarn über der Messgrenze): "
                   + ", ".join(f"wichtigster gleich {key} {100 * np.mean(val):.0f} %" for key, val in same.items())
                   + "; Spearman " + ", ".join(f"{key} {np.median(val):.2f}" for key, val in rho.items()) + "\n")
        ranks[model] = count
    text = "\n".join(out)
    print(text)
    (Path(__file__).parent / "erster_blick_ergebnis.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
