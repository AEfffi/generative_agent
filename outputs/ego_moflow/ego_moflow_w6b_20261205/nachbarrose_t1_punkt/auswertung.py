"""Nachbarrose von CAT-K (Ego-MoFlow W6b-A/B) und dem alten Ego-MoFlow neben den vier Modellen des Hauptlaufs.

    PYTHONPATH=.:src .venv/bin/python -W ignore outputs/ego_moflow/ego_moflow_w6b_20261205/nachbarrose_t1_punkt/auswertung.py

Wunsch (10.12.2026): für CAT-K die Nachbarverschiebung mit dem Gradienten vergleichen, die Rosetten
und die Attention-Auswertung. Gerechnet mit ``model_comparison.explain_t1_ego_moflow`` und genau den Einstellungen des
Hauptlaufs ``outputs/abschluss_20261115/nachbarrose_t1_punkt`` (Stempel 48f8d911ca5d123a: 63 val-Szenen, dieselben
Zielpersonen und Nachbarn, nur der letzte beobachtete Punkt von N verschoben, 24 Richtungen, 10/30/50 cm, Antwort von
Z bei t+1). Hauptweite 10 cm (Festlegung 29.11.), 30 cm als Belastungsprobe. Hier wird nur ausgewertet, mit den
Funktionen der vorhandenen Skripte (``vergleich.py``, ``attention_flaeche.py``):

1. Prüfungen: gleicher Stempel, gleiche Zielpersonen und Nachbarn wie der Hauptlauf, Grundlauf gleich der normalen
   Vorhersage, Nullzeilen, Gegenprobe Weglassen per Maske gegen echtes Streichen.
2. Gradient gegen Eingriff, Regel R1 wie ``vergleich.py`` (nur letzter Punkt): Paare = 6 nächste Nachbarn +
   Begegnungspartner; je Hälfte (näher/weiter) Treffer = Richtung höchstens 45° daneben und echt ÷ Gradient ½–2; eine
   Hälfte mit ungültiger Gradientenrichtung wird nicht bewertet. Für die vier Modelle des Hauptlaufs wird dieselbe
   Rechnung gemacht; sie muss die Zahlen von ``vergleich_ergebnis.json`` genau treffen.
   Neu bei Ego-MoFlow: Die Wahl (Medoid der 20 Kandidaten) kann durch einen Schub kippen; der Gradient läuft bei
   festgehaltener Wahl und sieht das nicht (Gemini W5). Darum: Anteil der gültigen Schübe, bei denen die Wahl von Z
   wechselt, und R1 getrennt nach Hälften ohne und mit Wechsel in der stärksten echten Richtung.
3. Wer beeinflusst Z (Eingriff): Stärke je Paar (stärkste gültige Antwort, Median und 90 %), Bündelung (Anteil des
   wichtigsten, der 3 und 10 wichtigsten Nachbarn am Flächenanteil), Reichweite 90 %, von vorn; dazu, ob die Modelle
   untereinander denselben wichtigsten Nachbarn nennen.
4. Attention gegen Eingriff wie ``attention_flaeche.py``: Maßstab Flächenanteil, Ablesungen Attention, Gradient,
   Weglassen, Nähe. Bei Ego-MoFlow zwei Lesarten der Attention (Gemini F8): Schicht 1 (``gewicht``) und Attention
   Rollout über alle 6 Schichten (``gewicht_rollout``).

Schreibt ``ergebnis.txt`` und ``ergebnis.json`` in diesen Ordner. ``--probe``: nur die Szenen, die alle drei
Ego-MoFlow-Modelle schon haben, auch bei den vier anderen Modellen (fairer erster Blick während des Laufs); schreibt
dann ``ergebnis_probe.txt`` und ``.json`` und prüft R1 nicht gegen ``vergleich.py`` (das hat alle 63 Szenen).
"""
import argparse
import contextlib
import glob
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
MAIN = ROOT / "outputs/abschluss_20261115/nachbarrose_t1_punkt"


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


af = module("attention_flaeche", MAIN / "attention_flaeche.py")
vg, eb = af.vg, af.vg.eb
EGO = {"egomf_w6b_a": "CAT-K A (mit Anker)", "egomf_w6b_b": "CAT-K B (ohne Anker)", "egomf_student": "Ego-MoFlow alt"}
REFERENCE = {"agent_s42": "Agenten-Policy s42", "gru": "Social-GRU", "teacher_d1_s42": "MoFlow Teacher D1 s42",
             "student": "MoFlow Student"}
MODELS = {**{name: (HERE, label) for name, label in EGO.items()},
          **{name: (MAIN, label) for name, label in REFERENCE.items()}}
LEVELS_CM = (10, 30)
ONLY: set[str] | None = None  # --probe: nur diese Dateinamen


def paths(name):
    folder = MODELS[name][0]
    found = sorted(glob.glob(str(folder / "teile" / name / "szene_*.npz")))
    return found if ONLY is None else [path for path in found if Path(path).name in ONLY]


def pct(value, digits=0):
    return "–" if value is None or not np.isfinite(value) else f"{100 * value:.{digits}f} %".replace(".", ",")


# 1. Prüfungen ---------------------------------------------------------------------------------------------------

def checks():
    stamp, own = (json.loads((folder / "lauf.json").read_text(encoding="utf-8")) for folder in (MAIN, HERE))
    if own["stamp_id"] != stamp["stamp_id"]:
        raise SystemExit(f"Anderer Stempel als der Hauptlauf: {own['stamp_id']} statt {stamp['stamp_id']}")
    out = {"stempel": stamp["stamp_id"], "modelle": {}}
    for name in EGO:
        files = paths(name)
        worst = {"grundlauf_m": 0.0, "null_m": 0.0, "nullzeilen_mit_anderer_wahl": 0, "auswahl_anders": 0}
        for path in files:
            data = vg.load(path)
            meta = json.loads(str(data["meta"]))
            reference = vg.load(MAIN / "teile" / "agent_s42" / Path(path).name)
            if json.loads(str(reference["meta"]))["leer"] != meta["leer"]:
                raise SystemExit(f"{name}, Szene {meta['index']}: leer/nicht leer anders als im Hauptlauf")
            if meta["leer"]:
                continue
            for key in ("ziel_id", "sender_id", "rang", "begegnung", "abstand_m"):
                if not np.array_equal(data[key], reference[key], equal_nan=True):
                    worst["auswahl_anders"] += 1
            worst["grundlauf_m"] = max(worst["grundlauf_m"], float(data["grundlauf_abweichung_m"]))
            worst["null_m"] = max(worst["null_m"], float(data["null_m"]))
            worst["nullzeilen_mit_anderer_wahl"] += int(data["wechsel_null"])
        probe = [json.loads(Path(item).read_text(encoding="utf-8"))
                 for item in sorted(glob.glob(str(HERE / "pruefungen" / f"{name}_szene_*.json")))]
        worst["weglassen_maske_gegen_streichen_m"] = max(
            [item.get("weglassen_maske_gegen_streichen_m", np.nan) for item in probe], default=None)
        out["modelle"][name] = {"szenen": len(files), **worst}
    return out


# 2. Gradient gegen Eingriff (R1) -------------------------------------------------------------------------------

def r1(files, bands, directions, shifts):
    """Wie ``vergleich.py`` (Art „punkt“): Hälften und Stärken je Weite, dazu die Wechsel der Wahl."""
    world = np.arctan2(directions[:, 1], directions[:, 0])
    halves = {(w, half): [] for w in range(len(shifts)) for half in ("näher", "weiter")}
    peak = {w: [] for w in range(len(shifts))}
    flips = {w: [] for w in range(len(shifts))}  # je gültigem Schub der R1-Paare: Wahl von Z gewechselt?
    removal = []
    for path in files:
        data = vg.load(path)
        meta = json.loads(str(data["meta"]))
        if meta["leer"]:
            continue
        band = bands[f"{(3.0 if '-300-' in meta['aufnahme'] else 3.6):.1f}"]
        obs, valid = data["beobachtet"].astype(np.float64), data["gueltig"].astype(bool)
        ok_dir = vg.validity(obs, valid, band, directions, shifts, np.r_[np.zeros(obs.shape[1] - 1), 1.0])
        push = np.linalg.norm(data["schub"][..., 0, :].astype(np.float64), axis=-1)  # [Z,S,D,W]
        jac = data["jacobi"].astype(np.float64)[:, :, :, -1, :]  # [Z,Δ,S,xy], Spalte des letzten Punkts
        switched = data.get("wechsel_schub")
        keep = ((data["rang"] < 6) | (data["begegnung"] >= 0)) & np.isfinite(data["abstand_m"])
        for z, target in enumerate(data["ziel"]):
            for s in np.flatnonzero(keep[z]):
                n = int(data["sender"][s])
                line = obs[target, -1] - obs[n, -1]
                phi = eb.wrap(world - np.arctan2(line[1], line[0]))
                near = np.abs(phi) < np.pi / 2
                unit = np.linalg.norm(directions @ jac[z, :, s, :].T, axis=-1)  # |J u|
                if switched is not None:
                    removal.append(int(data["wechsel_weg"][z, s]) == 1)
                for w, shift in enumerate(shifts):
                    ok = ok_dir[n, :, w]
                    r, g = push[z, s, :, w], shift * unit
                    top = r[ok].max() if ok.any() else 0.0
                    peak[w].append(top)
                    if switched is not None:
                        flips[w].extend((switched[z, s, ok, w] == 1).tolist())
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
                        flip = switched is not None and int(switched[z, s, best_r, w]) == 1
                        halves[(w, half_name)].append(
                            (bool(ok[free_g]), gap <= 45, 0.5 <= ratio <= 2, flip, r[best_r], g[free_g], ratio))
    out = {"r1": {}, "staerke": {}, "wechsel": {}}
    for w, shift in enumerate(shifts):
        cm = int(round(100 * shift))
        for half_name in ("näher", "weiter"):
            rows = halves[(w, half_name)]
            judged, direction, size, flip, real, grad, ratio = (np.array(column) for column in zip(*rows))
            judged = judged.astype(bool)
            hit = judged & direction.astype(bool) & size.astype(bool)
            flip = flip.astype(bool)
            out["r1"][f"{cm}|{half_name}"] = {
                "paare": len(rows), "bewertet": float(judged.mean()), "treffer": float(hit[judged].mean()),
                "richtung": float(direction[judged].mean()), "staerke": float(size[judged].mean()),
                "echt_mm": float(1000 * np.median(real[judged])), "gradient_mm": float(1000 * np.median(grad[judged])),
                "echt_durch_gradient": float(np.median(ratio[judged])),
                "wechsel_an_der_staerksten": float(flip[judged].mean()),
                "treffer_ohne_wechsel": float(hit[judged & ~flip].mean()) if (judged & ~flip).any() else None,
                "treffer_mit_wechsel": float(hit[judged & flip].mean()) if (judged & flip).any() else None}
        values = 1000 * np.array(peak[w])
        values = values[values >= 1000 * eb.FLOOR_M]
        q = np.percentile(values, [50, 90])
        out["staerke"][f"{cm}"] = {"paare": int(len(values)), "median_mm": float(q[0]), "p90_mm": float(q[1])}
        if flips[w]:
            out["wechsel"][f"{cm}"] = float(np.mean(flips[w]))
    if removal:
        out["wechsel"]["weglassen"] = float(np.mean(removal))
    return out


# 3. und 4. Anteile und Attention -------------------------------------------------------------------------------

@contextlib.contextmanager
def rollout_as_attention():
    """``attention_flaeche.targets`` liest ``gewicht``; für den Rollout steht dort solange ``gewicht_rollout``."""
    original = vg.load

    def load(path):
        data = original(path)
        if "gewicht_rollout" in data:  # leere Szenen tragen nur ``meta``
            data["gewicht"] = data["gewicht_rollout"]
        return data

    vg.load = load
    try:
        yield
    finally:
        vg.load = original


def shares(files, bands, directions, shifts, level):
    """{(Szene, Ziel-ID): (Sender-IDs, echter Flächenanteil)} wie ``attention_flaeche.targets`` (gleiche Auswahl)."""
    out = {}
    for path in files:
        data = vg.load(path)
        meta = json.loads(str(data["meta"]))
        if meta["leer"]:
            continue
        band = bands[f"{(3.0 if '-300-' in meta['aufnahme'] else 3.6):.1f}"]
        obs, valid = data["beobachtet"].astype(np.float64), data["gueltig"].astype(bool)
        ok = vg.validity(obs, valid, band, directions, shifts, np.r_[np.zeros(obs.shape[1] - 1), 1.0])[..., level]
        push = np.linalg.norm(data["schub"][..., level, 0, :].astype(np.float64), axis=-1)  # [Z,S,D]
        for z in range(len(data["ziel"])):
            others = np.isfinite(data["abstand_m"][z])
            gate = ok[data["sender"][others].astype(int)]
            usable = gate.any(axis=1)
            picked, gate = np.flatnonzero(others)[usable], gate[usable]
            real = np.where(gate, push[z, picked], np.nan)
            if (np.nanmax(real, axis=1) >= eb.FLOOR_M).sum() < 3:
                continue
            mean = np.nanmean(real, axis=1)
            out[(meta["index"], int(data["ziel_id"][z]))] = (data["sender_id"][picked], mean / mean.sum())
    return out


def concentration(rows):
    ordered = [np.sort(np.nan_to_num(row["echt"]))[::-1] for row in rows]
    return {"wichtigster": float(np.median([o[0] for o in ordered])),
            "top3": float(np.median([o[:3].sum() for o in ordered])),
            "top10": float(np.median([o[:10].sum() for o in ordered]))}


def near_far(rows, near_m=1.5, far_m=4.0):
    """Wirkt ein naher Nachbar stärker als ein ferner? Je Zielperson mittlerer echter Anteil der Nachbarn unter
    ``near_m`` ÷ dem der Nachbarn über ``far_m`` (Median über Zielpersonen mit beiden), dazu Spearman Anteil ~ Nähe."""
    ratio, rank = [], []
    for row in rows:
        distance, share = row["abstand"], row["echt"]
        near, far = share[distance < near_m], share[distance > far_m]
        if len(near) and len(far) and far.mean() > 0:
            ratio.append(near.mean() / far.mean())
        rank.append(vg.spearman(share, 1.0 / distance))
    return {"nah_durch_fern_median": float(np.median(ratio)), "ziele": len(ratio),
            "spearman_naehe_median": float(np.median(rank))}


def agreement(first, second):
    """Zwei Modelle: wichtigster Nachbar gleich und Deckung Σ min der Flächenanteile, über gemeinsame Zielpersonen."""
    same, cover = [], []
    for key in sorted(set(first) & set(second)):
        (ids_a, a), (ids_b, b) = first[key], second[key]
        if not np.array_equal(ids_a, ids_b):
            raise SystemExit(f"Szene {key}: Nachbarn verschieden")
        same.append(np.argmax(a) == np.argmax(b))
        cover.append(np.minimum(a, b).sum())
    return {"ziele": len(same), "wichtigster_gleich": float(np.mean(same)), "deckung_median": float(np.median(cover))}


def main():
    global ONLY
    parser = argparse.ArgumentParser(description="Nachbarrose von CAT-K neben den vier Modellen des Hauptlaufs")
    parser.add_argument("--probe", action="store_true", help="nur Szenen, die alle drei Ego-MoFlow-Modelle haben")
    probe = parser.parse_args().probe
    if probe:
        ONLY = set.intersection(*({Path(path).name for path in glob.glob(str(HERE / "teile" / name / "szene_*.npz"))}
                                  for name in EGO))
    stamp = json.loads((MAIN / "lauf.json").read_text(encoding="utf-8"))
    directions, shifts = np.asarray(stamp["richtungen"]), tuple(stamp["verschiebungen_m"])
    cms = [int(round(100 * s)) for s in shifts]
    bands = eb.wall_bands()
    result = {"stempel": stamp["stamp_id"], "pruefungen": checks(), "modelle": {}}
    reference_r1 = json.loads((MAIN / "vergleich_ergebnis.json").read_text(encoding="utf-8"))
    share_tables = {cm: {} for cm in LEVELS_CM}
    for name, (folder, label) in MODELS.items():
        files = paths(name)
        entry = {"name": label, "szenen": len(files), **r1(files, bands, directions, shifts)}
        if name in REFERENCE and not probe:  # dieselbe Rechnung wie vergleich.py: muss genau dieselben Treffer geben
            for key, value in entry["r1"].items():
                cm, half = key.split("|")
                old = reference_r1[name][f"punkt|{float(cm) / 100}|{half}"]
                if abs(100 * value["treffer"] - old) > 1e-9:
                    raise SystemExit(f"{label} {key}: R1 {100 * value['treffer']} statt {old} wie vergleich.py")
        for cm in LEVELS_CM:
            level = cms.index(cm)
            rows = [row for path in files for row in af.targets(path, bands, directions, shifts, level)]
            entry[f"anteil_{cm}cm"] = concentration(rows)
            entry[f"nah_fern_{cm}cm"] = near_far(rows)
            entry[f"test_{cm}cm"] = af.measures(rows)
            if name in EGO:
                with rollout_as_attention():
                    rows = [row for path in files for row in af.targets(path, bands, directions, shifts, level)]
                entry[f"test_{cm}cm_rollout"] = {"Attention": af.measures(rows)["Attention"]}
            share_tables[cm][name] = shares(files, bands, directions, shifts, level)
        result["modelle"][name] = entry
        print(label, len(files), "Szenen", flush=True)
    result["untereinander"] = {f"{cm}cm": {f"{a}~{b}": agreement(share_tables[cm][a], share_tables[cm][b])
                                           for a in EGO for b in MODELS if a != b}
                               for cm in LEVELS_CM}
    result["szenen"] = None if ONLY is None else sorted(int(name[6:10]) for name in ONLY)
    write(result, cms, "_probe" if probe else "")


def write(result, cms, suffix=""):
    models = result["modelle"]
    scenes = ("63 val-Szenen" if result["szenen"] is None
              else f"Probe: nur die val-Szenen {', '.join(map(str, result['szenen']))}, bei allen Modellen")
    lines = [f"Nachbarrose t+1 von CAT-K und Ego-MoFlow alt, Stempel {result['stempel']} ({scenes}, dieselben "
             "Zielpersonen und Nachbarn wie Policy, GRU und MoFlow; nur der letzte beobachtete Punkt von N verschoben, "
             "24 Richtungen; Antwort von Z bei t+1). Hauptweite 10 cm, 30 cm als Belastungsprobe.",
             "CAT-K = Ego-MoFlow W6b (Feinabstimmung im geschlossenen Kreis), A mit Fächer-Anker, B ohne; alle drei "
             "Ego-MoFlow-Zeilen mit fester Wahl (Medoid der 20 Kandidaten), also eine Welt wie bei den anderen.", ""]
    lines.append("1. Prüfungen")
    for name, check in result["pruefungen"]["modelle"].items():
        lines.append(f"  {EGO[name]}: {check['szenen']} Szenen; Auswahl wie im Hauptlauf in allen Szenen: "
                     f"{check['auswahl_anders'] == 0}; Grundlauf gegen normale Vorhersage höchstens "
                     f"{1e6 * check['grundlauf_m']:.2f} µm; Nullzeilen {1e6 * check['null_m']:.2f} µm, mit anderer "
                     f"Wahl {check['nullzeilen_mit_anderer_wahl']}; Weglassen per Maske gegen echtes Streichen "
                     + ("–" if check["weglassen_maske_gegen_streichen_m"] is None
                        else f"{1e6 * check['weglassen_maske_gegen_streichen_m']:.2f} µm"))
    lines += ["", "2. Gradient gegen Eingriff (R1): Treffer = Richtung ≤ 45° und echt ÷ Gradient ½–2; Anteil der "
              "bewerteten Hälften. Paare = 6 nächste Nachbarn + Begegnungspartner.",
              f"  {'Modell':22s} {'Weite':>5s} {'näher':>7s} {'weiter':>7s}   {'Richtung n/w':>13s} "
              f"{'Stärke n/w':>11s}   {'echt÷Grad. n/w':>15s}   {'Wahl kippt':>10s}   {'ohne Kippen n/w':>16s}"]
    for name, entry in models.items():
        for cm in (10, 30, 50):
            near, far = entry["r1"][f"{cm}|näher"], entry["r1"][f"{cm}|weiter"]
            flip = entry["wechsel"].get(f"{cm}")
            calm = (f"{pct(near['treffer_ohne_wechsel'])} / {pct(far['treffer_ohne_wechsel'])}"
                    if name in EGO else "")
            lines.append(f"  {entry['name'] if cm == 10 else '':22s} {cm:3d}cm {pct(near['treffer']):>7s} "
                         f"{pct(far['treffer']):>7s}   {pct(near['richtung']):>5s} / {pct(far['richtung']):>5s} "
                         f"{pct(near['staerke']):>5s} / {pct(far['staerke']):>5s}   "
                         f"{vg.de(near['echt_durch_gradient'], 2):>6s} / {vg.de(far['echt_durch_gradient'], 2):>6s}   "
                         f"{pct(flip, 1) if flip is not None else '':>10s}   {calm:>16s}")
    lines.append("  Wahl kippt = Anteil der gültigen Schübe, bei denen Z einen anderen der 20 Kandidaten wählt (nur "
                 "Ego-MoFlow); ohne Kippen = R1 nur über Hälften, in deren stärkster echter Richtung die Wahl bleibt.")
    for name in EGO:
        flip = models[name]["wechsel"].get("weglassen")
        lines.append(f"  {EGO[name]}: Weglassen eines Nachbarn lässt die Wahl kippen in {pct(flip, 1)} der Paare")
    for cm in LEVELS_CM:
        lines += ["", f"3./4. Wer beeinflusst Z, und nennen Attention und Gradient dieselben Nachbarn? Weite {cm} cm",
                  f"  {'Modell':22s} {'Antwort':>8s} {'90 %':>8s} {'wichtigster':>11s} {'Top 3':>6s} {'Top 10':>6s} "
                  f"{'Reichw.':>7s} {'von vorn':>8s} {'nah÷fern':>8s} | {'Att. wichtigster':>16s} {'Att. Deckung':>12s} "
                  f"{'Rollout w.':>10s} {'Rollout D.':>10s} | {'Grad. w.':>8s} {'Grad. D.':>8s} | {'Weglassen w.':>12s} "
                  f"{'Nähe w.':>7s} {'Zufall w.':>9s} {'Zufall D.':>9s}"]
        for name, entry in models.items():
            table, power, conc = entry[f"test_{cm}cm"], entry["staerke"][f"{cm}"], entry[f"anteil_{cm}cm"]
            real, att, grad = table["echt"], table["Attention"], table["Gradient"]
            roll = entry.get(f"test_{cm}cm_rollout", {}).get("Attention")
            lines.append(
                f"  {entry['name']:22s} {vg.de(power['median_mm'], 2):>5s} mm {vg.de(power['p90_mm'], 1):>5s} mm "
                f"{pct(conc['wichtigster']):>11s} {pct(conc['top3']):>6s} {pct(conc['top10']):>6s} "
                f"{vg.de(real['reichweite_90_median_m'], 1):>5s} m {pct(real['von_vorn_median']):>8s} "
                f"{vg.de(entry[f'nah_fern_{cm}cm']['nah_durch_fern_median'], 1):>8s} | "
                f"{pct(att['wichtigster_gleich']):>16s} {pct(att['deckung_median']):>12s} "
                f"{pct(roll['wichtigster_gleich']) if roll else '':>10s} {pct(roll['deckung_median']) if roll else '':>10s} | "
                f"{pct(grad['wichtigster_gleich']):>8s} {pct(grad['deckung_median']):>8s} | "
                f"{pct(table['Weglassen']['wichtigster_gleich']):>12s} {pct(table['Nähe']['wichtigster_gleich']):>7s} "
                f"{pct(table['Zufall']['wichtigster_gleich']):>9s} {pct(table['Zufall']['deckung_median']):>9s}")
        lines.append("  Antwort: stärkste gültige Antwort je Paar (Median, 90 %). wichtigster/Top 3/Top 10: Anteil am "
                     "Flächenanteil (Median); Reichweite: Abstand, in dem 90 % des Anteils liegen; von vorn: Anteil von "
                     "Nachbarn vor Z (nur gehende Z); nah÷fern: mittlerer Anteil eines Nachbarn unter 1,5 m ÷ über 4 m "
                     "(Median; 1 = der Abstand spielt keine Rolle). „w.“ = wichtigster Nachbar gleich wie beim Eingriff; „D.“ = "
                     "Deckung Σ min(echt, Ablesung), Median; „Zufall D.“ = Deckung eines gleich verteilten Anteils "
                     "(je breiter der echte Einfluss gestreut ist, desto höher schon ohne jedes Wissen). Attention bei "
                     "Ego-MoFlow = Schicht 1, Rollout = alle 6 "
                     "Schichten; bei MoFlow die Attention des Decoders, bei Policy und GRU das Paargewicht.")
        lines.append(f"  Modelle untereinander (Flächenanteil, gemeinsame Zielpersonen): wichtigster gleich / Deckung")
        for pair, value in result["untereinander"][f"{cm}cm"].items():
            a, b = pair.split("~")
            if b in EGO and list(EGO).index(b) < list(EGO).index(a):
                continue
            lines.append(f"    {MODELS[a][1]} ~ {MODELS[b][1]}: {pct(value['wichtigster_gleich'])} / "
                         f"{pct(value['deckung_median'])} ({value['ziele']} Zielpersonen)")
    text = "\n".join(lines) + "\n"
    (HERE / f"ergebnis{suffix}.txt").write_text(text, encoding="utf-8")
    (HERE / f"ergebnis{suffix}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n",
                                                 encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
