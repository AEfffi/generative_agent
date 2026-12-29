"""Nachbaranalyse der Baselines (26.12.2026): Kennzahlen 1 bis 5 aus docs/Auftrag_Baselines_Nachbaranalyse_2026-12-26.md.

    .venv/bin/python -B -W ignore outputs/moflow_baseline/nachbarrose_t1_punkt/auswertung.py

Nur gespeicherte Rosen des Validierungssatzes, 10 cm, erster vorhergesagter Schritt, kein Modelllauf. Fälle, Einflussanteile, Bereiche und Zeitblöcke
kommen aus den vorhandenen Auswertungen (attention_flaeche, pruefe_nachbarn, pruefe_korridorachse). Fehlt der Lauf von MoFlow-Original noch,
bleiben seine Zeilen weg. Schreibt ergebnis.json und ERGEBNIS.md in diesen Ordner.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "docs/kapitel4_abstimmung"), str(ROOT), str(ROOT / "src")]
import pruefe_nachbarn as pn  # noqa: E402
from model_comparison.thinning_report import Blocks  # noqa: E402
from moflow_baseline.shared import sha256  # noqa: E402
from pruefe_korridorachse import corridor, spdiff_table  # noqa: E402
from pruefe_winkel import geometry  # noqa: E402

MAIN = ROOT / "outputs/abschluss_20261115/nachbarrose_t1_punkt"
CATK = ROOT / "outputs/ego_moflow/ego_moflow_w6b_20261205/nachbarrose_t1_punkt"
CHOICE = ROOT / "outputs/ego_moflow/ego_moflow_orakel_20261211/nachbarrose_t1_punkt"
MODELS = {  # Name im Ordner teile/: (Ordner, Beschriftung)
    "original_teacher": (HERE, "MoFlow-Original, Teacher"), "teacher_d1_s42": (MAIN, "unser MoFlow, Teacher"),
    "original_student": (HERE, "MoFlow-Original, Student"), "student": (MAIN, "unser MoFlow, Student"),
    "egomf_student": (CATK, "Ego-MoFlow vor CAT-K"), "egomf_w6b_a": (CATK, "nach CAT-K, ohne Vorausschau"),
    "egomf_w6b_a_orakel": (CHOICE, "Ego-MoFlow"),
    "gru": (MAIN, "Social-GRU"), "agent_s42": (MAIN, "Agenten-Policy"), "spdiff": (MAIN, "SPDiff")}
PAIRS = (("teacher_d1_s42", "original_teacher"), ("student", "original_student"),
         ("egomf_w6b_a", "egomf_student"), ("egomf_w6b_a_orakel", "egomf_w6b_a"))
AREAS = {"180": "Sichtfeld", "90": "90°-Sektor", "2m": "Umkreis 2 m"}
READINGS = {"G": "Gradient", "A": "Attention"}
MAIN_WEIGHT = {"original_teacher": "Encoder", "original_student": "Encoder", "teacher_d1_s42": "Decoder", "student": "Decoder",
               "egomf_student": "Encoder", "egomf_w6b_a": "Encoder", "egomf_w6b_a_orakel": "Encoder", "gru": "Paargewicht", "agent_s42": "Paargewicht"}


def analysis():
    spec = importlib.util.spec_from_file_location("orakel_auswertung", CHOICE / "auswertung.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.base


def files(name):
    return sorted((MODELS[name][0] / "teile" / name).glob("szene_*.npz"))


def new_table(an, name, stamp, args):
    """Wie ``spdiff_table``: {(Szene, Person): (Nachbarn, Anteile je Maß)}, dazu Prüfung der Dateien und Gewichte."""
    paths, hashes = files(name), {}
    pn.require([int(path.stem[-4:]) for path in paths] == stamp["indizes"], f"{name}: Szenen fehlen")
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
        pn.require(meta["stamp"] == stamp["stamp_id"] and meta["modell"] == name, path)
        if not meta["leer"]:
            hashes[meta["checkpoint"]["pfad"]] = meta["checkpoint"]["sha256"]
    pn.require(len(hashes) == 1 and all(sha256(ROOT / path) == value for path, value in hashes.items()), f"{name}: andere Gewichte")
    rows = [row for path in paths for row in an.af.targets(str(path), *args)]
    return {key: (ids, row) for (key, (ids, _)), row in zip(an.shares([str(p) for p in paths], *args).items(), rows, strict=True)}


def raw(an, name, args, wanted):
    """{(Szene, Person): mittlere Reaktion in Metern je Nachbar und weitere Lesarten der Attention}, Auswahl wie ``shares``."""
    bands, directions, shifts, level = args
    out = {}
    for path in files(name):
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            if meta["leer"]:
                continue
            band = bands[f"{(3.0 if '-300-' in meta['aufnahme'] else 3.6):.1f}"]
            seen, valid = data["beobachtet"].astype(np.float64), data["gueltig"].astype(bool)
            ok = an.vg.validity(seen, valid, band, directions, shifts, np.r_[np.zeros(seen.shape[1] - 1), 1.0])[..., level]
            push = np.linalg.norm(data["schub"][..., level, 0, :].astype(np.float64), axis=-1)
            extra = {key: data[key][..., 0].astype(np.float64) for key in ("gewicht_decoder", "gewicht_rollout") if key in data.files}
            for z, person in enumerate(data["ziel_id"]):
                if (meta["index"], int(person)) not in wanted:
                    continue
                others = np.isfinite(data["abstand_m"][z])
                gate = ok[data["sender"][others].astype(int)]
                usable = gate.any(axis=1)
                picked, gate = np.flatnonzero(others)[usable], gate[usable]
                out[(meta["index"], int(person))] = {"D_m": np.nanmean(np.where(gate, push[z, picked], np.nan), axis=1),
                                                     **{key: value[z, picked] for key, value in extra.items()}}
    return out


def overlap(a, b):
    return float(np.minimum(a, b).sum())


def per_target(table, strength, common, areas):
    """Je Zielperson eine Zahl für jede Kennzahl; Zielpersonen, die bei diesem Modell nicht zählen, sind NaN."""
    rows = []
    for key in common:
        if key not in table:
            rows.append({})
            continue
        row, meter = table[key][1], strength[key]["D_m"]
        share = {"D": row["echt"], "G": row["Gradient"], "A": row["Attention"], "E": row["Weglassen"]}
        np.testing.assert_allclose(meter / meter.sum(), share["D"], rtol=1e-9, atol=1e-13)
        for extra in ("gewicht_decoder", "gewicht_rollout"):
            if extra in strength[key]:
                value = strength[key][extra]
                share[extra] = value / value.sum() if value.sum() > 0 else np.full(len(value), np.nan)
        near, first = areas[key]["2m"], int(np.argmax(share["D"]))
        cell = {"staerkster_mm": 1000 * meter.max(), "nah_mm": 1000 * meter[near].sum(), "fern_mm": 1000 * meter[~near].sum(),
                "groesster_anteil": 100 * share["D"].max()}
        for name, value in share.items():
            if not np.isfinite(value).all():
                continue
            for area in AREAS:
                cell[f"B_{name}_{area}"] = 100 * value[areas[key][area]].sum()
            if name != "D":
                cell[f"gleich_D_{name}"], cell[f"deckung_D_{name}"] = 100.0 * (int(np.argmax(value)) == first), 100 * overlap(value, share["D"])
            if name != "E":
                cell[f"gleich_E_{name}"], cell[f"deckung_E_{name}"] = 100.0 * (int(np.argmax(value)) == int(np.argmax(share["E"]))), 100 * overlap(value, share["E"])
        rows.append(cell)
    names = sorted({name for cell in rows for name in cell})
    return {name: np.array([cell.get(name, np.nan) for cell in rows]) for name in names}


def main():
    matched, common, _, stamp, _ = pn.gemeinsame_daten()
    an = analysis()
    shifts, directions = tuple(stamp["verschiebungen_m"]), np.array(stamp["richtungen"])
    args = (an.eb.wall_bands(), directions, shifts, shifts.index(0.1))
    matched["spdiff"] = spdiff_table(stamp)
    ready = [name for name in MODELS if name in matched or len(files(name)) == len(stamp["indizes"])]
    for name in ready:
        if name not in matched:
            matched[name] = new_table(an, name, stamp, args)
    reference = matched["agent_s42"]
    place, (masks, _) = geometry(common, reference), corridor(common, reference)
    areas = {k: {"180": masks[k][180], "90": masks[k][90], "2m": np.asarray(reference[k][1]["abstand"]) <= 2} for k in common}
    _, recording = np.unique([place[k][1] for k in common], return_inverse=True)
    start = np.asarray([place[k][2] for k in common])
    blocks = Blocks({"record": {"aufnahme": recording, "start": start}}, frames=20, draws=2000, seed=42)
    draws = blocks.of(recording, start)
    interval = lambda reps: [float(v) for v in np.nanquantile(reps, [.025, .975])]  # noqa: E731
    even = {area: np.array([100 * areas[k][area].mean() for k in common]) for area in AREAS}
    count = np.array([len(reference[k][0]) for k in common], float)

    values, result = {}, {"zielpersonen": len(common), "bloecke": blocks.count, "nachbarn_paare": int(count.sum()),
                          "nachbaranteil": {a: float(v.mean()) for a, v in even.items()}, "zufall_gleich": float(100 * np.mean(1 / count)), "modelle": {}, "vergleiche": {}, "untereinander": {}}
    for name in ready:
        for key in common:
            if key in matched[name]:
                np.testing.assert_array_equal(matched[name][key][0], reference[key][0])
        values[name] = per_target(matched[name], raw(an, name, args, set(common)), common, areas)
        if name == "spdiff":  # hat kein Gewicht, das man ablesen könnte
            values[name] = {k: v for k, v in values[name].items() if not k.endswith("_A") and "_A_" not in k}
        entry = result["modelle"][name] = {"name": MODELS[name][1], "zaehlt": int(np.isfinite(values[name]["staerkster_mm"]).sum()), "gewicht": MAIN_WEIGHT.get(name)}
        for measure, v in values[name].items():
            mean, reps = blocks.mean(v, draws)
            entry[measure] = {"wert": mean, "bereich": interval(reps)}
            if measure.startswith("B_"):
                base, breps = blocks.mean(even[measure.rsplit("_", 1)[1]], draws)
                entry[measure] |= {"quotient": mean / base, "quotient_bereich": interval(reps / breps)}
        for reading in ("G", "A", "E", "gewicht_decoder", "gewicht_rollout"):
            if f"deckung_D_{reading}" in values[name]:
                entry.setdefault("deckung_gleich_verteilt", float(100 * np.mean([overlap(matched[name][k][1]["echt"], 1 / len(matched[name][k][1]["echt"])) for k in common if k in matched[name]])))
        entry["groesster_anteil_median"] = float(np.nanmedian(values[name]["groesster_anteil"]))
        entry["staerkster_mm_median"] = float(np.nanmedian(values[name]["staerkster_mm"]))
    for a, b in PAIRS:
        if a not in ready or b not in ready:
            continue
        cell = result["vergleiche"][f"{a} - {b}"] = {}
        for measure in sorted(set(values[a]) & set(values[b])):
            both = np.isfinite(values[a][measure]) & np.isfinite(values[b][measure])
            first, second = np.where(both, values[a][measure], np.nan), np.where(both, values[b][measure], np.nan)
            diff, reps = blocks.mean(first - second, draws)
            cell[measure] = {"differenz": diff, "bereich": interval(reps)}
            if measure.endswith("_mm"):
                (m1, r1), (m2, r2) = blocks.mean(first, draws), blocks.mean(second, draws)
                cell[measure] |= {"verhaeltnis": m1 / m2, "verhaeltnis_bereich": interval(r1 / r2)}
    for a, b in (*PAIRS, ("teacher_d1_s42", "student"), ("original_teacher", "original_student")):
        if a in ready and b in ready:
            both = [k for k in common if k in matched[a] and k in matched[b]]
            same = [int(np.argmax(matched[a][k][1]["echt"])) == int(np.argmax(matched[b][k][1]["echt"])) for k in both]
            cover = [overlap(matched[a][k][1]["echt"], matched[b][k][1]["echt"]) for k in both]
            result["untereinander"][f"{a} / {b}"] = {"ziele": len(both), "gleicher_nachbar": 100 * float(np.mean(same)), "deckung": 100 * float(np.mean(cover))}
    check_known(result)
    (HERE / "ergebnis.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    report(result)


def check_known(result):
    """Unsere Modelle müssen die schon gesetzten Werte aus 4.2.5 ergeben."""
    known = json.loads((ROOT / "output/overleaf/kapitel4_25_2026-12-25/werte_425.json").read_text())["modelle"]
    cells = 0
    for name, entry in known.items():
        for reading, label in (("D", "D"), ("G", "G"), ("Gew", "A")):
            for area in AREAS:
                if reading in entry:
                    old, new = entry[reading]["bereiche"][area], result["modelle"][name][f"B_{label}_{area}"]
                    pn.require(abs(old["mittel_prozent"] - new["wert"]) < 1e-9 and np.allclose(old["vielfaches"]["bereich"], new["quotient_bereich"], atol=1e-9), (name, reading, area))
                    cells += 1
    print(f"{cells} Werte aus 4.2.5 wiedergefunden")


def report(result):
    de = lambda v, d=1: f"{v:.{d}f}".replace(".", ",").replace("-", "−")  # noqa: E731
    span = lambda c, d=1: f"{de(c['wert'], d)} ({de(c['bereich'][0], d)}–{de(c['bereich'][1], d)})"  # noqa: E731
    signed = lambda v, d=1: ("+" if v > 0 else "") + de(v, d)  # noqa: E731
    lines = ["# Nachbaranalyse der Baselines, Validierungsdaten", "",
             f"{result['zielpersonen']} Zielpersonen, {result['nachbarn_paare']} Paare, {result['bloecke']} Zeitblöcke. Punktverschiebung um 10 cm, erster vorhergesagter Schritt. "
             "In Klammern der 95-%-Bereich. Regeln und Lesart: `docs/Auftrag_Baselines_Nachbaranalyse_2026-12-26.md`.", ""]
    if "original_teacher" not in result["modelle"] or "original_student" not in result["modelle"]:
        lines += ["**Der Lauf von MoFlow-Original fehlt noch, seine Zeilen kommen danach dazu.**", ""]
    lines += ["## 1. Wie stark reagiert die Vorhersage?", "", "Mittlere Reaktion des nächsten Orts in mm, wenn ein Nachbar 10 cm woanders steht. Bei „alle bis 2 m“ und „alle ab 2 m“ über diese Nachbarn addiert.", "",
              "| Modell | einflussreichster Nachbar | alle bis 2 m | alle ab 2 m | größter Einflussanteil, Median [%] |", "|---|---|---|---|---|",
              "| Solo-MoFlow | 0 | 0 | 0 | – |"]
    for entry in result["modelle"].values():
        lines.append(f"| {entry['name']} | {span(entry['staerkster_mm'], 2)} | {span(entry['nah_mm'], 2)} | {span(entry['fern_mm'], 2)} | {de(entry['groesster_anteil_median'])} |")
    share = result["nachbaranteil"]
    lines += ["", "## 2. Wo sitzt der Einfluss?", "", "Einflussanteil nach der Punktverschiebung in %, dahinter der Quotient zum Nachbaranteil.", "",
              "| Modell | " + " | ".join(AREAS.values()) + " |", "|---|---|---|---|", "| Nachbaranteil | " + " | ".join(de(share[a]) for a in AREAS) + " |"]
    for entry in result["modelle"].values():
        lines.append(f"| {entry['name']} | " + " | ".join(f"{de(entry[f'B_D_{a}']['wert'])} · {de(entry[f'B_D_{a}']['quotient'], 2)} ({de(entry[f'B_D_{a}']['quotient_bereich'][0], 2)}–{de(entry[f'B_D_{a}']['quotient_bereich'][1], 2)})" for a in AREAS) + " |")
    lines += ["", "## 3. Zeigen Gradient und Attention, worauf das Modell reagiert?", "",
              f"Jeweils gleicher einflussreichster Nachbar / mittlere Deckung in %. Zufällige Wahl trifft in {de(result['zufall_gleich'])} % der Fälle.", "",
              "| Modell | Gradient gegen Verschiebung | Attention gegen Verschiebung | gleich verteilt gegen Verschiebung | Gradient gegen Entfernen | Attention gegen Entfernen | abgelesen in |", "|---|---|---|---|---|---|---|"]
    pair = lambda e, scale, reading: f"{de(e[f'gleich_{scale}_{reading}']['wert'])} / {de(e[f'deckung_{scale}_{reading}']['wert'])}" if f"gleich_{scale}_{reading}" in e else "–"  # noqa: E731
    for entry in result["modelle"].values():
        lines.append(f"| {entry['name']} | {pair(entry, 'D', 'G')} | {pair(entry, 'D', 'A')} | – / {de(entry['deckung_gleich_verteilt'])} | {pair(entry, 'E', 'G')} | {pair(entry, 'E', 'A')} | {entry['gewicht'] or '–'} |")
        for extra, label in (("gewicht_decoder", "Decoder, letzter Block"), ("gewicht_rollout", "Rollout über den Encoder")):
            if f"gleich_D_{extra}" in entry:
                lines.append(f"| {entry['name']} | | {pair(entry, 'D', extra)} | | | {pair(entry, 'E', extra)} | {label} |")
    lines += ["", "## 4. Vergleiche (A − B, gepaart)", "", "Bei Millimetern zusätzlich das Verhältnis A / B.", "", "| A − B | Kennzahl | Unterschied | Verhältnis | Null im Bereich? |", "|---|---|---|---|---|"]
    shown = {"staerkster_mm": "einflussreichster Nachbar [mm]", "nah_mm": "alle bis 2 m [mm]", "fern_mm": "alle ab 2 m [mm]", "groesster_anteil": "größter Einflussanteil [Pp]",
             **{f"B_D_{a}": f"Einfluss im Bereich {label} [Pp]" for a, label in AREAS.items()}}
    for title, cell in result["vergleiche"].items():
        a, b = (result["modelle"][n]["name"] for n in title.split(" - "))
        for measure, label in shown.items():
            c, d = cell[measure], 2 if measure.endswith("_mm") else 1
            ratio = f"{de(c['verhaeltnis'], 2)} ({de(c['verhaeltnis_bereich'][0], 2)}–{de(c['verhaeltnis_bereich'][1], 2)})" if "verhaeltnis" in c else "–"
            lines.append(f"| {a} − {b} | {label} | {signed(c['differenz'], d)} ({signed(c['bereich'][0], d)} bis {signed(c['bereich'][1], d)}) | {ratio} | {'nein' if c['bereich'][0] * c['bereich'][1] > 0 else 'ja'} |")
    lines += ["", "## 5. Reagieren zwei Modelle auf dieselben Nachbarn?", "", "| Paar | gleicher einflussreichster Nachbar [%] | mittlere Deckung [%] |", "|---|---|---|"]
    for title, c in result["untereinander"].items():
        a, b = (result["modelle"][n]["name"] for n in title.split(" / "))
        lines.append(f"| {a} / {b} | {de(c['gleicher_nachbar'])} | {de(c['deckung'])} |")
    fewer = [f"{e['name']}: {e['zaehlt']}" for e in result["modelle"].values() if e["zaehlt"] != result["zielpersonen"]]
    lines += ["", "Alle Zielpersonen zählen bei jedem Modell." if not fewer else "Weniger gezählte Zielpersonen (unter drei Nachbarn mit messbarer Reaktion): " + ", ".join(fewer) + "."]
    (HERE / "ERGEBNIS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
