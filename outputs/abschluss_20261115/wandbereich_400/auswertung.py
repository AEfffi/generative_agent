"""Wandanteil bis |x| <= 4,00 m neben 4,25 m für alle Modelle der Endtabelle (val, 24.12.2026). Kein Modellaufruf.

Quellen: ``bahnen/<modell>/`` (Teacher, D2a, SPDiff, Ego-MoFlow mit 20 Welten, aus ``wandbereich.py``) und
``zaehlung_uebrige/`` (echte Bahnen, konstante Geschwindigkeit, Student, Social-GRU, Policy, Ego-MoFlow mit einer Welt;
Zählung je Szene vom 23.12., je Treffer gleich der Endtabelle).
Zusammenfassung wie im Bericht: je Person Mittel über die Welten, dann über die Personen; 95-%-Bereich aus denselben
Zeitblöcken (20 Bilder, 2000 Ziehungen, Seed 42). Geprüft wird, dass bei 4,25 m Wert und Bereich der Endtabelle herauskommen
und dass eine zweite, einfache Zählung aus den gespeicherten Bahnen dieselben Treffer ergibt.

    PYTHONPATH=. .venv/bin/python -W ignore outputs/abschluss_20261115/wandbereich_400/auswertung.py
"""
import json
from pathlib import Path

import numpy as np

from model_comparison.thinning_report import Blocks

HERE = Path(__file__).resolve().parent
TABLE = HERE.parent / "endtabelle"
WIDTH = {"bot-300-065-065": 3.0, "bot-360-120-120": 3.6}
FAMILIES = [("echt", "echte Bahnen", ["echt"]), ("cvm", "konstante Geschwindigkeit", ["cvm"]), ("gru", "Social-GRU", ["gru"]),
            ("agent", "Agenten-Policy (5 Seeds)", [f"agent_s{s}" for s in range(42, 47)]),
            ("teacher", "MoFlow Teacher (2 Seeds)", ["teacher_d1_s42", "teacher_d1_s43"]), ("student", "MoFlow Student", ["student"]),
            ("spdiff", "SPDiff", ["spdiff"]), ("ego_voraus_k1", "Ego-MoFlow, eine Welt", ["egomf_w6b_a_o2s_top15"]),
            ("ego_voraus_k20", "Ego-MoFlow, 20 Welten", ["egomf_w6b_a_o2z_top15"]),
            ("ego_a_k1", "Ego-MoFlow ohne Vorausschau, eine Welt", ["egomf_w6b_a"]),
            ("d2a", "Teacher D2a (Vergleich)", ["teacher_d2a"])]

meta = {}
for path in (TABLE / "teile/schnell").glob("szene_*.npz"):
    with np.load(path) as data:
        entry = json.loads(str(data["meta"]))
        if "r_person" in data.files and len(data["r_person"]):  # leere Szenen haben keine Personen
            meta[int(entry["index"])] = (entry["aufnahme"], int(entry["start_frame"]), data["r_person"].copy())
index = sorted(meta)
names = list(dict.fromkeys(meta[i][0] for i in index))
size = np.array([len(meta[i][2]) for i in index])
record = {"aufnahme": np.repeat([names.index(meta[i][0]) for i in index], size), "start": np.repeat([meta[i][1] for i in index], size)}
blocks = Blocks({"record": record}, 20, 2000, 42)
scene = {"aufnahme": np.array([names.index(meta[i][0]) for i in index]), "start": np.array([meta[i][1] for i in index])}
block = blocks.of(scene["aufnahme"], scene["start"])
assert (len(index), int(size.sum()), blocks.count) == (349, 10072, 18), (len(index), size.sum(), blocks.count)


def plain_count(tracks, width, limit):
    """Zweite Zählung ohne Projektcode: ein Zukunftspunkt mit |x| <= limit und y außerhalb von [0, Breite]."""
    behind = (np.abs(tracks[..., 0]) <= limit) & ((tracks[..., 1] < 0.0) | (tracks[..., 1] > np.float32(width)))
    return behind[:, :, 1:].any(-1) & ~behind[:, :, 0]


counts, checks = {}, {"zweite_zaehlung_abweichend": 0, "treffer_geprueft": 0}
for folder in sorted((HERE / "bahnen").iterdir()):
    rows = []
    for number in index:
        with np.load(folder / f"szene_{number:04d}.npz") as data:
            tracks, wide, slim = data["tracks"], data["wand_425"], data["wand_400"]
            assert np.array_equal(data["ids"], meta[number][2]), (folder.name, number)
        assert not (slim & ~wide).any(), (folder.name, number)
        for stored, limit in ((wide, 4.25), (slim, 4.0)):
            checks["zweite_zaehlung_abweichend"] += int((plain_count(tracks, WIDTH[meta[number][0]], limit) != stored).sum())
            checks["treffer_geprueft"] += int(stored.sum())
        rows.append((wide.mean(0).sum(), slim.mean(0).sum()))
    counts[folder.name] = np.array(rows)
for path in (HERE / "zaehlung_uebrige").glob("*.json"):
    for model, entry in json.loads(path.read_text()).items():
        table = {int(row[0]): row[1:] for row in entry["szenen"]}
        assert sorted(table) == index and entry["anders_als_endtabelle"] == 0, model
        assert [int(table[i][0]) for i in index] == size.tolist(), model
        counts[model] = np.array([table[i][1:] for i in index], dtype=float)

final = json.loads((TABLE / "endtabelle.json").read_text())["masse"]
result, draws = {}, {}
for key, label, models in FAMILIES:
    entry = {"name": label}
    for column, limit in enumerate(("4,25", "4,00")):
        parts = [blocks.ratio(counts[m][:, column], size, block) for m in models]
        value, sample = 100 * float(np.mean([p for p, _ in parts])), 100 * np.mean([d for _, d in parts], axis=0)
        draws[key, limit] = sample
        entry[limit] = {"wert": value, "bereich": np.quantile(sample, [0.025, 0.975]).tolist(), "seeds": [100 * float(p) for p, _ in parts],
                        "je_aufnahme": {name: 100 * float(np.mean([counts[m][scene["aufnahme"] == n, column].sum() for m in models])
                                                          / size[scene["aufnahme"] == n].sum()) for n, name in enumerate(names)}}
    known = final[key]["wand"]
    assert abs(entry["4,25"]["wert"] - known["wert"]) < 1e-9, (key, entry["4,25"], known)
    assert np.abs(np.array(entry["4,25"]["bereich"]) - known["bereich"]).max() < 1e-9, (key, entry["4,25"], known)
    wide, slim = entry["4,25"]["wert"], entry["4,00"]["wert"]
    entry["nur_streifen_prozent"] = 100 * (1 - slim / wide) if wide else None
    result[key] = entry
order = {limit: sorted((k for k in result if k != "echt"), key=lambda k: result[k][limit]["wert"]) for limit in ("4,25", "4,00")}
ranks = {k: [order[limit].index(k) + 1 for limit in ("4,25", "4,00")] for k in order["4,25"]}
pairs = {}
for a, b in (("ego_voraus_k1", "ego_a_k1"), ("ego_voraus_k1", "gru"), ("ego_voraus_k1", "student"), ("ego_voraus_k1", "teacher"),
             ("teacher", "student"), ("teacher", "gru"), ("student", "gru"), ("spdiff", "teacher"), ("spdiff", "ego_voraus_k20")):
    pairs[f"{a} - {b}"] = {limit: [result[a][limit]["wert"] - result[b][limit]["wert"],
                                   *np.quantile(draws[a, limit] - draws[b, limit], [0.025, 0.975]).tolist()] for limit in ("4,25", "4,00")}
FINAL = ["agent", "gru", "student", "teacher", "ego_voraus_k1", "spdiff", "ego_voraus_k20", "cvm"]  # Endmodelle und Vergleichswert
swaps, secured = [], {"4,25": 0, "4,00": 0}
for i, a in enumerate(FINAL):
    for b in FINAL[i + 1:]:
        row = {}
        for limit in ("4,25", "4,00"):
            low, high = np.quantile(draws[a, limit] - draws[b, limit], [0.025, 0.975])
            row[limit] = [result[a][limit]["wert"] - result[b][limit]["wert"], float(low), float(high)]
            secured[limit] += bool(low > 0 or high < 0)
        if row["4,25"][0] * row["4,00"][0] < 0:
            swaps.append({"a": a, "b": b, **row, "gesichert": [bool(v[1] > 0 or v[2] < 0) for v in row.values()]})
output = {"szenen": len(index), "personenfenster": int(size.sum()), "bloecke": blocks.count, "pruefung": checks, "modelle": result,
          "rang_425_400": ranks, "unterschiede": pairs, "platztausch_endmodelle": swaps, "gesicherte_paare_endmodelle": secured}
(HERE / "ergebnis.json").write_text(json.dumps(output, indent=1, ensure_ascii=False), encoding="utf-8")

print(f"{len(index)} Szenen, {size.sum()} Personenfenster, {blocks.count} Blöcke | Prüfung: {checks}")
for key, entry in result.items():
    print(f"{entry['name']:40s}" + "".join(f" {limit}: {entry[limit]['wert']:6.2f} ({entry[limit]['bereich'][0]:.2f}-{entry[limit]['bereich'][1]:.2f})"
          for limit in ("4,25", "4,00")) + f" | Streifen {entry['nur_streifen_prozent'] or 0:3.0f} % | Rang {ranks.get(key)}"
          f" | je Aufnahme 4,00: {[round(v, 2) for v in entry['4,00']['je_aufnahme'].values()]}")
for name, entry in pairs.items():
    print(f"{name:32s}" + "".join(f" {limit}: {v[0]:+.2f} ({v[1]:+.2f} bis {v[2]:+.2f})" for limit, v in entry.items()))
print("Platztausch unter den Endmodellen:", [(v["a"], v["b"], [np.round(v[limit], 2).tolist() for limit in ("4,25", "4,00")], v["gesichert"]) for v in swaps])
print("gesicherte Paare:", secured, "von", len(FINAL) * (len(FINAL) - 1) // 2)


def de(value, digits=2):
    return f"{value:.{digits}f}".replace(".", ",")


def cell(entry):
    return f"{de(entry['wert'])} ({de(entry['bereich'][0])}–{de(entry['bereich'][1])})"


lines = ["# Wandanteil bis 4,00 m neben 4,25 m (val)", "",
         f"{len(index)} Szenen, {size.sum()} Personenfenster. Anteil der Personen mit mindestens einem vorhergesagten Ort hinter der Wand, gemittelt",
         "über die Welten, in Prozent; in Klammern der 95-%-Bereich (dieselben Zeitblöcke wie in der Endtabelle). Bei 4,25 m sind Wert",
         "und Bereich gleich der Endtabelle; eine zweite, einfache Zählung aus den gespeicherten Bahnen ergibt dieselben Treffer.", "",
         "| Modell | bis 4,25 m | bis 4,00 m | Anteil der Treffer nur aus 4,00–4,25 m |", "|---|---:|---:|---:|"]
for key, _, _ in FAMILIES:
    entry = result[key]
    strip = "–" if entry["nur_streifen_prozent"] is None else f"{de(entry['nur_streifen_prozent'], 0)} %"
    lines.append(f"| {entry['name']} | {cell(entry['4,25'])} | {cell(entry['4,00'])} | {strip} |")
lines += ["", "Bei Modellen mit mehreren Welten zählt jede Welt, bei mehreren Seeds das Mittel der Seeds. Nicht auf allen Szenen gezählt sind",
          "die Vergleichszeilen CAT-K A mit 20 Welten ohne Vorausschau, CAT-K B und der Stand vor CAT-K.", "",
          "## Unterschiede in Prozentpunkten", "", "| Vergleich | bis 4,25 m | bis 4,00 m |", "|---|---:|---:|"]
for name, entry in pairs.items():
    a, b = name.split(" - ")
    lines.append(f"| {result[a]['name']} − {result[b]['name']} | " + " | ".join(
        f"{v[0]:+.2f} ({v[1]:+.2f} bis {v[2]:+.2f})".replace(".", ",").replace("-", "−") for v in entry.values()) + " |")
(HERE / "ERGEBNIS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
