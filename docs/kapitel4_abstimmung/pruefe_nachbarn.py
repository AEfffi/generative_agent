"""Abgleich der gespeicherten 10-cm-Rosen und Auswertung der gemeinsamen Zielmenge.

Verwendet die vorhandenen Projektfunktionen. Keine Inferenz. Die Wandbereiche
werden wie in der historischen Auswertung auf den Trainingsdaten bestimmt.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
ROSES = ROOT / "outputs/ego_moflow/ego_moflow_orakel_20261211/nachbarrose_t1_punkt"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def summary(rows, analysis):
    tab = analysis.af.measures(rows)
    names = ("echt", "Zufall", "Gradient", "Attention")
    for method in names:
        require(tab[method]["ziele"] == len(rows), f"Ungleiche Nenner für {method}")
        require(tab[method].get("ziele_gehend", len(rows)) == len(rows), "Gehbedingung prüfen")
    cols = ("ziele", "ziele_gehend", "wichtigster_gleich", "deckung_median", "von_vorn_median")
    return {name: {k: tab[name][k] for k in cols if k in tab[name]} for name in names}


def gemeinsame_daten():
    spec = importlib.util.spec_from_file_location("orakel_auswertung", ROSES / "auswertung.py")
    source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source)
    analysis = source.base
    original = read(ROSES / "ergebnis.json")
    stamp = read(ROSES / "lauf.json")
    require(stamp["stamp_id"] == original["stempel"] == "48f8d911ca5d123a", "Unerwartete Kennung")
    require(stamp["verschiebungsart"] == "punkt" and stamp["ausgabe"] == "t+1", "Anderer Versuch")
    shifts = tuple(stamp["verschiebungen_m"])
    directions = np.array(stamp["richtungen"])
    require(directions.shape == (24, 2), "Andere Richtungen")
    args = (analysis.eb.wall_bands(), directions, shifts, shifts.index(0.1))
    refs = read(HERE / "bestandspruefung.json")["gewichtsdateien"]
    matched = {}
    report = {}
    for model, (folder, label) in analysis.MODELS.items():
        require(read(folder / "lauf.json") == stamp, f"Abweichendes Manifest {label}")
        weights = refs["egomf_w6b_a_o2s_top15" if model in analysis.EGO else model]
        files = analysis.paths(model)
        require(len(files) == len(stamp["indizes"]) == 63, f"Dateizahl {label}")
        for path, number in zip(files, stamp["indizes"], strict=True):
            with np.load(path, allow_pickle=False) as data:
                m = json.loads(str(data["meta"]))
                require((m["stamp"], m["modell"], m["index"]) == (stamp["stamp_id"], model, number), path)
                if not m["leer"]:
                    require(m["checkpoint"]["sha256"] == weights["soll"] and weights["passt"], path)
        shares = analysis.shares(files, *args)
        rows = [r for f in files for r in analysis.af.targets(f, *args)]
        table = {}
        for (key, (sender_ids, values)), row in zip(shares.items(), rows, strict=True):
            np.testing.assert_allclose(values, row["echt"], rtol=1e-12, atol=1e-14)
            require(len(set(sender_ids)) == len(sender_ids), "Doppelter Sender")
            table[key] = (sender_ids, row)
        matched[model] = table
        stats = summary(rows, analysis)
        for method, fields in stats.items():
            for field, value in fields.items():
                reference = original["modelle"][model]["test_10cm"][method][field]
                require(abs(value - reference) < 1e-10, (model, method, field, value, reference))
        report[model] = {"sha256": weights["soll"], "urspruenglich": stats}
    common = sorted(set.intersection(*(set(tab) for tab in matched.values())))
    require(len(common) > 0, "Keine gemeinsamen Ziele")
    reference = matched["agent_s42"]
    for model, tab in matched.items():
        for key in common:
            np.testing.assert_array_equal(tab[key][0], reference[key][0])
            np.testing.assert_array_equal(tab[key][1]["vorn"], reference[key][1]["vorn"])
            np.testing.assert_array_equal(tab[key][1]["abstand"], reference[key][1]["abstand"])
        report[model]["gemeinsam"] = summary([tab[key][1] for key in common], analysis)
    return matched, common, report, stamp, original


def main():
    matched, common, report, stamp, original = gemeinsame_daten()
    reference = matched["agent_s42"]
    print(json.dumps({
        "stempel": stamp["stamp_id"], "quelle": str(ROSES.relative_to(ROOT) / "ergebnis.json"),
        "original_sha256": hashlib.sha256((ROSES / "ergebnis.json").read_bytes()).hexdigest(),
        "abgleich": "10 cm. Werte je Modell bis 1e-10 bestätigt. Gemeinsam nach Fenster und Ziel-ID, "
                    "identische Sender-IDs, Abstände und Vorne-Masken. Attention bei GRU und Policy = Paargewicht.",
        "gemeinsame_fenster_mit_zielen": len({k[0] for k in common}), "gemeinsame_ziele": len(common),
        "gemeinsame_ziel_nachbar_paare": sum(len(reference[k][0]) for k in common),
        "modelle": report
    }, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
