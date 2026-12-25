"""Nachbarrose von CAT-K A mit Orakel-Wahl (O2-schonend, Top-15) neben CAT-K A (Medoid) und den vier Modellen des
Hauptlaufs (11.12.2026, abends; Diagnose).

    PYTHONPATH=.:src .venv/bin/python -W ignore outputs/ego_moflow/ego_moflow_orakel_20261211/nachbarrose_t1_punkt/auswertung.py [--probe]

Dieselbe Rechnung wie die Rose von CAT-K (``ego_moflow_w6b_20261205/nachbarrose_t1_punkt/auswertung.py``): Das Skript
wird geladen, nur die Modellliste und der Ausgabeordner werden ersetzt. CAT-K A (Medoid) kommt aus dem Lauf vom
10.12. (gleicher Stempel). Prüfungen, R1, Anteile, Attention-Test und „Modelle untereinander“ unverändert.
"""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
CATK = ROOT / "outputs/ego_moflow/ego_moflow_w6b_20261205/nachbarrose_t1_punkt"

spec = importlib.util.spec_from_file_location("catk_rose", CATK / "auswertung.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
base.HERE = HERE
base.EGO = {"egomf_w6b_a_orakel": "CAT-K A + Orakel (O2-schonend, Top-15)", "egomf_w6b_a": "CAT-K A (Medoid)"}
base.MODELS = {"egomf_w6b_a_orakel": (HERE, base.EGO["egomf_w6b_a_orakel"]),
               "egomf_w6b_a": (CATK, base.EGO["egomf_w6b_a"]),
               **{name: (base.MAIN, label) for name, label in base.REFERENCE.items()}}

HEADER_OLD = 'CAT-K = Ego-MoFlow W6b (Feinabstimmung im geschlossenen Kreis), A mit Fächer-Anker, B ohne; alle drei Ego-MoFlow-Zeilen mit fester Wahl (Medoid der 20 Kandidaten), also eine Welt wie bei den anderen.'
HEADER_NEW = 'CAT-K A = Ego-MoFlow W6b-A (Feinabstimmung im geschlossenen Kreis, mit Fächer-Anker). „+ Orakel“: Wahl je Person und Schritt nach O2-schonend, Top-15 (mittigster Kandidat ohne Kontakt in 2 s bei konstanter Geschwindigkeit der Nachbarn, sonst größter Abstand); „Medoid“: Medoid der 20 Kandidaten. Beide eine Welt. Gradient beim Orakel bei festgehaltener Wahl (nur Generator), Attention die des Generators.'

if __name__ == "__main__":
    base.main()
    for name in ("ergebnis.txt", "ergebnis_probe.txt"):  # Kopfzeile des geladenen Skripts passt nicht zum Orakel
        path = HERE / name
        if path.exists():
            path.write_text(path.read_text(encoding="utf-8").replace(HEADER_OLD, HEADER_NEW), encoding="utf-8")
