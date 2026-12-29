"""Endtabelle: Tabellen, Kontrollen und Zeitbild aus den Dateien von ``endtabelle_run``.

    .venv/bin/python -m model_comparison.endtabelle_report

Liest ``teile/<gruppe>/szene_<index>.npz`` und ``zeit_<gruppe>.json`` und schreibt ``ERGEBNIS.md``,
``endtabelle.json`` und ``zeit.png``/``zeit.pdf`` in denselben Ordner, dazu ``ERGEBNIS.tex``/``ERGEBNIS.pdf``
(``report_tex``, abschaltbar mit ``--kein-pdf``). Gerechnet wird nur mit Szenen, die in allen Gruppen fertig sind;
fehlen noch Szenen, steht „vorläufig“ im Bericht. Die Zeitmessung ist seit dem 22.12.2026 gestrichen; liegt keine
Datei vor, entfallen Spalte und Bild. Der Text unter „Kurz“ kommt aus ``notiz.md`` im Ausgabeordner (von Hand
geschrieben).

Zusammenfassen
--------------
* **K = 1** (alle Modelle): je Person das Mittel des Fehlers über ihre Zukünfte, also der erwartete Fehler einer
  zufällig gezogenen Zukunft. Kontrolle: die feste Zukunft k je Szene nach der Regel aus H6.
* **K = 20** (nur Modelle mit 20 Zukünften): je Person die beste Zukunft (kleinster ADE bzw. FDE, beide getrennt
  ausgesucht). Das ist ein Orakelwert, denn ausgesucht wird mit Blick auf die echte Zukunft.
* **Energy Score** (ab ``endtabelle_run/v3``): je Person ES = ADE(K = 1) − ½ · Streuung, die Streuung als mittlerer
  Abstand zweier Zukünfte k ≠ l (fairer Schätzer, β = 1, je Zeitpunkt, über 12 Zeitpunkte gemittelt). Bei einer
  Zukunft ist ES = ADE. Streuung/ADE als Verhältnis zweier Summen. Nur beschreibend, entscheidet keine Modellwahl;
  Festlegung in ``docs/Energy_Score_Festlegung_Endtabelle_2026-12-18.md``.
* **Verhalten:** jede Zukunft für sich gezählt, dann gemittelt; nie die beste ausgesucht. Tempo: Median über alle
  Zukünfte aller Personen.
* **Hinter der Wand** (24.12.2026): gezählt bis |x| = 4,00 m, wo die Wände enden. Ab ``endtabelle_run/v4`` steht das so
  in den Dateien. Der val-Lauf (v3) zählte bis 4,25 m; seine Werte bis 4,00 m liegen je Szene im Unterordner
  ``wand_400`` (aus ``wandbereich_400/nachtrag.py``, dieselben Bahnen) und ersetzen sie hier. Der Wert bis 4,25 m bleibt
  als Kontrolle. Orientierungsmarke für alle Modelle: mehr als 1 % (``WALL_MARK``).
* **Direkter Tempovergleich** (Kapitel 3.2, 23.12.2026): Tempo der Vorhersage geteilt durch das tatsächliche Tempo
  derselben Person in denselben 4,8 s, gerechnet als ``tempo_rel`` des Modells durch ``tempo_rel`` von ``echt``. Das
  gemeinsame Tempo vor dem Anker kürzt sich heraus, deshalb zählen dieselben Personen wie beim relativen Tempo.
* **Bereich:** 95 % aus dem Bootstrap über Zeitblöcke von 8 s je Aufnahme (``thinning_report.Blocks``), wie in der
  Ausdünnung. Mehrere Seeds: Mittel der Seeds, daneben die Spanne vom kleinsten bis zum größten Seed.
* **Seitenwahl (E-3):** vier Ausgänge je Gegenbegegnung und Zukunft (Kontakt, keine Passage, rechts, links vorbei),
  die zusammen 100 % ergeben; die Rechtsquote unter den kontaktfreien Passagen und „gleiche Seite wie echt“ als
  Verhältnis zweier Summen (``Blocks.ratio``), immer mit dem Anteil kontaktfreier Passagen als Nenner daneben.
  Kontrollen: ein Fenster je Paar (TTC am nächsten an 2 s) und Ausweichen getrennt nach +x- und -x-Strom.
* **Ego-MoFlow (23.12.2026):** acht Zeilen nach ``docs/Ego_MoFlow_Festlegung_2026-12-21.md``, je eine Welt und 20
  Welten. Mit Vorausschau ist Kontakt das Ziel der Regel; diese Werte tragen ein †.
* **Gepaarte Unterschiede:** Familie A minus Familie B auf denselben Personen (bzw. Paaren) und denselben
  Bootstrap-Ziehungen (``Summary.difference``).
* **Modellvergleiche (25.12.2026):** die Paare in ``COMPARISONS`` stehen vor dem test-Lauf fest
  (``docs/Modellvergleiche_Festlegung_2026-12-25.md``), getrennt nach Haupt- und ergänzenden Vergleichen. Je Paar der
  Unterschied mit 95-%-Bereich, ohne Korrektur für Mehrfachvergleiche, dazu der Wert je Aufnahme. Der Bereich beschreibt
  die Schwankung innerhalb der Aufnahmen bei festen Trainingsständen; neue Trainingsläufe werden nicht gezogen.
* **Split:** steht im Stempel (val oder der einmalige Lauf auf test); auf test entfallen Zeitmessung und Abgleich
  mit der Ausdünnung, und ein vollständiger Bericht trägt ``abgeschlossen`` in ``TEST_GESPERRT.json`` ein.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from model_comparison.endtabelle_run import LOCK_FILE, REFERENCE, REFERENCES, SIDE_KEYS, WALL_LIMIT_M
from model_comparison.thinning_report import FAMILIES, OPPOSING, STYLE, Blocks, de
from simple_social_step import ROOT

# Zeilen von Ego-MoFlow (Festlegung vom 21.12.2026) mit den Namen der Arbeit: eine Welt = K 1, 20 Welten = K 20
EGO_FAMILIES = [
    ("ego_voraus_k20", "Ego-MoFlow (20 Welten)", ["egomf_w6b_a_o2z_top15"]),
    ("ego_voraus_k1", "Ego-MoFlow (eine Welt)", ["egomf_w6b_a_o2s_top15"]),
    ("ego_a_k20", "CAT-K A ohne Vorausschau (20 Welten)", ["egomf_w6b_a_top15"]),
    ("ego_a_k1", "CAT-K A ohne Vorausschau (eine Welt)", ["egomf_w6b_a"]),
    ("ego_alt_k20", "vor CAT-K (20 Welten)", ["egomf_student_top15"]),
    ("ego_alt_k1", "vor CAT-K (eine Welt)", ["egomf_student"]),
    ("ego_b_k20", "CAT-K B (20 Welten)", ["egomf_w6b_b_top15"]),
    ("ego_b_k1", "CAT-K B (eine Welt)", ["egomf_w6b_b"]),
]
_AFTER = [family[0] for family in FAMILIES].index("d2a")  # Ego-MoFlow steht nach den Endmodellen, vor den Vergleichen
TABLE_FAMILIES = [*FAMILIES[:_AFTER], *EGO_FAMILIES,
                  *(family for family in FAMILIES[_AFTER:] if not family[0].startswith("egomf"))]
RULE_FAMILIES = ("ego_voraus_k20", "ego_voraus_k1")  # die Vorausschau vermeidet Kontakt ausdrücklich
RULE_TARGETS = ("kontakt", "paar_kontakt", "seite_kontakt")  # alle drei zählen mit derselben Kontaktgrenze
# Vorab festgelegte gepaarte Vergleiche: mit Vorausschau minus ohne, bei gleicher Zahl der Welten
PAIRS = (("ego_voraus_k20", "ego_a_k20"), ("ego_voraus_k1", "ego_a_k1"))
# Spalten der gepaarten Tabelle: (Maß, Faktor auf die Einheit der Spalte, Nachkommastellen, Überschrift)
PAIRED = (("es_k1", 100.0, 1, "Energy Score [cm]"), ("ade_k1", 100.0, 1, "ADE, K = 1 [cm]"),
          ("streuung", 100.0, 1, "Streuung [cm]"), ("kontakt", 1.0, 1, "Kontakt [Prozentpunkte]"),
          ("paar_kontakt", 1.0, 1, "Gegenbegegnungen mit Kontakt [Prozentpunkte]"),
          ("wand", 1.0, 2, "hinter der Wand [Prozentpunkte]"), ("tempo_direkt", 1.0, 2, "Tempo relativ zum echten"))
# Modellvergleiche A − B, vor dem test-Lauf festgelegt (docs/Modellvergleiche_Festlegung_2026-12-25.md): Rolle, Titel, A, B,
# Maße. Bezug ist je Maß das auf val beste Modell; auf test bleiben es dieselben Paare, auch wenn dort ein anderes vorn
# liegt. Mit gegen ohne Vorausschau gehört zu den Hauptvergleichen, steht mit eigener Lesart aber in ``PAIRS``. Bei einer
# Welt ist der Energy Score gleich dem ADE; solche Paare stehen deshalb nur einmal da.
MAIN, EXTRA = "haupt", "ergaenzend"


def _against(role: str, title: str, models: tuple[str, ...], reference: str, *measures: str) -> tuple:
    return tuple((role, title, model, reference, measures) for model in models)


COMPARISONS = (
    *_against(MAIN, "Energy Score gegen SPDiff",
              ("gru", "agent", "teacher", "student", "ego_voraus_k20", "ego_voraus_k1"), "spdiff", "es_k1"),
    *_against(MAIN, "ADE gegen Social-GRU, nur Modelle mit einer Vorhersage", ("agent", "ego_voraus_k1"), "gru", "ade_k1"),
    *_against(MAIN, "Kontakt gegen Agenten-Policy, nur Modelle ohne Kontaktregel",
              ("gru", "spdiff", "teacher", "student"), "agent", "kontakt"),
    *_against(MAIN, "Hinter der Wand gegen Agenten-Policy",
              ("gru", "spdiff", "teacher", "student", "ego_voraus_k20", "ego_voraus_k1"), "agent", "wand"),
    *_against(MAIN, "Feinabstimmung mit CAT-K gegen vorher, beide ohne Vorausschau",
              ("ego_a_k20",), "ego_alt_k20", "es_k1", "ade_k1", "kontakt", "wand"),
    *_against(MAIN, "Feinabstimmung mit CAT-K gegen vorher, beide ohne Vorausschau",
              ("ego_a_k1",), "ego_alt_k1", "ade_k1", "kontakt", "wand"),
    *_against(EXTRA, "Energy Score gegen Social-GRU", ("teacher", "ego_voraus_k20"), "gru", "es_k1"),
    *_against(EXTRA, "SPDiff gegen MoFlow-Teacher", ("spdiff",), "teacher", "kontakt", "wand"),
    *_against(EXTRA, "MoFlow-Student gegen Teacher", ("student",), "teacher",
              "es_k1", "ade_k1", "streuung", "kontakt", "wand"),
    *_against(EXTRA, "MoFlow-Teacher D1 gegen D2a", ("teacher",), "d2a", "es_k1", "ade_k1", "kontakt", "wand"),
    *_against(EXTRA, "Ego-MoFlow, 20 Welten gegen eine Welt", ("ego_voraus_k20",), "ego_voraus_k1", "wand"),
    *_against(EXTRA, "Kontakt von Ego-MoFlow gegen Agenten-Policy", ("ego_voraus_k20", "ego_voraus_k1"), "agent", "kontakt"),
    *_against(EXTRA, "Kontakt gegen die echten Bahnen", ("agent", "ego_voraus_k1"), "echt", "kontakt"),
    *_against(EXTRA, "Konstante Geschwindigkeit gegen das jeweilige Bezugsmodell", ("cvm",), "spdiff", "es_k1"),
    *_against(EXTRA, "Konstante Geschwindigkeit gegen das jeweilige Bezugsmodell", ("cvm",), "gru", "ade_k1"),
    *_against(EXTRA, "Konstante Geschwindigkeit gegen das jeweilige Bezugsmodell", ("cvm",), "agent", "kontakt", "wand"),
)
# Maß: (Faktor auf die Einheit, Nachkommastellen, Einheit, Name im Vergleich)
COMPARISON_UNITS = {"es_k1": (100.0, 1, "cm", "Energy Score"), "ade_k1": (100.0, 1, "cm", "ADE"),
                    "streuung": (100.0, 1, "cm", "Streuung"), "kontakt": (1.0, 1, "Prozentpunkte", "Kontakt"),
                    "wand": (1.0, 2, "Prozentpunkte", "hinter der Wand")}
ES_EQUAL_CM = 1.0  # Lesart W1: innerhalb von ±1 cm „gleich gut“
ADE_NOTABLE_CM = 3.0  # Lesart W3: auffällig ab +3 cm
WALL_NOTABLE = 2.0  # W3: am 11.12. als Anteil (über 2 %) festgelegt, am 21.12. als Unterschied (ab +2 Prozentpunkte)
# Orientierungsmarke für alle Quellen, bis |x| = 4,00 m: am 24.12. vom Verfasser gesetzt, nach den val- und vor den
# test-Zahlen (Nachtrag in docs/Ego_MoFlow_Festlegung_2026-12-21.md)
WALL_MARK = 1.0
WALL_OLD_M = 4.25  # Bereich bis endtabelle_run/v3 (Wandband aus train)
WALL_EXTRA = "wand_400"  # Nachtrag zum val-Lauf (v3): Wandtreffer bis 4,00 m je Szene
KEYS = ("ade_m", "fde_m", "kontakt", "tempo_rel", "endstillstand", "wand", "ausgang")
SPREAD_KEY = "streuung_m"  # je Person [n], ab endtabelle_run/v3 (Energy Score)
OLD_FORMATS = ("endtabelle_run/v1", "endtabelle_run/v2")  # ohne Streuung
PAIR_EXTRA = {"p_a": "a", "p_b": "b", "p_ttc": "ttc", "p_strom": "strom"}  # Paarfelder ab endtabelle_run/v2
TIMED_GROUPS = ("schnell", "spdiff")  # Gruppen mit eigener Zeitmessung (D2a hat dieselbe Rechenzeit wie D1)
TTC_TARGET_S = 2.0  # wie seiten_echt.py: je physischem Paar das Fenster mit TTC am nächsten an 2 s
SIDE_CODES = {"seite_kontakt": (0,), "seite_offen": (1,), "seite_rechts": (2,), "seite_links": (3,),
              "seite_passage": (2, 3)}
STREAMS = {"plus": 1, "minus": -1}
# Maß: (Art, Faktor, Nachkommastellen, Überschrift)
MEASURES: dict[str, tuple[str, float, int, str]] = {
    "ade_k1": ("mean", 1.0, 3, "ADE, K = 1 [m]"),
    "fde_k1": ("mean", 1.0, 3, "FDE, K = 1 [m]"),
    "ade_k20": ("mean", 1.0, 3, "minADE, K = 20 [m]"),
    "fde_k20": ("mean", 1.0, 3, "minFDE, K = 20 [m]"),
    "ade_h6": ("mean", 1.0, 3, "ADE, feste Zukunft k [m]"),
    # Bandbreite (ab v3): Energy Score, Streuung der Zukünfte, Streuung/ADE (Verhältnis zweier Summen)
    "es_k1": ("mean", 1.0, 3, "Energy Score [m]"),
    "streuung": ("mean", 1.0, 3, "Streuung der Zukünfte [m]"),
    "streuung_ade": ("spread_ratio", 1.0, 2, "Streuung/ADE"),
    "fde_h6": ("mean", 1.0, 3, "FDE, feste Zukunft k [m]"),
    "kontakt": ("mean", 100.0, 1, "Kontakt [%]"),
    "paar_kontakt": ("pair", 100.0, 1, "Gegenbegegnungen mit Kontakt [%]"),
    "wand": ("mean", 100.0, 2, "hinter der Wand [%]"),
    "wand_425": ("mean", 100.0, 2, "hinter der Wand bis 4,25 m [%]"),  # Kontrolle, bis 24.12. der Hauptwert
    "tempo_rel": ("median", 1.0, 2, "Tempo relativ zum beobachteten (Median)"),
    "tempo_direkt": ("median_echt", 1.0, 2, "Tempo relativ zum echten (Median)"),  # direkter Tempovergleich
    # Seitenwahl je Gegenbegegnung (E-3): Anteile der vier Ausgänge, zusammen 100 %
    "seite_kontakt": ("code", 100.0, 1, "Kontakt [%]"),
    "seite_offen": ("code", 100.0, 1, "ohne Kontakt, keine Passage [%]"),
    "seite_rechts": ("code", 100.0, 1, "ohne Kontakt, rechts vorbei [%]"),
    "seite_links": ("code", 100.0, 1, "ohne Kontakt, links vorbei [%]"),
    "seite_passage": ("code", 100.0, 1, "kontaktfreie Passagen (Nenner) [%]"),
    "rechts_quote": ("ratio", 100.0, 1, "rechts unter den kontaktfreien Passagen [%]"),
    "gleiche_seite": ("same", 100.0, 1, "gleiche Seite wie echt [%]"),
    # Kontrolle: seitliche Abweichung zum Zeitpunkt des kleinsten Abstands je Strom (kontaktfreie Passagen)
    "plus_rechts": ("stream", 100.0, 1, "+x-Strom: weicht nach rechts aus [%]"),
    "plus_links": ("stream", 100.0, 1, "+x-Strom: weicht nach links aus [%]"),
    "plus_cm": ("stream", 1.0, 1, "+x-Strom: Abweichung nach rechts [cm]"),
    "minus_rechts": ("stream", 100.0, 1, "-x-Strom: weicht nach rechts aus [%]"),
    "minus_links": ("stream", 100.0, 1, "-x-Strom: weicht nach links aus [%]"),
    "minus_cm": ("stream", 1.0, 1, "-x-Strom: Abweichung nach rechts [cm]"),
}
ACCURACY = ("ade_k1", "fde_k1", "ade_k20", "fde_k20")
BAND = ("es_k1", "streuung", "streuung_ade")
BEHAVIOUR = ("kontakt", "paar_kontakt", "wand", "tempo_rel", "tempo_direkt")
SIDE = ("seite_kontakt", "seite_offen", "seite_rechts", "seite_links", "seite_passage", "rechts_quote",
        "gleiche_seite")
STREAM = ("plus_rechts", "plus_links", "plus_cm", "minus_rechts", "minus_links", "minus_cm")
# gegen die echte Zukunft; für echt sinnlos
ERROR_MEASURES = (*ACCURACY, *BAND, "ade_h6", "fde_h6", "gleiche_seite", "tempo_direkt")
# von Hand gesetzt: Quotienten des direkten Tempovergleichs werden hier gekappt. Ein Median um 1 ändert sich dadurch
# nicht; ohne die Grenze macht eine fast stehende Person die Klassen des Bootstraps zu grob und verschiebt den Bereich.
DIRECT_TEMPO_CAP = 10.0
MATCH_M = 1e-5  # von Hand gesetzt: Abgleich mit der Ausdünnung gilt bis 10 µm als gleich (float32, GPU gegen CPU)
# von Hand gesetzt (E-2): mittlere Abweichung der Zählmaße (Kontakt, Wand, Ausgang je Person bzw. Paar). Auf
# demselben Gerät muss alles gleich sein; GPU gegen CPU darf eine Schwelle selten kippen (0,05 Prozentpunkte).
COUNT_MEAN_SAME_DEVICE = 1e-6
COUNT_MEAN_OTHER_DEVICE = 5e-4


def resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def shown(path: Path) -> str:
    """Pfad relativ zum Projekt, wenn er darin liegt."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def cell(entry: dict[str, Any] | None, digits: int, interval: bool = True) -> str:
    if entry is None or entry.get("wert") is None:
        return "–"
    text = de(entry["wert"], digits)
    if interval and entry.get("bereich"):
        text += f" ({de(entry['bereich'][0], digits)}–{de(entry['bereich'][1], digits)})"
    return text


def signed(entry: dict[str, Any] | None, digits: int) -> str:
    """Unterschied mit Vorzeichen und Bereich."""
    if entry is None or entry.get("wert") is None:
        return "–"

    def number(value: float) -> str:
        value = round(value, digits) + 0.0  # + 0.0: aus −0,0 wird 0,0
        return ("+" if value > 0 else "") + de(value, digits)

    text = number(entry["wert"])
    return text + (f" ({number(entry['bereich'][0])} bis {number(entry['bereich'][1])})" if entry.get("bereich") else "")


def seconds_text(value: float | None) -> str:
    if value is None or not np.isfinite(value):
        return "–"
    digits = 0 if value >= 100 else 1 if value >= 10 else 2 if value >= 1 else 3 if value >= 0.01 else 5
    return de(value, digits)


# Laden ---------------------------------------------------------------------------------------------

def load(folder: Path) -> dict[str, Any]:
    stamps = {path.stem.removeprefix("lauf_"): json.loads(path.read_text(encoding="utf-8"))
              for path in sorted(folder.glob("lauf_*.json"))}
    if not stamps:
        raise SystemExit(f"Keine lauf_*.json in {folder}")
    first = next(iter(stamps.values()))
    for name, stamp in stamps.items():
        for key in ("indizes", "model_seed", "kontakt_m", "passage_m", "szenen", "daten_sha256", "h6_seed", "stride"):
            if stamp[key] != first[key]:
                raise SystemExit(f"Gruppe {name}: {key} weicht von den anderen Gruppen ab")
        if stamp.get("split", "val") != first.get("split", "val") or stamp["format"] != first["format"]:
            raise SystemExit(f"Gruppe {name}: Split oder Format weicht von den anderen Gruppen ab")
        if stamp.get("wand_m") != first.get("wand_m"):
            raise SystemExit(f"Gruppe {name}: der Wandbereich weicht von den anderen Gruppen ab")
    groups = list(stamps)
    models = [model for name in groups for model in stamps[name]["modelle"]]
    indices = [index for index in first["indizes"]
               if all((folder / "teile" / name / f"szene_{index:04d}.npz").exists() for name in groups)]
    # Seitenwahl erst ab endtabelle_run/v2; ältere Läufe haben sie nicht
    side = first["format"] != "endtabelle_run/v1"
    spread = first["format"] not in OLD_FORMATS
    keys = KEYS + (SIDE_KEYS if side else ()) + ((SPREAD_KEY,) if spread else ())
    # Wand bis 4,00 m: ab v4 in der Datei, beim v3-Lauf auf val aus dem Nachtrag; sonst gilt der alte Bereich
    extra = "wand_m" not in first and (folder / WALL_EXTRA).is_dir()
    wall_m = WALL_LIMIT_M if extra else first.get("wand_m", WALL_OLD_M)
    keys += ("wand_425",) if extra or "wand_m" in first else ()
    record: dict[str, list] = {key: [] for key in ("szene", "start", "aufnahme", "person", "streng", "zukunft")}
    pair: dict[str, list] = {key: [] for key in ("szene", "start", "aufnahme", "art",
                                                 *(PAIR_EXTRA.values() if side else ()))}
    values: dict[str, dict[str, list]] = {model: {key: [] for key in keys} for model in models}
    seconds: dict[str, list] = {model: [] for model in models}
    recordings: list[str] = []
    empty, outside = 0, 0
    for index in indices:
        files = {}
        for name in groups:
            with np.load(folder / "teile" / name / f"szene_{index:04d}.npz") as handle:
                files[name] = {key: handle[key] for key in handle.files}
        metas = {name: json.loads(str(data["meta"])) for name, data in files.items()}
        for name in groups:
            if metas[name]["stamp"] != stamps[name]["stamp_id"]:
                raise SystemExit(f"Szene {index}, Gruppe {name}: Datei gehört zu einem anderen Lauf")
        meta = metas[groups[0]]
        outside += int(meta["streng_ausserhalb"])
        if meta["leer"]:
            empty += 1
            continue
        base = files[groups[0]]
        if extra:
            for name in groups:
                add_wall(files[name], folder / WALL_EXTRA / name / f"szene_{index:04d}.npz", stamps[name])
        for name in groups[1:]:
            for key in ("r_person", "r_streng", "p_a", "p_b", "p_art", *(("p_ttc", "p_strom") if side else ())):
                if not np.array_equal(base[key], files[name][key]):
                    raise SystemExit(f"Szene {index}: {key} unterscheidet sich zwischen den Gruppen")
        if meta["aufnahme"] not in recordings:
            recordings.append(meta["aufnahme"])
        number, count, pairs = recordings.index(meta["aufnahme"]), len(base["r_person"]), len(base["p_art"])
        for key, value in (("szene", index), ("start", meta["start_frame"]), ("aufnahme", number),
                           ("zukunft", meta["zukunft_h6"])):
            record[key].append(np.full(count, value))
        record["person"].append(base["r_person"])
        record["streng"].append(base["r_streng"].astype(bool))
        for key, value in (("szene", index), ("start", meta["start_frame"]), ("aufnahme", number)):
            pair[key].append(np.full(pairs, value))
        pair["art"].append(base["p_art"])
        if side:
            for source, target in PAIR_EXTRA.items():
                pair[target].append(base[source])  # p_strom ist [P,2], die anderen [P]
        for name in groups:
            for model in stamps[name]["modelle"]:
                for key in keys:
                    values[model][key].append(files[name][f"{model}|{key}"])
                seconds[model].append(float(files[name][f"{model}|sekunden"]))
    if not record["person"]:
        raise SystemExit("Noch keine fertige Szene in allen Gruppen")
    return {
        "stamps": stamps, "groups": groups, "models": models, "indices": indices, "planned": len(first["indizes"]),
        "split": first.get("split", "val"), "seitenwahl": side, "energy_score": spread, "wand_m": wall_m,
        "wand_nachtrag": extra,
        "recordings": recordings, "leer": empty, "streng_ausserhalb": outside,
        "record": {key: np.concatenate(value) for key, value in record.items()},
        "pair": {key: np.concatenate(value) for key, value in pair.items()},
        "values": {model: {key: np.concatenate(value, axis=-1) for key, value in entries.items()}
                   for model, entries in values.items()},
        "seconds": {model: np.array(value) for model, value in seconds.items()},
    }


def add_wall(entry: dict[str, np.ndarray], path: Path, stamp: dict[str, Any]) -> None:
    """Wandtreffer bis 4,00 m aus dem Nachtrag einsetzen; der gespeicherte Wert bis 4,25 m bleibt als ``wand_425``."""
    if not path.exists():
        raise SystemExit(f"{path} fehlt: Der Nachtrag bis 4,00 m muss alle Gruppen und Szenen enthalten")
    with np.load(path) as handle:
        if str(handle["stamp"]) != stamp["stamp_id"] or not np.array_equal(handle["r_person"], entry["r_person"]):
            raise SystemExit(f"{path} gehört zu einem anderen Lauf")
        for model in stamp["modelle"]:
            key, wall = f"{model}|wand", handle[f"{model}|wand"].astype(np.float32)
            if wall.shape != entry[key].shape:
                raise SystemExit(f"{path}: {model} hat eine andere Zahl von Zukünften oder Personen")
            entry[f"{model}|wand_425"], entry[key] = entry[key], wall


# Zusammenfassen ----------------------------------------------------------------------------------

def series(entry: dict[str, np.ndarray], measure: str, future: np.ndarray) -> np.ndarray | None:
    """Wert je Person [R] (bei ``median`` je Zukunft und Person [K,R]); None, wenn das Maß für das Modell fehlt.

    ``entry`` hält die Felder eines Modells je Zukunft [K,R]; ``future`` ist die feste Zukunft k je Person."""
    error = {"ade": entry["ade_m"], "fde": entry["fde_m"]}
    samples = entry["ade_m"].shape[0]
    if measure in ("es_k1", "streuung"):
        if SPREAD_KEY not in entry:
            return None  # Lauf vor v3: ohne Streuung
        spread = entry[SPREAD_KEY].astype(np.float64)
        if measure == "streuung":
            return None if samples == 1 else spread
        # Energy Score, fairer Schätzer: bei einer Zukunft gibt es keine Streuung, dann ist ES = ADE
        return entry["ade_m"].astype(np.float64).mean(0) - 0.5 * (np.zeros_like(spread) if samples == 1 else spread)
    head, _, tail = measure.partition("_")
    if head in error:
        values = error[head].astype(np.float64)
        if tail == "k1":
            return values.mean(0)
        if samples == 1:
            return None  # K = 20 und feste Zukunft gibt es nur bei Modellen mit mehreren Zukünften
        if tail == "k20":
            return values.min(0)
        if tail == "h6":
            return values[future, np.arange(values.shape[1])]
        raise KeyError(measure)
    if measure in ("kontakt", "wand", "wand_425"):
        return entry[measure].astype(np.float64).mean(0) if measure in entry else None
    if measure == "tempo_rel":
        return entry["tempo_rel"].astype(np.float64)
    raise KeyError(measure)


def direct_tempo(entry: dict[str, np.ndarray], real: dict[str, np.ndarray]) -> np.ndarray:
    """Direkter Tempovergleich [K,R]: Tempo der Vorhersage durch das tatsächliche Tempo derselben Person.

    Beide ``tempo_rel`` haben denselben Nenner, das Tempo vor dem Anker; er kürzt sich heraus. NaN bleibt, wo dieser
    Nenner fehlt oder die Person sich in Wirklichkeit gar nicht bewegt."""
    actual = real["tempo_rel"][0].astype(np.float64)
    return entry["tempo_rel"].astype(np.float64) / np.where(actual > 0, actual, np.nan)


def interval(draws: np.ndarray) -> list[float] | None:
    """95-%-Bereich der Bootstrap-Ziehungen; nicht definierte Ziehungen zählen nicht."""
    usable = draws[np.isfinite(draws)]
    return [float(value) for value in np.quantile(usable, [0.025, 0.975])] if len(usable) else None


def family_entry(results: list[tuple[float | None, np.ndarray | None]]) -> dict[str, Any] | None:
    """Mittel der Seeds mit Bootstrap-Bereich (die Ziehungen aller Seeds nutzen dieselben Blöcke) und Spanne."""
    if not results or any(point is None for point, _ in results):
        return None
    points = [float(point) for point, _ in results]
    entry = {"wert": float(np.mean(points)), "bereich": interval(np.mean([draw for _, draw in results], axis=0))}
    if len(points) > 1:
        entry["seeds"] = points
        entry["spanne"] = [min(points), max(points)]
    return entry


class Summary:
    """Alle Maße je Modell oder Familie auf einer Auswahl von Personen und Paaren."""

    def __init__(self, data: dict[str, Any], blocks: Blocks):
        self.data, self.blocks = data, blocks
        record, pair = data["record"], data["pair"]
        self.block = blocks.of(record["aufnahme"], record["start"])
        self.pair_block = (blocks.of(pair["aufnahme"], pair["start"]) if len(pair["art"])
                           else np.zeros(0, dtype=np.int64))
        self.opposing = pair["art"] == OPPOSING
        self.single = single_windows(pair, self.opposing) if "ttc" in pair else None

    def compute(self, model: str, measure: str, persons: np.ndarray, pairs: np.ndarray):
        kind, factor = MEASURES[measure][:2]
        values = self.data["values"][model]
        if model == "echt" and measure in ERROR_MEASURES:
            return None, None
        if kind == "pair":
            mask = pairs & self.opposing
            if not mask.any():
                return None, None
            share = factor * (values["ausgang"][:, mask] == 0).mean(0)
            return self.blocks.mean(share, self.pair_block[mask])
        if kind in ("code", "ratio", "same", "stream"):
            return self.side(model, measure, pairs & self.opposing)
        if kind == "spread_ratio":  # Streuung/ADE als Verhältnis zweier Summen, wie in der Übersicht vom 06.12.
            spread = series(values, "streuung", self.data["record"]["zukunft"])
            if spread is None or not persons.any():
                return None, None
            ade = values["ade_m"].astype(np.float64).mean(0)
            return self.blocks.ratio(factor * spread[persons], ade[persons], self.block[persons])
        if kind == "median_echt":
            real = self.data["values"].get("echt")
            if real is None or not persons.any():
                return None, None
            ratio = np.minimum(direct_tempo(values, real)[:, persons], DIRECT_TEMPO_CAP)
            return self.blocks.median(factor * ratio, self.block[persons])
        value = series(values, measure, self.data["record"]["zukunft"])
        if value is None or not persons.any():
            return None, None
        if kind == "median":
            return self.blocks.median(factor * value[:, persons], self.block[persons])
        return self.blocks.mean(factor * value[persons], self.block[persons])

    def side(self, model: str, measure: str, mask: np.ndarray):
        """Seitenwahl-Maße auf den Gegenbegegnungen ``mask`` (E-3); None ohne Seitencodes oder ohne Paare."""
        kind, factor = MEASURES[measure][:2]
        values = self.data["values"][model]
        if "seite" not in values or not mask.any():
            return None, None
        codes = values["seite"][:, mask]  # [K,Q]
        passage = np.isin(codes, (2, 3))
        block = self.pair_block[mask]
        if kind == "code":
            return self.blocks.mean(factor * np.isin(codes, SIDE_CODES[measure]).mean(0), block)
        if kind == "ratio":
            return self.blocks.ratio(factor * (codes == 2).sum(0), passage.sum(0), block)
        if kind == "same":  # nur Paare, die in Wirklichkeit kontaktfrei rechts oder links vorbeigehen
            if "echt" not in self.data["values"]:
                return None, None
            real = self.data["values"]["echt"]["seite"][0, mask]
            chosen = np.isin(real, (2, 3))
            if not chosen.any():
                return None, None
            same = passage[:, chosen] & (codes[:, chosen] == real[chosen][None])
            return self.blocks.ratio(factor * same.sum(0), passage[:, chosen].sum(0), block[chosen])
        # kind == "stream": je Person des Paars ihr eigener Strom (+x oder -x) und ihre Abweichung nach rechts
        from model_comparison.worldbuilder.metrics import DEVIATION_EPS_M

        stream, what = STREAMS[measure.split("_")[0]], measure.split("_")[1]
        numerator, denominator = np.zeros(codes.shape[1]), np.zeros(codes.shape[1])
        for column, key in enumerate(("abw_a", "abw_b")):
            use = passage & (self.data["pair"]["strom"][mask, column] == stream)[None]
            right = values[key][:, mask].astype(np.float64)
            hit = {"rechts": right > DEVIATION_EPS_M, "links": right < -DEVIATION_EPS_M}.get(what)
            numerator += (np.where(use, 100.0 * right, 0.0) if hit is None else use & hit).sum(0)
            denominator += use.sum(0)
        return self.blocks.ratio(factor * numerator, denominator, block)

    def table(self, members: list[str], measures, persons: np.ndarray | None = None,
              pairs: np.ndarray | None = None) -> dict[str, Any]:
        persons = np.ones(len(self.block), dtype=bool) if persons is None else persons
        pairs = np.ones(len(self.pair_block), dtype=bool) if pairs is None else pairs
        return {measure: family_entry([self.compute(model, measure, persons, pairs) for model in members])
                for measure in measures}


    def difference(self, members: list[str], others: list[str], measure: str, factor: float = 1.0,
                   recording: int | None = None) -> dict | None:
        """Gepaarter Unterschied A − B (je Mittel der Seeds) mit Bootstrap-Bereich; ``recording`` nur eine Aufnahme.

        Beide Seiten stammen von denselben Personen bzw. Paaren und benutzen dieselben Blockziehungen; der Bereich ist
        deshalb der des Unterschieds und nicht aus den beiden Einzelbereichen zusammengesetzt."""
        everyone = (np.ones(len(self.block), dtype=bool), np.ones(len(self.pair_block), dtype=bool)) \
            if recording is None else (self.data["record"]["aufnahme"] == recording, self.data["pair"]["aufnahme"] == recording)
        sides = [[self.compute(model, measure, *everyone) for model in group] for group in (members, others)]
        if any(point is None for side in sides for point, _ in side):
            return None
        first, second = (np.mean([point for point, _ in side]) for side in sides)
        draws = np.subtract(*(np.mean([draw for _, draw in side], axis=0) for side in sides))
        return {"wert": float(factor * (first - second)), "bereich": interval(factor * draws)}


def compare_models(summary: Summary, present: dict[str, tuple[str, list[str]]]) -> tuple[list[dict[str, Any]], list[str]]:
    """Die festgelegten Modellvergleiche: Unterschied mit Bereich und Wert je Aufnahme.

    Paare, für die ein Modell oder Maß fehlt, stehen in der zweiten Liste und fallen nicht still heraus."""
    found, missing = [], []
    for role, title, first, second, measures in COMPARISONS:
        for measure in measures:
            factor, _, unit, label = COMPARISON_UNITS[measure]
            entry = (summary.difference(present[first][1], present[second][1], measure, factor)
                     if first in present and second in present else None)
            if entry is None or entry["bereich"] is None:
                missing.append(f"{first} − {second} ({label})")
                continue
            single = [summary.difference(present[first][1], present[second][1], measure, factor, recording=number)
                      for number in range(len(summary.data["recordings"]))]
            low, high = entry["bereich"]
            found.append({"rolle": role, "titel": title, "a": first, "b": second, "mass": measure, "einheit": unit,
                          "name": f"{present[first][0]} − {present[second][0]}", **entry,
                          "ohne_null": bool(low > 0 or high < 0),
                          "aufnahmen": [None if value is None else value["wert"] for value in single]})
    return found, missing


def reading(paired: dict[str, Any], wall_share: float | None, before: tuple | None = None) -> dict[str, str]:
    """Lesart (W1 und W3) eines gepaarten Vergleichs mit gegen ohne Vorausschau.

    Energy Score, ADE und die beiden Wandmarken vom 11.12. und 21.12. standen vor den val-Zahlen der 373 Szenen fest.
    ``wand`` ist die Marke vom 24.12. (``WALL_MARK``), gesetzt nach den val- und vor den test-Zahlen. Die beiden älteren
    Marken galten für den Bereich bis 4,25 m; ``before`` ist dafür (gepaarter Unterschied, Anteil) in diesem Bereich."""
    score, ade, wall = paired["es_k1"], paired["ade_k1"], paired["wand"]
    low, high = score["bereich"]
    if abs(score["wert"]) <= ES_EQUAL_CM:
        verdict = "gleich gut"
    elif low > 0 or high < 0:
        verdict = "besser" if score["wert"] < 0 else "schlechter"
    else:
        verdict = "unklar"
    result = {"energy_score": verdict, "ade": "auffällig" if ade["wert"] >= ADE_NOTABLE_CM else "nicht auffällig"}
    if wall is not None and wall_share is not None:
        old_wall, old_share = before or (wall, wall_share)
        result["wand"] = "auffällig" if wall_share > WALL_MARK else "nicht auffällig"
        result["wand_11_12"] = "auffällig" if old_share > WALL_NOTABLE else "nicht auffällig"
        result["wand_21_12"] = "auffällig" if old_wall["wert"] >= WALL_NOTABLE else "nicht auffällig"
    return result


def wall_groups(masses: dict[str, dict[str, Any]]) -> dict[str, list[str]]:
    """Quellen nach der Wandmarke: ``ueber``/``unter``, dazu ``offen``, wenn der 95-%-Bereich die Marke enthält."""
    result: dict[str, list[str]] = {"ueber": [], "unter": [], "offen": []}
    for key, entries in masses.items():
        entry = entries.get("wand")
        if key == "echt" or not entry:
            continue
        result["ueber" if entry["wert"] > WALL_MARK else "unter"].append(key)
        if entry.get("bereich") and entry["bereich"][0] <= WALL_MARK <= entry["bereich"][1]:
            result["offen"].append(key)
    return result


def tempo_checks(data: dict[str, Any], families) -> dict[str, int]:
    """Kontrolle zum direkten Tempovergleich: Personen, die sich in Wirklichkeit gar nicht bewegen (fallen dort heraus),
    und Quotienten über ``DIRECT_TEMPO_CAP`` (alle Zukünfte aller Modelle). Beides sollte 0 sein."""
    if "echt" not in data["values"]:
        return {}
    real = data["values"]["echt"]
    actual, over = real["tempo_rel"][0].astype(np.float64), 0
    for key, _, members in families:
        if key != "echt":
            over += sum(int((np.nan_to_num(direct_tempo(data["values"][model], real)) > DIRECT_TEMPO_CAP).sum())
                        for model in members)
    return {"tempo_echt_null": int((actual == 0).sum()), "tempo_gekappt": over}


def single_windows(pair: dict[str, np.ndarray], opposing: np.ndarray) -> np.ndarray:
    """Je physischem Paar (Aufnahme, beide Personen) genau eine Gegenbegegnung: die mit TTC am nächsten an 2 s.
    Die Fenster liegen 0,4 s auseinander; so zählt jedes Paar einmal (Kontrolle zu seiten_echt.py)."""
    chosen = np.zeros(len(opposing), dtype=bool)
    rows = np.flatnonzero(opposing)
    if not len(rows):
        return chosen
    low = np.minimum(pair["a"][rows], pair["b"][rows])
    high = np.maximum(pair["a"][rows], pair["b"][rows])
    recording = pair["aufnahme"][rows]
    order = np.lexsort((np.abs(pair["ttc"][rows].astype(np.float64) - TTC_TARGET_S), high, low, recording))
    keys = np.stack([recording[order], low[order], high[order]], axis=1)
    first = np.ones(len(order), dtype=bool)
    first[1:] = np.any(keys[1:] != keys[:-1], axis=1)
    chosen[rows[order[first]]] = True
    return chosen


def summarize(data: dict[str, Any], blocks: Blocks) -> dict[str, Any]:
    summary = Summary(data, blocks)
    record, pair = data["record"], data["pair"]
    families = [(key, label, members) for key, label, members in TABLE_FAMILIES
                if all(m in data["values"] for m in members)]
    # E-10: Fehlt ein Seed einer Familie, fällt sie sonst still heraus
    partial = [label for key, label, members in TABLE_FAMILIES
               if any(m in data["values"] for m in members) and not all(m in data["values"] for m in members)]
    everything = list(MEASURES)
    result: dict[str, Any] = {
        "familien": [{"schluessel": key, "name": label, "modelle": members} for key, label, members in families],
        "familien_unvollstaendig": partial,
        "masse": {key: summary.table(members, everything) for key, _, members in families},
        "aufnahmen": {},
        "streng": {model: summary.table([model], ACCURACY, persons=record["streng"]) for model in data["models"]
                   if model != "echt"},
    }
    present = {key: (label, members) for key, label, members in families}
    result["gepaart"] = []
    for first, second in PAIRS:
        if first in present and second in present:
            paired = {measure: summary.difference(present[first][1], present[second][1], measure, factor)
                      for measure, factor, *_ in PAIRED}
            wall, old = (result["masse"][first][measure] for measure in ("wand", "wand_425"))
            old_paired = summary.difference(present[first][1], present[second][1], "wand_425")
            before = None if old is None or old_paired is None else (old_paired, old["wert"])
            result["gepaart"].append({
                "a": first, "b": second, "name": f"{present[first][0]} − {present[second][0]}", "masse": paired,
                "wand_425": None if before is None else before[0],
                "lesart": reading(paired, None if wall is None else wall["wert"], before)})
    result["vergleiche"], result["vergleiche_fehlen"] = compare_models(summary, present)
    if data["wand_m"] == WALL_LIMIT_M:
        result["wandmarke"] = {"marke_prozent": WALL_MARK, "bis_m": data["wand_m"], **wall_groups(result["masse"])}
    if summary.single is not None:
        result["seite_einzeln"] = {key: summary.table(members, SIDE, pairs=summary.single) for key, _, members in families}
    for number, recording in enumerate(data["recordings"]):
        persons, pairs = record["aufnahme"] == number, pair["aufnahme"] == number
        result["aufnahmen"][recording] = {key: summary.table(members, (*ACCURACY, *BAND, *BEHAVIOUR, *SIDE), persons, pairs)
                                          for key, _, members in families}
    result["umfang"] = {
        "szenen": int(len(np.unique(record["szene"]))), "leere_szenen": int(data["leer"]),
        "personen": int(len(record["person"])), "streng": int(record["streng"].sum()),
        # mit bekanntem Tempo vor dem Anker (für alle Quellen gleich): Bezugsmenge beider Tempowerte
        "mit_tempo": int(np.isfinite(next(iter(data["values"].values()))["tempo_rel"][0]).sum()),
        **tempo_checks(data, families),
        "streng_ausserhalb_kohorte": int(data["streng_ausserhalb"]),
        "paare": int(len(pair["art"])), "gegenbegegnungen": int(summary.opposing.sum()), "bloecke": int(blocks.count),
        "gegenbegegnungen_einzeln": None if summary.single is None else int(summary.single.sum()),
        "aufnahmen": {recording: {"szenen": int(len(np.unique(record["szene"][record["aufnahme"] == number]))),
                                  "personen": int((record["aufnahme"] == number).sum()),
                                  "streng": int((record["streng"] & (record["aufnahme"] == number)).sum()),
                                  "gegenbegegnungen": int((summary.opposing & (pair["aufnahme"] == number)).sum())}
                      for number, recording in enumerate(data["recordings"])},
    }
    return result


# Kontrollen -----------------------------------------------------------------------------------------

def earlier_results(stamps: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Frühere val-Auswertungen neben den Checkpoints (strenge Kohorte, 4,8 s): ADE/FDE als Mittel und Bestwert."""
    paths = {model: entry["pfad"] for stamp in stamps.values() for model, entry in stamp["checkpoints"].items()}
    found: dict[str, dict[str, Any]] = {}

    def take(model: str, path: Path, block: dict[str, Any], horizons: list[float], extra: dict[str, Any]) -> None:
        if not horizons or abs(float(horizons[-1]) - 4.8) > 1e-6:
            return
        found[model] = {"datei": shown(path),
                        **{key: float(block[key][-1]) for key in ("ADE_avg", "FDE_avg", "ADE_min", "FDE_min")}, **extra}

    for model, relative in paths.items():
        checkpoint = ROOT / relative
        if model.startswith(("student", "teacher")):
            path = checkpoint.parent.parent / "metrics_val.json"
            if path.exists():
                block = json.loads(path.read_text(encoding="utf-8"))
                take(model, path, block, block.get("horizons_s", []),
                     {"personen": block.get("num_trajs"), "szenen": block.get("num_scenes")})
        elif model == "gru":
            path = checkpoint.parent / "eval_val" / "metrics_val.json"
            if path.exists():
                content = json.loads(path.read_text(encoding="utf-8"))
                for key, name in (("gru", "social_gru"), ("cvm", "constant_velocity")):
                    block = content.get("protocols", {}).get(name)
                    if block:
                        take(key, path, block, block.get("horizons_s", []),
                             {"personen": block.get("num_target_slots"), "szenen": block.get("num_scenes"),
                              "checkpoint": content.get("checkpoint") if key == "gru" else None})
        elif model == "spdiff":
            for path in sorted(checkpoint.parent.glob("comparison_val_*/metrics.json")):
                content = json.loads(path.read_text(encoding="utf-8"))
                entry = content.get("models", {}).get("spdiff", {})
                block = entry.get("protocols", {}).get("all_samples")
                if block:
                    take(model, path, block, block.get("horizons_s", []),
                         {"personen": block.get("num_target_slots"), "szenen": block.get("num_scenes"),
                          "checkpoint": entry.get("checkpoint")})
    return found


def compare_thinning(folder: Path, data: dict[str, Any], references: dict[str, tuple[Path, str]]) -> dict[str, Any]:
    """Gleiche Szenen wie die Ausdünnung bei Stufe 0: größte und mittlere Abweichung je Modell und Maß.

    ``references``: je Gruppe der Endtabelle der Ordner der Ausdünnung und der Name der Gruppe dort."""
    result: dict[str, Any] = {"ordner": {}, "modelle": {}, "szenen": 0}
    for group, stamp in data["stamps"].items():
        if group not in references:
            continue
        reference, name = references[group]
        reference_stamp = reference / f"lauf_{name}.json"
        if not reference_stamp.exists():
            continue
        result["ordner"][group] = f"{shown(reference)} ({name})"
        theirs_stamp = json.loads(reference_stamp.read_text(encoding="utf-8"))
        other_device = stamp.get("geraet", "cpu") != theirs_stamp.get("geraet", "cpu")
        common = sorted(set(theirs_stamp["indizes"]) & set(data["indices"]))
        common = [index for index in common if (reference / "teile" / name / f"szene_{index:04d}.npz").exists()]
        result["szenen"] = max(result["szenen"], len(common))
        for model in stamp["modelle"]:
            entry = result["modelle"].setdefault(model, {"szenen": 0, "personen": 0, "fehler_m": 0.0,
                                                         "streuung_geprueft": False,
                                                         "zaehlung": 0.0, "tempo": 0.0, "andere_personen": 0,
                                                         "zaehlung_summe": 0.0, "zaehlung_anzahl": 0,
                                                         "anderes_geraet": other_device})
            for index in common:
                with np.load(folder / "teile" / group / f"szene_{index:04d}.npz") as handle:
                    mine = {key: handle[key] for key in handle.files}
                with np.load(reference / "teile" / name / f"szene_{index:04d}.npz") as handle:
                    theirs = {key: handle[key] for key in handle.files}
                if json.loads(str(mine["meta"]))["leer"]:
                    continue
                stage = theirs["r_stufe"] == 0
                if not np.array_equal(theirs["r_person"][stage], mine["r_person"]):
                    entry["andere_personen"] += 1
                    continue
                ade, fde = mine[f"{model}|ade_m"].astype(np.float64), mine[f"{model}|fde_m"].astype(np.float64)
                pairs = theirs["p_stufe"] == 0
                gaps = [np.abs(ade.mean(0) - theirs[f"{model}|ade_m"][stage]), np.abs(fde.mean(0) - theirs[f"{model}|fde_m"][stage])]
                if model != "echt":
                    gaps += [np.abs(ade.min(0) - theirs[f"{model}|ade_min_m"][stage]),
                             np.abs(fde.min(0) - theirs[f"{model}|fde_min_m"][stage])]
                key = f"{model}|{SPREAD_KEY}"
                if key in mine and key in theirs:  # Streuung für den Energy Score (ab v3); NaN bei einer Zukunft
                    gaps.append(np.abs(np.nan_to_num(mine[key].astype(np.float64), nan=-1.0)
                                       - np.nan_to_num(theirs[key][stage].astype(np.float64), nan=-1.0)))
                    entry["streuung_geprueft"] = True
                wall = mine.get(f"{model}|wand_425", mine[f"{model}|wand"])  # die Ausdünnung zählt bis 4,25 m
                counts = [np.abs(mine[f"{model}|kontakt"].mean(0) - theirs[f"{model}|kontakt"][stage]),
                          np.abs(np.nan_to_num(wall.mean(0), nan=-1.0)
                                 - np.nan_to_num(theirs[f"{model}|wand"][stage], nan=-1.0))]
                outcome = mine[f"{model}|ausgang"]
                if outcome.shape[1]:
                    shares = np.stack([(outcome == code).mean(0) for code in range(3)])
                    counts.append(np.abs(shares - theirs[f"{model}|ausgang"][:, pairs]).ravel())
                tempo = np.abs(np.nan_to_num(mine[f"{model}|tempo_rel"], nan=-1.0)
                               - np.nan_to_num(theirs[f"{model}|k_tempo_rel"][:, stage], nan=-1.0))
                entry["fehler_m"] = max(entry["fehler_m"], float(max(gap.max(initial=0.0) for gap in gaps)))
                entry["zaehlung"] = max(entry["zaehlung"], float(max(gap.max(initial=0.0) for gap in counts)))
                entry["zaehlung_summe"] += float(sum(gap.sum() for gap in counts))
                entry["zaehlung_anzahl"] += int(sum(gap.size for gap in counts))
                entry["tempo"] = max(entry["tempo"], float(tempo.max(initial=0.0)))
                entry["szenen"] += 1
                entry["personen"] += int(stage.sum())
    for entry in result["modelle"].values():
        # E-2: die Zählmaße (Kontakt, Wand, Ausgang) gehören ins Urteil, als mittlere Abweichung über alle Einträge
        entry["zaehlung_mittel"] = entry.pop("zaehlung_summe") / max(entry.pop("zaehlung_anzahl"), 1)
        entry["zaehlung_grenze"] = COUNT_MEAN_OTHER_DEVICE if entry["anderes_geraet"] else COUNT_MEAN_SAME_DEVICE
        entry["gleich"] = None if entry["szenen"] == 0 and entry["andere_personen"] == 0 else bool(
            entry["andere_personen"] == 0 and entry["fehler_m"] <= MATCH_M and entry["tempo"] <= 1e-4
            and entry["zaehlung_mittel"] <= entry["zaehlung_grenze"])
    return result


# Zeit -------------------------------------------------------------------------------------------------

def timing(folder: Path, families: list[dict[str, Any]]) -> dict[str, Any] | None:
    files = [folder / f"zeit_{group}.json" for group in TIMED_GROUPS]
    contents = [json.loads(path.read_text(encoding="utf-8")) for path in files if path.exists()]
    if not contents:
        return None
    models: dict[str, Any] = {}
    for content in contents:
        for model, entry in content["modelle"].items():
            persons = np.array([scene["personen"] for scene in entry["szenen"]], dtype=float)
            seconds = np.array([np.median(scene["sekunden"]) for scene in entry["szenen"]])
            cpu = np.array([np.median(scene["prozess_sekunden"]) for scene in entry["szenen"]])
            models[model] = {"personen": persons.tolist(), "sekunden": seconds.tolist(),
                             "prozess_anteil": float(cpu.sum() / seconds.sum()) if seconds.sum() > 0 else None}
    result: dict[str, Any] = {"modelle": models, "familien": {}, "bedingungen": [
        {key: content[key] for key in ("gruppe", "faeden", "interop_faeden", "aufwaermen", "wiederholungen",
                                       "last_vorher", "last_nachher", "rechner")} | {"szenen": len(content["indizes"])}
        for content in contents]}
    for family in families:
        members = [model for model in family["modelle"] if model in models]
        if not members or len(members) != len(family["modelle"]):
            continue
        persons = np.array(models[members[0]]["personen"])
        seconds = np.mean([models[model]["sekunden"] for model in members], axis=0)
        usable = (persons >= 2) & (seconds > 0)
        slope = float(np.polyfit(np.log(persons[usable]), np.log(seconds[usable]), 1)[0]) if usable.sum() >= 3 else None
        means = [float(np.mean(models[model]["sekunden"])) for model in members]
        result["familien"][family["schluessel"]] = {
            "mittel": float(seconds.mean()), "median": float(np.median(seconds)), "kleinste": float(seconds.min()),
            "groesste": float(seconds.max()), "exponent": slope, "personen": persons.tolist(), "sekunden": seconds.tolist(),
            "spanne_seeds": [min(means), max(means)] if len(members) > 1 else None,
            "prozess_anteil": float(np.mean([models[model]["prozess_anteil"] or np.nan for model in members])),
        }
    return result


def plot_timing(summary_time: dict[str, Any], families: list[dict[str, Any]], path: Path) -> None:
    from model_comparison.report_tex import TEXT_WIDTH_IN, figure_style

    figure_style()
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(TEXT_WIDTH_IN, 3.2))
    for family in families:
        entry = summary_time["familien"].get(family["schluessel"])
        if entry is None:
            continue
        color, marker, _, _ = STYLE[family["schluessel"]]
        order = np.argsort(entry["personen"])
        x, y = np.array(entry["personen"])[order], np.array(entry["sekunden"])[order]
        axis.plot(x, y, color=color, marker=marker, markersize=3.6, linewidth=0.9, markeredgecolor="white",
                  markeredgewidth=0.5, label=family["name"])
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("Personen in der Szene")
    axis.set_ylabel("Sekunden je Szene")
    axis.grid(which="major")
    axis.set_axisbelow(True)
    axis.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    figure.tight_layout()
    figure.savefig(path.with_suffix(".png"))
    figure.savefig(path.with_suffix(".pdf"))
    plt.close(figure)


# Bericht ----------------------------------------------------------------------------------------------

def write_report(folder: Path, data: dict[str, Any], summary: dict[str, Any], checks: dict[str, Any],
                 time_summary: dict[str, Any] | None, args, preliminary: list[str]) -> None:
    families = summary["familien"]
    by_key = {family["schluessel"]: family for family in families}
    stamp = next(iter(data["stamps"].values()))
    split = data["split"]
    size = summary["umfang"]
    digits = {measure: MEASURES[measure][2] for measure in MEASURES}
    lines = [f"# Endtabelle auf {split} (Kapitel 4.2)", ""]
    if preliminary:
        lines += [f"**Vorläufig: {'; '.join(preliminary)}.**", ""]
    lines += [f"Erstellt mit `model_comparison/endtabelle_report.py` aus {size['szenen']} {split}-Szenen "
              f"(geplant {data['planned']}, jede {stamp['stride']}. Szene; Aufnahmen: {', '.join(data['recordings'])}). "
              "Kein Training, alle Gewichte unverändert"
              + (", test unberührt." if split == "val" else
                 f"; einmaliger Lauf auf test mit den eingefrorenen Checkpoints (Sperre `{LOCK_FILE}`).")
              + (" D2a steht nur als Vergleichszeile dabei; aus test wird nichts nachgewählt."
                 if "d2a" in {family["schluessel"] for family in families} else ""), "", "## Kurz", ""]
    note = folder / "notiz.md"
    lines += [note.read_text(encoding="utf-8").strip() if note.exists() else "_Die Notiz steht noch aus (`notiz.md`)._", ""]

    ego = any(key in by_key for key, _, _ in EGO_FAMILIES)

    def marked(key: str, measure: str, value: str) -> str:
        return f"{value} †" if key in RULE_FAMILIES and measure in RULE_TARGETS and value != "–" else value

    def row(label: str, entries: dict[str, Any], measures, interval: bool = True, key: str = "") -> str:
        return f"| {label} | " + " | ".join(
            marked(key, measure, cell(entries.get(measure), digits[measure], interval)) for measure in measures) + " |"

    dagger = ("† Ziel der Regel, kein unabhängiges Prüfmaß: Die Vorausschau wählt Vorschläge, die diese Kontaktgrenze "
              "einhalten. Das gilt auch für die Gegenbegegnungen, weil dort dieselbe Grenze zählt.")
    has_rule = any(key in by_key for key in RULE_FAMILIES)

    lines += ["## Genauigkeit gegen die echte Zukunft", "",
              "ADE: mittlerer Abstand zur echten Bahn über die 12 Schritte (4,8 s). FDE: Abstand am Ende nach 4,8 s. "
              "K = 1: eine Zukunft, bei den Modellen mit 20 Zukünften der Fehler einer zufällig gezogenen Zukunft "
              "(Mittel über die 20). K = 20: je Person die beste der 20 Zukünfte, ausgesucht mit Blick auf die echte "
              "Zukunft (Orakelwert, nur bei Modellen mit 20 Zukünften). In Klammern der 95-%-Bereich.", "",
              "| Modell | " + " | ".join(MEASURES[measure][3] for measure in ACCURACY) + " |",
              "|---|" + "---|" * len(ACCURACY)]
    for family in families:
        if family["schluessel"] != "echt":
            lines.append(row(family["name"], summary["masse"][family["schluessel"]], ACCURACY))
    if data["energy_score"]:
        lines += ["", "## Bandbreite: Energy Score", "",
                  "Energy Score je Person und Zeitpunkt (β = 1, fairer Schätzer), über die 12 Schritte gemittelt: "
                  "ES = ADE (K = 1) − ½ · Streuung. Streuung: mittlerer Abstand zweier verschiedener Zukünfte derselben "
                  "Person. Kleiner ist besser. Er bewertet den Fächer als Ganzes; bei einer Zukunft ist er gleich dem "
                  "ADE. Streuung/ADE ist das Verhältnis der Summen (nahe 1: die Zukünfte liegen so weit auseinander "
                  "wie vom Ziel entfernt). Nur beschreibend, er entscheidet keine Modellwahl (Festlegung "
                  "`docs/Energy_Score_Festlegung_Endtabelle_2026-12-18.md`). In Klammern der 95-%-Bereich.", "",
                  "| Modell | K | " + MEASURES["ade_k1"][3] + " | " + " | ".join(MEASURES[m][3] for m in BAND) + " |",
                  "|---|---|" + "---|" * (len(BAND) + 1)]
        for family in families:
            if family["schluessel"] == "echt":
                continue
            entries = summary["masse"][family["schluessel"]]
            samples = data["values"][family["modelle"][0]]["ade_m"].shape[0]
            lines.append(f"| {family['name']} | {samples} | {cell(entries.get('ade_k1'), digits['ade_k1'])} | "
                         + " | ".join(cell(entries.get(m), digits[m], m != "streuung_ade") for m in BAND) + " |")
    time_cells = {}
    if time_summary:
        for key, entry in time_summary["familien"].items():
            time_cells[key] = seconds_text(entry["mittel"])
    timed = time_summary is not None
    lines += ["", "## Verhalten" + (" und Rechenzeit" if timed else ""), "",
              f"Kontakt: Anteil der Personen, die einer anderen Person näher kommen als {de(stamp['kontakt_m'], 4)} m "
              "(Paare, die am Anker schon so nah sind, zählen nicht). Gegenbegegnungen: Paare, die bei geradem "
              "Weitergehen in 4,8 s frontal aufeinanderträfen; Anteil mit Kontakt. Hinter der Wand: Vorhersage "
              f"liegt irgendwann jenseits einer der beiden Wände, gezählt bis |x| = {de(data['wand_m'], 2)} m. Tempo: mittleres Tempo der Vorhersage geteilt durch das beobachtete "
              "(1 = so schnell wie vorher). Tempo relativ zum echten: geteilt durch das tatsächliche Tempo derselben "
              "Person in denselben 4,8 s (1 = so schnell wie in Wirklichkeit). Beide Tempowerte zählen nur die "
              f"{size['mit_tempo']} von {size['personen']} Personeneinträgen mit bekanntem Tempo vor dem Anker. "
              "Bei 20 Zukünften zählt jede für sich, dann wird gemittelt."
              + (" Zeit: Mittel je Szene aus der Zeitmessung (unten)." if timed else ""), "",
              "| Quelle | " + " | ".join(MEASURES[measure][3] for measure in BEHAVIOUR)
              + (" | Zeit je Szene [s] |" if timed else " |"),
              "|---|" + "---|" * (len(BEHAVIOUR) + timed)]
    for family in families:
        key = family["schluessel"]
        lines.append(row(family["name"], summary["masse"][key], BEHAVIOUR, key=key)
                     + (f" {time_cells.get(key, '–') if key != 'echt' else '–'} |" if timed else ""))
    if has_rule:
        lines += ["", dagger]
    if summary.get("wandmarke"):
        mark = summary["wandmarke"]

        def listed(keys: list[str]) -> str:
            return ", ".join(f"{by_key[key]['name']} {cell(summary['masse'][key]['wand'], 2)}" for key in keys) or "keine"

        lines += ["", f"**Orientierungsmarke Wand:** auffällig bei mehr als {de(WALL_MARK, 0)} % der Personen, bis |x| = "
                  f"{de(mark['bis_m'], 2)} m (24.12.2026, nach den val- und vor den test-Zahlen gesetzt). Darüber [%]: "
                  f"{listed(mark['ueber'])}. Darunter: {listed(mark['unter'])}. Bereich enthält die Marke, also nicht "
                  f"gesichert: {listed(mark['offen'])}.", "",
                  "Zur Kontrolle dieselben Bahnen mit dem früheren Wandbereich bis 4,25 m [%]: "
                  + ", ".join(f"{family['name']} {cell(summary['masse'][family['schluessel']]['wand_425'], 2, False)}"
                              for family in families) + "."]
        if data["wand_nachtrag"]:
            lines += ["", "Der val-Lauf selbst zählte bis 4,25 m; die Werte bis 4,00 m sind ein Nachtrag aus denselben "
                      f"Vorhersagen (Unterordner `{WALL_EXTRA}`)."]
    if data["seitenwahl"]:
        lines += ["", "## Gegenbegegnungen und Seitenwahl", "",
                  f"Alle {size['gegenbegegnungen']} Gegenbegegnungen der Kohorte (dieselben wie in der Spalte "
                  "„Gegenbegegnungen mit Kontakt“), jede Zukunft für sich, dann gemittelt. Vier Ausgänge, die sich "
                  "ausschließen und zusammen 100 % ergeben: Kontakt; ohne Kontakt keine abgeschlossene Passage; ohne "
                  "Kontakt rechts vorbei; ohne Kontakt links vorbei. Die Seite zählt aus Sicht der gehenden Personen "
                  "(Paarachse aus den beobachteten Laufrichtungen, nicht die Kamera) im Moment des kleinsten Abstands; "
                  "rechts vorbei heißt, beide halten sich rechts. Die Rechtsquote bezieht sich nur auf die "
                  "kontaktfreien Passagen; deren Anteil steht als Nenner daneben (viel Kontakt heißt kleiner Nenner). "
                  "Gleiche Seite wie echt: auf den Paaren, die in Wirklichkeit kontaktfrei vorbeigehen, der Anteil "
                  "der kontaktfreien Modell-Passagen auf derselben Seite. In bi2009 ist 50 % kein natürliches Soll; "
                  "maßgeblich ist der Vergleich mit den echten Bahnen.", "",
                  "| Quelle | " + " | ".join(MEASURES[measure][3] for measure in SIDE) + " |",
                  "|---|" + "---|" * len(SIDE)]
        for family in families:
            lines.append(row(family["name"], summary["masse"][family["schluessel"]], SIDE, key=family["schluessel"]))
        if has_rule:
            lines += ["", dagger]
        if summary.get("seite_einzeln") is not None:
            lines += ["", f"Kontrolle mit einem Fenster je Paar ({size['gegenbegegnungen_einzeln']} Paare; je Aufnahme "
                      "und Personenpaar die Gegenbegegnung mit der Zeit bis zum Zusammentreffen am nächsten an 2 s):", "",
                      "| Quelle | " + " | ".join(MEASURES[m][3] for m in ("seite_kontakt", "seite_passage", "rechts_quote",
                                                                          "gleiche_seite")) + " |", "|---|---|---|---|---|"]
            for family in families:
                lines.append(row(family["name"], summary["seite_einzeln"][family["schluessel"]],
                                 ("seite_kontakt", "seite_passage", "rechts_quote", "gleiche_seite"),
                                 key=family["schluessel"]))
        lines += ["", "Kontrolle je Strom: Wer weicht aus? Seitliche Abweichung jeder Person zum Zeitpunkt des kleinsten "
                  "Abstands, bezogen auf ihre eigene beobachtete Laufrichtung, auf den kontaktfreien Passagen; "
                  "„weicht aus“ ab 5 cm.", "",
                  "| Quelle | " + " | ".join(MEASURES[measure][3] for measure in STREAM) + " |",
                  "|---|" + "---|" * len(STREAM)]
        for family in families:
            lines.append(row(family["name"], summary["masse"][family["schluessel"]], STREAM))
    if summary["vergleiche"]:
        compared = summary["vergleiche"]
        counted = len(compared) + sum(entry["masse"][m] is not None for entry in summary["gepaart"] for m, *_ in PAIRED)
        lines += ["", "## Modellvergleiche", "",
                  "Unterschied A − B auf denselben Personen und denselben Bootstrap-Ziehungen, in Klammern der "
                  "95-%-Bereich. Alle Paare standen vor dem test-Lauf fest, nach Kenntnis der val-Zahlen "
                  "(`docs/Modellvergleiche_Festlegung_2026-12-25.md`). Bezug ist je Maß das auf val beste Modell; auf test "
                  "bleiben die Paare gleich. Kleiner ist bei allen Maßen außer der Streuung besser, ein positiver Wert "
                  "spricht also für B.", "",
                  f"Die Bereiche sind nicht für Mehrfachvergleiche korrigiert. Mit dem Abschnitt zur Vorausschau sind es "
                  f"{counted}; auch ohne echten Unterschied schließt im Mittel etwa jeder zwanzigste die Null aus. Sie "
                  "beschreiben die Schwankung innerhalb der Aufnahmen bei festen Trainingsständen. Rechts stehen deshalb "
                  "die Werte je Aufnahme, in der Reihenfolge " + " / ".join(f"`{name}`" for name in data["recordings"]) + "."]
        for role, heading in ((MAIN, "Hauptvergleiche"), (EXTRA, "Ergänzende Vergleiche")):
            chosen = [entry for entry in compared if entry["rolle"] == role]
            if not chosen:
                continue
            lines += ["", f"### {heading}", "",
                      "| Vergleich A − B | Maß | Unterschied | je Aufnahme | Null im Bereich |", "|---|---|---|---|---|"]
            title = None
            for entry in chosen:
                if entry["titel"] != title:
                    title = entry["titel"]
                    lines.append(f"| **{title}** |  |  |  |  |")
                _, places, unit, label = COMPARISON_UNITS[entry["mass"]]
                single = " / ".join("–" if value is None else signed({"wert": value}, places) for value in entry["aufnahmen"])
                rule = entry["mass"] in RULE_TARGETS and any(key in RULE_FAMILIES for key in (entry["a"], entry["b"]))
                lines.append(f"| {entry['name']} | {label} [{unit}] | {signed(entry, places)}{' †' if rule else ''} | "
                             f"{single} | {'nein' if entry['ohne_null'] else '**ja**'} |")
        if has_rule:
            lines += ["", dagger]
        lines += ["", "Mit gegen ohne Vorausschau zählt ebenfalls zu den Hauptvergleichen und steht wegen der eigenen "
                  "Lesart im nächsten Abschnitt." if summary["gepaart"] else ""]
    if summary["vergleiche_fehlen"] and summary["vergleiche"]:
        lines += ["", f"**Noch ohne Werte:** {', '.join(summary['vergleiche_fehlen'])}."]
    if summary["gepaart"]:
        lines += ["", "## Gepaarte Unterschiede: mit gegen ohne Vorausschau", "",
                  "Derselbe Generator, dieselbe Zahl der Welten, dieselben Personen und Bootstrap-Ziehungen; "
                  "Unterschied = mit Vorausschau minus ohne. Vergleich und Lesart standen am 11.12. vor dem ersten Lauf "
                  "fest (`docs/Orakel_Vorabfestlegung_2026-12-11.md`). Die Festlegung vom 21.12. "
                  "(`docs/Ego_MoFlow_Festlegung_2026-12-21.md`) übernimmt sie, nennt bei der Wand aber einen Unterschied "
                  "statt eines Anteils; deshalb stehen beide Lesarten da.", "",
                  "| Vergleich | " + " | ".join(title for *_, title in PAIRED) + " |", "|---|" + "---|" * len(PAIRED)]
        for entry in summary["gepaart"]:
            lines.append(f"| {entry['name']} | " + " | ".join(
                marked(entry["a"], measure, signed(entry["masse"][measure], places))
                for measure, _, places, _ in PAIRED) + " |")
        lines += ["", dagger, ""]
        for entry in summary["gepaart"]:
            verdict, wall = entry["lesart"], summary["masse"][entry["a"]]["wand"]
            words = (f"- **{entry['name']}:** Energy Score {verdict['energy_score']} (Grenze ±{de(ES_EQUAL_CM, 0)} cm); "
                     f"ADE {verdict['ade']} (ab +{de(ADE_NOTABLE_CM, 0)} cm)")
            if "wand_11_12" in verdict:
                if summary.get("wandmarke"):
                    words += (f"; Wand mit {de(wall['wert'], 2)} % {verdict['wand']} nach der Marke vom 24.12. (über "
                              f"{de(WALL_MARK, 0)} %, bis 4,00 m)")
                old = summary["masse"][entry["a"]]["wand_425"] or wall
                words += (f"; mit dem früheren Bereich bis 4,25 m sind es {de(old['wert'], 2)} %, {verdict['wand_11_12']} "
                          f"nach der Lesart vom 11.12. (über {de(WALL_NOTABLE, 0)} %) und {verdict['wand_21_12']} nach "
                          f"der vom 21.12. (ab +{de(WALL_NOTABLE, 0)} Prozentpunkten, hier "
                          f"{signed(entry['wand_425'] or entry['masse']['wand'], 2)})")
            lines.append(words + ".")
    lines += ["", "## Vorgehen", "",
              f"- **Szenen:** {size['szenen']} {split}-Szenen aus {len(data['recordings'])} Aufnahmen, unverändert; "
              "die Szenen liegen 0,4 s auseinander und überlappen fast ganz. Gleiche Modelle, Checkpoints und "
              "Zufallszahlen wie in der Ausdünnung bei 0 % (Modell-Seed 42 + Szenenindex); Pfade und SHA-256 werden "
              "vor dem Rechnen geprüft.",
              f"- **Wer zählt:** die Kohorte von Messung A ({size['personen']} Personeneinträge: volle echte Zukunft, zwei "
              "gültige letzte Punkte), wie in allen Abschlussrechnungen. Kontakt zählt unter diesen Personen.",
              "- **K = 1 und K = 20:** Jede Zukunft ist einzeln gespeichert. K = 1 ist das Mittel über die Zukünfte; "
              "Teacher, Student und SPDiff ordnen ihre Zukünfte nicht nach Wahrscheinlichkeit, jede ist eine "
              "gleichberechtigte Ziehung. Social-GRU, Agenten-Policy und konstante Geschwindigkeit haben nur eine.",
              f"- **Bereich in Klammern:** 95 % aus {args.draws} Bootstrap-Ziehungen über Zeitblöcke von "
              f"{de(args.block_frames * 0.4, 0)} s ({size['bloecke']} Blöcke), je Aufnahme getrennt gezogen. Benachbarte "
              "Blöcke teilen Personen; der Bereich ist eher zu schmal.",
              "- **Mehrere Seeds:** Teacher D1 (42, 43) und Agenten-Policy (42–46) stehen als Mittel ihrer Seeds; die "
              "Spanne der Seeds steht unten. Student, SPDiff, Social-GRU" + (", Ego-MoFlow" if ego else "")
              + " und D2a haben je einen Seed.",
              *(["- **Ego-MoFlow:** Jede Person wählt in jedem Schritt einen von 20 Vorschlägen, dann gehen alle "
                 "gleichzeitig (Closed-Loop, 12 Schritte). Mit Vorausschau zählen unter den 15 zentralsten Vorschlägen "
                 "nur die, die über 2 s mindestens die Kontaktgrenze Abstand zu allen anderen halten; bei einer Welt gilt "
                 "der zentralste davon, bei 20 Welten wird zufällig unter ihnen gezogen. Hält keiner die Grenze ein, gilt "
                 "der mit dem größten Abstand. Ohne Vorausschau gilt bei einer Welt der zentralste Vorschlag (Medoid), "
                 "bei 20 Welten wird zufällig unter den 15 zentralsten gezogen. „Vor CAT-K“ ist der Student vor der "
                 "Feinabstimmung, „CAT-K B“ die Feinabstimmung ohne Formanker."] if ego else []),
              *(["- **Vergleichszeile D2a:** kein Endmodell (Entscheidung E2, `AUSWAHLREGEL_E2.md`); sie zeigt, was "
                 "die Vorab-Regel gewählt hätte. Aus test wird nichts nachgewählt."]
                if "d2a" in by_key else []),
              *([f"- **Unvollständige Familien:** {', '.join(summary['familien_unvollstaendig'])} (fehlende Seeds; "
                 "nicht in den Tabellen)."] if summary["familien_unvollstaendig"] else []), ""]

    lines += ["## Einzelne Seeds und Spanne", "", "Spanne: kleinster bis größter Seed.", ""]
    for title, measures in (("Genauigkeit", ACCURACY), *((("Bandbreite", BAND),) if data["energy_score"] else ()),
                            ("Verhalten", BEHAVIOUR)):
        lines += [f"### {title}", "", "| Modell | " + " | ".join(MEASURES[m][3] for m in measures) + " |",
                  "|---|" + "---|" * len(measures)]
        for family in families:
            if len(family["modelle"]) < 2:
                continue
            entries = summary["masse"][family["schluessel"]]
            for position, model in enumerate(family["modelle"]):
                lines.append(f"| {model} | " + " | ".join(
                    "–" if entries[m] is None else de(entries[m]["seeds"][position], digits[m]) for m in measures) + " |")
            lines.append(f"| Spanne {family['name']} | " + " | ".join(
                "–" if entries[m] is None else f"{de(entries[m]['spanne'][0], digits[m])}–{de(entries[m]['spanne'][1], digits[m])}"
                for m in measures) + " |")
        lines.append("")

    lines += ["## Aufnahmen getrennt", ""]
    for title, measures in (("Genauigkeit", ACCURACY), *((("Bandbreite", BAND),) if data["energy_score"] else ()),
                            ("Verhalten", BEHAVIOUR), *((("Seitenwahl", SIDE),) if data["seitenwahl"] else ())):
        lines += [f"### {title}", "", "| Aufnahme | Quelle | " + " | ".join(MEASURES[m][3] for m in measures) + " |",
                  "|---|---|" + "---|" * len(measures)]
        for recording, entries in summary["aufnahmen"].items():
            for family in families:
                if title in ("Genauigkeit", "Bandbreite") and family["schluessel"] == "echt":
                    continue
                key = family["schluessel"]
                lines.append(f"| {recording} | {family['name']} | " + " | ".join(
                    marked(key, m, cell(entries[key][m], digits[m])) for m in measures) + " |")
        lines.append("")
    lines += ["| Aufnahme | Szenen | Personeneinträge | davon streng | Gegenbegegnungen |", "|---|---|---|---|---|"]
    for recording, entry in size["aufnahmen"].items():
        lines.append(f"| {recording} | {entry['szenen']} | {entry['personen']} | {entry['streng']} | {entry['gegenbegegnungen']} |")

    lines += ["", "## Kontrollen", "", "### K = 1: Mittel über die Zukünfte gegen eine feste Zukunft", "",
              "Feste Zukunft k je Szene nach der Regel aus H6 (Zufall aus [20261116, Szenenindex]). Beide schätzen "
              "denselben Fehler einer gezogenen Zukunft; die feste Zukunft trägt das Würfelglück einer einzelnen Ziehung.",
              "", "| Modell | ADE, K = 1 [m] | ADE, feste Zukunft k [m] | FDE, K = 1 [m] | FDE, feste Zukunft k [m] |",
              "|---|---|---|---|---|"]
    for family in families:
        entries = summary["masse"][family["schluessel"]]
        if entries["ade_h6"] is not None:
            lines.append(row(family["name"], entries, ("ade_k1", "ade_h6", "fde_k1", "fde_h6")))
    if "tempo_echt_null" in size:
        lines += ["", "### Direkter Tempovergleich", "",
                  f"Personeneinträge, die sich in Wirklichkeit gar nicht bewegen und deshalb herausfallen: "
                  f"{size['tempo_echt_null']}. Quotienten über {de(DIRECT_TEMPO_CAP, 0)}, die gekappt werden: "
                  f"{size['tempo_gekappt']}. Bei 0 und 0 stehen beide Tempowerte auf denselben Personen, und die Kappung "
                  "bleibt ohne Wirkung."]
    lines += ["", "### Strenge Kohorte gegen frühere Auswertungen", "",
              f"Strenge Kohorte `target_mask` (volle Vergangenheit und Zukunft, {size['streng']} Personeneinträge), wie in "
              "der Auswertung beim Training. Die früheren Dateien liegen neben den Checkpoints; ihr Zufall kann anders "
              "gezogen sein, deterministische Modelle müssen gleich herauskommen."
              + (f" **{size['streng_ausserhalb_kohorte']} strenge Einträge liegen außerhalb der Kohorte und fehlen hier.**"
                 if size["streng_ausserhalb_kohorte"] else ""), "",
              "| Modell | Auswertung | " + " | ".join(MEASURES[m][3] for m in ACCURACY) + " |", "|---|---|" + "---|" * len(ACCURACY)]
    earlier = checks["frueher"]
    for model, entries in summary["streng"].items():
        lines.append(f"| {model} | Endtabelle, streng | " + " | ".join(cell(entries[m], digits[m], False) for m in ACCURACY) + " |")
        if model in earlier:
            item = earlier[model]
            values = (item["ADE_avg"], item["FDE_avg"]) + ((item["ADE_min"], item["FDE_min"]) if entries["ade_k20"] else (None, None))
            lines.append(f"| {model} | früher (`{Path(item['datei']).parent.name}`, {item.get('personen') or '?'} Personen) | "
                         + " | ".join("–" if value is None else de(value, 3) for value in values) + " |")
    thinning = checks["ausduennung"]
    if thinning is None:
        lines += ["", "### Abgleich mit der Ausdünnung bei 0 %", "",
                  "Entfällt auf test: Die Ausdünnung lief auf val. Die Gleichheit der Rechenwege ist dort geprüft."]
    else:
        folders = ", ".join(f"`{text}`" for text in thinning["ordner"].values()) or "–"
        lines += ["", "### Abgleich mit der Ausdünnung bei 0 %", "",
                  f"Die bis zu {thinning['szenen']} Szenen, die auch die Ausdünnung hat ({folders}), müssen dort bei "
                  "Stufe 0 dasselbe ergeben. Fehler in m (ADE, FDE als Mittel und Bestwert, ab v3 auch die Streuung "
                  "der Zukünfte für den Energy Score), Zählmaße als Anteil "
                  "(Kontakt, Wand, Ausgang der Paare; größte und mittlere Abweichung), Tempo je Zukunft. Gleich heißt: "
                  f"Fehler höchstens {de(MATCH_M * 1e6, 0)} µm (Rundung float32), Tempo höchstens 1e-4 und Zählmaße im "
                  f"Mittel höchstens {COUNT_MEAN_SAME_DEVICE:.0e} auf demselben Gerät bzw. {COUNT_MEAN_OTHER_DEVICE:.0e}, "
                  "wenn eine Seite auf der GPU lief (SPDiff); dort darf eine Kontaktschwelle selten kippen.", "",
                  "| Modell | Szenen | Personen | größte Abweichung Fehler [m] | Streuung geprüft | Zählmaße, größte "
                  "| Zählmaße, Mittel | Tempo | gleich |", "|---|---|---|---|---|---|---|---|---|"]
        for model, entry in thinning["modelle"].items():
            verdict = "–" if entry["gleich"] is None else "ja" if entry["gleich"] else "**nein**"
            lines.append(f"| {model} | {entry['szenen']} | {entry['personen']} | {entry['fehler_m']:.1e} | "
                         f"{'ja' if entry.get('streuung_geprueft') else '–'} | "
                         f"{entry['zaehlung']:.1e} | {entry['zaehlung_mittel']:.1e} | {entry['tempo']:.1e} | {verdict} |")

    lines += ["", "## Rechenzeit", ""]
    if time_summary is None:
        lines += ["Nicht gemessen: Die Zeitmessung ist seit dem 22.12.2026 gestrichen "
                  "(`docs/Endauswertung_Plan_2026-12-22.md`).", ""]
    else:
        conditions = time_summary["bedingungen"]
        lines += ["Eigener Durchgang auf dem sonst freien Rechner, ein Prozess, Modelle nacheinander. Gemessen wird nur "
                  "der Vorhersageaufruf ab fertiger Eingabe; bei den Modellen mit 20 Zukünften alle 20 zusammen. Je "
                  "Modell zuerst Aufwärmläufe an der mittelgroßen Szene (zählen nicht), dann je Szene der Median der "
                  "Wiederholungen. Exponent: Zeit wächst etwa wie (Personen)^Exponent.", "",
                  "| Gruppe | Rechner | Fäden | Aufwärmen | Wiederholungen | Szenen | Last vorher/nachher |",
                  "|---|---|---|---|---|---|---|"]
        for entry in conditions:
            lines.append(f"| {entry['gruppe']} | {entry['rechner']['cpu']}, {entry['rechner']['kerne']} Kerne, torch "
                         f"{entry['rechner']['torch']} | {entry['faeden']} | {entry['aufwaermen']} | {entry['wiederholungen']} | "
                         f"{entry['szenen']} | {de(entry['last_vorher'][0], 1)} / {de(entry['last_nachher'][0], 1)} |")
        lines += ["", "| Modell | Mittel [s] | Median [s] | kleinste–größte Szene [s] | Exponent | Spanne der Seeds (Mittel) [s] | Prozess/Wanduhr |",
                  "|---|---|---|---|---|---|---|"]
        for family in families:
            entry = time_summary["familien"].get(family["schluessel"])
            if entry is None:
                continue
            spread = ("–" if entry["spanne_seeds"] is None
                      else f"{seconds_text(entry['spanne_seeds'][0])}–{seconds_text(entry['spanne_seeds'][1])}")
            lines.append(f"| {family['name']} | {seconds_text(entry['mittel'])} | {seconds_text(entry['median'])} | "
                         f"{seconds_text(entry['kleinste'])}–{seconds_text(entry['groesste'])} | "
                         f"{'–' if entry['exponent'] is None else de(entry['exponent'], 2)} | {spread} | "
                         f"{de(entry['prozess_anteil'], 2)} |")
        lines += ["", "![Rechenzeit je Szene](zeit.png)", "",
                  "_Abbildung: Rechenzeit je Szene gegen die Zahl der Personen (beide Achsen logarithmisch), ein "
                  "Rechenfaden, nach dem Aufwärmen. Modelle mit 20 Zukünften: alle 20 zusammen; mehrere Seeds gemittelt._", ""]
    lines += ["## Herkunft", ""]
    for name, stamp_ in data["stamps"].items():
        lines.append(f"- Gruppe `{name}`: Lauf `{stamp_['stamp_id']}`, geprüft gegen `{stamp_['referenz']['datei']}` "
                     f"(`{stamp_['referenz']['stamp_id']}`).")
        for model, entry in stamp_["checkpoints"].items():
            lines.append(f"  - {model}: `{entry['pfad']}` (SHA-256 {entry['sha256'][:12]}…)")
        if stamp_.get("code_sha256"):
            lines.append("  - Code der Schrittwahl: SHA-256 wie in `docs/Ego_MoFlow_Festlegung_2026-12-21.md`")
        if stamp_.get("spdiff"):
            lines.append(f"  - SPDiff: {stamp_['spdiff']['num_samples']} Zukünfte, {stamp_['spdiff']['sampler']} mit "
                         f"{stamp_['spdiff']['sampling_steps']} Schritten")
    lines.append(f"- Daten: {split} SHA-256 {stamp['daten_sha256'][split][:12]}…, train "
                 f"{stamp['daten_sha256']['train'][:12]}…; Kontaktgrenze {stamp['kontakt_m']} m (aus train)")
    if stamp.get("endstand"):
        lines.append(f"- Endstand-Liste: `{stamp['endstand']['datei']}` (SHA-256 {stamp['endstand']['sha256'][:12]}…)")
    (folder / "ERGEBNIS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def side_matches_contact(summary: dict[str, Any]) -> float | None:
    """Größte Differenz zwischen Seitencode 0 und „Gegenbegegnungen mit Kontakt“ (muss 0 sein: derselbe Nenner)."""
    gaps = [abs(entries["seite_kontakt"]["wert"] - entries["paar_kontakt"]["wert"])
            for entries in summary["masse"].values()
            if entries.get("seite_kontakt") and entries.get("paar_kontakt")]
    if gaps and max(gaps) > 1e-9:
        raise SystemExit(f"Seitencode 0 weicht von „Gegenbegegnungen mit Kontakt“ ab ({max(gaps):.2e} Prozentpunkte)")
    return max(gaps) if gaps else None


def missing_models(folder: Path, data: dict[str, Any]) -> list[str]:
    """Modelle der Endstand-Liste, die im test-Lauf noch fehlen (laut ``erwartet`` in der Sperre)."""
    lock = folder / LOCK_FILE
    if not lock.exists():
        raise SystemExit(f"{lock} fehlt: Der test-Lauf ist nicht über endtabelle_run --split test entstanden")
    return sorted(set(json.loads(lock.read_text(encoding="utf-8"))["erwartet"]) - set(data["models"]))


def close_test(folder: Path, data: dict[str, Any]) -> None:
    """Vollständiger Bericht auf test: in ``TEST_GESPERRT.json`` als abgeschlossen eintragen (kein zweiter Lauf).

    Fehlt noch ein Modell der Endstand-Liste, wird nicht abgeschlossen, sonst ließe es sich nicht mehr rechnen."""
    import fcntl
    from datetime import datetime

    lock = folder / LOCK_FILE
    if not lock.exists():
        raise SystemExit(f"{lock} fehlt: Der test-Lauf ist nicht über endtabelle_run --split test entstanden")
    with open(lock, "r+", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        content = json.loads(handle.read())
        missing = [group for group in data["groups"] if group not in content["gruppen"]]
        wrong = [group for group, entry in content["gruppen"].items()
                 if data["stamps"].get(group, {}).get("stamp_id") != entry["stamp_id"]]
        if missing or wrong:
            raise SystemExit(f"{lock}: Gruppen passen nicht zur Sperre (fehlen {missing}, anderer Stempel {wrong})")
        absent = sorted(set(content["erwartet"]) - set(data["models"]))
        if absent:
            raise SystemExit(f"{lock}: bleibt offen, es fehlen noch {', '.join(absent)}")
        if not content.get("abgeschlossen"):
            content.update(abgeschlossen=True, abgeschlossen_am=datetime.now().isoformat(timespec="seconds"),
                           szenen=len(data["indices"]))
            handle.seek(0)
            handle.truncate()
            handle.write(json.dumps(content, indent=2, ensure_ascii=False))


def main(argv=None) -> None:
    from model_comparison.worldbuilder.metrics import BOOTSTRAP_DRAWS

    parser = argparse.ArgumentParser(description="Endtabelle: Tabellen, Kontrollen und Zeitbild.")
    parser.add_argument("--output-dir", default="outputs/abschluss_20261115/endtabelle")
    parser.add_argument("--referenz", default=REFERENCE,
                        help="Ordner der Ausdünnung für die Gruppen schnell und spdiff (D2a: REFERENCES)")
    parser.add_argument("--block-frames", type=int, default=20, help="Länge eines Zeitblocks in Bildern (0,4 s je Bild)")
    parser.add_argument("--draws", type=int, default=BOOTSTRAP_DRAWS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--kein-pdf", action="store_true", help="nur Markdown und JSON, keine LaTeX-Fassung")
    args = parser.parse_args(argv)
    folder = resolve(args.output_dir)
    data = load(folder)
    blocks = Blocks(data, args.block_frames, args.draws, args.seed)
    summary = summarize(data, blocks)
    references = {group: (resolve(args.referenz if source == REFERENCE else source), name)
                  for group, (source, name) in REFERENCES.items()}
    test = data["split"] == "test"
    checks = {"frueher": earlier_results(data["stamps"]),
              "ausduennung": None if test else compare_thinning(folder, data, references),
              "seite_kontakt_gleich": side_matches_contact(summary)}
    time_summary = None if test else timing(folder, summary["familien"])
    preliminary = []
    if len(data["indices"]) < data["planned"]:
        preliminary.append(f"{len(data['indices'])} von {data['planned']} Szenen fertig")
    if test and (absent := missing_models(folder, data)):
        preliminary.append(f"Modelle fehlen: {', '.join(absent)}; der test-Lauf bleibt offen")
    timed = [group for group in data["groups"] if group in TIMED_GROUPS]
    if time_summary and len(time_summary["bedingungen"]) < len(timed):  # ganz ohne Messung: seit dem 22.12. gestrichen
        preliminary.append("Zeitmessung unvollständig")
    if summary["familien_unvollstaendig"]:
        preliminary.append("Seeds fehlen: " + ", ".join(summary["familien_unvollstaendig"]))
    if time_summary:
        plot_timing(time_summary, summary["familien"], folder / "zeit")
    write_report(folder, data, summary, checks, time_summary, args, preliminary)
    (folder / "endtabelle.json").write_text(json.dumps({
        "vorlaeufig": preliminary or None, "split": data["split"], "szenen": data["indices"], "geplant": data["planned"],
        "aufnahmen": data["recordings"], "block_bilder": args.block_frames, "bootstrap_ziehungen": args.draws,
        "laeufe": {name: stamp["stamp_id"] for name, stamp in data["stamps"].items()},
        "masse_erklaerung": {measure: MEASURES[measure][3] for measure in MEASURES},
        **summary, "kontrollen": checks, "zeit": time_summary,
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    if test and not preliminary:
        close_test(folder, data)
    print(f"{folder / 'ERGEBNIS.md'}: {summary['umfang']['szenen']} Szenen, {blocks.count} Zeitblöcke"
          + (f" – VORLÄUFIG ({'; '.join(preliminary)})" if preliminary else ""))
    if not args.kein_pdf:
        from model_comparison.report_tex import build

        build(folder / "ERGEBNIS.md")


if __name__ == "__main__":
    main()
