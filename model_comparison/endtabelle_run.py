"""Endtabelle (Kapitel 4.2): alle Endmodelle auf den unveränderten val-Szenen, Maße je einzelner Zukunft.

    .venv/bin/python -m model_comparison.endtabelle_run --gruppe schnell --teil 0/3       # ebenso 1/3, 2/3
    .venv/bin/python -m model_comparison.endtabelle_run --gruppe vergleich                # D2a als Vergleichszeile
    .venv/bin/python -m model_comparison.endtabelle_run --gruppe spdiff --teil 0/4        # ebenso 1/4 … 3/4
    .venv/bin/python -m model_comparison.endtabelle_run --gruppe ego_voraus               # ebenso die übrigen ego_…
    .venv/bin/python -m model_comparison.endtabelle_run --gruppe schnell --zeit           # Zeitmessung, Rechner frei
    .venv/bin/python -m model_comparison.endtabelle_run --gruppe spdiff --zeit
    .venv/bin/python -m model_comparison.endtabelle_report

Es wird nichts trainiert; alle Gewichte bleiben, wie sie sind. Gerechnet wird auf val. Der einmalige Lauf auf test
(``--split test``) braucht zusätzlich ``--bestaetige-einmaligen-test`` und ``--endstand-manifest`` (siehe unten,
„Einmaliger test-Lauf“).

Vorhersagen
-----------
Genau wie die Ausdünnung bei Stufe 0 (``thinning_run.Runner``): dieselben Modelle, Checkpoints, Eingabewege und
Zufallszahlen (Modell-Seed 42 + Datensatzindex). Vor dem Rechnen werden Pfade und SHA-256 der Checkpoints, die
Kontaktgrenze und die Daten mit den Laufstempeln der Ausdünnung (``--referenz``) verglichen; jede Abweichung
bricht ab. Für die Szenen, die auch die Ausdünnung hat (jede dritte), muss deshalb dasselbe herauskommen; der
Bericht prüft das.

Maße (je Person der Kohorte von Messung A und je Zukunft gespeichert, also [K, n])
-------------------------------------------------------------------------------
ADE, FDE, Kontakt, hinter der Wand, Tempo relativ zum beobachteten, steht am Ende; dazu je Paar der Ausgang
(Kontakt, Passage abgeschlossen, offen) in jeder Zukunft. Alles läuft durch dieselben Funktionen wie in der
Ausdünnung (``moflow_objectives.behavior.measure_tracks``, ``moflow_objectives.losses.wall_crossing``). Weil
jede Zukunft einzeln gespeichert ist, kann der Bericht K = 1 (Mittel über die Zukünfte oder eine feste Zukunft k),
K = 20 (beste Zukunft je Person) und die strenge Kohorte ``target_mask`` ohne neue Rechnung bilden.

Wand und Bahnen (ab v4, 24.12.2026)
-----------------------------------
``<modell>|wand`` zählt nur bis |x| = 4,00 m (``WALL_LIMIT_M``), denn dort enden die Wände. Bis v3 reichte der Bereich
wie das in train gemessene Wandband bis 4,25 m; dieser Wert steht als ``<modell>|wand_425`` daneben und dient dem
Abgleich mit der Ausdünnung. ``<modell>|bahn`` (float32 [K,n,12,2]) sind die vorhergesagten Orte der Kohorte,
``r_anker`` [n,2] ihre letzten beobachteten; damit lassen sich Maße später ohne neuen Modelllauf nachzählen.

Streuung für den Energy Score (ab v3, 18.12.2026)
------------------------------------------------
Je Person die Streuung ihrer Zukünfte (``<modell>|streuung_m``, float32 [n]): der mittlere Abstand zweier
verschiedener Zukünfte k ≠ l, je Zeitpunkt gemessen und über die 12 Zeitpunkte gemittelt, genau wie
``thinning_run`` bei Stufe 0. Bei einer Zukunft NaN. Der Bericht bildet daraus den Energy Score
ES = ADE(K = 1) − ½ · Streuung (fairer Schätzer, β = 1); Festlegung in
``docs/Energy_Score_Festlegung_Endtabelle_2026-12-18.md``.

Seitenwahl je Gegenbegegnung (E-3)
----------------------------------
Für jede Gegenbegegnung (``p_art`` = entgegen) und jede Zukunft ein Code (``<modell>|seite``, int8 [K,P]):
0 Kontakt (genau ``ausgang == 0``), 1 ohne Kontakt keine Passage, 2 ohne Kontakt rechts vorbei, 3 ohne Kontakt
links vorbei. Die vier schließen sich aus und ergeben zusammen 100 %. Bezugsachse ist die symmetrische Paarachse
ê = (ĥ_A − ĥ_B)/‖ĥ_A − ĥ_B‖ aus den beobachteten Laufrichtungen, also die Sicht der gehenden Personen, nicht die
Kamera. Die Seite zählt zum Zeitpunkt des kleinsten Abstands (linear zwischen den Schritten, wie im
Weltbaukasten); „rechts vorbei“ heißt: B ist links von A, beide halten sich rechts. Vorbei heißt: Passage
abgeschlossen (``ausgang == 1``) und am Ende hat A das Gegenüber entlang ê hinter sich. Unter 1 mm seitlich gilt
die Seite als unbestimmt (Code 1). Paare anderer Art: 0 bei Kontakt, sonst -1. Dazu je Paar ``p_ttc`` (für eine
Kontrollzeile mit einem Fenster je Paar), ``p_strom`` (Laufrichtung von A und B entlang x, +1/-1) und je Modell
``abw_a``/``abw_b``: seitliche Abweichung von A und B nach rechts [m] zum Zeitpunkt des kleinsten Abstands, bezogen
auf die eigene beobachtete Laufrichtung (Kontrolle getrennt nach +x- und -x-Strom).

Ego-MoFlow (23.12.2026)
-----------------------
Zeilen und Regeln wie in ``docs/Ego_MoFlow_Festlegung_2026-12-21.md``; je Schrittwahl eine eigene Gruppe, weil jede
gegen ihren eigenen gespeicherten Lauf auf den 125 Szenen geprüft wird:

* ``ego_voraus`` (eine Welt) und ``ego_voraus_welten`` (20 Welten): CAT-K A mit Vorausschau, die Hauptzeile;
* ``ego_medoid`` (CAT-K A und B) und ``ego_medoid_alt`` (Student vor der Feinabstimmung): Medoid, eine Welt;
* ``ego_welten``: Ziehen unter den 15 zentralsten Vorschlägen, 20 Welten, für dieselben drei Modelle.

Die Vorhersagen kommen unverändert aus den eingefrorenen Runnern (``ego_moflow_orakel``, ``ego_moflow_orakel_welten``,
``ego_moflow_welten``). Vor dem Rechnen werden dazu die SHA-256 des Codes gegen die Festlegung und die Einstellungen der
Schrittwahl gegen den gespeicherten Lauf geprüft; beides steht im Stempel. Je Person und Schritt kommen die Angaben zur
Wahl mit in die Datei (``<modell>|o_<maß>``, Form [12,n]).

Einmaliger test-Lauf (E-4)
--------------------------
``--split test`` rechnet dieselbe Endtabelle auf test. Normierung, Wandbänder, Kontakt- und Passagegrenze bleiben
aus train. Vorher wird jeder Checkpoint gegen ``--endstand-manifest`` geprüft (JSON: je Modell ``pfad``,
``sha256``, ``eingefroren: true``; für SPDiff dazu ``spdiff`` mit den Einstellungen). Im Ausgabeordner entsteht
``TEST_GESPERRT.json`` mit Zeit, Git-Stand, allen Modellen der Endstand-Liste (``erwartet``), Stempel je Gruppe,
Checkpoints und Daten-SHA-256. Abgeschlossen ist der Lauf erst, wenn der Bericht alle erwarteten Modelle enthält; ein
früher erstellter Bericht ist vorläufig und lässt die Sperre offen (25.12.2026). Teilprozesse
desselben Stempels dürfen fortsetzen; ein anderer Stempel oder ein Lauf, den ``endtabelle_report`` als
abgeschlossen eingetragen hat, wird abgewiesen. Keine Zeitmessung auf test.

Zeitmessung (``--zeit``)
------------------------
Eigener Durchgang, nur auf einem sonst freien Rechner (``--max-last``): ein Prozess, ``--num-threads`` Rechenfäden
(Standard 1), Modelle nacheinander. Je Modell zuerst ``--aufwaermen`` Aufrufe an der mittelgroßen Szene (zählen
nicht), dann je Szene ``--wiederholungen`` Aufrufe (Standard 3, bei SPDiff 1). Gemessen wird nur der
Vorhersageaufruf ab fertiger Eingabe, bei den Modellen mit 20 Zukünften alle 20 zusammen; dazu die Prozesszeit,
damit sich ein voller Rechner verrät. Szenen: jede ``--zeit-stride``-te val-Szene.

Ergebnis: je Szene ``teile/<gruppe>/szene_<index>.npz``; vorhandene Dateien werden übersprungen, ein abgebrochener
Lauf lässt sich einfach neu starten. Zeitmessung: ``zeit_<gruppe>.json``.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import platform
import subprocess
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

import simple_social_step  # noqa: F401  richtet den Importpfad auf moflow_official ein
from simple_social_step import ROOT

# v2 (30.11.2026): Seitenwahl je Gegenbegegnung (E-3), Split im Stempel (E-4)
# v3 (18.12.2026): Streuung der Zukünfte je Person für den Energy Score
# v4 (24.12.2026): Wand bis |x| = 4,00 m statt 4,25 m, vorhergesagte Bahnen mit in der Datei
FORMAT = "endtabelle_run/v4"
WALL_LIMIT_M = 4.0  # Ende der Wände entlang x (Versuchsaufbau: Gang 8 m lang); das Wandband aus train reicht bis 4,25 m
TIME_FORMAT = "endtabelle_zeit/v1"
H6_SEED = 20261116  # wie explain_run.SEED: Auswahl der festen Zukunft k je Szene in H6
FUTURE_KEYS = ("ade_m", "fde_m", "kontakt", "tempo_rel", "endstillstand")  # aus measure_tracks, je Zukunft
SIDE_KEYS = ("seite", "abw_a", "abw_b")  # je Zukunft und Paar [K,P] (E-3)
SIDE_NAMES = ("Kontakt", "ohne Kontakt, keine Passage", "ohne Kontakt, rechts vorbei", "ohne Kontakt, links vorbei")
NO_SIDE = -1  # Seitencode für Paare, die keine Gegenbegegnung sind und ohne Kontakt bleiben
OPPOSING = 1  # Index von "entgegen" in moflow_objectives.behavior.KINDS
REFERENCE = "outputs/abschluss_20261115/ausduennung_10"
# Laufstempel, gegen den jede Gruppe vor dem Rechnen geprüft wird: Ordner und Name der Gruppe dort. D2a steht nicht
# in ausduennung_10, sondern in der E2-Ausdünnung (dieselben Szenen, Seeds und Grenzen, Stufe 0 dabei).
REFERENCES = {"schnell": (REFERENCE, "schnell"), "spdiff": (REFERENCE, "spdiff"),
              "vergleich": ("outputs/moflow_d3_bau/pruefmasse_e2", "e2"),
              # Ego-Agent (agent_flow, 04.12.2026): eigene Ausdünnung mit denselben Szenen, Seeds und Grenzen
              "ego_flow": ("outputs/agent_flow/ego_flow_20261203/ausduennung_10", "ego_flow")}
# Ego-MoFlow (Festlegung vom 21.12.2026): Gruppe -> Modelle, gespeicherter Lauf auf den 125 Szenen, eingefrorener Runner
EGO_GROUPS = {
    "ego_voraus": ("egomf_w6b_a_o2s_top15",),
    "ego_voraus_welten": ("egomf_w6b_a_o2z_top15",),
    "ego_medoid": ("egomf_w6b_a", "egomf_w6b_b"),
    "ego_medoid_alt": ("egomf_student",),
    "ego_welten": ("egomf_w6b_a_top15", "egomf_student_top15", "egomf_w6b_b_top15"),
}
_ORAKEL, _W6B = "outputs/ego_moflow/ego_moflow_orakel_20261211", "outputs/ego_moflow/ego_moflow_w6b_20261205"
REFERENCES.update({
    "ego_voraus": (f"{_ORAKEL}/volle_szene", "orakel"),
    "ego_voraus_welten": (f"{_ORAKEL}/welten", "welten"),
    "ego_medoid": (f"{_W6B}/vergleich_ausduennung", "ego_moflow_w6b"),
    "ego_medoid_alt": (f"{_W6B}/vergleich_ausduennung", "ego_moflow"),
    "ego_welten": (f"{_W6B}/bandbreite_katze", "katze_welten"),
})
EGO_RUNNERS = {"ego_voraus": ("model_comparison.ego_moflow_orakel", "OracleRunner"),
               "ego_voraus_welten": ("model_comparison.ego_moflow_orakel_welten", "SafeWorldsRunner"),
               "ego_welten": ("model_comparison.ego_moflow_welten", "WorldsRunner")}  # Medoid: Runner der Ausdünnung
EGO_CODE = {  # Anfang der SHA-256 aus Abschnitt 2 der Festlegung
    "model_comparison/ego_moflow_orakel.py": "d11e5c1558596fd3",
    "model_comparison/ego_moflow_orakel_welten.py": "6b832fe9a2cc7e2b",
    "model_comparison/ego_moflow_welten.py": "524a383bac667740",
    "ego_moflow/decide.py": "977fc494fc3b5aa3",
    "ego_moflow/finetune.py": "ed85ea4e107eebab",
}
EGO_RULE_KEYS = ("orakel", "orakel_regel", "orakel_welten", "welten", "regel")  # Schrittwahl im Stempel dieser Runner
STAMP_KEYS = ("kontakt_m", "passage_m", "daten_sha256", "model_seed")  # müssen zur Ausdünnung passen
LOCK_FILE = "TEST_GESPERRT.json"


def h6_future(index: int, samples: int = 20) -> int:
    """Feste Zukunft k einer Szene nach der Regel aus H6 (``explain_run.choose``: erste Zahl aus [SEED, Index])."""
    return int(np.random.default_rng([H6_SEED, int(index)]).integers(samples))


def verify_reference(stamp: dict[str, Any], reference: dict[str, Any], split: str = "val") -> None:
    """Bricht ab, wenn Checkpoints (Pfad, SHA-256), Kontaktgrenze, Daten oder SPDiff-Einstellungen vom Laufstempel
    der Ausdünnung abweichen. ``stamp`` ist der eigene Stempel, ``reference`` der Stempel derselben Gruppe dort.
    Auf test werden nur die train-Daten verglichen (die Ausdünnung lief auf val)."""
    problems = []
    for name, entry in stamp["checkpoints"].items():
        known = reference["checkpoints"].get(name)
        if known is None:
            problems.append(f"{name}: nicht im Referenzstempel")
        elif known["pfad"] != entry["pfad"] or known["sha256"] != entry["sha256"]:
            problems.append(f"{name}: Checkpoint weicht ab ({entry['pfad']}, {entry['sha256'][:12]}… statt "
                            f"{known['pfad']}, {known['sha256'][:12]}…)")
    for key in STAMP_KEYS:
        if key in ("kontakt_m", "passage_m"):
            same = math.isclose(float(stamp[key]), float(reference[key]), rel_tol=1e-12, abs_tol=0.0)
        elif key == "daten_sha256" and split == "test":
            same = stamp[key].get("train") == reference[key].get("train")
        else:
            same = stamp[key] == reference[key]
        if not same:
            problems.append(f"{key}: {stamp[key]!r} statt {reference[key]!r}")
    if (stamp.get("spdiff") or None) != (reference.get("spdiff") or None):
        problems.append(f"SPDiff-Einstellungen: {stamp.get('spdiff')!r} statt {reference.get('spdiff')!r}")
    for key, value in (stamp.get("schrittwahl") or {}).items():  # Ego-MoFlow: Regel, Menge, Vorausschau, Welten
        known = reference.get(key)
        if isinstance(value, dict):  # je Modell; der gespeicherte Lauf kann mehr Modelle haben
            known = {name: (known or {}).get(name) for name in value}
        if value != known:
            problems.append(f"Schrittwahl, {key}: {value!r} statt {known!r}")
    if problems:
        raise SystemExit("Nicht dieselben Endmodelle wie in der Ausdünnung:\n  " + "\n  ".join(problems))


def runner_class(group: str) -> type:
    """Runner der Gruppe. Bei Ego-MoFlow werden vorher die Namen der Schrittwahl in die Tabellen des
    Ausdünnungslaufs eingetragen (nur zur Laufzeit, wie in den eingefrorenen Dateien selbst)."""
    from model_comparison import thinning_run

    found = thinning_run.Runner
    if group in EGO_RUNNERS:
        module_name, class_name = EGO_RUNNERS[group]
        module = importlib.import_module(module_name)
        module.register()
        found = getattr(module, class_name)
    if group in EGO_GROUPS:
        thinning_run.GROUPS[group] = EGO_GROUPS[group]
    return found


def verify_ego_code() -> dict[str, str]:
    """SHA-256 der eingefrorenen Dateien von Ego-MoFlow; bricht ab, wenn eine von der Festlegung abweicht."""
    found = {name: file_sha256(ROOT / name) for name in EGO_CODE}
    wrong = [name for name, value in found.items() if not value.startswith(EGO_CODE[name])]
    if wrong:
        raise SystemExit("Nicht der eingefrorene Code von Ego-MoFlow (docs/Ego_MoFlow_Festlegung_2026-12-21.md): "
                         + ", ".join(wrong))
    return found


def verify_manifest(stamp: dict[str, Any], manifest: dict[str, Any]) -> None:
    """Vor test: jedes Modell des Laufs muss in der Endstand-Liste stehen, eingefroren sein und denselben Pfad und
    dieselbe SHA-256 haben; bei SPDiff auch dieselben Einstellungen."""
    problems = []
    listed = manifest.get("checkpoints", {})
    for name, entry in stamp["checkpoints"].items():
        known = listed.get(name)
        if known is None:
            problems.append(f"{name}: nicht in der Endstand-Liste")
        elif known.get("eingefroren") is not True:
            problems.append(f"{name}: in der Endstand-Liste nicht als eingefroren markiert")
        elif known.get("pfad") != entry["pfad"] or known.get("sha256") != entry["sha256"]:
            problems.append(f"{name}: Checkpoint weicht von der Endstand-Liste ab")
    if stamp.get("spdiff") and manifest.get("spdiff") != stamp["spdiff"]:
        problems.append(f"SPDiff-Einstellungen: {stamp['spdiff']!r} statt {manifest.get('spdiff')!r}")
    if problems:
        raise SystemExit("Nicht der eingefrorene Endstand:\n  " + "\n  ".join(problems))


def precheck_test(args, output: Path) -> None:
    """Vor dem Laden von test: Sperre nicht abgeschlossen, alle Checkpoints der Gruppe eingefroren (Pfad, SHA-256).
    So wird test gar nicht erst gelesen, wenn der Endstand nicht stimmt; SPDiff-Einstellungen prüft danach
    ``verify_manifest`` im vollen Stempel."""
    from model_comparison.run import checkpoint_path
    from model_comparison.thinning_run import CHECKPOINTS, GROUPS

    runner_class(args.gruppe)  # trägt die Namen von Ego-MoFlow ein, sonst fehlten sie hier unbemerkt
    unknown = [name for name in GROUPS[args.gruppe] if name not in CHECKPOINTS and name not in ("echt", "cvm")]
    if unknown:
        raise SystemExit(f"Ohne Checkpoint: {unknown}")
    lock = output / LOCK_FILE
    if lock.exists() and json.loads(lock.read_text(encoding="utf-8")).get("abgeschlossen"):
        raise SystemExit(f"{lock}: Der test-Lauf ist abgeschlossen; test wird nicht noch einmal gerechnet")
    paths = {name: checkpoint_path(CHECKPOINTS[name]) for name in GROUPS[args.gruppe] if name in CHECKPOINTS}
    stamp = {"checkpoints": {name: {"pfad": shown(path), "sha256": file_sha256(path)} for name, path in paths.items()}}
    verify_manifest(stamp, json.loads(resolve(args.endstand_manifest).read_text(encoding="utf-8")))


def git_state() -> dict[str, Any]:
    """Commit und ob es nicht committete Änderungen gibt (None, wenn kein Git da ist, z. B. auf dem Cluster)."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
        status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "aenderungen": None}
    return {"commit": commit.stdout.strip(), "aenderungen": bool(status.stdout.strip())}


def claim_test(folder: Path, group: str, stamp_id: str, stamp: dict[str, Any], expected: list[str]) -> None:
    """Einmal-Sperre für test: beim ersten Start anlegen, Teilprozesse desselben Stempels fortsetzen lassen, alles
    andere abweisen. ``expected`` sind alle Modelle der Endstand-Liste; erst wenn der Bericht sie alle enthält, darf
    er den Lauf abschließen (``endtabelle_report.close_test``)."""
    import fcntl

    lock = folder / LOCK_FILE
    lock.parent.mkdir(parents=True, exist_ok=True)
    with open(lock, "a+", encoding="utf-8") as handle:  # Teilprozesse starten oft gleichzeitig
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.seek(0)
        text = handle.read()
        content = json.loads(text) if text.strip() else {
            "angelegt": datetime.now().isoformat(timespec="seconds"), "git": git_state(),
            "erwartet": sorted(expected), "gruppen": {}, "abgeschlossen": False}
        if content.get("abgeschlossen"):
            raise SystemExit(f"{lock}: Der test-Lauf ist abgeschlossen; test wird nicht noch einmal gerechnet")
        if content.get("erwartet") != sorted(expected):
            raise SystemExit(f"{lock}: Der test-Lauf begann mit einer anderen Endstand-Liste")
        known = content["gruppen"].get(group)
        if known is not None and known["stamp_id"] != stamp_id:
            raise SystemExit(f"{lock}: Gruppe {group} lief auf test schon mit Stempel {known['stamp_id']}; "
                             "andere Checkpoints oder Einstellungen sind gesperrt")
        if known is None:
            content["gruppen"][group] = {"stamp_id": stamp_id, "beginn": datetime.now().isoformat(timespec="seconds"),
                                         "checkpoints": stamp["checkpoints"], "daten_sha256": stamp["daten_sha256"],
                                         "spdiff": stamp.get("spdiff")}
            handle.seek(0)
            handle.truncate()
            handle.write(json.dumps(content, indent=2, ensure_ascii=False))


def future_spread(future: np.ndarray) -> np.ndarray:
    """Streuung je Person [n] aus Zukünften [K,n,T,2] (ohne Anker): Mittel von ‖X_k,t − X_l,t‖ über alle Paare
    k ≠ l und die T Zeitpunkte, wie ``thinning_run`` bei Stufe 0. Bei einer Zukunft NaN."""
    samples, persons = future.shape[:2]
    if samples < 2:
        return np.full(persons, np.nan, dtype=np.float32)
    spread = np.linalg.norm(future[:, None] - future[None], axis=-1).mean(-1)  # [K,K,n], Diagonale 0
    return (spread.sum((0, 1)) / (samples * (samples - 1))).astype(np.float32)


def shorten(boxes: torch.Tensor, limit: float) -> torch.Tensor:
    """Wandbereich ``[B,6]`` entlang x auf |x| <= ``limit`` gekürzt; die Wandlinien in y bleiben. NaN bleibt NaN."""
    result = boxes.clone()
    result[:, 0], result[:, 1] = result[:, 0].clamp(min=-limit), result[:, 1].clamp(max=limit)
    return result


def side_codes(tracks: np.ndarray, forward: np.ndarray, pairs: np.ndarray, kinds: np.ndarray,
               outcome: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Seitencode je Zukunft und Paar [K,P] und seitliche Abweichung von A und B nach rechts [m] (E-3).

    ``tracks`` [K,n,T+1,2] beginnen am Anker, ``forward`` [n,2] sind die beobachteten Laufrichtungen (Einheit),
    ``pairs`` [P,2] lokale Indizes, ``kinds`` [P] die Art der Begegnung, ``outcome`` [K,P] der Ausgang aus
    ``measure_tracks`` (0 Kontakt, 1 abgeschlossen, 2 offen). Codes siehe Modulbeschreibung."""
    from model_comparison.worldbuilder.metrics import SIDE_EPS_M, closest_approach, interpolate

    samples, points = tracks.shape[0], tracks.shape[2]
    codes = np.where(outcome == 0, 0, NO_SIDE).astype(np.int8)
    right_a = np.full(outcome.shape, np.nan, dtype=np.float32)
    right_b = np.full(outcome.shape, np.nan, dtype=np.float32)
    opposing = np.flatnonzero(np.asarray(kinds) == OPPOSING)
    if not len(opposing):
        return codes, right_a, right_b
    first, second = pairs[opposing, 0], pairs[opposing, 1]
    head_a, head_b = forward[first].astype(np.float64), forward[second].astype(np.float64)
    axis = head_a - head_b
    axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)  # bei entgegen > 135° ist die Norm über 1,84

    def flat(values: np.ndarray) -> np.ndarray:  # [Q,2] -> [K*Q,2], Zeile k*Q + q wie bei den Bahnen
        return np.broadcast_to(values, (samples, *values.shape)).reshape(-1, 2)

    def cross(heading: np.ndarray, vector: np.ndarray) -> np.ndarray:  # > 0: Vektor zeigt nach links
        return heading[:, 0] * vector[:, 1] - heading[:, 1] * vector[:, 0]

    track_a = tracks[:, first].astype(np.float64).reshape(-1, points, 2)
    track_b = tracks[:, second].astype(np.float64).reshape(-1, points, 2)
    _, position = closest_approach(track_a, track_b)
    at_a, at_b = interpolate(track_a, position), interpolate(track_b, position)
    offset = cross(flat(axis), at_b - at_a)  # > 0: B links von A, beide halten sich rechts
    ahead = ((track_a[:, -1] - track_b[:, -1]) * flat(axis)).sum(-1) > 0
    shape = (samples, len(opposing))
    offset, ahead, state = offset.reshape(shape), ahead.reshape(shape), outcome[:, opposing]
    passed = (state == 1) & ahead & (np.abs(offset) >= SIDE_EPS_M)
    codes[:, opposing] = np.where(state == 0, 0, np.where(passed, np.where(offset > 0, 2, 3), 1))
    right_a[:, opposing] = -cross(flat(head_a), at_a - track_a[:, 0]).reshape(shape)
    right_b[:, opposing] = -cross(flat(head_b), at_b - track_b[:, 0]).reshape(shape)
    return codes, right_a, right_b


class Table:
    """Rechnet die Endtabelle mit dem Runner der Ausdünnung (nur Stufe 0, also die unveränderte Szene)."""

    def __init__(self, args, stride: int):
        self.args = args
        code = verify_ego_code() if args.gruppe in EGO_GROUPS else None
        Runner = runner_class(args.gruppe)
        runner_args = SimpleNamespace(gruppe=args.gruppe, modelle=args.modelle, stride=stride, stufen=[0.0],
                                      ziehungen=[1], max_szenen=args.max_szenen, nur_stempel=args.nur_stempel,
                                      device=args.device, split=args.split)
        self.runner = runner = Runner(runner_args)
        self.names = runner.names
        self.stamp = {
            "format": FORMAT, "gruppe": args.gruppe, "modelle": self.names, "stride": stride, "split": args.split,
            "model_seed": runner.stamp["model_seed"], "kontakt_m": runner.contact_m, "passage_m": runner.pass_margin_m,
            "szenen": runner.layout.fingerprint(), "indizes": runner.indices, "h6_seed": H6_SEED,
            "checkpoints": runner.stamp["checkpoints"], "daten_sha256": runner.stamp["daten_sha256"],
            "spdiff": runner.stamp["spdiff"], "wand_m": WALL_LIMIT_M,
        }
        if args.device != "cpu":
            self.stamp["geraet"] = args.device
        if code is not None:  # nur Ego-MoFlow; die Stempel der übrigen Gruppen bleiben, wie sie sind
            self.stamp["code_sha256"] = code
            self.stamp["schrittwahl"] = {key: runner.stamp[key] for key in EGO_RULE_KEYS if key in runner.stamp}
        folder, group = REFERENCES[args.gruppe]
        reference_file = resolve(args.referenz or folder) / f"lauf_{group}.json"
        reference = json.loads(reference_file.read_text(encoding="utf-8"))
        verify_reference(self.stamp, reference, args.split)
        self.stamp["referenz"] = {"datei": shown(reference_file), "stamp_id": reference["stamp_id"]}
        if args.split == "test":
            manifest_file = resolve(args.endstand_manifest)
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            verify_manifest(self.stamp, manifest)
            self.expected = sorted(manifest["checkpoints"])
            self.stamp["endstand"] = {"datei": shown(manifest_file), "sha256": file_sha256(manifest_file)}
        self.stamp_id = hashlib.sha256(json.dumps(self.stamp, sort_keys=True).encode()).hexdigest()[:16]

    # Messen ----------------------------------------------------------------------------------------

    def measure(self, tracks: np.ndarray, number: int, recording: str) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Kennzahlen je Zukunft [K,n], Seitenwahl je Paar [K,P] und Ausgang je Paar [K,P] für Bahnen
        [K,n,T+1,2] der ganzen Kohorte.

        Wie ``thinning_run.Runner.measure`` bei Stufe 0, nur ohne das Mitteln über die Zukünfte."""
        from agent_based_pedestrians.scenes import wall_boxes
        from moflow_objectives.losses import wall_crossing

        runner = self.runner
        layout, settings = runner.layout, runner.settings
        span = slice(int(layout.offsets[number]), int(layout.offsets[number + 1]))
        person = {key: layout.person[key][span] for key in ("vorwaerts", "links", "tempo_beobachtet_mps")}
        values, outcome = runner.behavior.measure_tracks(
            tracks, layout.truth[number], person["vorwaerts"], person["links"], person["tempo_beobachtet_mps"],
            layout.pairs[number], layout.eps, runner.contact_m, runner.pass_margin_m, settings.dt)
        samples, persons = tracks.shape[:2]
        boxes = wall_boxes([recording], runner.bands)
        result = {key: values[key].astype(np.float32) for key in FUTURE_KEYS}
        for key, box in (("wand", shorten(boxes, WALL_LIMIT_M)), ("wand_425", boxes)):
            wall = np.full((samples, persons), np.nan)
            if bool(torch.isfinite(box).all()):
                relative = torch.as_tensor(tracks[None, :, :, 1:] - tracks[None, :, :, :1], dtype=torch.float32)
                anchor = torch.as_tensor(tracks[0, :, 0], dtype=torch.float32)[None]
                wall = wall_crossing(relative, anchor, torch.ones(1, persons, dtype=torch.bool), box)[0].numpy()
            result[key] = wall.astype(np.float32)
        kinds = layout.pair["art"][layout.pair["szene"] == number]
        side, right_a, right_b = side_codes(tracks, person["vorwaerts"], layout.pairs[number], kinds, outcome)
        if not np.array_equal(side == 0, outcome == 0):
            raise RuntimeError(f"Szene {number}: Seitencode 0 und Ausgang Kontakt stimmen nicht überein")
        result.update(seite=side, abw_a=right_a, abw_b=right_b)
        return result, outcome.astype(np.int8)

    def scene(self, number: int) -> dict[str, np.ndarray]:
        runner = self.runner
        layout = runner.layout
        index = int(layout.scenes[number]["index"])
        item = runner.wrapped[index]
        ids = item["agent_ids"].numpy()
        if not bool(item["context_mask"].all()):
            raise ValueError(f"Szene {index}: Datensatzzeilen ohne Kontext")
        rows = layout.rows[number]
        recording = str(item["recording_name"])
        strict = item["target_mask"].numpy().astype(bool)
        meta = {"stamp": self.stamp_id, "index": index, "aufnahme": recording,
                "start_frame": int(layout.scenes[number]["start_frame"]), "personen": int(len(ids)),
                "kohorte": int(len(rows)), "modelle": self.names, "zukunft_h6": h6_future(index),
                "leer": len(rows) == 0,
                # strenge Personen (target_mask) außerhalb der Kohorte fehlen in der Kontrollzeile; sollte 0 sein
                "streng_ausserhalb": int(strict.sum() - strict[rows].sum())}
        if meta["leer"]:
            return {"meta": np.array(json.dumps(meta))}
        pairs = layout.pairs[number]
        in_scene = layout.pair["szene"] == number
        heading = layout.person["vorwaerts"][int(layout.offsets[number]):int(layout.offsets[number + 1])]
        output: dict[str, np.ndarray] = {
            "r_person": ids[rows], "r_zeile": rows.astype(np.int64), "r_streng": strict[rows],
            "r_anker": layout.anchors[number].astype(np.float32),
            "p_a": ids[rows[pairs[:, 0]]] if len(pairs) else np.zeros(0, dtype=ids.dtype),
            "p_b": ids[rows[pairs[:, 1]]] if len(pairs) else np.zeros(0, dtype=ids.dtype),
            "p_art": layout.pair["art"][in_scene].astype(np.int8),
            "p_ttc": layout.pair["ttc_s"][in_scene].astype(np.float32),
            # Laufrichtung entlang x am Anker: +1 (+x-Strom), -1 (-x-Strom), 0 ohne Richtung
            "p_strom": (np.sign(np.nan_to_num(heading[pairs, 0])).astype(np.int8) if len(pairs)
                        else np.zeros((0, 2), dtype=np.int8)),
        }
        seed = runner.stamp["model_seed"] + index
        batches = runner.batches(index, ids) if any(name != "echt" for name in self.names) else None
        anchor = layout.anchors[number]
        memory: dict[str, Any] = {}
        for name in self.names:
            began = time.perf_counter()
            if name == "echt":
                future = layout.truth[number][None]
            else:
                future = runner.predict(name, batches, seed, None, memory)[:, rows]
            output[f"{name}|sekunden"] = np.array(time.perf_counter() - began)
            start = np.broadcast_to(anchor[None, :, None], (future.shape[0], len(rows), 1, 2))
            values, outcome = self.measure(np.concatenate([start, future], axis=2), number, recording)
            for key, value in values.items():
                output[f"{name}|{key}"] = value
            output[f"{name}|ausgang"] = outcome
            output[f"{name}|streuung_m"] = future_spread(future)
            output[f"{name}|bahn"] = future.astype(np.float32)
            for key, value in getattr(runner, "logs", {}).get(name, {}).items():  # Angaben zur Schrittwahl [12,A]
                output[f"{name}|o_{key}"] = value[:, rows].astype(np.float32)
        output["meta"] = np.array(json.dumps(meta))
        return output

    # Zeitmessung -----------------------------------------------------------------------------------

    def timing(self) -> dict[str, Any]:
        args, runner = self.args, self.runner
        repeats = args.wiederholungen or (1 if args.gruppe == "spdiff" else 3)
        indices = list(runner.indices)
        sizes = {index: int(runner.wrapped[index]["agent_ids"].shape[0]) for index in indices}
        order = sorted(indices, key=lambda index: (abs(sizes[index] - float(np.median(list(sizes.values())))), index))
        warm = order[0]
        prepared = {index: runner.batches(index, runner.wrapped[index]["agent_ids"].numpy()) for index in indices}
        load_before = os.getloadavg()
        models: dict[str, Any] = {}
        for name in self.names:
            if name == "echt":
                continue
            for _ in range(args.aufwaermen):
                runner.predict(name, prepared[warm], runner.stamp["model_seed"] + warm, None, {})
            scenes = []
            for index in indices:
                seed = runner.stamp["model_seed"] + index
                wall, cpu = [], []
                for _ in range(repeats):
                    began, began_cpu = time.perf_counter(), time.process_time()
                    runner.predict(name, prepared[index], seed, None, {})
                    wall.append(time.perf_counter() - began)
                    cpu.append(time.process_time() - began_cpu)
                scenes.append({"index": index, "personen": sizes[index], "sekunden": wall, "prozess_sekunden": cpu})
            models[name] = {"szenen": scenes, "aufwaerm_szene": warm, "wiederholungen": repeats}
            median = np.median([np.median(entry["sekunden"]) for entry in scenes])
            print(f"[zeit {args.gruppe}] {name}: Median je Szene {median:.3f} s", flush=True)
        return {
            "format": TIME_FORMAT, "gruppe": args.gruppe, "stempel": self.stamp_id, "indizes": indices,
            "checkpoints": self.stamp["checkpoints"], "faeden": torch.get_num_threads(),
            "interop_faeden": torch.get_num_interop_threads(), "aufwaermen": args.aufwaermen,
            "wiederholungen": repeats, "geraet": args.device, "last_vorher": list(load_before),
            "last_nachher": list(os.getloadavg()), "rechner": machine(), "modelle": models,
        }


def machine() -> dict[str, Any]:
    brand = platform.processor()
    if platform.system() == "Darwin":
        found = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
        brand = found.stdout.strip() or brand
    return {"cpu": brand, "kerne": os.cpu_count(), "system": platform.platform(), "python": platform.python_version(),
            "torch": torch.__version__, "numpy": np.__version__}


def resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def shown(path: Path) -> str:
    """Pfad relativ zum Projekt, wenn er darin liegt."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Endtabelle auf val: Vorhersagen und Maße je Szene und Zukunft.")
    parser.add_argument("--gruppe", choices=tuple(REFERENCES), required=True)
    parser.add_argument("--modelle", nargs="+", help="nur diese Modelle der Gruppe (Probelauf)")
    parser.add_argument("--output-dir", help="Standard: outputs/abschluss_20261115/endtabelle (val), …/endtabelle_test")
    parser.add_argument("--referenz", help="Ordner mit den Laufstempeln der Ausdünnung (Standard je Gruppe: REFERENCES)")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--bestaetige-einmaligen-test", action="store_true",
                        help="nur mit --split test: der einmalige Lauf auf test ist vom Verfasser freigegeben")
    parser.add_argument("--endstand-manifest", help="nur mit --split test: JSON der eingefrorenen Checkpoints")
    parser.add_argument("--stride", type=int, default=1, help="jede wievielte val-Szene (1 = alle 373)")
    parser.add_argument("--teil", default="0/1", help="i/n: dieser Prozess rechnet jede n-te Szene ab der i-ten")
    parser.add_argument("--max-szenen", type=int, help="nur die ersten Szenen (Probelauf)")
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--device", default="cpu", help="cpu, cuda oder mps; anderes als cpu nur für die Gruppe spdiff")
    parser.add_argument("--nur-stempel", action="store_true", help="nur lauf_<gruppe>.json schreiben und beenden")
    parser.add_argument("--zeit", action="store_true", help="Zeitmessung statt Hauptlauf (Rechner sonst frei)")
    parser.add_argument("--zeit-stride", type=int, default=15, help="Zeitmessung an jeder wievielten val-Szene")
    parser.add_argument("--aufwaermen", type=int, default=2, help="Aufrufe vor der Messung, zählen nicht")
    parser.add_argument("--wiederholungen", type=int, help="Messungen je Szene (Standard 3, SPDiff 1)")
    parser.add_argument("--max-last", type=float, default=3.0,
                        help="Zeitmessung nur, wenn die Last der letzten Minute darunter liegt")
    parser.add_argument("--trotz-last", action="store_true", help="Zeitmessung auch auf vollem Rechner (nur Probe)")
    args = parser.parse_args(argv)
    if args.device != "cpu" and args.gruppe != "spdiff":
        parser.error("--device gilt nur für die Gruppe spdiff")
    if args.zeit and (args.device != "cpu" or args.nur_stempel):
        parser.error("Die Zeitmessung läuft auf der CPU und schreibt keinen Stempel allein")
    if args.split == "test":
        if not (args.bestaetige_einmaligen_test and args.endstand_manifest):
            parser.error("--split test braucht --bestaetige-einmaligen-test und --endstand-manifest")
        if args.zeit or args.modelle or args.max_szenen or args.stride != 1:
            parser.error("Auf test nur der volle Lauf: keine Zeitmessung, keine Modell- oder Szenenauswahl, stride 1")
    elif args.bestaetige_einmaligen_test or args.endstand_manifest:
        parser.error("--bestaetige-einmaligen-test und --endstand-manifest gelten nur mit --split test")
    if args.output_dir is None:
        args.output_dir = "outputs/abschluss_20261115/endtabelle" + ("_test" if args.split == "test" else "")
    part, parts = (int(value) for value in args.teil.split("/"))
    if not 0 <= part < parts:
        parser.error("--teil i/n mit 0 <= i < n")
    args.part, args.parts = part, parts
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.zeit:
        torch.set_num_interop_threads(args.num_threads)
    torch.set_num_threads(args.num_threads)
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    output = resolve(args.output_dir)
    began = time.time()
    if args.zeit:
        load = os.getloadavg()[0]
        if load > args.max_last and not args.trotz_last:
            raise SystemExit(f"Rechner nicht frei (Last {load:.1f} > {args.max_last}); Zeitmessung später starten")
        table = Table(args, args.zeit_stride)
        result = table.timing()
        target = output / f"zeit_{args.gruppe}.json"
        if args.trotz_last or args.max_szenen or args.modelle:
            target = output / f"zeit_{args.gruppe}_probe.json"  # Probe überschreibt nie die echte Messung
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"{target}: {len(result['indizes'])} Szenen, {(time.time() - began) / 60:.1f} min, "
              f"Last vorher {result['last_vorher'][0]:.1f}, nachher {result['last_nachher'][0]:.1f}", flush=True)
        return
    folder = output / "teile" / args.gruppe
    if args.split == "test":
        precheck_test(args, output)
    table = Table(args, args.stride)
    if args.split == "test":
        claim_test(output, args.gruppe, table.stamp_id, table.stamp, table.expected)
    folder.mkdir(parents=True, exist_ok=True)
    stamp_file = output / f"lauf_{args.gruppe}.json"
    if stamp_file.exists():
        if json.loads(stamp_file.read_text(encoding="utf-8"))["stamp_id"] != table.stamp_id:
            raise SystemExit(f"{stamp_file} gehört zu einem Lauf mit anderen Einstellungen; anderen Ausgabeordner wählen")
    else:
        stamp_file.write_text(json.dumps({"stamp_id": table.stamp_id, **table.stamp}, indent=2, ensure_ascii=False),
                              encoding="utf-8")
    if args.nur_stempel:
        print(f"{stamp_file}: Stempel {table.stamp_id} ({len(table.runner.indices)} Szenen)", flush=True)
        return
    runner = table.runner
    numbers = [number for number in range(len(runner.indices)) if number % args.parts == args.part]
    print(f"[{args.gruppe} {args.teil}] {len(numbers)} von {len(runner.indices)} Szenen, Modelle {table.names}, "
          f"Kontaktgrenze {runner.contact_m:.4f} m, Checkpoints wie {table.stamp['referenz']['datei']}, "
          f"geladen in {time.time() - began:.0f} s", flush=True)
    done = 0
    for number in numbers:
        index = runner.indices[number]
        target = folder / f"szene_{index:04d}.npz"
        if target.exists():
            continue
        start = time.time()
        result = table.scene(number)
        temporary = target.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **result)
        temporary.replace(target)
        done += 1
        print(f"[{args.gruppe} {args.teil}] Szene {index} ({number + 1}/{len(runner.indices)}) in "
              f"{time.time() - start:.1f} s; seit Start {(time.time() - began) / 60:.1f} min", flush=True)
    print(f"[{args.gruppe} {args.teil}] fertig: {done} Szenen neu gerechnet, {(time.time() - began) / 60:.1f} min",
          flush=True)


if __name__ == "__main__":
    main()
