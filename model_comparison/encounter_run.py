"""Doppelspalt-Test als Batch-Auswertung: viele Wiederholungen je Szene, Modell und Ensemble.

    .venv/bin/python -m model_comparison.encounter_run --phase grundfall \
      --moflow-student-checkpoint 'test_outputs/bi2009_ar_hier_v2_12g_m8/imle_bi2009/*/models/checkpoint_best.pt' \
      --moflow-teacher-checkpoint 'test_outputs/bi2009_ar_hier_v2_12g_m8/cor_fm_bi2009/*/models/checkpoint_best.pt' \
      --spdiff-checkpoint outputs/spdiff_baseline/full_seed42_server_20261027/checkpoint_best.pt \
      --gru-checkpoint downloads/simple_social_step/full_pairgate_seed42/checkpoint_best.pt \
      --repetitions 100 --seed 42 --device cpu --num-threads 4 \
      --output-dir outputs/model_comparison/doppelspalt_grundfall

Phase 1 (``grundfall``): A und B laufen mit dem Median-Tempo genau aufeinander zu (b = 0, t* = 2 s,
Korridormitte); dazu dieselbe Szene nur mit A (Nullmessung ``solo``) und A vor einer stehenden Person
am Treffpunkt (``stehend``). Ensembles: M (nur der Modell-Seed ändert sich), E (Eingangsrauschen in
gemessener Stärke, Modell-Seed fest) und E mit 1 cm und 3 cm. Konstante Geschwindigkeit rechnet immer mit.

Schirme stehen fest im Raum, quer zur Sollrichtung von A; ``--screen-distances`` verschiebt sie (in m
vor dem Sollanker, auch beim Neuauswerten mit ``--render-bundle``). Die Intensitätskarte zeigt alle
Abstände zugleich.

Szenen, Modellanbindung und Größen je Zukunft kommen aus dem Weltbaukasten
(``model_comparison/worldbuilder``), Kennzahlen über Wiederholungen aus ``encounter_metrics``, Bilder
aus ``encounter_render``. ``--moflow-checkpoint`` mit ``--moflow-kind`` geht wie in ``run.py``.
``--render-bundle <ordner>/zukuenfte.npz`` wertet gespeicherte Vorhersagen neu aus, ohne Modelle zu
laden. Auftrag und Begriffe: ``model_comparison/DOPPELSPALT_TEST.md``, Abschnitt 8.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from model_comparison.encounter_metrics import (
    BOOTSTRAP_DRAWS,
    COORDINATION_CLASSES,
    EPS_FLOOR_M,
    EPS_NULL_FACTOR,
    OUTCOME_NAMES,
    PAIRING_MIN_HITS,
    SAME_FUTURE_M,
    future_table,
    pairing_check,
    screen_summary,
    summarize_block,
)
from model_comparison.encounter_reference import git_state
from model_comparison.encounter_render import (
    BIN_M,
    BLOCK_REPETITIONS,
    INTENSITY_ENSEMBLES,
    MAP_START_M,
    render_all,
)
from model_comparison.worldbuilder.metrics import (
    FIXED_THRESHOLDS_M,
    SIDE_EPS_M,
    default_screen_distance,
    repetition_spread,
)
from model_comparison.worldbuilder.reference import WINDOW_M
from model_comparison.worldbuilder.scene import (
    PRESETS,
    Scene,
    WorldContext,
    past_track,
    scene_from_dict,
    scene_to_dict,
    scene_warnings,
)
from simple_social_step.common import file_sha256, now_iso, project_path, write_json

PHASES = ("grundfall",)
T_STAR_S = 2.0  # von Hand gesetzt (Auftrag): Zeit bis zur Begegnung ohne Ausweichen
OFFSET_M = 0.0  # von Hand gesetzt (Auftrag Phase 1): genau frontal
SENSITIVITY_SIGMAS_M = (0.01, 0.03)  # von Hand gesetzt (Auftrag): Empfindlichkeit für die Stärke des Rauschens
SCREEN_FACTORS = (1.0, 1.5, 2.0)  # von Hand gesetzt: Standardschirme bei 1-, 1,5- und 2-mal v · t* vor A
#                                   (Treffpunkt bis Startpunkt von B)
BUNDLE = "zukuenfte.npz"
FUTURE_COLUMNS = (
    "schirm_m", "ende_seitlich_m", "winkel_a_grad", "seite", "vorbei", "ausgang", "d_min_m", "d_min_alle_m",
    "t_c_s", "abweichung_a_m", "abweichung_b_m", "ausweichgrenze_m", "koordination", "winkel_b_grad",
    "ende_seitlich_b_m", "weg_b_m", "tempo_a", "tempo_b",
)
SCENARIO_LABELS = {"solo": "allein", "frontal": "mit Gegenüber", "stehend": "mit stehender Person"}
LIMITS = [
    "Eine einzige Begegnung (b = 0, t* = 2 s, Median-Tempo, Korridormitte), mit Gegenüber und mit stehender "
    "Person. Wie die Anteile von Versatz, Zeit bis zur Begegnung, Tempo und Ort abhängen, misst erst die "
    "Durchmusterung (Phase 3).",
    "Die Modelle kennen Hindernisse nur als Personen; Wände und Kästen sehen sie nicht. Die stehende Person ist "
    "das einfachste Hindernis, und die Modelle dürfen sie in der Vorhersage bewegen (Spalte „Weg B“).",
    "Die Vorhersage endet am Horizont. Einen Schirm erreichen nur die Zukünfte, die bis dahin weit genug kommen "
    "(Spalte „erreicht“); das Ende des Korridors liegt weiter weg.",
    "Zukunft k mit und ohne Gegenüber entsteht aus demselben Rauschen und Seed, ist aber nicht unbedingt "
    "dieselbe Zukunft (siehe Paarung). Die Differenz der Intensitäten braucht diese Paarung nicht.",
    "MoFlows K Zukünfte eines Aufrufs entstehen gemeinsam; die statistische Einheit ist die Wiederholung. "
    "Sampleindex 0 ist je Wiederholung eine Ja/Nein-Zählung; ein Index bezeichnet zwischen Modellen nicht "
    "dieselbe Zukunft.",
    "Die drei E-Ensembles verwenden je Wiederholung dieselben Zufallszahlen (nur mit σ skaliert), und `solo`, "
    "`frontal` und `stehend` sehen dieselbe Störung von A. Unterschiede zwischen ihnen sind gepaart, keine "
    "unabhängigen Stichproben.",
    "Abstände sind Mitte-zu-Mitte-Abstände von Kopfpositionen, keine Körperkontakte.",
    "Ob links und rechts im Datensatz der echten Welt entsprechen, hängt von der Händigkeit des "
    "Koordinatensystems ab; für den Vergleich der Modelle mit denselben Daten ist das egal.",
    "Die echten Begegnungen haben ihre eigenen Tempos und Zeiten bis zur Begegnung (siehe Vergleichszeile); "
    "nur der Versatz b ist auf ± 5 cm an die Szene angepasst.",
]
DEVIATIONS = [
    "Aufruf: zusätzlich `--moflow-student-checkpoint` und `--moflow-teacher-checkpoint` (wie im "
    "Weltbaukasten), damit beide MoFlow-Varianten in einem Lauf rechnen; `--moflow-checkpoint` mit "
    "`--moflow-kind` geht wie in `run.py`.",
    "Schirm: Spalte `schirm_m` ist die seitliche Position, an der A die Linie quer zu seiner Sollrichtung "
    "v · t* vor dem Sollanker kreuzt. Die Schirme stehen fest im Raum (Sollanker ohne Rauschen); der "
    "Weltbaukasten misst vom tatsächlichen, verrauschten Anker. Die seitliche Lage zum Begegnungszeitpunkt "
    "steht in `abweichung_a_m` und `abweichung_b_m`, die am Horizontende in `ende_seitlich_m` und "
    "`ende_seitlich_b_m`.",
    "Laufrichtung h und „geradeaus“ kommen aus der Sollgeschwindigkeit der Szene (ohne Rauschen gleich der "
    "mittleren Past-Geschwindigkeit, weil die beobachteten Punkte exakt auf einer Geraden liegen); mit "
    "Rauschen beginnt die Gerade am gestörten Anker.",
    "Die Ausweichgrenze für B kommt aus der Nullmessung von A; die Szene ist punktsymmetrisch, eine eigene "
    "Nullmessung für B wird nicht gerechnet.",
    "Tempoänderung relativ: Tempo in den Schritten um t_c geteilt durch das Anfangstempo, minus 1 (wie Phase 2).",
    "Seite: Liegen A und B beim kleinsten Abstand seitlich weniger als 1 mm auseinander (von Hand gesetzt, "
    "`SIDE_EPS_M`), gibt es keine Seite; sonst entscheidet bei genauem Treffen Rechenrauschen. Index 0 zählt "
    "nur Wiederholungen, in denen Zukunft 0 eine Seite hat.",
    "Szene `stehend` (laut Auftrag erst Phase 4) schon in Phase 1, als Vergleich zum Gegenüber und zu A allein.",
    "Zusätzlich zum Auftrag: mehrere Schirme (Spalten `schirm_<abstand>m`, verschiebbar mit "
    "`--screen-distances`), Intensitätskarte über alle Abstände, Intensitätsdifferenz (mit Gegenüber minus "
    "allein), Paarungsprüfung und gepaarte Verschiebung.",
    "Tests 6 bis 8 des Auftrags (Spiegelung, SPDiff-Unabhängigkeit, vertauschte IDs) gehören zur "
    "Durchmusterung; Test 6 ist als reine Geometrieprüfung schon dabei, 7 und 8 folgen mit Phase 3.",
    "`model_comparison/README.md` ist nicht geändert, weil eine andere Sitzung die Datei gerade bearbeitet; "
    "die Beschreibung steht in `DOPPELSPALT_TEST.md` und im Weltbaukasten-README.",
]


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


@dataclass(frozen=True)
class Ensemble:
    """Woher die Verteilung kommt: neuer Modell-Seed je Wiederholung (M) oder Eingangsrauschen bei festem Seed (E)."""

    key: str
    short: str
    sigma_m: float
    fixed_model_seed: bool
    origin: str

    def to_dict(self) -> dict[str, Any]:
        return {"key": self.key, "kurz": self.short, "sigma_m": self.sigma_m,
                "modell_seed_fest": self.fixed_model_seed, "herkunft": self.origin}


def make_ensembles(sigma_data: float) -> list[Ensemble]:
    ensembles = [
        Ensemble("M", "M: nur Seed", 0.0, False, "Modell-Seed seed + r, kein Eingangsrauschen"),
        Ensemble("E", f"E: σ {100 * sigma_data:.1f} cm", float(sigma_data), True,
                 "gemessen: Reststreuung gerader Spuren im Trainingssplit (track_noise_sigma)"),
    ]
    for sigma in SENSITIVITY_SIGMAS_M:
        ensembles.append(Ensemble(f"E_{100 * sigma:g}cm", f"E: σ {100 * sigma:g} cm", sigma, True,
                                  "von Hand (Auftrag): Empfindlichkeit"))
    return ensembles


@dataclass(frozen=True)
class Scenario:
    """Eine Szene und welche Personen die Modelle sehen (``visible`` None: alle)."""

    name: str
    scene: Scene
    visible: list[int] | None
    null: str | None
    description: str


def phase_scenarios(phase: str, context: WorldContext) -> list[Scenario]:
    """Szenarien einer Phase; Nullmessungen zuerst, weil ihre Streuung die Ausweichgrenze setzt."""
    if phase not in PHASES:
        raise ValueError(f"Unbekannte Phase {phase!r}; umgesetzt: {', '.join(PHASES)}")
    x_c, y_c = context.center
    values = {"v": context.speed_median, "t_star": T_STAR_S, "b": OFFSET_M, "x_c": x_c, "y_c": y_c}
    frontal = PRESETS["frontal"].make(context, values)
    standing = PRESETS["stehend"].make(context, values)
    return [
        Scenario("solo", frontal, [frontal.target], None, "Nullmessung: dieselbe Szene, die Modelle sehen nur A"),
        Scenario("frontal", frontal, None, "solo", "A und B laufen genau aufeinander zu"),
        Scenario("stehend", standing, None, "solo", "A läuft auf eine stehende Person am Treffpunkt zu"),
    ]


def check_inside_training_area(scene: Scene, normalization: dict[str, Any], past_frames: int, dt: float) -> None:
    """Alle beobachteten Punkte müssen im Min-Max-Bereich liegen, mit dem die Positionen normiert werden."""
    low = np.asarray(normalization["position_min"], dtype=np.float64)
    high = np.asarray(normalization["position_max"], dtype=np.float64)
    for person in scene.persons:
        track = past_track(person, past_frames, dt)
        if ((track < low) | (track > high)).any():
            raise ValueError(
                f"Szene {scene.name!r}, Person {person.label}: beobachtete Punkte liegen außerhalb des Bereichs der "
                f"Trainingsdaten (x {low[0]:.2f} bis {high[0]:.2f} m, y {low[1]:.2f} bis {high[1]:.2f} m); "
                "die Min-Max-Normierung der Modelle hat solche Eingaben nie gesehen")


def block_name(scenario: str, ensemble: str, model: str) -> str:
    return f"{scenario}__{ensemble}__{model}"


def compute(suite: Any, phase: str, repetitions: int, seed: int,
            log: Callable[[str], None] = _log) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Alle Vorhersagen der Phase ([R,K,A,H,2] und Anker [R,A,2], float32) und die Metadaten zum Auswerten."""
    context = suite.context
    horizon = context.future_frames * context.dt
    scenarios = phase_scenarios(phase, context)
    for scenario in scenarios:
        check_inside_training_area(scenario.scene, suite.normalization, context.past_frames, context.dt)
    ensembles = make_ensembles(context.track_noise_sigma)
    keys = list(suite.models)
    threshold = float(context.nn_p1)
    thresholds = sorted({float(context.nn_p1), float(context.nn_p5), *FIXED_THRESHOLDS_M})
    reference = getattr(suite, "reference", None)
    arrays: dict[str, np.ndarray] = {}
    seconds: dict[str, float] = {}
    scenes: dict[str, dict[str, Any]] = {}
    for scenario in scenarios:
        scene = scenario.scene
        partner = scene.partner is not None and (scenario.visible is None or scene.partner in scenario.visible)
        scenes[scenario.name] = {
            "szene": scene_to_dict(scene), "sichtbar": scenario.visible, "nullmessung": scenario.null,
            "gegenueber": partner, "schirm_m": default_screen_distance(scene, horizon),
            "kurz": SCENARIO_LABELS.get(scenario.name, scenario.name), "beschreibung": scenario.description,
            "hinweise": scene_warnings(scene, context),
            "echt": reference.compare(scene, threshold, horizon) if partner and reference is not None else None,
        }
        for ensemble in ensembles:
            groups = [(keys, repetitions)]
            if ensemble.sigma_m == 0:
                # Ohne Eingangsrauschen liefern deterministische Modelle in jeder Wiederholung dasselbe.
                groups = [([key for key in keys if not suite.models[key].deterministic], repetitions),
                          ([key for key in keys if suite.models[key].deterministic], 1)]
            began = time.perf_counter()
            for group, count in groups:
                if not group:
                    continue
                futures, anchors, used = suite.run(scene, group, seed=seed, repetitions=count,
                                                   noise_sigma=ensemble.sigma_m, keep=scenario.visible,
                                                   fixed_model_seed=ensemble.fixed_model_seed)
                for key in group:
                    name = block_name(scenario.name, ensemble.key, key)
                    arrays[f"{name}__futures"] = np.asarray(futures[key], dtype=np.float32)
                    arrays[f"{name}__anchors"] = np.asarray(anchors, dtype=np.float32)
                    seconds[name] = round(float(used[key]), 3)
            log(f"{scenario.name}, Ensemble {ensemble.key}: {time.perf_counter() - began:.0f} s")
    x_c, y_c = context.center
    frontal = next(scenario.scene for scenario in scenarios if scenario.visible is None)
    origins = {f"{value:.3f}": "von Hand" for value in FIXED_THRESHOLDS_M}
    origins.update({f"{context.nn_p5:.3f}": "5-%-Quantil Nachbarabstand",
                    f"{context.nn_p1:.3f}": "1-%-Quantil Nachbarabstand"})
    parameters = {
        "v_mps": (context.speed_median, "gemessen: Median der Schritt-Tempos gehender Personen, Trainingssplit"),
        "t_star_s": (T_STAR_S, "von Hand (Auftrag)"),
        "b_m": (OFFSET_M, "von Hand (Auftrag Phase 1)"),
        "x_c_m": (x_c, "Korridormitte aus der Datensatzgeometrie"),
        "y_c_m": (y_c, "Korridormitte aus der Datensatzgeometrie"),
        "abstand_am_anker_m": (frontal.persons[1].x - frontal.persons[0].x, "2 · v · t*"),
        "schirm_m": (scenes["frontal"]["schirm_m"], "v · t*: dort träfen sich A und B ohne Ausweichen"),
        "schirme_m": (default_screens(scenes["frontal"]["schirm_m"]),
                      f"{', '.join(f'{factor:g}' for factor in SCREEN_FACTORS)} × v · t*, von Hand (SCREEN_FACTORS)"),
        "PAIRING_MIN_HITS": (PAIRING_MIN_HITS, "von Hand: gepaart ab diesem Anteil Treffer (Zufall 1/K)"),
        "SAME_FUTURE_M": (SAME_FUTURE_M, "von Hand: darunter gelten die K Zukünfte einer Wiederholung als gleich"),
        "MAP_START_M": (MAP_START_M, "von Hand: Intensitätskarte ab diesem Abstand vor dem Sollanker"),
        "sigma_E_m": (context.track_noise_sigma, "gemessen: Reststreuung gerader Spuren, Trainingssplit"),
        "SENSITIVITY_SIGMAS_M": (list(SENSITIVITY_SIGMAS_M), "von Hand (Auftrag)"),
        "nn_p1_m": (context.nn_p1, "gemessen: 1-%-Quantil Nachbarabstand, Trainingssplit (Hauptschwelle)"),
        "nn_p5_m": (context.nn_p5, "gemessen: 5-%-Quantil Nachbarabstand, Trainingssplit"),
        "FIXED_THRESHOLDS_M": (list(FIXED_THRESHOLDS_M), "von Hand (wie saliency DEFAULT_THRESHOLDS_M)"),
        "SIDE_EPS_M": (SIDE_EPS_M, "von Hand (Weltbaukasten): darunter keine Seite, nur Rechenrauschen"),
        "EPS_FLOOR_M": (EPS_FLOOR_M, "von Hand (Auftrag)"),
        "EPS_NULL_FACTOR": (EPS_NULL_FACTOR, "von Hand (Auftrag)"),
        "BOOTSTRAP_DRAWS": (BOOTSTRAP_DRAWS, "von Hand (Auftrag)"),
        "WINDOW_M": (WINDOW_M, "von Hand (Weltbaukasten): Fenster für b bei echten Begegnungen"),
        "BIN_M": (BIN_M, "von Hand: Klassenbreite des Trefferbilds"),
        "BLOCK_REPETITIONS": (BLOCK_REPETITIONS, "von Hand (Auftrag): Zählung bei Index 0 je 100 Wiederholungen"),
        "wiederholungen": (repetitions, "Aufruf"),
        "horizont_s": (horizon, "aus den Daten"),
    }
    meta = {
        "phase": phase, "erstellt": now_iso(), "seed": seed, "wiederholungen": repetitions,
        "dt": context.dt, "past": context.past_frames, "future": context.future_frames, "horizont_s": horizon,
        "kontext": context.to_dict(), "normierung": suite.normalization, "szenen": scenes,
        "schirme_m": parameters["schirme_m"][0],
        "modelle": suite.describe(), "ensembles": [ensemble.to_dict() for ensemble in ensembles],
        "schwelle_m": threshold, "schwellen_m": thresholds, "schwellen_herkunft": origins,
        "parameter": {name: {"wert": value, "herkunft": origin} for name, (value, origin) in parameters.items()},
        "spdiff": {"samples": getattr(suite, "num_samples", None), "sampler": getattr(suite, "spdiff_sampler", None),
                   "schritte": getattr(suite, "spdiff_steps", None)},
        "rechenzeit_s": seconds,
    }
    return arrays, meta


def default_screens(main_screen: float) -> list[float]:
    """Standardschirme als Vielfache des Hauptschirms v · t*."""
    return [round(factor * main_screen, 3) for factor in SCREEN_FACTORS]


def set_screens(meta: dict[str, Any], distances: list[float] | None) -> None:
    """Schirme aus dem Aufruf eintragen; ohne Aufruf bleiben die gespeicherten (ältere Bündel: Standard)."""
    if distances:
        values, origin = [round(float(value), 3) for value in distances], "Aufruf (--screen-distances)"
    elif meta.get("schirme_m"):
        return
    else:
        values = default_screens(meta["parameter"]["schirm_m"]["wert"])
        origin = f"{', '.join(f'{factor:g}' for factor in SCREEN_FACTORS)} × v · t*, von Hand (SCREEN_FACTORS)"
    meta["schirme_m"] = values
    meta["parameter"]["schirme_m"] = {"wert": values, "herkunft": origin}


def save_bundle(path: Path, arrays: dict[str, np.ndarray], meta: dict[str, Any]) -> None:
    np.savez_compressed(path, **arrays)
    write_json(path.with_name("zukuenfte_meta.json"), meta)


def load_bundle(path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    with np.load(path, allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    return arrays, json.loads(path.with_name("zukuenfte_meta.json").read_text(encoding="utf-8"))


def evaluated_scene(item: dict[str, Any]) -> Scene:
    """Die Szene, wie die Modelle sie gesehen haben: nur sichtbare Personen, Schirm fest eingetragen."""
    scene = scene_from_dict(item["szene"])
    visible = list(range(len(scene.persons))) if item["sichtbar"] is None else sorted(item["sichtbar"])
    partner = visible.index(scene.partner) if scene.partner in visible else None
    return Scene(tuple(scene.persons[index] for index in visible), visible.index(scene.target), partner,
                 item["schirm_m"], scene.name)


Block = dict[str, Any]


def evaluate_blocks(arrays: dict[str, np.ndarray], meta: dict[str, Any]) -> dict[tuple[str, str, str], Block]:
    """Größen je Zukunft und Zusammenfassung je Block (Szenario, Ensemble, Modell).

    Nullmessungen zuerst: Die Streuung von A allein setzt im zugehörigen Szenario die Ausweichgrenze,
    getrennt je Modell und Ensemble. Gegen die Nullmessung kommen die Paarungsprüfung und, nur wenn
    gepaart, die Verschiebung an jedem Schirm (Kreuzung mit minus ohne Gegenüber, je Zukunft).
    """
    blocks: dict[tuple[str, str, str], Block] = {}
    screens = meta.get("schirme_m") or []
    order = sorted(meta["szenen"], key=lambda name: meta["szenen"][name]["nullmessung"] is not None)
    for scenario in order:
        item = meta["szenen"][scenario]
        scene = evaluated_scene(item)
        data_side = ((item.get("echt") or {}).get("seite") or {}).get("rechts", {}).get("anteil")
        for ensemble in meta["ensembles"]:
            for model in meta["modelle"]:
                name = block_name(scenario, ensemble["key"], model["key"])
                if f"{name}__futures" not in arrays:
                    continue
                futures, anchors = arrays[f"{name}__futures"], arrays[f"{name}__anchors"]
                null = blocks.get((item["nullmessung"], ensemble["key"], model["key"]))
                table = future_table(futures, anchors, scene, meta["dt"], item["schirm_m"], meta["schwelle_m"],
                                     None if null is None else null["table"]["abweichung_verlauf"], screens)
                repetitions, samples = futures.shape[:2]
                summary = summarize_block(table, repetitions, samples, meta["schwellen_m"],
                                          data_side if item["gegenueber"] else None, seed=meta["seed"],
                                          screens=screens)
                summary["streuung"] = repetition_spread(futures[:, :, scene.target, -1].astype(np.float64))
                summary["rechenzeit_s"] = meta["rechenzeit_s"].get(name)
                if null is not None:
                    # Zukunft k mit Gegenüber gegen Zukunft k allein: nur sinnvoll, wenn sie zusammengehören.
                    pairing = pairing_check(futures, null["futures"], scene.target, null["scene"].target)
                    summary["paarung"] = pairing
                    summary["verschiebung"] = (
                        screen_summary(table["schirme_m"] - null["table"]["schirme_m"], screens)
                        if pairing is not None and pairing["gepaart"] else None)
                blocks[(scenario, ensemble["key"], model["key"])] = {
                    "futures": futures, "anchors": anchors, "scene": scene, "table": table, "summary": summary}
    return blocks


def _cell(name: str, value: Any) -> str:
    if name == "ausgang":
        return OUTCOME_NAMES[int(value)]
    if name == "koordination":
        return COORDINATION_CLASSES[int(value)]
    if name in ("seite", "vorbei"):
        return str(int(value))
    return "" if not np.isfinite(value) else f"{value:.4f}"


def screen_column(distance: float) -> str:
    return f"schirm_{distance:.2f}m"


def write_futures_csv(path: Path, blocks: dict[tuple[str, str, str], Block], screens: list[float]) -> None:
    """Eine Zeile je Modell, Szenario, Ensemble, Wiederholung und Sampleindex; je Schirm eine Spalte."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["modell", "szenario", "ensemble", "wiederholung", "index", *FUTURE_COLUMNS,
                         *(screen_column(distance) for distance in screens)])
        for (scenario, ensemble, model), block in blocks.items():
            table = block["table"]
            columns = [[_cell(name, value) for value in table[name]] if name in table else [""] * len(table["index"])
                       for name in FUTURE_COLUMNS]
            columns += [[_cell("", value) for value in table["schirme_m"][:, column]] for column in range(len(screens))]
            for row, (repetition, index) in enumerate(zip(table["wiederholung"], table["index"])):
                writer.writerow([model, scenario, ensemble, int(repetition), int(index),
                                 *(column[row] for column in columns)])


def summary_rows(blocks: dict[tuple[str, str, str], Block]) -> list[dict[str, Any]]:
    """Die wichtigsten Zahlen je Block als flache Zeilen für ``summary.csv``."""
    rows = []
    for (scenario, ensemble, model), block in blocks.items():
        summary = block["summary"]
        screen = summary["schirm"]
        row: dict[str, Any] = {
            "szenario": scenario, "ensemble": ensemble, "modell": model,
            "wiederholungen": summary["wiederholungen"], "zukuenfte_je_wiederholung": summary["zukuenfte_je_wiederholung"],
            "schirm_erreicht": screen["erreicht"], "schirm_median_m": screen.get("median"),
            "schirm_q10_m": screen.get("q10"), "schirm_q90_m": screen.get("q90"),
            "ende_seitlich_median_m": (summary["ende_seitlich"] or {}).get("median"),
        }
        for entry in summary["schirme"]:
            stem = screen_column(entry["abstand_m"])
            row.update({f"{stem}_erreicht": entry["erreicht"], f"{stem}_median": entry.get("median"),
                        f"{stem}_q10": entry.get("q10"), f"{stem}_q90": entry.get("q90")})
        if summary.get("paarung"):
            pairing = summary["paarung"]
            row.update(paarung_versatz_m=pairing["versatz_m"], paarung_treffer=pairing["treffer"],
                       paarung_zufall=pairing["zufall"], paarung_gleich_m=pairing["gleich_m"],
                       paarung_andere_m=pairing["andere_m"], paarung_gepaart=int(pairing["gepaart"]),
                       paarung_grund=pairing["grund"])
        for entry in summary.get("verschiebung") or []:
            stem = screen_column(entry["abstand_m"])
            row.update({f"verschiebung_{stem}_median": entry.get("median"),
                        f"verschiebung_{stem}_q10": entry.get("q10"), f"verschiebung_{stem}_q90": entry.get("q90")})
        if "seite" in summary:
            right = summary["seite"]["rechts"]
            low, high = right["intervall"] or (None, None)
            row.update(rechts_anteil=right["anteil"], rechts_unten=low, rechts_oben=high,
                       ohne_seite_anteil=summary["seite"]["ohne"]["anteil"])
            row.update({f"ausgang_{name}": entry["anteil"] for name, entry in summary["ausgang"].items()})
            row.update({f"kollision_{key}": entry["anteil"] for key, entry in summary["kollision"].items()})
            row.update({f"koordination_{label.replace(' ', '_')}": entry["anteil"]
                        for label, entry in summary["koordination"].items()})
            zero = summary["index0"] or {}
            low, high = zero.get("wilson95") or (None, None)
            row.update(streuungsindex=summary["streuungsindex"], index0_rechts=zero.get("rechts"),
                       index0_von=zero.get("von"), index0_ohne_seite=zero.get("ohne_seite"),
                       index0_wilson_unten=low, index0_wilson_oben=high,
                       index0_p_gegen_50=zero.get("p_gegen_50"), index0_p_gegen_daten=zero.get("p_gegen_daten"),
                       je_index_p=(summary["je_index"] or {}).get("p"))
            for name in ("kleinster_abstand", "begegnung_s", "ausweichgrenze_m", "tempo_a", "tempo_b",
                         "winkel_a_grad", "winkel_b_grad", "ende_seitlich_b", "weg_b"):
                row[f"{name}_median"] = (summary[name] or {}).get("median")
        row.update(streuung_zwischen_wiederholungen_m=summary["streuung"]["zwischen_wiederholungen"],
                   streuung_zwischen_zukuenften_m=summary["streuung"]["zwischen_zukuenften"],
                   rechenzeit_s=summary["rechenzeit_s"])
        rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(dict.fromkeys(name for row in rows for name in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: "" if value is None else round(value, 6) if isinstance(value, float) else value
                             for name, value in row.items()})


def _pct(value: float | None, digits: int = 0) -> str:
    return "–" if value is None else f"{100 * value:.{digits}f} %"


def _share(entry: dict[str, Any] | None, digits: int = 0) -> str:
    if entry is None:
        return "–"
    if not entry.get("intervall"):
        return _pct(entry["anteil"], digits)
    low, high = entry["intervall"]
    return f"{_pct(entry['anteil'], digits)} ({100 * low:.{digits}f}–{100 * high:.{digits}f})"


def _number(value: float | None, digits: int = 2, unit: str = " m") -> str:
    return "–" if value is None else f"{value:.{digits}f}{unit}"


def _spread(entry: dict[str, Any] | None, digits: int = 2, unit: str = " m") -> str:
    if not entry or "median" not in entry:
        return "–"
    return f"{entry['median']:.{digits}f}{unit} ({entry['q10']:.{digits}f} bis {entry['q90']:.{digits}f})"


def _p(value: float | None) -> str:
    return "–" if value is None else "< 0.001" if value < 0.001 else f"{value:.3f}"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(row) + " |" for row in rows), ""]


def _partner_standing(meta: dict[str, Any], scenario: str) -> bool:
    scene = scene_from_dict(meta["szenen"][scenario]["szene"])
    return scene.partner is not None and scene.persons[scene.partner].standing


def _pairing(entry: dict[str, Any] | None) -> str:
    if entry is None:
        return "–"
    shift = f"Versatz {100 * entry['versatz_m']:.1f} cm"
    if entry["grund"]:
        return f"{shift}; {entry['grund']}: über die Wiederholung"
    return (f"{shift}; Treffer {100 * entry['treffer']:.0f} % (Zufall {100 * entry['zufall']:.0f} %), "
            f"{100 * entry['gleich_m']:.1f} gegen {100 * entry['andere_m']:.1f} cm: "
            + ("ja" if entry["gepaart"] else "nein"))


def intensity_section(blocks: dict[tuple[str, str, str], Block], meta: dict[str, Any], figures: list[str]) -> list[str]:
    """Abschnitt „Intensität an den Schirmen“: Lage je Szenario, Paarung und gepaarte Verschiebung."""
    screens = meta.get("schirme_m") or []
    if not screens:
        return []
    models, ensembles = meta["modelle"], meta["ensembles"]
    scenarios = list(meta["szenen"])
    with_null = [name for name in scenarios if meta["szenen"][name]["nullmessung"]]
    label = {name: meta["szenen"][name].get("kurz", name) for name in scenarios}
    shown = [ensemble for ensemble in ensembles if ensemble["key"] in INTENSITY_ENSEMBLES]
    lines = [
        "## Intensität an den Schirmen", "",
        "Die Schirme sind für die Personen unsichtbar und stehen fest im Raum. Gezählt werden alle Zukünfte aller "
        "Wiederholungen; wer einen Schirm im Horizont nicht erreicht, fehlt dort (erreicht). Wie die Zukünfte sich "
        "über die Schirme verteilen, zeigen die Bilder "
        + ", ".join(f"`{name}`" for name in figures if name.startswith("intensitaet_"))
        + f"; die Karte zeigt jeden Abstand ab {MAP_START_M:g} m, in Klassen von {100 * BIN_M:g} cm.", "",
    ]
    for ensemble in shown:
        rows = []
        for column, distance in enumerate(screens):
            for model in models:
                entries = {name: blocks[(name, ensemble["key"], model["key"])]["summary"]["schirme"][column]
                           for name in scenarios if (name, ensemble["key"], model["key"]) in blocks}
                if not entries:
                    continue
                rows.append([f"{distance:.2f} m", model["label"],
                             *(_spread(entries.get(name)) for name in scenarios),
                             " / ".join(_pct(entries[name]["erreicht"]) if name in entries else "–"
                                        for name in scenarios)])
        lines += [f"### Ensemble {ensemble['kurz']}", "",
                  "Seitlich am Schirm, Median (10 % bis 90 %), positiv links von A.", "",
                  *_table(["Schirm", "Modell", *(label[name] for name in scenarios),
                           "erreicht (" + " / ".join(label[name] for name in scenarios) + ")"], rows)]
    pairs = [(ensemble, model) for ensemble in ensembles for model in models]
    lines += [
        "### Paarung: gehört Zukunft k mit Gegenüber zu Zukunft k allein?", "",
        "Beide Läufe haben je Wiederholung dasselbe Rauschen und denselben Modell-Seed. Geprüft am ersten "
        f"vorhergesagten Punkt von A ({meta['dt']:g} s). Versatz: wie weit das Gegenüber das Mittel der Zukünfte "
        "verschiebt (Median über die Wiederholungen); er wird vor dem Vergleich abgezogen. Treffer: wie oft "
        "Zukunft k allein die nächste zu Zukunft k mit Gegenüber ist; bei reinem Zufall 1/K. Dahinter der "
        "Median-Abstand zu Zukunft k und zu den übrigen Zukünften allein. Gepaart ab "
        f"{100 * PAIRING_MIN_HITS:g} % Treffern (von Hand). Bei einer Zukunft je Aufruf, oder K Zukünften, die "
        f"weniger als {1000 * SAME_FUTURE_M:g} mm auseinanderliegen, gilt die Paarung über die Wiederholung. Ohne "
        "Paarung zeigt nur der Vergleich der Verteilungen (Differenzbild) die Wirkung des Gegenübers.", "",
        *_table(["Ensemble", "Modell", *(label[name] for name in with_null)],
                [[ensemble["kurz"], model["label"],
                  *(_pairing(blocks[key]["summary"].get("paarung")) if (key := (name, ensemble["key"], model["key"]))
                    in blocks else "–" for name in with_null)]
                 for ensemble, model in pairs if any((name, ensemble["key"], model["key"]) in blocks
                                                     for name in with_null)]),
    ]
    rows = [[label[name], ensemble["kurz"], model["label"],
             *(_spread(entry) for entry in summary["verschiebung"])]
            for name in with_null for ensemble, model in pairs
            if (block := blocks.get((name, ensemble["key"], model["key"]))) is not None
            and (summary := block["summary"]).get("verschiebung")]
    lines += ["### Verschiebung durch das Gegenüber (nur gepaarte Modelle)", "",
              "Je gepaarter Zukunft: Kreuzung mit Gegenüber minus Kreuzung allein, Median (10 % bis 90 %); positiv "
              "heißt weiter links von A. Nur Zukünfte, die den Schirm in beiden Läufen erreichen.", "",
              *(_table(["Szenario", "Ensemble", "Modell", *(f"Schirm {distance:.2f} m" for distance in screens)], rows)
                if rows else ["Kein gepaartes Modell in diesem Lauf.", ""])]
    return lines


def write_report(path: Path, blocks: dict[tuple[str, str, str], Block], meta: dict[str, Any],
                 figures: list[str]) -> None:
    """BERICHT.md: was gerechnet wurde, Zahlen, Grenzen; keine Deutung über die Zahlen hinaus."""
    value = {name: entry["wert"] for name, entry in meta["parameter"].items()}
    models, ensembles = meta["modelle"], meta["ensembles"]
    threshold_key = f"{meta['schwelle_m']:.3f}"
    partners = [name for name, item in meta["szenen"].items() if item["gegenueber"]]
    nulls = {name: item["nullmessung"] for name, item in meta["szenen"].items() if item["nullmessung"]}
    pairs = [(ensemble, model) for ensemble in ensembles for model in models]
    screens = meta.get("schirme_m") or []

    def rows_for(scenario: str, make: Callable[[dict[str, Any], dict[str, Any], Block], list[str]]) -> list[list[str]]:
        return [[ensemble["kurz"], model["label"], *make(ensemble, model, block)] for ensemble, model in pairs
                if (block := blocks.get((scenario, ensemble["key"], model["key"]))) is not None]

    lines = [
        f"# Doppelspalt-Test, Phase 1: {meta['phase'].capitalize()}",
        "",
        f"Erstellt {meta['erstellt']} mit `python -m model_comparison.encounter_run --phase {meta['phase']}`. "
        f"Daten: `{meta['kontext']['subset']}` ({meta['kontext']['label']}), Raster {meta['dt']} s, {meta['past']} "
        f"beobachtete und {meta['future']} vorhergesagte Punkte (Horizont {meta['horizont_s']:.1f} s). Zahlen: "
        "`summary.json` und `summary.csv`; jede einzelne Zukunft: `futures.csv`; Aufruf, Checkpoints, Seeds und "
        "Herkunft jeder festen Zahl: `manifest.json`; Rohvorhersagen: `zukuenfte.npz`.",
        "",
        "## Was gerechnet wurde",
        "",
        f"- **Szene `frontal`.** A läuft in +x, B in −x, beide mit v = {value['v_mps']:.2f} m/s (Median der gehenden "
        f"Personen im Trainingssplit), genau aufeinander zu (b = {value['b_m']:g} m). Ohne Ausweichen träfen sie sich "
        f"nach t* = {value['t_star_s']:g} s in der Korridormitte (x = {value['x_c_m']:.2f} m, "
        f"y = {value['y_c_m']:.2f} m); Abstand am Anker {value['abstand_am_anker_m']:.2f} m. Die beobachteten Punkte "
        "liegen exakt auf Geraden.",
        "- **Szene `solo` (Nullmessung).** Dieselbe Szene, die Modelle sehen nur A. Die Streuung der seitlichen "
        f"Abweichung von A allein setzt die Ausweichgrenze eps = max({100 * EPS_FLOOR_M:g} cm, "
        f"{EPS_NULL_FACTOR:g} × Streuung zum Begegnungszeitpunkt), je Modell und Ensemble.",
        *(["- **Szene `stehend`.** A wie in `frontal`; statt B steht C am Treffpunkt und hat sich in den "
           "beobachteten Punkten nicht bewegt (kein Rauschen auf C). Die Modelle kennen Hindernisse nur als "
           "Personen; eine stehende Person ist das einfachste feste Hindernis. Nullmessung ist `solo`."]
          if "stehend" in meta["szenen"] else []),
        f"- **Ensembles**, je {meta['wiederholungen']} Wiederholungen:",
        "  - M: nur der Modell-Seed ändert sich (seed + r), keine Störung. Deterministische Modelle liefern dann "
        "immer dasselbe und sind einmal gerechnet.",
        f"  - E: unabhängiges Gauß-Rauschen mit σ = {100 * value['sigma_E_m']:.1f} cm auf jeden beobachteten Punkt "
        "jeder gehenden Person (gemessen: Reststreuung gerader Spuren im Trainingssplit), Modell-Seed fest.",
        "  - " + ", ".join(ensemble["kurz"] for ensemble in ensembles[2:]) + ": dasselbe mit kleinerem und "
        "größerem σ (von Hand, Empfindlichkeit).",
        f"- **Schirme:** für die Personen unsichtbare Linien quer zur Sollrichtung von A, fest im Raum (gemessen "
        f"vom Sollanker ohne Rauschen), bei {', '.join(f'{distance:.2f}' for distance in screens)} m vor dem "
        f"Anker; Herkunft: {meta['parameter'].get('schirme_m', {}).get('herkunft', '–')}. Beim Hauptschirm "
        f"{value['schirm_m']:.2f} m träfen sich A und B ohne Ausweichen. Gemessen wird, wo A sie kreuzt, positiv "
        "links von A. Verschieben: `--screen-distances` (auch beim Neuauswerten mit `--render-bundle`).",
        f"- **Zusammenstoß:** kleinster Mitte-zu-Mitte-Abstand unter einer Schwelle; Hauptschwelle "
        f"{meta['schwelle_m']:.3f} m (1-%-Quantil des Nachbarabstands im Trainingssplit), alle Schwellen unten.",
        f"- **Statistik:** Einheit ist die Wiederholung. Anteile sind Mittel der Anteile je Wiederholung, in "
        f"Klammern das 95-%-Intervall per Bootstrap über Wiederholungen ({BOOTSTRAP_DRAWS} Ziehungen, dieselben für "
        "alle Anteile eines Modells, Szenarios und Ensembles). Sampleindex 0 "
        "als Ja/Nein je Wiederholung: Wilson-Intervall, zweiseitige Binomialtests gegen 50 % und gegen den Wert "
        "echter Begegnungen. Streuungsindex D = Var(q_r) / (p (1 − p) / K): 1 wie unabhängige Münzwürfe, unter 1 "
        "gleichen sich die K Zukünfte einer Wiederholung aus, über 1 entscheiden ganze Wiederholungen im Block.",
        "",
        "Modelle:",
        "",
        *_table(["Modell", "Zukünfte je Aufruf", "Checkpoint", "Hinweis"],
                [[model["label"], str(model["samples"]), f"`{model['info'].get('checkpoint', '–')}`",
                  "; ".join(model["warnings"]) or model["info"].get("art", "–")] for model in models]),
    ]
    for scenario in partners:
        reference = meta["szenen"][scenario].get("echt") or {}
        lines += [f"## Ergebnis: {scenario}", ""]
        if reference.get("anwendbar"):
            lines += [
                f"Vergleichszeile: {reference['begegnungen']} echte Begegnungen aus dem Trainingssplit mit "
                f"b = {reference['b_m']:+.2f} ± {reference['fenster_m']:g} m ({reference['aufnahmen']} Aufnahmen), mit "
                "ihrer echten Zukunft gleich ausgewertet; Intervalle per Bootstrap über Aufnahmen. Ihre Zeit bis zur "
                f"Begegnung: {_spread(reference.get('ttc_echt_s'), 1, ' s')}.",
                "",
            ]
        lines += ["„rechts vorbei“ zählt nur die Seite, auch wenn sich die beiden dabei berühren; „ohne Seite“: "
                  f"beim kleinsten Abstand seitlich weniger als {1000 * SIDE_EPS_M:g} mm auseinander (genau getroffen). "
                  f"Zusammenstoß (unter {meta['schwelle_m']:.3f} m) und „nicht vorbei“ sind Ausgänge. Index 0 zählt "
                  "nur Wiederholungen, in denen Zukunft 0 eine Seite hat.", ""]
        header = ["Modell", "R × K", "rechts vorbei", "ohne Seite", f"Zusammenstoß < {meta['schwelle_m']:.2f} m",
                  "nicht vorbei",
                  "kleinster Abstand Median (q10)", "D", "Index 0 rechts (Wilson)", "p gegen 50 %", "p gegen Daten"]
        for ensemble in ensembles:
            rows = []
            for model in models:
                block = blocks.get((scenario, ensemble["key"], model["key"]))
                if block is None:
                    continue
                summary = block["summary"]
                zero = summary["index0"]
                distance = summary["kleinster_abstand"] or {}
                rows.append([
                    model["label"], f"{summary['wiederholungen']} × {summary['zukuenfte_je_wiederholung']}",
                    _share(summary["seite"]["rechts"]), _pct(summary["seite"]["ohne"]["anteil"]),
                    _share(summary["kollision"][threshold_key], 1),
                    _share(summary["ausgang"]["nicht_vorbei"], 1),
                    f"{_number(distance.get('median'))} ({_number(distance.get('q10'), unit='')})",
                    _number(summary["streuungsindex"], unit=""),
                    "–" if zero is None else f"{zero['rechts']}/{zero['von']} ({100 * zero['wilson95'][0]:.0f}–"
                                             f"{100 * zero['wilson95'][1]:.0f} %)",
                    "–" if zero is None else _p(zero["p_gegen_50"]),
                    "–" if zero is None else _p(zero.get("p_gegen_daten")),
                ])
            if reference.get("anwendbar"):
                outcome, distance = reference["ausgang"], reference.get("kleinster_abstand") or {}
                rows.append(["**echte Begegnungen**", str(reference["begegnungen"]), _share(reference["seite"]["rechts"]),
                             "–", _share(outcome["zusammenstoss"], 1), _share(outcome["nicht_vorbei"], 1),
                             f"{_number(distance.get('median'))} ({_number(distance.get('q10'), unit='')})",
                             "–", "–", "–", "–"])
            lines += [f"### Ensemble {ensemble['kurz']}", "", *_table(header, rows)]
        labels = [f"{key} m ({meta['schwellen_herkunft'].get(key, 'von Hand')})"
                  for key in (f"{threshold:.3f}" for threshold in meta["schwellen_m"])]
        lines += [
            "### Zusammenstoß je Schwelle", "",
            *_table(["Ensemble", "Modell", *labels], rows_for(scenario, lambda ensemble, model, block: [
                _pct(entry["anteil"], 1) for entry in block["summary"]["kollision"].values()])),
            "### Wer weicht aus?", "",
            "Seitliche Abweichung zum Begegnungszeitpunkt gegenüber geradeaus Weitergehen; rechts heißt aus eigener "
            "Sicht. eps ist die Ausweichgrenze aus der Nullmessung."
            + (" Die stehende Person weicht nie aus (ohne Laufrichtung gibt es kein seitlich); möglich sind nur "
               "„nur A“ und „keiner“." if _partner_standing(meta, scenario) else ""), "",
            *_table(["Ensemble", "Modell", *COORDINATION_CLASSES, "eps Median"],
                    rows_for(scenario, lambda ensemble, model, block: [
                        *(_pct(entry["anteil"]) for entry in block["summary"]["koordination"].values()),
                        _number((block["summary"]["ausweichgrenze_m"] or {}).get("median"))])),
            "### Bewegung um die Begegnung", "",
            "Medianwerte über alle Zukünfte. Tempo: in den Schritten um den Begegnungszeitpunkt relativ zum "
            "Anfangstempo. Ablenkwinkel: letzter vorhergesagter Schritt gegen die Laufrichtung, links positiv. "
            "Ende seitlich: seitliche Lage am Horizontende gegenüber dem Anker. Weg B: wie weit B vom Anker bis "
            "zum Horizontende kommt (bei einer stehenden Person: wie weit das Modell sie trotzdem bewegt).", "",
            *_table(["Ensemble", "Modell", "Begegnung", "Tempo A", "Tempo B", "Winkel A", "Winkel B",
                     "Ende seitlich A", "Ende seitlich B", "Weg B"],
                    rows_for(scenario, lambda ensemble, model, block: [
                        _number((block["summary"]["begegnung_s"] or {}).get("median"), 1, " s"),
                        _pct((block["summary"]["tempo_a"] or {}).get("median"), 0),
                        _pct((block["summary"]["tempo_b"] or {}).get("median"), 0),
                        _number((block["summary"]["winkel_a_grad"] or {}).get("median"), 1, "°"),
                        _number((block["summary"]["winkel_b_grad"] or {}).get("median"), 1, "°"),
                        _number((block["summary"]["ende_seitlich"] or {}).get("median")),
                        _number((block["summary"]["ende_seitlich_b"] or {}).get("median")),
                        _number((block["summary"]["weg_b"] or {}).get("median"))])),
        ]
        if scenario in nulls:
            null = nulls[scenario]

            def screen_row(ensemble: dict[str, Any], model: dict[str, Any], block: Block) -> list[str]:
                alone = blocks.get((null, ensemble["key"], model["key"]))
                return [_spread(block["summary"]["schirm"]),
                        "–" if alone is None else _spread(alone["summary"]["schirm"]),
                        _pct(block["summary"]["schirm"]["erreicht"]),
                        "–" if alone is None else _pct(alone["summary"]["schirm"]["erreicht"])]

            lines += [f"### Schirm: {scenario} gegen {null}", "",
                      "Seitliche Position am Schirm, Median (10 % bis 90 %); erreicht: Anteil der Zukünfte, in denen A "
                      "den Schirm innerhalb des Horizonts kreuzt.", "",
                      *_table(["Ensemble", "Modell", scenario, null, f"erreicht {scenario}", f"erreicht {null}"],
                              rows_for(scenario, screen_row))]

        def index_row(ensemble: dict[str, Any], model: dict[str, Any], block: Block) -> list[str]:
            per = block["summary"]["je_index"]
            if per is None:
                return []
            shares = per["rechts_anteil"]
            return [f"{100 * min(shares):.0f} bis {100 * max(shares):.0f} %", _number(per["chi2"], 1, ""),
                    "–" if per["freiheitsgrade"] is None else str(per["freiheitsgrade"]), _p(per["p"])]

        lines += [
            "### Je Sampleindex", "",
            "Anteil rechts vorbei je Sampleindex über die Wiederholungen und Chi-Quadrat-Test Index × Seite "
            "(nur Modelle mit mehreren Zukünften je Aufruf und mehreren Wiederholungen).", "",
        ]
        index_rows = [row for row in rows_for(scenario, index_row) if len(row) > 2]
        lines += (_table(["Ensemble", "Modell", "rechts je Index (min bis max)", "Chi²", "Freiheitsgrade", "p"],
                         index_rows) if index_rows else ["Kein solches Modell in diesem Lauf.", ""])
    lines += intensity_section(blocks, meta, figures)
    seconds = {model["key"]: sum(block["summary"]["rechenzeit_s"] or 0.0 for key, block in blocks.items()
                                 if key[2] == model["key"]) for model in models}
    lines += [
        "## Seed-Wirkung und Streuung der Endpunkte von A", "",
        "Zwischen Wiederholungen: Median über k des RMS-Abstands von Zukunft k zu ihrem Mittel über die "
        "Wiederholungen. Zwischen Zukünften: Median über die Wiederholungen der Streuung der K Zukünfte. In Ensemble "
        "M zeigt die erste Zahl, wie stark allein der Modell-Seed die Zukünfte ändert.", "",
        *_table(["Szenario", "Ensemble", "Modell", "zwischen Wiederholungen", "zwischen Zukünften"],
                [[scenario, ensemble["kurz"], model["label"],
                  _number(block["summary"]["streuung"]["zwischen_wiederholungen"], 3),
                  _number(block["summary"]["streuung"]["zwischen_zukuenften"], 3)]
                 for scenario in meta["szenen"] for ensemble, model in pairs
                 if (block := blocks.get((scenario, ensemble["key"], model["key"]))) is not None]),
        "## Rechenzeit", "",
        *_table(["Modell", "Sekunden (alle Blöcke)"],
                [[model["label"], f"{seconds[model['key']]:.0f}"] for model in models]),
        "## Bilder", "",
        *(f"- `{name}`" for name in figures),
        "",
        "## Grenzen", "",
        *(f"- {text}" for text in LIMITS),
        *(f"- Szene `{name}`: {hint}." for name, item in meta["szenen"].items() for hint in item.get("hinweise", [])),
        *(f"- {model['label']}: {'; '.join(model['warnings'])}." for model in models if model["warnings"]),
        "",
        "## Abweichungen vom Auftrag", "",
        *(f"- {text}" for text in DEVIATIONS),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def summary_document(blocks: dict[tuple[str, str, str], Block], meta: dict[str, Any]) -> dict[str, Any]:
    return {
        "phase": meta["phase"], "erstellt": meta["erstellt"], "szenen": meta["szenen"],
        "schirme_m": meta.get("schirme_m"), "schwelle_m": meta["schwelle_m"], "schwellen_m": meta["schwellen_m"],
        "schwellen_herkunft": meta["schwellen_herkunft"], "ensembles": meta["ensembles"], "modelle": meta["modelle"],
        "bloecke": [{"szenario": scenario, "ensemble": ensemble, "modell": model, **block["summary"]}
                    for (scenario, ensemble, model), block in blocks.items()],
    }


def write_outputs(output: Path, arrays: dict[str, np.ndarray], meta: dict[str, Any]) -> dict[tuple[str, str, str], Block]:
    blocks = evaluate_blocks(arrays, meta)
    write_json(output / "summary.json", summary_document(blocks, meta))
    write_csv(output / "summary.csv", summary_rows(blocks))
    write_futures_csv(output / "futures.csv", blocks, meta.get("schirme_m") or [])
    figures = render_all(output, blocks, meta)
    write_report(output / "BERICHT.md", blocks, meta, figures)
    return blocks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase", choices=PHASES, default="grundfall")
    parser.add_argument("--moflow-student-checkpoint", help="Pfad oder Glob, genau ein Treffer")
    parser.add_argument("--moflow-teacher-checkpoint", help="Pfad oder Glob, genau ein Treffer")
    parser.add_argument("--moflow-teacher-guidance", choices=("zwischen", "ende", "alle"),
                        help="Teacher sampelt mit Kollisions-Guidance (moflow_objectives.guidance)")
    parser.add_argument("--moflow-checkpoint", help="wie run.py: ein MoFlow-Checkpoint, Art über --moflow-kind")
    parser.add_argument("--moflow-kind", choices=("student", "teacher"), default="student")
    parser.add_argument("--spdiff-checkpoint", help="Pfad oder Glob, genau ein Treffer")
    parser.add_argument("--gru-checkpoint", help="Pfad oder Glob, genau ein Treffer")
    parser.add_argument("--agent-checkpoint", help="Agenten-Policy (agent_based_pedestrians), Pfad oder Glob")
    parser.add_argument("--data-dir", default="data/interim/moflow_bi2009")
    parser.add_argument("--subset", default="bi2009")
    parser.add_argument("--repetitions", type=int, default=100)
    parser.add_argument("--num-samples", type=int, default=20, help="SPDiff-Samples je Aufruf (MoFlow: fest)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sampler", choices=("ddim", "ddpm"), help="SPDiff-Sampler (Standard: aus dem Checkpoint)")
    parser.add_argument("--sampling-steps", type=int, help="SPDiff-Schritte (Standard: aus dem Checkpoint)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--render-bundle", help="gespeicherte zukuenfte.npz neu auswerten, ohne Modelle zu laden")
    parser.add_argument("--screen-distances", type=float, nargs="+", metavar="M",
                        help="Schirme in m vor dem Sollanker von A (Standard: 1, 1,5 und 2 × v · t*)")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    if args.repetitions < 1 or args.num_samples < 1 or args.num_threads < 1:
        parser.error("Wiederholungen, Samples und Threads müssen positiv sein")
    if args.screen_distances and min(args.screen_distances) <= 0:
        parser.error("Schirme müssen vor dem Anker liegen (Abstand positiv)")
    if args.moflow_checkpoint:
        name = f"moflow_{args.moflow_kind}_checkpoint"
        if getattr(args, name):
            parser.error(f"--moflow-checkpoint und --{name.replace('_', '-')} nennen dasselbe Modell")
        setattr(args, name, args.moflow_checkpoint)
    output = project_path(args.output_dir)
    if output.exists():
        parser.error(f"Der Ausgabeordner existiert schon: {output}")

    import torch

    if args.render_bundle:
        bundle = project_path(args.render_bundle)
        arrays, meta = load_bundle(bundle)
        set_screens(meta, args.screen_distances)
        output.mkdir(parents=True)
        original = bundle.with_name("manifest.json")
        manifest = {"erstellt": now_iso(), "befehl": "python -m model_comparison.encounter_run " + " ".join(sys.argv[1:]),
                    "neu_ausgewertet_aus": str(bundle), "bundle_sha256": file_sha256(bundle),
                    "schirme_m": meta["parameter"]["schirme_m"],
                    "ursprung": json.loads(original.read_text(encoding="utf-8")) if original.exists() else None}
    else:
        from model_comparison.run import checkpoint_path
        from model_comparison.worldbuilder.suite import ModelSuite
        from simple_social_step.common import resolve_device
        from simple_social_step.data import DataSettings

        torch.set_num_threads(args.num_threads)
        paths = {name: None if raw is None else checkpoint_path(raw) for name, raw in (
            ("moflow_student", args.moflow_student_checkpoint), ("moflow_teacher", args.moflow_teacher_checkpoint),
            ("spdiff", args.spdiff_checkpoint), ("gru", args.gru_checkpoint), ("agent", args.agent_checkpoint))}
        settings = DataSettings(directory=args.data_dir, subset=args.subset)
        device = resolve_device(args.device)
        _log("Lade Trainingsdaten und Modelle …")
        suite = ModelSuite(settings, device, num_samples=args.num_samples, spdiff_sampler=args.sampler,
                           spdiff_steps=args.sampling_steps, teacher_guidance=args.moflow_teacher_guidance, **paths)
        for model in suite.describe():
            _log(f"  {model['label']}: {model['samples']} Zukunft/Zukünfte je Aufruf – "
                 f"{'; '.join(model['warnings']) or 'ok'}")
        arrays, meta = compute(suite, args.phase, args.repetitions, args.seed)
        set_screens(meta, args.screen_distances)
        output.mkdir(parents=True)
        save_bundle(output / BUNDLE, arrays, meta)
        arrays, meta = load_bundle(output / BUNDLE)  # gleiche Auswertung wie mit --render-bundle
        manifest = {
            "erstellt": meta["erstellt"],
            "befehl": "python -m model_comparison.encounter_run " + " ".join(sys.argv[1:]),
            "phase": args.phase,
            "daten": {"ordner": args.data_dir, "subset": args.subset, "sha256_train": file_sha256(
                settings.path / "original" / settings.subset / f"{settings.subset}_train.pkl")},
            "checkpoints": {key: {"pfad": str(path), "sha256": file_sha256(path)}
                            for key, path in paths.items() if path is not None},
            "modelle": meta["modelle"], "normierung": meta["normierung"], "parameter": meta["parameter"],
            "seeds": {"seed": args.seed, "modell": "Ensemble M: seed + r; Ensembles E: seed",
                      "rauschen": "numpy default_rng([seed, r]) je Wiederholung r, für die ganze Szene",
                      "bootstrap": "numpy default_rng(seed) je Block, einmal gezogen, für alle Anteile dieselben "
                                   "Stichproben"},
            "spdiff": meta["spdiff"], "geraet": str(device), "threads": args.num_threads,
        }
    reach = meta["kontext"]["speed_median"] * meta["horizont_s"]
    if far := [distance for distance in meta["schirme_m"] if distance > reach]:
        _log(f"Hinweis: Schirm(e) bei {', '.join(f'{distance:.2f}' for distance in far)} m liegen weiter als "
             f"{reach:.2f} m (Median-Tempo × Horizont); dort kommen nur schnellere Zukünfte an")
    manifest.update(git=git_state(), versionen={"python": platform.python_version(), "numpy": np.__version__,
                                                "torch": torch.__version__})
    write_outputs(output, arrays, meta)
    write_json(output / "manifest.json", manifest)
    _log(f"Geschrieben: {output}")


if __name__ == "__main__":
    main()
