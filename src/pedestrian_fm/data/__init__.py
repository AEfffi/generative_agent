"""Daten-Pipeline und zentrale Einstellungen fuer MoFlow.

Typische Verwendung::

    from pedestrian_fm.data import build_datasets, make_dataloader

    datasets = build_datasets("data/raw/2013bidirectional_trajectories_txt")
    train_loader = make_dataloader(datasets["train"], batch_size=32)
    batch = next(iter(train_loader))
    # batch["obs_feat"]: [B, N_max, obs_len, 6]
    # batch["target"]:   [B, N_max, pred_len, 2]  (normalisiert)
    # Fuer die offizielle Juelich-Pipeline werden Kontext, kausale
    # Vorhersagekohorte, strikte Metrikkohorte und beobachtete Zukunftspunkte
    # getrennt als context_mask, prediction_mask, target_mask und
    # future_valid_mask gefuehrt.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys


# --------------------------------------------------------------------------- #
# VISUALISIERUNG: Diese Werte hier aendern und danach ein Skript im Editor
# starten. So sind fuer die normale Nutzung keine langen Kommandozeilenbefehle
# notwendig.
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class CorridorGeometry:
    """Feste Weltgeometrie fuer eine Korridoraufnahme, alles in Metern.

    ``wall_*`` beschreibt die beiden parallelen Waende. ``view_bounds_m`` ist
    nur ein vergleichbarer Bildausschnitt; Punkte ausserhalb bleiben Teil der
    Daten und werden von Auswertungen nicht verworfen.
    """

    wall_x_min_m: float
    wall_x_max_m: float
    wall_y_min_m: float
    wall_y_max_m: float
    view_bounds_m: tuple[float, float, float, float]
    provenance: str


@dataclass(frozen=True)
class DatasetProfile:
    """Ein Rohdatenordner mit seiner Bildrate und Positions-Einheit."""

    directory: str
    fps_raw: float
    scale: float
    label: str
    geometry: CorridorGeometry | None = None
    # Drehung der Rohkoordinaten in Grad, angewendet nach der Umrechnung in
    # Meter. Bringt Aufnahmen mit abweichender Achsenlage auf die gemeinsame
    # Konvention "Korridor entlang x, Waende bei y = 0 und y = Breite".
    rotation_deg: float = 0.0
    # Headerlose Aufnahmen koennen innerhalb eines Datensatzes verschiedene
    # Bildraten haben (Crossing 2013: A=25, D=16 fps). Ein vorhandener Header
    # hat weiterhin Vorrang. Nicht belegte Raten verlangen ein explizites Opt-in.
    fps_by_recording: dict[str, float] | None = None
    inferred_fps_recordings: tuple[str, ...] = ()
    scale_by_recording: dict[str, float] | None = None


DATASET_PROFILES: dict[str, DatasetProfile] = {
    "bidirectional": DatasetProfile(
        directory="data/raw/2013bidirectional_trajectories_txt",
        fps_raw=25.0,
        scale=0.01,  # Zentimeter -> Meter
        label="Juelich-Korridor (bidirektional)",
        geometry=CorridorGeometry(
            wall_x_min_m=-6.0,
            wall_x_max_m=5.0,
            wall_y_min_m=0.0,
            wall_y_max_m=4.0,
            view_bounds_m=(-6.5, 5.5, -1.0, 5.0),
            provenance=(
                "PedPy-Beispielgeometrie; Querbreite zusaetzlich durch "
                "corr_400 und die Datenbelegung gestuetzt"
            ),
        ),
    ),
    "unidirectional": DatasetProfile(
        directory="data/raw/2013unidirectional_trajectories_txt",
        fps_raw=16.0,
        scale=1.0,  # Daten liegen bereits in Metern vor
        label="Juelich-Korridor (unidirektional)",
        geometry=CorridorGeometry(
            wall_x_min_m=-6.0,
            wall_x_max_m=5.0,
            wall_y_min_m=0.0,
            wall_y_max_m=5.0,
            view_bounds_m=(-6.5, 6.5, -1.0, 6.0),
            provenance=(
                "PedPy-Beispielgeometrie; Querbreite zusaetzlich durch "
                "corr_500 und die Datenbelegung gestuetzt"
            ),
        ),
    ),
    "unidirectional-add-info": DatasetProfile(
        directory="data/raw/2013unidirectional_trajectories_addInfo_txt",
        fps_raw=16.0,
        scale=1.0,
        label="Juelich-Korridor (unidirektional, Zusatzinformationen)",
    ),
    # Juelich 2009, "corridor4": symmetrischer bidirektionaler Fluss.
    # fps und Einheit stammen aus der Datensatzdokumentation
    # (https://ped.fz-juelich.de/da/doku.php?id=corridor4); Achsenlage und
    # Korridorbreite sind aus der Datenbelegung vermessen: der Gang verlaeuft
    # hier entlang y (rund 14 m) und ist je nach Dateipraefix 3,0 m
    # (bot-300-*) oder 3,6 m (bot-360-*) breit. Die Drehung um 90 Grad legt
    # ihn auf dieselbe Achse wie die 2013er Aufnahmen: danach liegt die
    # Laufrichtung auf x und die Waende bei y = 0 und y = Breite.
    "bidirectional-2009": DatasetProfile(
        directory="data/raw/2009bidirectional_symmetric_trajectories_txt",
        fps_raw=16.0,
        scale=0.01,  # Zentimeter -> Meter
        label="Juelich-Korridor 2009 (bidirektional, symmetrisch)",
        rotation_deg=90.0,
        geometry=CorridorGeometry(
            wall_x_min_m=-7.0,
            wall_x_max_m=7.2,
            wall_y_min_m=0.0,
            wall_y_max_m=3.6,
            view_bounds_m=(-7.5, 7.7, -1.0, 4.6),
            provenance=(
                "Aus der Datenbelegung vermessen (Belegungsprofil quer zum "
                "Gang, |Laengsachse| < 2 m); Breite 3,6 m gilt fuer bot-360-*, "
                "bot-300-* ist 3,0 m breit"
            ),
        ),
    ),
    "crossing-90": DatasetProfile(
        directory="data/raw/2013crossing_90_trajectories_txt",
        fps_raw=25.0,
        scale=0.01,  # A-C: cm; D-G: m (TXT-Header / scale_by_recording)
        label="Juelich-Kreuzung 2013 (90 Grad, Varianten A-G)",
        # Vierarmige Kreuzung, keine geraden Korridorwaende. Nur C und F
        # enthalten eine Saeule; ihre absolute TXT-Position ist noch offen.
        geometry=None,
        fps_by_recording={
            **{f"crossing_90_{variant}_{run:02d}": 25.0
               for variant, runs in (("a", range(1, 11)), ("b", range(2, 8)), ("c", range(1, 9)))
               for run in runs},
            **{f"crossing_90_{variant}_{run}": 16.0
               for variant, runs in (("d", (1, 2, 3, 5, 6, 7, 8)), ("e", range(1, 7)), ("f", range(1, 4)), ("g", range(1, 4)))
               for run in runs},
        },
        inferred_fps_recordings=tuple(
            [f"crossing_90_{variant}_{run:02d}"
             for variant, runs in (("b", range(2, 8)), ("c", range(1, 9)))
             for run in runs]
            + [f"crossing_90_{variant}_{run}"
               for variant, runs in (("e", range(1, 7)), ("f", range(1, 4)), ("g", range(1, 4)))
               for run in runs]
        ),
        scale_by_recording={
            **{f"crossing_90_{variant}_{run:02d}": 0.01
               for variant, runs in (("a", range(1, 11)), ("b", range(2, 8)), ("c", range(1, 9)))
               for run in runs},
            **{f"crossing_90_{variant}_{run}": 1.0
               for variant, runs in (("d", (1, 2, 3, 5, 6, 7, 8)), ("e", range(1, 7)), ("f", range(1, 4)), ("g", range(1, 4)))
               for run in runs},
        },
    ),
}


# Feste Zuordnung der Aufnahmen zu den Splits (Training/Validierung/Test).
# Zentrale einzige Quelle: scripts/unify_data.py und src/run_experiment.py
# nutzen dieselbe Zuordnung, damit beide Pipelines garantiert identisch
# aufteilen (sonst droht unbemerkte Test-Kontamination).
DATASET_SPLITS: dict[str, dict[str, list[str]]] = {
    "unidirectional": {
        "train": [
            "uni_corr_500_01",
            "uni_corr_500_02",
            "uni_corr_500_03",
            "uni_corr_500_04",
            "uni_corr_500_05",
            "uni_corr_500_06",
            "uni_corr_500_07",
        ],
        "val": ["uni_corr_500_08"],
        "test": ["uni_corr_500_09"],
    },
    # Zuordnung nach gemessener Durchmischung der beiden Stroeme: Anteil, zu
    # dem sich die Querverteilungen beider Laufrichtungen in der Gangmitte
    # ueberlappen (1 = voll durchmischt, 0 = saubere Spurbildung). Die drei
    # am staerksten durchmischten Aufnahmen liegen bewusst im Testsplit, denn
    # genau das Ineinanderlaufen der Stroeme soll ausgewertet werden.
    # Bemerkenswert: die Durchmischung faellt mit der Dichte -- die
    # dichtesten Laeufe (200-200, 250-250) bilden die saubersten Spuren.
    "bidirectional-2009": {
        "train": [
            "bot-300-050-050",  # Ueberlappung 0.677
            "bot-300-085-085",  # 0.427
            "bot-300-100-100",  # 0.489
            "bot-360-050-050",  # 0.611
            "bot-360-075-075",  # 0.591
            "bot-360-090-090",  # 0.649
            "bot-360-200-200",  # 0.493
            "bot-360-250-250",  # 0.516
        ],
        "val": [
            "bot-300-065-065",  # 0.695
            "bot-360-120-120",  # 0.685
        ],
        "test": [
            "bot-360-120-120v2",  # 0.783 -- staerkste Durchmischung
            "bot-360-160-160",  # 0.715
            "bot-300-075-075",  # 0.707
        ],
    },
    "bidirectional": {
        "train": [
            "bi_corr_400_a_01",
            "bi_corr_400_a_02",
            "bi_corr_400_a_03",
            "bi_corr_400_a_04",
            "bi_corr_400_a_05",
            "bi_corr_400_b_01",
            "bi_corr_400_b_02",
            "bi_corr_400_b_03",
            "bi_corr_400_b_04",
            "bi_corr_400_b_05",
            "bi_corr_400_b_06",
            "bi_corr_400_b_07",
        ],
        "val": ["bi_corr_400_b_08", "bi_corr_400_b_09"],
        "test": ["bi_corr_400_b_10"],
    },
    # Pro Versuchsvariante bleibt jeweils eine komplette Aufnahme fuer Val
    # und Test zurueck. Keine ueberlappenden Zeitfenster derselben Aufnahme
    # gelangen in verschiedene Splits. Alle sieben Varianten sind vertreten.
    "crossing-90": {
        "train": [
            *[f"crossing_90_a_{run:02d}" for run in range(1, 9)],
            *[f"crossing_90_b_{run:02d}" for run in range(2, 6)],
            *[f"crossing_90_c_{run:02d}" for run in range(1, 7)],
            *[f"crossing_90_d_{run}" for run in (1, 2, 3, 5, 6)],
            *[f"crossing_90_e_{run}" for run in range(1, 5)],
            "crossing_90_f_1", "crossing_90_g_1",
        ],
        "val": [
            "crossing_90_a_09", "crossing_90_b_06", "crossing_90_c_07",
            "crossing_90_d_7", "crossing_90_e_5", "crossing_90_f_2", "crossing_90_g_2",
        ],
        "test": [
            "crossing_90_a_10", "crossing_90_b_07", "crossing_90_c_08",
            "crossing_90_d_8", "crossing_90_e_6", "crossing_90_f_3", "crossing_90_g_3",
        ],
    },
}


# Szenenbedingungen aus der Primaerpublikation, Abschnitt 3.1 / Abbildung 2.
# Die Saeule darf nicht aus einem leeren Bereich der Trajektorien geraten
# werden: Radius ist belegt, der Mittelpunkt in TXT-Koordinaten noch nicht.
CROSSING90_SOURCE = "https://collective-dynamics.eu/index.php/cod/article/download/A28/40/394"
CROSSING90_VARIANTS = {
    variant: {
        "variant": variant.upper(),
        "pillar_present": variant in {"c", "f"},
        "pillar_radius_m": 0.3 if variant in {"c", "f"} else None,
        "pillar_center_m": None,
        "roundabout_instruction": variant in {"b", "c", "e", "f", "g"},
        "inflow_count": 2 if variant in {"d", "e"} else 4,
        "source": CROSSING90_SOURCE,
    }
    for variant in "abcdefg"
}
DATASET_RECORDING_METADATA = {
    "crossing-90": {
        name: {
            **CROSSING90_VARIANTS[name.split("_")[2]],
            "fps_raw": DATASET_PROFILES["crossing-90"].fps_by_recording[name],
            "position_scale_to_m": DATASET_PROFILES["crossing-90"].scale_by_recording[name],
            "position_unit_source": (
                "raw TXT header: <x> [in m] <y> [in m]" if name.split("_")[2] in "defg"
                else "legacy centimetre format (head height z=176; no position-unit header)"
            ),
            "fps_status": (
                "inferred" if name in DATASET_PROFILES["crossing-90"].inferred_fps_recordings
                else "verified"
            ),
            "fps_source": "https://pure.uva.nl/ws/files/218265704/Characterizing_pedestrian_contact_interaction_trajectories_to_understand_spreading_risk_in_human_crowds.pdf",
            "fps_note": "Tabelle 6 belegt A=25 und D=16 fps; B/C=25 und E/F/G=16 sind vorlaeufig aus der Aufnahmeserie abgeleitet.",
        }
        for names in DATASET_SPLITS["crossing-90"].values()
        for name in names
    }
}
DATASET_NOTES = {
    "crossing-90": [
        "Varianten C/F enthalten eine Saeule (Radius 0,3 m); A/B/D/E/G nicht.",
        "B/C/E/F/G haben Kreisverkehr-Anweisung; A/D nicht. D/E haben zwei Zufluesse, andere vier.",
        "Geeignete Hinderniskontraste: B gegen C und G gegen F; Varianten nicht ungeprueft poolen.",
        "Der Saeulenmittelpunkt in absoluten TXT-Koordinaten ist nicht verifiziert; keine Hinderniskollisionsmetrik daraus ableiten.",
        "A=25 und D=16 fps sind belegt (Kwak et al., Tabelle 6); B/C=25 und E/F/G=16 fps sind vorlaeufig abgeleitet und verlangen --allow-inferred-metadata.",
        "Rohpositionen A-C in Zentimetern, D-G bereits in Metern (expliziter TXT-Header); Skalierung erfolgt pro Aufnahme.",
        "Splits trennen Aufnahmen, nicht Versuchspersonen; Teilnehmer koennen in mehreren Aufnahmen wiederkehren.",
        "Die bestehenden Modelle erhalten Trajektorien, keine explizite Hindernisgeometrie oder Kreisverkehr-Regel.",
    ]
}


# Kurzname je Datensatz. Er landet in den Pickle-Dateinamen und im Datenordner
# ``data/interim/moflow_<subset>``; zwei Datensaetze duerfen sich keinen Kurznamen
# teilen, sonst ueberschreibt der eine still die vorverarbeiteten Szenen des
# anderen. ``scripts/run_experiment.py`` fuehrt dieselbe Zuordnung (ein Test
# prueft, dass beide uebereinstimmen).
DATASET_SUBSETS: dict[str, str] = {
    "bidirectional": "bi",
    "unidirectional": "uni",
    "bidirectional-2009": "bi2009",
    "crossing-90": "cross90",
}


def interim_location(dataset: str) -> tuple[str, str]:
    """``(Ordner, Subset)`` der vorbereiteten Szenen-Pickles eines Datensatzes."""
    subset = DATASET_SUBSETS[dataset]
    return f"data/interim/moflow_{subset}", subset


@dataclass(frozen=True)
class VisualizationSettings:
    """Einstellungen, die die beiden Visualisierungsskripte automatisch nutzen."""

    # Einen Schluessel aus DATASET_PROFILES einsetzen, z. B. "unidirectional".
    dataset: str = "bidirectional"

    # Eine Aufnahme wie "uni_corr_500_01" einsetzen; None = alle Aufnahmen
    # fuer PNG bzw. der belebteste Abschnitt fuer GIF.
    recording: str | None = None

    # Startzeit ab Beginn der Aufnahme. None = GIF um den belebtesten Zeitpunkt.
    start_seconds: float | None = None
    duration_seconds: float = 12.0

    # Ausgabedateien relativ zum Projektordner.
    overview_output: str = "outputs/data_overview.png"
    animation_output: str = "outputs/scene.gif"

    # Was beim Klick auf "Play" in dieser Datei erzeugt wird:
    # "overview" = PNG, "animation" = GIF, "both" = PNG und GIF.
    run_mode: str = "overview"


# >>> HIER die Visualisierung einstellen. <<<
################
################
VISUALIZATION = VisualizationSettings(
    dataset="unidirectional",
    recording="uni_corr_500_05",
    start_seconds=12.0,
    duration_seconds=23.0,
    overview_output="outputs/uni_04.png",
    animation_output="outputs/scene_date_data5.gif",
    run_mode="animation",
)
#VISUALIZATION = VisualizationSettings(
#    dataset="bidirectional",
#    recording=None,
#    start_seconds=None,
#    duration_seconds=12.0,
#    overview_output="outputs/data_overview.png",
#    animation_output="outputs/scene.gif",
#    run_mode="overview",
#)
################
################

# Diese Datei kann sowohl importiert als auch direkt per "Play" gestartet
# werden. Beim direkten Start ist __package__ leer; dann brauchen die Importe
# den vollstaendigen Paketnamen.
if __package__:
    from .collate import collate_scenes, make_dataloader
    from .dataset import PedestrianSceneDataset, build_datasets
    from .parser import (
        AgentTrack,
        Recording,
        parse_dir,
        parse_file,
        read_header_framerate,
        read_header_scale,
    )
    from .preprocessing import (
        FEATURE_DIM,
        FEATURE_NAMES,
        NormStats,
        build_observation_features,
        future_relative,
        to_metres,
    )
    from .windows import (
        ContextTargetWindow,
        SceneWindow,
        collect_scene_windows,
        iter_all_anchor_windows,
        iter_context_target_windows,
        iter_scene_windows,
    )
    from .window_membership import (
        AgentWindowMembership,
        WindowRole,
        classify_recording_at_anchor,
        classify_track_at_anchor,
    )
else:
    PROJECT_ROOT = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from pedestrian_fm.data.collate import collate_scenes, make_dataloader
    from pedestrian_fm.data.dataset import PedestrianSceneDataset, build_datasets
    from pedestrian_fm.data.parser import (
        AgentTrack,
        Recording,
        parse_dir,
        parse_file,
        read_header_framerate,
        read_header_scale,
    )
    from pedestrian_fm.data.preprocessing import (
        FEATURE_DIM,
        FEATURE_NAMES,
        NormStats,
        build_observation_features,
        future_relative,
        to_metres,
    )
    from pedestrian_fm.data.windows import (
        ContextTargetWindow,
        SceneWindow,
        collect_scene_windows,
        iter_all_anchor_windows,
        iter_context_target_windows,
        iter_scene_windows,
    )
    from pedestrian_fm.data.window_membership import (
        AgentWindowMembership,
        WindowRole,
        classify_recording_at_anchor,
        classify_track_at_anchor,
    )

__all__ = [
    "AgentTrack",
    "CorridorGeometry",
    "DatasetProfile",
    "DATASET_PROFILES",
    "DATASET_SPLITS",
    "DATASET_SUBSETS",
    "CROSSING90_SOURCE",
    "CROSSING90_VARIANTS",
    "DATASET_RECORDING_METADATA",
    "DATASET_NOTES",
    "interim_location",
    "VisualizationSettings",
    "VISUALIZATION",
    "Recording",
    "parse_file",
    "parse_dir",
    "read_header_framerate",
    "read_header_scale",
    "ContextTargetWindow",
    "SceneWindow",
    "iter_all_anchor_windows",
    "iter_context_target_windows",
    "iter_scene_windows",
    "collect_scene_windows",
    "AgentWindowMembership",
    "WindowRole",
    "classify_recording_at_anchor",
    "classify_track_at_anchor",
    "FEATURE_NAMES",
    "FEATURE_DIM",
    "NormStats",
    "to_metres",
    "build_observation_features",
    "future_relative",
    "PedestrianSceneDataset",
    "build_datasets",
    "collate_scenes",
    "make_dataloader",
]


def main() -> None:
    """Visualisierung aus ``VISUALIZATION`` erzeugen.

    Diese Funktion ist fuer den Start per Play-Button gedacht. Die Auswahl
    erfolgt ausschliesslich ueber ``VISUALIZATION`` weiter oben in dieser Datei.
    """
    if VISUALIZATION.run_mode not in {"overview", "animation", "both"}:
        raise ValueError(
            "VISUALIZATION.run_mode muss 'overview', 'animation' oder 'both' sein."
        )

    project_root = Path(__file__).resolve().parents[3]
    scripts_dir = project_root / "scripts"
    sys.path.insert(0, str(scripts_dir))
    import animate_scene
    import visualize_data

    # Die Skripte haben eigene Kommandozeilenparser. Beim Play-Button sollen
    # keine Argumente aus der Entwicklungsumgebung hineinwirken.
    original_argv = sys.argv
    try:
        if VISUALIZATION.run_mode in {"overview", "both"}:
            print("Erzeuge PNG-Uebersicht ...")
            sys.argv = [str(scripts_dir / "visualize_data.py")]
            visualize_data.main()
        if VISUALIZATION.run_mode in {"animation", "both"}:
            print("Erzeuge GIF-Animation ...")
            sys.argv = [str(scripts_dir / "animate_scene.py")]
            animate_scene.main()
    finally:
        sys.argv = original_argv


if __name__ == "__main__":
    main()
