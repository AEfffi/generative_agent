"""Varianten des Trainingsziels (Ablation) und ihre Konfiguration.

V0–V5 trainieren von Grund auf wie der alte Teacher (50 Epochen, Lernrate 1e-4, Seed 42),
F1–F4 starten aus dem alten Teacher und lernen kürzer mit kleinerer Lernrate. Die
Gewichte der neuen Terme kommen aus der Kalibrierung (``configs/calibration_<subset>.json``).

V4/V5/F4 (09.11.) gewichten die Bewegung von Schritt zu Schritt stärker: Die Regression misst
Positionen über alle 12 Punkte (ADE). Ein seitliches Pendeln von wenigen Zentimetern hebt sich dort
fast auf, in der Beschleunigung je Schritt dagegen nicht. V5 lässt dazu den Kollisionsterm weg und
prüft, ob echtere Schritte allein schon Zusammenstöße senken.

W3 (12.11.) ist V3 plus Wandterm: Strafe für Zukunftspunkte hinter der Randlinie echter Menschen an
der Korridorwand (``walls.py``). Start aus dem fertigen V3 vom 09.11. (Feinabstimmung), damit der
Unterschied zu V3 allein vom Wandterm kommt. Gewicht und Wandlage stehen in
``configs/calibration_bi2009_wall.json`` (``calibrate_wall``).

D0 (12.11.) ist V0 ohne Ausblenden von x_t: Der alte Teacher löscht im Training die Einbettung der
verrauschten Eingabe x_t ab t ≈ 0,6 fast immer (``--drop_method emb``, m 0,5, k 20). Er lernt dadurch,
x_t zu ignorieren, und wird praktisch ein Modell mit 20 festen Antworten. D0 schaltet das mit dem
vorhandenen Schalter ``--drop_method None`` ab, sonst alles wie V0, keine neuen Regeln. Vergleich: V0 gegen D0.

D1 (13.11.) ist echtes Flow Matching, ebenfalls ohne Regeln. Befund vom 13.11.: Bei V0, V1 und V3 gewinnt
fast immer dieselbe der 20 Zukünfte, und das Startrauschen ändert die Bahnen um etwa 1 cm. D1 rechnet
deshalb je Rauschziehung genau eine Zukunft und misst jede an der echten Szene (keine Gewinnerwahl,
``flow_matcher.flow_losses``). x_t bleibt immer sichtbar, und die Trainingszeiten liegen dort, wo x_t
Signal trägt: Mitte der logit-normalen Verteilung ln(1/σ) statt −0,5, mit σ = gemessene Streuung der
normierten Zukunft (``train_teacher.measure_flow_scale``). Vergleich: V0 gegen D0 gegen D1.

D2 (26.11., MoFlow v2) ist D1 mit drei Änderungen, weiter ohne Regeln im Ziel:
(1) Decoder v2: Jede Person liest beim Ausrollen nur ihre Nachbarn bis 4 m (vier Köpfe, Lage in ihrer
Gehrichtung, „niemand“ als Möglichkeit), keine Szenenmitte und kein Szenenmittel mehr.
(2) Der Fluss läuft je Zukunftsschritt und Achse auf Streuung 1 skaliert (``flow_step_std``, gemessen
auf ``train``); der Verlust bleibt in Metern wie bei D1. (3) Wirksamer Batch 8 (2 Szenen, 4 Schritte
gesammelt), Lernrate 2e-4, 80 Epochen, Auswertung mit den EMA-Gewichten.
D2a ist D2 mit dem Fluss von D1 (ohne ``flow_step_std``): Vergleich D2a gegen D1 zeigt Decoder und
Batch/EMA, D2 gegen D2a die neue Flussnormierung.

D3 (28.11., Bauplan Gemini „Paket R ohne Spiegeln“) ist D2a mit zwei Änderungen nur am Verlust, weiter
ohne Regeln: (1) Fehler der Relativvektoren zwischen Personen, die sich nach konstanter Geschwindigkeit
aus der Vergangenheit bis 4 m nahe kommen (Gewicht 0,5, Kernbreite 1,5 m); (2) Gewicht 1/(1 − t + 0,2)²
je Flusszeit, im Mittel 1. D3r hat nur (1), D3t nur (2): Vergleich D2a gegen D3r gegen D3.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace

FINETUNE_EPOCHS = 16  # von Hand gesetzt: ein Drittel des Neutrainings, gerade Zahl wegen Auswertung alle 2 Epochen
FINETUNE_LR = 3e-5  # von Hand gesetzt: knapp ein Drittel der alten Spitzenlernrate 1e-4
# von Hand gesetzt (09.11.): Kinematik dreifach, also 30 % statt 10 % der Regression beim alten Teacher.
# Grundlage: V3 hob mit 10 % die Beschleunigung RMS auf bi2009 von 0,16 (V0) auf 0,44 m/s², echt 0,63.
STRONG_KINEMATIC = 3.0
# Decoder v2 (``joint_autoregressive_decoder.py``); alle übrigen Decoder-Einträge bleiben die des Teachers.
DECODER_V2 = {
    "USE_SCENE_CENTER": False,
    "USE_SCENE_HIDDEN": False,
    "LOCAL_PAIR_ATTENTION": True,
    "NUM_SOCIAL_HEADS": 4,  # von Hand gesetzt (Bauplan 26.11.)
    "PAIR_MLP_DIM": 16,  # von Hand gesetzt (Bauplan 26.11.)
    "PAIR_VALUE_DIM": 16,  # von Hand gesetzt (Bauplan 26.11.)
    "EGO_MIN_SPEED_MPS": 0.2,  # von Hand gesetzt: darunter gleitet die Gehrichtung in feste Raumachsen über
    "SOCIAL_CHECKPOINT": True,  # Speicher: Paarrechnung im Training beim Rückwärtsschritt neu rechnen
}
# D3 (28.11., Paket R ohne Spiegeln): Parameter der beiden regelfreien Verbesserungen auf D2a-Basis
D3_PAIR_REL_WEIGHT = 0.5  # von Hand gesetzt: ~1:1 mit L_pos bei unkorrelierten Fehlern (3x Relativgewicht)
D3_PAIR_REL_BANDWIDTH_M = 1.5  # wie Social-GRU / SPDiff-Kernskala (von Hand ausgerichtet)
D3_PAIR_REL_RADIUS_M = 4.0  # identisch zu SOCIAL_RADIUS_M im Decoder v2
D3_FLOW_TIME_EPS = 0.2  # von Hand gesetzt: max. 25x bei t=1 (~11x bei t=0,99 ggü. t=0,5), keine Explosion


@dataclass(frozen=True)
class Variant:
    name: str
    description: str
    collision: bool = False
    energy: bool = False
    kinematic: bool = False
    omega: float = 0.7
    old_collision_weight: float = 0.5
    finetune: bool = False
    epochs: int = 50
    lr: float = 1e-4
    kinematic_scale: float = 1.0  # Faktor auf das kalibrierte Kinematik-Gewicht
    wall: bool = False
    start: str | None = None  # Feinabstimmung ab einer neuen Variante statt ab dem alten Teacher
    xt_dropout: bool = True  # False: --drop_method None, x_t bleibt im Training immer sichtbar
    single_draw: bool = False  # True: echtes Flow Matching, eine Zukunft je Rauschziehung (flow_losses)
    decoder_v2: bool = False  # True: Decoder v2 (DECODER_V2)
    per_step_flow: bool = False  # True: Fluss je Schritt und Achse skaliert (OBJECTIVE.flow_step_std)
    gradient_accumulate_every: int = 1  # Batches je Lernschritt
    use_ema_eval: bool = False  # True: Auswertung und gespeichertes ``model`` mit den EMA-Gewichten
    pair_rel_weight: float = 0.0  # > 0: Paar-Relativvektor-Verlust (OBJECTIVE.pair_rel_*), nur mit single_draw
    pair_rel_bandwidth_m: float = D3_PAIR_REL_BANDWIDTH_M
    pair_rel_radius_m: float = D3_PAIR_REL_RADIUS_M
    flow_time_eps: float = 0.0  # > 0: t-Gewichtung 1/(1 − t + eps)² (OBJECTIVE.flow_time_eps), nur mit single_draw

    @property
    def terms(self) -> tuple[str, ...]:
        return tuple(name for name in ("collision", "energy", "kinematic", "wall") if getattr(self, name))


def _finetune(name: str, base: Variant) -> Variant:
    return replace(base, name=name, description=f"{base.description}; Start aus dem alten Teacher", finetune=True,
                   epochs=FINETUNE_EPOCHS, lr=FINETUNE_LR)


_V1 = Variant("V1", "Kollision je Person statt verdünnt, nur ganze Szenen (omega 1)",
              collision=True, omega=1.0, old_collision_weight=0.0)
_V2 = Variant("V2", "wie V1 plus Energy-Score der gemeinsamen Szene",
              collision=True, energy=True, omega=1.0, old_collision_weight=0.0)
_V3 = Variant("V3", "wie V2 plus Kinematik je Schritt (Energy-Score der Beschleunigung)",
              collision=True, energy=True, kinematic=True, omega=1.0, old_collision_weight=0.0)
_V4 = replace(_V3, name="V4", description="wie V3, Kinematik je Schritt dreifach gewichtet (30 % statt 10 % der Regression)",
              kinematic_scale=STRONG_KINEMATIC)
_V5 = replace(_V4, name="V5", description="wie V4 ohne Kollisionsterm (meiden echtere Schritte allein Zusammenstöße?)",
              collision=False)
_D0 = Variant("D0", "altes Ziel wie V0, aber x_t im Training nie ausgeblendet (drop_method None)",
              xt_dropout=False)
_D1 = Variant("D1", "echtes Flow Matching: eine Zukunft je Rauschziehung, jede an der echten Szene gemessen; "
              "x_t immer sichtbar, Trainingszeiten nach gemessener Streuung", omega=1.0, old_collision_weight=0.0,
              xt_dropout=False, single_draw=True)
_D2 = replace(_D1, name="D2", description="Flow Matching v2: Decoder v2 (Nachbarn bis 4 m, vier Köpfe, Gehrichtung, "
              "ohne Szenenmitte), Fluss je Schritt auf Streuung 1, Verlust in Metern wie D1, Batch 8, EMA",
              epochs=80, lr=2e-4, decoder_v2=True, per_step_flow=True, gradient_accumulate_every=4,
              use_ema_eval=True)
_D2A = replace(_D2, name="D2a", description="wie D2, aber mit dem Fluss von D1 (ohne Skalierung je Schritt)",
               per_step_flow=False)
_D3 = replace(
    _D2A,
    name="D3",
    description=(
        "wie D2a (Decoder v2, min_max-Fluss, Batch 8, EMA), dazu regelfreier Paar-Relativvektor-Verlust "
        "(kausale CVM-Paare bis 4 m, Breite 1,5 m) und begrenzte t-Gewichtung 1/(1-t+0,2)^2"
    ),
    pair_rel_weight=D3_PAIR_REL_WEIGHT,
    flow_time_eps=D3_FLOW_TIME_EPS,
)
_D3R = replace(
    _D2A,
    name="D3r",
    description="Ablation wie D3, aber nur Paar-Relativvektor-Verlust (ohne t-Gewichtung)",
    pair_rel_weight=D3_PAIR_REL_WEIGHT,
    flow_time_eps=0.0,
)
_D3T = replace(
    _D2A,
    name="D3t",
    description="Ablation wie D3, aber nur t-Gewichtung 1/(1-t+0,2)^2 (ohne Paar-Relativvektor-Verlust)",
    pair_rel_weight=0.0,
    flow_time_eps=D3_FLOW_TIME_EPS,
)
_W3 = replace(_V3, name="W3", description="wie V3 plus Wandterm (Korridorwände); Start aus V3 vom 09.11.",
              wall=True, finetune=True, start="V3", epochs=FINETUNE_EPOCHS, lr=FINETUNE_LR)

VARIANTS = {
    "V0": Variant("V0", "altes Ziel, neu trainiert (Kontrolle)"),
    "V1": _V1,
    "V2": _V2,
    "V3": _V3,
    "V4": _V4,
    "V5": _V5,
    "F1": _finetune("F1", _V1),
    "F2": _finetune("F2", _V2),
    "F3": _finetune("F3", _V3),
    "F4": _finetune("F4", _V4),
    "W3": _W3,
    "D0": _D0,
    "D1": _D1,
    "D2": _D2,
    "D2a": _D2A,
    "D3": _D3,
    "D3r": _D3R,
    "D3t": _D3T,
}


def objective_section(variant: Variant, calibration: dict, wall_calibration: dict | None = None) -> dict:
    """Abschnitt ``OBJECTIVE`` für die Konfiguration; Gewichte und Grenzen aus der Kalibrierung."""
    if variant.wall and wall_calibration is None:
        raise ValueError(f"Variante {variant.name} braucht die Wand-Kalibrierung (calibrate_wall)")
    weights = calibration["weights"]
    radius = float(calibration["contact_radius_m"])
    section = {
        "collision_weight": float(weights["collision"]) if variant.collision else 0.0,
        "hard_radius_m": radius,
        "soft_radius_m": float(calibration["soft_radius_m"]),
        "soft_weight": float(calibration["soft_weight"]),
        "t_power": float(calibration["t_power"]),
        "energy_weight": float(weights["energy"]) if variant.energy else 0.0,
        "kinematic_weight": float(weights["kinematic"]) * variant.kinematic_scale if variant.kinematic else 0.0,
        "kinematic_order": int(calibration["kinematic_order"]),
        "contact_threshold_m": radius,
        "wall_weight": float(wall_calibration["wall_weight"]) if variant.wall else 0.0,
    }
    return section


def variant_config(base: dict, variant: Variant, calibration: dict, *, epochs: int, lr: float,
                   results_root: str, wall_calibration: dict | None = None,
                   flow_step_std: list | None = None) -> dict:
    """Konfiguration des alten Teachers mit dem Ziel dieser Variante.

    ``flow_step_std`` (nur ``per_step_flow``): Streuung je Schritt und Achse aus ``train``
    (``train_teacher.measure_step_std``). Alte Varianten bekommen keine neuen Einträge.
    """
    if variant.per_step_flow != (flow_step_std is not None):
        raise ValueError(f"Variante {variant.name}: flow_step_std genau dann, wenn per_step_flow")
    config = copy.deepcopy(base)
    weights = config["OPTIMIZATION"]["LOSS_WEIGHTS"]
    weights["omega"] = float(variant.omega)
    weights["collision"] = float(variant.old_collision_weight)
    config["OPTIMIZATION"]["NUM_EPOCHS"] = int(epochs)
    config["OPTIMIZATION"]["LR"] = float(lr)
    config["OBJECTIVE"] = objective_section(variant, calibration, wall_calibration)
    if variant.single_draw:
        # So viele Ziehungen je Szene und Schritt, wie der alte Teacher Zukünfte rechnet: gleiche Rechenzeit.
        config["OBJECTIVE"]["train_draws"] = int(base["denoising_head_preds"])
        config["OPTIMIZATION"]["LOSS_WEIGHTS"]["diversity"] = 0.0
    if variant.per_step_flow:
        if not variant.single_draw:
            raise ValueError(f"Variante {variant.name}: per_step_flow nur mit single_draw")
        config["OBJECTIVE"]["flow_step_std"] = [[float(value) for value in row] for row in flow_step_std]
    if variant.pair_rel_weight > 0.0:
        if not variant.single_draw:
            raise ValueError(f"Variante {variant.name}: pair_rel_weight nur mit single_draw")
        config["OBJECTIVE"]["pair_rel_weight"] = float(variant.pair_rel_weight)
        config["OBJECTIVE"]["pair_rel_bandwidth_m"] = float(variant.pair_rel_bandwidth_m)
        config["OBJECTIVE"]["pair_rel_radius_m"] = float(variant.pair_rel_radius_m)
    if variant.flow_time_eps > 0.0:
        if not variant.single_draw:
            raise ValueError(f"Variante {variant.name}: flow_time_eps nur mit single_draw")
        config["OBJECTIVE"]["flow_time_eps"] = float(variant.flow_time_eps)
    if variant.decoder_v2:
        config["MODEL"]["MOTION_DECODER"].update(DECODER_V2)
    if variant.gradient_accumulate_every != 1:
        config["gradient_accumulate_every"] = int(variant.gradient_accumulate_every)
    if variant.use_ema_eval:
        config["use_ema_eval"] = True
    config["results_root_dir"] = str(results_root)
    config["description"] = f"MoFlow-Teacher {variant.name}: {variant.description}"
    return config


__all__ = ["D3_FLOW_TIME_EPS", "D3_PAIR_REL_BANDWIDTH_M", "D3_PAIR_REL_RADIUS_M", "D3_PAIR_REL_WEIGHT",
           "DECODER_V2", "FINETUNE_EPOCHS", "FINETUNE_LR", "VARIANTS", "Variant", "objective_section",
           "variant_config"]
