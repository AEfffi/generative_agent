"""W6b/W7: Feinabstimmung des Ego-MoFlow-Students im geschlossenen Kreis nach CAT-K (Entscheidungen 05.12. und
11.12.2026).

    .venv/bin/python -m ego_moflow.finetune --anchor-weight 1.0 \
        --start outputs/ego_moflow/ego_moflow_20261205/student_seed42/checkpoints/last.pt \
        --run-dir outputs/ego_moflow/<Reihe>/w6b_a_seed42
    … --resume                                                    # setzt nach Zeitlimit oder Abbruch fort
    .venv/bin/python -m ego_moflow.finetune --zustand --run-dir … --epochs 16    # leer | teilweise | fertig

Grundlage ist CAT-K (Closest Among Top-K; Zhang et al., CVPR 2025, arXiv:2412.05334), übertragen auf einen Generator
mit 20 Kandidaten je Person. Festlegungen: ``docs/gemini_einarbeitung_2026-11-25/vorschlaege/
2026-12-05_rueckmeldung_ego_moflow_wahl.md`` (Abschnitte 7 und 8) mit der Antwort des Verfassers vom 05.12. spät.

Je Optimierungsschritt (2 train-Szenen wie beim Student):

1. **Kreis:** 12 Schritte ab dem Szenenanker; alle Personen der Kohorte gehen gleichzeitig
   (``agent_based_pedestrians.rollout.advance``). Fester Rauschvektor z (M = 1), Student und Kopf im
   Auswertungsmodus: kein Dropout, also dieselbe Rechnung wie im Einsatz; die Gradienten fließen trotzdem.
2. **Korrekturziel** je Person mit gültigem echten Punkt: c = p_echt(s+1) − p(s), zurück zur echten Position.
   Abstand jedes Kandidaten zu c geglättet euklidisch, √(Δx² + Δy² + 1e-6).
3. **Wahl (CAT-K, k = 15):** Rangfolge „Mitte“ (Summe der Abstände zu den anderen 19 Kandidaten; Platz 1 ist der
   Medoid, gerechnet wie ``decide.medoid_index``). Unter den ersten 15 wird der Kandidat gegangen, der c am
   nächsten liegt. Derselbe Kandidat wird gelernt: Verlust ist sein geglätteter Abstand zu c.
   **W7 (``--loss-target mean``, 11.12.):** gegangen wird genauso, gelernt wird aber die Mitte der 20 Kandidaten
   (ihr Mittel): Verlust ist der geglättete Abstand des Mittels zu c (Gemini F3 vom 11.12.,
   ``2026-12-11_rueckmeldung_catk_hinhoeren.md``). Der Fächer-Anker misst nur die Form um die Mitte und bremst das
   Mittel daher nicht. Standard bleibt ``winner`` (W6b, unverändert).
4. **Fächer-Anker (W6b-A, Gewicht 1,0):** Chamfer (Meter) zwischen den 20 Kandidaten und denen einer eingefrorenen
   Kopie des Ausgangs-Students auf derselben Lage, beide Fächer um ihren eigenen Schwerpunkt zentriert; die Abstände
   sind wie beim Korrekturziel geglättet (ohne Knick bei null). W6b-B: Gewicht 0. Die Kopie rechnet in beiden Läufen
   mit, die Form-Abweichung (ungeglättet) steht in beiden Logs.
5. **Ohne gültigen Punkt:** kein Verlust; die Person geht mit dem Medoid.
6. **Abgetrennt zwischen den Schritten:** Der Verlust jedes Schritts wird sofort zurückgerechnet (die Gradienten
   sammeln sich über die 12 Schritte); der nächste Schritt startet von der abgetrennten Lage.
7. **Bewertungskopf** (zweite Zeile): Kreuzentropie gegen den insgesamt nächsten der 20 Kandidaten an derselben Lage;
   er sitzt wie bisher auf dem abgetrennten Ausgabetoken (``readout.detach()``) und hat einen eigenen Optimierer.

Gewichtung wie beim Student: Mittel je Fenster (Szene × Schritt) über seine Personen, dann über die Fenster.
Optimierer und Lernratenplan wie das Original (AdamW, 5 % Warmup, Kosinus bis LR_CLIP), 16 Epochen, Lernrate 3e-5
(wie ``moflow_objectives/variants.py``), Gradient bis 1,0, für Student und Kopf getrennt begrenzt. Keine Strafregeln:
Kontakt, Abstand und Wand kommen im Ziel nicht vor, nur im val-Log.

Ausgewertet wird ``checkpoints/last.pt`` (Epoche 16) mit ``score_last.pt`` daneben, vorab festgelegt. Beide stehen im
Format des Students; ``train_student.load_student`` und ``load_score_head`` laden sie unverändert. Der
Ausgangs-Student wird nur gelesen. val-Log vor dem Training (Epoche 0), nach Epoche 1, alle ``--val-every`` Epochen
und nach der letzten: ein Schritt mit echter Vergangenheit an allen 12 Ankern (t+1, Fehler der Mitte, Fächerbreite,
K_eff, Form-Abweichung) und der freie Kreis über 12 Schritte mit Medoid, mit Kopf und mit der Mitte der 20 Kandidaten
(seit W7; ADE/FDE, Sprünge, Tempo, Stillstand, grober Kontakt). Der Testsplit wird nie geladen.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from easydict import EasyDict
from torch import Tensor

from agent_based_pedestrians.rollout import advance
from agent_based_pedestrians.scenes import file_sha256, load_real_data
from agent_flow.run_train import RealSource

from .config import FORMAT_SCORE, FORMAT_STUDENT
from .data import observation_inputs, unnormalize_delta
from .decide import StudentChooser, effective_modes, rollout
from .model import count_parameters
from .status import epoch_of
from .train_student import aligned, chamfer, load_score_head, load_student
from .train_teacher import say
from .training import (
    GIB, ROOT, append_jsonl, build_optimization, check_finite, load_payload, manifest, pick_device, remaining,
    restore_rng, rng_state, same, save_payload, steps_per_epoch,
)

FORMAT_RUN = "ego_moflow_finetune_v1"
LOSS_TARGETS = ("winner", "mean")   # W6b: gegangener Gewinner; W7: Mitte der 20 Kandidaten
END_STEPS = 3               # wie moflow_objectives.behavior: „steht am Ende“ aus den letzten 3 Schritten (1,2 s)
STANDING_SPEED_MPS = 0.1    # wie model_comparison.dataset_card


@dataclass(frozen=True)
class FinetuneConfig:
    anchor_weight: float             # W6b-A 1,0, W6b-B 0,0
    k_rollout: int = 15              # gegangen und gelernt: der nächste unter den 15 mittigsten Kandidaten
    loss_target: str = "winner"      # W6b: der gegangene Gewinner; W7: "mean" = Mitte der 20 Kandidaten
    epochs: int = 16                 # wie moflow_objectives/variants.py (FINETUNE_EPOCHS)
    batch_size: int = 2              # Szenen je Optimierungsschritt, je 12 Schritte im Kreis
    learning_rate: float = 3e-5      # wie FINETUNE_LR
    weight_decay: float = 0.01
    score_learning_rate: float = 3e-5
    score_weight_decay: float = 0.01
    smooth_m2: float = 1e-6          # Glättung √(Δx² + Δy² + smooth_m2) in Meter²
    reach_quantile: float = 0.95     # Sprunggrenze: Quantil der echten Schrittänderung in train
    val_every: int = 4               # dazu immer vor dem Training, nach Epoche 1 und nach der letzten
    checkpoint_every: int = 4
    val_batch_size: int = 4
    seed: int = 42                   # Reihenfolge der train-Szenen je Epoche (für A und B gleich)
    max_train_scenes: int | None = None  # nur für Probeläufe
    max_val_scenes: int | None = None
    directory: str = "data/interim/moflow_bi2009"
    subset: str = "bi2009"

    def __post_init__(self):
        if not math.isfinite(self.anchor_weight) or self.anchor_weight < 0:
            raise ValueError("anchor_weight muss endlich und mindestens 0 sein")
        if min(self.k_rollout, self.epochs, self.batch_size, self.val_every, self.checkpoint_every,
               self.val_batch_size) < 1:
            raise ValueError("k_rollout, Epochen, Batch, val_every, checkpoint_every und val_batch_size: positiv")
        if not 0 < self.reach_quantile < 1 or self.smooth_m2 <= 0:
            raise ValueError("reach_quantile zwischen 0 und 1, Glättung positiv")
        if self.loss_target not in LOSS_TARGETS:
            raise ValueError(f"loss_target muss eines von {LOSS_TARGETS} sein")


# --- Geometrie der 20 Kandidaten --------------------------------------------------------------------------------

def centrality(candidates: Tensor) -> Tensor:
    """Summe der Abstände zu den anderen Kandidaten ``[N,K,2] -> [N,K]``, gerechnet wie ``decide.medoid_index``."""
    return (candidates[:, :, None] - candidates[:, None]).norm(dim=-1).sum(-1)


def rank_order(candidates: Tensor) -> Tensor:
    """Rangfolge „Mitte“ ``[N,K]``: Platz 1 ist der Medoid (bei Gleichstand der erste, wie ``argmin``)."""
    return torch.argsort(centrality(candidates), dim=-1, stable=True)


def smooth_distance(left: Tensor, right: Tensor, smooth_m2: float) -> Tensor:
    return ((left - right).square().sum(-1) + smooth_m2).sqrt()


def centered(candidates: Tensor) -> Tensor:
    return candidates - candidates.mean(1, keepdim=True)


def shape_distance(candidates: Tensor, reference: Tensor, smooth_m2: float | None = None) -> Tensor:
    """Chamfer (Meter) zwischen den zentrierten Fächern ``[N,K,2]`` -> ``[N]``.

    Ohne ``smooth_m2`` genau ``train_student.chamfer`` (Log); mit Glättung für den Verlust (kein Knick bei null)."""
    left, right = centered(candidates), centered(reference)
    if smooth_m2 is None:
        return chamfer(left, right)
    distance = smooth_distance(left[:, :, None], right[:, None], smooth_m2)          # [N,K,K]
    return distance.min(-1).values.mean(-1) + distance.min(-2).values.mean(-1)


def window_sum(values: Tensor, window: Tensor, windows: int) -> tuple[Tensor, int]:
    """Summe der Fenstermittel (je Fenster Mittel über seine Personen) und die Zahl der Fenster mit Personen."""
    total = values.new_zeros(windows).index_add(0, window, values)
    count = torch.bincount(window, minlength=windows).to(values)
    present = count > 0
    return (total[present] / count[present]).sum(), int(present.sum())


# --- Ein Schritt im Kreis und ein Optimierungsschritt -------------------------------------------------------------

def closed_loop_step(student, head, reference, obs, goal: Tensor, known: Tensor, scales, dt: float, z: Tensor,
                     config: FinetuneConfig) -> dict:
    """Kandidaten, CAT-K-Wahl und der gegangene Schritt ``[B,A,2]`` an der Lage ``obs``.

    ``goal`` ``[B,A,2]``: echte Position p_echt(s+1); ``known`` ``[B,A]``: gültig und in der Kohorte.
    """
    x_data, _ = observation_inputs(obs, scales, dt)
    out, readout, b_index, a_index = student.compact(x_data, noise=z)
    candidates = unnormalize_delta(out[:, 0], scales)                                 # [N,K,2], Meter
    with torch.no_grad():
        reference_candidates = unnormalize_delta(reference.compact(x_data, noise=z)[0][:, 0], scales)
    current = obs.history[:, :, -1]
    target = torch.where(known[..., None], goal - current, torch.zeros_like(current))[b_index, a_index]   # [N,2]
    distance = smooth_distance(candidates, target[:, None], config.smooth_m2)        # [N,K]
    fixed = distance.detach()
    order = rank_order(candidates.detach())
    top = order[:, :config.k_rollout]
    winner = top.gather(1, fixed.gather(1, top).argmin(1, keepdim=True))[:, 0]        # nächster unter den top-k
    person_known = known[b_index, a_index]
    walked = torch.where(person_known, winner, order[:, 0])                           # ohne Ziel: Medoid
    step = candidates.detach().gather(1, walked[:, None, None].expand(-1, 1, 2))[:, 0]
    displacement = step.new_zeros(current.shape)
    displacement[b_index, a_index] = step
    return {"candidates": candidates, "reference": reference_candidates, "distance": distance, "target": target,
            "winner": winner,
            "nearest": fixed.argmin(1), "top": top, "medoid": order[:, 0], "known": person_known, "window": b_index,
            "logits": head(readout[:, 0]), "displacement": displacement}


def step_loss(parts: dict, config: FinetuneConfig, windows: int, reach_m: float) -> tuple[Tensor | None, dict]:
    """Summe der Fenstermittel von Student- und Kopfverlust an einem Schritt (``None`` ohne Ziel) und das Log."""
    use = parts["known"]
    if not bool(use.any()):
        return None, {}
    window = parts["window"][use]
    winner_distance = parts["distance"].gather(1, parts["winner"][:, None])[:, 0]
    mean_distance = smooth_distance(parts["candidates"].mean(1), parts["target"], config.smooth_m2)  # Mitte zu c
    regression = mean_distance if config.loss_target == "mean" else winner_distance
    person = regression
    if config.anchor_weight > 0:
        person = person + config.anchor_weight * shape_distance(parts["candidates"], parts["reference"],
                                                                config.smooth_m2)
    loss, count = window_sum(person[use], window, windows)
    cross = F.cross_entropy(parts["logits"][use], parts["nearest"][use], reduction="none")
    head_loss, _ = window_sum(cross, window, windows)
    with torch.no_grad():
        form = shape_distance(parts["candidates"], parts["reference"])
        nearest, top, fixed = parts["nearest"][use], parts["top"][use], parts["distance"][use]
        info = {"fenster": count, "personen": int(use.sum()),
                "abstand": float(window_sum(winner_distance[use], window, windows)[0]),
                "abstand_mitte": float(window_sum(mean_distance[use], window, windows)[0]),
                "form": float(window_sum(form[use], window, windows)[0]),
                "kreuzentropie": float(head_loss),
                "kopf_trifft": int((parts["logits"][use].argmax(-1) == nearest).sum()),
                "global_ausserhalb": int((top != nearest[:, None]).all(-1).sum()),
                "ausser_reichweite": int((fixed.min(-1).values > reach_m).sum()),
                "gewinner_ist_medoid": int((parts["winner"][use] == parts["medoid"][use]).sum())}
    return loss + head_loss, info


def train_step(student, head, reference, obs, targets, scales, dt: float, z: Tensor, config: FinetuneConfig,
               reach_m: float) -> dict | None:
    """12 Schritte im Kreis auf einem Szenen-Batch; die Gradienten sammeln sich in Student und Kopf."""
    horizon, windows = targets.position.shape[2], obs.agents.shape[0]
    known_all = targets.valid & obs.agents[..., None]                                  # [B,A,F]
    total = int(known_all.any(1).sum())                                               # Fenster mit Ziel
    if total == 0:
        return None
    sums = {"fenster": 0, "personen": 0, "abstand": 0.0, "abstand_mitte": 0.0, "form": 0.0, "kreuzentropie": 0.0,
            "kopf_trifft": 0,
            "global_ausserhalb": 0, "ausser_reichweite": 0, "gewinner_ist_medoid": 0}
    for step in range(horizon):
        parts = closed_loop_step(student, head, reference, obs, targets.position[:, :, step], known_all[:, :, step],
                                 scales, dt, z, config)
        loss, info = step_loss(parts, config, windows, reach_m)
        if loss is not None:
            (loss / total).backward()
            for key, value in info.items():
                sums[key] += value
        obs = advance(obs, parts["displacement"])
    last = known_all[:, :, -1]
    drift = (obs.history[:, :, -1] - targets.position[:, :, -1]).norm(dim=-1)[last]
    sums["drift_summe"], sums["drift_personen"] = float(drift.sum()), int(last.sum())
    return sums


# --- Schwellen aus train -------------------------------------------------------------------------------------------

@torch.no_grad()
def measure_thresholds(source, config: FinetuneConfig, data=None) -> dict:
    """Sprunggrenze: Quantil der echten Schrittänderung |Δp(t+1) − Δp(t)| über die letzten 2 beobachteten und die 12
    künftigen Punkte in train (wie die CAT-K-Vorprüfung, dort 20,2 cm). Kontaktgrenze: ``data.contact_m`` (1-%-Quantil
    des nächsten Nachbarn am Anker in train, wie die Ausdünnung); ohne echte Daten aus den Ankern der Szenen."""
    changes, nearest = [], []
    for obs, targets, _ in source.batches("train", 64, limit=config.max_train_scenes):
        points = torch.cat([obs.history[:, :, -2:], targets.position], 2)
        known = torch.cat([obs.valid[:, :, -2:], targets.valid], 2) & obs.agents[..., None]
        steps, step_known = points[:, :, 1:] - points[:, :, :-1], known[:, :, 1:] & known[:, :, :-1]
        change = (steps[:, :, 1:] - steps[:, :, :-1]).norm(dim=-1)
        changes.append(change[step_known[:, :, 1:] & step_known[:, :, :-1]].double())
        if data is None:
            anchor = obs.history[:, :, -1]
            others = ~torch.eye(anchor.shape[1], dtype=torch.bool)[None]
            pair = obs.agents[:, :, None] & obs.agents[:, None, :] & others
            closest = (anchor[:, :, None] - anchor[:, None]).norm(dim=-1).masked_fill(~pair, math.inf).min(-1).values
            nearest.append(closest[obs.agents & torch.isfinite(closest)].double())
    values = torch.cat(changes)
    contact = float(data.contact_m) if data is not None else float(torch.quantile(torch.cat(nearest), 0.01))
    return {"sprung_m": float(torch.quantile(values, config.reach_quantile)), "sprung_quantil": config.reach_quantile,
            "schrittaenderungen": int(len(values)), "kontakt_m": contact,
            "kontakt_quelle": "data.contact_m (wie Ausdünnung)" if data is not None else "Anker der Szenen"}


# --- val-Log --------------------------------------------------------------------------------------------------------

@torch.no_grad()
def one_step_val(student, head, reference, source, scales, z: Tensor, dt: float, config: FinetuneConfig,
                 device) -> dict:
    """Ein Schritt mit echter Vergangenheit an allen 12 Ankern (wie ``train_student.validate``, ohne Teacher)."""
    keys = ("medoid", "kopf", "min", "mean", "centroid", "spread", "form", "shift", "hit", "step_true", "step_medoid")
    sums = dict.fromkeys(keys, 0.0)
    points, medoids, heads = 0, [], []
    for obs, targets, _ in source.batches("val", config.val_batch_size, limit=config.max_val_scenes):
        part = aligned(obs.to(device), targets.to(device), scales, dt, None, True)
        if part is None:
            continue
        x_data, delta, valid = part
        out, readout, b_index, a_index = student.compact(x_data, noise=z)
        candidates = unnormalize_delta(out[:, 0], scales)                             # [N,K,2]
        reference_candidates = unnormalize_delta(reference.compact(x_data, noise=z)[0][:, 0], scales)
        known = valid[b_index, a_index]
        truth = delta[b_index, a_index]
        error = (candidates - truth[:, None]).norm(dim=-1)                             # [N,K]
        medoid = rank_order(candidates)[:, 0]
        choice = head(readout[:, 0]).argmax(-1)
        medoid_step = candidates.gather(1, medoid[:, None, None].expand(-1, 1, 2))[:, 0]
        sums["medoid"] += float(error.gather(1, medoid[:, None])[:, 0][known].sum())
        sums["kopf"] += float(error.gather(1, choice[:, None])[:, 0][known].sum())
        sums["min"] += float(error.min(1).values[known].sum())
        sums["mean"] += float(error.mean(1)[known].sum())
        sums["centroid"] += float((candidates.mean(1) - truth).norm(dim=-1)[known].sum())
        sums["spread"] += float(centered(candidates).norm(dim=-1).mean(1)[known].sum())
        sums["form"] += float(shape_distance(candidates, reference_candidates)[known].sum())
        sums["shift"] += float((candidates.mean(1) - reference_candidates.mean(1)).norm(dim=-1)[known].sum())
        sums["hit"] += float((choice == error.argmin(1))[known].sum())
        sums["step_true"] += float(truth.norm(dim=-1)[known].sum())
        sums["step_medoid"] += float(medoid_step.norm(dim=-1)[known].sum())
        points += int(known.sum())
        medoids.append(medoid[known].cpu())
        heads.append(choice[known].cpu())
    share = 1.0 / max(points, 1)
    return {"top1_cm": 100 * sums["medoid"] * share, "kopf_top1_cm": 100 * sums["kopf"] * share,
            "min_of_20_cm": 100 * sums["min"] * share, "mittel_20_cm": 100 * sums["mean"] * share,
            "schwerpunkt_cm": 100 * sums["centroid"] * share,
            "faecher_cm": 100 * sums["spread"] * share, "form_abweichung_cm": 100 * sums["form"] * share,
            "mitte_verschiebung_cm": 100 * sums["shift"] * share, "kopf_trifft_naechsten": sums["hit"] * share,
            "schritt_echt_cm": 100 * sums["step_true"] * share, "schritt_medoid_cm": 100 * sums["step_medoid"] * share,
            "k_eff_gewaehlt": effective_modes(torch.cat(medoids)) if medoids else float("nan"),
            "k_eff_kopf": effective_modes(torch.cat(heads)) if heads else float("nan"), "zielpunkte": points,
            "wahl": "medoid"}


def step_changes(start, path: Tensor) -> tuple[Tensor, Tensor]:
    """|Δp(s) − Δp(s−1)| ``[B,A,F]`` entlang ``path`` ``[B,A,F,2]``; die erste Änderung gegen den letzten beobachteten
    Schritt (nur mit zwei beobachteten Punkten). Rückgabe: Änderungen und nutzbar."""
    points = torch.cat([start.history[:, :, -2:], path], 2)                           # [B,A,F+2,2]
    steps = points[:, :, 1:] - points[:, :, :-1]
    change = (steps[:, :, 1:] - steps[:, :, :-1]).norm(dim=-1)
    usable = torch.ones_like(change, dtype=torch.bool)
    usable[:, :, 0] = start.valid[:, :, -2] & start.valid[:, :, -1]
    return change, usable


def touches(path: Tensor, present: Tensor, limit: float) -> Tensor:
    """Kommt jemand einer anderen anwesenden Person näher als ``limit``? ``[B,A,F,2]``, ``[B,A,F]`` -> ``[B,A]``."""
    slots = path.shape[1]
    distance = (path[:, :, None] - path[:, None]).norm(dim=-1)                        # [B,A,A,F]
    pair = present[:, :, None] & present[:, None, :]
    pair &= ~torch.eye(slots, dtype=torch.bool, device=path.device)[None, :, :, None]
    return distance.masked_fill(~pair, math.inf).amin((-1, -2)) < limit


@torch.no_grad()
def free_circle_val(chooser, source, dt: float, config: FinetuneConfig, device, thresholds: dict) -> dict:
    """Freier Kreis über 12 Schritte mit fester Wahl (``decide.rollout`` wie die Ausdünnung), Kohorte ``strict``."""
    names = ("ade", "fde", "jumps", "jumps_true", "changes", "changes_true", "length", "length_true", "standing",
             "contact", "contact_true", "persons")
    sums = dict.fromkeys(names, 0.0)
    per_step, chosen_all = None, []
    for obs, targets, _ in source.batches("val", config.val_batch_size, limit=config.max_val_scenes):
        obs, targets = obs.to(device), targets.to(device)
        strict = targets.strict
        if not bool(strict.any()):
            continue
        horizon = targets.position.shape[2]
        positions, chosen = rollout(chooser, obs, horizon)                            # [B,A,F,2], [B,A,F]
        truth = targets.position
        error = (positions - truth).norm(dim=-1)[strict]                              # [P,F]
        per_step = error.sum(0) if per_step is None else per_step + error.sum(0)
        sums["ade"] += float(error.mean(-1).sum())
        sums["fde"] += float(error[:, -1].sum())
        for path, suffix in ((positions, ""), (truth, "_true")):
            change, usable = step_changes(obs, path)
            usable &= strict[..., None]
            sums["jumps" + suffix] += float((change > thresholds["sprung_m"])[usable].sum())
            sums["changes" + suffix] += float(usable.sum())
            steps = torch.cat([obs.history[:, :, -1:], path], 2).diff(dim=2).norm(dim=-1)   # [B,A,F]
            sums["length" + suffix] += float(steps[strict].sum())
        model_steps = torch.cat([obs.history[:, :, -1:], positions], 2).diff(dim=2).norm(dim=-1)
        sums["standing"] += float((model_steps[:, :, -END_STEPS:].mean(-1) / dt < STANDING_SPEED_MPS)[strict].sum())
        present = obs.agents[..., None].expand(-1, -1, horizon)
        sums["contact"] += float(touches(positions, present, thresholds["kontakt_m"])[strict].sum())
        sums["contact_true"] += float(touches(truth, targets.valid & present, thresholds["kontakt_m"])[strict].sum())
        sums["persons"] += float(strict.sum())
        chosen_all.append(chosen[strict].flatten().cpu())
    persons = max(sums["persons"], 1.0)
    errors = (100 * per_step / persons).tolist() if per_step is not None else []
    return {"ade_m": sums["ade"] / persons, "fde_m": sums["fde"] / persons, "fehler_cm_nach_schritt": errors,
            "spruenge_anteil": sums["jumps"] / max(sums["changes"], 1.0),
            "spruenge_anteil_echt": sums["jumps_true"] / max(sums["changes_true"], 1.0),
            "tempo_verhaeltnis": sums["length"] / max(sums["length_true"], 1e-9),
            "steht_am_ende": sums["standing"] / persons, "kontakt_grob": sums["contact"] / persons,
            "kontakt_grob_echt": sums["contact_true"] / persons,
            "k_eff_gewaehlt": effective_modes(torch.cat(chosen_all)) if chosen_all else float("nan"),
            "personen": int(sums["persons"])}


def validate(student, head, reference, source, scales, z: Tensor, dt: float, config: FinetuneConfig, device,
             thresholds: dict) -> dict:
    begin = time.perf_counter()
    student.eval()
    head.eval()
    result = one_step_val(student, head, reference, source, scales, z, dt, config, device)
    for rule, chooser in (("medoid", StudentChooser(student, scales, z, dt)),
                          ("kopf", StudentChooser(student, scales, z, dt, rule="score", score_head=head)),
                          ("schwerpunkt", StudentChooser(student, scales, z, dt, rule="mean"))):
        result[f"kreis_{rule}"] = free_circle_val(chooser, source, dt, config, device, thresholds)
    result["sekunden"] = time.perf_counter() - begin
    return result


def _log_val(text: str, val: dict | None) -> str:
    if val is None:
        return text
    circle, head = val["kreis_medoid"], val["kreis_kopf"]
    return (text + f"; val t+1 Medoid {val['top1_cm']:.2f} cm (Kopf {val['kopf_top1_cm']:.2f}), min-of-20 "
            f"{val['min_of_20_cm']:.2f} cm, Fächer {val['faecher_cm']:.2f} cm, Form-Abweichung "
            f"{val['form_abweichung_cm']:.2f} cm, K_eff {val['k_eff_gewaehlt']:.2f}; Kreis Medoid ADE "
            f"{circle['ade_m']:.3f} m, FDE {circle['fde_m']:.3f} m, Sprünge {100 * circle['spruenge_anteil']:.1f} % "
            f"(echt {100 * circle['spruenge_anteil_echt']:.1f} %), Kontakt grob {100 * circle['kontakt_grob']:.1f} %; "
            f"Kreis Kopf ADE {head['ade_m']:.3f} m"
            + (f"; Mitte t+1 {val['schwerpunkt_cm']:.2f} cm, Kreis Mitte ADE {val['kreis_schwerpunkt']['ade_m']:.3f} m, "
               f"Kontakt grob {100 * val['kreis_schwerpunkt']['kontakt_grob']:.1f} %" if "kreis_schwerpunkt" in val else ""))


# --- Laden, Speichern, Zustand --------------------------------------------------------------------------------------

def start_info(start: Path, score: Path, payload: dict) -> dict:
    return {"student": str(start), "student_sha256": file_sha256(start), "kopf": str(score),
            "kopf_sha256": file_sha256(score), "student_epoche": int(payload["epoch"]) + 1}


def _payloads(student, head, start_payload: dict, config: FinetuneConfig, origin: dict, epoch: int) -> tuple[dict, dict]:
    """Student und Kopf im Format des Students (von ``load_student``/``load_score_head`` lesbar)."""
    extra = {"feinabstimmung": asdict(config), "start": origin, "epoch": epoch}
    model = {"format": FORMAT_STUDENT, "train_config": start_payload["train_config"], "cfg": start_payload["cfg"],
             "scales": start_payload["scales"], "z": start_payload["z"], "teacher": start_payload["teacher"],
             "model": student.state_dict(), "kopf": head.state_dict(), **extra}
    score = {"format": FORMAT_SCORE, "train_config": start_payload["train_config"], "model": head.state_dict(), **extra}
    return model, score


def zustand(run_dir: Path, epochs: int) -> str:
    """``leer``, ``teilweise`` oder ``fertig`` (beide Checkpoints auf der letzten Epoche)."""
    run_dir = Path(run_dir)
    if not run_dir.exists() or not any(run_dir.iterdir()):
        return "leer"
    folder = run_dir / "checkpoints"
    done = min(epoch_of(folder / "last.pt"), epoch_of(folder / "score_last.pt"))
    return "fertig" if done >= epochs else "teilweise"


def _optimizer_options(student, config: FinetuneConfig, head: bool) -> EasyDict:
    base = dict(student.cfg.OPTIMIZATION)
    rate, decay = ((config.score_learning_rate, config.score_weight_decay) if head
                   else (config.learning_rate, config.weight_decay))
    return EasyDict({"OPTIMIZATION": {**base, "NUM_EPOCHS": config.epochs, "LR": rate, "WEIGHT_DECAY": decay}})


def train(config: FinetuneConfig, start: Path, run_dir: Path, data, device=torch.device("cpu"), resume: bool = False,
          stop_after: int | None = None, log=say, source=None, score_start: Path | None = None) -> dict:
    """Feinabstimmung; ``stop_after`` beendet nach so vielen Epochen (Test des Fortsetzens).

    ``source`` nur für Tests mit künstlichen Szenen (``data`` ist dann ``None``)."""
    run_dir, device, start = Path(run_dir), torch.device(device), Path(start)
    score_start = Path(score_start) if score_start is not None else start.with_name("score_last.pt")
    last, score_path = run_dir / "checkpoints" / "last.pt", run_dir / "checkpoints" / "score_last.pt"
    metrics = run_dir / "metrics.jsonl"
    if not resume and (last.exists() or metrics.exists()):
        raise FileExistsError(f"{run_dir} enthält schon einen Lauf; mit --resume fortsetzen oder anderen Ordner wählen")
    source = source if source is not None else RealSource(data)
    student, scales, z, start_payload = load_student(start, device)
    origin = start_info(start, score_start, start_payload)
    head = load_score_head(score_start, student, device)
    reference, _, _, _ = load_student(start, device)                                 # eingefrorene Kopie
    reference.requires_grad_(False)
    dt = float(start_payload["cfg"]["target_dt"])
    z = z.to(device)
    scenes = min(source.size("train"), config.max_train_scenes or source.size("train"))
    per_epoch = steps_per_epoch(scenes, config.batch_size)
    optimizer, scheduler = build_optimization(student, _optimizer_options(student, config, False), per_epoch)
    head_optimizer, head_scheduler = build_optimization(head, _optimizer_options(student, config, True), per_epoch)
    clip = float(student.cfg.OPTIMIZATION.GRAD_NORM_CLIP)
    state = {"updates": 0, "fenster": 0, "personen": 0, "train_seconds": 0.0, "val_seconds": 0.0}
    first = 0
    if last.exists():
        payload = load_payload(last, FORMAT_STUDENT)
        hashes = ("student_sha256", "kopf_sha256")
        if not same(payload["feinabstimmung"], asdict(config)) or any(payload["start"][key] != origin[key]
                                                                      for key in hashes):
            raise ValueError("Konfiguration oder Ausgangs-Student passen nicht zum Lauf, der fortgesetzt werden soll")
        student.load_state_dict(payload["model"])
        head.load_state_dict(payload["kopf"])
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        head_optimizer.load_state_dict(payload["kopf_optimizer"])
        head_scheduler.load_state_dict(payload["kopf_scheduler"])
        restore_rng(payload)
        thresholds, state, first = payload["schwellen"], dict(payload["state"]), payload["epoch"] + 1
        log(f"{_name(config)}: Fortsetzen nach Epoche {first} von {config.epochs}")
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        begin = time.perf_counter()
        thresholds = measure_thresholds(source, config, data)
        parameters = count_parameters(student)
        options = _optimizer_options(student, config, False)
        (run_dir / "config.json").write_text(json.dumps(
            {"format": FORMAT_RUN, "train": asdict(config), "start": origin, "schwellen": thresholds,
             "steps_per_epoch": per_epoch, "parameters": parameters,
             "kopf_parameter": sum(parameter.numel() for parameter in head.parameters()),
             "optimierung": {key: value for key, value in dict(options.OPTIMIZATION).items()}},
            indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        info = manifest("finetune", asdict(config), data, device,
                        {"start": origin, "schwellen": thresholds, "parameters": parameters,
                         "scenes": {"train": source.size("train"), "val": source.size("val")}})
        info["command"] = [sys.executable, "-m", "ego_moflow.finetune", *sys.argv[1:]]
        (run_dir / "manifest.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
        log(f"{_name(config)}: Verlustziel {config.loss_target}, Ankergewicht {config.anchor_weight}, "
            f"k = {config.k_rollout}, {config.epochs} Epochen, "
            f"Lernrate {config.learning_rate}, {per_epoch} Schritte je Epoche; Sprunggrenze "
            f"{100 * thresholds['sprung_m']:.1f} cm ({thresholds['schrittaenderungen']} echte Schrittänderungen), "
            f"Kontaktgrenze {thresholds['kontakt_m']:.3f} m; {time.perf_counter() - begin:.0f} s")
        if not metrics.exists():
            val = validate(student, head, reference, source, scales, z, dt, config, device, thresholds)
            state["val_seconds"] += val["sekunden"]
            append_jsonl(metrics, {"stufe": "feinabstimmung", "epoch": 0, "val": val, "gesamt": dict(state)})
            log(_log_val("Ausgangslage (Epoche 0)", val))
    loop_begin = time.perf_counter()
    for epoch in range(first, config.epochs):
        if stop_after is not None and epoch - first >= stop_after:
            return state
        student.eval()   # kein Dropout, wie im Einsatz; die Gradienten fließen trotzdem
        head.eval()
        cuda = device.type == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        begin = time.perf_counter()
        sums: dict = {}
        updates = 0
        for obs, targets, _ in source.batches("train", config.batch_size, shuffle=True, seed=config.seed * 1000 + epoch,
                                              limit=config.max_train_scenes):
            optimizer.zero_grad(set_to_none=True)
            head_optimizer.zero_grad(set_to_none=True)
            result = train_step(student, head, reference, obs.to(device), targets.to(device), scales, dt, z, config,
                                thresholds["sprung_m"])
            if result is not None:
                norm = torch.nn.utils.clip_grad_norm_(student.parameters(), clip)
                check_finite(norm, state["updates"] + updates)
                head_norm = torch.nn.utils.clip_grad_norm_(head.parameters(), clip)
                check_finite(head_norm, state["updates"] + updates)
                optimizer.step()
                head_optimizer.step()
                for key, value in result.items():
                    sums[key] = sums.get(key, 0) + value
            scheduler.step()
            head_scheduler.step()
            updates += 1
        seconds = time.perf_counter() - begin
        memory = None
        if cuda:
            memory = {"belegt_gib": torch.cuda.max_memory_allocated(device) / GIB,
                      "reserviert_gib": torch.cuda.max_memory_reserved(device) / GIB}
        windows, persons = max(sums.get("fenster", 0), 1), max(sums.get("personen", 0), 1)
        state["updates"] += updates
        state["fenster"] += sums.get("fenster", 0)
        state["personen"] += sums.get("personen", 0)
        state["train_seconds"] += seconds
        checked = epoch == 0 or (epoch + 1) % config.val_every == 0 or epoch == config.epochs - 1
        val = None
        if checked:
            val = validate(student, head, reference, source, scales, z, dt, config, device, thresholds)
            state["val_seconds"] += val["sekunden"]
        row = {"stufe": "feinabstimmung", "epoch": epoch + 1,
               "abstand_gewinner_cm": 100 * sums.get("abstand", 0.0) / windows,
               "abstand_mitte_cm": 100 * sums.get("abstand_mitte", 0.0) / windows,
               "form_abweichung_cm": 100 * sums.get("form", 0.0) / windows,
               "kreuzentropie": sums.get("kreuzentropie", 0.0) / windows,
               "kopf_trifft_naechsten": sums.get("kopf_trifft", 0) / persons,
               "global_naechster_ausserhalb_top_k": sums.get("global_ausserhalb", 0) / persons,
               "ziel_ausser_reichweite": sums.get("ausser_reichweite", 0) / persons,
               "gewinner_ist_medoid": sums.get("gewinner_ist_medoid", 0) / persons,
               "abweichung_nach_12_schritten_cm": 100 * sums.get("drift_summe", 0.0) / max(sums.get("drift_personen", 0), 1),
               "fenster": sums.get("fenster", 0), "personen": sums.get("personen", 0), "schritte": updates,
               "lernrate": optimizer.param_groups[0]["lr"], "train_seconds": seconds, "gpu_speicher": memory,
               "val": val, "gesamt": dict(state)}
        append_jsonl(metrics, row)
        model, score = _payloads(student, head, start_payload, config, origin, epoch)
        save_payload(last, {**model, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                            "kopf_optimizer": head_optimizer.state_dict(), "kopf_scheduler": head_scheduler.state_dict(),
                            "schwellen": thresholds, "state": dict(state), **rng_state()})
        save_payload(score_path, score)
        if (epoch + 1) % config.checkpoint_every == 0:
            save_payload(run_dir / "checkpoints" / f"epoch_{epoch + 1:03d}.pt", model)
        text = (f"{_name(config)} Epoche {epoch + 1}/{config.epochs}: Abstand des Gewinners "
                f"{row['abstand_gewinner_cm']:.2f} cm, der Mitte {row['abstand_mitte_cm']:.2f} cm, "
                f"Form-Abweichung {row['form_abweichung_cm']:.2f} cm, Kopf {row['kreuzentropie']:.3f}, nach 12 Schritten "
                f"{row['abweichung_nach_12_schritten_cm']:.1f} cm, Ziel außer Reichweite "
                f"{100 * row['ziel_ausser_reichweite']:.1f} %, {updates} Schritte, {seconds:.0f} s")
        if memory is not None:
            text += f", GPU höchstens {memory['reserviert_gib']:.2f} GiB"
        log(_log_val(text, val) + remaining(loop_begin, epoch + 1 - first, config.epochs - epoch - 1))
    if first >= config.epochs and epoch_of(score_path) < config.epochs:   # Abbruch zwischen den beiden Dateien
        save_payload(score_path, _payloads(student, head, start_payload, config, origin, config.epochs - 1)[1])
    return state


def _name(config: FinetuneConfig) -> str:
    return "W7" if config.loss_target == "mean" else "W6b"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    defaults = FinetuneConfig(anchor_weight=0.0)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--start", help="checkpoints/last.pt des Ausgangs-Students")
    parser.add_argument("--score-start", help="Bewertungskopf des Ausgangs-Students (Standard: score_last.pt daneben)")
    parser.add_argument("--anchor-weight", type=float, help="W6b-A 1.0, W6b-B 0.0")
    parser.add_argument("--loss-target", choices=LOSS_TARGETS, default=defaults.loss_target,
                        help="winner (W6b) oder mean (W7: Mitte der 20 Kandidaten)")
    for name in ("k_rollout", "epochs", "batch_size", "val_every", "checkpoint_every", "val_batch_size", "seed"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(defaults, name))
    for name in ("learning_rate", "weight_decay", "score_learning_rate", "score_weight_decay", "smooth_m2",
                 "reach_quantile"):
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(defaults, name))
    parser.add_argument("--max-train-scenes", type=int)
    parser.add_argument("--max-val-scenes", type=int)
    parser.add_argument("--device", default="cpu", help="cpu, cuda, mps oder auto")
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--zustand", action="store_true", help="nur den Stand ausgeben: leer, teilweise, fertig")
    args = parser.parse_args(argv)
    if not args.zustand and (args.start is None or args.anchor_weight is None):
        parser.error("--start und --anchor-weight fehlen")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    resolve = lambda value: Path(value) if Path(value).is_absolute() else ROOT / value  # noqa: E731
    run_dir = resolve(args.run_dir)
    if args.zustand:
        print(zustand(run_dir, args.epochs))
        return
    torch.set_num_threads(args.num_threads)
    fields = {name: getattr(args, name) for name in FinetuneConfig.__dataclass_fields__ if hasattr(args, name)}
    config = FinetuneConfig(**fields)
    data = load_real_data(config.directory, config.subset)
    start = resolve(args.start)
    score = resolve(args.score_start) if args.score_start else None
    train(config, start, run_dir, data, pick_device(args.device), resume=args.resume, score_start=score)
    say(f"Fertig: {run_dir} (ausgewertet werden checkpoints/last.pt und checkpoints/score_last.pt, Epoche "
        f"{config.epochs})")


if __name__ == "__main__":
    main()
