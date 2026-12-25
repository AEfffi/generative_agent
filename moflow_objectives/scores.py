"""Bewertung je Zukunft: Welche der K Zukünfte hält das Modell selbst für wahrscheinlich?

Der Teacher gibt zu jeder Zukunft eine Bewertung aus (``pred_score`` ``[B,K,A]``). Im Training lernt
dieser Kopf, die Zukunft zu nennen, die der echten Szene am nächsten kommt: Kreuzentropie über die K
Zukünfte auf dem Mittel der Logits über die Personen (``FlowMatcher.p_losses``). Der Softmax davon ist
ein **gelerntes Auswahlgewicht** je Zukunft. Ob es als Eintrittswahrscheinlichkeit kalibriert ist, ist
nicht nachgewiesen; es heißt hier deshalb Gewicht, nicht Wahrscheinlichkeit.

Bis zum 13.11. zählte jede Auswertung alle K gleich. Gemessen an V0, V1 und V3 trägt aber eine einzige
Zukunft 82–99,9 % dieses Gewichts. Deshalb gibt es hier jede Kennzahl in drei Lesarten:

``equal``     alle K zählen gleich (wie bisher)
``weighted``  jede Zukunft zählt mit ihrem Auswahlgewicht
``top``       nur die Zukunft mit dem höchsten Auswahlgewicht

Zwei Arten von Modellen (``score_kind``):

``selection_weights``  feste Köpfe mit gelernter Auswahl (V0, D0, V1 … ): alle drei Lesarten.
``equal_draws``        unabhängige Rauschziehungen ohne Auswahl (D1): Die Logits sind null, alle Gewichte
                       gleich. „Bestbewertet“ und „dominanter Kopf“ gibt es dann nicht (``None``); ein
                       ``argmax`` wählte nur zufällig Index 0. ``weighted`` ist dann genau ``equal``. Die
                       Entropie der Gewichte sagt hier nichts über die Vielfalt der Bahnen.

Beim Sampeln gibt es kein Zukunftswissen: Gemittelt wird über alle vorhergesagten Personen
(``prediction_mask``), nicht wie im Training gewichtet mit der Zahl bekannter Zukunftspunkte.
"""

from __future__ import annotations

import torch
from einops import rearrange

from models.flow_matching import _prediction_mask_from_batch
from utils.normalization import unnormalize_min_max

from .losses import person_contact

READINGS = ("equal", "weighted", "top")
READING_LABELS = {"equal": "alle 20 gleich", "weighted": "nach Auswahlgewicht", "top": "nur bestbewertete"}
SCORE_KIND_LABELS = {"selection_weights": "gelernte Auswahlgewichte", "equal_draws": "gleich gewichtete Ziehungen"}
UNIFORM_TOLERANCE = 1e-9  # Rechengenauigkeit: Softmax gleicher Logits ergibt exakt gleiche Gewichte


def uniform_scores(probability: torch.Tensor) -> torch.Tensor:
    """Je Szene ``[B]``: Haben alle Zukünfte dasselbe Gewicht (unabhängige Ziehungen ohne Auswahl)?"""
    return (probability.max(dim=1).values - probability.min(dim=1).values) <= UNIFORM_TOLERANCE


def mode_probabilities(score: torch.Tensor, prediction_mask: torch.Tensor) -> torch.Tensor:
    """Wahrscheinlichkeit je Zukunft ``[B,K]`` aus den Bewertungen ``[B,K,A]``."""
    if score.ndim != 3 or tuple(prediction_mask.shape) != (score.shape[0], score.shape[2]):
        raise ValueError(f"Bewertung [B,K,A] und Maske [B,A] passen nicht: {tuple(score.shape)}, "
                         f"{tuple(prediction_mask.shape)}")
    weight = prediction_mask.to(device=score.device, dtype=score.dtype)
    logits = (score * weight[:, None]).sum(-1) / weight.sum(-1, keepdim=True).clamp_min(1)
    return torch.softmax(logits, dim=1)


def effective_modes(probability: torch.Tensor) -> torch.Tensor:
    """Wirksame Zahl der Zukünfte je Szene: exp(Entropie). 1 = eine trägt alles, K = alle gleich."""
    return (-(probability * probability.clamp_min(1e-12).log()).sum(-1)).exp()


def readings(values: torch.Tensor, probability: torch.Tensor) -> dict[str, torch.Tensor]:
    """Eine Größe je Zukunft ``[B,K,…]`` in den drei Lesarten, jeweils ``[B,…]``.

    Szenen mit gleichen Gewichten: ``weighted`` ist exakt ``equal``, ``top`` ist NaN (nicht anwendbar).
    """
    if values.shape[:2] != probability.shape:
        raise ValueError(f"Werte {tuple(values.shape)} und Gewichte {tuple(probability.shape)} passen nicht")
    extra = [1] * (values.ndim - 2)
    weight = probability.reshape(*probability.shape, *extra).to(values.dtype)
    index = probability.argmax(dim=1).reshape(-1, 1, *extra).expand(-1, 1, *values.shape[2:])
    uniform = uniform_scores(probability).reshape(-1, *extra)
    equal = values.mean(dim=1)
    top = values.gather(1, index).squeeze(1)
    return {"equal": equal, "weighted": torch.where(uniform, equal, (values * weight).sum(dim=1)),
            "top": torch.where(uniform, torch.full_like(top, float("nan")), top)}


def predict_teacher_scored(runtime, raw: dict, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Wie ``spdiff_baseline.compare.predict_moflow`` für einen Teacher, dazu die Wahrscheinlichkeit je Zukunft.

    Gleiche Zufallszahlen und damit dieselben Bahnen wie dort. Rückgabe: absolut in Metern
    ``[B,K,A,F,2]`` und Wahrscheinlichkeit ``[B,K]``.
    """
    from spdiff_baseline.compare import causal_moflow_batch

    causal = causal_moflow_batch(raw, runtime.device)
    devices = list(range(torch.cuda.device_count())) if runtime.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices), torch.no_grad():
        torch.manual_seed(seed)
        if runtime.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        state, _, _, _, score = runtime.model.sample(causal, num_trajs=int(runtime.cfg.denoising_head_preds),
                                                     return_all_states=False)
    frames = int(runtime.cfg.future_frames)
    relative = unnormalize_min_max(rearrange(state, "b k a (f d) -> b k a f d", f=frames)[..., :2],
                                   runtime.cfg.fut_traj_min, runtime.cfg.fut_traj_max, -1, 1)
    anchor = causal["past_traj_original_scale"][:, :, -1, :2]
    mask = _prediction_mask_from_batch(causal, state.shape[0], state.shape[2], state.device)
    return relative + anchor[:, None, :, None], mode_probabilities(score, mask)


class ScoreProbe:
    """Sammelt über eine Auswertung Szenenfehler, Kontakt und Netto-Weg in den drei Lesarten.

    Szenenfehler wie JADE des Trainers (strikte Zielpersonen, 4,8 s); ``JADE_equal`` ist also JADE_avg.
    Kontakt und Netto-Weg in der Kohorte von Messung A (wie ``trainer.ContactProbe``).
    """

    def __init__(self, threshold_m: float):
        self.threshold_m = float(threshold_m)
        self.uniform: bool | None = None  # True: gleich gewichtete Ziehungen (kein „bestbewertet“)
        self.scenes = 0
        self.top_probability = 0.0
        self.effective = 0.0
        self.top_counts: torch.Tensor | None = None
        self.target_scenes = 0
        self.jade = dict.fromkeys((*READINGS, "min"), 0.0)
        self.top_is_closest = 0
        self.persons = 0
        self.contact = dict.fromkeys((*READINGS, "real"), 0.0)
        self.net_path = dict.fromkeys((*READINGS, "real"), 0.0)

    def update(self, prediction: torch.Tensor, probability: torch.Tensor, data: dict) -> None:
        """``prediction`` relativ zum Anker in Metern ``[B,K,A,F,2]``, ``probability`` ``[B,K]``."""
        prediction = prediction.detach().cpu().double()
        probability = probability.detach().cpu().double()
        target = data["fut_traj_original_scale"].detach().cpu().double()
        predicted = data["prediction_mask"].bool().cpu()
        strict = data["target_mask"].bool().cpu()
        top = probability.argmax(dim=1)

        people = predicted.any(-1)
        for kind in set(uniform_scores(probability)[people].tolist()):
            if self.uniform is None:
                self.uniform = bool(kind)
            elif self.uniform != bool(kind):
                raise ValueError("Bewertungen gemischt: teils gleiche, teils verschiedene Gewichte je Szene")
        kept = [name for name in READINGS if not (name == "top" and self.uniform)]
        self.scenes += int(people.sum())
        if not self.uniform:
            self.top_probability += float(probability.max(dim=1).values[people].sum())
            self.effective += float(effective_modes(probability)[people].sum())
            counts = torch.bincount(top[people], minlength=probability.shape[1])
            self.top_counts = counts if self.top_counts is None else self.top_counts + counts

        weight = strict.double()[:, None]
        distance = (prediction - target[:, None]).norm(dim=-1).mean(-1)  # [B,K,A]
        jade = (distance * weight).sum(-1) / weight.sum(-1).clamp_min(1)  # [B,K]
        scored = strict.any(-1)
        for name in kept:
            self.jade[name] += float(readings(jade, probability)[name][scored].sum())
        self.jade["min"] += float(jade.min(dim=1).values[scored].sum())
        if not self.uniform:
            self.top_is_closest += int((jade.argmin(dim=1) == top)[scored].sum())
        self.target_scenes += int(scored.sum())

        cohort = (predicted & data["future_valid_mask"].bool().cpu().all(-1)
                  & data["past_valid_mask"].bool().cpu()[:, :, -2:].all(-1))
        cohort = cohort & (cohort.sum(-1, keepdim=True) >= 2)
        anchor = data["past_traj_original_scale"][:, :, -1, :2].detach().cpu().double()
        hits = person_contact(prediction, anchor, cohort, self.threshold_m).double()  # [B,K,A]
        path = prediction[:, :, :, -1].norm(dim=-1)  # [B,K,A]
        for name in kept:
            self.contact[name] += float((readings(hits, probability)[name] * cohort).sum())
            self.net_path[name] += float((readings(path, probability)[name] * cohort).sum())
        real_hits = person_contact(target[:, None], anchor, cohort, self.threshold_m)[:, 0].double()
        self.contact["real"] += float((real_hits * cohort).sum())
        self.net_path["real"] += float((target[:, :, -1].norm(dim=-1) * cohort).sum())
        self.persons += int(cohort.sum())

    def summary(self) -> dict:
        scenes, targets, persons = max(self.scenes, 1), max(self.target_scenes, 1), max(self.persons, 1)
        uniform = bool(self.uniform)
        counts = self.top_counts if self.top_counts is not None else torch.zeros(1, dtype=torch.long)
        result = {"score_kind": "equal_draws" if uniform else "selection_weights", "score_scenes": self.scenes,
                  "score_target_scenes": self.target_scenes, "score_persons": self.persons,
                  "top_probability": None if uniform else self.top_probability / scenes,
                  "effective_modes": None if uniform else self.effective / scenes,
                  "dominant_mode": None if uniform else int(counts.argmax()),
                  "dominant_mode_share": None if uniform else float(counts.max()) / scenes,
                  "top_is_closest_share": None if uniform else self.top_is_closest / targets,
                  "JADE_min_scored": self.jade["min"] / targets}
        for name in READINGS:
            skip = uniform and name == "top"
            result[f"JADE_{name}"] = None if skip else self.jade[name] / targets
            result[f"contact_share_{name}"] = None if skip else self.contact[name] / persons
            result[f"net_path_m_{name}"] = None if skip else self.net_path[name] / persons
        result["net_path_m_real"] = self.net_path["real"] / persons
        result["contact_share_real_scored"] = self.contact["real"] / persons
        return result


__all__ = ["READINGS", "READING_LABELS", "SCORE_KIND_LABELS", "ScoreProbe", "effective_modes", "mode_probabilities",
           "predict_teacher_scored", "readings", "uniform_scores"]
