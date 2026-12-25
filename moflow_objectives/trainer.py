"""``Trainer`` mit Kontaktanteil in jeder Validierung und Start aus einem alten Checkpoint.

Training, Checkpoint-Wahl (``checkpoint_best`` nach JADE_min, ``checkpoint_best_avg``
nach JADE_avg) und Metriken bleiben die des unveränderten ``Trainer``. Dazu kommt je
Validierung der Anteil der Personen, die in einer Zukunft jemandem näher als die harte
Grenze kommen (wie Messung A), samt echtem Vergleichswert. Der Verlauf steht in
``objective_validation.json`` im Laufordner und in TensorBoard unter ``val/``.

Seit 13.11. dazu je Validierung, was das Modell selbst von seinen Zukünften hält (``scores.py``):
Wahrscheinlichkeit der bestbewerteten Zukunft sowie Kontakt und Szenenfehler nur für sie und nach
Bewertung gewichtet. Am Training ändert das nichts.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from trainer.denoising_model_trainers import Trainer

from .losses import person_contact, wall_crossing
from .scores import ScoreProbe, mode_probabilities

HISTORY_FILE = "objective_validation.json"
# Aus ``metrics_<split>.json`` des unveränderten Trainers, jeweils beim letzten Horizont (4,8 s).
METRICS = ("ADE_min", "FDE_min", "ADE_avg", "FDE_avg", "JADE_min", "JFDE_min", "JADE_avg", "JFDE_avg")


class ContactProbe:
    """Zählt in einer Auswertung Personen mit Kontakt unter der Grenze, gemittelt über K."""

    def __init__(self, threshold_m: float):
        self.threshold_m = float(threshold_m)
        self.model_hits = 0.0
        self.real_hits = 0.0
        self.persons = 0
        self.wall_model = 0.0
        self.wall_real = 0.0
        self.wall_persons = 0

    def update(self, prediction: torch.Tensor, data: dict) -> None:
        # Kohorte wie Messung A: vorhergesagt, ganze Zukunft bekannt, letzte zwei Punkte beobachtet,
        # mindestens zwei solche Personen in der Szene.
        cohort = (data["prediction_mask"].bool() & data["future_valid_mask"].bool().all(-1)
                  & data["past_valid_mask"].bool()[:, :, -2:].all(-1))
        cohort = cohort & (cohort.sum(-1, keepdim=True) >= 2)
        anchor = data["past_traj_original_scale"][:, :, -1, :2].to(prediction.dtype)
        hits = person_contact(prediction, anchor, cohort, self.threshold_m)
        real = person_contact(data["fut_traj_original_scale"][:, None].to(prediction.dtype), anchor, cohort,
                              self.threshold_m)[:, 0]
        self.model_hits += float((hits.float().mean(1) * cohort).sum())
        self.real_hits += float((real.float() * cohort).sum())
        self.persons += int(cohort.sum())
        walls = data.get("wall_box")
        if walls is not None:
            # Wand: jede vorhergesagte Person mit ganzer Zukunft und beobachtetem Anker, auch allein in der Szene.
            people = (data["prediction_mask"].bool() & data["future_valid_mask"].bool().all(-1)
                      & data["past_valid_mask"].bool()[:, :, -1])
            people = people & torch.isfinite(walls).all(-1).to(people.device)[:, None]
            crossed = wall_crossing(prediction, anchor, people, walls)
            real_crossed = wall_crossing(data["fut_traj_original_scale"][:, None].to(prediction.dtype), anchor,
                                         people, walls)[:, 0]
            self.wall_model += float((crossed.float().mean(1) * people).sum())
            self.wall_real += float((real_crossed.float() * people).sum())
            self.wall_persons += int(people.sum())

    def summary(self) -> dict:
        persons = max(self.persons, 1)
        result = {"contact_threshold_m": self.threshold_m, "persons": self.persons,
                  "contact_share_model": self.model_hits / persons, "contact_share_real": self.real_hits / persons}
        if self.wall_persons:
            result.update({"wall_persons": self.wall_persons,
                           "wall_share_model": self.wall_model / self.wall_persons,
                           "wall_share_real": self.wall_real / self.wall_persons})
        return result


class ObjectiveTrainer(Trainer):
    """Unveränderter Trainer; zusätzlich Kontaktanteil je Validierung und Startgewichte."""

    def __init__(self, cfg, denoiser, *args, **kwargs):
        super().__init__(cfg, denoiser, *args, **kwargs)
        model = self.accelerator.unwrap_model(self.denoiser)
        model.tb_log = self.tb_log
        self.contact_threshold_m = float(model.settings.contact_threshold_m)
        self.history_path = Path(cfg.cfg_dir) / HISTORY_FILE
        self.history: list[dict] = []
        self._probe: ContactProbe | None = None
        self._scores: ScoreProbe | None = None

    def sample_from_denoising_model(self, data):
        output = super().sample_from_denoising_model(data)
        if self._probe is not None:
            self._probe.update(output[0], data)
        if self._scores is not None:
            self._scores.update(output[0], mode_probabilities(output[4], data["prediction_mask"].bool()), data)
        return output

    def eval_dataloader(self, testing_mode=False, training_err_check=False):
        split = "test" if testing_mode else "train" if training_err_check else "val"
        self._probe = ContactProbe(self.contact_threshold_m)
        self._scores = ScoreProbe(self.contact_threshold_m)
        try:
            result = super().eval_dataloader(testing_mode=testing_mode, training_err_check=training_err_check)
            probe, scores = self._probe, self._scores
        finally:
            self._probe = self._scores = None
        metrics = json.loads((Path(self.cfg.cfg_dir) / f"metrics_{split}.json").read_text(encoding="utf-8"))
        entry = {"split": split, "step": self.step + 1,
                 "epoch": round((self.step + 1) / max(getattr(self, "steps_per_epoch", len(self.train_loader)), 1), 3),
                 **{name: float(metrics[name][-1]) for name in METRICS}, **probe.summary(), **scores.summary()}
        self.history.append(entry)
        self.history_path.write_text(json.dumps(self.history, indent=2), encoding="utf-8")
        self.logger.info(
            f"Kontakt unter {entry['contact_threshold_m']:.3f} m ({split}): Modell {100 * entry['contact_share_model']:.1f} %"
            f", echt {100 * entry['contact_share_real']:.1f} % von {entry['persons']} Personen")
        if entry["score_kind"] == "equal_draws":
            self.logger.info(
                f"Bewertung ({split}): {self.cfg.denoising_head_preds} gleich gewichtete Ziehungen ohne Auswahl; "
                "„bestbewertet“ entfällt, gewichtet = alle gleich")
        else:
            self.logger.info(
                f"Bewertung ({split}): Auswahlgewicht der bestbewerteten Zukunft im Mittel "
                f"{100 * entry['top_probability']:.0f} % (wirksam {entry['effective_modes']:.1f} von "
                f"{self.cfg.denoising_head_preds} Zukünften); nur sie: Kontakt {100 * entry['contact_share_top']:.1f} %, "
                f"Szenenfehler {entry['JADE_top']:.3f} m; gewichtet: Kontakt "
                f"{100 * entry['contact_share_weighted']:.1f} %, Szenenfehler {entry['JADE_weighted']:.3f} m")
        if "wall_share_model" in entry:
            self.logger.info(
                f"Hinter der Wand ({split}): Modell {100 * entry['wall_share_model']:.2f} %, echt "
                f"{100 * entry['wall_share_real']:.2f} % von {entry['wall_persons']} Personen")
        if self.tb_log is not None and split == "val":
            self.tb_log.add_scalar("val/contact_share_model", entry["contact_share_model"], self.step + 1)
            self.tb_log.add_scalar("val/contact_share_real", entry["contact_share_real"], self.step + 1)
            self.tb_log.add_scalar("val/JADE_avg", entry["JADE_avg"], self.step + 1)
            self.tb_log.add_scalar("val/JADE_min", entry["JADE_min"], self.step + 1)
            for name in ("top_probability", "effective_modes", "contact_share_top", "contact_share_weighted",
                         "JADE_top", "JADE_weighted"):
                if entry[name] is not None:  # „beste“ gibt es bei gleich gewichteten Ziehungen nicht
                    self.tb_log.add_scalar(f"val/{name}", entry[name], self.step + 1)
            if "wall_share_model" in entry:
                self.tb_log.add_scalar("val/wall_share_model", entry["wall_share_model"], self.step + 1)
        return result

    def load_initial_weights(self, path: Path) -> dict:
        """Gewichte eines alten Teachers als Start; Optimierer und Lernratenplan bleiben neu."""
        state = torch.load(path, map_location=self.device, weights_only=True)
        model = self.accelerator.unwrap_model(self.denoiser)
        model.load_state_dict(state["model"], strict=True)
        if self.accelerator.is_main_process and "ema" in state:
            self.ema.load_state_dict(state["ema"])
        return {"step": int(state.get("step", -1))}


__all__ = ["ContactProbe", "ObjectiveTrainer", "HISTORY_FILE"]
