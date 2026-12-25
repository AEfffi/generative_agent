"""``FlowMatcher`` mit abschaltbaren neuen Zieltermen.

Der Elternverlust bleibt unangetastet: ``p_losses`` ruft ihn auf und merkt sich dabei
die Ein-Schritt-Schätzung x̂1, die er ohnehin berechnet. Daraus entstehen die neuen
Terme. Ist kein Term eingeschaltet, kommt nur der Elternverlust zurück; Variante V0
ist also exakt das alte Ziel.

Mit ``train_draws > 0`` (Variante D1, 13.11.) wird daraus echtes Flow Matching: Das Netz rechnet je
Rauschziehung genau eine Zukunft, und jede wird an der echten Szene gemessen. Es gibt keine
Gewinnerwahl und keine Bewertung mehr; die 20 Zukünfte beim Sampeln sind 20 unabhängige Ziehungen
und damit alle gleich wahrscheinlich (``flow_losses``, ``sample``).

Mit ``flow_step_std`` (Variante D2, 26.11.) läuft der Fluss in Metern geteilt durch die Streuung
(RMS) je Zukunftsschritt und Achse, gemessen auf ``train``. Ohne das bestimmen die späten Schritte
in x die gemeinsame min_max-Skala, und frühe Schritte und die Querrichtung liegen im Rauschen
fast unsichtbar. Netz und Verlust bleiben wie bei D1: Das Netz gibt min_max-Werte aus, der Verlust
misst in Metern, und ``sample`` gibt wieder min_max-Werte zurück.

D3 (28.11., Bauplan Gemini, regelfrei) ändert nur den Verlust von D2a, nicht Netz und ``sample``:
(1) ``pair_rel_weight``: zusätzlich der Fehler der Relativvektoren zwischen Personen, die sich nach
konstanter Geschwindigkeit aus der Vergangenheit nahe kommen (``losses.causal_pair_weights``,
``losses.weighted_relative_error``). Die Gewichte hängen nur von der Vergangenheit ab; das Optimum bleibt
der bedingte Erwartungswert. (2) ``flow_time_eps``: Gewicht 1/(1 − t + eps)² je Ziehung, geteilt durch
seinen Mittelwert Z unter der Zeitverteilung des Trainings (``flow_time_weight_norm``), also im Mittel 1.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields

import torch
from einops import rearrange

from models.flow_matching import (
    FlowMatcher,
    _future_valid_mask_from_batch,
    _mask_agent_axis,
    _past_from_batch,
    _prediction_mask_from_batch,
    pad_t_like_x,
)
from utils.normalization import normalize_min_max, unnormalize_min_max

from .losses import (
    causal_pair_weights,
    kinematic_energy_score,
    person_collision_penalty,
    scene_energy_score,
    wall_penalty,
    weighted_relative_error,
)

TERMS = ("collision", "energy", "kinematic", "wall")
# Der Wandterm braucht ``wall_box`` im Batch (``walls.attach_walls``); die Kalibrierung am alten Teacher misst nur diese drei.
CALIBRATED_TERMS = ("collision", "energy", "kinematic")
LOG_EVERY = 50  # von Hand gesetzt: Trainingsschritte je Eintrag der Zielterme in TensorBoard
TEXT_LOG_EVERY = 500  # von Hand gesetzt: Trainingsschritte je Zeile im Textlog
INTEGER_SETTINGS = ("kinematic_order", "train_draws")
STEP_SCALE_SETTING = "flow_step_std"
PAIR_REL_SETTINGS = ("pair_rel_weight", "pair_rel_bandwidth_m", "pair_rel_radius_m")
FLOW_TIME_SETTING = "flow_time_eps"
FLOW_TIME_GRID_POINTS = 4096  # deterministische Mittelpunkt-Quantilquadratur für Z = E[w(t)]


def quantile_time_grid(steps: int, mean: float, std: float) -> torch.Tensor:
    """Zeiten des Sampelns an den Quantilen der logit-normalen Trainingsverteilung: t_0 = 0 … t_S = 1.

    So rechnet das Sampeln dort fein, wo das Training die meisten Zeiten gezogen hat. Der alte Sampler
    geht in gleichen Schritten bis t = 0,9 und endet mit einem einzigen großen Schritt.
    """
    if steps < 1:
        raise ValueError("Mindestens ein Sampling-Schritt")
    quantile = torch.arange(1, steps, dtype=torch.float64) / steps
    inner = torch.sigmoid(mean + std * torch.special.ndtri(quantile))
    return torch.cat((torch.zeros(1, dtype=torch.float64), inner, torch.ones(1, dtype=torch.float64)))


def flow_time_weight_norm(t_schedule, eps, mean=0.0, std=1.0) -> float:
    """D3: Z = Mittel von 1/(1 − t + eps)² unter der Zeitverteilung des Trainings (fest, nicht je Batch).

    logit-normal: Mittelpunkt-Quantilquadratur mit ``FLOW_TIME_GRID_POINTS`` Stützstellen in float64;
    gleichverteilt: geschlossen 1/(eps·(1 + eps)); feste Zeit ``"==c"``: 1/(1 − c + eps)².
    """
    if not (float(eps) > 0 and float(eps) < float("inf")):
        raise ValueError(f"flow_time_eps muss endlich und positiv sein, nicht {eps}")
    if t_schedule == "logit_normal":
        u = (torch.arange(FLOW_TIME_GRID_POINTS, dtype=torch.float64) + 0.5) / FLOW_TIME_GRID_POINTS
        t = torch.sigmoid(float(mean) + float(std) * torch.special.ndtri(u))
        return float((1.0 / (1.0 - t + float(eps)).square()).mean())
    if t_schedule == "uniform":
        return float(1.0 / (float(eps) * (1.0 + float(eps))))
    if "==" in str(t_schedule):  # wie moflow_official/models/flow_matching.py, get_loss_input
        c = float(str(t_schedule).split("==")[1])
        return float(1.0 / (1.0 - c + float(eps)) ** 2)
    raise ValueError(f"Unbekannter t_schedule für flow_time_eps: {t_schedule!r}")


def fold_draws(x_data: dict, batch: int, draws: int) -> dict:
    """Jede Szene ``draws``-mal hintereinander im Batch: eine Zeile je unabhängiger Rauschziehung."""
    return {key: (value.repeat_interleave(draws, dim=0)
                  if torch.is_tensor(value) and value.ndim >= 1 and value.shape[0] == batch else value)
            for key, value in x_data.items()}


@dataclass(frozen=True)
class ObjectiveSettings:
    """Abschnitt ``OBJECTIVE`` der Konfiguration; Gewicht 0 schaltet einen Term ab."""

    collision_weight: float = 0.0
    hard_radius_m: float = 0.275
    soft_radius_m: float = 0.4
    soft_weight: float = 0.25
    t_power: float = 0.0
    energy_weight: float = 0.0
    kinematic_weight: float = 0.0
    kinematic_order: int = 2
    contact_threshold_m: float = 0.275
    wall_weight: float = 0.0
    # > 0: echtes Flow Matching mit so vielen unabhängigen Rauschziehungen je Szene und Trainingsschritt
    train_draws: int = 0
    # D2: Streuung (RMS, Meter) je Zukunftsschritt und Achse auf train, [future_frames][2]; None = D1
    flow_step_std: tuple[tuple[float, ...], ...] | None = None
    # D3 (28.11., regelfrei): Paar-Relativvektor-Verlust auf kausalen CVM-Paaren und t-Gewichtung im Fluss
    pair_rel_weight: float = 0.0
    pair_rel_bandwidth_m: float = 1.5
    pair_rel_radius_m: float = 4.0
    flow_time_eps: float = 0.0

    @classmethod
    def from_cfg(cls, cfg) -> "ObjectiveSettings":
        raw = dict(cfg.get("OBJECTIVE", None) or {})
        known = {field.name: field.type for field in fields(cls)}
        unknown = sorted(set(raw) - set(known))
        if unknown:
            raise KeyError(f"Unbekannte OBJECTIVE-Einträge: {unknown}")
        values = {}
        for name, value in raw.items():
            if name == STEP_SCALE_SETTING:
                values[name] = None if value is None else tuple(tuple(float(v) for v in row) for row in value)
            else:
                values[name] = int(value) if name in INTEGER_SETTINGS else float(value)
        settings = cls(**values)
        settings.validate()
        return settings

    def validate(self) -> None:
        for name in ("collision_weight", "energy_weight", "kinematic_weight", "soft_weight", "t_power", "wall_weight"):
            if getattr(self, name) < 0:
                raise ValueError(f"OBJECTIVE.{name} darf nicht negativ sein")
        if not 0.0 < self.hard_radius_m <= self.soft_radius_m:
            raise ValueError("OBJECTIVE: es muss 0 < hard_radius_m <= soft_radius_m gelten")
        if self.contact_threshold_m <= 0:
            raise ValueError("OBJECTIVE.contact_threshold_m muss positiv sein")
        if self.kinematic_order not in (1, 2):
            raise ValueError("OBJECTIVE.kinematic_order muss 1 oder 2 sein")
        if self.train_draws < 0:
            raise ValueError("OBJECTIVE.train_draws darf nicht negativ sein")
        if self.train_draws and self.active:
            raise ValueError("OBJECTIVE.train_draws (echtes Flow Matching) und Zielterme zusammen sind nicht umgesetzt")
        if self.flow_step_std is not None:
            if not self.train_draws:
                raise ValueError("OBJECTIVE.flow_step_std gibt es nur im echten Flow Matching (train_draws > 0)")
            rows = self.flow_step_std
            if not rows or any(len(row) != 2 for row in rows):
                raise ValueError("OBJECTIVE.flow_step_std braucht je Zukunftsschritt zwei Werte (x, y)")
            if not all(value > 0 and value < float("inf") for row in rows for value in row):
                raise ValueError("OBJECTIVE.flow_step_std: alle Werte endlich und positiv")
        for name in ("pair_rel_weight", FLOW_TIME_SETTING):
            value = getattr(self, name)
            if not (value >= 0 and value < float("inf")):
                raise ValueError(f"OBJECTIVE.{name} muss endlich und nicht negativ sein")
        for name in ("pair_rel_bandwidth_m", "pair_rel_radius_m"):
            value = getattr(self, name)
            if not (value > 0 and value < float("inf")):
                raise ValueError(f"OBJECTIVE.{name} muss endlich und positiv sein")
        if self.pair_rel_weight > 0 and not self.train_draws:
            raise ValueError("OBJECTIVE.pair_rel_weight gibt es nur im echten Flow Matching (train_draws > 0)")
        if self.flow_time_eps > 0 and not self.train_draws:
            raise ValueError("OBJECTIVE.flow_time_eps gibt es nur im echten Flow Matching (train_draws > 0)")

    def weights(self) -> dict[str, float]:
        return {"collision": self.collision_weight, "energy": self.energy_weight,
                "kinematic": self.kinematic_weight, "wall": self.wall_weight}

    @property
    def active(self) -> tuple[str, ...]:
        return tuple(name for name, weight in self.weights().items() if weight > 0)

    def to_dict(self) -> dict:
        values = asdict(self)
        if self.flow_step_std is None:
            values.pop(STEP_SCALE_SETTING)  # D1 und älter: Eintrag wie bisher nicht vorhanden
        else:
            values[STEP_SCALE_SETTING] = [list(row) for row in self.flow_step_std]
        if self.pair_rel_weight == 0.0:
            for key in PAIR_REL_SETTINGS:
                values.pop(key)  # D2a und älter: Einträge wie bisher nicht vorhanden
        if self.flow_time_eps == 0.0:
            values.pop(FLOW_TIME_SETTING)  # D2a und älter: Eintrag wie bisher nicht vorhanden
        return values


class ObjectiveFlowMatcher(FlowMatcher):
    """Alter Flow-Matching-Verlust plus Kollision je Person, Szenen-Energy-Score, Kinematik und Wand."""

    def __init__(self, cfg, model, logger):
        super().__init__(cfg, model, logger)
        self.settings = ObjectiveSettings.from_cfg(cfg)
        if self.settings.train_draws and cfg.get("tied_noise", False):
            raise ValueError("Echtes Flow Matching braucht unabhängiges Rauschen: ohne --tied_noise starten")
        self.per_step_flow = self.settings.flow_step_std is not None
        if self.per_step_flow:
            steps = int(cfg.future_frames)
            if len(self.settings.flow_step_std) != steps or int(self.out_dim) != 2 * steps:
                raise ValueError(f"OBJECTIVE.flow_step_std braucht {steps} Zeilen und eine Ausgabe aus x, y je Schritt")
            if cfg.get("fm_wrapper", "direct") != "direct" or cfg.get("data_norm", None) != "min_max":
                raise ValueError("OBJECTIVE.flow_step_std setzt fm_wrapper 'direct' und data_norm 'min_max' voraus")
            # Nicht im Checkpoint: kommt aus der Konfiguration, alte und neue Gewichte laden mit strict=True.
            self.register_buffer("flow_step_std", torch.tensor(self.settings.flow_step_std, dtype=torch.float32),
                                 persistent=False)
        # D3: einfache Zahl (kein Parameter, kein Buffer), damit das state_dict wie beim FlowMatcher bleibt.
        self.flow_time_norm: float = (
            flow_time_weight_norm(
                cfg.t_schedule,
                self.settings.flow_time_eps,
                mean=float(cfg.get("logit_norm_mean", 0.0)),
                std=float(cfg.get("logit_norm_std", 1.0)),
            )
            if self.settings.flow_time_eps > 0.0 else 1.0
        )
        self.last_objective_terms: dict[str, torch.Tensor] = {}
        self.tb_log = None
        self._captured = None
        self._train_calls = 0
        self._running: dict[str, list[float]] = {}

    def fm_wrapper_func(self, x_t, t, model_out):
        denoised = super().fm_wrapper_func(x_t, t, model_out)
        if self._captured is not None:
            self._captured.append((t, denoised))
        return denoised

    def p_losses(self, x_data, log_dict=None):
        if self.settings.train_draws:
            return self.flow_losses(x_data, log_dict)
        active = self.settings.active
        if not active:
            return super().p_losses(x_data, log_dict)
        parent, terms, _, _ = self.losses_with_terms(x_data, log_dict, active)
        loss, loss_reg, loss_cls, loss_vel = parent
        weights = self.settings.weights()
        for name, value in terms.items():
            loss = loss + weights[name] * value
        self.last_objective_terms = {name: value.detach() for name, value in terms.items()}
        self._record(terms)
        return loss, loss_reg, loss_cls, loss_vel

    def losses_with_terms(self, x_data, log_dict, names):
        """Elternverlust und die gewünschten neuen Terme aus derselben Schätzung x̂1.

        Rückgabe: (Elternrückgabe, Terme, Flusszeit t [B], x̂1 in Metern [B,K,A,T,2]).
        """
        unknown = set(names) - set(TERMS)
        if unknown:
            raise KeyError(f"Unbekannte Zielterme: {sorted(unknown)}")
        self._captured = []
        try:
            parent = FlowMatcher.p_losses(self, x_data, log_dict)
            captured = self._captured
        finally:
            self._captured = None
        if len(captured) != 1:
            raise RuntimeError(f"Erwartet genau eine Schätzung x̂1 je Verlustaufruf, gefunden {len(captured)}")
        t, denoised = captured[0]
        prediction = self.metric_prediction(x_data, denoised)
        return parent, self.objective_terms(x_data, t, prediction, names), t, prediction

    def metric_prediction(self, x_data, denoised):
        batch, agents = x_data["fut_traj"].shape[:2]
        mask = _prediction_mask_from_batch(x_data, batch, agents, denoised.device)
        denoised = _mask_agent_axis(denoised, mask)
        trajectory = rearrange(denoised, "b k a (f d) -> b k a f d", f=self.cfg.future_frames)
        norm = self.cfg.get("data_norm", None)
        if norm == "min_max":
            return unnormalize_min_max(trajectory, self.cfg.fut_traj_min, self.cfg.fut_traj_max, -1, 1)
        if norm == "original":
            return trajectory
        raise NotImplementedError(f"Die neuen Zielterme unterstützen data_norm={norm!r} nicht")

    def objective_terms(self, x_data, t, prediction, names):
        settings = self.settings
        batch, modes, agents, steps, _ = prediction.shape
        device, dtype = prediction.device, prediction.dtype
        mask = _prediction_mask_from_batch(x_data, batch, agents, device)
        future_valid = _future_valid_mask_from_batch(x_data, batch, agents, steps, device, mask)
        past = x_data["past_traj_original_scale"].to(device=device, dtype=dtype)
        anchor = torch.nan_to_num(past[:, :, -1, :2])
        target = x_data["fut_traj_original_scale"].to(device=device, dtype=dtype)
        terms = {}
        if "collision" in names:
            penalty = person_collision_penalty(
                prediction, anchor, mask, hard_radius_m=settings.hard_radius_m,
                soft_radius_m=settings.soft_radius_m, soft_weight=settings.soft_weight)
            time_weight = t.to(dtype).pow(settings.t_power) if settings.t_power else torch.ones_like(t, dtype=dtype)
            weighted = penalty * time_weight[:, None, None] * mask[:, None].to(dtype)
            terms["collision"] = weighted.sum() / (mask.sum() * modes).clamp_min(1).to(dtype)
        if "energy" in names:
            point = future_valid & mask[..., None]
            scene = point.any(dim=(-1, -2))
            score = scene_energy_score(prediction, target, point)
            terms["energy"] = score[scene].mean() if scene.any() else prediction.sum() * 0.0
        if "kinematic" in names:
            past_valid = x_data.get("past_valid_mask")
            previous_ok = (past_valid[:, :, -2:].all(-1).to(device) if past_valid is not None
                           else torch.ones_like(mask))
            person = mask & future_valid.all(-1) & previous_ok
            previous = torch.nan_to_num(past[:, :, -2, 2:4])
            terms["kinematic"] = kinematic_energy_score(
                prediction, target, previous, person, dt=float(self.cfg.target_dt), order=settings.kinematic_order)
        if "wall" in names:
            walls = x_data.get("wall_box")
            if walls is None:
                raise KeyError("Wandterm ohne wall_box im Batch: DataLoader mit walls.attach_walls vorbereiten")
            penalty = wall_penalty(prediction, anchor, mask, walls)
            time_weight = t.to(dtype).pow(settings.t_power) if settings.t_power else torch.ones_like(t, dtype=dtype)
            weighted = penalty * time_weight[:, None, None] * mask[:, None].to(dtype)
            terms["wall"] = weighted.sum() / (mask.sum() * modes).clamp_min(1).to(dtype)
        return terms

    def _minmax_to_step_scaled(self, value):
        """[..., F·2] min_max -> Meter geteilt durch ``flow_step_std``: der Flussraum von D2."""
        steps = self.flow_step_std.shape[0]
        metres = unnormalize_min_max(rearrange(value, "... (f d) -> ... f d", f=steps),
                                     self.cfg.fut_traj_min, self.cfg.fut_traj_max, -1, 1)
        return rearrange(metres / self.flow_step_std.to(metres.dtype), "... f d -> ... (f d)")

    def _step_scaled_to_minmax(self, value):
        """Umkehrung von ``_minmax_to_step_scaled``."""
        steps = self.flow_step_std.shape[0]
        metres = rearrange(value, "... (f d) -> ... f d", f=steps) * self.flow_step_std.to(value.dtype)
        return rearrange(normalize_min_max(metres, self.cfg.fut_traj_min, self.cfg.fut_traj_max, -1, 1),
                         "... f d -> ... (f d)")

    def flow_losses(self, x_data, log_dict=None):
        """Echtes Flow Matching: jede Rauschziehung ergibt eine Zukunft, jede wird an der echten Szene gemessen.

        Verlust: mittlerer quadrierter Abstand in Metern zwischen x̂1 und der echten Bahn über alle
        bekannten Punkte, gemittelt über die Ziehungen (jede mit eigener Flusszeit t und eigenem
        Rauschen). Quadriert, damit x̂1 der Erwartungswert ist, den der Fluss beim Sampeln braucht.
        Rückgabe wie der Elternverlust: (Verlust, Regression, Bewertung = 0, Geschwindigkeit = 0).
        D2 (``flow_step_std``): nur der Fluss läuft im Raum je Schritt skaliert, der Verlust bleibt gleich.
        D3: dazu ``pair_rel_weight`` mal Paar-Relativvektor-Fehler und/oder die t-Gewichtung
        (``flow_time_eps``). Ohne beide (D1, D2, D2a) bleibt alles wie bisher, und
        ``past_traj_original_scale`` wird nicht gelesen.
        """
        draws = self.settings.train_draws
        batch, agents = x_data["fut_traj"].shape[:2]
        steps = int(self.cfg.future_frames)
        device = x_data["fut_traj"].device
        folded = fold_draws(x_data, batch, draws)
        mask = _prediction_mask_from_batch(folded, batch * draws, agents, device)
        valid = _future_valid_mask_from_batch(folded, batch * draws, agents, steps, device, mask)
        start = rearrange(folded["fut_traj"], "n a f d -> n 1 a (f d)")
        if self.per_step_flow:
            start = self._minmax_to_step_scaled(start)
        t, y_t, _, _, _ = self.get_loss_input(y_start_k=start, prediction_mask=mask)
        y_in = y_t * pad_t_like_x(self.get_input_scaling(t), y_t) if self.cfg.fm_in_scaling else y_t
        conditioning = {key: value for key, value in folded.items() if key not in {"target_mask", "future_valid_mask"}}
        model_out, _ = self.model(_mask_agent_axis(y_in, mask), t, x_data=conditioning)
        denoised = _mask_agent_axis(self.fm_wrapper_func(y_t, t, model_out), mask)
        prediction = self.metric_prediction(folded, denoised)[:, 0]  # [N,A,F,2] in Metern
        target = folded["fut_traj_original_scale"].to(device=prediction.device, dtype=prediction.dtype)
        error = (prediction - target).square().sum(-1)
        error = torch.where(valid, error, torch.zeros_like(error))
        per_draw = error.sum(dim=(-1, -2)) / valid.sum(dim=(-1, -2)).clamp_min(1).to(error.dtype)  # [N]
        if self.settings.pair_rel_weight == 0.0 and self.settings.flow_time_eps == 0.0:
            loss = per_draw.mean()  # D1, D2, D2a: unverändert
        else:
            per_draw_rel = torch.zeros_like(per_draw)
            if self.settings.pair_rel_weight > 0.0:
                past_original = x_data["past_traj_original_scale"].to(device=device, dtype=torch.float32)
                mask_b = _prediction_mask_from_batch(x_data, batch, agents, device)
                valid_b = _future_valid_mask_from_batch(x_data, batch, agents, steps, device, mask_b)
                pair_weights = causal_pair_weights(
                    past_original,
                    valid_b,
                    dt=float(self.cfg.target_dt),
                    bandwidth_m=self.settings.pair_rel_bandwidth_m,
                    radius_m=self.settings.pair_rel_radius_m,
                    past_valid=x_data.get("past_valid_mask"),
                )
                diff = torch.where(valid[..., None], prediction - target, torch.zeros_like(prediction))
                # Zeilen von fold_draws: Szene 0 mit allen Ziehungen, dann Szene 1 usw.
                per_draw_rel = weighted_relative_error(
                    diff.reshape(batch, draws, agents, steps, 2), pair_weights
                ).reshape(batch * draws)
            per_draw_total = per_draw + self.settings.pair_rel_weight * per_draw_rel
            if self.settings.flow_time_eps > 0.0:
                time_weight = (
                    1.0 / (1.0 - t.to(per_draw_total.dtype) + self.settings.flow_time_eps).square()
                ) / self.flow_time_norm
                loss = (time_weight * per_draw_total).mean()
            else:
                loss = per_draw_total.mean()
            flow_terms = {"flow_pos": per_draw.mean(), "flow_total": loss}
            if self.settings.pair_rel_weight > 0.0:
                flow_terms["flow_pair_rel"] = per_draw_rel.mean()
            self.last_objective_terms = {name: value.detach() for name, value in flow_terms.items()}
            self._record(flow_terms)
        if log_dict is not None and self.loss_buffer.record_loss(t, per_draw.detach(), epoch_id=log_dict["cur_epoch"]):
            log_dict.update({"denoiser_loss_per_level": self.loss_buffer.get_average_loss()})
        zero = loss.detach() * 0.0
        return loss, loss, zero, zero

    @torch.no_grad()
    def sample(self, x_data, num_trajs, return_all_states=False):
        """Ohne ``train_draws`` der alte Sampler. Sonst ``num_trajs`` unabhängige Rauschziehungen je Szene.

        Das Netz sieht wie im Training je Zeile genau eine Zukunft. Zeiten nach ``quantile_time_grid``.
        Die Bewertung ist für alle Ziehungen gleich (Nullen): Sie sind alle gleich wahrscheinlich.
        D2: Der Euler-Schritt steht hier ausgeschrieben, ohne Hilfsmethode mit ``no_grad`` oder
        ``inference_mode``, damit Erklärverfahren über ``sample.__wrapped__`` durch alle Schritte ableiten.
        Zustände und Rückgabe sind wie bei D1 min_max-Werte.
        """
        if not self.settings.train_draws:
            return super().sample(x_data, num_trajs, return_all_states)
        batch, agents = _past_from_batch(x_data).shape[:2]
        folded = fold_draws(x_data, batch, num_trajs)
        mask = _prediction_mask_from_batch(folded, batch * num_trajs, agents, self.device)
        y_t = _mask_agent_axis(torch.randn((batch * num_trajs, 1, agents, self.out_dim), device=self.device), mask)
        if self.cfg.t_schedule == "logit_normal":
            grid = quantile_time_grid(int(self.sampling_steps), float(self.cfg.logit_norm_mean),
                                      float(self.cfg.logit_norm_std))
        else:
            grid = torch.linspace(0.0, 1.0, int(self.sampling_steps) + 1, dtype=torch.float64)
        estimates, states = [], []
        for index in range(len(grid) - 1):
            t, dt = float(grid[index]), float(grid[index + 1] - grid[index])
            if not self.per_step_flow:
                y_t, estimate, _ = self.bwd_sample_t(y_t, t, dt, folded)
            else:
                batched_t = torch.full((batch * num_trajs,), t, device=self.device, dtype=torch.float)
                y_in = y_t * pad_t_like_x(self.get_input_scaling(batched_t), y_t) if self.cfg.fm_in_scaling else y_t
                model_out, _ = self.model(_mask_agent_axis(y_in, mask), batched_t, x_data=folded)
                estimate = _mask_agent_axis(self.fm_wrapper_func(y_t, batched_t, model_out), mask)
                velocity = self.predict_vel_from_data(self._minmax_to_step_scaled(estimate), y_t, batched_t)
                y_t = _mask_agent_axis(y_t + velocity * dt, mask)
            estimates.append(estimate)
            if return_all_states:
                states.append(_mask_agent_axis(self._step_scaled_to_minmax(y_t), mask) if self.per_step_flow else y_t)
        if self.per_step_flow:
            y_t = _mask_agent_axis(self._step_scaled_to_minmax(y_t), mask)

        def unfold(value):
            return value.reshape(batch, num_trajs, agents, self.out_dim)

        times = grid[:-1].to(device=self.device, dtype=torch.float32)
        score = torch.zeros((batch, num_trajs, agents), device=self.device)
        return (unfold(y_t), torch.stack([unfold(value) for value in estimates], dim=1), times,
                torch.stack([unfold(value) for value in states], dim=1) if return_all_states else [], score)

    def _record(self, terms) -> None:
        if not self.training:
            return
        self._train_calls += 1
        for name, value in terms.items():
            self._running.setdefault(name, []).append(float(value.detach()))
        if self._train_calls % LOG_EVERY:
            return
        means = {name: sum(values) / len(values) for name, values in self._running.items()}
        self._running = {}
        if self.tb_log is not None:
            for name, value in means.items():
                self.tb_log.add_scalar(f"train/objective_{name}", value, self._train_calls)
        if self.logger is not None and self._train_calls % TEXT_LOG_EVERY == 0:
            text = ", ".join(f"{name} {value:.4f}" for name, value in means.items())
            self.logger.info(f"Zielterme (Mittel der letzten {LOG_EVERY} Schritte, ungewichtet): {text}")


__all__ = ["CALIBRATED_TERMS", "ObjectiveFlowMatcher", "ObjectiveSettings", "TERMS", "flow_time_weight_norm",
           "fold_draws", "quantile_time_grid"]
