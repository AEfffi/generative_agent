from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .config import ModelConfig
from .data import Observation, fill_history, step_velocities
from .geometry import wall_features


@dataclass
class Decision:
    displacement: Tensor  # [B,A,2], metres
    weights: Tensor       # [B,receiver,sender], unnormalised distance * learned gate
    coefficients: Tensor  # normalised message weights, not motion percentages


class EgoPolicy(nn.Module):
    """Shared weights; own rolling-history encoder; no sender hidden states."""
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        h, p, m = config.hidden_dim, config.pair_dim, config.message_dim
        self.history_cell = nn.GRUCell(5, h)
        # "approach" gibt dem Paar-Netz zusätzlich die Zeit bis zum engsten Abstand und den Versatz dort.
        self.pair_extra = 3 if config.kernel == "approach" else 0
        # Beobachtete Bahn der Nachbarn: eigener Encoder über deren Schritte (verschiebungsunabhängig).
        self.observer_cell = nn.GRUCell(3, config.observer_dim) if config.neighbor_history else None
        seen = config.observer_dim if config.neighbor_history else 0
        # acht Punkte je Nachbar: (x, y, gültig), mit aufgefüllter Bahn dazu die Geschwindigkeit (vx, vy)
        seen += (5 if config.fill_history else 3) * config.past_frames if config.neighbor_track else 0
        self.pair = nn.Sequential(nn.Linear(h + 6 + self.pair_extra + seen, p), nn.ReLU())
        self.message = nn.Linear(p, m)
        self.score = nn.Linear(p, 1)
        self.head = nn.Sequential(nn.Linear(h + m + 12, h), nn.ReLU(), nn.Linear(h, 2))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, obs: Observation, gate: Tensor | None = None) -> Decision:
        cfg = self.config
        if obs.history.shape[2] != cfg.past_frames:
            raise ValueError("Wrong history window")
        valid = obs.valid & obs.agents[..., None]
        history = torch.where(valid[..., None], obs.history, 0.0)
        b, a, _, _ = history.shape
        hidden = history.new_zeros(b, a, cfg.hidden_dim)
        observed = history.new_zeros(b, a, cfg.observer_dim) if cfg.neighbor_history else None
        velocity = history.new_zeros(b, a, 2)
        known = torch.zeros_like(obs.agents)
        velocities = None
        if cfg.fill_history:
            # Lückenlose Bahn: vor dem ersten beobachteten Punkt steht die Person an dessen Stelle, Geschwindigkeit null.
            history = fill_history(history, valid)
            velocities = step_velocities(history, cfg.dt)
        # Bezugspunkt der eigenen Positionen: null (absolut) oder der eigene jetzige Punkt (relativ).
        origin = history[:, :, -1] if cfg.own_position == "relative" else torch.zeros_like(history[:, :, -1])
        for t in range(cfg.past_frames):
            if velocities is not None:
                velocity = velocities[:, :, t]
                # dritte Angabe: Ist dieser Punkt beobachtet? Alle acht Punkte gehen in den Encoder.
                flag, update = valid[..., t], obs.agents
                known = valid[..., t] & valid[..., t - 1] if t > 0 else known
            else:
                if t > 0:
                    known = valid[..., t] & valid[..., t - 1]
                    velocity = torch.where(known[..., None],
                                           (history[:, :, t] - history[:, :, t - 1]) / cfg.dt, 0.0)
                flag, update = known, valid[..., t]
            features = torch.cat(((history[:, :, t] - origin) / cfg.position_scale_m,
                                  velocity / cfg.velocity_scale_mps, flag[..., None].to(history.dtype)), -1)
            updated = self.history_cell(features.reshape(b * a, 5), hidden.reshape(b * a, -1)).reshape(b, a, -1)
            hidden = torch.where(update[..., None], updated, hidden)
            if observed is not None:  # nur Schritte und ihre Verfügbarkeit, keine absoluten Positionen
                seen = self.observer_cell(features[..., 2:].reshape(b * a, 3), observed.reshape(b * a, -1)).reshape(b, a, -1)
                observed = torch.where(update[..., None], seen, observed)
        position = history[:, :, -1]
        message = history.new_zeros(b, a, cfg.message_dim)
        weights = history.new_zeros(b, a, a)
        coefficients = weights
        if cfg.use_social:
            relative = position[:, None] - position[:, :, None]
            relative_v = velocity[:, None] - velocity[:, :, None]
            pair_features = torch.cat((relative / cfg.bandwidth_m, relative_v / cfg.velocity_scale_mps,
                known[:, :, None, None].expand(b, a, a, 1).to(history.dtype),
                known[:, None, :, None].expand(b, a, a, 1).to(history.dtype)), -1)
            kernel_offset = relative
            if cfg.kernel == "approach":
                # Zeit bis zum engsten Abstand bei gleichbleibender Bewegung, begrenzt auf [0, lookahead];
                # ohne bekannte Geschwindigkeit beider Personen bleibt es beim aktuellen Abstand.
                both = (known[:, :, None] & known[:, None, :])
                time = -(relative * relative_v).sum(-1) / relative_v.square().sum(-1).clamp_min(1e-6)
                time = torch.where(both, time.clamp(0.0, cfg.lookahead_s), torch.zeros_like(time))
                kernel_offset = relative + time[..., None] * relative_v
                pair_features = torch.cat((pair_features, time[..., None] / cfg.lookahead_s,
                                           kernel_offset / cfg.bandwidth_m), -1)
            own = hidden[:, :, None].expand(b, a, a, cfg.hidden_dim)
            if observed is not None:  # Bahn des Senders j, wie Empfänger i sie beobachtet
                pair_features = torch.cat((pair_features, observed[:, None].expand(b, a, a, cfg.observer_dim)), -1)
            if cfg.neighbor_track:
                # Bahn des Senders j relativ zur jetzigen Position des Empfängers i: [B,i,j,P,2], ungültige Punkte null.
                seen = valid[:, None].expand(b, a, a, cfg.past_frames)
                track = (history[:, None] - position[:, :, None, None]) / cfg.position_scale_m
                if velocities is None:
                    track = torch.where(seen[..., None], track, torch.zeros_like(track))
                    pair_features = torch.cat((pair_features, track.flatten(-2), seen.to(history.dtype)), -1)
                else:  # aufgefüllte Bahn: jeder Punkt hat Position und Geschwindigkeit; Füllplätze bleiben null
                    present = obs.agents[:, None, :, None, None]
                    motion = (velocities / cfg.velocity_scale_mps)[:, None].expand(b, a, a, cfg.past_frames, 2)
                    track = torch.where(present, track, torch.zeros_like(track))
                    pair_features = torch.cat((pair_features, track.flatten(-2), motion.flatten(-2),
                                               seen.to(history.dtype)), -1)
            pair = self.pair(torch.cat((own, pair_features), -1))
            pair_valid = obs.agents[:, :, None] & obs.agents[:, None, :]
            pair_valid = pair_valid & ~torch.eye(a, dtype=torch.bool, device=history.device)[None]
            weights = torch.exp(-0.5 * kernel_offset.square().sum(-1) / cfg.bandwidth_m**2)
            weights = weights * torch.sigmoid(self.score(pair).squeeze(-1)) * pair_valid
            coefficients = weights / (1 + weights.sum(-1, keepdim=True))
            effective = coefficients
            if gate is not None:
                if gate.shape != weights.shape:
                    raise ValueError("Gate must be [B,receiver,sender]")
                if not torch.isfinite(gate).all() or ((gate < 0) | (gate > 1)).any():
                    raise ValueError("Gate must be finite in [0,1]")
                effective = coefficients * gate  # original denominator remains fixed
            message = (effective[..., None] * self.message(pair)).sum(2)
        walls = wall_features(position, obs.walls, cfg.position_scale_m) if cfg.use_walls else history.new_zeros(b, a, 12)
        residual = self.head(torch.cat((hidden, message, walls), -1))
        displacement = torch.where(obs.agents[..., None], velocity * cfg.dt + residual, 0.0)
        return Decision(displacement, weights, coefficients)
