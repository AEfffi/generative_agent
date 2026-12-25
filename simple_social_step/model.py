"""Deterministische Social-GRU: genau eine naechste Bewegung pro Modellschritt.

Projektspezifische, kleine rekurrente Architektur mit explizitem
Nachbaraustausch -- angelehnt an die bekannte Social-LSTM/-GRU-Idee, aber keine
unveraenderte Reproduktion eines bestimmten Papers.

Ablauf einer Vorhersage (alle Groessen in Metern bzw. m/s)::

    Vergangenheit (8 Punkte) --History-GRU--> Zustand h_i am Anker
    fuer h = 1 .. 12:
        alle Personen lesen denselben Szenenzustand (Position, Geschwindigkeit, h)
        Nachricht j->i = MLP(x_j - x_i, v_j - v_i, h_j, h_i) * exp(-d_ij^2 / 2b^2)
        Schrittzelle (GRU) aus eigenem Zustand + aggregierter Nachricht
        Kopf -> Verschiebung [B,A,2];  neue Position = alte Position + Verschiebung
        erst danach werden alle Personen gemeinsam aktualisiert

Im freien Rollout werden ausschliesslich eigene Vorhersagen zurueckgefuehrt.
Die Hidden States werden einmal aus der Vergangenheit initialisiert und dann
ueber alle zwoelf Schritte weitergetragen.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import torch
from torch import nn


@dataclass(frozen=True)
class SocialGRUConfig:
    hidden_dim: int = 64
    pair_hidden_dim: int = 64
    message_dim: int = 32
    bandwidth_m: float = 1.5
    dt: float = 0.4
    output_mode: str = "velocity_residual"
    use_social: bool = True
    # Gelerntes, glattes Paargewicht a_ij = sigmoid(MLP(Paar)) zusaetzlich zum
    # Distanzgewicht (Gegenstueck zur MoFlow-Attention, kein hartes Top-k).
    pair_gate: bool = False

    @classmethod
    def from_dict(cls, values: dict[str, Any], dt: float | None = None) -> "SocialGRUConfig":
        known = {key: values[key] for key in values if key in cls.__annotations__}
        if dt is not None:
            known["dt"] = float(dt)
        return cls(**known)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SceneState:
    """Vollstaendiger Modellzustand zwischen zwei physischen Schritten.

    ``step`` zaehlt die bereits ausgefuehrten Zukunftsschritte (0 = Anker).
    """

    position: torch.Tensor  # [B,A,2]
    velocity: torch.Tensor  # [B,A,2], 0 wo unbekannt
    velocity_known: torch.Tensor  # [B,A] bool
    hidden: torch.Tensor  # [B,A,H]
    step: int = 0

    def clone(self) -> "SceneState":
        return SceneState(
            position=self.position.clone(),
            velocity=self.velocity.clone(),
            velocity_known=self.velocity_known.clone(),
            hidden=self.hidden.clone(),
            step=int(self.step),
        )


@dataclass
class StepOutput:
    state: SceneState
    displacement: torch.Tensor  # [B,A,2] Verschiebung dieses Schritts
    message: torch.Tensor  # [B,A,M] aggregierte Nachbarnachricht
    pair_weight: torch.Tensor | None = None  # [B,i,j] Distanzgewicht (nur Trace)
    pair_message: torch.Tensor | None = None  # [B,i,j,M] (nur Trace)


@dataclass
class RolloutOutput:
    positions: torch.Tensor  # [B,A,H,2]
    displacements: torch.Tensor  # [B,A,H,2]
    final_state: SceneState
    trace: list[dict[str, Any]] = field(default_factory=list)


def edge_gate(
    batch_size: int,
    num_agents: int,
    batch_index: int,
    receiver: int,
    sender: int,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Gate [B,i,j] mit einer einzigen abgeschalteten Kante sender -> receiver."""
    if receiver == sender:
        raise ValueError("Eine Selbstkante gibt es nicht; receiver != sender.")
    gate = torch.ones((batch_size, num_agents, num_agents), device=device, dtype=dtype)
    gate[batch_index, receiver, sender] = 0.0
    return gate


class SocialGRU(nn.Module):
    """Kleine Social-GRU mit gerichtetem Nachbarnachrichten-Austausch."""

    FEATURE_DIM = 5  # x, y (normiert), vx, vy (normiert, 0 wenn unbekannt), bekannt

    def __init__(self, config: SocialGRUConfig, normalization: dict[str, Any]):
        super().__init__()
        if config.output_mode not in {"velocity_residual", "displacement"}:
            raise ValueError(f"unbekannter output_mode: {config.output_mode}")
        if config.bandwidth_m <= 0 or config.dt <= 0:
            raise ValueError("bandwidth_m und dt muessen > 0 sein")
        self.config = config
        self.normalization = dict(normalization)

        def _buffer(name: str, low: str, high: str) -> None:
            low_value = torch.as_tensor(normalization[low], dtype=torch.float32)
            high_value = torch.as_tensor(normalization[high], dtype=torch.float32)
            center = 0.5 * (high_value + low_value)
            half = (0.5 * (high_value - low_value)).clamp_min(1e-3)
            self.register_buffer(f"{name}_center", center)
            self.register_buffer(f"{name}_half", half)

        # Dieselbe Min-Max-auf-[-1,1]-Abbildung wie der MoFlow-Loader, aus der
        # Statistik des Trainingssplits; als Buffer Teil des Checkpoints.
        _buffer("position", "position_min", "position_max")
        _buffer("velocity", "velocity_min", "velocity_max")

        hidden = int(config.hidden_dim)
        pair_hidden = int(config.pair_hidden_dim)
        message = int(config.message_dim)
        self.initial_hidden = nn.Parameter(torch.zeros(hidden))
        self.history_cell = nn.GRUCell(self.FEATURE_DIM, hidden)

        # Erste Schicht des Nachrichten-MLP, exakt zerlegt in einen Paar-Anteil
        # (relative Geometrie) und je einen Anteil fuer Sender- und
        # Empfaenger-Zustand. Spart den [B,A,A,2H]-Eingangstensor.
        self.pair_geometry = nn.Linear(6, pair_hidden)
        self.pair_sender = nn.Linear(hidden, pair_hidden, bias=False)
        self.pair_receiver = nn.Linear(hidden, pair_hidden, bias=False)
        self.pair_output = nn.Sequential(nn.SiLU(), nn.Linear(pair_hidden, message))
        if config.pair_gate:
            self.pair_score = nn.Linear(pair_hidden, 1)

        self.step_cell = nn.GRUCell(self.FEATURE_DIM + message, hidden)
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2),
        )
        # Ungelernt: Korrektur 0. Mit velocity_residual ist das Startmodell damit
        # exakt Constant Velocity, mit displacement exakt Stillstand.
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    # ------------------------------------------------------------------ #
    # Merkmale
    # ------------------------------------------------------------------ #
    def agent_features(
        self,
        position: torch.Tensor,
        velocity: torch.Tensor,
        velocity_known: torch.Tensor,
    ) -> torch.Tensor:
        """Eigene Merkmale je Person, differenzierbar aus Rohpositionen."""
        known = velocity_known.to(position.dtype)[..., None]
        position_n = (position - self.position_center) / self.position_half
        velocity_n = (velocity - self.velocity_center) / self.velocity_half * known
        return torch.cat((position_n, velocity_n, known), dim=-1)

    # ------------------------------------------------------------------ #
    # Vergangenheit
    # ------------------------------------------------------------------ #
    def encode_history(
        self,
        past_position: torch.Tensor,
        past_valid: torch.Tensor,
        agent_mask: torch.Tensor,
    ) -> SceneState:
        """Maskierte History-GRU; ungueltige Zeitpunkte lassen h unveraendert.

        Geschwindigkeit an Zeitpunkt t nur, wenn t-1 und t beobachtet sind;
        ein einzelner gueltiger Punkt heisst *unbekannte* Geschwindigkeit,
        nicht Stillstand.
        """
        batch_size, num_agents, past_frames, _ = past_position.shape
        valid = past_valid.bool() & agent_mask.bool()[..., None]
        zeros = torch.zeros_like(past_position)
        position = torch.where(valid[..., None], past_position, zeros)
        dt = float(self.config.dt)

        hidden = self.initial_hidden.expand(batch_size, num_agents, -1)
        velocity = position.new_zeros((batch_size, num_agents, 2))
        known = torch.zeros((batch_size, num_agents), dtype=torch.bool, device=position.device)
        for t in range(past_frames):
            current = position[:, :, t]
            current_valid = valid[:, :, t]
            if t > 0:
                known = current_valid & valid[:, :, t - 1]
                velocity = torch.where(
                    known[..., None],
                    (current - position[:, :, t - 1]) / dt,
                    torch.zeros_like(current),
                )
            features = self.agent_features(current, velocity, known)
            updated = self.history_cell(
                features.reshape(batch_size * num_agents, -1),
                hidden.reshape(batch_size * num_agents, -1),
            ).reshape(batch_size, num_agents, -1)
            hidden = torch.where(current_valid[..., None], updated, hidden)

        anchor_valid = valid[:, :, -1]
        return SceneState(
            position=position[:, :, -1],
            velocity=torch.where(anchor_valid[..., None], velocity, torch.zeros_like(velocity)),
            velocity_known=known & anchor_valid,
            hidden=hidden,
            step=0,
        )

    # ------------------------------------------------------------------ #
    # Nachbarnachrichten
    # ------------------------------------------------------------------ #
    def social_message(
        self,
        state: SceneState,
        agent_mask: torch.Tensor,
        gate: torch.Tensor | None = None,
        return_pairs: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Aggregierte Nachricht je Empfaenger i ueber gueltige Sender j != i.

        ``message_i = sum_j g_ij * w_ij * m_ij / (1 + sum_j w_ij)``

        ``w_ij`` ist ein glattes Gauss-Distanzgewicht (Bandbreite in Metern),
        mit ``pair_gate`` multipliziert mit einem gelernten Paargewicht
        ``sigmoid(score_ij)``; ``g_ij`` ist das Eingriffs-Gate (Standard 1). Der Nenner wird *vor* dem
        Gate gebildet und bleibt beim Eingriff fest, damit das Abschalten einer
        Kante keine anderen Nachrichten durch Renormalisierung veraendert. Der
        eigene Zustand laeuft nicht ueber diesen Pfad (keine Selbstkante).
        """
        batch_size, num_agents, _ = state.position.shape
        message_dim = int(self.config.message_dim)
        if not self.config.use_social:
            empty = state.position.new_zeros((batch_size, num_agents, message_dim))
            return empty, None, None

        mask = agent_mask.bool()
        position = state.position
        known = state.velocity_known.bool() & mask
        velocity = torch.where(known[..., None], state.velocity, torch.zeros_like(state.velocity))

        # [B,i,j,2]: Sicht des Empfaengers i auf den Sender j.
        relative_position = position[:, None, :, :] - position[:, :, None, :]
        relative_velocity = velocity[:, None, :, :] - velocity[:, :, None, :]
        distance_sq = (relative_position**2).sum(dim=-1)

        eye = torch.eye(num_agents, dtype=torch.bool, device=position.device)
        pair_valid = mask[:, :, None] & mask[:, None, :] & ~eye
        bandwidth = float(self.config.bandwidth_m)
        weight = torch.exp(-0.5 * distance_sq / bandwidth**2) * pair_valid.to(position.dtype)

        known_float = known.to(position.dtype)
        geometry = torch.cat(
            (
                relative_position / bandwidth,
                relative_velocity / self.velocity_half,
                known_float[:, None, :, None].expand(-1, num_agents, -1, -1),
                known_float[:, :, None, None].expand(-1, -1, num_agents, -1),
            ),
            dim=-1,
        )
        pre_activation = (
            self.pair_geometry(geometry)
            + self.pair_sender(state.hidden)[:, None, :, :]
            + self.pair_receiver(state.hidden)[:, :, None, :]
        )
        activated = self.pair_output[0](pre_activation)
        pair_message = self.pair_output[1](activated)  # [B,i,j,M]
        if self.config.pair_gate:
            weight = weight * torch.sigmoid(self.pair_score(activated)[..., 0])

        denominator = 1.0 + weight.sum(dim=-1, keepdim=True)  # fest, vor dem Gate
        effective = weight if gate is None else weight * gate.to(weight.dtype)
        message = (effective[..., None] * pair_message).sum(dim=2) / denominator
        message = message * mask[..., None].to(message.dtype)
        if return_pairs:
            return message, weight, pair_message
        return message, None, None

    # ------------------------------------------------------------------ #
    # Ein physischer Schritt
    # ------------------------------------------------------------------ #
    def step(
        self,
        state: SceneState,
        agent_mask: torch.Tensor,
        gate: torch.Tensor | None = None,
        return_pairs: bool = False,
    ) -> StepOutput:
        """Simultanes Update: alle lesen ``state``, dann gemeinsamer neuer Zustand."""
        batch_size, num_agents, _ = state.position.shape
        mask = agent_mask.bool()
        features = self.agent_features(state.position, state.velocity, state.velocity_known)
        message, weight, pair_message = self.social_message(
            state, mask, gate=gate, return_pairs=return_pairs
        )
        cell_input = torch.cat((features, message), dim=-1)
        updated = self.step_cell(
            cell_input.reshape(batch_size * num_agents, -1),
            state.hidden.reshape(batch_size * num_agents, -1),
        ).reshape(batch_size, num_agents, -1)
        hidden = torch.where(mask[..., None], updated, state.hidden)

        correction = self.head(hidden)
        if self.config.output_mode == "velocity_residual":
            known = state.velocity_known.bool()[..., None]
            prior = torch.where(known, state.velocity, torch.zeros_like(state.velocity))
            displacement = prior * float(self.config.dt) + correction
        else:
            displacement = correction
        displacement = displacement * mask[..., None].to(displacement.dtype)

        new_state = SceneState(
            position=state.position + displacement,
            velocity=displacement / float(self.config.dt),
            velocity_known=mask.clone(),
            hidden=hidden,
            step=int(state.step) + 1,
        )
        return StepOutput(
            state=new_state,
            displacement=displacement,
            message=message,
            pair_weight=weight,
            pair_message=pair_message,
        )

    # ------------------------------------------------------------------ #
    # Freier Rollout
    # ------------------------------------------------------------------ #
    def continue_rollout(
        self,
        state: SceneState,
        agent_mask: torch.Tensor,
        horizon: int,
        gates: dict[int, torch.Tensor] | None = None,
        return_trace: bool = False,
        trace_pairs: bool = False,
        teacher_position: torch.Tensor | None = None,
        teacher_valid: torch.Tensor | None = None,
    ) -> RolloutOutput:
        """Von ``state`` bis einschliesslich Schritt ``horizon`` weiterlaufen.

        ``gates[h]`` (h 1-basiert: Schritt h erzeugt die Position bei h*dt)
        wird nur in genau diesem Schritt angewendet.

        ``teacher_position``/``teacher_valid`` ([B,A,F,2]/[B,A,F]) sind
        ausschliesslich fuer die getrennt gekennzeichnete One-Step-Oracle-
        Diagnose gedacht: dann wird nach jedem Schritt die echte Position
        eingesetzt, wo sie beobachtet ist. Im freien Rollout bleiben beide None.
        """
        positions: list[torch.Tensor] = []
        displacements: list[torch.Tensor] = []
        trace: list[dict[str, Any]] = []
        mask = agent_mask.bool()
        dt = float(self.config.dt)
        while state.step < int(horizon):
            physical_step = int(state.step) + 1
            gate = None if gates is None else gates.get(physical_step)
            output = self.step(state, mask, gate=gate, return_pairs=trace_pairs)
            next_state = output.state
            # Ausgegeben wird immer die eigene Vorhersage dieses Schritts; bei der
            # Oracle-Diagnose wird erst *danach* die echte Position eingesetzt.
            predicted_position = next_state.position
            if teacher_position is not None:
                index = physical_step - 1
                use_truth = teacher_valid[:, :, index].bool() & mask
                truth = teacher_position[:, :, index]
                corrected = torch.where(use_truth[..., None], truth, next_state.position)
                next_state = SceneState(
                    position=corrected,
                    velocity=(corrected - state.position) / dt,
                    velocity_known=next_state.velocity_known,
                    hidden=next_state.hidden,
                    step=next_state.step,
                )
            if return_trace:
                trace.append(
                    {
                        "step": physical_step,
                        "position_in": state.position,
                        "velocity_in": state.velocity,
                        "velocity_known_in": state.velocity_known,
                        "hidden_in": state.hidden,
                        "message": output.message,
                        "displacement": output.displacement,
                        "hidden_out": next_state.hidden,
                        "position_out": next_state.position,
                        "pair_weight": output.pair_weight,
                        "pair_message": output.pair_message,
                    }
                )
            positions.append(predicted_position)
            displacements.append(output.displacement)
            state = next_state
        if positions:
            stacked_positions = torch.stack(positions, dim=2)
            stacked_displacements = torch.stack(displacements, dim=2)
        else:
            shape = (*state.position.shape[:2], 0, 2)
            stacked_positions = state.position.new_zeros(shape)
            stacked_displacements = state.position.new_zeros(shape)
        return RolloutOutput(
            positions=stacked_positions,
            displacements=stacked_displacements,
            final_state=state,
            trace=trace,
        )

    def rollout(
        self,
        past_position: torch.Tensor,
        past_valid: torch.Tensor,
        agent_mask: torch.Tensor,
        horizon: int = 12,
        gates: dict[int, torch.Tensor] | None = None,
        return_trace: bool = False,
        trace_pairs: bool = False,
        teacher_position: torch.Tensor | None = None,
        teacher_valid: torch.Tensor | None = None,
    ) -> RolloutOutput:
        """Beobachtung verarbeiten und frei bis ``horizon`` vorhersagen.

        Braucht keinerlei Zukunftstensoren. Die Personenmenge kommt allein vom
        Startanker (``agent_mask``); niemand wird spaeter hinzugefuegt oder
        entfernt.
        """
        state = self.encode_history(past_position, past_valid, agent_mask)
        return self.continue_rollout(
            state,
            agent_mask,
            horizon,
            gates=gates,
            return_trace=return_trace,
            trace_pairs=trace_pairs,
            teacher_position=teacher_position,
            teacher_valid=teacher_valid,
        )

    def forward(self, inputs, horizon: int = 12) -> torch.Tensor:  # pragma: no cover - Komfort
        return self.rollout(
            inputs.past_position, inputs.past_valid, inputs.agent_mask, horizon=horizon
        ).positions


def constant_velocity(
    past_position: torch.Tensor,
    past_valid: torch.Tensor,
    agent_mask: torch.Tensor,
    horizon: int = 12,
    dt: float = 0.4,
) -> torch.Tensor:
    """Constant-Velocity-Referenz aus den letzten beiden beobachteten Punkten.

    Identisch mit der kausalen Auffuellung des Loaders: unbekannte
    Geschwindigkeit (nur ein Punkt) wird hier als Stillstand extrapoliert.
    """
    valid = past_valid.bool() & agent_mask.bool()[..., None]
    known = valid[:, :, -1] & valid[:, :, -2]
    anchor = past_position[:, :, -1]
    velocity = torch.where(
        known[..., None],
        (past_position[:, :, -1] - past_position[:, :, -2]) / float(dt),
        torch.zeros_like(anchor),
    )
    steps = torch.arange(1, int(horizon) + 1, device=anchor.device, dtype=anchor.dtype)
    positions = anchor[:, :, None] + steps[None, None, :, None] * float(dt) * velocity[:, :, None]
    return positions * agent_mask.bool()[..., None, None].to(positions.dtype)


def build_model(
    model_settings: dict[str, Any],
    normalization: dict[str, Any],
    dt: float,
) -> SocialGRU:
    return SocialGRU(SocialGRUConfig.from_dict(model_settings, dt=dt), normalization)
