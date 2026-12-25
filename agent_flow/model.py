"""Kern und Köpfe des Ego-Agenten (Bauplan B2 und B3).

Kern ``transformer`` (V1, V2):

1. **Token je Person** aus ihren 8 × 6 MoFlow-Werten: linear ohne Bias wie ``SocialTransformer.encode_past``, dazu
   ein kleines MLP. Ein Token hängt nur von der sichtbaren Bahn dieser einen Person ab.
2. **Nur die Zielperson fragt.** Zwei Schichten Attention (Pre-LN): Die Anfrage startet beim eigenen Token,
   Schlüssel und Werte sind die Tokens aller Personen der Kohorte einschließlich der Zielperson selbst. Die Tokens
   werden über die Schichten nicht gemischt; nur die Anfrage der Zielperson ändert sich.
3. **Zuschlag zum Logit** je Kopf: Gauß-Kern −d²/(2·b_h²) mit einer eigenen, gelernten Breite b_h je Kopf, Start
   b_h = 6 m wie bei der Policy (b_h = 6 m · exp(s_h), s_h = 0 am Start und auf [−2, 2] begrenzt; Weight Decay zieht
   s_h zurück zum 6-m-Start). Dazu die drei Annäherungsgrößen des D1-Decoders (Annäherungstempo, Zeit bis zur
   größten Annäherung bis 4,8 s, kleinster Abstand) mit den Startgewichten von D1 (0,5; −0,25; −0,5), gelernt, ohne
   Bias (er fiele in der Softmax heraus). Dazu ein Term, in dem die Anfrage die relative Lage und Geschwindigkeit
   gewichtet (relative Schlüssel nach Shaw et al. 2018, als lineare Form); er startet mit Gewicht und Bias null,
   also genau auf Kern und D1-Größen, und lernt ab dem ersten Schritt.
4. **Nachricht:** Wert des Tokens plus eine lineare Abbildung der relativen Lage und Geschwindigkeit aus Sicht der
   Zielperson (wie im Paarnetz der Policy). Gerechnet aus dem jetzigen Punkt und der letzten Geschwindigkeit.

Kern ``policy`` (V3, wahlweise): der Kern der eingefrorenen Policy ``ego_all`` (GRU, Paarnetz, Wände), neu
trainiert. Seine Merkmale vor dem Policy-Kopf holt ein Forward-Hook; der Policy-Code bleibt unverändert.

Köpfe: ``flow`` schätzt x̂₁ aus (Anfrage, eigene Geschwindigkeit, x_t, t); ``fixed`` gibt die Korrektur r in Metern
aus, Δp = v·Δt + r, wie die Policy. Beide letzten Schichten starten mit Nullen: Am Anfang geht jede Person mit
konstanter Geschwindigkeit.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn

from agent_based_pedestrians.data import Observation

from .features import CHANNELS, anchor_state, normalize

CORES = ("transformer", "policy")
HEADS = ("flow", "fixed")
APPROACH_START = (0.5, -0.25, -0.5)  # Startgewichte von D1 (joint_autoregressive_decoder.py, ttc_pair_bias)


@dataclass(frozen=True)
class AgentFlowConfig:
    past_frames: int = 8
    dt: float = 0.4
    core: str = "transformer"
    head: str = "flow"
    width: int = 64          # Breite der Tokens und der Anfrage
    heads: int = 4
    layers: int = 2
    dropout: float = 0.1
    head_width: int = 64     # Breite des kleinen Kopfs (Flow und fest gleich groß)
    head_blocks: int = 2
    time_frequencies: int = 4    # t dazu sin/cos von π, 2π, 4π, 8π · t: höchstens 4 Perioden auf [0, 1]
    bandwidth_m: float = 6.0     # Gauß-Kern und Lageskala wie Policy ego_all
    lookahead_s: float = 4.8     # wie D1 (ttc_horizon) und Policy
    velocity_scale_mps: float = 1.0               # aus train (scenes.measure_scales)
    residual_rms_m: tuple = (1.0, 1.0)            # Streuung der Ein-Schritt-Abweichung r je Achse, aus train
    feature_min: tuple = (-1.0,) * CHANNELS       # MoFlow past_traj_min aus train
    feature_max: tuple = (1.0,) * CHANNELS        # MoFlow past_traj_max aus train
    policy: dict | None = None                    # nur core="policy": ModelConfig der Policy

    def __post_init__(self):
        for name in ("residual_rms_m", "feature_min", "feature_max"):
            object.__setattr__(self, name, tuple(float(value) for value in getattr(self, name)))
        if self.core not in CORES or self.head not in HEADS:
            raise ValueError(f"core muss {CORES}, head muss {HEADS} sein")
        if self.width % self.heads:
            raise ValueError("width muss durch heads teilbar sein")
        if len(self.residual_rms_m) != 2 or min(self.residual_rms_m) <= 0:
            raise ValueError("residual_rms_m braucht zwei positive Werte")
        if len(self.feature_min) != CHANNELS or len(self.feature_max) != CHANNELS:
            raise ValueError("Je sechs Min-Max-Werte")
        if min(self.dt, self.bandwidth_m, self.lookahead_s, self.velocity_scale_mps) <= 0:
            raise ValueError("Zeit und Skalen müssen positiv sein")
        if (self.core == "policy") != (self.policy is not None):
            raise ValueError("Die Policy-Konfiguration gehört genau zum Kern 'policy'")

    def to_dict(self) -> dict:
        return asdict(self)


def pair_geometry(position: Tensor, velocity: Tensor, config: AgentFlowConfig):
    """Paargrößen aus Sicht des Empfängers i (Achse 1) für jeden Sender j (Achse 2), wie im D1-Decoder.

    Rückgabe: relative Lage und Geschwindigkeit ``[B,i,j,4]`` (geteilt durch b und die Geschwindigkeitsskala),
    Annäherungsgrößen ``[B,i,j,3]`` (Annäherungstempo in m/s, Zeit bis zur größten Annäherung / 4,8 s, kleinster
    Abstand in m) und das Abstandsquadrat ``[B,i,j]`` in m² für den Gauß-Kern jedes Kopfs.
    """
    relative = position[:, None, :] - position[:, :, None]       # p_j − p_i
    relative_v = velocity[:, None, :] - velocity[:, :, None]     # v_j − v_i
    squared = relative.square().sum(-1)
    distance = (squared + 1e-12).sqrt()
    approach = -(relative * relative_v).sum(-1)
    time = (approach / relative_v.square().sum(-1).clamp_min(1e-6)).clamp(0.0, config.lookahead_s)
    closest = ((relative + time[..., None] * relative_v).square().sum(-1) + 1e-12).sqrt()
    closing = approach / distance.clamp_min(1e-6)
    geometry = torch.cat((relative / config.bandwidth_m, relative_v / config.velocity_scale_mps), -1)
    approach_features = torch.stack((closing, time / config.lookahead_s, closest), -1)
    return geometry, approach_features, squared


class EgoAttention(nn.Module):
    """Eine Schicht: Die Anfrage der Zielperson liest die Tokens der Kohorte (Pre-LN, dann Feed-Forward)."""

    def __init__(self, config: AgentFlowConfig):
        super().__init__()
        d, h = config.width, config.heads
        self.heads, self.head_dim = h, d // h
        self.norm_query = nn.LayerNorm(d)
        self.norm_token = nn.LayerNorm(d)
        self.query = nn.Linear(d, d)
        self.key = nn.Linear(d, d)
        self.value = nn.Linear(d, d)
        self.bandwidth_m = config.bandwidth_m
        self.log_scale = nn.Parameter(torch.zeros(h))                   # Kernbreite je Kopf: 6 m · exp(s_h)
        self.relative_key = nn.Linear(d, h * 4)                         # Gewicht der relativen Lage je Kopf
        nn.init.zeros_(self.relative_key.weight)                        # Start genau auf Kern und D1-Größen
        nn.init.zeros_(self.relative_key.bias)
        self.relative_value = nn.Parameter(torch.zeros(h, 4, d // h))   # relative Lage in der Nachricht
        nn.init.normal_(self.relative_value, std=0.02)
        self.approach = nn.Linear(3, h, bias=False)                     # ein Bias fiele in der Softmax heraus
        with torch.no_grad():
            self.approach.weight.copy_(torch.tensor(APPROACH_START).expand(h, 3))
        self.out = nn.Linear(d, d)
        self.feed_forward = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(config.dropout),
                                          nn.Linear(2 * d, d))
        self.dropout = nn.Dropout(config.dropout)

    def bandwidths(self) -> Tensor:
        """Kernbreite je Kopf in Metern, ``[H]``."""
        return self.bandwidth_m * torch.exp(self.log_scale.clamp(-2.0, 2.0))

    def forward(self, query: Tensor, token: Tensor, geometry: Tensor, approach: Tensor, squared: Tensor,
                key_valid: Tensor) -> tuple[Tensor, Tensor]:
        b, a, d = query.shape
        h, k = self.heads, self.head_dim
        normed = self.norm_query(query)
        tokens = self.norm_token(token)
        q = self.query(normed).view(b, a, h, k)
        key = self.key(tokens).view(b, a, h, k)
        value = self.value(tokens).view(b, a, h, k)
        logits = torch.einsum("bihk,bjhk->bhij", q, key) / math.sqrt(k)
        logits = logits + torch.einsum("bihg,bijg->bhij", self.relative_key(normed).view(b, a, h, 4), geometry)
        kernel = -0.5 * squared[:, None] / self.bandwidths()[None, :, None, None].square()
        logits = logits + self.approach(approach).permute(0, 3, 1, 2) + kernel
        logits = logits.masked_fill(~key_valid[:, None], float("-inf"))
        weights = torch.softmax(logits, -1)  # die Zielperson selbst ist immer gültig: keine leere Zeile
        attended = self.dropout(weights)
        message = torch.einsum("bhij,bjhk->bihk", attended, value)
        relative = torch.einsum("bhij,bijg->bihg", attended, geometry)
        message = message + torch.einsum("bihg,hgk->bihk", relative, self.relative_value)
        query = query + self.dropout(self.out(message.reshape(b, a, d)))
        return query + self.dropout(self.feed_forward(query)), weights


class EgoTransformer(nn.Module):
    """Leichter Ego-Transformer: Tokens je Person, nur die Zielperson fragt."""

    def __init__(self, config: AgentFlowConfig):
        super().__init__()
        self.config = config
        d = config.width
        self.encode_past = nn.Linear(CHANNELS * config.past_frames, d, bias=False)  # wie SocialTransformer
        self.token_mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.layers = nn.ModuleList(EgoAttention(config) for _ in range(config.layers))
        self.norm = nn.LayerNorm(d)

    def forward(self, features: Tensor, position: Tensor, velocity: Tensor, agents: Tensor):
        """``features`` ``[B,A,P,6]`` normiert; Rückgabe Anfrage ``[B,A,d]`` und Gewichte je Schicht ``[B,H,i,j]``."""
        token = self.encode_past(features.flatten(-2))  # (p d) wie rearrange 'b a p d -> b a (p d)'
        token = token + self.token_mlp(token)
        token = token.masked_fill(~agents[..., None], 0)
        geometry, approach, squared = pair_geometry(position, velocity, self.config)
        eye = torch.eye(agents.shape[1], dtype=torch.bool, device=agents.device)
        key_valid = agents[:, None, :] | eye[None]
        query, weights = token, []
        for layer in self.layers:
            query, attention = layer(query, token, geometry, approach, squared, key_valid)
            weights.append(attention)
        return self.norm(query), weights


class PolicyCore(nn.Module):
    """V3: Kern der Policy ``ego_all``, neu trainiert; Merkmale vor ihrem Kopf über einen Forward-Hook."""

    def __init__(self, policy_config: dict):
        super().__init__()
        from agent_based_pedestrians.config import ModelConfig
        from agent_based_pedestrians.model import EgoPolicy

        self.policy = EgoPolicy(ModelConfig(**policy_config))
        self.policy.head.requires_grad_(False)  # wird gerechnet, aber nicht benutzt
        self._captured: Tensor | None = None
        self.policy.head.register_forward_pre_hook(self._capture)
        self.width = self.policy.head[0].in_features

    def _capture(self, module, inputs):
        self._captured = inputs[0]

    def forward(self, obs: Observation) -> Tensor:
        self._captured = None
        self.policy(obs)
        captured, self._captured = self._captured, None
        if captured is None:
            raise RuntimeError("Der Hook am Policy-Kopf hat nichts geliefert")
        return captured


class ResidualMLP(nn.Module):
    """Kleiner Kopf: Eingang, Residualblöcke (Pre-LN, SiLU), Ausgang mit Nullstart."""

    def __init__(self, inputs: int, width: int, blocks: int, outputs: int = 2):
        super().__init__()
        self.inp = nn.Linear(inputs, width)
        self.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(),
                                                  nn.Linear(width, width)) for _ in range(blocks))
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, outputs)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, values: Tensor) -> Tensor:
        hidden = self.inp(values)
        for block in self.blocks:
            hidden = hidden + block(hidden)
        return self.out(torch.nn.functional.silu(self.norm(hidden)))


@dataclass
class Context:
    """Was der Kopf je Person bekommt: Bedingung ``[B,A,c]``, letzte Geschwindigkeit (m/s), Kohorte."""
    condition: Tensor
    velocity: Tensor
    agents: Tensor
    weights: list


class EgoAgentFlow(nn.Module):
    def __init__(self, config: AgentFlowConfig):
        super().__init__()
        self.config = config
        if config.core == "transformer":
            self.core = EgoTransformer(config)
            width = config.width
        else:
            self.core = PolicyCore(config.policy)
            width = self.core.width
        self.register_buffer("feature_min", torch.tensor(config.feature_min, dtype=torch.float32))
        self.register_buffer("feature_max", torch.tensor(config.feature_max, dtype=torch.float32))
        self.register_buffer("residual_rms", torch.tensor(config.residual_rms_m, dtype=torch.float32))
        condition = width + 2
        inputs = condition + (2 + 1 + 2 * config.time_frequencies if config.head == "flow" else 0)
        self.head = ResidualMLP(inputs, config.head_width, config.head_blocks)
        self.register_buffer("frequencies", math.pi * 2.0 ** torch.arange(config.time_frequencies, dtype=torch.float32))

    def context(self, obs: Observation) -> Context:
        cfg = self.config
        if obs.history.shape[2] != cfg.past_frames:
            raise ValueError("Falsches Vergangenheitsfenster")
        raw, position, velocity = anchor_state(obs.history, obs.valid, obs.agents, cfg.dt)
        if cfg.core == "transformer":
            features = normalize(raw, obs.valid, obs.agents, self.feature_min, self.feature_max)
            query, weights = self.core(features, position, velocity, obs.agents)
        else:
            query, weights = self.core(obs), []
        condition = torch.cat((query, velocity / cfg.velocity_scale_mps), -1)
        return Context(condition, velocity, obs.agents, weights)

    def time_features(self, t: Tensor) -> Tensor:
        angles = t[..., None] * self.frequencies
        return torch.cat((t[..., None], angles.sin(), angles.cos()), -1)

    def estimate(self, condition: Tensor, x_t: Tensor, t: Tensor) -> Tensor:
        """x̂₁ in Streuungseinheiten; ``condition`` ``[...,c]``, ``x_t`` ``[...,M,2]``, ``t`` ``[...,M]``."""
        if self.config.head != "flow":
            raise RuntimeError("Nur der Flow-Kopf schätzt x̂₁")
        expanded = condition[..., None, :].expand(*x_t.shape[:-1], condition.shape[-1])
        return self.head(torch.cat((expanded, x_t, self.time_features(t)), -1))

    def fixed_residual(self, condition: Tensor) -> Tensor:
        """Korrektur r in Metern (fester Kopf, wie die Policy)."""
        if self.config.head != "fixed":
            raise RuntimeError("Nur der feste Kopf gibt r direkt aus")
        return self.head(condition)


def count_parameters(model: nn.Module) -> dict:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    core = sum(p.numel() for p in model.core.parameters() if p.requires_grad)
    return {"gesamt": trainable, "kern": core, "kopf": trainable - core}
