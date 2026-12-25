"""Netze: Original-MoFlow mit gemeinsamem Szenen-Encoder und getrenntem Ein-Personen-Decoder (Bauplan B2).

Der Encoder des Originals läuft einmal über alle Personen eines Fensters (6 All-to-all-Schichten: SocialTransformer
2 Schichten × 2 Köpfe, Transformer 4 × 8). Danach rechnet jede vorhergesagte Person als eigene Szene mit einer
Person weiter: ``noisy_y_attn_a`` und ``self_attn_A`` sehen nur die Person selbst, die Attention über die 20
Kandidaten (``noisy_y_attn_k``, ``self_attn_K``) bleibt. Das ist dasselbe, wie das unveränderte Original je Person
mit ``prediction_mask`` = nur diese Person aufzurufen (Test), ohne den Encoder je Person neu zu rechnen.

Compact-Masking (Gemini F5/W2): In den Decoder kommen nur die Personen aus ``prediction_mask`` (``[N,K,1,D]`` statt
``[B·A,K,1,D]``); Füllplätze kosten dort nichts. Module und Gewichtsnamen sind die des Originals, nur ``forward``
ist neu. ``readout_mlp`` ist wie im Original ein ungenutztes Modul (Gemini W8; in den Parameterzahlen enthalten).
"""
from __future__ import annotations

import logging

import torch
from torch import Tensor, nn

import moflow_objectives  # noqa: F401  (Suchpfad für moflow_official)
from models.backbone_juelich import (  # noqa: E402
    JuelichIMLETransformer, JuelichMotionTransformer, _batch_masks, _past_from_batch,
)
from models.utils.common_layers import build_mlps  # noqa: E402

LOGGER = logging.getLogger("ego_moflow")
if not LOGGER.handlers:
    LOGGER.addHandler(logging.NullHandler())


def _persons(prediction_mask: Tensor) -> tuple[Tensor, Tensor]:
    """Fenster- und Platznummer jeder vorhergesagten Person, zeilenweise (b, a)."""
    return prediction_mask.nonzero(as_tuple=True)


def _encode(module, x_data: dict) -> tuple[Tensor, Tensor]:
    """Encoder des Originals über alle Personen; Rückgabe ``[B,A,D]`` und ``prediction_mask`` ``[B,A]``."""
    config = module.config if hasattr(module, "config") else module.cfg
    normalize_context = bool(config.get("normalize_context", config.get("NORMALIZE_CONTEXT", False)))
    past = _past_from_batch(x_data, normalize_context=normalize_context)
    batch, slots = past.shape[:2]
    context_mask, prediction_mask, agent_ids = _batch_masks(x_data, batch, slots, past.device)
    encoder_out = module.context_encoder(past, context_mask=context_mask, agent_ids=agent_ids,
                                         past_valid_mask=x_data.get("past_valid_mask"))
    return encoder_out, prediction_mask


def _single(value: Tensor) -> Tensor:
    """Eine Person je Szene: ``[N,K,D]`` -> ``[N,K,1,D]``."""
    return value[:, :, None]


ATTENTION_ROWS = 60000  # CUDA-Attention mit Dropout: höchstens 65 535 Zeilen je Aufruf (Absturz Student 05.12.)


def _decode(decoder, query: Tensor, time_emb: Tensor | None = None) -> Tensor:
    """Decoder des Originals auf Ein-Personen-Szenen ``[N,K,1,D]`` -> ``[N,K,D]``, in Stücken.

    Die A-zu-A-Attention rechnet ``N·K`` Zeilen auf einmal; ab 65 535 bricht die CUDA-Attention mit Dropout ab.
    Jede Szene ist unabhängig (eine Person, eigene Zeile), daher ist das Stückeln dieselbe Rechnung.
    """
    rows = max(1, ATTENTION_ROWS // max(1, query.shape[1]))
    parts = []
    for start in range(0, query.shape[0], rows):
        part = slice(start, start + rows)
        ones = torch.ones((query[part].shape[0], 1), dtype=torch.bool, device=query.device)
        parts.append(decoder(query[part], None if time_emb is None else time_emb[part], prediction_mask=ones)[:, :, 0])
    return parts[0] if len(parts) == 1 else torch.cat(parts)


class EgoMotionTransformer(JuelichMotionTransformer):
    """Teacher: ``forward(y, time, x_data)`` wie das Original, Ausgabe ``[B,K,A,2]`` und Bewertung ``[B,K,A]``."""

    def __init__(self, model_config, logger, config):
        super().__init__(model_config, logger, config)
        # Gemini F1: Listenplätze dürfen nichts bedeuten; die Reihenfolge-Einbettung bleibt aus.
        assert not self.use_agent_order_embedding, "USE_AGENT_ORDER_EMBEDDING muss aus sein"
        if getattr(self.motion_decoder, "is_autoregressive", False):
            raise ValueError("Ego-MoFlow nutzt den MTR-Decoder des Originals")

    def forward(self, y: Tensor, time: Tensor, x_data: dict):
        assert y.shape[-1] == self.model_cfg.MODEL_OUT_DIM, "y shape is not correct"
        batch, modes, slots, _ = y.shape
        encoder_out, prediction_mask = _encode(self, x_data)
        if tuple(encoder_out.shape[:2]) != (batch, slots):
            raise ValueError("Vergangenheit und verrauschte Zukunft passen in [B, A] nicht zusammen")
        b_index, a_index = _persons(prediction_mask)
        count, dim = b_index.numel(), self.dim
        device = y.device

        time_ = time
        if self.config.denoising_method == "fm":
            time = time * 1000.0  # wie im Original
        t_emb = self.time_mlp(time)                                     # [B,D]
        t_person = t_emb[b_index]                                       # [N,D]
        k_pe = self.motion_query_embedding(torch.arange(modes, device=device))[None]  # [1,K,D]; a_pe ist null

        y_person = y.permute(0, 2, 1, 3)[b_index, a_index]              # [N,K,2]
        y_emb = self.noisy_y_mlp(y_person) + k_pe                       # [N,K,D]
        y_emb = self.noisy_y_attn_k(y_emb)                              # über die K Kandidaten einer Person
        y_emb = self.noisy_y_attn_a(y_emb.reshape(count * modes, 1, dim)).reshape(count, modes, dim)  # nur sich
        if self.training and self.config.get("drop_method", None) == "emb":
            m, k = self.config.drop_logi_m, self.config.drop_logi_k
            p_m = (1 / (1 + torch.exp(-k * (time_ - m))))[:, None, None, None]  # [B,1,1,1] wie im Original
            drop = (torch.rand_like(p_m) < p_m).reshape(batch)          # je Fenster, gleiche Ziehung wie dort
            y_emb = y_emb.masked_fill(drop[b_index][:, None, None], 0.)

        encoder_person = encoder_out[b_index, a_index][:, None].expand(count, modes, dim)
        fusion = self.init_emb_fusion_mlp(torch.cat((encoder_person, y_emb, t_person[:, None].expand(count, modes, dim)),
                                                    dim=-1))
        query = self.post_pe_cat_mlp(fusion + k_pe)                     # [N,K,D]
        readout = _decode(self.motion_decoder, _single(query), t_person)  # [N,K,D]
        out = self.reg_head(readout)                                    # [N,K,2]
        score = self.cls_head(readout).squeeze(-1)                      # [N,K]

        full = out.new_zeros((batch, slots, modes, out.shape[-1]))
        full[b_index, a_index] = out
        cls = score.new_zeros((batch, slots, modes))
        cls[b_index, a_index] = score
        return full.permute(0, 2, 1, 3), cls.permute(0, 2, 1)


class EgoIMLETransformer(JuelichIMLETransformer):
    """Student (IMLE) mit Ein-Personen-Decoder; ``forward`` gibt ``[B,M,K,A,2]`` wie das Original zurück."""

    def __init__(self, model_config, logger, config):
        super().__init__(model_config, logger, config)
        if self.per_mode_noise or self.objective != "set":
            raise ValueError("Ego-Student wie das Original: Objective set, ein Rauschvektor je Szene")
        if getattr(self.motion_decoder, "is_autoregressive", False):
            raise ValueError("Ego-MoFlow nutzt den MTR-Decoder des Originals")

    def compact(self, x_data: dict, num_to_gen: int | None = None, noise: Tensor | None = None):
        """Kandidaten ``[N,M,K,2]``, Ausgabetoken ``[N,M,K,D]`` und die Personen (b, a).

        ``noise``: ``[B,M,D]`` oder ``[D]`` (ein fester Vektor für alle Fenster). Ohne Angabe wird wie im Original
        genau einmal ``torch.randn((B, M, D))`` gezogen (M im Training aus ``num_to_gen`` der Konfiguration).
        """
        encoder_out, prediction_mask = _encode(self, x_data)
        batch = encoder_out.shape[0]
        modes, dim, device = self.cfg.denoising_head_preds, self.dim, encoder_out.device
        if noise is None:
            draws = num_to_gen if (num_to_gen is not None and not self.training) else self.cfg.num_to_gen
            noise = torch.randn((batch, int(draws), dim), device=device).to(encoder_out.dtype)
        elif noise.ndim == 1:
            noise = noise.to(encoder_out)[None, None].expand(batch, 1, dim)
        if tuple(noise.shape[::2]) != (batch, dim):
            raise ValueError(f"Rauschen [B,M,D] erwartet, bekommen {tuple(noise.shape)}")
        draws = noise.shape[1]
        noise_emb = self.noisy_vec_mlp(noise)                           # [B,M,D]
        b_index, a_index = _persons(prediction_mask)
        count = b_index.numel()
        k_pe = self.motion_query_embedding(torch.arange(modes, device=device))[None, None]  # [1,1,K,D]
        encoder_person = encoder_out[b_index, a_index][:, None, None].expand(count, draws, modes, dim)
        noise_person = noise_emb[b_index][:, :, None].expand(count, draws, modes, dim)
        fusion = self.init_emb_fusion_mlp(torch.cat((encoder_person, noise_person), dim=-1))
        query = self.pe_mlp(fusion + k_pe)                              # [N,M,K,D]; a_pe ist null
        readout = _decode(self.motion_decoder, _single(query.reshape(count * draws, modes, dim))
                          ).reshape(count, draws, modes, dim)
        return self.reg_head(readout), readout, b_index, a_index

    def forward(self, x_data: dict, num_to_gen: int | None = None, noise: Tensor | None = None):
        out, _, b_index, a_index = self.compact(x_data, num_to_gen, noise)
        batch, slots = x_data["context_mask"].shape
        full = out.new_zeros((batch, slots, *out.shape[1:]))
        full[b_index, a_index] = out
        return full.permute(0, 2, 3, 1, 4)                              # [B,M,K,A,2]


class ScoreHead(nn.Module):
    """Bewertung der 20 Student-Kandidaten, gebaut wie ``cls_head`` des Teachers, auf dem abgetrennten Token.

    ``readout.detach()`` (Gemini F4): Der Gradient bleibt im Kopf; die Kandidaten bleiben reines IMLE.
    """

    def __init__(self, model_config):
        super().__init__()
        self.mlp = build_mlps(c_in=model_config.MOTION_DECODER.D_MODEL, mlp_channels=model_config.CLASSIFICATION_MLPS,
                              ret_before_act=True, without_norm=True)

    def forward(self, readout: Tensor) -> Tensor:
        return self.mlp(readout.detach()).squeeze(-1)


def build_teacher(cfg):
    """Ego-Teacher im ``FlowMatcher`` des Originals (unverändert: Verlust, Rauschen, Ziehen)."""
    from models.flow_matching import FlowMatcher

    network = EgoMotionTransformer(model_config=cfg.MODEL, logger=LOGGER, config=cfg)
    return FlowMatcher(cfg, network, logger=LOGGER)


def build_student(cfg) -> EgoIMLETransformer:
    return EgoIMLETransformer(model_config=cfg.MODEL, logger=LOGGER, config=cfg)


def transfer_teacher_weights(student: nn.Module, teacher_state: dict) -> dict:
    """Wie ``imle_juelich.build_network`` mit ``--load_pretrained``: Encoder ganz, Decoder ohne AdaLN, wo die Form passt."""
    model_state = student.state_dict()
    loaded, skipped = {"context_encoder": 0, "motion_decoder": 0}, []
    with torch.no_grad():
        for key, value in teacher_state.items():
            if key.startswith("model."):
                key = key.replace("model.", "", 1)
            if "context_encoder" in key:
                if key not in model_state:
                    raise KeyError(f"{key} fehlt im Student")
                model_state[key].copy_(value)
                loaded["context_encoder"] += 1
            if "motion_decoder" in key:
                if "adaLN" in key:
                    continue
                if key not in model_state or tuple(model_state[key].shape) != tuple(value.shape):
                    skipped.append(key)
                    continue
                model_state[key].copy_(value)
                loaded["motion_decoder"] += 1
    return {"geladen": loaded, "uebersprungen": skipped}


def count_parameters(module: nn.Module) -> dict:
    total = sum(parameter.numel() for parameter in module.parameters())
    parts = {name: sum(parameter.numel() for parameter in child.parameters())
             for name, child in module.named_children()}
    return {"gesamt": int(total), **{name: int(value) for name, value in parts.items()}}
