"""Gewichte des gemeinsamen Szenen-Encoders auslesen (Gemini W6/W7, Entscheidung 05.12.).

Beim Ego-Modell sieht der Decoder nur die Person selbst; Nachbarn wirken allein über den Encoder des Originals:
SocialTransformer (2 Schichten × 2 Köpfe, Breite 256) und Transformer (4 Schichten × 8 Köpfe, Breite 128), beide
Post-Norm wie ``nn.TransformerEncoderLayer`` mit ``norm_first=False``. Hier wird derselbe Weg Schicht für Schicht
nachgerechnet, nur mit ``need_weights=True`` (je Kopf). Die Ausgabe ist dieselbe wie beim normalen Encoder (Test).

Zwei Lesarten (Text: „gemeinsamer Szenen-Encoder (6 All-to-all-Schichten) + getrennter Ein-Personen-Decoder“):

* ``first``: Schicht 1 (erste Schicht des SocialTransformers), Mittel über die Köpfe. Zeile i = Person i fragt,
  Spalte j = wie stark sie Person j mischt; jede gültige Zeile summiert sich zu 1.
* ``rollout``: Attention Rollout nach Abnar & Zuidema (2020) über alle 6 Schichten,
  R = Â_6 · … · Â_1 mit Â_l = 0,5 · Ā_l + 0,5 · I (Ā_l = Mittel über die Köpfe, I für die Restverbindung).
  Der äußere Restweg des SocialTransformers (``h + T(h)``) und die personenweisen Schichten (``mlp_out``,
  Feed-Forward) werden wie bei Abnar & Zuidema nicht eigens gezählt.

Füllplätze: Zeilen und Spalten von Plätzen außerhalb von ``context_mask`` sind 0.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn

from .model import _batch_masks, _past_from_batch  # dieselben Helfer wie das Original


def _layer(layer: nn.TransformerEncoderLayer, x: Tensor, key_padding_mask: Tensor) -> tuple[Tensor, Tensor]:
    """Eine Schicht wie ``TransformerEncoderLayer`` (Post-Norm) mit den Gewichten je Kopf ``[B,H,A,A]``."""
    if layer.norm_first:
        raise ValueError("Auslesen nur für Post-Norm wie im Original (USE_PRE_NORM False)")
    attended, weights = layer.self_attn(x, x, x, key_padding_mask=key_padding_mask, need_weights=True,
                                        average_attn_weights=False)
    x = layer.norm1(x + layer.dropout1(attended))
    x = layer.norm2(x + layer.dropout2(layer.linear2(layer.dropout(layer.activation(layer.linear1(x))))))
    return x, weights


def _stack(encoder: nn.TransformerEncoder, x: Tensor, key_padding_mask: Tensor) -> tuple[Tensor, list[Tensor]]:
    weights = []
    for layer in encoder.layers:
        x, weight = _layer(layer, x, key_padding_mask)
        weights.append(weight)
    if encoder.norm is not None:
        x = encoder.norm(x)
    return x, weights


def encoder_with_weights(context_encoder, past_traj: Tensor, context_mask: Tensor,
                         past_valid_mask: Tensor | None) -> tuple[Tensor, list[Tensor]]:
    """``JuelichEncoder.forward`` Schritt für Schritt; Rückgabe Ausgabe ``[B,A,D]`` und 6 Gewichte ``[B,H,A,A]``."""
    from models.context_encoder.juelich_encoder import _safe_key_padding_mask

    if context_encoder.use_agent_order_embedding:
        raise ValueError("USE_AGENT_ORDER_EMBEDDING muss aus sein")
    social = context_encoder.agent_social_encoder
    batch, slots, frames, channels = past_traj.shape
    context_mask = context_mask.to(device=past_traj.device, dtype=torch.bool)
    padding = _safe_key_padding_mask(context_mask)

    # SocialTransformer.forward
    if past_valid_mask is None:
        valid = torch.ones((batch, slots, frames), dtype=torch.bool, device=past_traj.device)
        has_mask = False
    else:
        valid = past_valid_mask.to(device=past_traj.device, dtype=torch.bool)
        has_mask = True
    valid = valid & context_mask[..., None]
    past = past_traj.masked_fill(~valid[..., None], 0)
    if has_mask:
        past = past.masked_fill((context_mask[..., None] & ~valid)[..., None], social.missing_value)
    h_feat = social.encode_past(past.reshape(batch, slots, frames * channels))
    h_feat = h_feat.masked_fill(~context_mask[..., None], 0)
    h_out, social_weights = _stack(social.transformer_encoder, h_feat, padding)
    h_feat = social.mlp_out(h_feat + h_out).masked_fill(~context_mask[..., None], 0)

    # JuelichEncoder.forward ohne Reihenfolge-Einbettung
    feature = h_feat.masked_fill(~context_mask[..., None], 0)
    out, scene_weights = _stack(context_encoder.transformer_encoder, feature, padding)
    out = out.masked_fill(~context_mask[..., None], 0)
    return out, social_weights + scene_weights


def _clean(matrix: Tensor, context_mask: Tensor) -> Tensor:
    pair = context_mask[:, :, None] & context_mask[:, None, :]
    return matrix.masked_fill(~pair, 0.0)


def rollout(weights: list[Tensor], context_mask: Tensor) -> Tensor:
    """Attention Rollout ``[B,A,A]``: Produkt der Â_l = 0,5 · Ā_l + 0,5 · I, spätere Schichten links."""
    eye = torch.eye(weights[0].shape[-1], dtype=weights[0].dtype, device=weights[0].device)[None]
    result = None
    for weight in weights:
        mixed = 0.5 * _clean(weight.mean(1), context_mask) + 0.5 * eye
        result = mixed if result is None else mixed @ result
    return _clean(result, context_mask)


@torch.no_grad()
def read_attention(module, x_data: dict) -> dict[str, Tensor]:
    """Gewichte für ein Fenster-Batch ``x_data`` (Teacher-Netz oder Student).

    Rückgabe: ``first`` ``[B,A,A]`` (Schicht 1, Mittel über die Köpfe), ``rollout`` ``[B,A,A]``,
    ``layers`` ``[6,B,A,A]`` (jede Schicht, Mittel über die Köpfe), ``encoder_out`` ``[B,A,D]``.
    """
    network = getattr(module, "model", module)          # FlowMatcher -> Netz
    config = network.config if hasattr(network, "config") else network.cfg
    normalize_context = bool(config.get("normalize_context", config.get("NORMALIZE_CONTEXT", False)))
    past = _past_from_batch(x_data, normalize_context=normalize_context)
    batch, slots = past.shape[:2]
    context_mask, _, _ = _batch_masks(x_data, batch, slots, past.device)
    out, weights = encoder_with_weights(network.context_encoder, past, context_mask, x_data.get("past_valid_mask"))
    layers = torch.stack([_clean(weight.mean(1), context_mask) for weight in weights])
    return {"first": layers[0], "rollout": rollout(weights, context_mask), "layers": layers, "encoder_out": out}


def neighbour_share(matrix: Tensor, person: int, context_mask: Tensor) -> Tensor:
    """Gewichte der Nachbarn einer Person ohne sie selbst, auf Summe 1 gebracht ``[B,A]`` (für Rangvergleiche)."""
    row = matrix[:, person].clone()
    row[:, person] = 0.0
    row = row.masked_fill(~context_mask, 0.0)
    total = row.sum(-1, keepdim=True)
    return torch.where(total > 0, row / total.clamp_min(torch.finfo(row.dtype).tiny), torch.zeros_like(row))


__all__ = ["encoder_with_weights", "read_attention", "rollout", "neighbour_share"]
