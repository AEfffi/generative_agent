"""Batching von Szenen mit variabler Agentenzahl.

Szenen enthalten unterschiedlich viele Agenten, daher padden wir jeden
Per-Agent-Tensor auf die groesste Agentenzahl ``N_max`` im Batch und geben eine
Boolesche ``mask`` zurueck, die die echten (nicht gepaddeten) Agenten markiert.
Gepaddete Eintraege sind mit Null gefuellt und muessen vom Modell ueber ``mask``
ignoriert werden.
"""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader

# Schluessel, deren Wert ein Per-Agent-Tensor der Form [N, ...] ist und gepaddet
# werden muss.
_AGENT_TENSOR_KEYS = ("obs_feat", "obs_xy", "fut_xy", "fut_rel", "target")


def collate_scenes(batch: list[dict]) -> dict:
    """Eine Liste von Szenen-Dicts zu einem gepaddeten Batch zusammenfassen.

    Gibt ein Dict zurueck, in dem jeder Schluessel aus ``_AGENT_TENSOR_KEYS`` einen
    Tensor der Form ``[B, N_max, ...]`` hat; ausserdem:

    * ``mask``       -- ``[B, N_max]`` bool, ``True`` fuer echte Agenten
    * ``num_agents`` -- ``[B]`` long, Agentenzahl pro Szene
    * ``agent_ids``  -- ``[B, N_max]`` long, mit ``-1`` gepaddet
    * ``recording`` / ``start_frame`` -- Python-Listen der Laenge ``B``
    * ``dt``         -- Skalar float (fuer den ganzen Batch gleich)
    """
    batch_size = len(batch)
    counts = torch.tensor([b["num_agents"] for b in batch], dtype=torch.long)
    n_max = int(counts.max().item())

    out: dict = {}
    for key in _AGENT_TENSOR_KEYS:
        ref = batch[0][key]
        padded = ref.new_zeros((batch_size, n_max, *ref.shape[1:]))
        for i, b in enumerate(batch):
            n = b["num_agents"]
            padded[i, :n] = b[key]
        out[key] = padded

    mask = torch.zeros((batch_size, n_max), dtype=torch.bool)
    agent_ids = torch.full((batch_size, n_max), -1, dtype=torch.long)
    for i, b in enumerate(batch):
        n = b["num_agents"]
        mask[i, :n] = True
        agent_ids[i, :n] = b["agent_ids"]

    out["mask"] = mask
    out["num_agents"] = counts
    out["agent_ids"] = agent_ids
    out["recording"] = [b["recording"] for b in batch]
    out["start_frame"] = [b["start_frame"] for b in batch]
    out["dt"] = float(batch[0]["dt"])
    return out


def make_dataloader(
    dataset,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 0,
    **kwargs,
) -> DataLoader:
    """Bequemer Wrapper um :class:`torch.utils.data.DataLoader`.

    Verdrahtet :func:`collate_scenes`, sodass Aufrufer gepaddete, maskierte
    Batches erhalten.
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_scenes,
        **kwargs,
    )
