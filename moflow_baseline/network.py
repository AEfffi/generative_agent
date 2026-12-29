"""Hängt den Jülich-Encoder in das unveränderte MoFlow der Autoren ein.

Der Autorencode liegt unverändert in ``original/`` (Prüfsummen in ``original.sha256``). Von außen kommen dazu:

* ``ViewEncoder``: der Jülich-Encoder unserer Modelle (``juelich_encoder.py``, dieselben Schichten wie der
  ``ETHEncoder`` der Autoren, dazu fehlende Schritte der Vergangenheit). Er liest die Personen in ``context`` und gibt
  nur die vorherzusagenden (``rows``) an den Decoder weiter. In der Sicht ``scene`` ist ``context`` die ganze Szene, in
  der Sicht ``solo`` nur die Person selbst.
* ``agents``: Das Original kennt nur eine feste Personenzahl; hier wird sie vor jedem Ziehen aus der Szene gesetzt.
* Sicht ``scene``: Die gelernte Einbettung der Listenplätze entfällt, weil die Reihenfolge der Personen auf der Fläche
  nichts bedeutet (bei den Basketballdaten der Autoren steht jeder Platz für eine feste Rolle).

Trainingsziel, Decoder, Verlust, Ziehen und Trainer sind die der Autoren.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch
from torch import nn

FOLDER = Path(__file__).resolve().parent
ORIGINAL = FOLDER / "original"
PACKAGES = ("models", "utils", "trainer", "data")


def use_original() -> None:
    """``original/`` an den Anfang des Suchpfads stellen. Der Autorencode heißt ``models``, ``utils`` usw. wie unser
    ``moflow_official``; beide zugleich in einem Prozess gehen nicht."""
    for name in PACKAGES:
        module = sys.modules.get(name)
        if module is not None and str(ORIGINAL / name) not in [str(Path(p).resolve()) for p in getattr(module, "__path__", [])]:
            raise RuntimeError(f"Paket {name} ist schon aus einem anderen Ordner geladen; eigenen Prozess benutzen")
    if str(ORIGINAL) not in sys.path:
        sys.path.insert(0, str(ORIGINAL))


use_original()

import models.context_encoder as encoders  # noqa: E402
from models.backbone_eth_ucy import ETHIMLETransformer, ETHMotionTransformer  # noqa: E402
from models.flow_matching import FlowMatcher  # noqa: E402
from models.imle import IMLE  # noqa: E402

_spec = importlib.util.spec_from_file_location("moflow_baseline_juelich_encoder", FOLDER / "juelich_encoder.py")
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
JuelichEncoder = _module.JuelichEncoder


class ViewEncoder(JuelichEncoder):
    """Jülich-Encoder, der ``context`` liest und nur die Zeilen ``rows`` weitergibt."""

    _view = None

    def look_at(self, x_data: dict) -> None:
        self._view = (x_data["context"], x_data["context_valid"], x_data["rows"])

    def forward(self, past_traj):
        if self._view is None:
            raise RuntimeError("Erst look_at(x_data) aufrufen")
        context, valid, rows = self._view
        self._view = None
        out = super().forward(context, past_valid_mask=valid)
        return out.gather(1, rows[..., None].expand(-1, -1, out.shape[-1]))


encoders.__all__["JuelichEncoder"] = ViewEncoder


class NoOrder(nn.Module):
    """Ersatz für die Einbettung der Listenplätze: immer null."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = int(dim)

    def forward(self, index):
        return torch.zeros((len(index), self.dim), device=index.device)


class ViewTeacher(ETHMotionTransformer):
    def __init__(self, model_config, logger, config):
        super().__init__(model_config=model_config, logger=logger, config=config)
        if config.view == "scene":
            self.agent_order_embedding = NoOrder(self.dim)

    def forward(self, y, time, x_data):
        self.context_encoder.look_at(x_data)
        return super().forward(y, time, x_data)


class ViewStudent(ETHIMLETransformer):
    def __init__(self, model_config, logger, config):
        super().__init__(model_config=model_config, logger=logger, config=config)
        if config.view == "scene":
            self.agent_order_embedding = NoOrder(self.dim)

    def forward(self, x_data, num_to_gen=None):
        self.context_encoder.look_at(x_data)
        return super().forward(x_data, num_to_gen)


class ViewFlowMatcher(FlowMatcher):
    def sample(self, x_data, num_trajs, return_all_states=False):
        self.num_agents = self.cfg.agents = int(x_data["past_traj_original_scale"].shape[1])
        return super().sample(x_data, num_trajs, return_all_states)


class ViewIMLE(IMLE):
    def forward(self, x_data, num_to_gen=1):
        self.cfg.agents = int(x_data["past_traj_original_scale"].shape[1])
        return super().forward(x_data, num_to_gen)
