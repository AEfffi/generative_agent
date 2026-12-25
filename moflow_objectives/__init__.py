"""Neues Trainingsziel für den MoFlow-Teacher (Flow Matching), jeder Baustein abschaltbar.

``losses``        Verlustbausteine in Metern: Kollision je Person, Energy-Score der
                  gemeinsamen Szene, Energy-Score der Kinematik je Person.
``flow_matcher``  ``ObjectiveFlowMatcher``: der unveränderte ``FlowMatcher`` plus die
                  eingeschalteten Bausteine. Ohne Bausteine ist es exakt das alte Ziel.
``trainer``       ``ObjectiveTrainer``: der unveränderte ``Trainer`` plus Kontaktanteil
                  in jeder Validierung und Start aus einem alten Checkpoint.
``variants``      Die Varianten V0–V5 (neu trainiert) und F1–F4 (Feinabstimmung).
``train_teacher`` / ``calibrate`` / ``evaluate`` / ``behavior``
                  Kommandozeilenprogramme (``python -m moflow_objectives.<name>``);
                  ``behavior`` misst das Verhalten auf echten Kreuzungsszenen.

``moflow_official`` bleibt unverändert. Die Umgebungsvariable ``MOFLOW_OFFICIAL_DIR``
zeigt auf eine eingefrorene Kopie (Server), sonst gilt der Ordner im Projekt.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MOFLOW = Path(os.environ.get("MOFLOW_OFFICIAL_DIR", ROOT / "moflow_official")).resolve()
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "outputs" / ".matplotlib"))
if str(MOFLOW) not in sys.path:
    sys.path.insert(0, str(MOFLOW))

__all__ = ["ROOT", "MOFLOW"]
