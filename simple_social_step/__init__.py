"""Einfaches soziales Schrittmodell (Social-GRU) als Vergleichsbasis zu MoFlow.

Das Paket ist bewusst klein gehalten:

``data``          Adapter auf den bestehenden ``JuelichDataset`` (dieselben Splits,
                  Einheiten, Anker und Masken wie die F12-Auswertung).
``model``         Deterministische Social-GRU mit genau einer naechsten Bewegung
                  pro Modellschritt und freiem Zwoelf-Schritt-Rollout.
``metrics``       Fehler je Schritt, ADE/FDE und Szenenmetriken ueber die
                  vorhandenen MoFlow-Metrikfunktionen.
``intervention``  Nachbar-Gate j->i in genau einem physischen Schritt h und
                  Rohpositionsgradienten.
``train`` / ``evaluate`` / ``moflow_reference`` / ``figures``
                  Kommandozeilenprogramme (``python -m simple_social_step.<name>``).

Der Zugriff auf ``moflow_official`` (``data``/``trainer``/``utils``) wird wie
im Saliency-Paket einmal zentral hier eingerichtet.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MOFLOW = ROOT / "moflow_official"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "outputs" / ".matplotlib"))
if str(MOFLOW) not in sys.path:
    sys.path.insert(0, str(MOFLOW))

__all__ = ["ROOT", "MOFLOW"]
