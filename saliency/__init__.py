"""Gradientenbasierte Saliency-Analyse fuer die Juelich-Trajektorienmodelle.

Setzt den Zugriff auf ``moflow_official`` einmal zentral auf, bevor irgendein
Untermodul (``runtime``, ``predict``, ...) dessen ``data``/``models``/``utils``
importiert -- Python fuehrt dieses ``__init__.py`` garantiert vor jedem
Untermodul aus, unabhaengig davon, welches zuerst importiert wird.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MOFLOW = ROOT / "moflow_official"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "outputs" / ".matplotlib"))
if str(MOFLOW) not in sys.path:
    sys.path.insert(0, str(MOFLOW))

from .analyzer import run_analysis  # noqa: E402

__all__ = ["run_analysis"]
