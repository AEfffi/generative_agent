"""Zahlen für Berichte auf Deutsch (Dezimalkomma)."""
from __future__ import annotations


def de(value: float, digits: int = 2) -> str:
    """Zahl mit deutschem Dezimalkomma und echtem Minuszeichen."""
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def percent(value: float | None, digits: int = 0) -> str:
    return "–" if value is None else f"{de(100 * value, digits)} %"
