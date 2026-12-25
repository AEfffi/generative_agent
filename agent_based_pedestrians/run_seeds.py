"""Auswertungen von ``run_evaluate`` über Seeds zusammenfassen: Mittel und Spanne je Variante.

    .venv/bin/python -m agent_based_pedestrians.run_seeds \\
        outputs/agent_based_pedestrians/schritt_20261114/auswertung/metrics.json [weitere metrics.json ...]

Quellen, deren Name auf ein Leerzeichen und einen zweistelligen Seed endet („mit Auffüllen 42“), werden zu einer
Variante zusammengefasst; alle anderen (echte Bahnen, konstante Geschwindigkeit) stehen einzeln. Ausgabe: eine
Markdown-Tabelle, je Zelle das Mittel und in Klammern der kleinste bis größte Wert über die Seeds.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

FIELDS = (
    ("ein Schritt [cm]", lambda s: s["ein_schritt_cm"]["anker"], 1, 2),
    ("JADE 4,8 s [m]", lambda s: s["frei"]["12"]["JADE_m"], 1, 3),
    ("Kontakt [%]", lambda s: s["verhalten"]["gehend"]["kontakt"], 100, 1),
    ("Gegenbegegnungen mit Kontakt [%]", lambda s: s["verhalten"]["paare_entgegen"]["kontakt"], 100, 1),
    ("Passage abgeschlossen [%]", lambda s: s["verhalten"]["paare_entgegen"]["abgeschlossen"], 100, 1),
    ("hinter der Wand [%]", lambda s: s["wand"]["anteil"], 100, 2),
)
SEEDED = re.compile(r"(.+) (\d{2})")


def collect(paths: list[Path]) -> tuple[dict, dict]:
    """Einzelne Quellen und Varianten (Name -> {Seed: Quelle}) aus einer oder mehreren ``metrics.json``."""
    single, seeded = {}, defaultdict(dict)
    for path in paths:
        for name, source in json.loads(Path(path).read_text(encoding="utf-8"))["quellen"].items():
            match = SEEDED.fullmatch(name)
            if match:
                seeded[match.group(1)][int(match.group(2))] = source
            else:
                single.setdefault(name, source)
    return single, dict(seeded)


def cell(values: list[float], scale: float, digits: int) -> str:
    values = [scale * value for value in values]
    text = f"{sum(values) / len(values):.{digits}f}"
    if len(values) > 1:
        text += f" ({min(values):.{digits}f}–{max(values):.{digits}f})"
    return text.replace(".", ",")


def table(paths: list[Path]) -> str:
    single, seeded = collect(paths)
    lines = ["| Quelle | Seeds | " + " | ".join(label for label, *_ in FIELDS) + " |",
             "|---|---|" + "---|" * len(FIELDS)]
    for name, source in single.items():
        row = []
        for _, pick, scale, digits in FIELDS:
            try:
                row.append(cell([pick(source)], scale, digits))
            except (KeyError, TypeError):
                row.append("–")
        lines.append(f"| {name} | – | " + " | ".join(row) + " |")
    for name, seeds in seeded.items():
        order = sorted(seeds)
        row = [cell([pick(seeds[seed]) for seed in order], scale, digits) for _, pick, scale, digits in FIELDS]
        lines.append(f"| {name} | {', '.join(map(str, order))} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("metrics", nargs="+", type=Path, help="metrics.json aus run_evaluate")
    print(table(parser.parse_args(argv).metrics))


if __name__ == "__main__":
    main()
