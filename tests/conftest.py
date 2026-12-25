"""Gemeinsame Fixtures: eine kleine synthetische Aufnahme in eine Temp-Datei."""

import pytest


@pytest.fixture
def tiny_txt(tmp_path):
    """Eine kleine ``id frame x y z``-Datei schreiben und ihren Pfad zurueckgeben.

    Aufbau (Frames sind 0-indiziert, Positionen in cm):
      * Agent 1: Frames 0..9  Bewegung +x
      * Agent 2: Frames 0..9  Bewegung -x
      * Agent 3: Frames 5..9  (kurzlebig, nur 5 Frames)
    """
    rows = []
    for f in range(10):
        rows.append((1, f, 100.0 + 10.0 * f, 50.0, 176))
        rows.append((2, f, 900.0 - 10.0 * f, 150.0, 176))
    for f in range(5, 10):
        rows.append((3, f, 300.0 + 5.0 * f, 250.0, 176))

    path = tmp_path / "tiny_01.txt"
    with open(path, "w") as fh:
        for aid, fr, x, y, z in rows:
            fh.write(f"{aid} {fr} {x} {y} {z}\n")
    return path
