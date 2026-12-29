"""Startet ``moflow_baseline.check`` in eigenen Prozessen: Der Autorencode heißt ``models``, ``utils`` usw. wie unser
``moflow_official`` und darf nicht mit dessen Tests in einem Prozess landen."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("part", ["core", "scene", "solo"])
def test_check(part):
    if not (ROOT / "data/interim/moflow_bi2009/original/bi2009/bi2009_train.pkl").exists():
        pytest.skip("Daten fehlen")
    done = subprocess.run([sys.executable, "-m", "moflow_baseline.check", part], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr[-3000:]
