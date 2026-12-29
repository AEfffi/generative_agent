"""Anschluss von MoFlow-Original an die Nachbarrose, in eigenen Prozessen wegen der gleichen Paketnamen."""
import subprocess
import sys
from pathlib import Path

import pytest

from moflow_baseline.shared import RUNS, resolve

ROOT = Path(__file__).resolve().parents[2]
READY = list(resolve(RUNS).glob("*/*/*/models/checkpoint_best.pt"))


@pytest.mark.skipif(len(READY) < 4, reason="Gewichte fehlen")
@pytest.mark.parametrize("phase", ("student", "teacher", "solo"))
def test_check_explain(phase):
    done = subprocess.run([sys.executable, "-m", "moflow_baseline.check_explain", phase], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr[-3000:]
