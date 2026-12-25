"""Probe-Vergleich für Serverläufe der Nachbarrose (``model_comparison/server/rose_probe_check.py``)."""
from __future__ import annotations

import json

import numpy as np

from model_comparison.server.rose_probe_check import TOLERANZ_M, compare


def write_run(folder, *, stamp="abc", shift=0.0, sender_id=(5, 6), seed=54, sha="s1") -> None:
    """Ein Lauf mit einer Szene 12: zwei Ziele, zwei Sender, Modellausgaben um ``shift`` verschoben."""
    (folder / "teile" / "spdiff").mkdir(parents=True)
    (folder / "lauf.json").write_text(json.dumps({"stamp_id": stamp}), encoding="utf-8")
    meta = {"stamp": stamp, "modell": "spdiff", "index": 12, "aufnahme": "a", "start_frame": 1, "personen": 2,
            "zukunft": 3, "variante": 0, "modell_seed": seed, "leer": False,
            "checkpoint": {"pfad": "p", "sha256": sha}, "rechner": "x"}
    rng = np.random.default_rng(0)
    distance = np.array([[np.nan, 1.0], [1.0, np.nan]])
    schub = rng.normal(size=(2, 2, 24, 3, 12, 2)).astype(np.float32)
    schub[np.isnan(distance)] = np.nan
    np.savez(folder / "teile" / "spdiff" / "szene_0012.npz", meta=np.array(json.dumps(meta)),
             ziel=np.array([0, 1]), sender=np.array([0, 1]), ziel_id=np.array([5, 6]), sender_id=np.array(sender_id),
             rang=np.zeros((2, 2), int), begegnung=np.full((2, 2), -1, np.int8), sender_punkte=np.array([8, 8]),
             gueltig=np.ones((2, 8), bool), abstand_m=distance, anker=np.zeros((2, 2)),
             beobachtet=np.zeros((2, 8, 2), np.float32), bahn=np.ones((2, 12, 2), np.float32) + shift,
             weg=np.zeros((2, 2, 12, 2), np.float32), schub=schub + np.float32(shift),
             jacobi=np.zeros((2, 2, 2, 8, 2), np.float32), gewicht=np.full((2, 2, 12), np.nan, np.float32),
             null_m=np.array(1e-6), grundlauf_abweichung_m=np.array(0.0))


def test_same_run_passes_small_noise_passes(tmp_path) -> None:
    write_run(tmp_path / "a")
    write_run(tmp_path / "b", shift=TOLERANZ_M / 10)
    assert compare(tmp_path / "a", tmp_path / "a", "spdiff", 12) == []
    assert compare(tmp_path / "a", tmp_path / "b", "spdiff", 12) == []


def test_large_gap_other_selection_or_checkpoint_fail(tmp_path) -> None:
    write_run(tmp_path / "a")
    write_run(tmp_path / "far", shift=10 * TOLERANZ_M)
    write_run(tmp_path / "ids", sender_id=(5, 7))
    write_run(tmp_path / "seed", seed=55)
    write_run(tmp_path / "sha", sha="s2")
    write_run(tmp_path / "stamp", stamp="xyz")
    assert any(problem.startswith("bahn") for problem in compare(tmp_path / "a", tmp_path / "far", "spdiff", 12))
    assert "sender_id weicht ab" in compare(tmp_path / "a", tmp_path / "ids", "spdiff", 12)
    assert any("modell_seed" in problem for problem in compare(tmp_path / "a", tmp_path / "seed", "spdiff", 12))
    assert "anderer Checkpoint (SHA-256)" in compare(tmp_path / "a", tmp_path / "sha", "spdiff", 12)
    assert any(problem.startswith("Laufstempel") for problem in compare(tmp_path / "a", tmp_path / "stamp", "spdiff", 12))
