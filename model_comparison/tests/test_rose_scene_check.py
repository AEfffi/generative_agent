"""Prüfung „erster Punkt = t+1“ an einer erfundenen Szene: richtiger Index gegen einen um einen Schritt versetzten."""
import numpy as np
import pytest

from model_comparison.rose_scene_check import TIMING_COLUMNS, timing, timing_report


def scene() -> dict:
    steps = np.arange(-7, 13, dtype=np.float64) * 0.4  # 1 m/s entlang x: 8 beobachtete, 12 künftige Punkte
    walk = np.stack([steps, np.zeros_like(steps)], axis=-1)
    past, future = walk[:8], walk[8:]
    lane = np.array([0.0, 1.0])
    known = np.ones((3, 12), bool)
    known[2, 1] = False  # Person 2 ohne gemessenes t+2: zählt nicht
    return {"beobachtet": np.stack([past, past + lane, past - lane]), "gueltig": np.ones((3, 8), bool),
            "zukunft_echt": np.stack([future, future + lane, future - lane]), "zukunft_gueltig": known,
            # Person 0 richtig (1 cm daneben), Person 1 um einen Schritt versetzt (erster Punkt = echtes t+2)
            "vorhersage": np.stack([future + [0.01, 0.0], np.roll(future, -1, axis=0) + lane, future - lane]),
            "ziel": np.array(0)}


def test_timing_separates_t1_from_t2():
    table = timing(scene())
    assert table.shape == (2, len(TIMING_COLUMNS))
    assert table[0] == pytest.approx([0.01, 0.39, 0.41, 0.4, 0.0, 1.0], abs=1e-9)  # richtig: nah an t+1
    assert table[1] == pytest.approx([0.4, 0.0, 0.8, 0.4, 0.0, 0.0], abs=1e-9)  # versetzt: nah an t+2, doppelt so weit


def test_timing_report_reads_saved_frames(tmp_path):
    folder = tmp_path / "teile" / "gru"
    folder.mkdir(parents=True)
    for number in (5, 6):
        np.savez(folder / f"bild_{number:04d}.npz", **scene())
    text = timing_report(tmp_path, ["gru"])
    row = next(line for line in text.splitlines() if "Social-GRU" in line).split()
    assert row[1:4] == ["4", "20,5", "19,5"]  # 4 Fälle; Median der Fehler zu t+1 und zu t+2 in cm
    assert "konstante Geschw." in text


def test_who_report_groups_by_place_and_distance(tmp_path):
    from model_comparison.rose_scene_check import who_report

    data = scene()
    # Z (Zeile 0) geht nach +x; Sender 1 seitlich daneben (gleiche Richtung), Sender 2 auf der anderen Seite
    data["sender"], data["abstand_m"] = np.array([1, 2]), np.array([1.0, 4.0])
    data["schub"] = np.zeros((2, 4, 1, 12, 2))
    data["schub"][0, 1, 0, 0] = [0.003, 0.004]  # 5 mm
    data["schub"][1, 2, 0, 0] = [0.001, 0.0]  # 1 mm
    folder = tmp_path / "teile" / "gru"
    folder.mkdir(parents=True)
    np.savez(folder / "bild_0001.npz", **data)
    (tmp_path / "lauf.json").write_text('{"verschiebungen_m": [0.3], "richtungen": [[1, 0], [0, 1], [-1, 0], [0, -1]]}')
    text = who_report(tmp_path, ["gru"], 0.3)
    assert "seitlich, gleich" in text and "100%" in text  # beide stehen seitlich und gehen gleich: alles in einer Gruppe
    rings = {line.split()[0]: line.split()[-1] for line in text.splitlines() if line.strip().startswith(("0–", "3–"))}
    assert rings == {"0–1,5": "5,00", "3–5": "1,00"}  # mittlere Stärke je Person in mm nach Abstand
