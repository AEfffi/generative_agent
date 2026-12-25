"""Probe-Vergleich für Serverläufe der Ausdünnung (``model_comparison/server/probe_check.py``)."""
from __future__ import annotations

import json

import numpy as np

from model_comparison.server.probe_check import compare, load


def scene(stages: list[float], noise: float = 0.0, flip: bool = False) -> tuple[list[float], dict]:
    """Zwei Personen; Stufe 0 eine Ziehung, jede weitere Stufe eine Ziehung ohne Person 1."""
    rows = [(0, 0, 0), (0, 0, 1)] + [(position, 1, 0) for position in range(1, len(stages))]
    stage, draw, person = (np.array(column) for column in zip(*rows))
    count = len(rows)
    value = 0.3 + np.asarray(stages)[stage] + 0.01 * person  # hängt nur an Stufe und Person, nicht an der Zeile
    data = {"r_stufe": stage, "r_ziehung": draw, "r_person": person,
            "p_stufe": np.array([0]), "p_ziehung": np.array([0]), "p_a": np.array([0]), "p_b": np.array([1]),
            "spdiff|ade_m": value.astype(np.float32) + noise,
            "spdiff|k_tempo_rel": np.ones((20, count), dtype=np.float32) + noise,
            "spdiff|kontakt": np.zeros(count, dtype=np.float32) + (0.05 if flip else 0.0),
            "spdiff|ausgang": np.array([[0.0], [1.0], [0.0]], dtype=np.float32),
            "spdiff|sekunden": np.ones(len(stages))}
    return stages, data


def test_same_values_on_common_stages() -> None:
    ok, lines = compare(scene([0.0, 0.05, 0.1]), scene([0.0, 0.1, 0.2]), "spdiff")
    assert ok and "gemeinsame Stufen: [0.0, 0.1]" in lines[0]


def test_tiny_noise_passes_large_fails_flip_only_noted() -> None:
    assert compare(scene([0.0, 0.1]), scene([0.0, 0.1], noise=2e-6), "spdiff")[0]
    assert not compare(scene([0.0, 0.1]), scene([0.0, 0.1], noise=1e-3), "spdiff")[0]
    ok, lines = compare(scene([0.0, 0.1]), scene([0.0, 0.1], flip=True), "spdiff")
    assert ok and any(line.startswith("kontakt") and "Hinweis" in line for line in lines)


def test_other_draw_fails(tmp_path) -> None:
    stages, data = scene([0.0, 0.1])
    other = dict(data, r_person=np.where(data["r_stufe"] > 0, 1, data["r_person"]))
    assert not compare((stages, data), (stages, other), "spdiff")[0]
    folder = tmp_path / "lauf"
    (folder / "teile" / "spdiff").mkdir(parents=True)
    (folder / "lauf_spdiff.json").write_text(json.dumps({"stufen": stages}), encoding="utf-8")
    np.savez(folder / "teile" / "spdiff" / "szene_0003.npz", **data)
    loaded_stages, loaded = load(folder, "spdiff", 3)
    assert loaded_stages == stages and set(loaded) == set(data)
