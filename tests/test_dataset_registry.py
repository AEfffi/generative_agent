"""Das Datensatz-Register muss zu Profilen, Splits und dem Experiment-Launcher passen."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from pedestrian_fm.data import (
    DATASET_PROFILES,
    DATASET_SPLITS,
    DATASET_SUBSETS,
    interim_location,
)

ROOT = Path(__file__).resolve().parents[1]


def test_every_trainable_dataset_has_profile_splits_and_unique_subset():
    assert set(DATASET_SUBSETS) <= set(DATASET_PROFILES)
    assert set(DATASET_SUBSETS) <= set(DATASET_SPLITS)
    # Gleiche Kurznamen wuerden vorverarbeitete Szenen eines anderen Datensatzes ueberschreiben.
    assert len(set(DATASET_SUBSETS.values())) == len(DATASET_SUBSETS)


def test_splits_are_disjoint_per_dataset():
    for dataset, splits in DATASET_SPLITS.items():
        names = [name for recordings in splits.values() for name in recordings]
        assert len(names) == len(set(names)), f"{dataset}: Aufnahme in mehreren Splits"
        assert set(splits) == {"train", "val", "test"}


@pytest.mark.parametrize("dataset", sorted(DATASET_SUBSETS))
def test_interim_location_follows_the_naming_convention(dataset):
    directory, subset = interim_location(dataset)
    assert subset == DATASET_SUBSETS[dataset]
    assert directory == f"data/interim/moflow_{subset}"


def test_launcher_uses_the_same_subset_names():
    """``scripts/run_experiment.py`` fuehrt die Zuordnung noch einmal (Cluster-Upload-Liste)."""
    tree = ast.parse((ROOT / "scripts" / "run_experiment.py").read_text(encoding="utf-8"))
    mapping = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "SUBSET_OF_DATASET" for t in node.targets)
    )
    assert mapping == DATASET_SUBSETS
