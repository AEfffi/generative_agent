"""Datenkarte: Kennzahlen eines kleinen, vollstaendig bekannten Datensatzes."""

from __future__ import annotations

import pytest

import simple_social_step  # noqa: F401  (richtet moflow_official-Pfad ein)
from model_comparison import dataset_card
from pedestrian_fm.data.unify import build_socialgan_pickle, save_socialgan_pickle


def test_discover_finds_complete_datasets_only(synthetic_interim):
    prepared = synthetic_interim
    (prepared / "moflow_unfinished" / "original" / "half").mkdir(parents=True)
    (prepared / "moflow_unfinished" / "original" / "half" / "half_train.pkl").write_bytes(b"")
    found = dataset_card.discover(prepared)
    assert list(found) == ["tiny"]
    assert found["tiny"][1] == "tiny"


def test_card_reports_measured_scales(synthetic_interim):
    prepared = synthetic_interim
    directory = str((prepared / "moflow_tiny").resolve())
    card = dataset_card.build_card(directory, "tiny", with_acceleration=True)
    assert card["past_frames"] == 8 and card["future_frames"] == 12 and card["dt"] == 0.4
    assert card["recording_overlap_between_splits"] == []
    assert card["thinned"] is False
    # Konstante Geschwindigkeit 1 m/s ueber 0,4-s-Schritte: Median exakt 1 m/s.
    assert card["speed_mps"]["median"] == pytest.approx(1.0, abs=1e-3)
    assert card["speed_mps"]["share_standing"] == 0.0
    assert card["full_history_share_train"] > 0.5
    # Konstante Geschwindigkeit: Beschleunigung null -- bis auf den seltenen ersten
    # Schritt einer Person, die mit nur einem Punkt eintritt (Geschwindigkeit
    # unbekannt, Ziel v/dt = 2,5 m/s^2). Auf echten Daten sind das 0,2 % der Ziele.
    assert card["acceleration"]["scale_mps2"] < 0.2
    assert card["normalised_future_std"]["pooled"] > 0
    # Zwei Personen, die sich mit 1 m/s auf verschiedenen Spuren (y = 1,5 und 2,0 m) begegnen:
    # naeher als der Spurabstand von 0,5 m kommen sie sich am Anker nie.
    nearest = card["nearest_neighbour_m"]
    assert nearest["p1"] >= 0.5 - 1e-6 and nearest["share_below_0.4m"] == 0.0
    assert set(card["splits"]) == {"train", "val", "test"}


def test_overlapping_recordings_are_reported(tmp_path, synthetic_recording):
    root = tmp_path / "interim" / "moflow_leaky" / "original" / "leaky"
    for split in ("train", "val", "test"):
        data = build_socialgan_pickle({"same_recording": synthetic_recording("same_recording", 1.0)}, obs_len=8, pred_len=12)
        data.update(scene_stride=1, max_train_context_slots=None, max_eval_context_slots=None,
                    source_dataset="synthetic", target_dt=0.4, mask_contract="v2")
        save_socialgan_pickle(data, root / f"leaky_{split}.pkl")
    card = dataset_card.build_card(str((tmp_path / "interim" / "moflow_leaky").resolve()), "leaky",
                                   with_acceleration=False)
    assert card["recording_overlap_between_splits"] == ["same_recording"]


def test_thinned_dataset_is_flagged_in_table(synthetic_interim):
    prepared = synthetic_interim
    directory = str((prepared / "moflow_tiny").resolve())
    card = dataset_card.build_card(directory, "tiny", with_acceleration=False)
    thinned = {**card, "thinned": True, "pickle": {**card["pickle"], "scene_stride": 20}}
    table = dataset_card.format_cards({"voll": card, "duenn": thinned})
    assert "synthetic / 20 *" in table
    assert "ausgeduennt" in table
    assert "ausgeduennt" not in dataset_card.format_cards({"voll": card})
