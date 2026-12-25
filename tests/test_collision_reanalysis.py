"""Robustheit der Kollisions-Neuauswertung: Zusammenfassung und Jobskript.

Die Zusammenfassung darf nur dann eine Vergleichstabelle erzeugen, wenn alle
vier Varianten wirklich auf derselben Grundlage ausgewertet wurden. Alles
andere muss mit einer lesbaren Meldung abbrechen, statt still eine unfaire
Tabelle zu schreiben.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from saliency.collision_metrics import joint_collision_metrics
from scripts.summarize_collision_reanalysis import (
    VARIANTS,
    ComparabilityError,
    _aggregates,
    _read_rows,
    summarize,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_SCRIPT = REPO_ROOT / "scripts" / "select_checkpoint.sh"


def _collision_metrics(
    *, contact: bool, steps: int = 2, thresholds=None, usable: bool = True
):
    """Drei Personen; bei ``contact`` laeuft Person 1 auf Person 0 zu.

    Die Ground Truth ist in beiden Faellen dieselbe (Minimalabstand 0,35 m),
    damit modellunabhaengige Groessen zwischen Varianten identisch bleiben.
    ``usable=False`` liefert unbrauchbare Vorhersagen (NaN/Inf).
    """

    anchors = np.asarray([[0.0, 0.0], [1.0, 0.0], [5.0, 0.0]])
    predictions = np.repeat(anchors[None, :, None, :], steps, axis=2)
    predictions = np.repeat(predictions, 2, axis=0).copy()
    if not usable:
        predictions[:] = np.nan
        predictions[0, 0, 0] = [np.inf, 0.0]
    elif contact:
        predictions[0, 1, -1] = [0.1, 0.0]
    future = np.repeat(anchors[:, None, :], steps, axis=1).copy()
    future[1, -1] = [0.35, 0.0]
    kwargs = {} if thresholds is None else {"thresholds_m": thresholds}
    return joint_collision_metrics(
        predictions=predictions,
        anchors=anchors,
        future=future,
        future_valid=np.ones((3, steps), dtype=bool),
        selected_mode=0,
        target_agent_index=0,
        partner_agent_index=1,
        **kwargs,
    )


def _summary(
    *,
    variant: str,
    start_frame: int,
    scene_index: int = 4,
    recording: str = "bi2009_corridor",
    contact: bool = True,
    steps: int = 2,
    thresholds=None,
    usable: bool = True,
    target_agent_id: int = 11,
    partner_agent_id: int = 12,
) -> dict:
    model_kind = variant.split("/")[1]
    return {
        "model_kind": model_kind,
        "checkpoint": f"outputs/{variant}/models/checkpoint_best.pt",
        "model_config": f"outputs/{variant}/config.yaml",
        "selection": {
            "scene_index": scene_index,
            "recording_name": recording,
            "start_frame": start_frame,
            "target_agent_index": 0,
            "partner_agent_index": 1,
            "target_agent_id": target_agent_id,
            "partner_agent_id": partner_agent_id,
            "strict_agents": 3,
            "context_agents": 3,
            "closest_distance_m": 0.35,
            "closest_step": steps,
            "recording_start_frame": 0,
            "recording_end_frame": 400,
            "recording_time_fraction": 0.5,
        },
        "selected_joint_mode": 0,
        "joint_mode_ade_m": 0.5,
        "target_mode_ade_m": 0.4,
        "target_best_mode": 0,
        "collision_metrics": _collision_metrics(
            contact=contact, steps=steps, thresholds=thresholds, usable=usable
        ),
    }


def _write_summary(root: Path, variant: str, ordinal: int, summary: dict):
    directory = root / variant
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"teacher_vector_field_anchor_{ordinal:02d}.json"
    path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return path


def _build_tree(root: Path, *, anchors=(100, 200), **overrides) -> Path:
    """Vier vollstaendige, vergleichbare Varianten schreiben."""

    for variant in VARIANTS:
        for ordinal, start_frame in enumerate(anchors, start=1):
            _write_summary(
                root,
                variant,
                ordinal,
                _summary(
                    variant=variant, start_frame=start_frame, **overrides
                ),
            )
    return root


def test_summarize_writes_all_artifacts_and_aggregates_contact_rates(tmp_path):
    root = _build_tree(tmp_path / "run")
    aggregates = summarize(root, expected_anchors=2, plot=False)

    assert {item["variant"] for item in aggregates} == set(VARIANTS)
    for item in aggregates:
        assert item["anchors"] == 2
        # Drei Personen ergeben drei moegliche Paare je Anker.
        assert item["possible_pairs_across_anchors"] == 6
        assert item["predicted_pairs_lt_0_2m"] == 2
        assert item["predicted_new_pairs_lt_0_2m"] == 2
        assert item["predicted_new_pair_rate_lt_0_2m"] == pytest.approx(2 / 6)
        # Die echte Zukunft bleibt bei 0,35 m: nichts unter 0,2 m, aber ein
        # neues Paar unter 0,4 m je Anker.
        assert item["ground_truth_pairs_lt_0_2m"] == 0
        assert item["ground_truth_new_pairs_lt_0_4m"] == 2
        assert item["ground_truth_new_pair_rate_lt_0_4m"] == pytest.approx(
            2 / 6
        )
        # Der zweite von zwei Modi bleibt ohne Nahkontakt.
        assert item["collision_free_selected_anchors_lt_0_2m"] == 0
        assert item["mean_selected_pair_predicted_min_distance_m"] == (
            pytest.approx(0.1)
        )
        assert item["mean_selected_pair_ground_truth_min_distance_m"] == (
            pytest.approx(0.35)
        )

    assert (root / "collision_comparison.csv").is_file()
    assert (root / "collision_report.md").is_file()
    written = json.loads(
        (root / "collision_comparison.json").read_text(encoding="utf-8")
    )
    assert written["anchors"] == [
        {"recording_name": "bi2009_corridor", "start_frame": 100},
        {"recording_name": "bi2009_corridor", "start_frame": 200},
    ]
    report = (root / "collision_report.md").read_text(encoding="utf-8")
    assert "Nahkontakt-Proxys" in report
    assert "33.333%" in report
    # Die Definition darf nicht zur "sicheren Kollision" hochgestuft werden.
    assert "kein Nachweis einer physischen" in report


def test_contact_rate_counts_pairs_not_anchors(tmp_path):
    """Die Rate teilt nahe Paare durch alle moeglichen Paare aller Anker."""

    root = tmp_path / "run"
    for variant in VARIANTS:
        _write_summary(
            root, variant, 1, _summary(variant=variant, start_frame=100)
        )
        _write_summary(
            root,
            variant,
            2,
            _summary(variant=variant, start_frame=200, contact=False),
        )
    rows = _read_rows(root)
    aggregates = _aggregates(rows, ("0.2", "0.4"))
    for item in aggregates:
        assert item["predicted_pairs_lt_0_2m"] == 1
        assert item["possible_pairs_across_anchors"] == 6
        assert item["predicted_pair_rate_lt_0_2m"] == pytest.approx(1 / 6)
        # Ein Anker ohne jeden Nahkontakt der gewaehlten Vorhersage.
        assert item["collision_free_selected_anchors_lt_0_2m"] == 1


def test_unusable_predictions_stay_missing_instead_of_becoming_numbers(
    tmp_path,
):
    """NaN/Inf-Vorhersagen duerfen weder NaN ins JSON noch 0 m in den Report

    schreiben. Fehlend bleibt fehlend.
    """

    root = _build_tree(tmp_path / "run", usable=False)
    aggregates = summarize(root, expected_anchors=2, plot=False)

    for item in aggregates:
        assert item["mean_predicted_min_distance_m"] is None
        assert item["mean_selected_pair_predicted_min_distance_m"] is None
        assert item["predicted_observed_pairs_across_anchors"] == 0
        assert item["predicted_pairs_lt_0_2m"] == 0
        # Die echte Zukunft bleibt auswertbar.
        assert item["ground_truth_observed_pairs_across_anchors"] == 6
        assert item["mean_ground_truth_min_distance_m"] == pytest.approx(0.35)

    text = (root / "collision_comparison.json").read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    assert json.loads(text)["aggregates"][0]["mean_target_ade_m"] == 0.4
    report = (root / "collision_report.md").read_text(encoding="utf-8")
    assert "n/a / 0.350" in report


def test_summarize_rejects_different_scene_anchors(tmp_path):
    root = tmp_path / "run"
    for variant in VARIANTS:
        frames = (100, 200) if variant != "transfer/teacher" else (100, 300)
        for ordinal, start_frame in enumerate(frames, start=1):
            _write_summary(
                root,
                variant,
                ordinal,
                _summary(variant=variant, start_frame=start_frame),
            )

    with pytest.raises(ComparabilityError) as error:
        summarize(root, plot=False)
    message = str(error.value)
    assert "Transfer Teacher (50 Ep.)" in message
    assert "bi2009_corridor@frame 200" in message
    assert "bi2009_corridor@frame 300" in message


def test_summarize_rejects_duplicate_anchors_in_one_variant(tmp_path):
    root = _build_tree(tmp_path / "run")
    # Ein Ueberbleibsel eines aelteren Laufs mit demselben Anker.
    _write_summary(
        root,
        "native/student",
        7,
        _summary(variant="native/student", start_frame=100),
    )

    with pytest.raises(ComparabilityError, match="kommt 2-mal vor"):
        summarize(root, plot=False)


def test_summarize_rejects_a_different_prediction_horizon(tmp_path):
    root = tmp_path / "run"
    for variant in VARIANTS:
        steps = 2 if variant.startswith("native") else 3
        for ordinal, start_frame in enumerate((100, 200), start=1):
            _write_summary(
                root,
                variant,
                ordinal,
                _summary(
                    variant=variant, start_frame=start_frame, steps=steps
                ),
            )

    with pytest.raises(ComparabilityError, match="Vorhersagehorizont"):
        summarize(root, plot=False)


def test_summarize_rejects_different_thresholds(tmp_path):
    root = tmp_path / "run"
    for variant in VARIANTS:
        thresholds = None if variant != "native/teacher" else (0.2, 0.4)
        for ordinal, start_frame in enumerate((100, 200), start=1):
            _write_summary(
                root,
                variant,
                ordinal,
                _summary(
                    variant=variant,
                    start_frame=start_frame,
                    thresholds=thresholds,
                ),
            )

    with pytest.raises(ComparabilityError, match="Schwellenwerte"):
        summarize(root, plot=False)


def test_summarize_rejects_a_different_encounter_pair(tmp_path):
    root = tmp_path / "run"
    for variant in VARIANTS:
        partner = 12 if variant != "transfer/student" else 44
        for ordinal, start_frame in enumerate((100, 200), start=1):
            _write_summary(
                root,
                variant,
                ordinal,
                _summary(
                    variant=variant,
                    start_frame=start_frame,
                    partner_agent_id=partner,
                ),
            )

    with pytest.raises(ComparabilityError, match="Begegnungspartner"):
        summarize(root, plot=False)


def test_summarize_rejects_a_wrong_anchor_count(tmp_path):
    root = _build_tree(tmp_path / "run")
    with pytest.raises(ComparabilityError, match="statt 3 Anker"):
        summarize(root, expected_anchors=3, plot=False)


def test_summarize_reports_missing_and_broken_json(tmp_path):
    root = _build_tree(tmp_path / "run")
    shutil.rmtree(root / "transfer/teacher")
    with pytest.raises(FileNotFoundError, match="Verzeichnis fehlt"):
        summarize(root, plot=False)

    root = _build_tree(tmp_path / "empty_dir")
    for path in (root / "native/teacher").glob("*.json"):
        path.unlink()
    with pytest.raises(FileNotFoundError, match="Keine Vektorfeld-JSONs"):
        summarize(root, plot=False)

    root = _build_tree(tmp_path / "broken")
    broken = next((root / "native/student").glob("*.json"))
    broken.write_text('{"model_kind": "student",', encoding="utf-8")
    with pytest.raises(ValueError, match="kein gueltiges JSON") as error:
        summarize(root, plot=False)
    assert broken.name in str(error.value)


def test_summarize_reports_incomplete_json_fields(tmp_path):
    root = _build_tree(tmp_path / "no_collision")
    path = next((root / "native/student").glob("*.json"))
    data = json.loads(path.read_text(encoding="utf-8"))
    data.pop("collision_metrics")
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="keine collision_metrics"):
        summarize(root, plot=False)

    root = _build_tree(tmp_path / "no_ade")
    path = next((root / "native/teacher").glob("*.json"))
    data = json.loads(path.read_text(encoding="utf-8"))
    data.pop("target_mode_ade_m")
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="target_mode_ade_m"):
        summarize(root, plot=False)

    root = _build_tree(tmp_path / "no_steps")
    path = next((root / "transfer/student").glob("*.json"))
    data = json.loads(path.read_text(encoding="utf-8"))
    data["collision_metrics"]["selected_mode"].pop("steps")
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="'steps' fehlt") as error:
        summarize(root, plot=False)
    assert "neu laufen" in str(error.value)

    root = _build_tree(tmp_path / "nan_ade")
    path = next((root / "transfer/teacher").glob("*.json"))
    data = json.loads(path.read_text(encoding="utf-8"))
    data["joint_mode_ade_m"] = float("nan")
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="nicht endlich"):
        summarize(root, plot=False)


def test_summarize_does_not_write_anything_when_it_aborts(tmp_path):
    root = _build_tree(tmp_path / "run")
    path = next((root / "native/student").glob("*.json"))
    data = json.loads(path.read_text(encoding="utf-8"))
    data["selection"]["scene_index"] = 99
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ComparabilityError, match="scene_index"):
        summarize(root, plot=False)
    assert not (root / "collision_comparison.csv").exists()
    assert not (root / "collision_report.md").exists()
    assert not (root / "collision_comparison.json").exists()


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash fehlt")
class TestCheckpointSelection:
    """`find -print -quit` darf nicht zufaellig einen Lauf auswaehlen."""

    @staticmethod
    def _run(search_dir, override="", label="Test"):
        command = (
            f'source "{CHECKPOINT_SCRIPT}"; '
            f'select_checkpoint "{label}" "{search_dir}" '
            f'"models/checkpoint_best.pt" "{override}"'
        )
        return subprocess.run(
            ["bash", "-c", command],
            capture_output=True,
            text=True,
            check=False,
        )

    @staticmethod
    def _make_checkpoint(root: Path, run: str) -> Path:
        path = root / run / "models" / "checkpoint_best.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("stub", encoding="utf-8")
        return path

    def test_exactly_one_checkpoint_is_returned(self, tmp_path):
        expected = self._make_checkpoint(tmp_path, "run_a")
        result = self._run(tmp_path)
        assert result.returncode == 0
        assert result.stdout.strip() == str(expected)

    def test_several_checkpoints_abort_and_list_all_candidates(self, tmp_path):
        first = self._make_checkpoint(tmp_path, "run_a")
        second = self._make_checkpoint(tmp_path, "run_b")
        result = self._run(tmp_path)
        assert result.returncode != 0
        assert result.stdout.strip() == ""
        assert "2 passende Checkpoints" in result.stderr
        assert str(first) in result.stderr
        assert str(second) in result.stderr

    def test_missing_checkpoint_or_directory_aborts(self, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        result = self._run(empty)
        assert result.returncode != 0
        assert "kein Checkpoint" in result.stderr

        result = self._run(tmp_path / "does_not_exist")
        assert result.returncode != 0
        assert "Suchverzeichnis fehlt" in result.stderr

    def test_explicit_checkpoint_wins_over_the_search(self, tmp_path):
        self._make_checkpoint(tmp_path, "run_a")
        chosen = self._make_checkpoint(tmp_path, "run_b")
        result = self._run(tmp_path, override=str(chosen))
        assert result.returncode == 0
        assert result.stdout.strip() == str(chosen)

    def test_explicit_checkpoint_must_exist(self, tmp_path):
        self._make_checkpoint(tmp_path, "run_a")
        result = self._run(tmp_path, override=str(tmp_path / "nope.pt"))
        assert result.returncode != 0
        assert "explizit gesetzter Checkpoint fehlt" in result.stderr


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash fehlt")
def test_job_script_stays_in_sync_with_its_helpers():
    job = (REPO_ROOT / "bi2009_collision_reanalysis.job").read_text(
        encoding="utf-8"
    )
    syntax = subprocess.run(
        ["bash", "-n", str(REPO_ROOT / "bi2009_collision_reanalysis.job")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert syntax.returncode == 0, syntax.stderr
    # Keine stillschweigende Auswahl eines beliebigen Treffers mehr.
    assert "-print -quit" not in job
    assert "source scripts/select_checkpoint.sh" in job
    # Ankerzahl im Job und in der Pruefung der Zusammenfassung sind gekoppelt.
    assert '--anchor-count "${ANCHOR_COUNT}"' in job
    assert '--expected-anchors "${ANCHOR_COUNT}"' in job
    assert "tests/test_collision_reanalysis.py" in job
