import pytest
import yaml

import moflow_objectives
from moflow_objectives import student

CONFIGS = moflow_objectives.ROOT / "moflow_objectives" / "configs"


def make_run(root, name="run_a", checkpoint="last"):
    run = root / name
    (run / "models").mkdir(parents=True)
    (run / "teacher_D1_updated.yml").write_text("sampling_steps: 10\n", encoding="utf-8")
    (run / "models" / f"checkpoint_{checkpoint}.pt").write_bytes(b"x")
    return run


def test_teacher_name_from_config_file(tmp_path):
    assert student.teacher_name(tmp_path / "teacher_D1_updated.yml") == "D1"
    assert student.teacher_name(tmp_path / "cor_fm_bi2009_updated.yml") == "cor_fm_bi2009"


def test_teacher_files_from_variant_folder_or_run_folder(tmp_path):
    run = make_run(tmp_path)
    found = student.teacher_files(tmp_path, "last")
    assert found == (run / "teacher_D1_updated.yml", run / "models" / "checkpoint_last.pt")
    assert student.teacher_files(run, "last") == found


def test_teacher_files_refuses_missing_checkpoint_and_two_runs(tmp_path):
    make_run(tmp_path, "run_a")
    with pytest.raises(SystemExit):
        student.teacher_files(tmp_path, "best")
    make_run(tmp_path, "run_b")
    with pytest.raises(SystemExit):
        student.teacher_files(tmp_path, "last")


def test_student_config_is_old_recipe_without_rules(tmp_path):
    base = yaml.safe_load((CONFIGS / "student_bi2009_base.yml").read_text(encoding="utf-8"))
    teacher = yaml.safe_load((CONFIGS / "teacher_bi2009_base.yml").read_text(encoding="utf-8"))
    config = student.student_config(base, tmp_path)
    assert config["results_root_dir"] == str(tmp_path) and "results_root_dir" not in base
    # Gleiche Architektur wie der Teacher, sonst passen Kontext und Decoder nicht in den Student.
    assert config["MODEL"] == teacher["MODEL"]
    for key in ("past_frames", "future_frames", "target_dt", "denoising_head_preds", "k_preds"):
        assert config[key] == teacher[key]
    # Entscheidung 12.11.: keine Kollisions- und Abstandsregel; der Anteil je Person ahmt nur den Teacher nach.
    assert all(config[key] == 0.0 for key in student.RULE_WEIGHTS)
    assert config["loss_reg_agent_aux_weight"] == 0.25


def test_student_arguments_follow_the_old_student(tmp_path):
    args = student.parse_args(["--step", "train", "--teacher-run", "t", "--output-root", "o", "--imle-data-dir", "d"])
    arguments = student.student_arguments(args, tmp_path / "student_D1.yml", tmp_path / "data",
                                          tmp_path / "checkpoint_last.pt", "D1")
    pairs = dict(zip(arguments, arguments[1:]))
    assert pairs["--num_to_gen"] == "8" and pairs["--epochs"] == "50" and pairs["--batch_size"] == "2"
    assert float(pairs["--init_lr"]) == 1e-4 and pairs["--loss_reg_reduction"] == "mean"
    assert pairs["--ckpt_path"] == str(tmp_path / "checkpoint_last.pt") and "--load_pretrained" in arguments
    assert pairs["--data_dir"] == str(tmp_path / "data") and pairs["--exp"] == "student_D1"


def test_original_data_is_linked_not_copied_and_conflicts_stop(tmp_path):
    source = tmp_path / "raw" / "original" / "bi2009"
    source.mkdir(parents=True)
    for split in student.SPLITS:
        (source / f"bi2009_{split}.pkl").write_bytes(split.encode())
    target = tmp_path / "student" / "original" / "bi2009"
    student.link_original_data(tmp_path / "raw", target, "bi2009")
    student.link_original_data(tmp_path / "raw", target, "bi2009")  # zweiter Aufruf ändert nichts
    assert all((target / f"bi2009_{split}.pkl").is_symlink() for split in student.SPLITS)
    (target / "bi2009_val.pkl").unlink()
    (target / "bi2009_val.pkl").write_bytes(b"anders")
    with pytest.raises(SystemExit):
        student.link_original_data(tmp_path / "raw", target, "bi2009")


def test_occupied_means_file_or_non_empty_folder(tmp_path):
    assert not student.occupied(tmp_path / "fehlt")
    assert not student.occupied(tmp_path)
    (tmp_path / "a.pkl").write_bytes(b"x")
    assert student.occupied(tmp_path) and student.occupied(tmp_path / "a.pkl")
