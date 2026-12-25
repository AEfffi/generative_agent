"""Student v2 (27.11.): eigenes Rauschen je Zukunft, Konfiguration, Abgleich Teacher/Student, Argumente, Speicher.

Alles ist nur auf Wunsch eingeschaltet. Den alten Weg (Student aus D1) prüfen ``test_student.py`` und der bitgenaue
Vergleich mit den gespeicherten Vorhersagen der alten Modelle (``outputs/moflow_v2_sicherung_20261127/referenz``).
"""

import copy
import io
import logging
import math
from contextlib import redirect_stdout
from types import SimpleNamespace

import pytest
import torch
import yaml

import moflow_objectives
from moflow_objectives import student
from moflow_objectives.variants import DECODER_V2

from models.backbone_juelich import JuelichIMLETransformer

CONFIGS = moflow_objectives.ROOT / "moflow_objectives" / "configs"
WORKSHOP = moflow_objectives.ROOT / "outputs" / "moflow_student_v2_bau"  # nicht in Git
PROBE = WORKSHOP / "probe_teacher_D2"  # kleiner Teacher D2 (2 Epochen auf 8 Szenen), nur zum Durchlaufen
STATS = WORKSHOP / "messdaten" / "mem_batches.pt"  # Normierung aus train (Decoder v2 braucht die Lageskala)
PAST_MIN = [-10.0, -5.0, -1.0, -1.0, -2.0, -2.0]  # Testwerte: die ersten zwei Kanäle sind die absolute Lage
PAST_MAX = [10.0, 5.0, 1.0, 1.0, 2.0, 2.0]
SMALL_V2 = {"USE_SCENE_CENTER": False, "USE_SCENE_HIDDEN": False, "LOCAL_PAIR_ATTENTION": True,
            "NUM_SOCIAL_HEADS": 2, "PAIR_MLP_DIM": 8, "PAIR_VALUE_DIM": 4}
B, M, K, A, D = 2, 3, 4, 3, 16  # Szenen, Kandidaten, Zukünfte, Personen, Breite (klein)


class AttrDict(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


def load(name):
    return yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))


def tiny_student(per_mode_noise, decoder_v2=False, seed=0):
    decoder = AttrDict(NAME="JointAutoregressiveDecoder", D_MODEL=D, NUM_DECODER_BLOCKS=1, NUM_PLAN_BLOCKS=1,
                       NUM_ATTN_HEAD=2, DROPOUT_OF_ATTN=0.0, MAX_ACCELERATION_MPS2=4.0, SOCIAL_RADIUS_M=4.0)
    if decoder_v2:
        decoder.update(SMALL_V2)
    model = AttrDict(USE_AGENT_ORDER_EMBEDDING=False, NUM_PROPOSED_QUERY=K, MODEL_OUT_DIM=6, REGRESSION_MLPS=[16, 6],
                     CLASSIFICATION_MLPS=[16, 1], MOTION_DECODER=decoder,
                     CONTEXT_ENCODER=AttrDict(D_MODEL=D, AGENTS=1, PAST_FRAMES=8, NUM_ATTN_LAYERS=1,
                                              NUM_ATTN_HEAD=2, DROPOUT_OF_ATTN=0.0))
    if per_mode_noise is not None:
        model["PER_MODE_NOISE"] = per_mode_noise
    config = AttrDict(future_frames=3, target_dt=0.4, data_norm="min_max", fut_traj_min=[-5.0, -5.0],
                      fut_traj_max=[5.0, 5.0], past_traj_min=PAST_MIN, past_traj_max=PAST_MAX,
                      normalize_context=True, objective="set", denoising_head_preds=K, num_to_gen=M)
    torch.manual_seed(seed)
    return JuelichIMLETransformer(model, logging.getLogger("test_student_v2"), config).eval()


def scene(seed=1):
    generator = torch.Generator().manual_seed(seed)
    past = torch.randn(B, A, 8, 6, generator=generator)
    mask = torch.ones(B, A, dtype=torch.bool)
    return {"past_traj_original_scale": past, "past_traj": past.clone(), "context_mask": mask,
            "prediction_mask": mask.clone(), "past_valid_mask": mask[:, :, None].expand(B, A, 8).clone(),
            "agent_ids": torch.arange(1, A + 1).expand(B, A).clone()}


def count_randn(monkeypatch):
    shapes, original = [], torch.randn

    def patched(*size, **kwargs):
        shapes.append(tuple(size[0]) if len(size) == 1 and not isinstance(size[0], int) else tuple(size))
        return original(*size, **kwargs)

    monkeypatch.setattr(torch, "randn", patched)
    return shapes


# B1 · Rauschen ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("switch", [None, False])
def test_default_draws_one_noise_vector_per_candidate_as_before(monkeypatch, switch):
    model, batch = tiny_student(switch), scene()
    shapes = count_randn(monkeypatch)
    output = model(batch, num_to_gen=M)
    assert shapes == [(B, M, D)] and model.per_mode_noise is False
    assert output.shape == (B, M, K, A, 3 * 2)


def test_per_mode_noise_draws_once_and_keeps_the_weights(monkeypatch):
    old, new, batch = tiny_student(None), tiny_student(True), scene()
    assert {key: value.shape for key, value in old.state_dict().items()} == \
        {key: value.shape for key, value in new.state_dict().items()}
    new.load_state_dict(old.state_dict(), strict=True)  # alte Gewichte laden unverändert
    shapes = count_randn(monkeypatch)
    assert new(batch, num_to_gen=M).shape == (B, M, K, A, 6)
    new.train()  # im Training kommt M aus der Konfiguration
    new(batch)
    assert shapes == [(B, M, K * D), (B, M, K * D)]


@pytest.mark.parametrize("switch", [False, True])
def test_the_one_draw_reaches_the_noise_mlp_unchanged(monkeypatch, switch):
    model, batch = tiny_student(switch), scene()
    size = (B, M, K * D) if switch else (B, M, D)
    known = torch.arange(math.prod(size), dtype=torch.float32).reshape(size) / 1000.0
    monkeypatch.setattr(torch, "randn", lambda *args, **kwargs: known.clone())
    seen = []
    model.noisy_vec_mlp.register_forward_hook(lambda module, inputs, output: seen.append(inputs[0].detach()))
    model(batch, num_to_gen=M)
    assert len(seen) == 1
    assert torch.equal(seen[0], known.view(B, M, K, D) if switch else known)
    if switch:  # Zukunft k bekommt genau ihren eigenen Abschnitt der Ziehung
        assert torch.equal(seen[0][:, :, 1], known[:, :, D:2 * D])


def randomize_decoder(model):
    """Ausgabeschichten starten mit Nullen (konstante Geschwindigkeit): zufällig neu, damit das Rauschen wirkt."""
    with torch.no_grad():
        for parameter in model.motion_decoder.parameters():
            parameter.normal_(0.0, 0.3)
        model.motion_query_embedding.weight.zero_()  # alle Anfragen gleich: Unterschiede nur noch vom Rauschen


@pytest.mark.parametrize("decoder_v2", [False, True])
def test_per_mode_noise_separates_the_futures_and_follows_the_persons(decoder_v2):
    batch, spread = scene(), {}
    for switch in (False, True):
        model = tiny_student(switch, decoder_v2=decoder_v2)
        randomize_decoder(model)
        torch.manual_seed(5)
        output = model(batch, num_to_gen=M)  # [B, M, K, A, F*D]
        spread[switch] = (output - output[:, :, :1]).abs().amax().item()
    # v1: dieselbe Zukunft für alle K (gemessen: Abstand 0); v2: verschiedene (gemessen 5e-4 bis 1e-3)
    assert spread[False] < 1e-6 and spread[True] > 1e-4

    order = torch.tensor([2, 0, 1])
    torch.manual_seed(5)
    base = model(batch, num_to_gen=M)
    torch.manual_seed(5)
    moved = model({key: value[:, order] for key, value in batch.items()}, num_to_gen=M)
    assert torch.allclose(moved, base[:, :, :, order], atol=1e-6)


# B2 · Konfiguration ----------------------------------------------------------------------------------------

def test_v2_config_is_the_base_config_with_the_planned_changes():
    base, v2 = load("student_bi2009_base.yml"), load("student_bi2009_v2.yml")
    d2_model = copy.deepcopy(load("teacher_bi2009_base.yml")["MODEL"])
    d2_model["MOTION_DECODER"].update(DECODER_V2)  # so baut variants.variant_config den Teacher D2
    assert v2["MODEL"] == {**d2_model, "PER_MODE_NOISE": True}
    changed = {key for key in set(base) | set(v2) if base.get(key) != v2.get(key)}
    assert changed == {"MODEL", "description", "loss_reg_agent_aux_weight", "num_to_gen", "train_batch_size",
                       "test_batch_size", "gradient_accumulate_every", "use_ema_eval"}
    assert all(v2[key] == 0.0 for key in student.RULE_WEIGHTS)  # Entscheidung 12.11.: keine Regeln
    assert v2["loss_reg_agent_aux_weight"] == 0.0  # rein szenenweise wie D2
    assert (v2["num_to_gen"], v2["train_batch_size"], v2["test_batch_size"]) == (16, 1, 1)
    assert v2["gradient_accumulate_every"] == 4 and v2["use_ema_eval"] is True


# B3 · Abgleich, Argumente, Speicher ------------------------------------------------------------------------

def teacher_config(v2=False, changes=None):
    """``*_updated.yml`` wie nach einem Teacher-Lauf: Basis, beim Lauf ergänzte Schlüssel, wahlweise Decoder v2."""
    config = load("teacher_bi2009_base.yml")
    config["MODEL"].update({"DROPOUT": None, "NUM_LAYERS": None, "USE_PRE_NORM": False})
    if v2:
        config["MODEL"]["MOTION_DECODER"].update(DECODER_V2)
    config.update({"data_norm": "min_max", "rotate": False, "normalize_context": True, "subset": "bi2009",
                   "sampling_steps": 10})
    for key, value in (changes or {}).items():  # "MODEL.MOTION_DECODER.X" oder "x"
        *parents, last = key.split(".")
        target = config
        for parent in parents:
            target = target[parent]
        target[last] = value
    return config


def test_teacher_and_student_must_describe_the_same_model():
    base, v2 = load("student_bi2009_base.yml"), load("student_bi2009_v2.yml")
    assert student.match_teacher(teacher_config(), base, "bi2009") == []
    assert student.match_teacher(teacher_config(v2=True), v2, "bi2009") == []
    assert any("LOCAL_PAIR_ATTENTION" in line for line in student.match_teacher(teacher_config(v2=True), base, "bi2009"))
    assert any("LOCAL_PAIR_ATTENTION" in line for line in student.match_teacher(teacher_config(), v2, "bi2009"))
    # nur Speicher: ein Teacher ohne Checkpointing passt trotzdem; 4.8 ist dasselbe wie 4.800000000000001
    assert student.match_teacher(teacher_config(True, {"MODEL.MOTION_DECODER.SOCIAL_CHECKPOINT": False}), v2,
                                 "bi2009") == []
    assert student.match_teacher(teacher_config(changes={"MODEL.MOTION_DECODER.TTC_HORIZON_S": 4.8}), base,
                                 "bi2009") == []
    for changes in ({"normalize_context": False}, {"data_norm": "sqrt"}, {"rotate": True}, {"MODEL.USE_PRE_NORM": True},
                    {"subset": "uni2009"}, {"future_frames": 10}, {"MODEL.CONTEXT_ENCODER.D_MODEL": 64}):
        assert len(student.match_teacher(teacher_config(changes=changes), base, "bi2009")) == 1, changes


def make_teacher_run(root, config, checkpoint="best_avg"):
    run = root / "teacher_D2" / "D2_run"
    (run / "models").mkdir(parents=True)
    (run / "teacher_D2_updated.yml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (run / "models" / f"checkpoint_{checkpoint}.pt").write_bytes(b"x")
    return run.parent


def dry_run(tmp_path, teacher, base_config, *extra):
    data = tmp_path / "raw"
    (data / "original" / "bi2009").mkdir(parents=True, exist_ok=True)
    for split in student.SPLITS:
        (data / "original" / "bi2009" / f"bi2009_{split}.pkl").write_bytes(split.encode())
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        student.main(["--step", "samples", "--dry-run", "--teacher-run", str(teacher), "--checkpoint", "best_avg",
                      "--output-root", str(tmp_path / "out"), "--imle-data-dir", str(tmp_path / "imle"),
                      "--data-dir", str(data), "--allow-other-data", "--base-config", str(CONFIGS / base_config),
                      *extra])
    return buffer.getvalue()


def test_dry_run_checks_the_match_and_shows_the_resolved_settings(tmp_path):
    teacher = make_teacher_run(tmp_path / "d2", teacher_config(v2=True))
    text = dry_run(tmp_path, teacher, "student_bi2009_v2.yml")
    assert "Batch 1, M = 16" in text and "--batch_size 1" in text and "--num_to_gen 16" in text
    assert "zu viel für eine 12-GB-Karte" in text
    assert not (tmp_path / "out").exists() and not (tmp_path / "imle").exists()  # nur prüfen
    with pytest.raises(SystemExit, match="LOCAL_PAIR_ATTENTION"):
        dry_run(tmp_path, teacher, "student_bi2009_base.yml")

    old = make_teacher_run(tmp_path / "d1", teacher_config())
    with pytest.raises(SystemExit, match="LOCAL_PAIR_ATTENTION"):
        dry_run(tmp_path, old, "student_bi2009_v2.yml")
    text = dry_run(tmp_path, old, "student_bi2009_base.yml", "--num-to-gen", "12")
    assert "Batch 2, M = 12" in text and "--batch_size 2" in text and "--num_to_gen 12" in text


def train_args(*extra):
    return student.parse_args(["--step", "train", "--teacher-run", "t", "--output-root", "o", "--imle-data-dir", "d",
                               *extra])


def test_batch_and_candidates_come_from_the_config_unless_set(tmp_path):
    for config, expected in (("student_bi2009_base.yml", ("2", "8")), ("student_bi2009_v2.yml", ("1", "16"))):
        args = train_args()
        student.resolve_from_config(args, load(config))
        arguments = student.student_arguments(args, tmp_path / "s.yml", tmp_path / "data", tmp_path / "w.pt", "D2")
        pairs = dict(zip(arguments, arguments[1:]))
        assert (pairs["--batch_size"], pairs["--num_to_gen"]) == expected
    args = train_args("--num-to-gen", "12", "--batch-size", "2")
    student.resolve_from_config(args, load("student_bi2009_v2.yml"))
    assert (args.batch_size, args.num_to_gen) == (2, 12)  # ausdrückliche Schalter gehen vor
    args = train_args()
    student.resolve_from_config(args, {})
    assert (args.batch_size, args.num_to_gen) == (student.OLD_BATCH_SIZE, student.OLD_NUM_TO_GEN) == (2, 8)


def test_teacher_checkpoint_best_avg_is_accepted_and_found(tmp_path):
    assert train_args("--checkpoint", "best_avg").checkpoint == "best_avg"
    run = tmp_path / "run"
    (run / "models").mkdir(parents=True)
    (run / "teacher_D2_updated.yml").write_text("sampling_steps: 10\n", encoding="utf-8")
    (run / "models" / "checkpoint_best_avg.pt").write_bytes(b"x")
    assert student.teacher_files(tmp_path, "best_avg")[1] == run / "models" / "checkpoint_best_avg.pt"


def test_memory_estimate_needs_the_large_card_for_sixteen_candidates():
    v2, base = load("student_bi2009_v2.yml"), load("student_bi2009_base.yml")
    assert student.memory_estimate_gib(v2, 1, 16) == (pytest.approx(16 * 0.69 + 1.5), "v2")
    assert student.memory_estimate_gib(v2, 1, 16)[0] > student.SMALL_CARD_GIB
    assert student.memory_estimate_gib(v2, 1, 12)[0] <= student.SMALL_CARD_GIB
    gib, kind = student.memory_estimate_gib(base, 2, 8)  # Student aus D1: lief auf einer 46-GB-Karte
    assert kind == "v1" and gib > student.SMALL_CARD_GIB


# T8 · Gewichte aus dem Probe-Teacher D2 --------------------------------------------------------------------

def build_from_probe(config_name):
    from easydict import EasyDict

    import imle_juelich

    _, weights = student.teacher_files(PROBE, "best_avg")
    cfg = EasyDict(load(config_name))
    cfg.update(device="cpu", num_to_gen=16, loss_reg_chamfer_weight=1.0, loss_reg_gt_weight=0.0,
               loss_reg_reduction="mean", loss_reg_squared=False,
               **torch.load(STATS, weights_only=False)["stats"])
    logger = logging.getLogger("test_student_v2.uebernahme")
    model = imle_juelich.build_network(cfg, SimpleNamespace(load_pretrained=True, ckpt_path=str(weights)), logger)
    teacher = {key.replace("model.", "", 1): value
               for key, value in torch.load(weights, map_location="cpu")["model"].items()}
    return model.model.state_dict(), teacher


@pytest.mark.skipif(not (PROBE.is_dir() and STATS.is_file()), reason="Probe-Teacher D2 und Messdaten nur lokal")
def test_student_v2_takes_over_every_context_and_decoder_tensor_of_teacher_d2(caplog):
    state, teacher = build_from_probe("student_bi2009_v2.yml")
    taken = [key for key in state if "context_encoder" in key or ("motion_decoder" in key and "adaLN" not in key)]
    assert len(taken) > 100
    assert all(key in teacher and torch.equal(state[key], teacher[key]) for key in taken)
    assert "Skipped" not in caplog.text
    build_from_probe("student_bi2009_base.yml")  # falsche Konfiguration: Decoder bliebe teils ungelernt
    assert "Skipped" in caplog.text
