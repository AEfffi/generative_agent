"""Prüfungen der W6b-Feinabstimmung (CAT-K im geschlossenen Kreis, ``ego_moflow.finetune``).

Rangfolge „Mitte“ beginnt mit dem Medoid; mit k = 20 ist der erste Schritt genau der Gewinner des Trainings mit echter
Vergangenheit (WTA) mit demselben Korrekturziel; Personen ohne Ziel tragen nichts bei und gehen mit dem Medoid; die
Schritte sind abgetrennt; der Anker ist zu Beginn null und ändert den ersten Gradienten nicht (A und B gepaart); kein
Dropout im Training; der ganze Lauf mit Fortsetzen, Zustand, Formaten und unberührtem Ausgangs-Student.
"""
from __future__ import annotations

import copy
import json
import math

import pytest
import torch

from agent_based_pedestrians.rollout import advance
from agent_based_pedestrians.scenes import file_sha256

from ego_moflow import finetune, train_student
from ego_moflow.config import StudentConfig
from ego_moflow.data import training_windows, unnormalize_delta
from ego_moflow.decide import StudentChooser, fixed_z, medoid_index
from ego_moflow.finetune import FinetuneConfig, closed_loop_step, rank_order, step_loss, train_step
from ego_moflow.model import ScoreHead
from ego_moflow.tests.test_ego_moflow import QUIET, SCALES, Source, batch, run_teacher
from ego_moflow.tests.test_ego_moflow import student as build_student

DT = 0.4
REACH = 0.2


def parts_for(model, config, obs, targets, step=0, known=None, reference=None, head=None):
    reference = reference if reference is not None else frozen(model)
    head = head if head is not None else ScoreHead(model.model_cfg)
    known = known if known is not None else targets.valid[:, :, step] & obs.agents
    return closed_loop_step(model, head, reference, obs, targets.position[:, :, step], known, SCALES, DT, fixed_z(0),
                            config)


def frozen(model):
    copy_ = copy.deepcopy(model).eval()
    copy_.requires_grad_(False)
    return copy_


def test_rank_order_starts_with_the_medoid():
    generator = torch.Generator().manual_seed(0)
    candidates = torch.randn(7, 20, 2, generator=generator)
    candidates[3] = candidates[3, :1]          # alle gleich: Gleichstand, der erste gewinnt
    candidates[5, 4] = candidates[5, 9]        # zwei gleiche Kandidaten
    order = rank_order(candidates)
    assert torch.equal(order[:, 0], medoid_index(candidates.transpose(0, 1)[None])[0])
    assert sorted(order[0].tolist()) == list(range(20)) and int(order[3, 0]) == 0


def test_first_step_with_all_candidates_is_the_teacher_forced_winner():
    torch.manual_seed(0)
    model = build_student().eval()
    obs, targets = batch((3, 1), (4, 2))
    parts = parts_for(model, FinetuneConfig(anchor_weight=0.0, k_rollout=20), obs, targets)
    x_data, delta, valid = training_windows(obs, targets, SCALES, DT, range(1))
    with torch.no_grad():
        out, _, b_index, a_index = model.compact(x_data, noise=fixed_z(0))
    candidates = unnormalize_delta(out[:, 0], SCALES)
    assert torch.allclose(parts["candidates"].detach(), candidates, atol=1e-6)
    known = valid[b_index, a_index]
    assert torch.equal(parts["known"], known)
    error = (candidates - delta[b_index, a_index][:, None]).norm(dim=-1)
    assert torch.equal(parts["winner"][known], error.argmin(1)[known])
    assert torch.equal(parts["nearest"][known], error.argmin(1)[known])
    regression = parts["distance"].gather(1, parts["winner"][:, None])[:, 0].detach()
    assert torch.allclose(regression[known], (error.min(1).values[known].square() + 1e-6).sqrt(), atol=1e-6)


def test_top_k_choice_and_walked_step():
    torch.manual_seed(1)
    model = build_student().eval()
    obs, targets = batch((4, 2))
    config = FinetuneConfig(anchor_weight=0.0, k_rollout=5)
    parts = parts_for(model, config, obs, targets)
    order = rank_order(parts["candidates"].detach())
    for person in range(parts["winner"].shape[0]):
        allowed = order[person, :5].tolist()
        assert int(parts["winner"][person]) in allowed
        best = min(allowed, key=lambda index: float(parts["distance"][person, index]))
        assert int(parts["winner"][person]) == best
    step = parts["displacement"][obs.agents]
    chosen = parts["candidates"].detach().gather(1, parts["winner"][:, None, None].expand(-1, 1, 2))[:, 0]
    assert torch.equal(step, chosen) and not parts["displacement"].requires_grad


def test_persons_without_target_add_nothing_and_walk_the_medoid():
    torch.manual_seed(2)
    model = build_student().eval()
    obs, targets = batch((4, 2))
    config = FinetuneConfig(anchor_weight=1.0)
    reference, head = frozen(model), ScoreHead(model.model_cfg)
    known = targets.valid[:, :, 0] & obs.agents
    known[0, 1] = False
    results = []
    for far in (0.0, 1e4):
        position = targets.position.clone()
        position[0, 1, 0] = far                    # Ziel der ausgeblendeten Person beliebig
        changed = type(targets)(position, targets.valid, targets.strict)
        model.zero_grad(set_to_none=True)
        parts = parts_for(model, config, obs, changed, known=known, reference=reference, head=head)
        loss, info = step_loss(parts, config, obs.agents.shape[0], REACH)
        loss.backward()
        grads = {name: parameter.grad.clone() for name, parameter in model.named_parameters() if parameter.grad is not None}
        results.append((float(loss), info["personen"], grads, parts))
    assert results[0][0] == results[1][0] and results[0][1] == int(known.sum())
    for name, value in results[0][2].items():
        assert torch.equal(value, results[1][2][name]), name
    parts = results[0][3]
    person = int(((parts["window"] == 0) & ~parts["known"]).nonzero()[0])
    medoid = int(parts["medoid"][person])
    assert torch.equal(parts["displacement"][0, 1], parts["candidates"].detach()[person, medoid])


def test_steps_are_detached():
    model = build_student().eval()
    obs, targets = batch((3, 1))
    parts = parts_for(model, FinetuneConfig(anchor_weight=1.0), obs, targets)
    moved = advance(obs, parts["displacement"])
    assert parts["candidates"].requires_grad and not moved.history.requires_grad
    parts["candidates"].retain_grad()
    later = parts_for(model, FinetuneConfig(anchor_weight=1.0), moved, targets, step=1)
    loss, _ = step_loss(later, FinetuneConfig(anchor_weight=1.0), 1, REACH)
    loss.backward()   # nur der Graph dieses Schritts; zum vorigen Schritt fließt nichts
    assert parts["candidates"].grad is None
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_anchor_is_zero_at_the_start_and_leaves_the_first_gradient_unchanged():
    """Mit und ohne Gradient wählt PyTorch verschiedene Attention-Kerne: Kopie und Student weichen zu Beginn um
    höchstens etwa 2e-7 m ab. Ungeglättet gäbe das einen Anker-Gradienten in zufälliger Richtung (gemessen 8 % des
    Lernsignals), geglättet ist er praktisch null (etwa 1e-5); A und B starten also gleich."""
    torch.manual_seed(3)
    model = build_student().eval()
    reference, head = frozen(model), ScoreHead(model.model_cfg)
    obs, targets = batch((3, 1), (4, 2))
    gradients = []
    for weight in (0.0, 1.0):
        model.zero_grad(set_to_none=True)
        config = FinetuneConfig(anchor_weight=weight)
        parts = parts_for(model, config, obs, targets, reference=reference, head=head)
        assert float((parts["candidates"].detach() - parts["reference"]).abs().max()) < 1e-6
        loss, info = step_loss(parts, config, 2, REACH)
        assert info["form"] < 1e-6
        loss.backward()
        gradients.append(torch.cat([parameter.grad.flatten() for parameter in model.parameters()
                                    if parameter.grad is not None]))
    assert float((gradients[1] - gradients[0]).norm() / gradients[0].norm()) < 1e-3


def test_a_train_step_runs_twelve_steps_and_is_repeatable():
    torch.manual_seed(4)
    model = build_student().eval()
    reference, head = frozen(model), ScoreHead(model.model_cfg).eval()
    obs, targets = batch((3, 1), (4, 2))
    config = FinetuneConfig(anchor_weight=1.0)
    first = train_step(model, head, reference, obs, targets, SCALES, DT, fixed_z(0), config, REACH)
    grads = {name: parameter.grad.clone() for name, parameter in model.named_parameters() if parameter.grad is not None}
    model.zero_grad(set_to_none=True)
    head.zero_grad(set_to_none=True)
    again = train_step(model, head, reference, obs, targets, SCALES, DT, fixed_z(0), config, REACH)
    assert first == again                       # kein Dropout, kein Zufall
    assert first["fenster"] == int((targets.valid & obs.agents[..., None]).any(1).sum())
    assert first["drift_personen"] == int((targets.valid[:, :, -1] & obs.agents).sum())
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            assert torch.equal(parameter.grad, grads[name]), name
    assert any(parameter.grad is not None for parameter in head.parameters())


# --- ganzer Lauf -----------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def start_checkpoint(tmp_path_factory):
    folder = tmp_path_factory.mktemp("start")
    run_teacher(folder / "teacher", epochs=1)
    config = StudentConfig(epochs=1, batch_size=2, val_every=1, checkpoint_every=1, score_epochs=1, z_probe_seeds=(1,))
    train_student.train(config, folder / "teacher/checkpoints/last.pt", folder / "student", None, log=QUIET,
                        source=Source())
    return folder / "student/checkpoints/last.pt"


def run_finetune(start, path, anchor_weight=1.0, resume=False, stop_after=None, **changes):
    config = FinetuneConfig(anchor_weight=anchor_weight,
                            **{"epochs": 2, "val_every": 1, "checkpoint_every": 1, "val_batch_size": 2, **changes})
    return finetune.train(config, start, path, None, resume=resume, stop_after=stop_after, log=QUIET, source=Source())


def test_finetune_job_runs_resumes_and_leaves_the_start_untouched(tmp_path, start_checkpoint, monkeypatch):
    sums = {name: file_sha256(start_checkpoint.with_name(name)) for name in ("last.pt", "score_last.pt")}
    modes = []
    original = finetune.train_step

    def spy(student, head, *args, **kwargs):
        modes.append((student.training, head.training))
        return original(student, head, *args, **kwargs)

    monkeypatch.setattr(finetune, "train_step", spy)
    assert finetune.zustand(tmp_path / "a", 2) == "leer"
    run_finetune(start_checkpoint, tmp_path / "a")
    assert modes and not any(training for pair in modes for training in pair)   # Auswertungsmodus: kein Dropout
    monkeypatch.setattr(finetune, "train_step", original)
    assert finetune.zustand(tmp_path / "a", 2) == "fertig"
    run_finetune(start_checkpoint, tmp_path / "resumed", stop_after=1)
    assert finetune.zustand(tmp_path / "resumed", 2) == "teilweise"
    run_finetune(start_checkpoint, tmp_path / "resumed", resume=True)
    run_finetune(start_checkpoint, tmp_path / "b", anchor_weight=0.0)
    for name in ("last.pt", "score_last.pt"):
        straight = torch.load(tmp_path / "a/checkpoints" / name, weights_only=False)
        resumed = torch.load(tmp_path / "resumed/checkpoints" / name, weights_only=False)
        for key, value in straight["model"].items():
            assert torch.allclose(value, resumed["model"][key], rtol=1e-4, atol=1e-6), (name, key)
    a = torch.load(tmp_path / "a/checkpoints/last.pt", weights_only=False)["model"]
    b = torch.load(tmp_path / "b/checkpoints/last.pt", weights_only=False)["model"]
    assert any(not torch.equal(value, b[key]) for key, value in a.items())   # der Anker wirkt
    rows = [json.loads(line) for line in (tmp_path / "resumed/metrics.jsonl").read_text().splitlines()]
    assert [row["epoch"] for row in rows] == [0, 1, 2] and all(row["val"] for row in rows)
    val = rows[-1]["val"]
    for key in ("top1_cm", "min_of_20_cm", "k_eff_gewaehlt", "faecher_cm", "form_abweichung_cm"):
        assert math.isfinite(val[key]), key
    assert rows[0]["val"]["form_abweichung_cm"] < 1e-4    # Rundung der Attention-Kerne, siehe oben
    for rule in ("kreis_medoid", "kreis_kopf", "kreis_schwerpunkt"):
        circle = val[rule]
        assert circle["personen"] > 0 and len(circle["fehler_cm_nach_schritt"]) == 12
        assert 0.0 <= circle["spruenge_anteil"] <= 1.0 and math.isfinite(circle["ade_m"])
    config = json.loads((tmp_path / "a/config.json").read_text())
    assert config["train"]["epochs"] == 2 and config["schwellen"]["sprung_m"] > 0
    assert config["start"]["student_sha256"] == sums["last.pt"]
    student, scales, z, payload = train_student.load_student(tmp_path / "a/checkpoints/last.pt")
    head = train_student.load_score_head(tmp_path / "a/checkpoints/score_last.pt", student)
    assert payload["feinabstimmung"]["anchor_weight"] == 1.0 and torch.equal(z, fixed_z(0))
    obs, _ = batch((3, 1))
    for chooser in (StudentChooser(student, scales, z, 0.4),
                    StudentChooser(student, scales, z, 0.4, rule="score", score_head=head)):
        step, _ = chooser.decide(obs)
        assert torch.isfinite(step).all()
    assert (tmp_path / "a/checkpoints/epoch_002.pt").is_file()
    assert {name: file_sha256(start_checkpoint.with_name(name)) for name in sums} == sums
    with pytest.raises(FileExistsError):
        run_finetune(start_checkpoint, tmp_path / "a")
    with pytest.raises(ValueError):
        run_finetune(start_checkpoint, tmp_path / "a", resume=True, k_rollout=10)


# --- W7: Mitte der 20 Kandidaten als Verlustziel (11.12.) -----------------------------------------------------------

def test_loss_target_is_checked_and_winner_stays_the_default():
    assert FinetuneConfig(anchor_weight=1.0).loss_target == "winner"
    with pytest.raises(ValueError):
        FinetuneConfig(anchor_weight=1.0, loss_target="medoid")
    args = finetune.parse_args(["--run-dir", "x", "--start", "y", "--anchor-weight", "1.0", "--loss-target", "mean",
                                "--k-rollout", "10"])
    assert args.loss_target == "mean" and args.k_rollout == 10


def test_mean_target_moves_all_candidates_alike_and_walks_like_w6b():
    torch.manual_seed(5)
    model = build_student().eval()
    reference, head = frozen(model), ScoreHead(model.model_cfg)
    obs, targets = batch((3, 1), (4, 2))
    winner_config = FinetuneConfig(anchor_weight=0.0)
    mean_config = FinetuneConfig(anchor_weight=0.0, loss_target="mean")
    walked = parts_for(model, winner_config, obs, targets, reference=reference, head=head)
    parts = parts_for(model, mean_config, obs, targets, reference=reference, head=head)
    assert torch.equal(parts["displacement"], walked["displacement"])            # gegangen wird wie in W6b
    loss, info = step_loss(parts, mean_config, 2, REACH)
    gradient = torch.autograd.grad(loss, parts["candidates"])[0]                  # [N,K,2]
    known = parts["known"]
    assert torch.allclose(gradient, gradient[:, :1].expand_as(gradient), rtol=0, atol=1e-9)   # je Kandidat 1/20
    assert float(gradient[known].abs().max()) > 0
    centroid = finetune.smooth_distance(parts["candidates"].mean(1), parts["target"], mean_config.smooth_m2)
    expected = finetune.window_sum(centroid[known].detach(), parts["window"][known], 2)[0]
    assert math.isclose(info["abstand_mitte"], float(expected), rel_tol=1e-6)
    _, winner_info = step_loss(walked, winner_config, 2, REACH)
    assert math.isclose(info["abstand"], winner_info["abstand"], rel_tol=1e-6)    # Log: Abstand des Gewinners


def test_anchor_does_not_pull_the_centroid():
    """Gemini F3 (11.12.): Der Anker vergleicht nur die zentrierten Fächer. Eine gemeinsame Verschiebung ändert ihn
    nicht, und sein Gradient nach den Kandidaten summiert sich je Person zu null."""
    torch.manual_seed(6)
    candidates, reference = torch.randn(5, 20, 2), torch.randn(5, 20, 2)
    shift = torch.randn(5, 1, 2)
    smooth = FinetuneConfig(anchor_weight=1.0).smooth_m2
    assert torch.allclose(finetune.shape_distance(candidates + shift, reference, smooth),
                          finetune.shape_distance(candidates, reference, smooth), atol=1e-6)
    candidates.requires_grad_(True)
    gradient = torch.autograd.grad(finetune.shape_distance(candidates, reference, smooth).sum(), candidates)[0]
    assert float(gradient.sum(1).abs().max()) < 1e-6


def test_mean_chooser_walks_the_centroid():
    from ego_moflow.decide import nearest_to_mean
    torch.manual_seed(7)
    model = build_student().eval()
    obs, _ = batch((3, 1))
    chooser = StudentChooser(model, SCALES, fixed_z(0), DT, rule="mean")
    candidates, _, _ = chooser.candidates(obs)
    step, index = chooser.decide(obs)
    assert torch.allclose(step[obs.agents], candidates.mean(1)[obs.agents])
    assert torch.equal(index, nearest_to_mean(candidates))
    assert torch.equal(step[~obs.agents], torch.zeros_like(step[~obs.agents]))
    with pytest.raises(ValueError):
        StudentChooser(model, SCALES, fixed_z(0), DT, rule="mean", score_head=ScoreHead(model.model_cfg))


def test_w7_job_logs_the_centroid_and_refuses_a_mixed_resume(tmp_path, start_checkpoint):
    run_finetune(start_checkpoint, tmp_path / "w7", loss_target="mean", k_rollout=10)
    rows = [json.loads(line) for line in (tmp_path / "w7/metrics.jsonl").read_text().splitlines()]
    assert [row["epoch"] for row in rows] == [0, 1, 2]
    assert all(math.isfinite(row["abstand_mitte_cm"]) for row in rows[1:])
    val = rows[-1]["val"]
    assert math.isfinite(val["schwerpunkt_cm"])
    circle = val["kreis_schwerpunkt"]
    assert circle["personen"] > 0 and len(circle["fehler_cm_nach_schritt"]) == 12
    config = json.loads((tmp_path / "w7/config.json").read_text())
    assert config["train"]["loss_target"] == "mean" and config["train"]["k_rollout"] == 10
    _, _, _, payload = train_student.load_student(tmp_path / "w7/checkpoints/last.pt")
    assert payload["feinabstimmung"]["loss_target"] == "mean"
    with pytest.raises(ValueError):
        run_finetune(start_checkpoint, tmp_path / "w7", resume=True, k_rollout=10)   # Verlustziel passt nicht
