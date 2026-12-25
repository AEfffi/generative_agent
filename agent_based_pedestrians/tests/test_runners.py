"""Prüfungen der Runner: Daten- und Wandanbindung, Ego-Anker, Training mit Fortsetzen, Auswertung, Eingriffe."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from agent_based_pedestrians.config import ModelConfig
from agent_based_pedestrians.data import Observation, Targets
from agent_based_pedestrians.model import EgoPolicy
from agent_based_pedestrians.rollout import rollout
from agent_based_pedestrians.run_evaluate import cv_rollout, cv_step, wall_share
from agent_based_pedestrians.run_train import (
    FINAL_SHARE, TrainConfig, curriculum_horizon, learning_rate_at, load_policy, model_config, train, training_loss,
)
from agent_based_pedestrians.scenes import ego_anchor_view, wall_boxes, walls_for
from agent_based_pedestrians.smoke import example

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/interim/moflow_bi2009/original/bi2009/bi2009_train.pkl"
needs_data = pytest.mark.skipif(not DATA.is_file(), reason="bi2009-Daten fehlen")
BAND = SimpleNamespace(width_m=3.0, x_min=-4.0, x_max=10.0, row=lambda: [-4.0, 10.0, 0.0, 0.1, 2.9, 3.0])
BANDS = {"3.0": BAND}


class SyntheticSource:
    """Zwei kleine Szenen aus dem Smoke-Beispiel; keine echten Daten."""

    def __init__(self):
        obs, targets = example()
        shifted = Observation(obs.history + torch.tensor([0.0, 0.4]), obs.valid, obs.agents, obs.walls)
        moved = Targets(targets.position + torch.tensor([0.0, 0.4]), targets.valid, targets.strict)
        self.scenes = [(obs, targets), (shifted, moved)]
        self.data = SimpleNamespace(bands=BANDS)

    def size(self, split):
        return len(self.scenes)

    def batches(self, split, batch_size, shuffle=False, seed=0, limit=None, indices=None):
        order = list(range(len(self.scenes)))
        if shuffle:
            order = torch.randperm(len(order), generator=torch.Generator().manual_seed(seed)).tolist()
        for index in order[:limit]:
            obs, targets = self.scenes[index]
            yield obs, targets, SimpleNamespace(dataset_index=[index], recording_name=["bot-300-test"])


def test_walls_follow_the_recording_and_unknown_ones_are_masked():
    walls = walls_for(["bot-300-065-065", "unbekannt"], BANDS)
    assert walls.valid.tolist() == [[True, True], [False, False]]
    assert walls.segments[0].tolist() == [[[-4.0, 0.0], [10.0, 0.0]], [[-4.0, 3.0], [10.0, 3.0]]]
    assert walls.normals[0].tolist() == [[0.0, 1.0], [0.0, -1.0]]  # beide zeigen in den Gang
    boxes = wall_boxes(["bot-300-065-065", "unbekannt"], BANDS)
    assert boxes[0].tolist() == pytest.approx([-4.0, 10.0, 0.0, 0.1, 2.9, 3.0]) and bool(torch.isnan(boxes[1]).all())


def test_ego_anchor_uses_only_measurements_up_to_its_own_time():
    obs, targets = example()
    first, target = ego_anchor_view(obs, targets, 0)
    assert torch.equal(first.history, obs.history) and torch.equal(target.position[:, :, 0], targets.position[:, :, 0])
    view, target = ego_anchor_view(obs, targets, 5)
    assert torch.equal(view.history[:, :, -1], targets.position[:, :, 4])  # neuer Anker = fünfter echter Zukunftspunkt
    assert torch.equal(target.position[:, :, 0], targets.position[:, :, 5])
    later = Targets(targets.position.clone(), targets.valid, targets.strict)
    later.position[:, :, 6:] += 100.0  # alles nach dem Ziel ändern
    again, same = ego_anchor_view(obs, later, 5)
    assert torch.equal(again.history, view.history) and torch.equal(same.position, target.position)
    with pytest.raises(ValueError):
        ego_anchor_view(obs, targets, 12)


def test_ego_anchor_drops_unmeasured_persons_and_filled_points():
    obs, targets = example()
    valid = targets.valid.clone()
    valid[0, 1, 3:] = False  # Person 1 ist ab dem vierten Zukunftspunkt nicht mehr gemessen (aufgefüllter Rest)
    position = targets.position.clone()
    position[0, 1, 3:] = 999.0
    cut = Targets(position, valid, targets.strict)
    view, target = ego_anchor_view(obs, cut, 3)  # Anker = dritter Zukunftspunkt (gemessen), Ziel = vierter (aufgefüllt)
    assert view.agents.tolist() == [[True, True]] and target.valid[0, :, 0].tolist() == [True, False]
    view, target = ego_anchor_view(obs, cut, 4)  # Anker = vierter Zukunftspunkt, nicht gemessen
    assert view.agents.tolist() == [[True, False]] and not bool(view.valid[0, 1].any())
    model = EgoPolicy(ModelConfig())
    loss, count = training_loss(model, obs, cut, TrainConfig(mode="ego_one_step", anchors="all"), 1)
    assert count == 12 + 3 and torch.isfinite(loss)  # Person 0 alle zwölf, Person 1 nur die drei gemessenen


def test_matched_supervision_counts_the_same_real_targets():
    obs, targets = example()
    model = EgoPolicy(ModelConfig())
    _, ego = training_loss(model, obs, targets, TrainConfig(mode="ego_one_step", anchors="all"), 1)
    _, first = training_loss(model, obs, targets, TrainConfig(mode="ego_one_step", anchors="first"), 1)
    _, joint = training_loss(model, obs, targets, TrainConfig(mode="joint_rollout"), 12)
    assert (ego, first, joint) == (24, 2, 24)


def test_curriculum_runs_through_all_horizons_and_ego_stays_at_one():
    joint = TrainConfig(mode="joint_rollout", epochs=8)
    assert [curriculum_horizon(epoch, joint) for epoch in range(8)] == [1, 1, 4, 4, 8, 8, 12, 12]
    assert [curriculum_horizon(epoch, TrainConfig(mode="joint_rollout", epochs=3)) for epoch in range(3)] == [1, 4, 12]
    assert curriculum_horizon(5, TrainConfig(mode="ego_one_step")) == 1
    with pytest.raises(ValueError):
        TrainConfig(mode="joint_rollout", curriculum=(1, 4, 8))  # endet nicht beim vollen Horizont


@pytest.mark.parametrize("mode", ["ego_one_step", "joint_rollout"])
def test_resume_gives_the_same_model_as_an_uninterrupted_run(tmp_path, mode):
    config = TrainConfig(mode=mode, epochs=4, batch_size=1)
    source = SyntheticSource()
    whole = train(config, tmp_path / "ganz", source, (1.0, 1.0), log=lambda text: None)
    train(config, tmp_path / "geteilt", source, (1.0, 1.0), stop_after=2, log=lambda text: None)
    resumed = train(config, tmp_path / "geteilt", source, (1.0, 1.0), resume=True, log=lambda text: None)
    first, payload = load_policy(tmp_path / "ganz" / "checkpoints" / "last.pt")
    second, _ = load_policy(tmp_path / "geteilt" / "checkpoints" / "last.pt")
    for name, value in first.state_dict().items():
        assert torch.equal(value, second.state_dict()[name]), name
    counted = lambda state: {key: value for key, value in state.items() if key != "train_seconds"}  # Zeit ist gemessen
    assert counted(whole) == counted(resumed) and payload["epoch"] == 3 and payload["updates"] == 8
    rows = [json.loads(line) for line in (tmp_path / "geteilt" / "metrics.jsonl").read_text().splitlines()]
    assert [row["epoch"] for row in rows] == [0, 1, 2, 3]
    assert [row["horizon"] for row in rows] == ([1, 4, 8, 12] if mode == "joint_rollout" else [1, 1, 1, 1])
    obs, _ = example()
    best, _ = load_policy(tmp_path / "ganz" / "checkpoints" / "best.pt")
    assert torch.isfinite(rollout(best, obs).positions).all()
    with pytest.raises(FileExistsError):
        train(config, tmp_path / "ganz", source, (1.0, 1.0), log=lambda text: None)
    with pytest.raises(ValueError):
        train(TrainConfig(mode=mode, epochs=5, batch_size=1), tmp_path / "ganz", source, (1.0, 1.0), resume=True)


def test_constant_velocity_reference_is_the_untrained_policy():
    obs, _ = example()
    model = EgoPolicy(ModelConfig()).eval()
    with torch.no_grad():
        assert torch.allclose(cv_rollout(obs, 12), rollout(model, obs).positions, atol=1e-5)
    gap = Observation(obs.history, obs.valid.clone(), obs.agents, obs.walls)
    gap.valid[0, 1, -2] = False  # ohne zwei aufeinanderfolgende Punkte ist die Geschwindigkeit unbekannt
    assert cv_step(gap)[0, 1].tolist() == [0.0, 0.0]


def test_wall_share_counts_a_person_behind_the_wall_line():
    source = SyntheticSource()
    obs, targets = source.scenes[0]
    inside = targets.position[0]
    through = inside.clone()
    through[0, :, 1] = torch.linspace(1.0, -0.5, 12)  # Person 0 läuft durch die Wand bei y = 0
    real = SimpleNamespace(data=source.data, batches=lambda split, size, limit=None: iter(
        [(obs, targets, SimpleNamespace(recording_name=["bot-300-test"]))]))
    assert wall_share([inside], real, "val", None) == {"anteil": 0.0, "personen": 2}
    assert wall_share([through], real, "val", None)["anteil"] == pytest.approx(0.5)


@needs_data
def test_real_data_end_to_end(tmp_path):
    """Laden, Training beider Arten, Checkpoint, freier Rollout, Metriken, Eingriffe auf wenigen echten Szenen."""
    pytest.importorskip("model_comparison.real_distances")  # Auswertung braucht Werkzeuge, die es nur lokal gibt
    from agent_based_pedestrians import run_evaluate, run_interventions
    from agent_based_pedestrians.run_train import RealSource
    from agent_based_pedestrians.scenes import geometry_report, load_real_data

    data = load_real_data()
    assert set(data.bands) == {"3.0", "3.6"} and 0.2 < data.contact_m < 0.35
    assert all(entry["anteil_hinter_wand"] < 1e-3 for entry in geometry_report(data, "val")["aufnahmen"])
    source = RealSource(data)
    scales = (data.position_scale_m, data.velocity_scale_mps)
    points = {}
    for name, config in (("ego", TrainConfig(mode="ego_one_step", epochs=1, max_train_scenes=6, max_val_scenes=6)),
                         ("joint", TrainConfig(mode="joint_rollout", epochs=4, max_train_scenes=6, max_val_scenes=6))):
        state = train(config, tmp_path / name, source, scales, log=lambda text: None)
        assert (tmp_path / name / "checkpoints" / "best.pt").is_file() and state["updates"] >= 1
        points[name] = json.loads((tmp_path / name / "metrics.jsonl").read_text().splitlines()[-1])["target_points"]
    assert points["ego"] == points["joint"]  # alle Anker gegen vollen Rollout: dieselben echten Zielpunkte
    sources = run_evaluate.load_sources([f"ego={tmp_path / 'ego'}", f"joint={tmp_path / 'joint'}"], "best")
    result, exports = run_evaluate.evaluate(sources, data, "val", limit=6)
    assert set(result["quellen"]) == {run_evaluate.TRUTH, run_evaluate.CV, "ego", "joint"}
    assert result["quellen"][run_evaluate.TRUTH]["wand"]["anteil"] == 0.0
    counts = {name: result["quellen"][name]["frei"]["12"]["personen"] for name in (run_evaluate.CV, "ego", "joint")}
    assert len(set(counts.values())) == 1 and len(exports["ego"]) == 6
    run_evaluate.write_report(tmp_path / "ERGEBNIS.md", result)
    run_interventions.main(["--runs", f"ego={tmp_path / 'ego'}", "--output-dir", str(tmp_path / "eingriffe"),
                            "--stride", "150", "--max-cases", "1", "--num-threads", "1"])
    rows = [json.loads(line) for line in (tmp_path / "eingriffe" / "effects.jsonl").read_text().splitlines()]
    assert {row["eingriff"] for row in rows} == set(run_interventions.INTERVENTIONS)
    assert all(len(row["verlauf_cm"]) == 12 for row in rows) and (tmp_path / "eingriffe" / "fall_1_ego.png").is_file()


def head_on(distance_m: float, lateral_m: float = 0.0, approaching: bool = True) -> Observation:
    """Zwei Personen auf einer Linie, 1 m/s; ``approaching`` = aufeinander zu, sonst voneinander weg."""
    times = torch.arange(8) * 0.4
    sign = 1.0 if approaching else -1.0
    first = torch.stack((sign * times, torch.zeros(8)), -1)
    second = torch.stack((sign * 2.8 + distance_m - sign * (times - 2.8), torch.full((8,), lateral_m)), -1)
    history = torch.stack((first, second))[None]
    obs, _ = example()
    return Observation(history, torch.ones(1, 2, 8, dtype=torch.bool), torch.ones(1, 2, dtype=torch.bool), obs.walls)


def kernel_value(kernel: str, obs: Observation) -> float:
    model = EgoPolicy(ModelConfig(kernel=kernel)).eval()
    torch.nn.init.zeros_(model.score.weight)
    torch.nn.init.zeros_(model.score.bias)  # Gate = 0,5: übrig bleibt der halbe Kernwert
    with torch.no_grad():
        return 2 * float(model(obs).weights[0, 0, 1])


def test_approach_kernel_sees_an_oncoming_person_early():
    far = head_on(6.0)  # treffen sich in 3 s
    assert kernel_value("distance", far) < 1e-3
    assert kernel_value("approach", far) == pytest.approx(1.0, abs=1e-4)
    offset = head_on(6.0, lateral_m=1.5)  # gehen 1,5 m seitlich aneinander vorbei
    assert kernel_value("approach", offset) == pytest.approx(float(torch.exp(torch.tensor(-0.5))), abs=1e-3)
    late = head_on(20.0)  # engster Abstand erst nach dem Horizont von 4,8 s: zählt mit dem Abstand dann (10,4 m)
    assert kernel_value("approach", late) < 1e-6


def test_approach_kernel_equals_distance_when_parting_or_velocity_unknown():
    parting = head_on(3.0, approaching=False)
    assert kernel_value("approach", parting) == pytest.approx(kernel_value("distance", parting), rel=1e-5)
    unknown = head_on(3.0)
    unknown.valid[0, 1, -2] = False  # Geschwindigkeit der zweiten Person unbekannt
    assert kernel_value("approach", unknown) == pytest.approx(kernel_value("distance", unknown), rel=1e-5)


def test_approach_policy_starts_as_constant_velocity_and_has_finite_gradients():
    obs, targets = example()
    model = EgoPolicy(ModelConfig(kernel="approach"))
    with torch.no_grad():
        assert torch.allclose(rollout(model.eval(), obs).positions, cv_rollout(obs, 12), atol=1e-5)
    padded = Observation(torch.cat((obs.history, torch.full((1, 1, 8, 2), float("nan"))), 1),
                         torch.cat((obs.valid, torch.zeros(1, 1, 8, dtype=torch.bool)), 1),
                         torch.cat((obs.agents, torch.zeros(1, 1, dtype=torch.bool)), 1), obs.walls)
    wide = Targets(torch.cat((targets.position, torch.zeros(1, 1, 12, 2)), 1),
                   torch.cat((targets.valid, torch.zeros(1, 1, 12, dtype=torch.bool)), 1),
                   torch.cat((targets.strict, torch.zeros(1, 1, dtype=torch.bool)), 1))
    loss, _ = training_loss(model.train(), padded, wide, TrainConfig(mode="joint_rollout", kernel="approach"), 12)
    loss.backward()
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None)
    assert model_config(TrainConfig(kernel="approach", bandwidth_m=2.0), 2.5, 0.7).kernel == "approach"
    with pytest.raises(ValueError):
        ModelConfig(kernel="sicht")


def test_cosine_schedule_warms_up_and_ends_at_one_percent():
    constant = TrainConfig()
    assert [learning_rate_at(step, 100, constant) for step in (0, 50, 99)] == [1e-3] * 3
    cosine = TrainConfig(lr_schedule="cosine")
    rates = [learning_rate_at(step, 200, cosine) for step in range(200)]
    assert rates[0] == pytest.approx(1e-4) and rates[9] == pytest.approx(1e-3)  # 5 % = 10 Schritte Anstieg
    assert all(later <= earlier + 1e-12 for earlier, later in zip(rates[9:], rates[10:]))
    assert rates[-1] == pytest.approx(FINAL_SHARE * 1e-3, rel=0.05)
    with pytest.raises(ValueError):
        TrainConfig(lr_schedule="linear")


def test_resume_with_schedule_and_approach_kernel_and_old_checkpoints_stay_readable(tmp_path):
    config = TrainConfig(mode="joint_rollout", epochs=4, batch_size=1, lr_schedule="cosine", kernel="approach")
    source = SyntheticSource()
    train(config, tmp_path / "ganz", source, (1.0, 1.0), log=lambda text: None)
    train(config, tmp_path / "geteilt", source, (1.0, 1.0), stop_after=1, log=lambda text: None)
    train(config, tmp_path / "geteilt", source, (1.0, 1.0), resume=True, log=lambda text: None)
    first, payload = load_policy(tmp_path / "ganz" / "checkpoints" / "last.pt")
    second, _ = load_policy(tmp_path / "geteilt" / "checkpoints" / "last.pt")
    assert all(torch.equal(value, second.state_dict()[name]) for name, value in first.state_dict().items())
    rows = [json.loads(line) for line in (tmp_path / "geteilt" / "metrics.jsonl").read_text().splitlines()]
    assert rows[0]["learning_rate"] > rows[-1]["learning_rate"] > 0 and first.config.kernel == "approach"
    # Ein Checkpoint im Format des Pilots (v1, ohne die neuen Einträge) lässt sich weiter laden.
    old = dict(payload, format="agent_based_pedestrians_run/v1")
    old["model_config"] = {key: value for key, value in payload["model_config"].items() if key not in ("kernel", "lookahead_s")}
    old["model"] = EgoPolicy(ModelConfig()).state_dict()
    torch.save(old, tmp_path / "alt.pt")
    assert load_policy(tmp_path / "alt.pt")[0].config.kernel == "distance"


def randomized(config: ModelConfig) -> EgoPolicy:
    """Policy mit zufälligem Ausgabekopf: Sonst ist die Ausgabe konstante Geschwindigkeit und hängt von nichts ab."""
    torch.manual_seed(3)
    model = EgoPolicy(config).eval()
    torch.nn.init.normal_(model.head[-1].weight, std=0.5)
    return model


def test_neighbor_history_makes_the_earlier_track_of_others_matter():
    obs, _ = example()
    changed = obs.history.clone()
    changed[0, 1, :5, 1] += 0.8  # frühere Punkte von Person 1 verschieben; die letzten zwei bleiben
    other = Observation(changed, obs.valid, obs.agents, obs.walls)
    with torch.no_grad():
        plain = randomized(ModelConfig())
        assert torch.allclose(plain(obs).displacement[0, 0], plain(other).displacement[0, 0], atol=1e-7)
        seeing = randomized(ModelConfig(neighbor_history=True))
        assert (seeing(obs).displacement[0, 0] - seeing(other).displacement[0, 0]).abs().max() > 1e-5
        # Nur die Schritte zählen: Die ganze Bahn eines Nachbarn starr zu verschieben ändert seine Zusammenfassung nicht,
        # wohl aber die relative Position; beides zusammen ist die Bahn relativ zur Zielperson.
        fresh = EgoPolicy(ModelConfig(neighbor_history=True)).eval()
        assert torch.allclose(rollout(fresh, obs).positions, cv_rollout(obs, 12), atol=1e-5)
    assert sum(p.numel() for p in seeing.parameters()) > sum(p.numel() for p in plain.parameters())


def test_neighbor_history_trains_in_both_modes_with_padding():
    obs, targets = example()
    padded = Observation(torch.cat((obs.history, torch.full((1, 1, 8, 2), float("nan"))), 1),
                         torch.cat((obs.valid, torch.zeros(1, 1, 8, dtype=torch.bool)), 1),
                         torch.cat((obs.agents, torch.zeros(1, 1, dtype=torch.bool)), 1), obs.walls)
    wide = Targets(torch.cat((targets.position, torch.zeros(1, 1, 12, 2)), 1),
                   torch.cat((targets.valid, torch.zeros(1, 1, 12, dtype=torch.bool)), 1),
                   torch.cat((targets.strict, torch.zeros(1, 1, dtype=torch.bool)), 1))
    for mode, horizon in (("ego_one_step", 1), ("joint_rollout", 12)):
        config = TrainConfig(mode=mode, neighbor_history=True)
        model = EgoPolicy(model_config(config, 1.0, 1.0))
        torch.nn.init.normal_(model.head[-1].weight, std=0.1)
        loss, count = training_loss(model, padded, wide, config, horizon)
        loss.backward()
        assert count == 24 and model.observer_cell.weight_ih.grad.abs().sum() > 0
        assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None)


@needs_data
def test_own_loader_gives_exactly_the_batches_of_the_existing_one():
    """Der eigene Lader ersetzt ``simple_social_step.data`` nur auf dem Cluster; die Daten bleiben dieselben."""
    reference = pytest.importorskip("simple_social_step.data")
    from agent_based_pedestrians import scenes

    settings = scenes.Settings()
    own, other = scenes.build_split(settings, "val"), reference.build_split(reference.DataSettings(), "val")
    assert len(own) == len(other) and reference.subset_indices(len(own), 7, 0) == scenes.subset_indices(len(own), 7, 0)
    pairs = zip(scenes.make_loader(own, 3, True, seed=5, indices=list(range(0, 60, 4))),
                reference.make_loader(other, 3, True, seed=5, indices=list(range(0, 60, 4))))
    for mine, theirs in pairs:
        assert mine.meta.dataset_index == theirs.meta.dataset_index and mine.meta.recording_name == theirs.meta.recording_name
        for group, names in (("inputs", ("past_position", "past_valid", "agent_mask")),
                             ("targets", ("future_position", "future_valid", "target_mask", "prediction_mask"))):
            for name in names:
                assert torch.equal(getattr(getattr(mine, group), name), getattr(getattr(theirs, group), name)), name


@needs_data
def test_every_person_of_a_scene_is_a_learning_target():
    """Je Trainingsschritt lernen alle Personen der Szene, nicht eine ausgewählte Zielperson."""
    from agent_based_pedestrians.run_train import RealSource
    from agent_based_pedestrians.scenes import load_real_data

    data = load_real_data()
    obs, targets, _ = next(RealSource(data).batches("train", 4, indices=[400, 401, 402, 403]))
    persons = int(obs.agents.sum())
    measured = int((targets.valid & obs.agents[..., None]).sum())  # echte Zukunftspunkte aller Personen
    model = EgoPolicy(model_config(TrainConfig(neighbor_history=True), data.position_scale_m, data.velocity_scale_mps))
    _, count = training_loss(model, obs, targets, TrainConfig(mode="ego_one_step", anchors="all"), 1)
    assert persons > 20 and count == measured  # jede Person an jedem gemessenen Zeitpunkt
    decision = model(obs)
    assert decision.displacement.shape == (4, obs.agents.shape[1], 2)  # ein Schritt für jede Person
    assert decision.weights.shape == (4, obs.agents.shape[1], obs.agents.shape[1])  # jede sieht jede andere


def test_neighbor_track_feeds_the_eight_points_of_every_other_person():
    obs, targets = example()
    model = randomized(ModelConfig(neighbor_track=True))
    assert model.pair[0].in_features == 64 + 6 + 3 * 8  # eigene Historie, jetziger Stand, 8 × (x, y, gültig)
    changed = obs.history.clone()
    changed[0, 1, 2, 1] += 0.8  # einen einzigen frühen Punkt von Person 1 verschieben
    with torch.no_grad():
        moved = model(Observation(changed, obs.valid, obs.agents, obs.walls)).displacement
        assert (model(obs).displacement[0, 0] - moved[0, 0]).abs().max() > 1e-5  # Person 0 reagiert darauf
        hidden = obs.valid.clone()
        hidden[0, 1, 2] = False  # derselbe Punkt als ungültig: sein Wert darf dann nichts mehr ändern
        first = model(Observation(obs.history, hidden, obs.agents, obs.walls)).displacement
        second = model(Observation(changed, hidden, obs.agents, obs.walls)).displacement
        assert torch.allclose(first, second, atol=1e-7)
        fresh = EgoPolicy(ModelConfig(neighbor_track=True)).eval()
        assert torch.allclose(rollout(fresh, obs).positions, cv_rollout(obs, 12), atol=1e-5)
    padded = Observation(torch.cat((obs.history, torch.full((1, 1, 8, 2), float("nan"))), 1),
                         torch.cat((obs.valid, torch.zeros(1, 1, 8, dtype=torch.bool)), 1),
                         torch.cat((obs.agents, torch.zeros(1, 1, dtype=torch.bool)), 1), obs.walls)
    wide = Targets(torch.cat((targets.position, torch.zeros(1, 1, 12, 2)), 1),
                   torch.cat((targets.valid, torch.zeros(1, 1, 12, dtype=torch.bool)), 1),
                   torch.cat((targets.strict, torch.zeros(1, 1, dtype=torch.bool)), 1))
    config = TrainConfig(mode="ego_one_step", neighbor_track=True)
    trained = EgoPolicy(model_config(config, 1.0, 1.0))
    torch.nn.init.normal_(trained.head[-1].weight, std=0.1)
    loss, count = training_loss(trained, padded, wide, config, 1)
    loss.backward()
    assert count == 24 and all(torch.isfinite(p.grad).all() for p in trained.parameters() if p.grad is not None)
    with pytest.raises(ValueError):
        ModelConfig(neighbor_track=True, neighbor_history=True)


def late_entry(first_seen: int = 5, junk: float = float("nan")) -> Observation:
    """Beispielszene, in der Person 1 erst ab Rasterpunkt ``first_seen`` zu sehen ist; davor steht ``junk``."""
    obs, _ = example()
    history, valid = obs.history.clone(), obs.valid.clone()
    history[0, 1, :first_seen] = junk
    valid[0, 1, :first_seen] = False
    return Observation(history, valid, obs.agents, obs.walls)


def test_fill_history_holds_the_first_observed_position_with_zero_velocity():
    from agent_based_pedestrians.data import fill_history, step_velocities

    obs = late_entry(5)
    filled = fill_history(obs.history, obs.valid)
    assert torch.equal(filled[0, 0], obs.history[0, 0])  # vollständig beobachtete Bahn bleibt, wie sie ist
    assert torch.equal(filled[0, 1, :5], obs.history[0, 1, 5].expand(5, 2))  # davor: Ort des ersten Erscheinens
    assert torch.equal(filled[0, 1, 5:], obs.history[0, 1, 5:])
    velocity = step_velocities(filled, 0.4)
    assert torch.equal(velocity[0, 1, :6], torch.zeros(6, 2))  # „noch nicht losgegangen“, auch am ersten echten Punkt
    assert torch.allclose(velocity[0, 1, 6:], torch.tensor([-1.0, 0.0]).expand(2, 2), atol=1e-5)  # danach echte Schritte
    assert torch.allclose(velocity[0, 0, 1:], torch.tensor([1.0, 0.0]).expand(7, 2), atol=1e-5)
    # Was an nicht beobachteten Stellen steht, spielt keine Rolle; ohne Anker bleibt die Zeile null (Füllplatz).
    assert torch.equal(fill_history(late_entry(5, junk=99.0).history, obs.valid), filled)
    assert torch.equal(fill_history(obs.history, torch.zeros_like(obs.valid)), torch.zeros_like(filled))


def test_filled_history_gives_every_point_position_velocity_and_observed_flag():
    obs, _ = example()
    with torch.no_grad():
        fresh = EgoPolicy(ModelConfig(fill_history=True)).eval()
        assert torch.allclose(rollout(fresh, obs).positions, cv_rollout(obs, 12), atol=1e-5)  # Start: konstante Geschwindigkeit
        # Wer gerade erst erschienen ist, hat Geschwindigkeit null: Der untrainierte Agent lässt ihn stehen.
        assert torch.equal(fresh(late_entry(7)).displacement[0, 1], torch.zeros(2))
        model = randomized(ModelConfig(fill_history=True))
        assert torch.allclose(model(late_entry(5)).displacement, model(late_entry(5, junk=99.0)).displacement, atol=1e-7)
        # „Noch nicht zu sehen“ ist nicht dasselbe wie „steht wirklich dort“: gleiche Bahn, andere Angabe „beobachtet“.
        entered = late_entry(5)
        standing = Observation(fill_history_of(entered), torch.ones_like(entered.valid), entered.agents, entered.walls)
        assert (model(entered).displacement[0, 1] - model(standing).displacement[0, 1]).abs().max() > 1e-5
        # Im freien Rollout rücken erzeugte Punkte nach; die Füllung schrumpft Schritt für Schritt.
        assert torch.isfinite(rollout(model, entered).positions).all()


def fill_history_of(obs: Observation) -> torch.Tensor:
    from agent_based_pedestrians.data import fill_history

    return fill_history(obs.history, obs.valid)


def test_filled_neighbor_track_carries_positions_and_velocities_of_all_eight_points():
    obs, targets = example()
    model = randomized(ModelConfig(neighbor_track=True, fill_history=True))
    assert model.pair[0].in_features == 64 + 6 + 5 * 8  # eigene Historie, jetziger Stand, 8 × (x, y, vx, vy, beobachtet)
    changed = obs.history.clone()
    changed[0, 1, 2, 1] += 0.8  # ein früher Punkt von Person 1
    with torch.no_grad():
        moved = model(Observation(changed, obs.valid, obs.agents, obs.walls)).displacement
        assert (model(obs).displacement[0, 0] - moved[0, 0]).abs().max() > 1e-5  # Person 0 reagiert darauf
        first, second = model(late_entry(5)).displacement, model(late_entry(5, junk=99.0)).displacement
        assert torch.allclose(first, second, atol=1e-7)  # nicht beobachtete Werte des Nachbarn zählen nicht
        fresh = EgoPolicy(ModelConfig(neighbor_track=True, fill_history=True)).eval()
        assert torch.allclose(rollout(fresh, obs).positions, cv_rollout(obs, 12), atol=1e-5)
    padded = Observation(torch.cat((obs.history, torch.full((1, 1, 8, 2), float("nan"))), 1),
                         torch.cat((obs.valid, torch.zeros(1, 1, 8, dtype=torch.bool)), 1),
                         torch.cat((obs.agents, torch.zeros(1, 1, dtype=torch.bool)), 1), obs.walls)
    wide = Targets(torch.cat((targets.position, torch.zeros(1, 1, 12, 2)), 1),
                   torch.cat((targets.valid, torch.zeros(1, 1, 12, dtype=torch.bool)), 1),
                   torch.cat((targets.strict, torch.zeros(1, 1, dtype=torch.bool)), 1))
    with torch.no_grad():  # ein Füllplatz mehr ändert nichts an den echten Personen
        assert torch.allclose(model(padded).displacement[:, :2], model(obs).displacement, atol=1e-6)
    for mode, horizon, count in (("ego_one_step", 1, 24), ("joint_rollout", 12, 24)):
        config = TrainConfig(mode=mode, neighbor_track=True, fill_history=True)
        trained = EgoPolicy(model_config(config, 1.0, 1.0))
        assert trained.config.fill_history and trained.config.neighbor_track
        torch.nn.init.normal_(trained.head[-1].weight, std=0.1)
        loss, points = training_loss(trained, padded, wide, config, horizon)
        loss.backward()
        assert points == count and all(torch.isfinite(p.grad).all() for p in trained.parameters() if p.grad is not None)


def test_a_person_without_a_next_measurement_is_no_learning_target():
    """Austritt: kein erfundenes Ziel (weder „steht“ noch „sehr schnell“), die Person zählt für diesen Schritt nicht."""
    obs, targets = example()
    gone = targets.valid.clone()
    gone[0, 1] = False  # Person 1 verlässt den Messbereich direkt nach dem Anker
    left = Targets(targets.position, gone, targets.strict)
    config = TrainConfig(mode="ego_one_step", anchors="first", fill_history=True)
    model = EgoPolicy(model_config(config, 1.0, 1.0))
    torch.nn.init.normal_(model.head[-1].weight, std=0.1)
    loss, count = training_loss(model, obs, left, config, 1)
    assert count == 1  # nur Person 0 hat einen gemessenen nächsten Punkt
    moved = Targets(targets.position + torch.tensor([[[[0.0, 0.0]], [[50.0, 50.0]]]]), gone, targets.strict)
    assert torch.equal(loss, training_loss(model, obs, moved, config, 1)[0])  # ihr „Ziel“ geht nirgends ein


def test_val_every_validates_only_every_nth_epoch_and_the_last(tmp_path):
    config = TrainConfig(mode="ego_one_step", anchors="first", fill_history=True, epochs=5, batch_size=1, val_every=2)
    source = SyntheticSource()
    whole = train(config, tmp_path / "ganz", source, (1.0, 1.0), log=lambda text: None)
    rows = [json.loads(line) for line in (tmp_path / "ganz" / "metrics.jsonl").read_text().splitlines()]
    assert [row["val"] is not None for row in rows] == [False, True, False, True, True]
    assert whole["best_epoch"] in (1, 3, 4) and (tmp_path / "ganz" / "checkpoints" / "best.pt").is_file()
    train(config, tmp_path / "geteilt", source, (1.0, 1.0), stop_after=3, log=lambda text: None)
    resumed = train(config, tmp_path / "geteilt", source, (1.0, 1.0), resume=True, log=lambda text: None)
    counted = lambda state: {key: value for key, value in state.items() if key != "train_seconds"}
    assert counted(whole) == counted(resumed)
    assert load_policy(tmp_path / "ganz" / "checkpoints" / "last.pt")[0].config.fill_history
    with pytest.raises(ValueError):
        TrainConfig(val_every=0)


def test_exit_target_is_a_chosen_label_only_for_persons_without_a_next_measurement():
    """Versuch zum Austritt: gesetztes Ziel „bleibt stehen“ (0) oder „läuft sehr schnell weiter“ (z. B. 420 m/s)."""
    from agent_based_pedestrians.run_train import exit_targets

    obs, targets = example()
    gone = targets.valid.clone()
    gone[0, 1] = False  # Person 1 hat keinen nächsten Messpunkt
    view, target = ego_anchor_view(obs, Targets(targets.position, gone, targets.strict), 0)
    anchor = obs.history[0, :, -1]
    standing = exit_targets(view, target, 0.0, 0.4)
    assert standing.valid[0, :, 0].tolist() == [True, True]
    assert torch.equal(standing.position[0, 1, 0], anchor[1])  # bleibt, wo sie zuletzt gemessen wurde
    assert torch.equal(standing.position[0, 0], target.position[0, 0])  # gemessene Ziele bleiben unverändert
    fast = exit_targets(view, target, 420.0, 0.4)
    assert torch.allclose(fast.position[0, 1, 0], anchor[1] + torch.tensor([-168.0, 0.0]), atol=1e-3)  # Gehrichtung −x
    assert torch.equal(fast.position[0, 0], target.position[0, 0])
    # Ohne bekannten letzten Schritt gibt es keine Richtung: bei „sehr schnell“ kein Ziel, bei „steht“ schon.
    fresh, _ = ego_anchor_view(late_entry(7), Targets(targets.position, gone, targets.strict), 0)
    assert exit_targets(fresh, target, 420.0, 0.4).valid[0, :, 0].tolist() == [True, False]
    assert exit_targets(fresh, target, 0.0, 0.4).valid[0, :, 0].tolist() == [True, True]
    # Im Training: ohne Schalter ein Zielpunkt, mit Schalter zwei; der Verlust bleibt endlich und hat endliche Gradienten.
    left = Targets(targets.position, gone, targets.strict)
    for speed, expected in ((None, 1), (0.0, 2), (420.0, 2)):
        config = TrainConfig(mode="ego_one_step", anchors="first", fill_history=True, exit_speed_mps=speed)
        model = EgoPolicy(model_config(config, 1.0, 1.0))
        loss, count = training_loss(model, obs, left, config, 1)
        loss.backward()
        assert count == expected and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        if speed == 420.0:  # untrainiert: Person 1 liegt 168 m minus einen normalen Schritt daneben
            assert 80.0 < float(loss) < 84.0
    with pytest.raises(ValueError):
        TrainConfig(mode="joint_rollout", exit_speed_mps=0.0)
    with pytest.raises(ValueError):
        TrainConfig(exit_speed_mps=-1.0)
    with pytest.raises(ValueError):
        TrainConfig(exit_speed_mps=float("inf"))


def test_exit_target_trains_and_resumes_and_leaves_validation_untouched(tmp_path):
    source = SyntheticSource()
    config = TrainConfig(mode="ego_one_step", anchors="first", fill_history=True, exit_speed_mps=420.0, epochs=2, batch_size=1)
    train(config, tmp_path / "lauf", source, (1.0, 1.0), stop_after=1, log=lambda text: None)
    train(config, tmp_path / "lauf", source, (1.0, 1.0), resume=True, log=lambda text: None)
    model, payload = load_policy(tmp_path / "lauf" / "checkpoints" / "last.pt")
    assert payload["train_config"]["exit_speed_mps"] == 420.0 and payload["epoch"] == 1
    plain = TrainConfig(mode="ego_one_step", anchors="first", fill_history=True, epochs=2, batch_size=1)
    from agent_based_pedestrians.run_train import validate
    assert validate(model, source, config, "cpu") == validate(model, source, plain, "cpu")  # nur gemessene Punkte


def test_validation_survives_a_runaway_rollout_and_training_goes_on(tmp_path, monkeypatch):
    """Läuft der freie Rollout davon (Versuch mit 420 m/s), zählt das als unendlicher Fehler statt als Absturz."""
    import math

    from agent_based_pedestrians import run_train

    config = TrainConfig(mode="ego_one_step", anchors="first", batch_size=1)
    model = EgoPolicy(model_config(config, 1.0, 1.0)).eval()
    torch.nn.init.constant_(model.head[-1].bias, 1e18)  # erster Schritt endlich, im Rollout bald nicht mehr
    val = run_train.validate(model, SyntheticSource(), config, "cpu")
    assert val["JADE_m"] == math.inf and val["diverged_batches"] == 2 and val["one_step_points"] == 4
    assert math.isfinite(val["one_step_cm"])  # der erste Schritt bleibt gemessen
    calm = run_train.validate(EgoPolicy(model_config(config, 1.0, 1.0)), SyntheticSource(), config, "cpu")
    assert calm["diverged_batches"] == 0 and math.isfinite(calm["JADE_m"])
    runaway = {**val}
    monkeypatch.setattr(run_train, "validate", lambda *args, **kwargs: runaway)
    state = train(TrainConfig(mode="ego_one_step", anchors="first", epochs=2, batch_size=1), tmp_path / "lauf",
                  SyntheticSource(), (1.0, 1.0), log=lambda text: None)
    rows = [json.loads(line) for line in (tmp_path / "lauf" / "metrics.jsonl").read_text().splitlines()]
    assert [row["val"]["JADE_m"] for row in rows] == [math.inf, math.inf] and state["best_epoch"] is None
    assert (tmp_path / "lauf" / "checkpoints" / "last.pt").is_file()
    assert not (tmp_path / "lauf" / "checkpoints" / "best.pt").exists()


def test_manifest_names_the_code_that_produced_the_run(tmp_path):
    from agent_based_pedestrians.run_train import code_fingerprint

    first, second = code_fingerprint(), code_fingerprint()
    assert first == second and len(first["sha256"]) == 64 and first["dateien"] >= 10
    train(TrainConfig(mode="ego_one_step", anchors="first", epochs=1, batch_size=1), tmp_path / "lauf",
          SyntheticSource(), (1.0, 1.0), log=lambda text: None)
    assert json.loads((tmp_path / "lauf" / "manifest.json").read_text())["code"] == first


def test_seed_summary_gives_mean_and_range_per_variant(tmp_path):
    from agent_based_pedestrians.run_seeds import table

    def source(contact, jade=0.3):
        return {"ein_schritt_cm": {"anker": 5.0}, "frei": {"12": {"JADE_m": jade}}, "wand": {"anteil": 0.0},
                "verhalten": {"gehend": {"kontakt": contact},
                              "paare_entgegen": {"kontakt": contact / 2, "abgeschlossen": 0.6}}}
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps({"quellen": {"echte Bahnen": {"verhalten": {"gehend": {"kontakt": 0.04}}},
                                            "mit Auffüllen 42": source(0.30), "mit Auffüllen 43": source(0.20),
                                            "Austritt 420": source(0.50, jade=1.0)}}))
    lines = table([path]).splitlines()
    assert lines[2].startswith("| echte Bahnen | – | – | – | 4,0 |")
    assert "| Austritt 420 | – | 5,00 | 1,000 | 50,0 |" in lines[3]  # dreistellige Zahl ist kein Seed
    assert lines[4].startswith("| mit Auffüllen | 42, 43 | 5,00 (5,00–5,00) | 0,300 (0,300–0,300) | 25,0 (20,0–30,0) |")


def test_input_check_finds_exactly_the_inputs_a_model_has():
    """Eine Eingabe, die das Modell nicht bekommt, ändert nichts; eine vorhandene ändert den Schritt."""
    from agent_based_pedestrians.run_input_check import check

    def mean(result, name):
        rows = [row for row in result["aenderungen"][name] if row["personen"]]
        return sum(row["mittel_cm"] * row["personen"] for row in rows) / sum(row["personen"] for row in rows)

    plain = check(randomized(ModelConfig()), SyntheticSource())
    track = check(randomized(ModelConfig(neighbor_track=True, fill_history=True)), SyntheticSource())
    alone = check(randomized(ModelConfig(use_social=False, use_walls=False)), SyntheticSource())
    assert plain["szenen"] == 2 and plain["modell"]["paar_eingang"] == 70 and track["modell"]["paar_eingang"] == 110
    assert mean(plain, "Nachbar frühere Punkte") == 0.0 and mean(track, "Nachbar frühere Punkte") > 0.0
    assert mean(plain, "Nachbar seitlich") > 0.0 and mean(plain, "Wände 0,3 m weiter") > 0.0
    for name in ("alle Nachbarn", "Nachbar entfernt", "Nachbar seitlich", "Wände weg", "Wände 0,3 m weiter"):
        assert mean(alone, name) == 0.0, name  # ohne Nachbar- und Wandeingang keine Wirkung
    assert mean(alone, "eigene Geschwindigkeit") > 0.0 and mean(alone, "Ort im Gang") > 0.0
