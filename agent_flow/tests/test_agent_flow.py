"""Prüfungen des Ego-Agenten (Bauplan B8): Merkmale wie MoFlow, Ego-Grenze, Masken, Nullstart, Ziehen, Fortsetzen."""
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from agent_based_pedestrians.config import ModelConfig
from agent_based_pedestrians.data import Observation, Targets
from agent_based_pedestrians.model import EgoPolicy
from agent_based_pedestrians.smoke import example
from agent_flow.features import MISSING_VALUE, anchor_state, normalize, raw_features
from agent_flow.flow import FlowSettings, decide, flow_loss, residual_target, time_grid
from agent_flow.model import APPROACH_START, AgentFlowConfig, EgoAgentFlow, PolicyCore, pair_geometry
from agent_flow.rollout import sample_futures, scene_noise, world_errors
from agent_flow.run_train import (
    POLICY_CORE, VARIANTS, TrainConfig, anchor_batch, anchor_ranges, backward_batch, train,
)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/interim/moflow_bi2009/original/bi2009/bi2009_train.pkl"
needs_data = pytest.mark.skipif(not DATA.is_file(), reason="bi2009-Daten fehlen")
STATS = dict(feature_min=(-5.0, -1.0, -3.0, -1.0, -2.0, -1.0), feature_max=(15.0, 4.0, 3.0, 1.0, 2.0, 1.0))


def config(**changes):
    base = dict(velocity_scale_mps=0.67, residual_rms_m=(0.05, 0.04), width=16, heads=2, head_width=32, **STATS)
    return AgentFlowConfig(**{**base, **changes})


def scene(persons=3, seed=0):
    """Eine Szene mit geraden Bahnen, ein fehlender früher Punkt bei Person 1."""
    generator = torch.Generator().manual_seed(seed)
    start = torch.rand(persons, 2, generator=generator) * torch.tensor([10.0, 3.0])
    velocity = (torch.rand(persons, 2, generator=generator) - 0.5) * torch.tensor([2.6, 0.4])
    times = torch.arange(8) * 0.4
    history = (start[:, None] + velocity[:, None] * times[None, :, None])[None]
    valid = torch.ones(1, persons, 8, dtype=torch.bool)
    valid[0, 1, :2] = False
    obs, _ = example()
    return Observation(history, valid, torch.ones(1, persons, dtype=torch.bool), obs.walls)


def randomize_head(model, seed=1):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        model.head.out.weight.copy_(torch.randn(model.head.out.weight.shape, generator=generator) * 0.3)
        model.head.out.bias.copy_(torch.randn(model.head.out.bias.shape, generator=generator) * 0.3)


@needs_data
def test_features_match_the_moflow_loader():
    """Am Szenenanker gleichen die Merkmale bitgenau ``past_traj`` des Loaders mit min_max, inklusive −2."""
    import moflow_objectives  # noqa: F401
    from data.dataloader_juelich import JuelichDataset

    from agent_based_pedestrians.scenes import Settings, build_split, make_loader, to_observation
    from agent_flow.features import fit_stats

    settings = Settings()
    train_set = build_split(settings, "train")
    stats = fit_stats(train_set)
    if hasattr(train_set, "cfg"):  # dieselben Werte, die der Loader beim Laden von train selbst bestimmt
        assert stats.minimum == tuple(float(value) for value in train_set.cfg.past_traj_min)
        assert stats.maximum == tuple(float(value) for value in train_set.cfg.past_traj_max)
    cfg =SimpleNamespace(past_frames=8, future_frames=12, target_dt=0.4, data_norm="min_max", rotate=False,
                          rotate_aug=False, past_traj_min=list(stats.minimum), past_traj_max=list(stats.maximum),
                          fut_traj_min=[-1.0, -1.0], fut_traj_max=[1.0, 1.0])
    moflow_val = JuelichDataset(cfg, training=False, data_dir=str(settings.path), subset=settings.subset, split="val")
    policy_val = build_split(settings, "val")
    indices = list(range(0, len(policy_val), max(1, len(policy_val) // 40)))
    minimum, maximum = torch.tensor(stats.minimum), torch.tensor(stats.maximum)
    checked = 0
    for batch in make_loader(policy_val, 8, False, indices=indices):
        obs, _ = to_observation(batch, {})
        raw, _, _ = anchor_state(obs.history, obs.valid, obs.agents, 0.4)
        ours = normalize(raw, obs.valid, obs.agents, minimum, maximum)
        for row, index in enumerate(batch.meta.dataset_index):
            reference = moflow_val.scenes[index]
            count = reference["past_traj"].shape[0]
            expected = reference["past_traj"].clone()
            expected[~reference["past_valid_mask"]] = MISSING_VALUE  # wie SocialTransformer für Kontextpersonen
            assert torch.equal(ours[row, :count], expected)
            assert torch.equal(raw[row, :count], policy_val.scenes[index]["past_traj_original_scale"])
            assert not obs.agents[row, count:].any() and (ours[row, count:] == 0).all()
            checked += 1
    assert checked >= 30


def test_features_follow_the_loader_rules():
    obs = scene()
    raw = raw_features(obs.history, obs.valid, 0.4)
    assert torch.equal(raw[0, :, -1, 2:4], torch.zeros(3, 2))                       # relativ zum eigenen Anker
    assert torch.equal(raw[0, :, 0, 4:6], torch.zeros(3, 2))                        # v[0] = 0
    assert torch.equal(raw[0, 1, :2], torch.zeros(2, 6))                            # fehlende Punkte
    assert torch.equal(raw[0, 1, 2, 4:6], torch.zeros(2)) and raw[0, 1, 2, :4].abs().sum() > 0  # erster Punkt: v = 0
    expected = (obs.history[0, 0, 5] - obs.history[0, 0, 4]) / 0.4
    assert torch.allclose(raw[0, 0, 5, 4:6], expected, atol=1e-6)
    features = normalize(raw, obs.valid, obs.agents, torch.tensor(STATS["feature_min"]), torch.tensor(STATS["feature_max"]))
    assert (features[0, 1, :2] == MISSING_VALUE).all() and features[0, 1, 2].abs().max() <= 1


def test_fresh_model_walks_with_constant_velocity():
    obs = scene()
    for head in ("flow", "fixed"):
        model = EgoAgentFlow(config(head=head)).eval()
        noise = torch.randn(1, 3, 2)
        step, context = decide(model, obs, noise, time_grid(FlowSettings()))
        assert torch.equal(step, context.velocity * 0.4)


def test_each_person_draws_with_her_own_noise_only():
    """Ego-Grenze bei der Entscheidung: Das Rauschen von j ändert den Schritt von i nicht."""
    obs = scene()
    model = EgoAgentFlow(config()).eval()
    randomize_head(model)
    grid = time_grid(FlowSettings())
    noise = torch.randn(1, 3, 2, generator=torch.Generator().manual_seed(3))
    first, _ = decide(model, obs, noise, grid)
    changed = noise.clone()
    changed[0, 2] += 5.0
    second, _ = decide(model, obs, changed, grid)
    assert torch.equal(first[0, :2], second[0, :2]) and not torch.equal(first[0, 2], second[0, 2])


def test_tokens_use_only_the_own_track_and_scenes_stay_apart():
    model = EgoAgentFlow(config()).eval()
    core = model.core
    obs = scene()
    raw, _, _ = anchor_state(obs.history, obs.valid, obs.agents, 0.4)
    features = normalize(raw, obs.valid, obs.agents, model.feature_min, model.feature_max)
    tokens = core.encode_past(features.flatten(-2)) + core.token_mlp(core.encode_past(features.flatten(-2)))
    moved = features.clone()
    moved[0, 2] *= 0.5
    again = core.encode_past(moved.flatten(-2)) + core.token_mlp(core.encode_past(moved.flatten(-2)))
    assert torch.equal(tokens[0, :2], again[0, :2])
    other = scene(seed=5)
    pair = Observation(torch.cat((obs.history, other.history)), torch.cat((obs.valid, other.valid)),
                       torch.cat((obs.agents, other.agents)), scene_walls(2))
    shifted = Observation(torch.cat((obs.history, other.history + 2.0)), pair.valid, pair.agents, pair.walls)
    assert torch.equal(model.context(pair).condition[0], model.context(shifted).condition[0])


def scene_walls(count):
    obs, _ = example()
    walls = obs.walls
    return type(walls)(walls.segments.repeat(count, 1, 1, 1), walls.normals.repeat(count, 1, 1),
                       walls.valid.repeat(count, 1))


def test_padding_slots_change_nothing():
    obs = scene()
    model = EgoAgentFlow(config()).eval()
    randomize_head(model)
    padded = Observation(torch.cat((obs.history, torch.full((1, 2, 8, 2), 7.0)), 1),
                         torch.cat((obs.valid, torch.zeros(1, 2, 8, dtype=torch.bool)), 1),
                         torch.cat((obs.agents, torch.zeros(1, 2, dtype=torch.bool)), 1), obs.walls)
    grid = time_grid(FlowSettings())
    noise = torch.randn(1, 3, 2)
    step, _ = decide(model, obs, noise, grid)
    wide, _ = decide(model, padded, torch.cat((noise, torch.randn(1, 2, 2)), 1), grid)
    assert torch.allclose(step, wide[:, :3], atol=1e-6) and torch.equal(wide[:, 3:], torch.zeros(1, 2, 2))


def test_sampling_is_reproducible_and_scene_noise_ignores_the_batch():
    obs = scene()
    model = EgoAgentFlow(config()).eval()
    randomize_head(model)
    grid = time_grid(FlowSettings())
    first = sample_futures(model, obs, 4, 3, [11], grid)
    assert torch.equal(first, sample_futures(model, obs, 4, 3, [11], grid))
    assert not torch.equal(first, sample_futures(model, obs, 4, 3, [12], grid))
    assert first.shape == (1, 3, 3, 4, 2)
    alone = scene_noise(torch.ones(1, 3, dtype=torch.bool), 2, 4, [7])
    agents = torch.tensor([[True, True, True, False], [True, False, False, False]])
    together = scene_noise(agents, 2, 4, [7, 8])
    assert torch.equal(together[:2, :, :3], alone) and torch.equal(together[:2, :, 3], torch.zeros(2, 4, 2))


def test_world_errors_average_and_minimum():
    obs, targets = example()
    truth = targets.position[:, None].expand(1, 2, 2, 12, 2).clone()
    truth[:, 1] += torch.tensor([0.3, 0.4])  # zweite Welt überall 0,5 m daneben
    errors = world_errors(truth, targets, obs.agents)
    assert errors["minJADE_sum"] == pytest.approx(0.0, abs=1e-6)
    assert errors["JADE_avg_sum"] == pytest.approx(0.25, abs=1e-6) and errors["scenes"] == 1


def test_flow_head_learns_a_known_step():
    """Kleiner Lernversuch: r ist fest (0; 0,05 m). Danach liegen die gezogenen Schritte dort."""
    torch.manual_seed(0)
    obs = scene()
    model = EgoAgentFlow(config(dropout=0.0))
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    settings = FlowSettings(draws=16)
    target = torch.tensor([0.0, 0.05]).expand(1, 3, 2)
    for update in range(300):
        context = model.context(obs)
        loss, _ = flow_loss(model, context, target, obs.agents, settings, torch.Generator().manual_seed(update))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    step, context = decide(model, obs, torch.randn(1, 3, 2), time_grid(settings))
    residual = step - context.velocity * 0.4
    assert torch.allclose(residual, target, atol=0.01)


def test_anchor_batch_stacks_all_anchors_in_order():
    obs, targets = example()
    stacked, goal, valid = anchor_batch(obs, targets)
    assert stacked.history.shape[0] == 12 and torch.equal(stacked.history[0], obs.history[0])
    assert torch.equal(goal[0], targets.position[0, :, 0]) and torch.equal(goal[11], targets.position[0, :, 11])
    assert valid.all()
    model = EgoAgentFlow(config()).eval()
    context = model.context(stacked)
    anchor = stacked.history[:, :, -1]
    residual = residual_target(context, goal, anchor, 0.4)
    assert residual.shape == (12, 2, 2)


def test_policy_core_hook_leaves_the_policy_unchanged():
    obs, _ = example()
    settings = {**POLICY_CORE, "position_scale_m": 2.67, "velocity_scale_mps": 0.669}
    torch.manual_seed(4)
    policy = EgoPolicy(ModelConfig(**settings)).eval()
    with torch.no_grad():
        policy.head[-1].weight.normal_()
    core = PolicyCore(settings).eval()
    core.policy.load_state_dict(policy.state_dict())
    features = core(obs)
    assert torch.equal(core.policy(obs).displacement, policy(obs).displacement)
    assert features.shape == (1, 2, 108)
    model = EgoAgentFlow(config(core="policy", policy=settings)).eval()
    step, context = decide(model, obs, torch.zeros(1, 2, 2), time_grid(FlowSettings()))
    assert torch.equal(step, context.velocity * 0.4)


class SyntheticSource:
    """Zwei kleine Szenen aus dem Smoke-Beispiel der Policy."""

    def __init__(self):
        obs, targets = example()
        shifted = Observation(obs.history + torch.tensor([0.0, 0.4]), obs.valid, obs.agents, obs.walls)
        moved = Targets(targets.position + torch.tensor([0.0, 0.4]), targets.valid, targets.strict)
        self.scenes = [(obs, targets), (shifted, moved)]

    def size(self, split):
        return len(self.scenes)

    def batches(self, split, batch_size, shuffle=False, seed=0, limit=None):
        order = list(range(len(self.scenes)))
        if shuffle:
            order = torch.randperm(len(order), generator=torch.Generator().manual_seed(seed)).tolist()
        for index in order[:limit]:
            obs, targets = self.scenes[index]
            yield obs, targets, SimpleNamespace(dataset_index=[index], recording_name=["bot-300-test"])


@pytest.mark.parametrize("variant, groups", [("V1", 1), ("V2", 1), ("V1", 3)])
def test_training_resumes_bit_identically(tmp_path, variant, groups):
    source = SyntheticSource()
    settings = TrainConfig(variant=variant, epochs=2, batch_size=1, val_every=1, val_worlds=2, width=16, heads=2,
                           head_width=32, draws=2, steps=3, anchor_groups=groups)
    model_config = config(head="flow" if variant == "V1" else "fixed")
    quiet = lambda *_: None  # noqa: E731
    train(settings, tmp_path / "straight", source, model_config, {}, log=quiet)
    train(settings, tmp_path / "resumed", source, model_config, {}, stop_after=1, log=quiet)
    train(settings, tmp_path / "resumed", source, model_config, {}, resume=True, log=quiet)
    straight = torch.load(tmp_path / "straight/checkpoints/last.pt", weights_only=False)
    resumed = torch.load(tmp_path / "resumed/checkpoints/last.pt", weights_only=False)
    for key, value in straight["model"].items():
        assert torch.equal(value, resumed["model"][key]), key
    lines = (tmp_path / "resumed/metrics.jsonl").read_text().splitlines()
    assert len(lines) == 2 and '"JADE_avg_m"' in lines[-1]
    with pytest.raises(FileExistsError):
        train(settings, tmp_path / "straight", source, model_config, {}, log=quiet)


ACCELERATORS = [name for name, present in (("cuda", torch.cuda.is_available()),
                                           ("mps", torch.backends.mps.is_available())) if present]


@pytest.mark.parametrize("device", ACCELERATORS or [pytest.param("keins", marks=pytest.mark.skip(
    reason="weder CUDA noch MPS"))])
def test_training_resumes_on_the_accelerator(tmp_path, device):
    """Fortsetzen auf der GPU (CUDA, sonst MPS): Die Zufallszustände bleiben CPU-Tensoren.

    Mit ``torch.load(..., map_location=device)`` lagen sie auf der GPU, und ``torch.set_rng_state`` brach mit
    TypeError ab (Fund von Gemini, 03.12.). Ohne Dropout endet der fortgesetzte Lauf wie der durchgehende.
    """
    source = SyntheticSource()
    settings = TrainConfig(variant="V1", epochs=2, batch_size=1, val_every=2, val_worlds=2, width=16, heads=2,
                           head_width=32, draws=2, steps=3, dropout=0.0)
    model_config = config(dropout=0.0)
    quiet = lambda *_: None  # noqa: E731
    target = torch.device(device)
    train(settings, tmp_path / "straight", source, model_config, {}, device=target, log=quiet)
    train(settings, tmp_path / "resumed", source, model_config, {}, device=target, stop_after=1, log=quiet)
    train(settings, tmp_path / "resumed", source, model_config, {}, device=target, resume=True, log=quiet)
    straight = torch.load(tmp_path / "straight/checkpoints/last.pt", map_location="cpu", weights_only=False)
    resumed = torch.load(tmp_path / "resumed/checkpoints/last.pt", map_location="cpu", weights_only=False)
    assert resumed["epoch"] == 1 and resumed["updates"] == straight["updates"]
    for key, value in straight["model"].items():
        assert torch.allclose(value, resumed["model"][key], atol=1e-5), key
    assert len((tmp_path / "resumed/metrics.jsonl").read_text().splitlines()) == 2


def two_scenes():
    """Zwei Szenen im Batch, einige Zielpunkte fehlen: Die Ankergruppen haben verschieden viele Zielpunkte."""
    obs, targets = example()
    history = torch.cat((obs.history, obs.history.flip(1) + torch.tensor([0.5, 0.3])))
    valid = targets.valid.repeat(2, 1, 1)
    valid[0, 1, 5:] = False
    valid[1, 0, :2] = False
    position = torch.cat((targets.position, targets.position.flip(1) + torch.tensor([0.5, 0.3])))
    scenes = Observation(history, obs.valid.repeat(2, 1, 1), obs.agents.repeat(2, 1), scene_walls(2))
    return scenes, Targets(position, valid, targets.strict.repeat(2, 1) & valid.all(-1))


def test_anchor_ranges_split_the_twelve_anchors():
    assert anchor_ranges(12, 1) == [range(0, 12)]
    assert anchor_ranges(12, 3) == [range(0, 4), range(4, 8), range(8, 12)]
    assert [len(part) for part in anchor_ranges(12, 5)] == [2, 3, 2, 3, 2]
    with pytest.raises(ValueError):
        anchor_ranges(12, 13)


@pytest.mark.parametrize("variant", ["V1", "V2", "V3"])
def test_anchor_groups_give_the_same_gradient(variant):
    """Ankergruppen sparen Speicher, ändern aber weder Verlust noch Gradient (ohne Dropout, bis auf Rundung)."""
    obs, targets = two_scenes()
    core, head = VARIANTS[variant]
    policy = {**POLICY_CORE, "position_scale_m": 2.67, "velocity_scale_mps": 0.669} if core == "policy" else None
    torch.manual_seed(2)
    model = EgoAgentFlow(config(core=core, head=head, dropout=0.0, policy=policy))
    randomize_head(model)
    settings = FlowSettings(draws=4)
    results = []
    for groups in (1, 3, 12):
        model.zero_grad(set_to_none=True)
        loss, count = backward_batch(model, obs, targets, settings, torch.Generator().manual_seed(7), groups)
        gradients = {name: value.grad.clone() for name, value in model.named_parameters() if value.grad is not None}
        results.append((loss, count, gradients))
    loss, count, gradients = results[0]
    assert count == int(anchor_batch(obs, targets)[2].sum())
    assert any(value.abs().sum() > 0 for name, value in gradients.items() if not name.startswith("head."))
    for other_loss, other_count, other in results[1:]:
        assert other_count == count and other_loss == pytest.approx(loss, rel=1e-5)
        assert other.keys() == gradients.keys()
        for name, value in gradients.items():
            assert torch.allclose(other[name], value, rtol=1e-4, atol=1e-7), name


def test_attention_starts_on_the_kernel_and_the_d1_weights():
    """Start: Kernbreite 6 m in jedem Kopf, D1-Gewichte ohne Bias, relative Schlüssel null. Alle drei lernen."""
    model = EgoAgentFlow(config(dropout=0.0))
    obs = scene()
    for layer in model.core.layers:
        assert torch.equal(layer.bandwidths(), torch.full((2,), 6.0)) and layer.approach.bias is None
        assert torch.equal(layer.approach.weight, torch.tensor(APPROACH_START).expand(2, 3))
        assert not layer.relative_key.weight.any() and not layer.relative_key.bias.any()
    raw, position, velocity = anchor_state(obs.history, obs.valid, obs.agents, 0.4)
    features = normalize(raw, obs.valid, obs.agents, model.feature_min, model.feature_max)
    _, approach, squared = pair_geometry(position, velocity, model.config)
    first = model.core.layers[0]
    with torch.no_grad():  # ohne Anfrage-Schlüssel-Term bleibt am Start genau der Zuschlag: Kern und D1-Größen
        first.query.weight.zero_()
        first.query.bias.zero_()
    bias = (approach @ first.approach.weight.T).permute(0, 3, 1, 2)
    _, weights = model.core(features, position, velocity, obs.agents)
    assert torch.allclose(weights[0], torch.softmax(bias - squared[:, None] / 72.0, -1), atol=1e-6)
    with torch.no_grad():
        first.log_scale.copy_(torch.tensor([math.log(0.5), 5.0]))  # 3 m und, begrenzt, 6 m · e²
    assert torch.allclose(first.bandwidths(), torch.tensor([3.0, 6.0 * math.e ** 2]))
    _, weights = model.core(features, position, velocity, obs.agents)
    kernel = -0.5 * squared[:, None] / torch.tensor([3.0, 6.0 * math.e ** 2])[None, :, None, None] ** 2
    assert torch.allclose(weights[0], torch.softmax(bias + kernel, -1), atol=1e-6)
    model = EgoAgentFlow(config(dropout=0.0))
    randomize_head(model)
    target = torch.tensor([0.02, -0.03]).expand(1, 3, 2)
    loss, _ = flow_loss(model, model.context(obs), target, obs.agents, FlowSettings(), torch.Generator().manual_seed(1))
    loss.backward()
    for layer in model.core.layers:
        assert layer.log_scale.grad.abs().sum() > 0 and layer.relative_key.weight.grad.abs().sum() > 0


def test_time_features_use_four_low_frequencies():
    model = EgoAgentFlow(AgentFlowConfig())
    assert torch.allclose(model.frequencies, math.pi * torch.tensor([1.0, 2.0, 4.0, 8.0]))
    assert model.time_features(torch.tensor([0.0, 0.5])).shape == (2, 9)
    assert FlowSettings().schedule == "uniform" and TrainConfig().t_schedule == "uniform"
    assert torch.allclose(time_grid(FlowSettings()), torch.arange(11, dtype=torch.float64) / 10)
    assert TrainConfig().head_width == 64 == AgentFlowConfig().head_width
