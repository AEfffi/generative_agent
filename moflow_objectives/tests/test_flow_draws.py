import copy
import logging
from pathlib import Path

import pytest
import torch
import yaml
from easydict import EasyDict
from torch.utils.data import DataLoader, Subset

import moflow_objectives  # noqa: F401  (setzt den Suchpfad für moflow_official)
from moflow_objectives.flow_matcher import ObjectiveFlowMatcher, ObjectiveSettings, fold_draws, quantile_time_grid
from moflow_objectives.tests.test_guidance import DATA, TEACHER_CONFIG, needs_teacher
from moflow_objectives.variants import VARIANTS, variant_config

DRAWS = 3


def test_time_grid_follows_the_training_distribution():
    grid = quantile_time_grid(10, 1.65, 1.5)
    assert grid.shape == (11,) and float(grid[0]) == 0.0 and float(grid[-1]) == 1.0
    assert bool((grid[1:] > grid[:-1]).all())
    assert float(grid[5]) == pytest.approx(float(torch.sigmoid(torch.tensor(1.65))), abs=1e-6)  # Median
    assert float(grid[-2]) > 0.95  # der letzte Schritt beginnt nahe 1, nicht bei 0,9
    assert quantile_time_grid(1, 0.0, 1.0).tolist() == [0.0, 1.0]
    with pytest.raises(ValueError):
        quantile_time_grid(0, 0.0, 1.0)


def test_fold_repeats_scenes_and_keeps_scalars():
    data = {"past": torch.arange(6.0).reshape(2, 3), "batch_size": torch.tensor(2), "name": "x"}
    folded = fold_draws(data, 2, 3)
    assert folded["past"].shape == (6, 3) and torch.equal(folded["past"][:3], data["past"][:1].expand(3, 3))
    assert folded["batch_size"] is data["batch_size"] and folded["name"] == "x"


def test_settings_and_variant():
    assert ObjectiveSettings().train_draws == 0
    with pytest.raises(ValueError):
        ObjectiveSettings(train_draws=2, collision_weight=0.1).validate()
    with pytest.raises(ValueError):
        ObjectiveSettings(train_draws=-1).validate()
    base = yaml.safe_load((Path(moflow_objectives.__file__).parent / "configs/teacher_bi2009_base.yml").read_text())
    calibration = {"weights": {"collision": 1.0, "energy": 1.0, "kinematic": 1.0}, "contact_radius_m": 0.275,
                   "soft_radius_m": 0.4, "soft_weight": 0.25, "t_power": 0.0, "kinematic_order": 2}
    config = variant_config(base, VARIANTS["D1"], calibration, epochs=50, lr=1e-4, results_root="x")
    assert config["OBJECTIVE"]["train_draws"] == base["denoising_head_preds"]
    assert not ObjectiveSettings.from_cfg(EasyDict(config)).active
    assert config["OPTIMIZATION"]["LOSS_WEIGHTS"]["collision"] == 0.0
    # Die bisherigen Varianten bekommen den neuen Eintrag nicht: ihre Konfiguration bleibt, wie sie war.
    assert "train_draws" not in variant_config(base, VARIANTS["V3"], calibration, epochs=50, lr=1e-4,
                                               results_root="x")["OBJECTIVE"]


@pytest.fixture(scope="module")
def flow_teacher():
    from data.dataloader_juelich import JuelichDataset, seq_collate_juelich
    from models.backbone_juelich import JuelichMotionTransformer

    cfg = EasyDict(yaml.safe_load(Path(TEACHER_CONFIG[0]).read_text(encoding="utf-8")))
    cfg.device = "cpu"
    cfg.tied_noise, cfg.drop_method, cfg.logit_norm_mean = False, "None", 1.65
    cfg.OBJECTIVE = {"train_draws": DRAWS}
    dataset = JuelichDataset(cfg=cfg, training=True, split="val", data_dir=str(DATA), subset="bi2009")
    batch = next(iter(DataLoader(Subset(dataset, [0, 40]), batch_size=2, collate_fn=seq_collate_juelich)))
    logger = logging.getLogger("test_flow_draws")
    torch.manual_seed(0)
    model = ObjectiveFlowMatcher(cfg, JuelichMotionTransformer(model_config=cfg.MODEL, logger=logger, config=cfg),
                                 logger=logger)
    # Die Ausgabeschichten starten mit Nullen (konstante Geschwindigkeit); dann hinge nichts von x_t ab.
    for parameter in model.parameters():
        if float(parameter.detach().abs().sum()) == 0.0:
            torch.nn.init.normal_(parameter, std=0.05)
    return model, batch


@needs_teacher
def test_flow_loss_trains_the_noisy_input_path(flow_teacher):
    model, batch = flow_teacher
    model.train()
    model.zero_grad()
    torch.manual_seed(1)
    loss, regression, classification, velocity = model(batch, {"cur_epoch": 0})
    assert torch.isfinite(loss) and float(loss) > 0 and float(loss) == float(regression)
    assert float(classification) == 0.0 and float(velocity) == 0.0
    loss.backward()
    gradient = model.model.noisy_y_mlp[0].weight.grad
    assert gradient is not None and float(gradient.abs().sum()) > 0  # x_t wird gelernt, nicht ausgeblendet
    model.zero_grad()


@needs_teacher
def test_sampling_gives_independent_draws(flow_teacher):
    model, batch = flow_teacher
    model.eval()
    cfg = model.cfg
    count = int(cfg.denoising_head_preds)
    batch_size, agents = batch["past_traj"].shape[:2]
    torch.manual_seed(5)
    state, estimates, times, states, score = model.sample(batch, num_trajs=count)
    assert state.shape == (batch_size, count, agents, int(cfg.MODEL.MODEL_OUT_DIM))
    assert estimates.shape == (batch_size, int(cfg.sampling_steps), count, agents, state.shape[-1])
    assert times.shape == (int(cfg.sampling_steps),) and states == []
    assert score.shape == (batch_size, count, agents) and not score.any()
    assert torch.isfinite(state).all()
    mask = batch["prediction_mask"].bool()
    assert not state[~mask[:, None].expand(batch_size, count, agents)].any()
    assert float(state[mask[:, None].expand(batch_size, count, agents)].reshape(-1, state.shape[-1]).std(0).mean()) > 0
    assert float(state.std(dim=1)[mask].mean()) > 1e-4  # die Ziehungen unterscheiden sich

    # K Ziehungen einer Szene sind dasselbe wie K einzelne Szenen mit je einer Ziehung: nichts koppelt sie.
    torch.manual_seed(9)
    together = model.sample(batch, num_trajs=4)[0]
    torch.manual_seed(9)
    separate = model.sample(fold_draws(batch, batch_size, 4), num_trajs=1)[0]
    assert torch.allclose(together.reshape(batch_size * 4, 1, agents, -1), separate, atol=1e-6)


@needs_teacher
def test_tied_noise_is_rejected(flow_teacher):
    from models.backbone_juelich import JuelichMotionTransformer

    model, _ = flow_teacher
    cfg = copy.deepcopy(model.cfg)
    cfg.tied_noise = True
    logger = logging.getLogger("test_flow_draws")
    with pytest.raises(ValueError):
        ObjectiveFlowMatcher(cfg, JuelichMotionTransformer(model_config=cfg.MODEL, logger=logger, config=cfg), logger=logger)
