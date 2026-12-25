import glob
import json
import logging
from pathlib import Path

import pytest
import torch
import yaml
from easydict import EasyDict
from torch.utils.data import DataLoader, Subset

import moflow_objectives
from moflow_objectives.guidance import (
    DEFAULT_CALIBRATION, ITERATIONS_BETWEEN, ITERATIONS_END, MAX_STEP_M, GuidanceSettings, guided_sample, repel,
)
from moflow_objectives.losses import pair_segment_distances, person_collision_penalty

ROOT = moflow_objectives.ROOT
TEACHER_CONFIG = glob.glob(str(ROOT / "test_outputs/bi2009_ar_hier_v2_12g_m8/cor_fm_bi2009/*/cor_fm_bi2009_updated.yml"))
DATA = ROOT / "data/interim/moflow_bi2009"
needs_teacher = pytest.mark.skipif(
    len(TEACHER_CONFIG) != 1 or not (DATA / "original/bi2009/bi2009_val.pkl").is_file(),
    reason="alter Teacher oder bi2009-Daten fehlen")
SETTINGS = GuidanceSettings("ende", 0.275, 0.4, 0.25, "test")


def head_on_with_bystanders():
    """A und B laufen frontal aufeinander zu (10 cm seitlich versetzt); C weit weg; D steht nah, ist maskiert.

    Genau symmetrisch (Versatz 0) gäbe die Strafe keine Richtung zur Seite vor.
    """
    time = torch.arange(1, 13, dtype=torch.float32)[:, None] * 0.4
    relative = torch.stack([torch.tensor([1.0, 0.0]) * time, torch.tensor([-1.0, 0.0]) * time,
                            torch.tensor([1.0, 0.0]) * time, torch.zeros(12, 2)])[None, None]
    anchor = torch.tensor([[[-2.4, 0.0], [2.4, 0.1], [-2.4, 5.0], [0.0, 0.3]]])
    mask = torch.tensor([[True, True, True, False]])
    return relative, anchor, mask


def test_settings_come_from_the_calibration():
    data = json.loads((ROOT / DEFAULT_CALIBRATION).read_text(encoding="utf-8"))
    settings = GuidanceSettings.from_calibration("zwischen", subset=data["data"]["subset"])
    assert (settings.hard_radius_m, settings.soft_radius_m, settings.soft_weight) == (
        data["contact_radius_m"], data["soft_radius_m"], data["soft_weight"])
    assert [settings.iterations(step, 10) for step in (0, 8, 9)] == [ITERATIONS_BETWEEN, ITERATIONS_BETWEEN, 0]
    assert [GuidanceSettings.from_calibration("ende").iterations(step, 10) for step in (0, 9)] == [0, ITERATIONS_END]
    assert GuidanceSettings.from_calibration("alle").iterations(9, 10) == ITERATIONS_END
    with pytest.raises(ValueError):
        GuidanceSettings.from_calibration("ende", subset="andere_daten")
    with pytest.raises(ValueError):
        GuidanceSettings("kraeftig", 0.275, 0.4, 0.25, "test")
    with pytest.raises(ValueError):
        GuidanceSettings("ende", 0.5, 0.4, 0.25, "test")


def test_repel_separates_a_head_on_pair_and_leaves_the_others():
    relative, anchor, mask = head_on_with_bystanders()
    moved, changed = repel(relative, anchor, mask, SETTINGS, ITERATIONS_END)
    assert changed
    before = pair_segment_distances(relative, anchor)[0, 0, 0, 1].min()
    after = pair_segment_distances(moved, anchor)[0, 0, 0, 1].min()
    assert before < 0.11 and after > SETTINGS.hard_radius_m
    def penalty(paths):
        return float(person_collision_penalty(paths, anchor, mask, hard_radius_m=0.275, soft_radius_m=0.4,
                                              soft_weight=0.25).sum())

    assert penalty(moved) < 1e-4 * penalty(relative)  # an der weichen Grenze wird der Gradient winzig
    assert torch.equal(moved[0, 0, 2:], relative[0, 0, 2:])  # weit weg und maskiert: unverändert
    shift = (moved - relative).norm(dim=-1)
    assert float(shift.max()) <= ITERATIONS_END * MAX_STEP_M + 1e-6


def test_repel_does_nothing_without_contact():
    relative, anchor, mask = head_on_with_bystanders()
    mask = torch.tensor([[True, False, True, False]])  # B maskiert: A hat niemanden in der Nähe
    moved, changed = repel(relative, anchor, mask, SETTINGS, ITERATIONS_END)
    assert not changed and torch.equal(moved, relative)


@pytest.fixture(scope="module")
def untrained_teacher():
    from data.dataloader_juelich import JuelichDataset, seq_collate_juelich
    from models.backbone_juelich import JuelichMotionTransformer
    from models.flow_matching import FlowMatcher

    cfg = EasyDict(yaml.safe_load(Path(TEACHER_CONFIG[0]).read_text(encoding="utf-8")))
    cfg.device = "cpu"
    # wie in test_flow_matcher: training=True berechnet die Normierung selbst (Modell ist ohnehin untrainiert)
    dataset = JuelichDataset(cfg=cfg, training=True, split="val", data_dir=str(DATA), subset="bi2009")
    batch = next(iter(DataLoader(Subset(dataset, [0, 40]), batch_size=2, collate_fn=seq_collate_juelich)))
    logger = logging.getLogger("test_guidance")
    torch.manual_seed(0)
    model = FlowMatcher(cfg, JuelichMotionTransformer(model_config=cfg.MODEL, logger=logger, config=cfg),
                        logger=logger).eval()
    return model, batch


@needs_teacher
@pytest.mark.parametrize("mode", ["zwischen", "ende", "alle"])
def test_without_contact_guidance_equals_the_original_sampler(untrained_teacher, mode):
    model, batch = untrained_teacher
    torch.manual_seed(7)
    original = model.sample(batch, num_trajs=int(model.cfg.denoising_head_preds))[0]
    torch.manual_seed(7)
    guided = guided_sample(model, batch, GuidanceSettings(mode, 1e-6, 1e-6, 0.0, "test"))
    assert torch.equal(guided, original)


@needs_teacher
def test_end_correction_lowers_the_collision_penalty(untrained_teacher):
    from models.flow_matching import _prediction_mask_from_batch
    from utils.normalization import unnormalize_min_max

    model, batch = untrained_teacher
    cfg = model.cfg
    anchor = batch["past_traj_original_scale"][:, :, -1, :2].float()
    mask = _prediction_mask_from_batch(batch, *anchor.shape[:2], "cpu")

    def penalty(state):
        trajectory = state.reshape(*state.shape[:3], int(cfg.future_frames), 2)
        relative = unnormalize_min_max(trajectory, torch.as_tensor(cfg.fut_traj_min), torch.as_tensor(cfg.fut_traj_max),
                                       -1, 1)
        return float(person_collision_penalty(relative, anchor, mask, hard_radius_m=0.275, soft_radius_m=0.4,
                                              soft_weight=0.25).sum())

    torch.manual_seed(3)
    original = model.sample(batch, num_trajs=int(cfg.denoising_head_preds))[0]
    torch.manual_seed(3)
    corrected = guided_sample(model, batch, SETTINGS)
    assert penalty(original) > 0
    assert penalty(corrected) < 0.5 * penalty(original)
