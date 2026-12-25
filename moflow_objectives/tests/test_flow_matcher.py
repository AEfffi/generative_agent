import copy
import glob
import logging
from pathlib import Path

import pytest
import torch
import yaml
from easydict import EasyDict
from torch.utils.data import DataLoader, Subset

import moflow_objectives
from data.dataloader_juelich import JuelichDataset, seq_collate_juelich
from models.backbone_juelich import JuelichMotionTransformer
from models.flow_matching import FlowMatcher
from moflow_objectives.flow_matcher import ObjectiveFlowMatcher, ObjectiveSettings
from moflow_objectives.trainer import ContactProbe
from moflow_objectives.variants import VARIANTS, variant_config

ROOT = moflow_objectives.ROOT
TEACHER_CONFIG = glob.glob(str(ROOT / "test_outputs/bi2009_ar_hier_v2_12g_m8/cor_fm_bi2009/*/cor_fm_bi2009_updated.yml"))
DATA = ROOT / "data/interim/moflow_bi2009"
pytestmark = pytest.mark.skipif(len(TEACHER_CONFIG) != 1 or not (DATA / "original/bi2009/bi2009_val.pkl").is_file(),
                                reason="alter Teacher oder bi2009-Daten fehlen")
OBJECTIVE = {"collision_weight": 0.2, "hard_radius_m": 0.275, "soft_radius_m": 0.4, "soft_weight": 0.25,
             "t_power": 0.0, "energy_weight": 0.1, "kinematic_weight": 0.05, "kinematic_order": 2,
             "contact_threshold_m": 0.275}


@pytest.fixture(scope="module")
def setup():
    cfg = EasyDict(yaml.safe_load(Path(TEACHER_CONFIG[0]).read_text(encoding="utf-8")))
    cfg.device = "cpu"
    dataset = JuelichDataset(cfg=cfg, training=True, split="val", data_dir=str(DATA), subset="bi2009")
    loader = DataLoader(Subset(dataset, [0, 40]), batch_size=2, collate_fn=seq_collate_juelich)
    return cfg, next(iter(loader))


def matchers(cfg, objective):
    logger = logging.getLogger("test_moflow_objectives")
    torch.manual_seed(0)
    model = JuelichMotionTransformer(model_config=cfg.MODEL, logger=logger, config=cfg)
    parent = FlowMatcher(cfg, model, logger=logger)
    cfg_new = copy.deepcopy(cfg)
    if objective is not None:
        cfg_new.OBJECTIVE = objective
    new = ObjectiveFlowMatcher(cfg_new, copy.deepcopy(model), logger=logger)
    new.load_state_dict(parent.state_dict())
    return parent, new


def losses(matcher, batch, seed=1):
    torch.manual_seed(seed)
    return matcher(batch, {"cur_epoch": 0})


def test_without_terms_the_old_loss_is_returned_exactly(setup):
    cfg, batch = setup
    parent, new = matchers(cfg, None)
    parent.train()
    new.train()
    for old_value, new_value in zip(losses(parent, batch), losses(new, batch)):
        assert torch.equal(old_value, new_value)


def test_terms_add_to_old_loss_and_reach_the_model(setup):
    cfg, batch = setup
    parent, new = matchers(cfg, OBJECTIVE)
    parent.train()
    new.train()
    old = losses(parent, batch)[0]
    total = losses(new, batch)[0]
    terms = new.last_objective_terms
    assert set(terms) == {"collision", "energy", "kinematic"}
    expected = old + sum(OBJECTIVE[f"{name}_weight"] * value for name, value in terms.items())
    assert torch.allclose(total, expected, rtol=1e-6, atol=1e-6)
    total.backward()
    gradients = [p.grad for p in new.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    assert new._captured is None


def test_parent_state_dict_loads_unchanged(setup):
    # Die Vergleichswerkzeuge laden neue Checkpoints mit dem unveränderten FlowMatcher.
    cfg, _ = setup
    parent, new = matchers(cfg, OBJECTIVE)
    assert parent.state_dict().keys() == new.state_dict().keys()


def test_probe_counts_real_futures_as_reference(setup):
    _, batch = setup
    probe = ContactProbe(0.275)
    probe.update(batch["fut_traj_original_scale"][:, None].expand(-1, 3, -1, -1, -1), batch)
    summary = probe.summary()
    assert summary["persons"] > 0
    assert summary["contact_share_model"] == summary["contact_share_real"]


def test_settings_reject_unknown_and_negative_values():
    with pytest.raises(KeyError):
        ObjectiveSettings.from_cfg({"OBJECTIVE": {"collison_weight": 1.0}})
    with pytest.raises(ValueError):
        ObjectiveSettings.from_cfg({"OBJECTIVE": {"energy_weight": -1.0}})
    assert ObjectiveSettings.from_cfg({}).active == ()


def test_variant_configs_change_only_the_objective():
    base = yaml.safe_load((ROOT / "moflow_objectives/configs/teacher_bi2009_base.yml").read_text(encoding="utf-8"))
    calibration = {"weights": {"collision": 0.2, "energy": 0.1, "kinematic": 0.05}, "contact_radius_m": 0.275,
                   "soft_radius_m": 0.4, "soft_weight": 0.25, "t_power": 0.0, "kinematic_order": 2}
    v0 = variant_config(base, VARIANTS["V0"], calibration, epochs=50, lr=1e-4, results_root="x")
    assert v0["OPTIMIZATION"]["LOSS_WEIGHTS"] == base["OPTIMIZATION"]["LOSS_WEIGHTS"]
    assert ObjectiveSettings.from_cfg(v0).active == ()
    v3 = variant_config(base, VARIANTS["V3"], calibration, epochs=50, lr=1e-4, results_root="x")
    assert v3["OPTIMIZATION"]["LOSS_WEIGHTS"]["omega"] == 1.0
    assert v3["OPTIMIZATION"]["LOSS_WEIGHTS"]["collision"] == 0.0
    assert ObjectiveSettings.from_cfg(v3).active == ("collision", "energy", "kinematic")
    unchanged = {key for key in base if base[key] != v3.get(key)}
    assert unchanged <= {"OPTIMIZATION", "results_root_dir", "description"}
    assert VARIANTS["F1"].finetune and VARIANTS["F1"].terms == VARIANTS["V1"].terms


def test_step_variants_strengthen_only_the_kinematic_term():
    base = yaml.safe_load((ROOT / "moflow_objectives/configs/teacher_bi2009_base.yml").read_text(encoding="utf-8"))
    calibration = {"weights": {"collision": 0.2, "energy": 0.1, "kinematic": 0.05}, "contact_radius_m": 0.275,
                   "soft_radius_m": 0.4, "soft_weight": 0.25, "t_power": 0.0, "kinematic_order": 2}

    def objective(name):
        return variant_config(base, VARIANTS[name], calibration, epochs=50, lr=1e-4, results_root="x")["OBJECTIVE"]

    v3, v4, v5 = objective("V3"), objective("V4"), objective("V5")
    assert v4["kinematic_weight"] == pytest.approx(3 * v3["kinematic_weight"])
    assert {key: value for key, value in v4.items() if key != "kinematic_weight"} == \
        {key: value for key, value in v3.items() if key != "kinematic_weight"}
    assert v5["collision_weight"] == 0.0 and {key: value for key, value in v5.items() if key != "collision_weight"} == \
        {key: value for key, value in v4.items() if key != "collision_weight"}
    assert ObjectiveSettings.from_cfg({"OBJECTIVE": v5}).active == ("energy", "kinematic")
    f4 = VARIANTS["F4"]
    assert f4.finetune and f4.kinematic_scale == VARIANTS["V4"].kinematic_scale and f4.terms == VARIANTS["V4"].terms
    assert (f4.epochs, f4.lr) == (VARIANTS["F3"].epochs, VARIANTS["F3"].lr)
    for name in ("F1", "F2", "F3"):  # die alten Feinabstimmungen bleiben, wie sie waren
        old = VARIANTS[name]
        assert old.kinematic_scale == 1.0 and old.description == VARIANTS["V" + name[1]].description + \
            "; Start aus dem alten Teacher" and (old.epochs, old.lr, old.finetune) == (16, 3e-5, True)


def test_wall_term_needs_wall_box_and_reaches_the_model(setup):
    cfg, batch = setup
    objective = {**OBJECTIVE, "wall_weight": 0.01}
    _, new = matchers(cfg, objective)
    new.train()
    with pytest.raises(KeyError):
        losses(new, batch)
    walled = {**batch, "wall_box": torch.tensor([[-4.25, 4.25, 0.0, 0.12, 3.47, 3.6]]).repeat(2, 1)}
    walled["wall_box"][1] = float("nan")  # zweite Szene ohne Wand: kein Beitrag, keine NaN
    total = losses(new, walled)[0]
    terms = new.last_objective_terms
    assert set(terms) == {"collision", "energy", "kinematic", "wall"} and torch.isfinite(terms["wall"])
    total.backward()
    gradients = [p.grad for p in new.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)


def test_d0_only_switches_off_the_x_t_dropout(tmp_path):
    from moflow_objectives.train_teacher import fm_arguments, parse_args

    args, _ = parse_args(["--variant", "D0"])
    d0 = fm_arguments(args, VARIANTS["D0"], tmp_path / "c.yml", tmp_path, 50, 1e-4, [])
    v0 = fm_arguments(args, VARIANTS["V0"], tmp_path / "c.yml", tmp_path, 50, 1e-4, [])
    assert d0[-2:] == ["--drop_method", "None"]
    assert [value for value in d0[:-2] if value != "D0"] == [value for value in v0 if value != "V0"]
    same = {key: value for key, value in vars(VARIANTS["D0"]).items() if key not in {"name", "description", "xt_dropout"}}
    assert same == {key: value for key, value in vars(VARIANTS["V0"]).items()
                    if key not in {"name", "description", "xt_dropout"}}


@pytest.mark.parametrize("drop_method, sees_x_t", [("emb", False), ("None", True)])
def test_x_t_reaches_the_estimate_only_without_dropout(setup, drop_method, sees_x_t):
    # Spät im Fluss (t = 0,95) löscht "emb" die Einbettung von x_t fast immer: Anderes Rauschen
    # ändert die Schätzung x̂1 dann nicht. Ohne Ausblenden muss es sie ändern.
    cfg, batch = setup
    cfg = copy.deepcopy(cfg)
    cfg.drop_method, cfg.drop_logi_m, cfg.drop_logi_k = drop_method, 0.5, 20.0
    cfg.t_schedule = "fest==0.95"
    _, matcher = matchers(cfg, None)
    # Die Ausgabeschicht des Decoders startet mit Nullgewichten (konstante Geschwindigkeit, hängt von
    # nichts ab); kleine Zufallsgewichte machen das Modell zu einem allgemeinen Netz.
    generator = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for parameter in matcher.model.parameters():
            if parameter.abs().max() == 0:
                parameter.copy_(0.05 * torch.randn(parameter.shape, generator=generator))
    matcher.train()
    for module in matcher.model.modules():
        if module is not matcher.model:
            module.eval()  # Dropout aus, nur das Ausblenden von x_t (am Wurzelmodul) bleibt aktiv
    estimates = []
    for seed in (1, 2):
        torch.manual_seed(seed)
        estimates.append(matcher.losses_with_terms(batch, {"cur_epoch": 0}, ())[3])
    changed = (estimates[0] - estimates[1]).abs().max().item()
    assert (changed > 1e-4) == sees_x_t
