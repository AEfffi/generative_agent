import copy
import pickle

import pytest
import torch
import yaml
from torch.utils.data import DataLoader

import moflow_objectives
from moflow_objectives.flow_matcher import ObjectiveSettings
from moflow_objectives.losses import wall_crossing, wall_penalty
from moflow_objectives.trainer import ContactProbe
from moflow_objectives.variants import VARIANTS, variant_config
from moflow_objectives.walls import (WallCollate, attach_walls, corridor_width_m, measure_wall_bands,
                                     wall_table)

ROOT = moflow_objectives.ROOT
# x_min, x_max, Wand unten, Rand unten, Rand oben, Wand oben
WALL = torch.tensor([[-4.0, 4.0, 0.0, 0.1, 3.5, 3.6]])


def track(*points):
    """Eine Person, eine Zukunft: Punkte relativ zum Anker als [1,1,1,T,2]."""
    return torch.tensor(points, dtype=torch.float32)[None, None, None]


def anchor(x, y):
    return torch.tensor([[[x, y]]])


MASK = torch.ones(1, 1, dtype=torch.bool)


def test_width_comes_from_the_recording_name():
    assert corridor_width_m("bot-360-120-120v2") == 3.6
    assert corridor_width_m("bot-300-050-050") == 3.0
    assert corridor_width_m("crossing-a") is None


def test_penalty_is_zero_inside_and_one_on_the_wall_line():
    inside = wall_penalty(track((0.5, 0.0), (1.0, 1.0)), anchor(0.0, 1.0), MASK, WALL)
    assert float(inside) == 0.0
    on_line = wall_penalty(track((0.5, -1.0)), anchor(0.0, 1.0), MASK, WALL)  # y = 0: genau die Wand
    assert float(on_line) == pytest.approx(1.0)
    behind = wall_penalty(track((0.5, -1.1)), anchor(0.0, 1.0), MASK, WALL)  # 10 cm hinter der Wand
    assert float(behind) == pytest.approx(4.0)
    top = wall_penalty(track((0.0, 2.6)), anchor(0.0, 1.0), MASK, WALL)  # y = 3,6: obere Wand
    assert float(top) == pytest.approx(1.0)


def test_no_penalty_outside_the_wall_span_or_without_wall():
    outside = wall_penalty(track((1.0, -2.0)), anchor(4.5, 1.0), MASK, WALL)  # x = 5,5: offenes Gangende
    assert float(outside) == 0.0
    relative = track((0.5, -2.0)).requires_grad_(True)
    unknown = wall_penalty(relative, anchor(0.0, 1.0), MASK, torch.full((1, 6), float("nan")))
    assert float(unknown.detach()) == 0.0
    unknown.backward()
    assert torch.isfinite(relative.grad).all()  # keine NaN über den Gradienten


def test_only_further_outward_counts_when_the_anchor_is_already_close():
    # Anker 5 cm vor der Wand (jenseits der Randlinie): stehen bleiben kostet nichts, weiter hinaus schon.
    assert float(wall_penalty(track((0.3, 0.0)), anchor(0.0, 0.05), MASK, WALL)) == 0.0
    assert float(wall_penalty(track((0.3, -0.05)), anchor(0.0, 0.05), MASK, WALL)) == pytest.approx(0.25)


def test_penalty_pushes_points_back_into_the_corridor():
    relative = track((0.5, -1.2)).requires_grad_(True)
    wall_penalty(relative, anchor(0.0, 1.0), MASK, WALL).sum().backward()
    assert relative.grad[..., 1].item() < 0  # Abstieg erhöht y, also zurück in den Gang


def test_crossing_counts_points_behind_the_wall_line():
    cohort = MASK
    assert not wall_crossing(track((0.5, -0.9)), anchor(0.0, 1.0), cohort, WALL).any()  # 10 cm vor der Wand
    assert wall_crossing(track((0.5, -1.05)), anchor(0.0, 1.0), cohort, WALL).all()
    assert not wall_crossing(track((0.5, -1.05)), anchor(0.0, -0.2), cohort, WALL).any()  # Anker schon dahinter


def make_scene(name, ys):
    count = len(ys)
    past = torch.zeros(count, 8, 6)
    past[:, :, 0] = torch.linspace(-4.0, 4.0, count)[:, None]
    past[:, :, 1] = torch.tensor(ys)[:, None]
    return {"recording_name": name, "past_traj_original_scale": past,
            "fut_traj_original_scale": torch.zeros(count, 12, 2),
            "past_valid_mask": torch.ones(count, 8, dtype=torch.bool),
            "future_valid_mask": torch.ones(count, 12, dtype=torch.bool)}


def test_bands_are_measured_per_corridor_width():
    ys = [0.2 + 3.0 * index / 499 for index in range(500)]
    scenes = [make_scene("bot-360-050-050", ys), make_scene("bot-300-050-050", [min(y, 2.7) for y in ys]),
              make_scene("crossing", ys)]
    bands = measure_wall_bands(scenes)
    assert sorted(bands) == ["3.0", "3.6"]
    assert bands["3.6"].edge_low == pytest.approx(0.2, abs=0.01)
    assert bands["3.6"].edge_high == pytest.approx(3.2, abs=0.01)
    table = wall_table(scenes, bands)
    assert table[0, 5] == pytest.approx(3.6) and table[1, 5] == pytest.approx(3.0)
    assert torch.isnan(table[2]).all()


def index_collate(items):
    return {"indexes": torch.tensor([[item] for item in items])}


def test_collate_attaches_the_row_of_each_scene():
    table = torch.arange(18, dtype=torch.float32).reshape(3, 6)
    collate = WallCollate(index_collate, table)
    batch = collate([2, 0])
    assert torch.equal(batch["wall_box"], table[[2, 0]])
    pickle.dumps(collate)  # DataLoader-Worker müssen sie kopieren können


def test_attach_walls_works_on_a_loader():
    class Scenes(torch.utils.data.Dataset):
        scenes = [make_scene("bot-360-050-050", [1.0]), make_scene("other", [1.0])]

        def __len__(self):
            return 2

        def __getitem__(self, item):
            return {"indexes": torch.tensor([item])}

    loader = DataLoader(Scenes(), batch_size=2, collate_fn=lambda items: {
        "indexes": torch.stack([item["indexes"] for item in items])})
    band = {"3.6": type("B", (), {"row": lambda self: [-4.0, 4.0, 0.0, 0.1, 3.5, 3.6]})()}
    assert attach_walls(loader, band) == 1
    walls = next(iter(loader))["wall_box"]
    assert walls[0, 5] == 3.6 and torch.isnan(walls[1]).all()


def test_probe_reports_wall_share_with_real_reference():
    batch = {"prediction_mask": torch.ones(1, 2, dtype=torch.bool),
             "future_valid_mask": torch.ones(1, 2, 2, dtype=torch.bool),
             "past_valid_mask": torch.ones(1, 2, 8, dtype=torch.bool),
             "past_traj_original_scale": torch.zeros(1, 2, 8, 6),
             "fut_traj_original_scale": torch.zeros(1, 2, 2, 2),
             "wall_box": WALL}
    batch["past_traj_original_scale"][0, :, -1, :2] = torch.tensor([[0.0, 1.0], [2.0, 2.0]])
    prediction = torch.zeros(1, 2, 2, 2, 2)
    prediction[0, 0, 0, :, 1] = -1.5  # Zukunft 1 von Person 1 geht durch die untere Wand
    summary = ContactProbe(0.275)
    summary.update(prediction, batch)
    result = summary.summary()
    assert result["wall_persons"] == 2
    assert result["wall_share_model"] == pytest.approx(0.25)  # eine von 2 Personen in einer von 2 Zukünften
    assert result["wall_share_real"] == 0.0


def test_w3_is_v3_plus_wall_started_from_v3():
    base = yaml.safe_load((ROOT / "moflow_objectives/configs/teacher_bi2009_base.yml").read_text(encoding="utf-8"))
    calibration = {"weights": {"collision": 0.2, "energy": 0.1, "kinematic": 0.05}, "contact_radius_m": 0.275,
                   "soft_radius_m": 0.4, "soft_weight": 0.25, "t_power": 0.0, "kinematic_order": 2}
    w3_variant = VARIANTS["W3"]
    assert w3_variant.wall and w3_variant.start == "V3" and w3_variant.finetune
    assert w3_variant.terms == ("collision", "energy", "kinematic", "wall")
    with pytest.raises(ValueError):
        variant_config(base, w3_variant, calibration, epochs=16, lr=3e-5, results_root="x")
    w3 = variant_config(base, w3_variant, calibration, epochs=16, lr=3e-5, results_root="x",
                        wall_calibration={"wall_weight": 0.01})["OBJECTIVE"]
    v3 = variant_config(base, VARIANTS["V3"], calibration, epochs=50, lr=1e-4, results_root="x")["OBJECTIVE"]
    assert w3["wall_weight"] == 0.01 and v3["wall_weight"] == 0.0
    assert {key: value for key, value in w3.items() if key != "wall_weight"} == \
        {key: value for key, value in v3.items() if key != "wall_weight"}
    assert ObjectiveSettings.from_cfg({"OBJECTIVE": w3}).active == ("collision", "energy", "kinematic", "wall")
    assert copy.deepcopy(base) == base
