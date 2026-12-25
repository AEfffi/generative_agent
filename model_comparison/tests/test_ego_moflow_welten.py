from types import SimpleNamespace

import pytest
import torch

from ego_moflow.decide import medoid_index
from ego_moflow.finetune import rank_order
from model_comparison import ego_moflow_welten as welten
from model_comparison import thinning_run


def base(rule: str = "medoid", head=None) -> SimpleNamespace:
    return SimpleNamespace(rule=rule, score_head=head, student=None, scales=None, z=None, dt=0.4)


def candidates(seed: int = 0, batch: int = 2, count: int = 20, agents: int = 5) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn((batch, count, agents, 2), generator=generator)


def places(values: torch.Tensor, chosen: torch.Tensor) -> torch.Tensor:
    """Platz des gewählten Kandidaten in der Rangfolge „Mitte“ (0 = Medoid), ``[B,A]``."""
    batch, count, agents, _ = values.shape
    order = rank_order(values.permute(0, 2, 1, 3).reshape(batch * agents, count, 2))
    return (order == chosen.reshape(-1, 1)).float().argmax(1).reshape(batch, agents)


def test_top1_is_medoid():
    chooser = welten.SampledChooser(base(), 1)
    for seed in range(5):
        values = candidates(seed)
        values[:, 3] = values[:, 7]  # Gleichstand: der erste gewinnt, wie bei argmin
        chooser.reseed(seed)
        assert torch.equal(chooser.choose(values, None), medoid_index(values))


def test_top15_only_central_and_all_reached():
    chooser = welten.SampledChooser(base(), 15)
    values = candidates(1)
    seen = torch.zeros(20, dtype=torch.long)
    for seed in range(400):
        chooser.reseed(seed)
        place = places(values, chooser.choose(values, None))
        assert int(place.max()) < 15
        seen += torch.bincount(place.flatten(), minlength=20)
    assert bool((seen[:15] > 0).all()) and int(seen[15:].sum()) == 0


def test_all20_reaches_every_candidate():
    chooser = welten.SampledChooser(base(), 20)
    values = candidates(2)
    seen = torch.zeros(20, dtype=torch.long)
    for seed in range(400):
        chooser.reseed(seed)
        seen += torch.bincount(places(values, chooser.choose(values, None)).flatten(), minlength=20)
    assert bool((seen > 0).all())


def test_same_seed_same_world_other_seed_other_world():
    chooser = welten.SampledChooser(base(), 15)
    values = candidates(3, agents=30)
    chooser.reseed(welten.world_seed(42 + 9, 0))
    first = chooser.choose(values, None)
    chooser.reseed(welten.world_seed(42 + 9, 0))
    assert torch.equal(chooser.choose(values, None), first)
    chooser.reseed(welten.world_seed(42 + 9, 1))
    assert not torch.equal(chooser.choose(values, None), first)


def test_guards():
    with pytest.raises(ValueError):
        welten.SampledChooser(base("score", head=object()), 15)
    with pytest.raises(ValueError):
        welten.SampledChooser(base(), 0)
    chooser = welten.SampledChooser(base(), 15)
    with pytest.raises(RuntimeError):
        chooser.choose(candidates(), None)
    chooser = welten.SampledChooser(base(), 21)
    chooser.reseed(0)
    with pytest.raises(ValueError):
        chooser.choose(candidates(), None)


def test_register_and_worlds():
    welten.register()
    assert welten.worlds(1) == 1 and welten.worlds(15) == welten.worlds(20) == 20
    for name, (model, _) in welten.MODELS.items():
        assert thinning_run.CHECKPOINTS[name] == thinning_run.CHECKPOINTS[model]
        assert name in thinning_run.EGO_MOFLOW and name not in thinning_run.EGO_MOFLOW_HEADS
    assert set(welten.GROUPS) <= set(thinning_run.GROUPS)
    assert welten.world_seed(42 + 372, 19) == 41419
