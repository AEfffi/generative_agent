"""Tests der Orakel-Wahl mit 20 Welten (model_comparison/ego_moflow_orakel_welten.py, Nachtrag 11.12.2026)."""
from types import SimpleNamespace

import torch

from model_comparison import ego_moflow_orakel_welten as ow
from model_comparison import ego_moflow_welten as welten
from model_comparison.tests.test_ego_moflow_orakel import CONTACT, DT, observation


def base():
    return SimpleNamespace(rule="medoid", score_head=None, student=None, scales=None, z=None, dt=DT)


def with_candidates(chooser, candidates):
    chooser.candidates = lambda obs, differentiable=False: (candidates, None, None)
    return chooser


def test_all_safe_keeps_first_draw():
    gap = torch.full((50, 15), 1.0)
    pick = torch.randint(0, 15, (50, 1), generator=torch.Generator().manual_seed(1))
    place, info = ow.safe_draw(None, gap, pick, torch.rand(50, 15), CONTACT)
    assert torch.equal(place, pick[:, 0]) and not info["gezogen_unsicher"].any()


def test_redraw_is_uniform_over_safe_candidates():
    rows, top = 200_000, 6
    generator = torch.Generator().manual_seed(2)
    safe_pattern = torch.tensor([0.1, 1.0, 0.1, 1.0, 1.0, 0.1])            # sicher: Plätze 1, 3, 4
    gap = safe_pattern.expand(rows, top)
    pick = torch.randint(0, top, (rows, 1), generator=generator)
    keys = torch.rand((rows, top), generator=generator)
    place, info = ow.safe_draw(None, gap, pick, keys, CONTACT)
    share = torch.bincount(place, minlength=top).double() / rows
    assert share[[0, 2, 5]].sum() == 0
    assert torch.allclose(share[[1, 3, 4]], torch.full((3,), 1 / 3, dtype=torch.float64), atol=0.005)
    assert torch.equal(info["neu_gezogen"], info["gezogen_unsicher"])


def test_no_safe_candidate_takes_widest():
    gap = torch.tensor([[0.1, 0.2, 0.25, 0.2], [0.0, 0.0, 0.0, 0.0]])
    place, info = ow.safe_draw(None, gap, torch.tensor([[0], [3]]), torch.rand(2, 4), CONTACT)
    assert place.tolist() == [2, 0] and info["kein_sicherer"].all()


def test_without_limit_reproduces_sampled_worlds():
    generator = torch.Generator().manual_seed(4)
    obs = observation(torch.tensor([[0.0, 0.0], [1.0, 0.1], [0.3, -0.8]]),
                      torch.tensor([[0.5, 0.0], [-0.5, 0.0], [0.0, 0.4]]))
    candidates = 0.5 * torch.randn((1, 20, 3, 2), generator=generator)
    plain = with_candidates(welten.SampledChooser(base(), 15), candidates)
    open_ = with_candidates(ow.SafeDrawChooser(base(), 15, 5, CONTACT, float("-inf")), candidates)
    for seed in (4200, 4213):
        plain.reseed(seed)
        open_.reseed(seed)
        for _ in range(3):
            assert torch.equal(plain.decide(obs)[1], open_.decide(obs)[1])


def test_with_limit_avoids_head_on_contact():
    obs = observation(torch.tensor([[0.0, 0.0], [1.6, 0.0]]), torch.tensor([[0.5, 0.0], [-0.5, 0.0]]))
    straight = torch.tensor([0.5, 0.0])
    candidates = torch.zeros((1, 20, 2, 2))
    candidates[0, :, 0] = straight
    candidates[0, 15:, 0] = torch.tensor([0.45, 0.35])                     # nur die Randkandidaten weichen aus
    candidates[0, :, 1] = torch.tensor([-0.5, 0.0])
    chooser = with_candidates(ow.SafeDrawChooser(base(), 20, 5, CONTACT, CONTACT), candidates)
    chooser.reseed(7)
    step, index = chooser.decide(obs)
    assert index[0, 0] >= 15 and torch.allclose(step[0, 0], torch.tensor([0.45, 0.35]))


def test_models_and_groups():
    ow.register()
    assert set(ow.GROUPS["welten"]) | set(ow.GROUPS["welten_probe"]) == set(ow.MODELS)
    assert "Gegenprobe" in ow.label("egomf_w6b_a_o2z_top15_ohne") and "Gegenprobe" not in ow.label("egomf_w6b_a_o2z_top15")
