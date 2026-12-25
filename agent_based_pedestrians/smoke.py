"""Synthetic execution check. No real dataset, no checkpoint, no scientific result."""
import json

import torch

from .config import ModelConfig
from .data import Observation, Targets
from .evaluate import metric_sums
from .geometry import Walls
from .intervention import edge_effect
from .model import EgoPolicy
from .rollout import rollout
from .train import train_batch


def example():
    times = torch.arange(8) * 0.4
    history = torch.stack((torch.stack((times, times * 0 + 1), -1),
                           torch.stack((5 - times, times * 0 + 2), -1)), 0)[None]
    walls = Walls(torch.tensor([[[[-10., 0.], [10., 0.]], [[-10., 3.], [10., 3.]]]]),
                  torch.tensor([[[0., 1.], [0., -1.]]]), torch.ones(1, 2, dtype=torch.bool))
    obs = Observation(history, torch.ones(1, 2, 8, dtype=torch.bool), torch.ones(1, 2, dtype=torch.bool), walls)
    future_t = torch.arange(1, 13) * 0.4
    velocity = torch.tensor([[[1., 0.], [-1., 0.]]])
    future = history[:, :, -1, None] + velocity[:, :, None] * future_t[None, None, :, None]
    # Synthetic smooth lateral response creates a nonzero learning target.
    future = future + torch.stack((future_t * 0, 0.03 * future_t), -1)[None, None]
    return obs, Targets(future, torch.ones(1, 2, 12, dtype=torch.bool), obs.agents)


def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    obs, targets = example()
    results = {}
    for mode in ("ego_one_step", "joint_rollout"):
        torch.manual_seed(42)
        model = EgoPolicy(ModelConfig())
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        update = train_batch(model, optimizer, obs, targets, mode)
        model.eval()
        with torch.no_grad():
            prediction = rollout(model, obs).positions
        results[mode] = {"update": update, "metrics": metric_sums(prediction, targets, obs.agents),
                         "edge_direct_cm": (edge_effect(model, obs, 0, [1])["direct_vector_m"] * 100).tolist(),
                         "parameters": sum(p.numel() for p in model.parameters())}
    print(json.dumps({"synthetic_only": True, "results": results}, indent=2))


if __name__ == "__main__":
    main()
