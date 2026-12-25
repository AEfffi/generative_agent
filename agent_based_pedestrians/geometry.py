from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class Walls:
    """Two known finite wall segments per scene; coordinates in metres.

    segments: [B,2,2,2] (wall, endpoint, xy).
    normals: [B,2,2] unit normals pointing into the walkable region.
    valid: [B,2]. Unknown walls are masked, never treated as zero distance.
    Geometry must be supplied from a verified map or frozen training calibration.
    """
    segments: Tensor
    normals: Tensor
    valid: Tensor

    def __post_init__(self):
        b = self.segments.shape[0]
        if self.segments.shape != (b, 2, 2, 2) or self.normals.shape != (b, 2, 2):
            raise ValueError("Expected exactly two wall segments per scene")
        if self.valid.shape != (b, 2) or self.valid.dtype != torch.bool:
            raise ValueError("Wall validity must be bool [B,2]")
        if not torch.isfinite(self.segments[self.valid]).all() or not torch.isfinite(self.normals[self.valid]).all():
            raise ValueError("Valid geometry must be finite")
        lengths = (self.segments[:, :, 1] - self.segments[:, :, 0]).norm(dim=-1)
        if (lengths[self.valid] <= 0).any():
            raise ValueError("Zero-length wall")
        norms = self.normals.norm(dim=-1)[self.valid]
        if not torch.allclose(norms, torch.ones_like(norms), atol=1e-5):
            raise ValueError("Inward wall normals must be unit vectors")
        tangent = self.segments[:, :, 1] - self.segments[:, :, 0]
        dot = (tangent * self.normals).sum(-1)
        if (dot[self.valid].abs() > 1e-5 * lengths[self.valid]).any():
            raise ValueError("Normal must be perpendicular to wall")

    def to(self, device):
        return Walls(self.segments.to(device), self.normals.to(device), self.valid.to(device))


def wall_features(position: Tensor, walls: Walls, scale: float) -> Tensor:
    """[B,A,12]: for each wall distance, vector to nearest point, normal, validity.

    Nearest points are on finite segments, not infinite lines. Piecewise
    differentiable in position. No person-body radius is assumed here.
    """
    segments = torch.where(walls.valid[..., None, None], walls.segments, 0.0)
    normals = torch.where(walls.valid[..., None], walls.normals, 0.0)
    start = segments[:, None, :, 0]
    tangent = (segments[:, :, 1] - segments[:, :, 0])[:, None]
    offset = position[:, :, None] - start
    fraction = ((offset * tangent).sum(-1) / tangent.square().sum(-1).clamp_min(1e-12)).clamp(0, 1)
    vector = start + fraction[..., None] * tangent - position[:, :, None]
    valid = walls.valid[:, None].expand(*position.shape[:2], 2)
    vector = torch.where(valid[..., None], vector, 0.0)
    normal = normals[:, None].expand(*position.shape[:2], 2, 2)
    features = torch.cat((vector.norm(dim=-1, keepdim=True) / scale,
                          vector / scale, normal, valid[..., None].to(position.dtype)), -1)
    return features.flatten(-2)
