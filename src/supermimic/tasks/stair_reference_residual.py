"""Bounded corrections to stair reference splines. Outputs are never joint actions."""

import torch
from torch import nn


class StairReferenceResidual(nn.Module):
  """Choose timing, foot clearance, forward swing and pelvis transfer at stair entry."""

  feature_dim = 24
  output_dim = 4

  def __init__(self):
    super().__init__()
    self.register_buffer("mean", torch.zeros(self.feature_dim))
    self.register_buffer("scale", torch.ones(self.feature_dim))
    self.model = nn.Sequential(
      nn.Linear(self.feature_dim, 32), nn.Tanh(), nn.Linear(32, self.output_dim)
    )
    nn.init.zeros_(self.model[-1].weight)
    nn.init.zeros_(self.model[-1].bias)

  def forward(self, observation):
    return self.model(((observation - self.mean) / self.scale).clamp(-4, 4)).tanh()
