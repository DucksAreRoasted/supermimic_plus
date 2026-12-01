"""Score terrain-conditioned reference candidates for a frozen G1 tracker."""

import numpy as np
import torch
from torch import nn

# Forward, lateral, extra swing clearance (m), peak as fraction of remaining swing.
CANDIDATES = np.array(
  [
    (0, 0, 0, 0.5),
    (0, 0, 0.055, 0.45),
    (-0.08, 0, 0.045, 0.4),
    (0.08, 0, 0.045, 0.55),
    (0, -0.055, 0.035, 0.45),
    (0, 0.055, 0.035, 0.55),
  ]
)


def body_features(features, qpos, qvel):
  # Body-frame gravity and angular velocity are available at run time. Keep
  # absolute scene position out of the scorer so it cannot memorize course edges.
  w, x, y, z = qpos[3:7]
  gravity = np.array(
    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]
  )
  state = np.broadcast_to(np.r_[gravity, qvel[3:6]], (len(features), 6))
  return np.column_stack((features[:, :-30], state, features[:, -30:])).astype(
    np.float32
  )


class Scorer(nn.Module):
  def __init__(self, n, *, force_labels=False, predict_landing=False):
    super().__init__()
    self.force_labels = force_labels
    self.predict_landing = predict_landing
    if predict_landing:
      if not force_labels:
        raise ValueError("Landing prediction requires measured load labels")
      self.landing_head = nn.Sequential(nn.Linear(n, 32), nn.Tanh(), nn.Linear(32, 4))
    self.register_buffer("mean", torch.zeros(n))
    self.register_buffer("std", torch.ones(n))
    self.net = nn.Sequential(
      nn.Linear(n + (4 if predict_landing else 0), 32),
      nn.Tanh(),
      nn.Linear(32, 3 if force_labels else 2),
    )

  def forward(self, x, *, with_landing=False):
    x = ((x - self.mean) / self.std).clamp(-5, 5)
    if self.predict_landing:
      # Support logit, time residual in 10 ticks, planar offset in 10 cm.
      prediction = self.landing_head(x)
      outputs = self.net(torch.cat((x, prediction), dim=-1))
      return (outputs, prediction) if with_landing else outputs
    return self.net(x)


def observed_candidates(features):
  # Center and adjacent taps beneath the landing sole, including both sides.
  visible = features[:, -15:].astype(bool).reshape(-1, 5, 3)
  return visible[:, 2, 1] & (visible[:, 1:4].sum(axis=(1, 2)) >= 6)


def geometric_choice(features, eligible=None):
  heights = features[:, -30:-15].reshape(-1, 5, 3)
  visible = features[:, -15:].reshape(-1, 5, 3).astype(bool)
  h = np.where(visible[:, 1:4], heights[:, 1:4], np.nan)
  known = observed_candidates(features)
  if not known[0]:
    return 0
  spread = np.full(len(h), np.inf)
  for i in np.flatnonzero(known):
    spread[i] = np.nanmax(h[i]) - np.nanmin(h[i])
  if spread[0] < 0.035:
    return 0
  allowed = known & (spread < 0.03)
  if eligible is not None:
    allowed &= eligible
  cost = spread + np.linalg.norm(CANDIDATES[:, :2], axis=1)
  return int(np.argmin(np.where(allowed, cost, np.inf))) if allowed.any() else 0


@torch.no_grad()
def select(model, features, eligible=None, *, score_features=None, outcome_only=False):
  inputs = features if score_features is None else score_features
  outputs = model(torch.as_tensor(inputs))
  utility = outputs[:, -1]
  known = observed_candidates(features)
  if outcome_only and not model.force_labels:
    raise ValueError("Outcome-only selection requires load-supervised weights")
  if model.force_labels:
    if not known[0]:
      return 0
    scrape, support = outputs[:, :2].sigmoid().unbind(-1)
    benefit = support - scrape
    reliable = benefit > benefit[0] + 0.05
  else:
    reliable = outputs[:, 0] >= 0
  if outcome_only:
    utility = benefit
  else:
    reliable &= utility > utility[0] + 0.25
  ok = reliable & torch.as_tensor(known)
  if eligible is not None:
    ok &= torch.as_tensor(eligible)
  return int(utility.masked_fill(~ok, -torch.inf).argmax()) if ok.any() else 0
