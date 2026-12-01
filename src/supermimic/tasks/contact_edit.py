"""Minimum edits of one or two consecutive footholds under reach constraints."""

from dataclasses import dataclass

import numpy as np


@dataclass
class ContactEdit:
  point: np.ndarray  # sole center in motion/world coordinates, in metres
  cost: float
  duration: int


def forward_reach(nominal_stride, rise):
  """Available stride after reserving extension for a positive step height."""
  return max(0.30, nominal_stride + 0.06) - 0.5 * max(0.0, rise)


def feasible_steps(origin, choices, nominal_stride, forward, side, dt):
  """Screen reach, side separation and mean pelvis transfer speed (mid-support model)."""
  valid = []
  lateral = np.array([-forward[1], forward[0]])
  for choice in choices:
    delta = choice.point - origin
    length = delta[:2] @ forward
    width = delta[:2] @ lateral * (1 if side == 0 else -1)
    seconds = choice.duration * dt
    # Nominal gait supplies the reference reach; uphill motion uses some leg extension.
    reach = forward_reach(nominal_stride, delta[2])
    if (
      -0.12 <= length <= reach
      and 0.04 <= width <= 0.46
      and abs(delta[2]) <= 0.22
      and np.linalg.norm(delta[:2]) / (2 * seconds) <= 0.72
    ):
      valid.append(choice)
  return valid


def select_edits(support, candidates, strides, forward, sides, dt, horizon):
  """One-step greedy versus minimum joint cost, over identical feasible edges."""
  first = feasible_steps(support, candidates[0], strides[0], forward, sides[0], dt)
  if not first:
    return [], False
  first.sort(key=lambda x: x.cost)
  if len(candidates) == 1:
    return first[:1], False
  pairs = []
  for a in first if horizon == 2 else first[:1]:
    second = feasible_steps(a.point, candidates[1], strides[1], forward, sides[1], dt)
    if second:
      b = min(second, key=lambda x: x.cost)
      pairs.append((a.cost + b.cost, a, b))
  if pairs:
    _, a, b = min(pairs, key=lambda x: x[0])
    return [a, b], True
  return first[:1], False
