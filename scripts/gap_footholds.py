"""Plan a near-bank approach and far-bank contact from measured depth in motion coordinates."""

import numpy as np

from supermimic.tasks.contact_edit import ContactEdit


def eligible_footprint(region, xy):
  """All sampled points (including every corner) must belong to one allowed bank."""
  if region is None:
    return np.ones(xy.shape[:-2], dtype=bool)
  labels = region(xy)
  return (labels[..., 0] >= 0) & (labels == labels[..., :1]).all(axis=-1)


def sole_corners(planner, event, center):
  land, side, *_ = event
  corners = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]]) * planner.half[side]
  return center + corners @ planner.rot[land, side, :2, :2].T


def gap_options(planner, event, forward, level, duration, approach=False):
  """Return None on ordinary terrain or an empty list for a gap without a safe contact."""
  land, side, *_ = event
  center = planner.centers[land, side, :2]
  lateral = np.array([-forward[1], forward[0]])
  region = getattr(planner, "support_region", None)
  if not approach and land not in planner.gap_events:
    # Require a measured depression inside the nominal sole, across its walking line.
    # Unknown depth alone cannot establish there is a gap.
    along = np.linspace(-planner.half[side, 0], planner.half[side, 0], 7)
    xy = (
      center
      + along[:, None, None] * forward
      + np.array([-0.025, 0.025])[:, None] * lateral
    )
    z, seen = planner.sample(xy)
    deep = np.all(seen & (z < level - 0.085), axis=1)
    drop = None
    if deep.any():
      # Resolve an abrupt lip to distinguish the drop from a gradual descent.
      offsets = np.array([0.06, 0.10, 0.15])
      lip_xy = xy[deep][:, None] - offsets[None, :, None, None] * forward
      lip_z, lip_seen = planner.sample(lip_xy)
      lip = lip_seen & (lip_z - z[deep][:, None] >= 0.075)
      if np.any(lip.all(axis=-1)):
        drop = xy[deep][-1].mean(0)
    if drop is None:
      # A designated gap also forbids shallow bottoms. This veto never
      # supplies a missing observation of the landing surface.
      if region is None or eligible_footprint(
        region, sole_corners(planner, event, center)
      ):
        return None
      drop = center.copy()
    planner.gap_events[land] = (drop, level)
  if not approach:
    drop, level = planner.gap_events[land]

  # Search beyond the unsafe nominal stride. Sample the entire rotated sole plus
  # margin for the cell size, heel roll after touchdown and map interpolation.
  shifts = np.arange(0, 0.501, 0.015)
  ds, ls = np.meshgrid(shifts, [-0.03, 0.0, 0.03])
  centers = center + ds.ravel()[:, None] * forward + ls.ravel()[:, None] * lateral
  taps = np.array(np.meshgrid(np.linspace(-1, 1, 9), [-1, 0, 1])).reshape(2, -1).T
  margin = np.array([0.025 if approach else 0.045, 0.015])
  taps = (taps * (planner.half[side] + margin)) @ planner.rot[land, side, :2, :2].T
  xy = centers[:, None] + taps
  z, seen = planner.sample(xy)
  safe = (
    eligible_footprint(region, xy)
    & seen.all(1)
    & (np.abs(z - level).max(1) < 0.025)
    & (np.ptp(z, axis=1) < 0.020)
  )
  if not approach:
    safe &= (centers - drop) @ forward > planner.half[side, 0]
  cost = ds.ravel() ** 2 + 2 * ls.ravel() ** 2
  return [
    ContactEdit(np.r_[centers[i], np.median(z[i])], float(cost[i]), duration)
    for i in np.flatnonzero(safe)
  ]


def reachable(support, options, side, forward, dt):
  lateral = np.array([-forward[1], forward[0]])
  result = []
  for option in options:
    delta = option.point[:2] - support[:2]
    length = delta @ forward
    width = (delta @ lateral) * (1 if side == 0 else -1)
    if (
      -0.10 <= length <= 0.82
      and 0.045 <= width <= 0.44
      and np.linalg.norm(delta) <= 1.65 * dt * option.duration
    ):
      result.append(option)
  return result


def gap_pair(planner, pending, previous, support):
  """Choose a setup step jointly with crossing when both contacts are in view."""
  land, side, *_ = pending[0]
  start = planner.raw[previous, :2]
  direction = planner.raw[land, :2] - start
  norm = np.linalg.norm(direction)
  if norm < 0.05:
    return None
  forward = direction / norm
  # Ankle height varies with gait; use the observed surface by the supporting sole.
  sites = planner.actual_feet[-1] - planner.origin
  loaded = planner.contact_ticks >= 2
  region = getattr(planner, "support_region", None)
  if region is not None:
    loaded &= region(sites[:, :2]) >= 0
  stance = np.flatnonzero(loaded)
  if len(stance):
    level = float(sites[stance, 2].min())
    planner.bank_level = level
  elif planner.bank_level is not None:
    level = planner.bank_level
  else:
    return None
  duration = max(4, land - previous)
  first = gap_options(planner, pending[0], forward, level, duration)
  if first is not None:
    options = reachable(support, first, side, forward, planner.dt)
    cached = planner.edits.get(land)
    if cached is not None and planner.clock >= pending[0][2]:
      # Revalidate the locked point against this frame's whole-sole map.
      options.sort(key=lambda a: np.linalg.norm(a.point[:2] - cached.point[:2]))
    else:
      options.sort(key=lambda a: a.cost)
    return options[:1], "cross"
  if len(pending) < 2:
    return None
  second = pending[1]
  far = gap_options(planner, second, forward, level, second[0] - land)
  if far is None:
    return None
  if planner.clock < pending[0][2] and planner.contact_ticks[1 - side] < 2:
    support = planner.centers[pending[0][2], 1 - side]
  near = gap_options(planner, pending[0], forward, level, duration, approach=True)
  near = [
    a
    for a in near
    if (planner.gap_events[second[0]][0] - a.point[:2]) @ forward
    > planner.half[side, 0]
  ]
  near = reachable(support, near, side, forward, planner.dt)
  best = None
  for a in near:
    for b in reachable(a.point, far, second[1], forward, planner.dt):
      # Penalize a single long lunge: share extension with the preceding step.
      lengths = np.array(
        [(a.point[:2] - support[:2]) @ forward, (b.point[:2] - a.point[:2]) @ forward]
      )
      cost = a.cost + b.cost + 5 * (lengths[0] - lengths[1]) ** 2
      if best is None or cost < best[0]:
        best = cost, [a, b]
  if best:
    return best[1], "approach"
  # A partially seen far bank may still allow the safe approach foot to advance.
  near.sort(key=lambda a: -(a.point[:2] - support[:2]) @ forward)
  return near[:1], "approach"
