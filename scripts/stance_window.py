"""Fit rolling G1 references to observed support using the collision sole and source phase."""

import numpy as np
from gap_footholds import eligible_footprint
from probe_g1_ankle_optimization import geometry
from scipy.ndimage import minimum_filter1d
from scipy.spatial.transform import Rotation


class StanceWindow:
  def __init__(self, support):
    self.spans = []
    for side in range(2):
      edges = np.flatnonzero(np.diff(np.r_[False, support[:, side], False]))
      self.spans.extend(
        (side, int(a), int(b)) for a, b in edges.reshape(-1, 2) if b - a >= 4
      )
    self.anchors = {}
    self.preview = {}
    self.leg_solutions = [{}, {}]

  @staticmethod
  def landing(planner, side, ankle, rotation, sole):
    radii = planner.ik.model.geom_size[planner.ik.geom[side], 0, None]
    # Flatten the capsule centers in ankle coordinates, then put the true
    # lowest material point on the observed tread.
    centers = sole.copy()
    centers[..., 2] += radii
    yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    flat = Rotation.from_euler("z", yaw).as_matrix()
    local = (centers - ankle) @ rotation
    lower = (local[..., :2] - radii[..., None]).min(axis=(0, 1))
    upper = (local[..., :2] + radii[..., None]).max(axis=(0, 1))
    taps = np.stack(
      np.meshgrid(
        np.linspace(lower[0], upper[0], 9), np.linspace(lower[1], upper[1], 3)
      ),
      -1,
    ).reshape(-1, 2)
    along, across = np.meshgrid(np.arange(-8, 9) * 0.015, [-0.03, 0.0, 0.03])
    shifts = np.column_stack((along.ravel(), across.ravel()))
    xy = ankle[:2] + (shifts[:, None] + taps) @ flat[:2, :2].T
    z, seen = planner.sample(xy)
    valid = (
      seen.all(1)
      & (np.ptp(z, axis=1) <= 0.020)
      & eligible_footprint(planner.support_region, xy)
    )
    if not valid.any():
      return None
    # Preserve the intended surface height when the footprint lies near an edge.
    target_z = sole[..., 2].min()
    height = np.median(z, axis=1)
    cost = np.sum(shifts**2, axis=1) + (height - target_z) ** 2
    best = np.argmin(np.where(valid, cost, np.inf))
    bottom = (local[..., 2] - radii).min()
    return np.r_[ankle[:2] + shifts[best] @ flat[:2, :2].T, height[best] - bottom], flat

  def fit(self, planner, poses, phase):
    ik = planner.ik
    ankles, rotation, soles = geometry(ik, poses)
    targets, orientations = ankles.copy(), rotation.copy()
    # Stance membership follows the source clock even if the planner changes step time.
    distance = np.full((len(phase), 2), np.inf)
    locked = {}
    preview = {}
    for key in self.spans:
      side, start, stop = key
      delta = np.maximum.reduce(
        [start - phase, phase - (stop - 1), np.zeros(len(phase))]
      )
      if delta.min() >= 8:
        continue
      anchor = self.anchors.get(key)
      if anchor is None:
        if phase[-1] < start:
          continue
        i = np.argmin(np.abs(phase - start))
        anchor = self.landing(
          planner, side, ankles[i, side], rotation[i, side], soles[i, side]
        )
      if anchor is None:
        anchor = self.preview.get(key)
      if anchor is None:
        continue
      preview[key] = anchor
      if (
        phase[min(planner.period, len(phase) - 1)] >= start - 1 and phase[0] < stop + 8
      ):
        locked[key] = anchor
      active = (delta < 8) & (delta < distance[:, side])
      if not active.any():
        continue
      distance[active, side] = delta[active]
      u = 1 - delta[active] / 8
      w = u**3 * (10 - 15 * u + 6 * u**2)
      targets[active, side] = ankles[active, side] + w[:, None] * (
        anchor[0] - ankles[active, side]
      )
      rot = Rotation.from_matrix(anchor[1] @ rotation[active, side].transpose(0, 2, 1))
      orientations[active, side] = (
        Rotation.from_rotvec(w[:, None] * rot.as_rotvec()).as_matrix()
        @ rotation[active, side]
      )
    self.anchors = locked
    self.preview = preview
    lift = np.zeros_like(distance)
    # Check the toe/heel envelope at its new pose throughout the swing.
    for side in range(2):
      radii = ik.model.geom_size[ik.geom[side], 0]
      centers = soles[:, side].copy()
      centers[..., 2] += radii[None, :, None]
      local = np.einsum(
        "tnkj,tji->tnki", centers - ankles[:, side, None, None], rotation[:, side]
      )
      predicted = targets[:, side, None, None] + np.einsum(
        "tnkj,tij->tnki", local, orientations[:, side]
      )
      cardinal = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]])
      xy = predicted[..., None, :2] + radii[None, :, None, None, None] * cardinal
      z, known = planner.sample(xy)
      bottom = predicted[..., 2] - radii[None, :, None]
      clearance = np.minimum(distance[:, side] / 6, 1) * 0.012
      deficit = z - bottom[..., None] + clearance[:, None, None, None]
      lift[:, side] = np.maximum(0, np.where(known, deficit, 0).max(axis=(1, 2, 3)))
      lift[distance[:, side] == 0, side] = 0
      targets[:, side, 2] += lift[:, side]
    # Use the two-link reach envelope before IK to avoid straight-knee clipping.
    drop = np.zeros(len(poses))
    for side in range(2):
      hip = poses[:, :3] + Rotation.from_quat(poses[:, 3:7], scalar_first=True).apply(
        planner.hips[side]
      )
      span = planner.leg_span[side]
      delta = targets[:, side] - hip
      vertical = np.sqrt(np.maximum(0, span**2 - np.sum(delta[:, :2] ** 2, axis=1)))
      drop = np.minimum(drop, np.minimum(0, vertical + delta[:, 2]))
    fitted = poses.copy()
    fitted[:, 2] += minimum_filter1d(drop, size=5)
    # Exact matches between overlapping windows require no further IK. Include
    # the initial leg pose and root transform so a changed target is always refit.
    solutions = [{}, {}]
    for i, pose in enumerate(fitted):
      for side in range(2):
        if distance[i, side] < 8 or lift[i, side] > 0 or fitted[i, 2] != poses[i, 2]:
          joints = ik.qaddr[side]
          key = (
            pose[:7].tobytes(),
            pose[joints].tobytes(),
            targets[i, side].tobytes(),
            orientations[i, side].tobytes(),
          )
          previous = self.leg_solutions[side].get(key)
          if previous is None:
            planner.solve_leg(pose, side, targets[i, side], orientations[i, side])
          else:
            pose[joints] = previous
          solutions[side][key] = pose[joints].copy()
    self.leg_solutions = solutions
    return fitted
