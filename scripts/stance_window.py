"""Fit rolling G1 references to observed support using the collision sole and source phase."""

import numpy as np
from gap_footholds import eligible_footprint
from probe_g1_ankle_optimization import geometry
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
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
    self.height_solutions = {}

  @staticmethod
  def landing(planner, side, ankle, rotation, sole, *, review=False, previous=None):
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
    extent = 12 if review else 8
    along, across = np.meshgrid(
      np.arange(-extent, extent + 1) * 0.015, [-0.03, 0.0, 0.03]
    )
    shifts = np.column_stack((along.ravel(), across.ravel()))
    centers_xy = ankle[:2] + shifts @ flat[:2, :2].T
    axes = np.broadcast_to(flat[:2, :2], (len(shifts), 2, 2))
    if previous is not None:
      centers_xy = np.vstack((centers_xy, previous[0][:2]))
      axes = np.concatenate((axes, previous[1][None, :2, :2]))

    def sample(margin):
      taps = np.stack(
        np.meshgrid(
          np.linspace(lower[0] - margin, upper[0] + margin, 9),
          np.linspace(lower[1] - margin, upper[1] + margin, 3),
        ),
        -1,
      ).reshape(-1, 2)
      xy = centers_xy[:, None] + np.einsum("nj,cij->cni", taps, axes)
      z, seen = planner.sample(xy)
      eligible = eligible_footprint(planner.support_region, xy)
      valid = seen.all(1) & (np.ptp(z, axis=1) <= 0.020) & eligible
      return z, seen, valid, eligible

    z, seen, valid, eligible = sample(0.0)
    bottom = (local[..., 2] - radii).min()
    if previous is not None:
      expected = previous[0][2] + bottom
      disagrees = np.any(seen[-1] & (abs(z[-1] - expected) > 0.020))
      if not disagrees and not seen[-1].all():
        # Occlusion does not invalidate a previously observed static tread.
        z[-1] = expected
        valid[-1] = eligible[-1]
      if disagrees:
        valid[-1] = False
    if not valid.any():
      return None
    # Preserve the intended surface height when the footprint lies near an edge.
    target_z = sole[..., 2].min()
    height = np.median(z, axis=1)
    cost = np.sum((centers_xy - ankle[:2]) ** 2, axis=1) + (height - target_z) ** 2
    if review:
      # Ground the source XY on its observed tread before moving the foot in XY.
      # The source swing may still be high at the nominal touchdown frame.
      patch = 0.015 * np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]])
      surface, known = planner.sample(ankle[:2] + patch)
      if known.all() and np.ptp(surface) <= 0.020:
        same_tread = valid & (abs(height - np.median(surface)) <= 0.020)
        if same_tread.any():
          valid = same_tread
      # Half a cell on the 6 cm depth map protects against an interpolated lip.
      # Compare nested footprints; missing outer samples give no extra margin.
      for margin in (0.015, 0.030):
        outer, _, supported, _ = sample(margin)
        safe = valid & supported & (abs(np.median(outer, axis=1) - height) <= 0.020)
        if safe.any():
          valid = safe
    best = np.argmin(np.where(valid, cost, np.inf))
    if previous is not None and best == len(valid) - 1:
      return previous
    return np.r_[centers_xy[best], height[best] - bottom], flat

  def fit(self, planner, poses, phase, *, protect_release=False, review=False):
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
          planner,
          side,
          ankles[i, side],
          rotation[i, side],
          soles[i, side],
          review=review,
          previous=self.preview.get(key) if review else None,
        )
      if anchor is None and not review:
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
      # During toe-off the camera may have lost the near tread. Use only the
      # portion of that tread previously verified underneath the planted sole.
      for (foot, _, stop), (anchor, flat) in preview.items() if protect_release else ():
        if foot != side:
          continue
        leaving = (phase >= stop) & (phase < stop + 8)
        if not leaving.any():
          continue
        shape = local[leaving][0]
        lo = (shape[..., :2] - radii[:, None, None]).min(axis=(0, 1))
        hi = (shape[..., :2] + radii[:, None, None]).max(axis=(0, 1))
        tread = anchor[2] + (shape[..., 2] - radii[:, None]).min()
        relative = (xy[leaving] - anchor[:2]) @ flat[:2, :2]
        overlap = ((relative >= lo) & (relative <= hi)).all(-1)
        u = np.minimum((phase[leaving] - stop + 1) / 6, 1)
        minimum = tread + 0.012 * u**2 * (3 - 2 * u)
        gap = minimum[:, None, None, None] - bottom[leaving, ..., None]
        lift[leaving, side] = np.maximum(
          lift[leaving, side], np.where(overlap, gap, 0).max(axis=(1, 2, 3))
        )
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
    if not protect_release:
      return fitted

    from tcrs_descent_refinement import smooth_height_drops

    # A near-straight leg needs a lower hip, while an ankle pitch stop at
    # toe-off may require raising it. Search both directions at the fixed feet.
    realized, achieved, _ = geometry(ik, fitted)
    position_error = np.linalg.norm(realized - targets, axis=-1)
    angle_error = (
      Rotation.from_matrix(
        (orientations @ achieved.transpose(0, 1, 3, 2)).reshape(-1, 3, 3)
      )
      .magnitude()
      .reshape(-1, 2)
    )
    error = position_error + 0.12 * angle_error
    bad = ((distance < 8) & (error > 0.0015)).any(axis=1)
    if not bad.any():
      self.height_solutions.clear()
      return fitted

    def trial_at(i, height):
      pose = fitted[i].copy()
      pose[2] += height
      for side in (0, 1):
        planner.solve_leg(pose, side, targets[i, side], orientations[i, side])
      xyz, r, _ = geometry(ik, pose[None])
      angle = Rotation.from_matrix(
        orientations[i] @ r[0].transpose(0, 2, 1)
      ).magnitude()
      err = np.linalg.norm(xyz[0] - targets[i], axis=-1) + 0.12 * angle
      return pose, np.max(np.where(distance[i] < 8, err, 0.25 * err))

    preferred = np.zeros(len(poses))
    cache = {}
    for i in np.flatnonzero(bad):
      key = (
        fitted[i].tobytes(),
        targets[i].tobytes(),
        orientations[i].tobytes(),
        (distance[i] < 8).tobytes(),
      )
      if key in self.height_solutions:
        preferred[i] = self.height_solutions[key]
      else:
        best = np.max(np.where(distance[i] < 8, error[i], 0.25 * error[i]))
        for magnitude in (0.01, 0.02, 0.035, 0.05, 0.07):
          for height in (magnitude, -magnitude):
            _, value = trial_at(i, height)
            if value < best:
              best, preferred[i] = value, height
          if best < 0.0008:
            break
      cache[key] = preferred[i]
    self.height_solutions = cache
    low = np.where(preferred > 0, preferred, -0.07)
    high = np.where(preferred < 0, preferred, 0.07)
    target = gaussian_filter1d(preferred, 2)
    result = fitted.copy()
    # Smoothing may overshoot the verified height interval of a flexed ankle.
    # Pin each rejected sample to its tested height and resolve neighbouring heights.
    while True:
      heights = smooth_height_drops(low, high, target)
      rejected = False
      result[:] = fitted
      for i in np.flatnonzero(abs(heights) > 0.0001):
        trial, value = trial_at(i, heights[i])
        if value < max(
          0.0015, np.max(np.where(distance[i] < 8, error[i], 0.25 * error[i]))
        ):
          result[i] = trial
        elif low[i] != high[i]:
          low[i] = high[i] = preferred[i]
          rejected = True
      if not rejected:
        return result
