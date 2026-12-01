"""Conservative, camera-only foothold checks on the reference actually sent to G1."""

import mujoco
import numpy as np
import torch


class GeometricFoothold:
  """Mixin for the single-robot rolling-reference probe."""

  def map_shift(self, ids, shift):
    # Propagate the nominal pelvis motion from the measured position. Translation
    # only: keep the clip's world heading, clock and destination unchanged.
    drift = self.pelvis[:2] - self.raw[self.phase, :2]
    return np.broadcast_to(drift, (len(ids), 2, 2)) if shift is None else drift + shift

  def footprint(self, poses, foot):
    samples = []
    for pose in poses:
      self.ik.data.qpos[:] = pose
      mujoco.mj_kinematics(self.ik.model, self.ik.data)
      pts = self.ik.sole_points()[foot]
      radius = self.ik.model.geom_size[self.ik.geom[foot], 0]
      # Include each collision capsule's lateral extent and its lowest material points.
      directions = np.stack((np.cos(self.angles), np.sin(self.angles)), axis=1)
      xy = pts[..., None, :2] + radius[:, None, None, None] * directions
      z = np.broadcast_to(pts[..., None, 2:], (*xy.shape[:-1], 1))
      samples.append(np.concatenate((xy, z), axis=-1).reshape(-1, 3))
    return np.stack(samples)

  angles = np.arange(8) * np.pi / 4

  def measure(self, xy):
    device_xy = torch.as_tensor(xy[None], dtype=torch.float32, device=self.device)
    z, ok = self.memory.at_world(device_xy, min_coverage=0.75)
    return z[0].cpu().numpy(), ok[0].cpu().numpy()

  def assess_support(self, soles):
    directions = np.stack((np.cos(self.angles), np.sin(self.angles)), axis=1)
    # Sample support at discrete rings surrounding the projected sole.
    rings = np.concatenate((np.zeros((1, 2)), 0.03 * directions, 0.06 * directions))
    xy = soles[..., None, :2] + rings
    z, ok = self.measure(xy)
    coverage = ok[..., 0].mean()
    if not np.all(ok[..., 0]):
      return -2, float(coverage), False
    for tier, count in enumerate((1, 9, 17)):
      if not ok[..., :count].all() or np.ptp(z[..., :count], axis=(1, 2)).max() > 0.03:
        # Missing samples limit the certified margin but do not establish
        # a physical edge. Require measured relief within a single phase.
        observed_edge = any(
          np.ptp(values[hits]) > 0.035
          for values, hits in zip(z[..., :count], ok[..., :count], strict=True)
          if np.any(hits)
        )
        return tier - 1, float(coverage), observed_edge
    return 2, float(coverage), False

  def choose_geometry(
    self, foot, land, end, ids, base_shift, mask, alpha, locked_offset=None
  ):
    idx = land - self.phase
    check = idx + np.unique(np.minimum([0, 3, 6], end - land - 1))
    drift = self.map_shift(ids, None)[0, 0] + self.origin[:2]
    baseline, _ = self.preview(ids, base_shift)

    def soles(poses, frames):
      p = self.footprint(poses[frames], foot)
      p[..., :2] += drift
      p[..., 2] += self.origin[2]
      return p

    original = soles(baseline, check)
    margin, coverage, edge = self.assess_support(original)
    log = dict(
      phase=int(self.phase),
      recheck=locked_offset is not None,
      land=int(land),
      foot=int(foot),
      nominal_tier=margin,
      measured_edge=bool(edge),
      coverage=coverage,
      checked=0,
      reachable=0,
      footprint_pass=0,
      swing_unknown=0,
      free_space_pass=0,
      swing_collision=0,
      safe=0,
    )
    self.diagnostics.append(log)
    if not edge or margin >= 1:
      return np.zeros(2)
    forward = self.rot[land, foot, :2, 0].copy()
    forward /= max(np.linalg.norm(forward), 1e-8)
    lateral = np.array([-forward[1], forward[0]])
    best = None
    for x in (0.0, -0.04, 0.04, -0.08, 0.08):
      for y in (0.0, -0.035, 0.035):
        offset = x * forward + y * lateral
        length = np.linalg.norm(offset)
        if locked_offset is not None and not np.allclose(offset, locked_offset):
          continue
        if length == 0:
          continue
        log["checked"] += 1
        trial = base_shift.copy()
        trial[mask, foot] += alpha * offset
        poses, _ = self.preview(ids, trial)
        actual = soles(poses, check)
        move = (actual - original)[..., :2].mean(1)
        if np.max(np.linalg.norm(move - offset, axis=1)) > min(0.025, 0.5 * length):
          continue
        log["reachable"] += 1
        tier, _, _ = self.assess_support(actual)
        if tier < max(1, margin + 1):
          continue
        # Before touchdown, reject a corrected swing that enters the measured
        # surface more deeply than the vertical-only trajectory.
        log["footprint_pass"] += 1
        swing = np.flatnonzero(mask & (ids < land))
        if swing.size:
          path = soles(poses, swing)
          ref = soles(baseline, swing)
          z, ok = self.measure(path[..., :2])
          z0, ok0 = self.measure(ref[..., :2])
          # Identical swept material points add no risk. For a changed
          # point above observed terrain the original height is irrelevant.
          changed = np.linalg.norm(path - ref, axis=-1) > 1.0e-6
          penetrating = path[..., 2] - z < -0.005
          uncertain = changed & (~ok | (penetrating & ~ok0))
          # Height beneath an airborne sole may be unknown even when camera
          # rays have directly observed the swept volume in front of the terrain.
          if uncertain.any() and getattr(self, "free_space", None) is not None:
            checked = self.free_space.observed_clear(path[uncertain], self.step)
            if checked.all():
              log["free_space_pass"] += 1
            changed[uncertain] &= ~checked
          if np.any(changed & (~ok | (penetrating & ~ok0))):
            log["swing_unknown"] += 1
            continue
          if np.any(
            changed & (path[..., 2] - z < np.minimum(0, ref[..., 2] - z0) - 0.005)
          ):
            log["swing_collision"] += 1
            continue
        log["safe"] += 1
        rank = (-tier, length)
        if best is None or rank < best[0]:
          best = rank, offset
    if best is not None:
      log["selected"] = best[1].tolist()
      return best[1]
    return np.zeros(2)


class DepthFreeSpace:
  """Short history of measured free space in front of the first depth return."""

  def __init__(self, directions, ray_starts, image_shape, max_ticks):
    from collections import deque

    self.frames = deque()
    self.max_ticks = max_ticks
    self.height, self.width = image_shape
    self.origin = ray_starts[0].copy()
    if not np.allclose(ray_starts, self.origin, atol=1e-5):
      raise ValueError("Expected a central pinhole camera")
    # Fit the homogeneous projection to the actual calibrated ray directions.
    uv = np.indices(image_shape)[::-1].reshape(2, -1).T
    zeros = np.zeros_like(directions)
    eq = np.vstack(
      (
        np.hstack((directions, zeros, -uv[:, :1] * directions)),
        np.hstack((zeros, directions, -uv[:, 1:] * directions)),
      )
    )
    self.projection = np.linalg.svd(eq, full_matrices=False)[2][-1].reshape(3, 3)
    pix = directions @ self.projection.T
    if np.max(abs(pix[:, :2] / pix[:, 2:] - uv)) > 0.02:
      raise ValueError("Depth image layout differs from calibrated ray order")

  def record(self, tick, pos, rotation, depth):
    self.frames.append((tick, pos + rotation @ self.origin, rotation, depth.copy()))
    while self.frames and tick - self.frames[0][0] > self.max_ticks:
      self.frames.popleft()

  def observed_clear(self, points, tick):
    flat = points.reshape(-1, 3)
    clear = np.zeros(len(flat), bool)
    for stamp, pos, rotation, depth in reversed(self.frames):
      if tick - stamp > self.max_ticks or clear.all():
        break
      remaining = np.flatnonzero(~clear)
      local = (flat[remaining] - pos) @ rotation
      proj = local @ self.projection.T
      uv = np.divide(
        proj[:, :2],
        proj[:, 2:],
        out=np.full_like(proj[:, :2], -2.0),
        where=abs(proj[:, 2:]) > 1.0e-8,
      )
      u, v = np.floor(uv).astype(int).T
      inside = (
        (local[:, 0] > 0.05)
        & (u >= 0)
        & (v >= 0)
        & (u + 1 < self.width)
        & (v + 1 < self.height)
      )
      u, v = u[inside], v[inside]
      rays = np.stack(
        (depth[v, u], depth[v + 1, u], depth[v, u + 1], depth[v + 1, u + 1]), axis=1
      )
      # Four neighbouring finite returns, each at least 3 cm behind the point.
      clear[remaining[inside]] = (
        (rays <= 2.0) & (rays > local[inside, :1] + 0.03)
      ).all(1)
    return clear.reshape(points.shape[:-1])
