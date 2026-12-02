"""Contact- and actuator-constrained path timing for the learned stair reference."""

from time import perf_counter

import mujoco
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation, Slerp
from stair_centroidal_preview import generalized_velocities
from stair_student_preview import StudentStairPreview


def splice(model, poses, previous, ticks):
  """Join on the old forecast at the current tick and one tick later."""
  joined = poses.copy()
  count = min(ticks, len(previous), len(poses))
  if count < 3:
    raise ValueError("A trajectory splice needs at least three forecast samples")
  u = np.linspace(0.0, 1.0, count - 1)
  weight = np.r_[0.0, u**3 * (10 - 15 * u + 6 * u**2)]
  tangent = np.empty(model.nv)
  for i, alpha in enumerate(weight):
    mujoco.mj_differentiatePos(model, tangent, 1, previous[i], poses[i])
    joined[i] = previous[i]
    mujoco.mj_integratePos(model, joined[i], tangent, alpha)
  joined[:2] = previous[:2]
  return joined


def effort_rows(ik, poses, phases, events, goals, dt):
  """Affine normalized inequalities for squared path speed on adjacent segments.

  Within each path interval the squared speed varies linearly. At a knot the
  acceleration is q'' * mean(b) + q' * diff(b)/(2*dt). Bias is interpolated
  between rest and nominal speed (exact for gravity and Coriolis terms).
  """
  m, d = ik.model, ik.data
  dofs = m.jnt_dofadr[m.actuator_trnid[:, 0]]
  if not (np.all(m.actuator_forcelimited) and np.all(m.actuator_gear[:, 0] == 1)):
    raise ValueError("Stair timing requires torque-limited direct-drive joints")
  dq = generalized_velocities(m, poses, dt)
  M = np.empty((m.nv, m.nv))
  J = np.empty((6, m.nv))
  weight = -m.body_subtreemass[m.body("robot/pelvis").id] * m.opt.gravity[2]
  rows, cols, values, upper = [], [], [], []
  single = 0
  for i in range(1, len(poses) - 1):
    stage = np.searchsorted([e[0] for e in events], phases[i])
    if stage == len(events):
      break
    swing = events[stage][1]
    stance = 1 - swing
    d.qpos[:] = poses[i]
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    pts = ik.sole_points().reshape(2, -1, 3)
    ground = pts[stance, :, 2].min()
    # Only impose the single-stance equations when the planned swing foot
    # is clearly airborne. The nominal touchdown levels come from the map.
    if pts[swing, :, 2].min() <= max(ground, goals[stage][2]) + 0.012:
      continue
    single += 1
    rest = (d.qfrc_bias - d.qfrc_passive).copy()
    vel = (dq[i] + dq[i - 1]) / 2
    d.qvel[:] = vel
    mujoco.mj_forward(m, d)
    mujoco.mj_fullM(m, d, M)
    nominal = M @ ((dq[i] - dq[i - 1]) / dt) + d.qfrc_bias - d.qfrc_passive
    slope = M @ vel / (2 * dt)
    rhs = np.column_stack(
      (rest, (nominal - rest) / 2 - slope, (nominal - rest) / 2 + slope)
    )
    ankle = ik.ankles[stance]
    mujoco.mj_jacBody(m, d, J[:3], J[3:], ankle)
    wrench = np.linalg.solve(J[:, :6].T, rhs[:6])
    torque = (rhs - J.T @ wrench)[dofs]
    lo, hi = m.actuator_forcerange.T
    # Each row is c + a*b_left + b*b_right <= 0, in normalized units.
    effort = np.vstack((torque / hi[:, None], torque / lo[:, None]))
    effort[:, 0] -= 1
    F, T = wrench[:3], wrench[3:]
    Fz = F[2]
    friction = m.geom_friction[ik.geom[stance], 0].min()
    contact = [-Fz / weight]
    contact[0][0] += 0.02
    for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
      contact.append((sx * F[0] + sy * F[1] - friction * Fz) / weight)
    # Bound the pressure point on the lowermost sole patch, expressed about
    # the ankle. Work in moments to avoid dividing by a small normal force.
    toe = d.xmat[ankle].reshape(3, 3)[:2, 0].copy()
    toe /= np.linalg.norm(toe)
    patch = pts[stance, pts[stance, :, 2] <= ground + 0.003, :2] - d.xpos[ankle, :2]
    moment = (ground - d.xpos[ankle, 2]) * F[:2] + np.stack((-T[1], T[0]))
    for axis in (toe, np.array([-toe[1], toe[0]])):
      proj = patch @ axis
      # Degenerate toe/heel contacts retain the measured capsule center.
      contact.extend(
        (
          (axis @ moment - proj.max() * Fz) / (weight * 0.05),
          (proj.min() * Fz - axis @ moment) / (weight * 0.05),
        )
      )
    block = np.vstack((effort, contact))
    idx = np.arange(len(upper), len(upper) + len(block))
    rows.extend(np.repeat(idx, 2))
    cols.extend(np.tile([i - 1, i], len(block)))
    values.extend(block[:, 1:].ravel())
    upper.extend(-block[:, 0])
  return (
    sparse.csr_matrix((values, (rows, cols)), shape=(len(upper), len(dq))),
    np.asarray(upper),
    single,
  )


def retime(ik, poses, phase, events, goals, dt):
  A, upper, nframes = effort_rows(ik, poses, phase, events, goals, dt)
  # Drop inequalities satisfied for the entire speed box before allocating
  # slack variables. This also avoids optimizing thousands of inactive torques.
  worst = A.maximum(0).sum(axis=1) + 0.36 * A.minimum(0).sum(axis=1)
  active = np.asarray(worst).ravel() > upper
  A, upper = A[active], upper[active]
  n = len(poses) - 1
  diagnostics = dict(single_support_knots=nframes)
  if not len(upper):
    return poses, phase, diagnostics
  # Relax impossible contact and torque rows explicitly. Keep speed continuous
  # through contact changes and preserve the first interval of the old forecast.
  D = sparse.diags((-np.ones(n - 1), np.ones(n - 1)), (0, 1), shape=(n - 1, n))
  K = sparse.vstack((A, D, -D), format="csr")
  S = sparse.vstack(
    (-sparse.eye(len(upper)), sparse.csr_matrix((2 * (n - 1), len(upper))))
  )
  ceiling = np.r_[upper, np.full(2 * (n - 1), 0.14)]
  bounds = [(1, 1)] + [(0.36, 1)] * (n - 2) + [(1, 1)] + [(0, None)] * len(upper)
  sol = linprog(
    np.r_[-np.ones(n), np.full(len(upper), 16.0)],
    A_ub=sparse.hstack((K, S)),
    b_ub=ceiling,
    bounds=bounds,
    method="highs",
  )
  diagnostics["solver_status"] = int(sol.status)
  if not sol.success:
    return poses, phase, diagnostics
  b = sol.x[:n]
  diagnostics.update(
    nominal_excess=float(np.maximum(A @ np.ones(n) - upper, 0).sum()),
    optimized_excess=float(np.maximum(A @ b - upper, 0).sum()),
  )
  # b lives at interval midpoints. Integrate wall time in source-frame units.
  wall = np.r_[0, np.cumsum(1 / np.sqrt(b))]
  # Put each planned landing exactly on a controller tick. Interpolation
  # across a touchdown can otherwise report a moving stance foot or relaunch
  # that foot before its last target sample is ever issued.
  knots = np.unique(np.r_[1, [np.searchsorted(phase, e[0]) for e in events], n])
  for first, last in zip(knots[:-1], knots[1:], strict=True):
    u = (wall[first : last + 1] - wall[first]) / (wall[last] - wall[first])
    a, z = wall[first], wall[last]
    offset_first = np.rint(a) - a
    offset_last = np.rint(z) - z
    weight = u**3 * (10 - 15 * u + 6 * u * u)
    correction = offset_first + weight * (offset_last - offset_first)
    # Keep the unrounded timing of shared endpoints for the next interval.
    wall[first:last] += correction[:-1]
  wall[-1] = np.rint(wall[-1])
  at = np.interp(np.arange(int(wall[-1]) + 1), wall, np.arange(n + 1))
  left = np.minimum(at.astype(int), n - 1)
  out = poses[left] + (at - left)[:, None] * (poses[left + 1] - poses[left])
  out[:, 3:7] = Slerp(
    np.arange(n + 1), Rotation.from_quat(poses[:, 3:7], scalar_first=True)
  )(at).as_quat(scalar_first=True)
  out[:2] = poses[:2]
  return out, np.interp(at, np.arange(n + 1), phase), diagnostics


class DynamicStairPreview(StudentStairPreview):
  def contacts_ahead(self):
    result = super().contacts_ahead()
    if result is None or self.last is None:
      return result
    events = result[0]
    stance = 1 - events[0][1]
    ik = self.ik

    def support(q):
      ik.data.qpos[:] = q
      mujoco.mj_kinematics(ik.model, ik.data)
      return ik.data.xpos[ik.ankles[stance]].copy(), ik.sole_points()[
        stance, ..., 2
      ].min()

    now, frame_height = support(self.last[self.period])
    following, _ = support(self.last[self.period + 1])
    q = self.sim.sim.data.qpos[0].cpu().numpy().astype(float)
    q[:3] -= self.origin
    _, measured_height = support(q)
    if not hasattr(self, "approach_wait"):
      self.approach_wait = []
    height_gap = abs(frame_height - measured_height)
    travel = np.linalg.norm(following - now)
    # Give the current gait up to three updates to finish seating the stance
    # foot. Re-query the observed map and the contact sequence at every update.
    waited = self.step - self.approach_wait[0]["tick"] if self.approach_wait else 0
    if waited < 3 * self.period and (height_gap > 0.003 or travel > 0.0015):
      self.approach_wait.append(
        dict(tick=self.step, sole_gap_m=float(height_gap), ankle_travel_m=float(travel))
      )
      return None
    return result

  def join_contact(self, poses, phase, events):
    """Seat the forecast stance foot without sliding it to the measured ankle."""
    ik = self.ik
    previous = self.last[self.period :]
    ticks = min(round(0.24 / self.dt), len(previous), len(poses))
    joined = splice(ik.model, poses, previous, ticks)
    stance = 1 - events[0][1]
    body = ik.ankles[stance]

    def ankle(q):
      ik.data.qpos[:] = q
      mujoco.mj_kinematics(ik.model, ik.data)
      return ik.data.xpos[body].copy(), ik.data.xmat[body].reshape(3, 3).copy()

    # Preserve the inherited stance velocity, then arrest it smoothly. The
    # old plan may still be lowering this foot at the instant of takeover.
    p0, _ = ankle(previous[0])
    p1, r1 = ankle(previous[1])
    anchor, _ = ankle(poses[0])
    delta_xy = p1[:2] - anchor[:2]
    land = np.searchsorted(phase, events[0][0])
    release = max(1, round(0.24 / self.dt))
    next_swing = len(events) > 1
    stop = min(len(poses), land + release) if next_swing else len(poses)
    for i in range(2, stop):
      target, rot = ankle(poses[i])
      u = np.clip((i - land) / release, 0, 1) if next_swing else 0
      fade = 1 - u**3 * (10 - 15 * u + 6 * u * u)
      target[:2] += delta_xy * fade
      if i < ticks:
        u = (i - 1) / (ticks - 1)
        blend = u**3 * (10 - 15 * u + 6 * u * u)
        inertial = (p1 - p0) * (i - 1) * (1 - u) ** 3
        target = p1 + blend * (target - p1) + inertial
        relative = Rotation.from_matrix(r1.T @ rot).as_rotvec()
        rot = r1 @ Rotation.from_rotvec(blend * relative).as_matrix()
      self.solve_leg(joined[i], stance, target, rot)
    return joined

  def make_sequence(self, events, goals, forward, lift=0.0):
    start = perf_counter()
    poses, phase = super().make_sequence(events, goals, forward, lift)
    previous = None if self.last is None else self.last[self.period : self.period + 2]
    if previous is not None:
      poses = self.join_contact(poses, phase, events)
    out, phase, stats = retime(self.ik, poses, phase, events, goals, self.dt)
    if previous is not None:
      vel = generalized_velocities(self.ik.model, previous, self.dt)[0]
      next_vel = generalized_velocities(self.ik.model, out[:2], self.dt)[0]
      stats.update(
        splice_root_delta_m=float(np.linalg.norm(out[0, :3] - previous[0, :3])),
        splice_velocity_delta_inf=float(np.max(abs(vel - next_vel))),
      )
    if not hasattr(self, "dynamic_reports"):
      self.dynamic_reports = []
    self.dynamic_reports.append(
      dict(
        tick=self.step,
        input_frames=len(poses),
        output_frames=len(out),
        generation_ms=1000 * (perf_counter() - start),
        **stats,
      )
    )
    return out, phase
