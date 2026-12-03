"""Project pelvis motion onto unilateral support forces at fixed reference times."""

import mujoco
import numpy as np
from probe_g1_ankle_optimization import geometry
from scipy.optimize import nnls
from scipy.spatial.transform import Rotation


def contact_displacement(inertia, wrench, required, desired, dt):
  """Select nonnegative contact-ray loads and the compatible next pelvis increment.

  Each column of wrench corresponds to one body weight of normal force.
  The weak load prior favors one body weight; a 0.3 m lever converts angular
  corrections to comparable linear displacements in the least-squares cost.
  """
  mapping = (
    np.linalg.lstsq(inertia, np.column_stack([wrench, required]), rcond=1e-6)[0] * dt**2
  )
  change, demand = mapping[:, :-1], mapping[:, -1]
  scale = np.array([1, 1, 1, 0.3, 0.3, 0.3])
  count = change.shape[1]
  matrix = np.vstack(
    [scale[:, None] * change, 0.00004 * np.eye(count), 0.001 * np.ones(count)]
  )
  target = np.r_[scale * (demand + desired), np.zeros(count), 0.001]
  force, _ = nnls(matrix, target)
  return change @ force - demand


def balance_window(planner, poses, phase, foot_reference):
  """Sequential inverse dynamics with contact-preserving leg IK and a fixed window seam."""
  anchors = planner.stance_window.preview
  if not anchors or len(poses) < 4:
    return poses
  ik = planner.ik
  model, data = ik.model, ik.data
  dt = planner.dt
  weight = -model.body_subtreemass[model.body("robot/pelvis").id] * model.opt.gravity[2]
  ankle, rotation, soles = geometry(ik, foot_reference)
  sole_offsets = {}
  sole_bounds = {}
  for side in (0, 1):
    radii = model.geom_size[ik.geom[side], 0, None]
    centers = soles[0, side].copy()
    centers[..., 2] += radii
    local = (centers - ankle[0, side]) @ rotation[0, side]
    sole_offsets[side] = (local[..., 2] - radii).min()
    sole_bounds[side] = (
      (local[..., :2] - radii[..., None]).min(axis=(0, 1)),
      (local[..., :2] + radii[..., None]).max(axis=(0, 1)),
    )

  q = poses.copy()
  mass = np.empty((model.nv, model.nv))
  jac = np.empty((6, model.nv))
  prev_velocity = np.empty(model.nv)
  next_velocity = np.empty(model.nv)
  joints = ik.qaddr.ravel()
  offsets = np.zeros((len(q), 6))
  # Normalize forces to body weight. Inset the pressure polygon to leave room
  # for nonlinear IK and the independently audited Coulomb friction coefficient.
  for i in range(1, len(q) - 1):
    active = [
      (side, anchor)
      for (side, on, off), anchor in anchors.items()
      if on <= phase[i] < off
    ]
    mujoco.mj_differentiatePos(model, prev_velocity, dt, q[i - 1], q[i])
    mujoco.mj_differentiatePos(model, next_velocity, dt, q[i], q[i + 1])
    data.qpos[:] = q[i]
    data.qvel[:] = (prev_velocity + next_velocity) / 2
    mujoco.mj_forward(model, data)
    actual = ik.sole_points()
    cols = []
    for side, (anchor, flat) in active:
      height = anchor[2] + sole_offsets[side]
      pts = actual[side].reshape(-1, 3)
      xy = (pts[:, :2] - anchor[:2]) @ flat[:2, :2]
      lo, hi = sole_bounds[side]
      inside = ((xy >= lo) & (xy <= hi)).all(axis=1)
      close = pts[
        inside & (pts[:, 2] >= height - 0.004) & (pts[:, 2] <= height + 0.012)
      ]
      if not len(close):
        continue
      corners = np.unique(
        [
          np.argmax(close[:, :2] @ direction)
          for direction in ((1, 1), (1, -1), (-1, 1), (-1, -1))
        ]
      )
      mu = min(0.48, model.geom_friction[ik.geom[side], 0].min())
      rays = np.array([[mu, 0, 1], [-mu, 0, 1], [0, mu, 1], [0, -mu, 1]])
      for point in 0.80 * close[corners] + 0.20 * close[corners].mean(0):
        mujoco.mj_jac(model, data, jac[:3], jac[3:], point, ik.ankles[side])
        if np.linalg.norm(jac[:3] @ data.qvel) <= 0.24:
          cols.append(jac[:3].T @ rays.T)
    if not cols and not offsets[i - 1 : i + 1].any():
      continue
    # Moving the pelvis requires coordinated leg motion to keep both ankle
    # transforms fixed. Map a six-axis pelvis displacement into generalized coordinates.
    tangent = np.zeros((model.nv, 6))
    tangent[:6] = np.eye(6)
    for side, body in enumerate(ik.ankles):
      mujoco.mj_jacBody(model, data, jac[:3], jac[3:], body)
      tangent[ik.daddr[side]] = np.linalg.lstsq(
        jac[:, ik.daddr[side]], -jac[:, :6], rcond=0.01
      )[0]
    # Carry position and velocity into the next sample, with a damped return
    # to the nominal path when contact observations expire.
    extrapolated = 2 * offsets[i] - offsets[i - 1]
    desired = 1.6 * offsets[i] - 0.65 * offsets[i - 1]
    delta = desired.copy()
    if cols:
      wrench = np.column_stack(cols) * weight
      mujoco.mj_fullM(model, data, mass)
      required = (
        mass @ ((next_velocity - prev_velocity) / dt)
        + data.qfrc_bias
        - data.qfrc_passive
      )
      inertia = (mass @ tangent)[:6]
      delta = contact_displacement(inertia, wrench[:6], required[:6], desired, dt)
    extra_acceleration = np.array([15.0] * 3 + [40.0] * 3)
    delta = np.clip(
      delta,
      extrapolated - extra_acceleration * dt**2,
      extrapolated + extra_acceleration * dt**2,
    )
    # Bound the acceleration of the proposed root itself as well as the
    # correction. A curved or spliced nominal root can already carry a spike.
    ballistic = q[i, :3] + (q[i, :3] - q[i - 1, :3])
    bend = q[i + 1, :3] + delta[:3] - ballistic
    delta[:3] += (min(1.0, 12.0 * dt**2 / max(1e-9, np.linalg.norm(bend))) - 1) * bend
    # A bounded step avoids integrating an infeasible support schedule into a
    # large change of motion intent. Refit both feet against the fixed source clock.
    delta *= min(
      1.0,
      0.10 / max(0.10, np.linalg.norm(delta[:3])),
      0.14 / max(0.14, np.linalg.norm(delta[3:])),
    )
    for amount in (1.0, 0.5, 0.25):
      offset = delta * amount
      target = q[i + 1].copy()
      target[:3] += offset[:3]
      target[3:7] = (
        Rotation.from_quat(target[3:7], scalar_first=True)
        * Rotation.from_rotvec(offset[3:])
      ).as_quat(scalar_first=True)
      target[joints] = np.clip(
        target[joints] + tangent[ik.daddr.ravel()] @ offset, *ik.limits.reshape(-1, 2).T
      )
      for side in (0, 1):
        planner.solve_leg(target, side, ankle[i + 1, side], rotation[i + 1, side])
      data.qpos[:] = target
      mujoco.mj_kinematics(model, data)
      pos_error = np.linalg.norm(data.xpos[ik.ankles] - ankle[i + 1], axis=1)
      orientation_error = Rotation.from_matrix(
        rotation[i + 1] @ data.xmat[ik.ankles].reshape(2, 3, 3).transpose(0, 2, 1)
      ).magnitude()
      if np.max(pos_error + 0.12 * orientation_error) <= 0.001:
        q[i + 1] = target
        offsets[i + 1] = offset
        break
  return q


def select_contact_window(
  planner, poses, projected, phase, foot_reference, source_poses
):
  """Check the realized post-IK poses before committing the next control period."""
  from gap_footholds import eligible_footprint
  from scipy.optimize import linprog
  from stair_centroidal_preview import generalized_velocities

  ik, dt = planner.ik, planner.dt
  model, data = ik.model, ik.data
  # These are exactly the intervals that survive until the following replan,
  # including its two inherited poses. A longer speculative tail can change.
  n = min(len(poses), planner.period + 2)
  if n < 3:
    return projected
  dofs = model.jnt_dofadr[model.actuator_trnid[:, 0]]
  force_lo, force_hi = model.actuator_forcerange.T
  mass = np.empty((model.nv, model.nv))
  jac = np.empty((3, model.nv))
  anchors = planner.stance_window.preview
  bw = -model.body_subtreemass[model.body("robot/pelvis").id] * model.opt.gravity[2]
  ankle_path, orientation_path, reference_sole = geometry(ik, foot_reference)
  # Only use cached tread heights directly underneath a verified sole footprint.
  radii = model.geom_size[ik.geom, 0, None]
  centers = reference_sole[0].copy()
  centers[..., 2] += radii
  local = np.einsum(
    "snkj,sji->snki", centers - ankle_path[0, :, None, None], orientation_path[0]
  )
  bottom = (local[..., 2] - radii).min((1, 2))
  lower = (local[..., :2] - radii[..., None]).min((1, 2))
  upper = (local[..., :2] + radii[..., None]).max((1, 2))

  legs = ik.daddr.ravel()
  source_velocity = generalized_velocities(model, source_poses[:n], dt)[:, legs]

  def score(q):
    _, _, points = geometry(ik, q[:n])
    z, seen = planner.sample(points[..., :2])
    for (side, on, off), (center, flat) in anchors.items():
      xy = (points[:, side, ..., :2] - center[:2]) @ flat[:2, :2]
      inside = ((xy >= lower[side]) & (xy <= upper[side])).all(-1)
      use = (
        inside
        & ~seen[:, side]
        & ((phase[:n] >= on - 8) & (phase[:n] < off + 8))[:, None, None]
      )
      z[:, side][use] = center[2] + bottom[side]
      seen[:, side] |= use
    allowed = eligible_footprint(
      planner.support_region, points[..., :2].reshape(n, 2, -1, 2)
    )
    vel = generalized_velocities(model, q[:n], dt)
    acc = np.diff(vel, axis=0) / dt
    accel = np.linalg.norm(acc[:, :3], axis=1)
    invalid = 0
    contact_failures = 0
    for i, acceleration in enumerate(acc, start=1):
      data.qpos[:] = q[i]
      data.qvel[:] = (vel[i - 1] + vel[i]) / 2
      mujoco.mj_forward(model, data)
      gap = points[i, ..., 2] - z[i]
      depth = np.any(seen[i] & (gap < -0.005))
      columns = []
      for side, capsule, k in np.argwhere(
        allowed[i, :, None, None] & seen[i] & (gap >= -0.005) & (gap <= 0.015)
      ):
        mujoco.mj_jac(
          model, data, jac, None, points[i, side, capsule, k], ik.ankles[side]
        )
        if np.linalg.norm(jac @ data.qvel) <= 0.25:
          mu = min(0.48, model.geom_friction[ik.geom[side, capsule], 0])
          columns.extend(
            np.array([[mu, 0, 1], [-mu, 0, 1], [0, mu, 1], [0, -mu, 1]]) @ jac
          )
      feasible = False
      if columns and not depth:
        mujoco.mj_fullM(model, data, mass)
        demand = mass @ acceleration + data.qfrc_bias - data.qfrc_passive
        wrench = np.asarray(columns).T
        result = linprog(
          np.ones(len(columns)),
          A_eq=wrench[:6],
          b_eq=demand[:6] / bw,
          A_ub=np.vstack((-wrench[dofs], wrench[dofs])),
          b_ub=np.r_[force_hi - demand[dofs], demand[dofs] - force_lo] / bw,
          bounds=(0, None),
          method="highs",
        )
        feasible = result.success
      contact_failures += int(not feasible)
      invalid += int(not feasible or accel[i - 1] > 12.0 + 1.0e-5)
    foot_error = np.max(np.linalg.norm(points - reference_sole[:n], axis=-1))
    # Prefer a window satisfying both conditions. When all candidates fail,
    # penalize the magnitude of a spike as well as the number of failed samples.
    # Measure injected joint motion relative to the source gait at the same
    # phase. A 0.25 m leg segment maps an angular step to a displacement scale.
    edit = dt * (vel[:, legs] - source_velocity)
    leg_edit = np.abs(edit).max() + np.abs(np.diff(edit, axis=0)).max()
    cost = (
      0.25 * leg_edit / 0.01
      + invalid
      + np.maximum(0, accel - 12).sum() / 12
      + contact_failures * 0.5
      + foot_error / 0.01
    )
    return float(cost), int(invalid), int(contact_failures)

  mid = (poses + projected) / 2
  start = Rotation.from_quat(poses[:, 3:7], scalar_first=True)
  end = Rotation.from_quat(projected[:, 3:7], scalar_first=True)
  mid[:, 3:7] = (
    Rotation.from_rotvec(0.5 * (end * start.inv()).as_rotvec()) * start
  ).as_quat(scalar_first=True)
  mid[:2] = poses[:2]
  # Offer a horizon-wide correction with inherited velocity. Its IK may lose
  # support near leg extension, so evaluate it using the same final-pose test.
  smooth = projected.copy()
  diff = np.diff(np.eye(len(poses)), n=2, axis=0)
  free = diff[:, 2:]
  weight = planner.period**4
  smooth[2:, :3] = np.linalg.solve(
    np.eye(len(free)) + weight * free.T @ free,
    projected[2:, :3] - weight * free.T @ (diff[:, :2] @ poses[:2, :3]),
  )
  for i in range(2, len(smooth)):
    for side in (0, 1):
      planner.solve_leg(smooth[i], side, ankle_path[i, side], orientation_path[i, side])
  candidates = {
    "projected": projected,
    "intermediate": mid,
    "fitted": poses,
    "smooth": smooth,
  }
  scores = {name: score(q) for name, q in candidates.items()}
  chosen = min(scores, key=lambda name: (scores[name][1] > 0, scores[name][0]))
  _, invalid, unsupported = scores[chosen]
  planner.last_contact_check = dict(
    candidate=chosen, invalid=invalid, unsupported=unsupported, samples=n - 2
  )
  return candidates[chosen]
