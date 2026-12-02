"""Foot-placement-preserving refinement of an offline G1 TCRS descent clip."""

from dataclasses import dataclass

import mujoco
import numpy as np
import osqp
from probe_g1_ankle_optimization import geometry
from scipy import sparse
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation, Slerp
from stair_centroidal_preview import generalized_velocities

DT = 0.02
SWING_RELEASE_FRAMES = 4
PELVIS_XY_ACCELERATION_BUDGET = 6.0  # m/s² per axis on the refinement clock


@dataclass
class Stance:
  foot: int
  begin: int
  end: int  # exclusive, in source frames
  center: np.ndarray
  rotation: np.ndarray
  ankle: np.ndarray
  surface: int


def terrain_hit(model, data, xy):
  group = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
  geom = np.array([-1], dtype=np.int32)
  normal = np.zeros(3)
  distance = mujoco.mj_ray(
    model,
    data,
    np.r_[xy, 5.0],
    np.array([0.0, 0.0, -1.0]),
    group,
    True,
    -1,
    geom,
    normal,
  )
  if distance < 0 or normal[2] < 0.99:
    raise ValueError("Expected a horizontal stair surface below the sample")
  return 5.0 - distance, int(geom[0])


def runs(mask):
  edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
  return list(zip(edges[::2], edges[1::2], strict=True))


def infer_stances(ik, source, nominal):
  """Use the LAFAN contact clock and the actual TCRS sole center at each landing."""
  ankles, _, soles = geometry(ik, source)
  low = soles[..., 2].min(axis=(-1, -2))
  slow = np.linalg.norm(np.gradient(ankles, axis=0) / DT, axis=-1) < 0.45
  ankles, rotations, soles = geometry(ik, nominal)
  soles = soles.reshape(len(nominal), 2, -1, 3)
  mujoco.mj_forward(ik.model, ik.data)
  stances = []
  for foot in (0, 1):
    for begin, end in runs(slow[:, foot] & (low[:, foot] < 0.035)):
      if end - begin < 4:
        continue
      points = soles[begin, foot]
      rotation = rotations[begin, foot]
      yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
      flat = Rotation.from_euler("z", yaw).as_matrix()
      center = points.mean(0)
      height, surface = terrain_hit(ik.model, ik.data, center[:2])
      # sole_points subtracts the capsule radius in world Z. Rotate the
      # physical capsule centers, then subtract that radius at the new pose.
      radii = np.repeat(ik.model.geom_size[ik.geom[foot], 0], 5)
      offsets = points - ankles[begin, foot]
      offsets[:, 2] += radii
      offsets = offsets @ rotation @ flat.T
      offsets[:, 2] -= radii
      ankle = np.r_[center[:2] - offsets[:, :2].mean(0), height - offsets[:, 2].min()]
      stances.append(
        Stance(foot, int(begin), int(end), center[:2], flat, ankle, surface)
      )
  return stances


def release_position(nominal, offset, initial_velocity, duration, elapsed):
  """Cubic Hermite bridge from a planted foot to the nominal swing (units: frames)."""
  u = elapsed / duration
  return nominal + (1 - u) ** 2 * ((1 + 2 * u) * offset - elapsed * initial_velocity)


def contact_fit(planner, nominal, stances, begin, end):
  """Fit soles in the requested window with an eight-frame pelvis splice on either side."""
  ik = planner.ik
  ankles, rotations, _ = geometry(ik, nominal)
  nominal_ankles = ankles.copy()
  result = nominal.copy()
  for foot in (0, 1):
    spans = [s for s in stances if s.foot == foot]
    for t in range(begin, end + 1):

      def distance(s, t=t):
        return max(s.begin - t, t - (s.end - 1), 0)

      stance = min(spans, key=distance)
      weight = np.clip(
        min((t - begin) / 8, (end - t) / 10, 1 - distance(stance) / 8), 0, 1
      )
      if weight <= 0:
        continue
      weight = weight**3 * (10 - 15 * weight + 6 * weight**2)
      pos = ankles[t, foot] + weight * (stance.ankle - ankles[t, foot])
      if t >= stance.end:
        last = stance.end - 1
        next_on = min((s.begin for s in spans if s.begin > last), default=len(nominal))
        # Rejoin nominal before the next landing blend starts; short swings
        # retain the existing two-contact interpolation.
        join = last + SWING_RELEASE_FRAMES
        if begin + 8 <= last and join <= min(end - 10, next_on - 8):
          path = nominal_ankles[:, foot]
          velocity = (path[last + 1] - path[last - 1]) / 2
          pos[:2] = path[t, :2]
          if t < join:
            pos[:2] = release_position(
              path[t, :2],
              stance.ankle[:2] - path[last, :2],
              velocity[:2],
              join - last,
              t - last,
            )
      rot = Rotation.from_matrix(stance.rotation @ rotations[t, foot].T)
      orientation = (
        Rotation.from_rotvec(weight * rot.as_rotvec()).as_matrix() @ rotations[t, foot]
      )
      ankles[t, foot] = pos
      rotations[t, foot] = orientation

  def fit_at(t, drop):
    pose = nominal[t].copy()
    pose[2] -= drop
    for foot in (0, 1):
      planner.solve_leg(pose, foot, ankles[t, foot], rotations[t, foot])
    ik.data.qpos[:] = pose
    mujoco.mj_kinematics(ik.model, ik.data)
    err = np.linalg.norm(ik.data.xpos[ik.ankles] - ankles[t], axis=1).max()
    return pose, err

  # At fixed pelvis height some retargeted legs are already at full extension.
  # Use only vertical kinematic accommodation; both horizontal targets stay fixed.
  # Start and finish the pelvis splice outside the ankle edit. An immediate
  # height change on the first modified ankle frame can require negative Fz.
  begin = max(0, begin - 8)
  end = min(len(nominal) - 1, end + 8)
  needed = np.zeros(len(nominal))
  for t in range(begin + 1, end):
    for drop in np.arange(0, 0.151, 0.005):
      _, err = fit_at(t, drop)
      if err < 0.00045:
        needed[t] = drop
        break
    else:
      raise ValueError(f"Foot placement is unreachable at source frame {t}")
  envelope = gaussian_filter1d(maximum_filter1d(needed, size=9), 2)
  window = slice(begin, end + 1)
  lower = needed[window]
  upper = np.full(len(lower), 0.15)
  upper[:2] = upper[-2:] = 0.0
  if np.any(lower > upper):
    raise ValueError(
      "A longer contact-fit window is required for a stationary height splice"
    )
  # Couple neighbouring drops through a curvature penalty. If IK rejects a
  # sample, tighten its bound and resolve the entire curve before emitting it.
  target = envelope[window]
  while True:
    drops = smooth_height_drops(lower, upper, target)
    rejected = False
    for offset in range(1, len(drops) - 1):
      t = begin + offset
      result[t], err = fit_at(t, drops[offset])
      if err > 0.0007:
        gap = drops[offset] - lower[offset]
        if gap <= 0:
          raise ValueError(f"Verified pelvis height no longer fits at frame {t}")
        upper[offset] = lower[offset] + (gap / 2 if gap > 0.0001 else 0)
        rejected = True
    if not rejected:
      break
  return result


def smooth_height_drops(lower, upper, target):
  """Fit the reachable height envelope, penalizing discrete acceleration (50 Hz)."""
  n = len(lower)
  eye = sparse.eye(n, format="csc")
  second = sparse.diags(
    [np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n)
  )
  solver = osqp.OSQP()
  solver.setup(
    P=sparse.triu(eye + 16 * second.T @ second, format="csc"),
    q=-target,
    A=eye,
    l=lower,
    u=upper,
    eps_abs=1e-8,
    eps_rel=1e-8,
    max_iter=20000,
    verbose=False,
  )
  sol = solver.solve(raise_error=False)
  if sol.info.status_val not in (1, 2):
    raise RuntimeError("Pelvis height fit: " + sol.info.status)
  return np.clip(sol.x, lower, upper)


def warp(poses, knots, delays):
  """Redistribute time between events. Both endpoints and the total duration are fixed."""
  knots = np.asarray(knots)
  wall = knots + np.asarray(delays)
  if np.any(np.diff(wall) <= 0):
    raise ValueError("Contact events must remain ordered")
  phase = PchipInterpolator(wall, knots)(np.arange(len(poses)))
  idx = np.minimum(phase.astype(int), len(poses) - 2)
  u = (phase - idx)[:, None]
  out = (1 - u) * poses[idx] + u * poses[idx + 1]
  out[:, 3:7] = Slerp(
    np.arange(len(poses)), Rotation.from_quat(poses[:, 3:7], scalar_first=True)
  )(phase).as_quat(scalar_first=True)
  exact = phase == np.rint(phase)
  out[exact] = poses[np.rint(phase[exact]).astype(int)]
  return out, phase


def handoff_rows(phase, stances, owners):
  """Soft pressure-share and per-foot force slew targets, in body-weight units.

  Each contact generator has unit normal component. Single-support feet and
  swing feet are represented in the force-difference rows even at transitions.
  """
  loads = sparse.block_diag(
    [np.stack([side == 0, side == 1]).astype(float) for side in owners], format="csr"
  )
  ratio = np.zeros((len(owners), 2))
  wall = np.arange(len(phase))
  for i, t in enumerate(phase[1:-1]):
    active = sorted((s for s in stances if s.begin <= t < s.end), key=lambda s: s.begin)
    if len(active) != 2:
      continue
    old, new = active
    on, off = np.interp([new.begin, old.end], phase, wall)
    u = np.clip((i + 1 - on) / (off - on), 0, 1)
    share = u * u * (3 - 2 * u)
    ratio[i, new.foot] = 1 - share
    ratio[i, old.foot] = -share
  target = sparse.block_diag(ratio[:, None, :], format="csr") @ loads
  diff = sparse.diags(
    [-np.ones(len(owners) - 1), np.ones(len(owners) - 1)],
    [0, 1],
    shape=(len(owners) - 1, len(owners)),
  )
  slew = sparse.kron(diff, sparse.eye(2)) @ loads
  return sparse.vstack((0.5 * target, 0.25 * slew), format="csr")


def linearized_balance(
  ik, poses, phase, stances, handoff=False, *, collect_loads=False
):
  """Linearize full floating-base inverse dynamics along foot-preserving pose edits.

  Free coordinates (in cm / centiradians) translate the pelvis or rotate the
  waist. Leg corrections preserve both ankle frames. Independent nonnegative
  friction-pyramid generators model load sharing across the soles.
  """
  m, d = ik.model, ik.data
  speed = generalized_velocities(m, poses, DT)
  actuator = m.jnt_dofadr[m.actuator_trnid[:, 0]]
  if not (np.all(m.actuator_forcelimited) and np.all(m.actuator_gear[:, 0] == 1)):
    raise ValueError("Requires torque-limited direct-drive joints")
  waist = [
    m.joint("robot/waist_" + axis + "_joint").id for axis in ("yaw", "roll", "pitch")
  ]
  weight = -m.body_subtreemass[m.body("robot/pelvis").id] * m.opt.gravity[2]
  mass = np.empty((m.nv, m.nv))
  jac = np.empty((6, m.nv))
  maps, inertia, forces, required = [], [], [], []
  owners = []
  for i, pose in enumerate(poses):
    d.qpos[:] = pose
    d.qvel[:] = (speed[max(0, i - 1)] + speed[min(i, len(speed) - 1)]) / 2
    mujoco.mj_forward(m, d)
    B = np.zeros((m.nv, 6))
    B[:3, :3] = np.eye(3)
    B[m.jnt_dofadr[waist], 3:] = np.eye(3)
    for side, ankle in enumerate(ik.ankles):
      mujoco.mj_jacBody(m, d, jac[:3], jac[3:], ankle)
      leg = jac[:, ik.daddr[side]]
      B[ik.daddr[side]] = np.linalg.lstsq(leg, -jac @ B, rcond=0.015)[0]
    maps.append(B * 0.01)
    mujoco.mj_fullM(m, d, mass)
    inertia.append(mass.copy())
    if not 0 < i < len(poses) - 1:
      continue
    rhs = mass @ ((speed[i] - speed[i - 1]) / DT) + d.qfrc_bias - d.qfrc_passive
    required.append(rhs)
    cols, sides = [], []
    pts = ik.sole_points().reshape(2, -1, 3)
    for s in stances:
      if not s.begin <= phase[i] < s.end:
        continue
      sole = pts[s.foot]
      # Four extremal material samples, inside the physical foot polygon.
      axes = (sole[:, :2] - s.center) @ s.rotation[:2, :2]
      ids = np.unique(
        [
          np.argmax(axes @ direction)
          for direction in ((1, 1), (1, -1), (-1, 1), (-1, -1))
        ]
      )
      mu = min(m.geom_friction[ik.geom[s.foot], 0].min(), m.geom_friction[s.surface, 0])
      rays = np.array([[mu, 0, 1], [-mu, 0, 1], [0, mu, 1], [0, -mu, 1]])
      # Leave a pressure-point margin for the nonlinear IK and force audit.
      for site in 0.85 * sole[ids] + 0.15 * sole[ids].mean(0):
        mujoco.mj_jac(m, d, jac[:3], jac[3:], site, int(ik.ankles[s.foot]))
        cols.append(jac[:3].T @ rays.T * weight)
        if handoff or collect_loads:
          sides.extend([s.foot] * len(rays))
    if handoff or collect_loads:
      owners.append(np.array(sides, dtype=int))
    forces.append(np.column_stack(cols) if cols else np.zeros((m.nv, 0)))
  n = len(poses)
  dd = sparse.diags(
    [np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n)
  )
  A = (
    sparse.block_diag(inertia[1:-1])
    @ sparse.kron(dd, sparse.eye(m.nv))
    @ sparse.block_diag(maps)
    / DT**2
  )
  F = sparse.block_diag(forces, format="csr")
  G = sparse.hstack([A, -F], format="csr")
  base = (np.arange(n - 2)[:, None] * m.nv + np.arange(6)).ravel()
  act = (np.arange(n - 2)[:, None] * m.nv + actuator).ravel()
  rhs = np.asarray(required).ravel()
  normal = np.tile([weight] * 3 + [weight * 0.2] * 3, n - 2)
  base_map = sparse.diags(1 / normal) @ G[base]
  residual = rhs[base] / normal
  if handoff:
    coupling = handoff_rows(phase, stances, owners)
    extra = sparse.hstack(
      (sparse.csr_matrix((coupling.shape[0], A.shape[1])), coupling)
    )
    base_map = sparse.vstack((base_map, extra), format="csr")
    residual = np.r_[residual, np.zeros(coupling.shape[0])]
  torques = np.tile(m.actuator_forcerange[:, 1], n - 2)
  effort = sparse.diags(1 / torques) @ G[act]
  return (
    base_map,
    residual,
    effort,
    rhs[act] / torques,
    np.tile(m.actuator_forcerange[:, 0], n - 2) / torques,
    waist,
    np.asarray(maps),
    owners,
  )


def realized_cost(ik, q, phase, stances, handoff=False, *, return_profile=False):
  """Refit forces to the nonlinear, IK-realized poses before scoring a time law."""
  A, r, E, t, lower, _, _, owners = linearized_balance(
    ik, q, phase, stances, handoff, collect_loads=return_profile
  )
  F = A[:, len(q) * 6 :].tocsc()
  T = E[:, len(q) * 6 :]
  nf, na = F.shape[1], len(t)
  eye = sparse.eye(na)
  H = sparse.block_diag((F.T @ F + 0.000015 * sparse.eye(nf), 10 * eye))
  gradient = np.r_[F.T @ r, np.zeros(na)]
  bounds = sparse.vstack(
    [sparse.eye(nf + na), sparse.hstack((T, -eye)), sparse.hstack((-T, -eye))],
    format="csc",
  )
  solver = osqp.OSQP()
  solver.setup(
    P=sparse.triu(H, format="csc"),
    q=gradient,
    A=bounds,
    l=np.r_[np.zeros(nf + na), np.full(2 * na, -np.inf)],
    u=np.r_[np.full(nf, 2.0), np.full(na, np.inf), 1 - t, t - lower],
    eps_abs=0.0002,
    eps_rel=0.0002,
    max_iter=4000,
    verbose=False,
  )
  solution = solver.solve(raise_error=False)
  if solution.info.status_val not in (1, 2):
    raise RuntimeError("Contact-force fit: " + solution.info.status)
  if return_profile:
    m = ik.model
    weight = -m.body_subtreemass[m.body("robot/pelvis").id] * m.opt.gravity[2]
    segments = np.split(solution.x[:nf], np.cumsum([len(o) for o in owners[:-1]]))
    loads = np.array(
      [
        [force[owner == s].sum() * weight for s in (0, 1)]
        for owner, force in zip(owners, segments, strict=True)
      ]
    )
    torque = (T @ solution.x[:nf] + t).reshape(-1, m.nu) * m.actuator_forcerange[:, 1]
    return loads, torque
  residual = F @ solution.x[:nf] + r
  slack = solution.x[nf:]
  return float((residual @ residual + 10 * slack @ slack) / len(q))


def refine(planner, nominal, phase, stances, begin, end, *, handoff=False):
  """Sequential convex whole-body corrections with exact leg IK after each step."""
  ik = planner.ik
  q = nominal[begin : end + 1].copy()
  feet, rot, _ = geometry(ik, q)
  n = len(q)
  dim = n * 6
  D2 = sparse.kron(
    sparse.diags(
      [np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n)
    ),
    sparse.eye(6),
  )
  history = []
  best = q.copy()
  best_cost = realized_cost(ik, q, phase[begin : end + 1], stances, handoff)
  for _ in range(4):
    A, r, E, t, lower, waist, maps, _ = linearized_balance(
      ik, q, phase[begin : end + 1], stances, handoff
    )
    nf = A.shape[1] - dim
    H = A.T @ A + sparse.block_diag(
      (0.00015 * sparse.eye(dim) + 0.012 * D2.T @ D2, 0.000015 * sparse.eye(nf))
    )
    prev = (
      np.c_[
        q[:, :3] - nominal[begin : end + 1, :3],
        q[:, ik.model.jnt_qposadr[waist]]
        - nominal[begin : end + 1, ik.model.jnt_qposadr[waist]],
      ]
      * 100
    )
    grad = A.T @ r + np.r_[0.00015 * prev.ravel(), np.zeros(nf)]
    bound = np.full((n, 6), 1.8)
    bound[:2] = bound[-2:] = 0
    # Enforce actuator bounds with explicit, strongly penalized nonnegative
    # slack, so a locally infeasible initial clip still produces a refinement.
    na = E.shape[0]
    identity = sparse.eye(na)
    # Near extension a cm of pelvis motion can drive a knee into its stop.
    # Apply joint bounds to the tangent update before nonlinear IK.
    leg_map = sparse.block_diag(maps[:, ik.daddr.ravel(), :])
    leg_pos = q[:, ik.qaddr.ravel()]
    joint_low = (ik.limits[..., 0].ravel() - leg_pos).ravel()
    joint_high = (ik.limits[..., 1].ravel() - leg_pos).ravel()
    constraint = sparse.vstack(
      [
        sparse.eye(dim + nf + na),
        sparse.hstack((E, -identity)),
        sparse.hstack((-E, -identity)),
        sparse.hstack((leg_map, sparse.csr_matrix((leg_map.shape[0], nf + na)))),
      ],
      format="csc",
    )
    high = np.r_[
      bound.ravel(),
      np.full(nf, 2.0),
      np.full(na, np.inf),
      1 - t,
      t - lower,
      np.maximum(0, joint_high),
    ]
    low = np.r_[
      -bound.ravel(),
      np.zeros(nf + na),
      np.full(2 * na, -np.inf),
      np.minimum(0, joint_low),
    ]
    solver = osqp.OSQP()
    solver.setup(
      P=sparse.triu(sparse.block_diag((H, 10 * identity)), format="csc"),
      q=np.r_[grad, np.zeros(na)],
      A=constraint,
      l=low,
      u=high,
      verbose=False,
      eps_abs=0.0002,
      eps_rel=0.0002,
      max_iter=4000,
      polishing=False,
    )
    result = solver.solve(raise_error=False)
    if result.info.status_val not in (1, 2):
      raise RuntimeError("Whole-body optimization: " + result.info.status)
    x = result.x[:dim].reshape(n, 6) * 0.01
    improved = False
    joints = ik.model.jnt_qposadr[waist]
    for scale in (1.0, 0.5, 0.25, 0.125, 0.0625):
      candidate = q.copy()
      for i in range(2, n - 2):
        pose = candidate[i]
        pose[:3] += scale * x[i, :3]
        pose[joints] = np.clip(
          pose[joints] + scale * x[i, 3:], *ik.model.jnt_range[waist].T
        )
        pose[ik.qaddr.ravel()] = np.clip(
          pose[ik.qaddr.ravel()] + scale * maps[i, ik.daddr.ravel()] @ (x[i] * 100),
          ik.limits[..., 0].ravel(),
          ik.limits[..., 1].ravel(),
        )
        for side in (0, 1):
          planner.solve_leg(pose, side, feet[i, side], rot[i, side])
        ik.data.qpos[:] = pose
        mujoco.mj_kinematics(ik.model, ik.data)
        if np.linalg.norm(ik.data.xpos[ik.ankles] - feet[i], axis=1).max() > 0.0006:
          candidate[i] = q[i]
      cost = realized_cost(ik, candidate, phase[begin : end + 1], stances, handoff)
      if cost < best_cost:
        best_cost, best = cost, candidate
        q = best
        improved = True
        break
    history.append(
      dict(
        realized_cost=cost,
        selection_cost=best_cost,
        base_rms=float(
          np.sqrt(np.mean((A @ result.x[: dim + nf] + r)[: 6 * (n - 2)] ** 2))
        ),
        torque_slack=float(np.max(result.x[-na:])),
      )
    )
    if not improved:
      break
  out = nominal.copy()
  original = nominal[begin : end + 1]
  final = limit_pelvis_acceleration(planner, original, best, feet, rot)
  out[begin : end + 1] = final
  history[-1]["selection_cost"] = realized_cost(
    ik, final, phase[begin : end + 1], stances, handoff
  )
  return out, history


def limit_pelvis_acceleration(planner, original, edited, feet, rotations):
  """Retain as much of each IK correction as the horizontal acceleration bound permits."""
  n = len(original)
  second = sparse.diags(
    [np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n)
  )
  # In millimetres, enforce a per-axis budget on the final (not incremental)
  # second difference. An already faster nominal motion remains a feasible fallback.
  base = second @ (1000 * original[:, :2])
  limit = np.maximum(np.abs(base), PELVIS_XY_ACCELERATION_BUDGET * DT**2 * 1000)
  delta = (edited[:, :2] - original[:, :2]) * 1000
  eye = sparse.eye(n, format="csc")
  matrix = sparse.vstack(
    (second @ sparse.diags(delta[:, 0]), second @ sparse.diags(delta[:, 1]), eye),
    format="csc",
  )
  lower = np.r_[(-limit - base).T.ravel(), np.zeros(n)]
  upper = np.r_[(limit - base).T.ravel(), np.ones(n)]
  solver = osqp.OSQP()
  solver.setup(
    P=eye,
    q=-np.ones(n),
    A=matrix,
    l=lower,
    u=upper,
    eps_abs=1e-6,
    eps_rel=1e-7,
    max_iter=20000,
    verbose=False,
  )
  ik = planner.ik
  while True:
    sol = solver.solve(raise_error=False)
    if sol.info.status_val not in (1, 2):
      raise RuntimeError("Pelvis correction projection: " + sol.info.status)
    blend = np.clip(sol.x, 0, upper[-n:])
    result = edited.copy()
    failed = []
    for i in np.flatnonzero(blend < 1 - 1e-7):
      if blend[i] < 1e-7:
        result[i] = original[i]
        continue
      # refine only changes translations and scalar joint coordinates.
      result[i] = original[i] + blend[i] * (edited[i] - original[i])
      for side in (0, 1):
        planner.solve_leg(result[i], side, feet[i, side], rotations[i, side])
      ik.data.qpos[:] = result[i]
      mujoco.mj_kinematics(ik.model, ik.data)
      if np.linalg.norm(ik.data.xpos[ik.ankles] - feet[i], axis=1).max() > 0.0006:
        failed.append(i)
    if not failed:
      return result
    # Pin unreachable frames to nominal and resolve their neighbours together.
    upper[np.asarray(failed) + 2 * (n - 2)] = 0
    solver.update(u=upper)
