"""Whole-body pressure-point preview for the frozen tracker's stair references."""

from dataclasses import dataclass

import mujoco
import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from stair_contact_preview import StairContactPreview


@dataclass
class SupportWrench:
  pressure_xy: np.ndarray
  support_xy: np.ndarray
  height: np.ndarray
  normal_accel: np.ndarray
  airborne: np.ndarray
  outside_m: np.ndarray
  stage: np.ndarray


def acceleration_at_frames(values, dt):
  """Three-point acceleration, with the nearest estimate at either endpoint."""
  interior = np.diff(values, n=2, axis=0) / dt**2
  return np.concatenate((interior[:1], interior, interior[-1:]))


def support_wrench(ik, poses, phases, events, goals, dt):
  """Estimate the required CoP on the planned stance plane from whole-body momentum."""
  model, data = ik.model, ik.data
  pelvis = model.body("robot/pelvis").id
  mass = model.body_subtreemass[pelvis]
  momentum_matrix = np.zeros((3, model.nv))
  velocity = np.zeros(model.nv)
  centers, momenta, soles, directions = [], [], [], []
  for i, pose in enumerate(poses):
    before, after = max(0, i - 1), min(len(poses) - 1, i + 1)
    mujoco.mj_differentiatePos(
      model, velocity, (after - before) * dt, poses[before], poses[after]
    )
    data.qpos[:] = pose
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_angmomMat(model, data, momentum_matrix, pelvis)
    centers.append(data.subtree_com[pelvis].copy())
    momenta.append(momentum_matrix @ velocity)
    soles.append(ik.sole_points().reshape(2, -1, 3))
    directions.append(data.xmat[ik.ankles].reshape(2, 3, 3)[:, :2, 0].copy())
  centers, soles = np.stack(centers), np.stack(soles)
  force_per_mass = acceleration_at_frames(centers, dt)
  force_per_mass -= model.opt.gravity
  angular_rate = np.gradient(momenta, dt, axis=0)
  frame = np.arange(len(poses))
  stage = np.searchsorted([e[0] for e in events], phases).clip(max=len(events) - 1)
  stance_side = 1 - np.array([e[1] for e in events])[stage]
  stance = soles[frame, stance_side]
  height = stance[..., 2].min(1)
  swing_height = soles[frame, 1 - stance_side, :, 2].min(1)
  airborne = swing_height > np.maximum(height, np.asarray(goals)[stage, 2]) + 0.015
  # Contact samples include capsule centers within 3 mm of the lowest surface point.
  # Use their enclosing footprint rectangle for a conservative *outside* diagnostic.
  grounded = stance[:, :, 2] <= height[:, None] + 0.003
  forward = np.stack(directions)[frame, stance_side]
  forward /= np.maximum(1e-8, np.linalg.norm(forward, axis=1, keepdims=True))
  axes = np.stack((forward, np.column_stack((-forward[:, 1], forward[:, 0]))), axis=1)
  sole_xy = stance[:, :, :2] @ axes.transpose(0, 2, 1)
  lo = np.min(sole_xy, axis=1, where=grounded[:, :, None], initial=np.inf)
  hi = np.max(sole_xy, axis=1, where=grounded[:, :, None], initial=-np.inf)
  radius = model.geom_size[ik.geom, 0].max(1)[stance_side, None]
  normal = force_per_mass[:, 2]
  # Frames with insufficient normal force are counted separately. Clamping only
  # keeps the linearized horizontal correction finite at those frames.
  vertical = np.maximum(2.0, normal)[:, None]
  lever = centers[:, 2] - height
  pressure = centers[:, :2] - lever[:, None] * force_per_mass[:, :2] / vertical
  pressure += np.column_stack((-angular_rate[:, 1], angular_rate[:, 0])) / (
    mass * vertical
  )
  xy = np.einsum("tij,tj->ti", axes, pressure)
  outside = np.linalg.norm(
    np.maximum(0.0, np.maximum(lo - radius - xy, xy - hi - radius)), axis=1
  )
  return SupportWrench(
    pressure,
    np.einsum("ti,tij->tj", (lo + hi) / 2, axes),
    lever,
    normal,
    airborne,
    outside,
    stage,
  )


def wrench_report(wrench):
  result = []
  for stage in np.unique(wrench.stage):
    phase = wrench.airborne & (wrench.stage == stage)
    valid = phase & (wrench.normal_accel > 2.0)
    error = wrench.outside_m[valid]
    result.append(
      dict(
        flight_frames=int(phase.sum()),
        low_normal_force_frames=int((phase & ~valid).sum()),
        outside_20mm_frames=int((error > 0.02).sum()),
        p95_outside_m=float(np.percentile(error, 95)) if error.size else None,
        max_outside_m=float(error.max()) if error.size else None,
      )
    )
  return result


def generalized_velocities(model, poses, dt):
  velocity = np.zeros((len(poses) - 1, model.nv))
  for i in range(len(velocity)):
    mujoco.mj_differentiatePos(model, velocity[i], dt, poses[i], poses[i + 1])
  return velocity


def swing_targets(ik, poses, phase, events, clearance=0.20):
  model, data = ik.model, ik.data
  ankles = []
  orientations = []
  for pose in poses:
    data.qpos[:] = pose
    mujoco.mj_kinematics(model, data)
    ankles.append(data.xpos[ik.ankles].copy())
    orientations.append(data.xmat[ik.ankles].reshape(2, 3, 3).copy())
  ankles = np.stack(ankles)
  orientations = np.stack(orientations)
  start = 0
  for event in events:
    end = int(np.argmin(abs(phase - event[0])))
    foot = event[1]
    if end > start + 1 and (len(events) < 3 or start > 0):
      z = ankles[start : end + 1, foot, 2]
      excess = 0.025 * np.logaddexp(0.0, (z - max(z[0], z[-1]) - clearance) / 0.025)
      z -= excess - np.linspace(excess[0], excess[-1], len(excess))
    start = end
  return ankles, orientations


def fit_centroidal_window(ik, nominal, phase, events, goals, dt):
  """Refine the pelvis and leg trajectories with one coupled solve across all contact phases."""
  import osqp

  iterations = 5
  clearance = 0.20
  model, data = ik.model, ik.data
  hold = max(1, round(0.28 / dt))
  poses = np.vstack((nominal, np.repeat(nominal[-1:], hold, axis=0)))
  phase = np.r_[phase, np.repeat(phase[-1], hold)]
  frames = len(poses)
  dofs = np.r_[np.arange(6), ik.daddr.ravel()]
  width = len(dofs)
  pelvis = model.body("robot/pelvis").id
  mass = model.body_subtreemass[pelvis]
  identity_dof = sparse.eye(width)
  dd = sparse.csr_matrix(acceleration_at_frames(np.eye(frames), dt))
  d1 = sparse.csr_matrix(np.gradient(np.eye(frames), dt, axis=0))
  velocity_map = sparse.kron(d1, identity_dof, format="csr")
  derivative = sparse.kron(
    sparse.csr_matrix(np.diff(np.eye(frames), axis=0) / dt), identity_dof, format="csr"
  )
  accel = sparse.kron(dd, identity_dof, format="csr")
  bounds_matrix = sparse.eye(frames * width, format="csc")
  com_jacobian = np.zeros((3, model.nv))
  momentum_jacobian = com_jacobian.copy()
  ankles, orientations = swing_targets(ik, poses, phase, events, clearance)
  nominal = poses.copy()
  # Mocap arms do not move the feet. Smooth their segment junctions.
  upper = np.setdiff1d(np.arange(7, model.nq), ik.qaddr.ravel())
  poses[:, upper] = gaussian_filter1d(poses[:, upper], 2.0, axis=0, mode="nearest")
  poses[0] = nominal[0]
  foot_weights = np.tile([145.0] * 3 + [26.0] * 3, 2)
  smooth_weights = np.r_[[0.006] * 3, [0.006] * 3, [0.0018] * 12]
  smooth_rows = sparse.diags(np.tile(smooth_weights, frames))
  joint_lo = ik.limits[..., 0].ravel()
  joint_hi = ik.limits[..., 1].ravel()
  for _ in range(iterations):
    foot_jacobians = []
    com_jacobians = []
    momentum_jacobians = []
    foot_errors = []
    body_com = []
    w = support_wrench(ik, poses, phase, events, goals, dt)
    for frame, pose in enumerate(poses):
      data.qpos[:] = pose
      mujoco.mj_kinematics(model, data)
      mujoco.mj_comPos(model, data)
      mujoco.mj_jacSubtreeCom(model, data, com_jacobian, pelvis)
      mujoco.mj_angmomMat(model, data, momentum_jacobian, pelvis)
      com_jacobians.append(com_jacobian[:, dofs].copy())
      momentum_jacobians.append(momentum_jacobian[:, dofs].copy() / mass)
      body_com.append(data.subtree_com[pelvis].copy())
      block = []
      for bid in ik.ankles:
        mujoco.mj_jacBody(model, data, ik.jpos, ik.jrot, bid)
        block.extend([ik.jpos[:, dofs].copy(), ik.jrot[:, dofs].copy()])
      foot_jacobians.append(np.vstack(block) * foot_weights[:, None])
      rotation_error = Rotation.from_matrix(
        orientations[frame] @ data.xmat[ik.ankles].reshape(2, 3, 3).transpose(0, 2, 1)
      ).as_rotvec()
      foot_errors.append(
        np.column_stack((ankles[frame] - data.xpos[ik.ankles], rotation_error)).ravel()
        * foot_weights
      )
    com_jacobians = np.stack(com_jacobians)
    momentum_jacobians = np.stack(momentum_jacobians)
    body_com = np.stack(body_com)
    com_maps = [
      sparse.block_diag(com_jacobians[:, axis : axis + 1, :], format="csr")
      for axis in range(3)
    ]
    momentum_maps = [
      sparse.block_diag(momentum_jacobians[:, axis : axis + 1, :], format="csr")
      for axis in range(2)
    ]
    normal = w.normal_accel
    force_per_mass = acceleration_at_frames(body_com, dt) - model.opt.gravity
    target = w.support_xy.copy()
    target[-hold - 1 :] = ankles[-1, :, :2].mean(0)
    # Use signed moment balance without dividing by a vanishing normal force.
    pressure_res = (target - w.pressure_xy) * np.maximum(2.0, normal[:, None]) / 9.81
    pressure_res += (body_com[:, :2] - target) * (
      (np.maximum(2.0, normal) - normal) / 9.81
    )[:, None]
    matrix = [sparse.block_diag(foot_jacobians, format="csr")]
    rhs = [np.array(foot_errors).ravel()]
    for axis, sign in [(0, -1), (1, 1)]:
      row = (
        sparse.diags(normal) @ com_maps[axis]
        + sparse.diags(body_com[:, axis] - target[:, axis]) @ dd @ com_maps[2]
        - sparse.diags(w.height) @ dd @ com_maps[axis]
        - sparse.diags(force_per_mass[:, axis]) @ com_maps[2]
        + sign * d1 @ momentum_maps[1 - axis] @ velocity_map
      ) / 9.81
      matrix.append(row * 3)
      rhs.append(3 * pressure_res[:, axis])
    # The solid floor supports body weight plus modest vertical acceleration.
    matrix.extend([0.045 * dd @ com_maps[2], smooth_rows @ accel, 0.012 * derivative])
    joint_velocity = generalized_velocities(model, poses, dt)[:, dofs]
    acceleration = np.diff(joint_velocity, axis=0) / dt
    rhs.extend(
      [
        -0.045 * (normal - 9.81),
        -(
          np.vstack((acceleration[:1], acceleration, acceleration[-1:]))
          * smooth_weights
        ).ravel(),
        -0.012 * joint_velocity.ravel(),
      ]
    )
    matrix.append(
      sparse.diags(np.tile(np.r_[[0.55] * 3, [0.45] * 3, [0.15] * 12], frames))
    )
    prior = np.empty((frames, model.nv))
    for i in range(frames):
      mujoco.mj_differentiatePos(model, prior[i], 1.0, poses[i], nominal[i])
    rhs.append(matrix[-1] @ prior[:, dofs].ravel())
    system = sparse.vstack(matrix, format="csr")[:, width:]
    target_vector = np.concatenate(rhs)
    hessian = (system.T @ system).tocsc()
    gradient = -system.T @ target_vector
    lower = np.tile(np.r_[[-0.07] * 3, [-0.10] * 3, [-0.25] * 12], (frames - 1, 1))
    upperbound = -lower
    joint_positions = poses[1:, ik.qaddr].reshape(frames - 1, 12)
    lower[:, 6:] = np.maximum(lower[:, 6:], joint_lo - joint_positions)
    upperbound[:, 6:] = np.minimum(upperbound[:, 6:], joint_hi - joint_positions)
    solver = osqp.OSQP()
    solver.setup(
      P=sparse.triu(hessian, format="csc"),
      q=gradient,
      A=bounds_matrix[width:, width:],
      l=lower.ravel(),
      u=upperbound.ravel(),
      verbose=False,
      eps_abs=1e-5,
      eps_rel=2e-4,
      max_iter=1200,
    )
    solution = solver.solve(raise_error=False)
    if solution.info.status_val not in (1, 2, 7) or not np.isfinite(solution.x).all():
      # Preserve the original geometric plan if refinement cannot be solved.
      return nominal[: len(nominal) - hold], phase[: len(phase) - hold]
    delta = np.clip(solution.x.reshape(frames - 1, width), lower, upperbound)
    # Each outer iteration relinearizes the pose and momentum maps. A bounded
    # unfinished inner solve is usable only if it decreases this linearized cost.
    if np.linalg.norm(system @ delta.ravel() - target_vector) >= np.linalg.norm(
      target_vector
    ):
      break
    velocity = np.zeros(model.nv)
    for i, update in enumerate(delta, 1):
      velocity[dofs] = update
      mujoco.mj_integratePos(model, poses[i], velocity, 0.85)
  return poses, phase


class CentroidalStairPreview(StairContactPreview):
  """Apply whole-body contact and balance constraints to the learned reference."""

  def make_sequence(self, events, goals, forward, lift=0):
    poses, phases = super().make_sequence(events, goals, forward, lift)
    return fit_centroidal_window(self.ik, poses, phases, events, goals, self.dt)
