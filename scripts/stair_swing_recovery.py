"""Recover a lost touchdown from measured feet and the online height map."""

from collections import deque

import mujoco
import numpy as np
import torch
from gap_footholds import eligible_footprint
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from stair_reference import StairReference, smooth

from supermimic.tasks.contact_edit import ContactEdit, feasible_steps, forward_reach


class RecoveringStairReference(StairReference):
  recovery_from = 0

  def bind(self, sim, command, feet):
    super().bind(sim, command, feet)
    self.occupied = deque(maxlen=16)
    self.occupied_tree = None
    self.upcoming = {}
    self.last_support = [None, None]
    self.recovery = None
    self.recovery_failure = None
    self.recovery_windows = []

  def record(self, step, active):
    super().record(step, active)
    # A recently occupied foot volume supplies an upper bound on static terrain
    # where the torso camera cannot see beneath the robot, including at liftoff.
    ik = self.ik
    ik.data.qpos[:] = self.sim.sim.data.qpos[0].cpu().numpy()
    ik.data.qpos[:3] -= self.origin
    mujoco.mj_kinematics(ik.model, ik.data)
    endpoints = ik.sole_points()[:, :, [0, -1], :]
    radii = ik.model.geom_size[ik.geom, 0]
    centers = endpoints[:, :, 0, None, :] + np.linspace(0, 1, 25)[
      None, None, :, None
    ] * (endpoints[:, :, 1, None, :] - endpoints[:, :, 0, None, :])
    centers[..., 2] += radii[:, :, None]
    self.occupied.append(
      np.column_stack((centers.reshape(-1, 3), np.repeat(radii.ravel(), 25)))
    )
    self.occupied_tree = None

  def cleared_by_robot(self, xy, z):
    if self.occupied_tree is None:
      self.recent_spheres = np.concatenate(self.occupied)
      self.occupied_tree = cKDTree(self.recent_spheres[:, :2])
    # Use only measured collision material. No new ground landing is authorized
    # by this bound. Include equally distant samples from earlier support poses.
    near = self.occupied_tree.query_ball_point(
      xy, self.recent_spheres[:, 3].max() + 1e-8
    )
    clear = np.zeros(len(xy), bool)
    for i, ids in enumerate(near):
      if not ids:
        continue
      spheres = self.recent_spheres[ids]
      dz2 = spheres[:, 3] ** 2 - ((xy[i] - spheres[:, :2]) ** 2).sum(1)
      inside = dz2 >= -1e-10
      if inside.any():
        bound = (spheres[inside, 2] - np.sqrt(np.maximum(dz2[inside], 0))).min()
        clear[i] = z[i] >= bound - 0.001
    return clear

  def landing_options(self, event, prior, support, previous, forward, level):
    land, foot, _, _ = event
    lateral = np.array([-forward[1], forward[0]])
    stride = (
      self.centers[land, foot, :2] - self.centers[previous, 1 - foot, :2]
    ) @ forward
    duration = max(4, land - previous)
    # The reach plane cuts through a coarse 3 cm grid cell. Project the previous
    # target continuously onto that plane, then probe either side of the projection.
    reach = forward_reach(stride, prior.point[2] - support[2])
    excess = max(0.0, (prior.point[:2] - support[:2]) @ forward - reach)
    if level == "tread":
      back, across = np.meshgrid(
        excess + np.arange(0, 0.0451, 0.002), np.arange(-0.09, 0.091, 0.005)
      )
      xy = (
        prior.point[:2]
        - back.ravel()[:, None] * forward
        + across.ravel()[:, None] * lateral
      )
      height = prior.point[2]
    else:
      # Look for a parallel stance or a short step on the observed support level.
      back, across = np.meshgrid(
        np.arange(-0.10, 0.231, 0.025), (0.13, 0.18, 0.23, 0.28)
      )
      xy = (
        support[:2]
        + back.ravel()[:, None] * forward
        + (1 if foot == 0 else -1) * across.ravel()[:, None] * lateral
      )
      height = support[2]
    taps = np.array(np.meshgrid(np.linspace(-1, 1, 5), [-1, 0, 1])).reshape(2, -1).T * (
      self.half[foot] + 0.01
    )
    # The recovery targets a flat sole with this heading.
    footprint = xy[:, None] + taps @ np.stack((forward, lateral))
    z, known = self.sample(footprint)
    heights = np.median(z, axis=1)
    ok = (
      eligible_footprint(self.support_region, footprint)
      & known.all(1)
      & (np.ptp(z, axis=1) < 0.025)
      & (abs(heights - height) < 0.025)
    )
    reference = (
      prior.point[:2]
      if level == "tread"
      else (
        support[:2]
        + (1 if foot == 0 else -1) * 0.18 * lateral
        + np.clip(
          (
            self.pelvis[:2]
            - support[:2]
            + self.velocity[:2] * np.sqrt(max(0.1, self.pelvis[2] - support[2]) / 9.81)
          )
          @ forward,
          -0.1,
          0.23,
        )
        * forward
      )
    )
    options = [
      ContactEdit(
        np.r_[xy[i], heights[i]], float(np.linalg.norm(xy[i] - reference)), duration
      )
      for i in np.flatnonzero(ok)
    ]
    feasible = sorted(
      feasible_steps(support, options, stride, forward, foot, self.dt),
      key=lambda c: c.cost,
    )
    audit = dict(
      map_candidates=len(options),
      candidates=len(feasible),
      support=support.tolist(),
      prior=prior.point.tolist(),
      nominal_stride_m=float(stride),
    )
    if options:
      audit["best_reach_excess_m"] = float(
        min(
          (c.point[:2] - support[:2]) @ forward
          - forward_reach(stride, c.point[2] - support[2])
          for c in options
        )
      )
    return feasible, audit

  def swing_window(self, event, choice, forward, ticks, clearance):
    """Generate a measured-state Hermite swing and check the realized foot after IK."""
    _, foot, _, _ = event
    ik = self.ik
    m, data = ik.model, ik.data
    q = self.sim.sim.data.qpos[0].cpu().numpy().astype(float).copy()
    q[:3] -= self.origin
    data.qpos[:] = q
    mujoco.mj_kinematics(m, data)
    ankle = data.xpos[ik.ankles].copy()
    rotations = data.xmat[ik.ankles].reshape(2, 3, 3).copy()
    sole = ik.sole_points().reshape(2, -1, 3)
    # Local vector from ankle to the center/bottom of the flat collision sole.
    yaw = Rotation.from_euler("z", np.arctan2(forward[1], forward[0])).as_matrix()
    # sole_points subtracts the capsule radius in WORLD z. Undo it before rotation.
    radii = np.repeat(m.geom_size[ik.geom[foot], 0], 5)
    local = (
      sole[foot] + np.column_stack((0 * radii, 0 * radii, radii)) - ankle[foot]
    ) @ rotations[foot]
    flat = local @ yaw.T
    flat[:, 2] -= radii
    offset = np.r_[(flat[:, :2].min(0) + flat[:, :2].max(0)) / 2, flat[:, 2].min()]
    end = choice.point - offset
    end[2] += 0.006
    u = np.linspace(0, 1, ticks + 1)
    a = smooth(u)[:, None]
    vel = self.robot.data.body_link_lin_vel_w[0, self.body_ids[foot]].cpu().numpy()
    travel = ticks * self.dt
    target = (
      ankle[foot] * (1 - a)
      + end * a
      + travel * u[:, None] * (1 - u[:, None]) ** 2 * vel
    )
    # Separate lift and descent; apex is relative to the observed support.
    apex = max(ankle[foot, 2], end[2]) + clearance
    pivot = min(
      0.50, max(0.25, 0.5 - (self.phase - event[2]) / max(1, event[0] - event[2]) * 0.3)
    )
    up = np.clip(u / pivot, 0, 1)
    down = np.clip((u - pivot) / (1 - pivot), 0, 1)
    target[:, 2] = (
      ankle[foot, 2]
      + (apex - ankle[foot, 2]) * smooth(up)
      + vel[2] * travel * pivot * up * (1 - up) ** 2
      + (end[2] - apex) * smooth(down)
    )
    delta_rot = Rotation.from_matrix(yaw @ rotations[foot].T).as_rotvec()
    desired_rot = Rotation.from_rotvec(a * delta_rot).as_matrix() @ rotations[foot]
    # Keep stance on its measured pose. Ease the trunk toward the final support
    # segment and carry the current pelvis velocity into the new reference.
    center = (ankle[1 - foot, :2] + end[:2]) * 0.5 + 0.045 * forward
    end_root = np.r_[center, q[2] + 0.45 * (end[2] - ankle[1 - foot, 2])]
    roots = (
      q[:3] * (1 - a)
      + end_root * a
      + travel * u[:, None] * (1 - u[:, None]) ** 2 * self.velocity
    )
    poses, points, errors = self.solve_legs(
      q, roots, target, desired_rot, foot, ankle, rotations
    )
    sweep = self.sole_sweep(points, radii, forward, foot)
    min_gap, unknown, collision = self.check_map(sweep, foot)
    endpoint_error = float(errors[-1])
    diagnostics = dict(
      min_map_clearance_m=min_gap if np.isfinite(min_gap) else None,
      unknown_fraction=unknown,
      endpoint_error_m=endpoint_error,
      max_ik_error_m=float(max(errors)),
      ticks=ticks,
    )
    nominal_speed = (
      np.linalg.norm(
        np.diff(self.xyz[event[2] : event[0] + 1, foot], axis=0), axis=1
      ).max()
      / self.dt
    )
    peak_speed = np.linalg.norm(np.diff(target, axis=0), axis=1).max() / self.dt
    diagnostics["peak_ankle_speed_m_s"] = float(peak_speed)
    valid = peak_speed <= max(1.0, 1.35 * nominal_speed, np.linalg.norm(vel)) and not (
      collision or unknown > 0 or max(errors) > 0.025 or endpoint_error > 0.008
    )
    return poses, sweep, diagnostics, valid

  def solve_legs(self, q, roots, target, desired_rot, foot, ankle, rotations):
    ik = self.ik
    m, data = ik.model, ik.data
    poses = np.tile(q, (len(roots), 1))
    samples = []
    errors = []
    for i, pose in enumerate(poses):
      if i:
        pose[:] = poses[i - 1]
        pose[:3] = roots[i]
        for _ in range(8):
          data.qpos[:] = pose
          mujoco.mj_kinematics(m, data)
          mujoco.mj_comPos(m, data)
          worst = 0.0
          for s, body in enumerate(ik.ankles):
            goal = target[i] if s == foot else ankle[s]
            ori = desired_rot[i] if s == foot else rotations[s]
            dp = goal - data.xpos[body]
            dr = Rotation.from_matrix(ori @ data.xmat[body].reshape(3, 3).T).as_rotvec()
            residual = np.r_[dp, 0.16 * dr]
            worst = max(worst, np.linalg.norm(residual))
            if np.linalg.norm(residual) < 0.001:
              continue
            mujoco.mj_jacBody(m, data, ik.jpos, ik.jrot, body)
            jac = np.vstack((ik.jpos, 0.16 * ik.jrot))[:, ik.daddr[s]]
            dq = np.linalg.solve(jac.T @ jac + 0.00015 * np.eye(6), jac.T @ residual)
            pose[ik.qaddr[s]] = np.clip(
              pose[ik.qaddr[s]] + dq.clip(-0.22, 0.22), *ik.limits[s].T
            )
          if worst < 0.001:
            break
      data.qpos[:] = pose
      mujoco.mj_kinematics(m, data)
      samples.append(ik.sole_points()[foot].reshape(-1, 3))
      errors.append(np.linalg.norm(target[i] - data.xpos[ik.ankles[foot]]))
    return poses, np.asarray(samples), errors

  def sole_sweep(self, points, radii, forward, foot):
    # Sample each capsule at its lowest point and around its rounded rim.
    offsets = np.array(
      [
        (0, 0),
        (0.7, 0),
        (-0.7, 0),
        (0, 0.7),
        (0, -0.7),
        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1),
      ]
    )
    rim = (radii[:, None, None] * offsets[None]) @ np.stack(
      (forward, [-forward[1], forward[0]])
    )
    xy = points[:, :, None, :2] + rim
    z = points[:, :, None, 2] + radii[:, None] * (
      1 - np.sqrt(np.maximum(0, 1 - (offsets**2).sum(1)))
    )
    return (
      xy,
      z,
      points[0, :, :2].mean(0),
      float(points[0, :, 2].min()),
      bool(self.contact[foot]),
    )

  def sweep_surface(self, xy):
    ground, known = self.sample(xy)
    if (~known).any():
      # For clearance only, use the highest directly observed corner of a
      # partially visible 6 cm cell. Landing still requires full-foot coverage.
      pts = torch.as_tensor(
        xy[~known] + self.origin[:2], device=self.device, dtype=torch.float32
      )
      cell = self.memory.resolution
      corners = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], device=self.device)
      locations = (torch.floor(pts / cell)[:, None] + corners) * cell
      z, seen = self.memory.at_world(locations[None], min_coverage=0.99)
      usable = seen[0].any(1)
      heights = z[0].masked_fill(~seen[0], -torch.inf).amax(1)
      ground[~known] = torch.where(usable, heights - self.origin[2], 0).cpu().numpy()
      known[~known] = usable.cpu().numpy()
    return ground, known

  def check_map(self, sweep, foot, first=0):
    xy, z, start_xy, start_z, planted = sweep
    xy, z = xy[first:], z[first:]
    ground, known = self.sweep_surface(xy)
    gap = z - ground
    near_start = np.linalg.norm(xy - start_xy, axis=-1) < self.half[foot].max() + 0.015
    support = self.last_support[1 - foot]
    low_floor = start_z if support is None else support[2]
    # Allow the initial sole's measured floor compression at takeoff only.
    takeoff = planted & near_start & (abs(ground - low_floor) < 0.025)
    collision = bool(np.any(known & ~takeoff & (gap < -0.001)))
    missing = ~known & ~(near_start & planted)
    if missing.any() and getattr(self, "occupied", None):
      missing[missing] = ~self.cleared_by_robot(xy[missing], z[missing])
    unknown = float(missing.mean())
    return float(np.min(np.where(known, gap, np.inf))), unknown, collision

  def publish(self, poses, phases, log):
    self.last = poses
    self.time_window = phases
    self.use_window = True
    self.set_window(poses)
    # Recovery holds the measured root orientation through the entire splice.
    self.ref.root_ang_vel_w = self.ref.root_lin_vel_w.new_zeros(
      self.ref.root_lin_vel_w.shape
    )
    self.plans[-1].update(log)
    self.plans[-1].pop("hold_at", None)
    self.plans[-1]["committed_first"] = log["recovery_target"]
    self.plans[-1]["events"] = [
      dict(
        land=log["recovery_event"],
        side=self.recovery["event"][1],
        point=log["recovery_target"],
        duration=len(self.recovery["path"]) - 1,
      )
    ]

  def replan(self):
    now = self.clock
    event = next((e for e in self.events if e[0] > now), None)
    prior = self.upcoming.get(event[0]) if event else None
    if self.recovery is None:
      super().replan()
    else:
      self.plans.append(dict(step=self.step, phase=now, events=[]))
    log = self.plans[-1]
    self.upcoming.update(self.edits)
    active = self.recovery
    if self.step < self.recovery_from:
      return
    if active is None:
      if event is None or prior is None or log.get("paired") is not None:
        return
      foot = event[1]
      if prior.point[2] - self.actual_feet[-1][1 - foot, 2] + self.origin[2] < 0.035:
        return
      active = dict(
        event=event, prior=prior, deadline=self.step + max(6, round(event[0] - now))
      )
      self.recovery = active
    event, prior = active["event"], active["prior"]
    land, foot, _, _ = event
    forward = self.rot[land, foot, :2, 0].copy()
    forward /= np.linalg.norm(forward)
    actual = self.actual_feet[-1][foot] - self.origin
    tracking_lost = False
    if "choice" in active:
      goal = active["choice"].point
      if (
        active["level"] == "tread"
        and self.contact_ticks[foot] >= 3
        and abs(actual[2] - goal[2]) < 0.035
        and np.linalg.norm(actual[:2] - goal[:2]) < 0.085
        and self.step >= active["deadline"] - 3
      ):
        self.edits[land] = active["choice"]
        self.recovery = None
        super().replan()
        normal = self.plans.pop()
        log.update(normal, recovery_completed=True)
        return
      expired = self.step >= active["deadline"]
      if active["level"] == "ground" and expired:
        self.settle_on_measured_feet(active, log)
        return
      # Complete an accepted airborne swing unless tracking diverges enough
      # to warrant another splice. A missed elevated touchdown needs a recovery
      # on the support level, even after source phase reaches the contact event.
      ix = min(self.step - active["issued_at"], len(active["path"]) - 1)
      predicted = self.ik.data
      predicted.qpos[:] = active["path"][ix]
      mujoco.mj_kinematics(self.ik.model, predicted)
      tracking_error = np.linalg.norm(
        self.actual[foot] - predicted.xpos[self.ik.ankles[foot]]
      )
      vertical_lag = predicted.xpos[self.ik.ankles[foot], 2] - self.actual[foot, 2]
      # If the airborne robot has already used up half the planned lift margin
      # in vertical tracking error, leave time to brake on the lower support.
      tracking_lost = (
        active["level"] == "tread"
        and active["airborne_splice"]
        and vertical_lag > active["lift"] / 2
      )
      log.update(
        tracking_error_m=float(tracking_error),
        vertical_lag_m=float(vertical_lag),
        tracking_lost=bool(tracking_lost),
      )
      _, unknown, collision = self.check_map(active["sweep"], foot, ix)
      if (
        not expired
        and not tracking_lost
        and not collision
        and not unknown
        and active["airborne_splice"]
        and (tracking_error < 0.085 or active["level"] == "ground")
      ):
        self.use_tail(active, log)
        return
    support = (
      self.actual[1 - foot]
      + self.centers[self.phase, 1 - foot]
      - self.xyz[self.phase, 1 - foot]
    )
    if self.contact[1 - foot]:
      self.last_support[1 - foot] = support.copy()
    elif self.last_support[1 - foot] is not None:
      support = self.last_support[1 - foot]
    previous = max((e[0] for e in self.events if e[0] < land), default=0)
    missed = self.step >= active["deadline"]
    levels = (
      ("ground",)
      if missed or tracking_lost or active.get("level") == "ground"
      else ("tread", "ground")
    )
    log["recovery_attempts"] = []
    for level in levels:
      options, search = self.landing_options(
        event, prior, support, previous, forward, level
      )
      log["recovery_attempts"].append(dict(level=level, **search))
      if not options:
        continue
      # Try distinct footholds when the least edited endpoint passes reach but
      # its swing fails clearance or whole-leg IK.
      tried = []
      for choice in options:
        if any(np.linalg.norm(choice.point[:2] - p) < 0.02 for p in tried):
          continue
        tried.append(choice.point[:2])
        ticks = max(6, active["deadline"] - self.step)
        if level == "ground":
          ticks = max(ticks, round(0.30 / self.dt))
        for lift in (0.065, 0.10):
          poses, sweep, audit, valid = self.swing_window(
            event, choice, forward, ticks, lift
          )
          log["recovery_attempts"][-1].update(
            audit, point=choice.point.tolist(), valid=bool(valid)
          )
          if not valid:
            continue
          active.update(
            choice=choice,
            level=level,
            issued_at=self.step,
            path=poses,
            sweep=sweep,
            lift=lift,
            phase=np.linspace(now, max(now, land), len(poses)),
            deadline=self.step + ticks,
            airborne_splice=not bool(self.contact[foot]),
          )
          self.edits[land] = choice
          self.recovery_windows.append((self.step, foot, poses.copy()))
          self.use_tail(active, log)
          return
        if len(tried) >= 3:
          break
    self.recovery_failure = "no_valid_recovery"
    log["recovery_failure"] = self.recovery_failure

  def adapt(self, obs, representation, times, aux):
    super().adapt(obs, representation, times, aux)
    if self.recovery_failure:
      # Evaluation exits before the actor is called. Keep the failed plan for
      # diagnosis, but exclude the unsent control tick from physical scoring.
      for series in (
        self.trace,
        self.issued,
        self.reference_root,
        self.phases,
        self.loads,
        self.floor_load,
        self.actual_feet,
        self.actual_root,
      ):
        series.pop()

  def settle_on_measured_feet(self, active, log):
    """Recenter above the feet that actually landed after the ground recovery."""
    foot = active["event"][1]
    measured = self.actual_feet[-1] - self.origin
    if (
      not active.get("standing")
      and (self.contact_ticks >= 3).all()
      and (abs(measured[:, 2] - active["choice"].point[2]) < 0.035).all()
    ):
      q = self.sim.sim.data.qpos[0].cpu().numpy().astype(float).copy()
      q[:3] -= self.origin
      ik = self.ik
      ik.data.qpos[:] = q
      mujoco.mj_kinematics(ik.model, ik.data)
      ankles = ik.data.xpos[ik.ankles].copy()
      rots = ik.data.xmat[ik.ankles].reshape(2, 3, 3).copy()
      length = round(0.4 / self.dt)
      u = np.linspace(0, 1, length + 1)[:, None]
      center = q[:3].copy()
      center[:2] = measured[:, :2].mean(0)
      roots = (
        q[:3]
        + smooth(u) * (center - q[:3])
        + length * self.dt * u * (1 - u) ** 2 * self.velocity
      )
      poses, _, errors = self.solve_legs(
        q,
        roots,
        np.tile(ankles[foot], (len(u), 1)),
        np.tile(rots[foot], (len(u), 1, 1)),
        foot,
        ankles,
        rots,
      )
      if max(errors) < 0.005:
        active.update(
          path=poses,
          phase=np.full(len(u), self.clock),
          issued_at=self.step,
          standing=True,
        )
        log["settle_started"] = True
    self.use_tail(active, log)
    log["measured_double_support"] = active.get("standing", False)

  def use_tail(self, active, log):
    ids = np.minimum(
      self.step - active["issued_at"] + np.arange(self.horizon), len(active["path"]) - 1
    )
    self.publish(
      active["path"][ids],
      active["phase"][ids],
      dict(
        recovery_level=active["level"],
        recovery_event=active["event"][0],
        recovery_target=active["choice"].point.tolist(),
        swing_start=active["issued_at"],
      ),
    )
