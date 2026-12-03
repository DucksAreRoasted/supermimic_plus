"""Build a continuous stair reference from observed support patches and mocap timing."""

import mujoco
import numpy as np
import torch
from gap_footholds import eligible_footprint
from scipy.spatial.transform import Rotation, Slerp
from stair_reference import StairReference, smooth


class StairContactPreview(StairReference):
  """Preview alternating contacts, the transfer over each stance, and a terminal stance."""

  policy = None
  intervention = None

  def bind(self, sim, command, feet):
    super().bind(sim, command, feet)
    self.sequence = None
    self.lookahead = 2
    self.residual = np.zeros(4)
    self.generated = []
    self.measured_poses = []
    self.set_leg_geometry()

  def set_leg_geometry(self):
    ik = self.ik
    ik.data.qpos[:] = ik.model.qpos0
    mujoco.mj_kinematics(ik.model, ik.data)

    def anchors(joint):
      ids = [
        ik.model.joint(f"robot/{side}_{joint}_joint").id for side in ("left", "right")
      ]
      return ik.data.xanchor[ids].copy()

    self.hips = anchors("hip_roll") - ik.model.qpos0[:3]
    self.leg_span = (
      np.linalg.norm(anchors("hip_roll") - anchors("knee"), axis=1)
      + np.linalg.norm(anchors("ankle_roll") - anchors("knee"), axis=1)
      - 0.012
    )

  def record(self, step, active):
    super().record(step, active)
    pose = self.sim.sim.data.qpos[0].cpu().numpy().copy()
    pose[:3] -= self.origin
    self.measured_poses.append(pose)

  def foothold(self, nominal, foot, forward, min_z, max_z):
    lateral = np.array([-forward[1], forward[0]])
    ds, ls = np.meshgrid(np.arange(-0.16, 0.201, 0.015), np.arange(-0.06, 0.061, 0.02))
    offsets = ds.ravel()[:, None] * forward + ls.ravel()[:, None] * lateral
    centers = nominal[:2] + offsets
    half = self.half[foot] + 0.015
    taps = np.array(np.meshgrid(np.linspace(-1, 1, 7), [-1, 0, 1])).reshape(2, -1).T
    xy = centers[:, None] + (taps * half) @ np.stack([forward, lateral])
    z, known = self.sample(xy)
    height = np.median(z, axis=1)
    valid = (
      eligible_footprint(self.support_region, xy)
      & known.all(1)
      & (np.ptp(z, axis=1) < 0.018)
      & (height >= min_z)
      & (height <= max_z)
    )
    if not valid.any():
      return None
    i = np.argmin(np.where(valid, ds.ravel() ** 2 + 2 * ls.ravel() ** 2, np.inf))
    return np.r_[centers[i], height[i]]

  def contacts_ahead(self):
    future = [e for e in self.events if e[0] > self.clock][:3]
    if len(future) < 3:
      return
    first, second, last = future
    if first[1] == second[1] or first[1] != last[1]:
      return
    forward = self.raw[second[0], :2] - self.raw[first[0], :2]
    length = np.linalg.norm(forward)
    if length < 0.05:
      return
    forward = forward / length
    floor = self.actual_feet[-1][1 - first[1], 2] - self.origin[2]
    p = self.foothold(
      self.centers[first[0], first[1]], first[1], forward, floor + 0.045, floor + 0.20
    )
    if p is None:
      return
    lateral = np.array([-forward[1], forward[0]])
    support = self.actual_feet[-1][1 - first[1], :2] - self.origin[:2]
    center = self.centers[first[0], first[1]].copy()
    center[:2] += lateral * (
      (support - center[:2]) @ lateral + (1 if first[1] == 0 else -1) * 0.23
    )
    p = self.foothold(center, first[1], forward, p[2] - 0.012, p[2] + 0.012)
    if p is None:
      return
    nominal = self.centers[second[0], second[1]].copy()
    nominal[:2] += 0.13 * forward
    s = self.foothold(nominal, second[1], forward, p[2] + 0.045, p[2] + 0.20)
    if s is None:
      return
    # Bring the trailing foot alongside the new support with the clip's stance width.
    lateral = np.array([-forward[1], forward[0]])
    width = np.clip(
      abs(
        (self.centers[first[0], first[1], :2] - self.centers[second[0], second[1], :2])
        @ lateral
      ),
      0.15,
      0.24,
    )
    alongside = s.copy()
    alongside[:2] += 0.28 * forward + (1 if last[1] == 0 else -1) * width * lateral
    t = self.foothold(alongside, last[1], forward, s[2] - 0.016, s[2] + 0.016)
    if t is None:
      return
    return future, [p, s, t], forward

  def duration_factor(self, stage):
    return (1.0, 1.30, 1.10)[stage] * (1 + 0.16 * self.residual[0])

  def choose_residual(self, events, goals, forward):
    lateral = np.array([-forward[1], forward[0]])
    # Mirror the observation around the approach axis when the other foot leads.
    lateral *= 1 if events[0][1] == 0 else -1
    axes = np.stack((forward, lateral))
    feet = self.actual_feet[-1] - self.origin
    swing = events[0][1]
    ordered = feet[[swing, 1 - swing]]
    targets = np.asarray(goals)
    loads = (np.asarray(self.loads[-1]).sum(0) + self.floor_load[-1])[
      [swing, 1 - swing]
    ]
    feature = np.r_[
      ((ordered[:, :2] - self.pelvis[:2]) @ axes.T).ravel(),
      ordered[:, 2] - self.pelvis[2],
      self.velocity[:2] @ axes.T,
      self.velocity[2],
      np.clip(loads / 350, 0, 2),
      ((targets[:, :2] - self.pelvis[:2]) @ axes.T).ravel(),
      targets[:, 2] - ordered[1, 2],
      np.diff([self.clock, *[e[0] for e in events]]) * self.dt,
      self.pelvis[2] - ordered[1, 2],
    ].astype(np.float32)
    if self.intervention is not None:
      self.residual = np.asarray(self.intervention, dtype=float)
    elif self.policy is not None:
      with torch.inference_mode():
        self.residual = self.policy(torch.from_numpy(feature)).numpy()
    return feature

  def balance_path(self, ankles, offset, events, goals, phases, q, forward):
    # Backward DCM preview with a finite double-support transfer at each touchdown.
    feet = ankles + offset
    zmp = []
    lengths = []
    for i, (e, goal) in enumerate(zip(events, goals, strict=True)):
      stage = i + self.leg_index
      factor = self.duration_factor(stage)
      ticks = max(round((e[0] - phases) * factor), 20)
      foot = e[1]
      stance = feet[1 - foot, :2].copy()
      center = (stance + goal[:2]) / 2
      zmp.extend(
        stance
        + smooth(np.clip((np.arange(ticks) / ticks - 0.78) / 0.22, 0, 1))[:, None]
        * (center - stance)
        + 0.02 * forward
      )
      lengths.append(ticks)
      feet[foot] = goal
      phases = e[0]
    final = feet[:, :2].mean(0)
    decay = np.exp(-self.dt * np.sqrt(9.81 / max(0.4, q[2] - min(feet[:, 2]))))
    xi = np.empty((len(zmp) + 1, 2))
    xi[-1] = final
    for k in reversed(range(len(zmp))):
      xi[k] = decay * xi[k + 1] + (1 - decay) * zmp[k]
    com = np.empty_like(xi)
    com[0] = q[:2]
    measured = self.velocity[:2]
    error = measured - (xi[0] - com[0]) * (-np.log(decay) / self.dt)
    for k in range(len(zmp)):
      com[k + 1] = decay * com[k] + (1 - decay) * xi[k]
    time = self.dt * np.arange(1, len(com))
    com[1:] += (time * np.exp(-time / 0.14))[:, None] * error
    return np.split(com[1:], np.cumsum(lengths)[:-1])

  def make_sequence(self, events, goals, forward, lift=0.0):
    ik = self.ik
    q = self.sim.sim.data.qpos[0].cpu().numpy().astype(float).copy()
    q[:3] -= self.origin
    q[2] += lift
    ik.data.qpos[:] = q
    mujoco.mj_kinematics(ik.model, ik.data)
    ankles = ik.data.xpos[ik.ankles].copy()
    rotations = ik.data.xmat[ik.ankles].reshape(2, 3, 3).copy()
    yaw = Rotation.from_euler("z", np.arctan2(forward[1], forward[0])).as_matrix()
    radii = np.repeat(ik.model.geom_size[ik.geom, 0], 5, axis=1)
    points = ik.sole_points().reshape(2, -1, 3)
    points[:, :, 2] += radii
    flat = ((points - ankles[:, None]) @ rotations) @ yaw.T
    flat[:, :, 2] -= radii
    offset = np.column_stack(
      ((flat[:, :, :2].max(1) + flat[:, :, :2].min(1)) / 2, flat[:, :, 2].min(1))
    )
    phases = [self.clock]
    poses = [q.copy()]
    pelvis = q[:3].copy()
    if self.leg_index == 0:
      self.hip_height = q[2] - min(ankles[:, 2] + offset[:, 2])
    nominal_height = self.hip_height
    balance = self.balance_path(ankles, offset, events, goals, self.clock, q, forward)
    for i, (event, goal) in enumerate(zip(events, goals, strict=True)):
      stage = i + self.leg_index
      land, foot, _, _ = event
      support = 1 - foot
      ticks = max(round((land - phases[-1]) * self.duration_factor(stage)), 20)
      u = np.arange(1, ticks + 1) / ticks
      move = smooth(
        u
        if stage == 0
        else u / ((0.80 if stage == 1 else 0.85) - 0.12 * self.residual[2])
      )
      start = ankles[foot].copy()
      end = goal - offset[foot]
      end[2] += 0.003
      target = start + move[:, None] * (end - start)
      # Lift the toe and heel before sweeping them over the front and rear edges.
      apex = max(start[2], end[2]) + (
        (0.28, 0.36, 0.26)[stage] + 0.055 * self.residual[1]
      )
      hold = (0.72, 0.78, 0.84)[stage]
      target[:, 2] = (
        start[2]
        + (apex - start[2]) * smooth(u / 0.27)
        + (end[2] - apex) * smooth((u - hold) / (1 - hold))
      )
      if i == 0:
        velocity = (
          self.robot.data.body_link_lin_vel_w[0, self.body_ids[foot]].cpu().numpy()
        )
        target[:, :2] += ticks * self.dt * (u * (1 - u) ** 2)[:, None] * velocity[:2]
      orientation = Slerp([0, 1], Rotation.from_matrix([rotations[foot], yaw]))(
        smooth(u / 0.72)
      ).as_matrix()
      if stage > 0:
        pitch = (
          -(0.38 if stage == 1 else 0.15)
          * smooth(u / 0.35)
          * (1 - smooth((u - 0.74) / 0.26))
        )
        orientation = orientation @ Rotation.from_euler("y", pitch[:, None]).as_matrix()
      end_root = pelvis.copy()
      end_root[:2] = (end[:2] + ankles[support, :2]) * 0.5
      end_root[:2] += (-0.035, -0.045, 0)[stage] * forward
      end_root[2] = (
        nominal_height - 0.045 + (goal[2] + ankles[support, 2] + offset[support, 2]) / 2
      )
      root = pelvis + smooth(u)[:, None] * (end_root - pelvis)
      if i == 0:
        root += ticks * self.dt * (u * (1 - u) ** 2)[:, None] * self.velocity
      if i > 0:
        root[:, :2] += (ticks * self.dt * 0.75 * (u * (1 - u) ** 2))[:, None] * forward
      if stage < 2:
        root[:, :2] -= (ticks * self.dt * 0.75 * (u * u * (1 - u)))[:, None] * forward
      root[:, 2] += 0.025 * np.sin(np.pi * u) ** 2
      lateral = np.array([-forward[1], forward[0]])
      shift = np.clip((ankles[support, :2] - pelvis[:2]) @ lateral, -0.045, 0.045)
      if stage == 2:
        shift = np.clip((ankles[support, :2] - pelvis[:2]) @ lateral, -0.065, 0.065)
        root[:, :2] -= 0.05 * np.sin(np.pi * u)[:, None] ** 2 * forward
      root[:, :2] += np.sin(np.pi * u)[:, None] ** 2 * shift * lateral
      if stage >= 1:
        diff = balance[i] - root[:, :2]
        root[:, :2] += (diff @ forward)[:, None] * 0.75 * forward + (diff @ lateral)[
          :, None
        ] * 1.0 * lateral
      # The residual moves the pelvis toward the next support before touchdown.
      root[:, :2] += (
        (0.075 * self.residual[3] * smooth((u - 0.4) / 0.55))[:, None]
        * (1 if foot == 0 else -1)
        * lateral
      )
      end_root[:2] = root[-1, :2]
      phase = np.linspace(phases[-1], land, ticks + 1)[1:]
      for j, frame in enumerate(phase):
        guess = self.raw[int(round(frame))].copy()
        guess[:3] = root[j]
        guess[ik.qaddr] = poses[-1][ik.qaddr]
        if i == 0:
          guess[3:] = q[3:]
          guess[ik.qaddr] = poses[-1][ik.qaddr]
        if i > 0:
          guess[3:7] = Slerp(
            [0, 1],
            Rotation.from_quat([poses[-j - 1][3:7], guess[3:7]], scalar_first=True),
          )([smooth(u[j] / 0.5)]).as_quat(scalar_first=True)[0]
        goals_xyz = ankles.copy()
        goals_xyz[foot] = target[j]
        hip = Rotation.from_quat(guess[3:7], scalar_first=True).apply(self.hips)
        reach_xy = np.linalg.norm(guess[:2] + hip[:, :2] - goals_xyz[:, :2], axis=1)
        max_root = (
          goals_xyz[:, 2]
          + np.sqrt(np.maximum(0, self.leg_span**2 - reach_xy**2))
          - hip[:, 2]
        )
        guess[2] = min(guess[2], max_root.min())
        for side in (0, 1):
          pos = target[j] if side == foot else ankles[side]
          rot = orientation[j] if side == foot else rotations[side]
          self.solve_leg(guess, side, pos, rot)
        poses.append(guess)
        phases.append(frame)
      ankles[foot] = end
      rotations[foot] = yaw
      pelvis = end_root
    return np.stack(poses), np.array(phases)

  def solve_leg(self, q, side, pos, rot):
    # A warm start near a straight knee can put the iteration on the reverse-knee
    # branch. Retry from a flexed leg before accepting the Cartesian fit.
    ik = self.ik
    ix = ik.qaddr[side]
    warm = q[ix].copy()
    error = self.fit_leg(q, side, pos, rot)
    if error > 0.003:
      initial = q[ix].copy()
      q[ix] = warm
      q[ix[[0, 3, 4]]] = [-0.55, 1.1, -0.55]
      if self.fit_leg(q, side, pos, rot) > error:
        q[ix] = initial

  def fit_leg(self, q, side, pos, rot):
    ik = self.ik
    body = ik.ankles[side]
    for _ in range(12):
      ik.data.qpos[:] = q
      mujoco.mj_kinematics(ik.model, ik.data)
      mujoco.mj_comPos(ik.model, ik.data)
      dp = pos - ik.data.xpos[body]
      dr = Rotation.from_matrix(rot @ ik.data.xmat[body].reshape(3, 3).T).as_rotvec()
      residual = np.r_[dp, 0.13 * dr]
      if np.linalg.norm(residual) < 0.0004:
        break
      mujoco.mj_jacBody(ik.model, ik.data, ik.jpos, ik.jrot, body)
      jac = np.vstack((ik.jpos, 0.13 * ik.jrot))[:, ik.daddr[side]]
      step = np.linalg.solve(jac.T @ jac + 0.00004 * np.eye(6), jac.T @ residual)
      ix = ik.qaddr[side]
      q[ix] = np.clip(
        q[ix] + step * min(1.0, 0.20 / max(1e-8, np.abs(step).max())),
        *ik.limits[side].T,
      )

    ik.data.qpos[:] = q
    mujoco.mj_kinematics(ik.model, ik.data)
    return np.linalg.norm(pos - ik.data.xpos[body])

  def splice_lift(self, foot, height):
    ik = self.ik
    ik.data.qpos[:] = self.sim.sim.data.qpos[0].cpu().numpy()
    ik.data.qpos[:3] -= self.origin
    mujoco.mj_kinematics(ik.model, ik.data)
    sole = ik.sole_points()[foot].reshape(-1, 3)
    z, known = self.sample(sole[:, :2])
    bottom = sole[:, 2].min()
    if (
      not known.all() or np.max(abs(z - height)) > 0.018 or abs(height - bottom) > 0.012
    ):
      return None
    # Remove contact compression before turning the live sole into a fixed IK anchor.
    return max(0.0, height + 0.002 - bottom)

  def splice_clearance(self, poses):
    ik = self.ik
    soles = []
    for q in poses:
      ik.data.qpos[:] = q
      mujoco.mj_kinematics(ik.model, ik.data)
      soles.append(ik.sole_points().reshape(-1, 3))
    soles = np.stack(soles)
    height, known = self.sample(soles[..., :2])
    if not known.any():
      return None
    return float(np.min(soles[..., 2] - height, where=known, initial=np.inf))

  def accept_splice(self, poses, phases, log):
    clearance = self.splice_clearance(poses)
    log["splice_clearance_m"] = clearance
    return clearance is not None and clearance >= -0.001

  def replan(self):
    log = dict(step=self.step, phase=float(self.clock), events=[])
    if self.sequence is None:
      result = self.contacts_ahead()
      if result is None:
        return super().replan()
      events, goals, forward = result
      features = self.choose_residual(events, goals, forward)
      log.update(features=features.tolist(), residual=self.residual.tolist())
      self.leg_index = 0
      self.stair_events, self.stair_goals, self.forward = events, goals, forward
      self.sequence, self.sequence_phases = self.make_sequence(events, goals, forward)
      self.generated.append(
        (self.step, self.leg_index, self.sequence.copy(), self.sequence_phases.copy())
      )
      self.started = self.step
      log["events"] = [
        dict(land=e[0], side=e[1], point=g.tolist())
        for e, g in zip(events, goals, strict=True)
      ]
    if self.leg_index < 2 and self.step > self.started:
      event = self.stair_events[self.leg_index]
      foot = event[1]
      goal = self.stair_goals[self.leg_index]
      actual = self.actual_feet[-1][foot] - self.origin
      if (
        self.clock >= event[0] - 3
        and self.contact_ticks[foot] >= 2
        and abs(actual[2] - goal[2]) < 0.027
        and np.linalg.norm(actual[:2] - goal[:2]) < 0.16
      ):
        lift = self.splice_lift(foot, goal[2])
        self.leg_index += 1
        # The previous plan may already be holding its final pose while the
        # robot catches up. Reusing an elapsed event would move the foot over
        # 20 ticks with the mocap clock frozen or running backwards.
        if self.stair_events[self.leg_index][0] <= self.clock:
          lift = None
          log["expired_touchdown_phase"] = True
        if lift is not None:
          candidate, phases = self.make_sequence(
            self.stair_events[self.leg_index :],
            self.stair_goals[self.leg_index :],
            self.forward,
            lift,
          )
          if self.accept_splice(candidate, phases, log):
            self.sequence, self.sequence_phases = candidate, phases
            self.started = self.step
            self.generated.append(
              (self.step, self.leg_index, candidate.copy(), phases.copy())
            )
            log["measured_touchdown"] = foot
        log["splice_accepted"] = "measured_touchdown" in log
    # Keep both final anchors fixed through the hold. Re-anchoring them every
    # camera update would feed actual foot slip back into the reference.
    ids = np.minimum(
      self.step - self.started + np.arange(self.horizon), len(self.sequence) - 1
    )
    self.last = self.sequence[ids]
    self.time_window = self.sequence_phases[ids]
    self.set_window(self.last)
    r = Rotation.from_quat(self.last[:, 3:7], scalar_first=True)
    omega = (r[1:] * r[:-1].inv()).as_rotvec() / self.dt
    self.ref.root_ang_vel_w = torch.as_tensor(
      np.vstack([omega, omega[-1]]), device=self.device, dtype=torch.float32
    )
    self.plans.append(log)
