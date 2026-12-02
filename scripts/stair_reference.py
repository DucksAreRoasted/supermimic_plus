"""Edit alternating touchdown events using the measured terrain and a short lookahead."""

import mujoco
import numpy as np
import torch
from eval_g1_rolling_reference import PhaseLockedReference
from gap_footholds import eligible_footprint, gap_pair, sole_corners
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from train_g1_online_terrain_ppo import contact_config

from supermimic.tasks.contact_edit import ContactEdit, select_edits


class StairTrial(PhaseLockedReference):
  support_region = None

  def configure(self, cfg):
    super().configure(cfg)
    extra = contact_config("stair_top_contact", "stair_top")
    for sensor in (*cfg.scene.sensors[-2:], extra):
      sensor.fields = ("found", "force")
    cfg.scene.sensors = (*cfg.scene.sensors, extra)

  def bind(self, sim, command, feet):
    super().bind(sim, command, feet)
    course = sim.cfg.scene.spec_fn if hasattr(sim, "cfg") else None
    self.support_region = getattr(course, "support_region", None)
    self.contacts.append(sim.scene["stair_top_contact"])
    self.loads = []
    self.floor_load = []
    self.actual_feet = []
    self.actual_root = []
    self.reference_root = []
    self.issued = []
    self.phases = []

  def record(self, step, active):
    super().record(step, active)
    self.floor_load.append(
      (-self.contacts[1].data.force[0, self.order, 2]).clamp_min(0).cpu().tolist()
    )
    self.loads.append(
      [
        (-sensor.data.force[0, self.order, 2]).clamp_min(0).cpu().tolist()
        for sensor in (self.contacts[0], self.contacts[-1])
      ]
    )
    self.actual_feet.append(
      self.robot.data.site_pos_w[0, self.sole_ids].cpu().numpy().copy()
    )
    self.actual_root.append(self.pelvis.copy())

  def adapt(self, obs, representation, times, aux):
    super().adapt(obs, representation, times, aux)
    pose = (
      self.last[self.step % self.period] if self.use_window else self.raw[self.step]
    )
    self.reference_root.append(pose[:3].copy())
    self.issued.append(pose.copy())
    self.phases.append(getattr(self, "clock", self.trace[-1]["phase"]))


def smooth(u):
  u = np.clip(u, 0.0, 1.0)
  return u * u * (3 - 2 * u)


class StairReference(StairTrial):
  filter_self_depth = True

  def bind(self, sim, command, feet):
    super().bind(sim, command, feet)
    self.memory.max_age = round(2 / sim.step_dt)
    self.memory.reset(torch.ones(1, device=self.device, dtype=torch.bool))
    self.centers = np.empty_like(self.xyz)
    bounds = []
    for i, pose in enumerate(self.raw):
      self.ik.data.qpos[:] = pose
      mujoco.mj_kinematics(self.ik.model, self.ik.data)
      soles = self.ik.sole_points().reshape(2, -1, 3)
      # Include the full XY capsule radius, using a conservative rectangle.
      local = np.einsum("fsp,fpk->fsk", soles - self.xyz[i, :, None], self.rot[i])
      lo, hi = local.min(1), local.max(1)
      center = (lo + hi) / 2
      self.centers[i] = self.xyz[i] + np.einsum("fij,fj->fi", self.rot[i], center)
      radius = self.ik.model.geom_size[self.ik.geom, 0].max(axis=1)
      half = (hi[:, :2] - lo[:, :2]) / 2 + radius[:, None]
      bounds.append(half)
    self.half = np.median(bounds, axis=0)
    # Identify established contact intervals. Event frames are in raw clip time.
    self.events = []
    for f in range(2):
      edges = np.diff(np.r_[False, self.support[:, f], False].astype(int))
      spans = [
        (int(a), int(b))
        for a, b in zip(np.where(edges == 1)[0], np.where(edges == -1)[0], strict=True)
        if b - a >= 4
      ]
      for (_, off), (land, end) in zip(spans[:-1], spans[1:], strict=True):
        self.events.append((land, f, off, end))
    self.events.sort()
    self.edits = {}
    self.gap_events = {}
    self.bank_level = None
    self.clock = 0.0
    self.time_window = np.arange(self.horizon + 1, dtype=float)
    self.dt = sim.step_dt
    self.levels = []
    self.settling = False
    # Keep adjacent quaternions on the same hemisphere for linear interpolation.
    for i in range(1, len(self.raw)):
      if self.raw[i - 1, 3:7] @ self.raw[i, 3:7] < 0:
        self.raw[i, 3:7] *= -1

  def sample(self, xy):
    pts = torch.as_tensor(
      xy[None] + self.origin[:2], device=self.device, dtype=torch.float32
    )
    z, ok = self.memory.at_world(pts, min_coverage=0.65)
    return z[0].cpu().numpy() - self.origin[2], ok[0].cpu().numpy()

  def candidates(self, event, duration, forward):
    land, f, _, _ = event
    center = self.centers[land, f]
    lateral = np.array([-forward[1], forward[0]])
    ds, ls = np.meshgrid(np.arange(-6, 7) * 0.03, [-0.03, 0.0, 0.03])
    shifts = ds.ravel()[:, None] * forward + ls.ravel()[:, None] * lateral
    # Erode the observed tread by the rotated foot rectangle plus 1 cm margin.
    axis = np.linspace(-1, 1, 5)
    taps = np.array(np.meshgrid(axis, [-1, 0, 1])).reshape(2, -1).T * (
      self.half[f] + 0.01
    )
    taps = taps @ self.rot[land, f, :2, :2].T
    xy = center[:2] + shifts
    footprint = xy[:, None] + taps
    z, known = self.sample(footprint)
    usable = (
      eligible_footprint(self.support_region, footprint)
      & known.all(1)
      & (np.ptp(z, axis=1) < 0.025)
    )
    choices = []
    for index in np.flatnonzero(usable):
      point = np.r_[xy[index], np.median(z[index])]
      for factor in (0.9, 1.0, 1.1):
        ticks = max(1, round(duration * factor))
        cost = (np.linalg.norm(shifts[index]) / 0.10) ** 2 + (
          (ticks / duration - 1) / 0.16
        ) ** 2
        choices.append(ContactEdit(point, float(cost), ticks))
    return choices

  def update_stair_progress(self):
    feet = self.actual_feet[-1] - self.origin
    heights, known = self.sample(feet[:, :2])
    supported = known & (self.contact_ticks >= 2) & (abs(heights - feet[:, 2]) < 0.04)
    if self.support_region is not None:
      supported &= self.support_region(feet[:, :2]) >= 0
    for height in np.sort(heights[supported]):
      if not self.levels or height > self.levels[-1] + 0.045:
        self.levels.append(float(height))
    if (
      len(self.levels) >= 3
      and supported.all()
      and (abs(heights - self.levels[-1]) < 0.025).all()
    ):
      self.settling = True

  def replan(self):
    self.update_stair_progress()
    now = self.clock
    pending = [e for e in self.events if e[0] > now]
    pending = pending[:2]
    history = [e for e in self.events if e[0] <= now]
    previous = history[-1][0] if history else 0
    log = dict(step=self.step, phase=float(now), events=[])
    future_times = []
    if pending:
      land, f, *_ = pending[0]
      if len(pending) == 2 and pending[1][1] == f:
        pending = pending[:1]
      forward = self.rot[land, f, :2, 0].copy()
      forward /= np.linalg.norm(forward)
      support = (
        self.actual[1 - f]
        + self.centers[self.phase, 1 - f]
        - self.xyz[self.phase, 1 - f]
      )
      options = []
      strides = []
      sides = []
      stop_at = None
      prev = previous
      for e in pending:
        at, side, off, _ = e
        duration = max(4, at - prev)
        cached = self.edits.get(at)
        if cached is not None and not eligible_footprint(
          self.support_region, sole_corners(self, e, cached.point[:2])
        ):
          del self.edits[at]
          cached = None
        if cached is not None and now >= (off + at) / 2:
          options.append([cached])
        else:
          options.append(self.candidates(e, duration, forward))
        stride = (
          self.centers[at, side, :2] - self.centers[prev, 1 - side, :2]
        ) @ forward
        strides.append(float(stride))
        sides.append(side)
        prev = at
      args = (support, options, strides, forward, sides, self.dt)
      greedy, _ = select_edits(*args, 1)
      pair, has_pair = select_edits(*args, 2)
      selected = greedy if self.lookahead == 1 else pair
      gap = (
        gap_pair(self, pending, previous, support)
        if getattr(self, "plan_gaps", False)
        else None
      )
      if gap is not None:
        selected, log["gap_action"] = gap
        if len(selected) == 1 and log["gap_action"] == "approach":
          self.edits.pop(pending[1][0], None)
          stop_at = max(now, float(pending[1][2] - 1))
        if not selected:
          for e in pending:
            self.edits.pop(e[0], None)
          stop_at = max(now, float(pending[0][2] - 1))
      log.update(
        available=[len(x) for x in options],
        pair_feasible=has_pair,
        first_frame=land,
        greedy=greedy[0].point.tolist() if greedy else None,
        paired=pair[0].point.tolist() if pair else None,
      )
      # Reconsider tentative future edits when the map invalidates a pair;
      # retain only a first target already committed in late swing.
      for land_id, _, off, _ in pending[len(selected) :]:
        if now < (off + land_id) / 2:
          self.edits.pop(land_id, None)
      if not selected and self.contact.all() and now <= pending[0][2] + 1:
        stop_at = max(now, float(pending[0][2] - 1))
      # Never advance into an unplanned nominal touchdown on a forbidden surface,
      # even when the depth map or stance signal is insufficient to detect a lip.
      if self.support_region is not None:
        for e in pending[len(selected) :]:
          at, side, off, _ = e
          corners = sole_corners(self, e, self.centers[at, side, :2])
          if not eligible_footprint(self.support_region, corners):
            log["forbidden_nominal_land"] = at
            stop = max(now, float(off - 1))
            stop_at = stop if stop_at is None else min(stop_at, stop)
            break
      for e, choice in zip(pending[: len(selected)], selected, strict=True):
        self.edits[e[0]] = choice
        log["events"].append(
          dict(
            land=e[0], side=e[1], point=choice.point.tolist(), duration=choice.duration
          )
        )
      log["committed_first"] = (
        self.edits[land].point.tolist() if land in self.edits else None
      )
      for e in pending:
        edit = self.edits.get(e[0])
        duration = e[0] - previous
        ticks = duration if edit is None else edit.duration
        fraction = (e[0] - max(previous, now)) / duration
        future_times.append(
          (future_times[-1] if future_times else 0.0) + max(1.0, fraction * ticks)
        )
        previous = e[0]
    # Piecewise warp the entire motion, including its upper body, using event times.
    horizon = max(
      self.horizon, int(np.ceil(future_times[-1])) + 12 if future_times else 0
    )
    wall = np.arange(horizon)
    knots = [0.0, *future_times]
    phases = [now, *[e[0] for e in pending]]
    self.time_window = np.minimum(
      np.interp(wall, knots + [knots[-1] + horizon], phases + [phases[-1] + horizon]),
      len(self.raw) - 1,
    )
    if self.settling:
      self.time_window[:] = now
      log["settling"] = True
    elif pending and stop_at is not None:
      self.time_window = np.minimum(self.time_window, stop_at)
      log["hold_at"] = stop_at
    t = self.time_window
    ids = t.astype(int)
    following = np.minimum(ids + 1, len(self.raw) - 1)
    poses = self.raw[ids] + (t - ids)[:, None] * (self.raw[following] - self.raw[ids])
    poses[:, 3:7] /= np.linalg.norm(poses[:, 3:7], axis=1, keepdims=True)
    shifts = np.zeros((len(ids), 2, 3))
    for side in range(2):
      last = np.zeros(3)
      for land, f, off, _ in self.events:
        if f != side or off > t[-1]:
          continue
        choice = self.edits.get(land)
        edit = (
          last.copy()
          if choice is None
          else np.r_[choice.point[:2] - self.centers[land, f, :2], choice.point[2]]
        )
        u = np.clip((t - off) / (land - off), 0, 1)
        alpha = smooth(u)
        shifts[:, side] += alpha[:, None] * (edit - last)
        if choice is not None and land >= t[0]:
          # Early toe clearance for an up-step and delayed heel descent.
          swing = (t > off) & (t < land)
          samples = (
            np.array([[-1, -1], [-1, 1], [1, -1], [1, 1], [0, 0]]) * self.half[f]
          )
          xy = (self.centers[ids, f, :2] + shifts[:, side, :2])[:, None] + np.einsum(
            "tij,pj->tpi", self.rot[ids, f, :2, :2], samples
          )
          ground, seen = self.sample(xy)
          measured = np.where(seen, ground, -np.inf).max(1)
          envelope = np.sin(np.pi * u) ** 2
          need = np.maximum(
            0, measured + 0.015 - self.clearance[ids, f] - shifts[:, side, 2]
          )
          shifts[:, side, 2] += swing * np.maximum(
            envelope * max(0, edit[2] - last[2]), need * np.minimum(1, 5 * envelope)
          )
        last = edit
    weights = np.exp(-np.maximum(self.clearance[ids], 0) / 0.035)
    root = gaussian_filter1d(
      (shifts * weights[..., None]).sum(1) / weights.sum(1)[:, None], 2, axis=0
    )
    for land, f, off, end in self.events:
      if land not in self.gap_events or land not in self.edits:
        continue
      # Distribute the longer stride through the pelvis across both swings. A
      # support-weighted root would surge forward only at the instant of loading.
      approach = next((e for e in reversed(self.events) if e[0] < land), None)
      begin = approach[2] if approach else off
      mask = (t >= begin) & (t < end)
      root[mask, :2] = shifts[mask, :, :2].mean(1)
      u = np.clip((t - off) / (land - off), 0, 1)
      shifts[:, f, 2] += 0.080 * np.sin(np.pi * u) ** 2
    poses[:, :3] += root
    residual = shifts - root[:, None, :]
    # Retain the measured stance anchor while rolling across a support interval.
    for side in range(2):
      if self.anchors[side] is not None and self.support[ids[0], side]:
        mask = np.logical_and.accumulate(self.support[ids, side])
        err = self.anchors[side] - self.xyz[ids[0], side] - shifts[0, side]
        residual[mask, side] += np.clip(err, -0.04, 0.04)
    target = (
      self.xyz[ids]
      + (t - ids)[:, None, None] * (self.xyz[following] - self.xyz[ids])
      + root[:, None]
      + residual
    )
    orientations = self.rot[ids].copy()
    if self.settling:
      self.apply_support_reference(poses, orientations, target)
      residual[:] = 0
    dq = np.einsum("tfji,tfi->tfj", self.response[ids], residual)
    addr = self.ik.qaddr
    poses[:, addr] = np.clip(
      poses[:, addr] + dq, self.ik.limits[..., 0], self.ik.limits[..., 1]
    )
    # Refine the precomputed linear response at the displaced pose. In particular,
    # the original flat-ground leg Jacobian can poorly realize a large toe lift.
    model, data = self.ik.model, self.ik.data
    for i, pose in enumerate(poses):
      data.qpos[:] = pose
      mujoco.mj_kinematics(model, data)
      mujoco.mj_comPos(model, data)
      for side, ankle in enumerate(self.ik.ankles):
        error = target[i, side] - data.xpos[ankle]
        if np.linalg.norm(error) < 0.002:
          continue
        mujoco.mj_jacBody(model, data, self.ik.jpos, self.ik.jrot, ankle)
        jac = np.vstack((self.ik.jpos, 0.16 * self.ik.jrot))[:, self.ik.daddr[side]]
        rotation = Rotation.from_matrix(
          orientations[i, side] @ data.xmat[ankle].reshape(3, 3).T
        ).as_rotvec()
        correction = np.linalg.solve(
          jac.T @ jac + 0.002 * np.eye(6), jac.T @ np.r_[error, 0.16 * rotation]
        )
        pose[addr[side]] = np.clip(
          pose[addr[side]] + correction, *self.ik.limits[side].T
        )
    if self.last is not None:
      k = self.period
      blend = smooth(np.linspace(0, 1, k))[:, None]
      poses[:k] = self.last[k : 2 * k] * (1 - blend) + poses[:k] * blend
      poses[:k, 3:7] /= np.linalg.norm(poses[:k, 3:7], axis=1, keepdims=True)
    if (
      self.last is not None
      and pending
      and (
        log.get("gap_action") is not None
        or log.get("forbidden_nominal_land") == pending[0][0]
      )
      and not selected
      and now >= pending[0][2]
    ):
      # Losing the far patch in swing must not retract the leg to the raw
      # (unsafe) target. Hold the next pose from the last issued window until
      # a newly observed whole-foot landing can be planned.
      poses[:] = self.last[self.period]
      self.time_window[:] = now
    self.last = poses
    # Save the IK-realized landing as well as the planner's intended center.
    for event in log["events"]:
      i = int(np.argmin(abs(t - event["land"])))
      if abs(t[i] - event["land"]) < 1:
        self.ik.data.qpos[:] = poses[i]
        mujoco.mj_kinematics(self.ik.model, self.ik.data)
        sole = self.ik.sole_points()[event["side"]].reshape(-1, 3)
        event["ik_center_xy"] = sole[:, :2].mean(0).tolist()
    self.set_window(poses)
    relative = Rotation.from_quat(poses[:, 3:7], scalar_first=True)
    omega = (relative[1:] * relative[:-1].inv()).as_rotvec() / self.dt
    self.ref.root_ang_vel_w = torch.as_tensor(
      np.vstack((omega, omega[-1])), device=self.device, dtype=torch.float32
    )
    self.plans.append(log)

  def adapt(self, obs, representation, times, aux):
    super().adapt(obs, representation, times, aux)
    self.clock = float(self.time_window[self.step % self.period + 1])
    self.phase = int(self.clock)
