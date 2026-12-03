"""Experimental terrain-conditioned reference generator for frozen G1 trackers."""

import numpy as np
import torch
from adaptive_stair_reference import AdaptiveStairReference
from gap_footholds import eligible_footprint, sole_corners
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation
from stair_dynamic_preview import DynamicStairPreview
from stair_reference import smooth
from stance_window import StanceWindow
from torch import nn

# Each touchdown carries local dx, dy, log time scale, mid-swing lift,
# pelvis displacement (xyz) and velocity residual (xyz).
SCALE = np.array([0.24, 0.08, 0.35, 0.18, 0.25, 0.12, 0.16, 0.65, 0.45, 0.45])
GRID = np.stack(np.meshgrid(np.arange(-6, 22) * 0.06, np.arange(-5, 6) * 0.06), -1)


def sample_motion(values, phase):
  lower = np.floor(phase).astype(int)
  upper = np.minimum(lower + 1, len(values) - 1)
  fraction = (phase - lower).reshape((-1,) + (1,) * (values.ndim - 1))
  return values[lower] + fraction * (values[upper] - values[lower])


def local_vectors(xyz, axes):
  result = np.asarray(xyz).copy()
  result[..., :2] = result[..., :2] @ axes
  return result


class ContactNetwork(nn.Module):
  def __init__(self, state_dim):
    super().__init__()
    self.map_encoder = nn.Sequential(
      nn.Conv2d(2, 8, 3, stride=2, padding=1),
      nn.SiLU(),
      nn.Conv2d(8, 12, 3, stride=2, padding=1),
      nn.SiLU(),
      nn.Flatten(),
    )
    self.context = nn.Sequential(
      nn.Linear(state_dim + 12 * 3 * 7, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU()
    )
    self.contacts = nn.Linear(64, 3 * 2 * 4)
    self.pelvis = nn.Sequential(nn.Linear(64 + 8, 48), nn.SiLU(), nn.Linear(48, 12))
    self.scores = nn.Linear(64, 4)

  def forward(self, patch, state):
    context = self.context(torch.cat([self.map_encoder(patch), state], -1))
    steps = self.contacts(context).reshape(-1, 3, 8).tanh()
    body = self.pelvis(
      torch.cat([context[:, None].expand(-1, 3, -1), steps], -1)
    ).tanh()
    edits = torch.cat([steps.reshape(-1, 3, 2, 4), body.reshape(-1, 3, 2, 6)], -1)
    return edits, self.scores(context)


class ContactTrial(DynamicStairPreview):
  """Use live depth for features and the course support mask to veto unsafe landings."""

  def __init__(
    self, clip, arm, network=None, replay=None, prefix=0, *, transfer="anchors"
  ):
    self.last_contact_check = None
    self.adaptive = AdaptiveStairReference() if transfer == "adaptive" else None
    self.transfer = transfer
    super().__init__(clip, True)
    self.prefix = prefix
    self.rejections = {}
    self.arm = arm
    self.network = network
    self.replay = replay
    self.examples = []
    self.commands = {}
    self.last_phase = None
    self.native = True

  def bind(self, sim, command, feet):
    super().bind(sim, command, feet)
    self.stance_window = StanceWindow(self.support)

  def inputs(self, now, events):
    first, side = events[0][:2]
    direction = self.rot[first, side, :2, 0].copy()
    direction /= np.linalg.norm(direction)
    axes = np.column_stack((direction, np.roll(direction, 1) * [-1, 1]))
    if side == 1:
      axes[:, 1] *= -1
    xy = self.pelvis[:2] + GRID @ axes.T
    z, known = self.sample(xy)
    stance = 1 - side
    level = self.actual_feet[-1][stance, 2] - self.origin[2]
    patch = np.stack([np.where(known, (z - level) / 0.2, 0).clip(-3, 3), known])
    order = [side, stance]
    load = np.maximum(np.max(self.loads[-1], axis=0), self.floor_load[-1])
    state = [
      local_vectors(self.actual[order] - self.pelvis, axes).ravel(),
      local_vectors(self.velocity, axes),
      self.contact[order],
      np.clip(load[order] / 400, 0, 2),
    ]
    for land, foot, off, _ in events:
      state.extend(
        [
          local_vectors(self.centers[land, foot] - self.pelvis, axes),
          local_vectors(self.raw[land, :3] - self.pelvis, axes),
          [(land - now) * self.dt, (off - now) * self.dt],
        ]
      )
    return patch.astype("f"), np.concatenate(state).astype("f"), axes

  def adapt(self, obs, representation, times, aux):
    if self.step < self.prefix:
      self.observe_map(aux)
      self.issued.append(self.raw[self.step].copy())
      self.reference_root.append(self.raw[self.step, :3].copy())
      self.phases.append(float(self.step))
      self.phase = self.step + 1
      self.clock = float(self.phase)
      return
    if self.arm == "rule":
      return super().adapt(obs, representation, times, aux)
    self.observe_map(aux)
    local = self.step % self.period
    if (
      not local
      and self.adaptive is not None
      and self.arm == "full"
      and self.replay is None
    ):
      self.time_window = self.adaptive.window(self, self.raw, self.clock, self.step)
      self.native = False
      self.commands[self.step] = dict(
        kind="edit",
        phase=self.time_window.copy(),
        feet=self.targets.copy(),
        body=self.body_path.copy(),
      )
    elif not local:
      now = self.clock
      events = [e for e in self.events if e[0] > now][:2]
      if len(events) == 2:
        patch, state, axes = self.inputs(now, events)
        self.examples.append((self.step, now, events, axes, patch, state))
      if self.arm == "teacher":
        self.replan()
      elif self.arm == "raw":
        self.native = True
      elif self.replay is not None:
        self.apply_command(self.replay[self.step])
      else:
        command = (
          self.select(now, events, patch, state, axes)
          if len(events) == 2
          else self.tail(now)
        )
        self.apply_command(command)
    if self.arm == "raw" or (self.arm != "teacher" and self.native):
      phase = self.step
      pose = self.raw[phase]
      self.clock = phase + 1.0
    else:
      at = torch.full_like(times, local)
      obs["goal_motion"] = representation.compute_wm_goal(self.ref, at, aux)[1]
      obs["future_feet"] = self.feet(at)
      phase = self.time_window[local]
      pose = self.last[local]
      self.clock = float(self.time_window[local + 1])
    self.phases.append(float(phase))
    self.phase = min(int(self.clock), len(self.raw) - 1)
    self.issued.append(pose.copy())
    self.reference_root.append(pose[:3].copy())

  def tail(self, now):
    # Continue the accepted window when only one touchdown remains.
    if self.last_phase is not None:
      ids = np.minimum(
        np.arange(len(self.last_phase)) + self.period, len(self.last_phase) - 1
      )
      return dict(
        kind="continue",
        phase=self.last_phase[ids],
        feet=self.targets[ids],
        body=self.body_path[ids],
      )
    if self.support_region is not None:
      for event in self.events:
        land, side, off, _ = event
        if off - self.period <= now < land and not eligible_footprint(
          self.support_region, sole_corners(self, event, self.centers[land, side, :2])
        ):
          return self.hold(now)
    return dict(kind="raw")

  def select(self, now, events, patch, state, axes):
    with torch.inference_mode():
      edits, scores = self.network(
        torch.from_numpy(patch[None]), torch.from_numpy(state[None])
      )
    edits = np.concatenate([np.zeros((1, 2, 10)), edits[0].numpy() * SCALE])
    priority = scores[0].argsort(descending=True).tolist()
    reasons = []
    self.rejections[self.step] = reasons
    for count in (2, 1):
      for index in priority:
        choice = self.build(
          now, events[:count], axes, edits[index, :count], index, reasons
        )
        if choice is not None:
          choice["verified_contacts"] = count
          return choice
    # No observed valid landing: expire the moving window at swing onset.
    if self.last_phase is None and now < events[0][2] - self.period:
      return dict(kind="raw")
    return self.hold(now)

  def hold(self, now):
    t = min(now, len(self.raw) - 1)
    pose = self.last[self.period] if self.last_phase is not None else self.raw[int(t)]
    from probe_g1_ankle_optimization import geometry

    feet = geometry(self.ik, pose[None])[0][0]
    n = self.horizon + 2
    return dict(
      kind="hold",
      phase=np.full(n, t),
      feet=np.tile(feet, (n, 1, 1)),
      body=np.tile(pose[:3], (n, 1)),
    )

  def build(self, now, events, axes, edits, index, reasons):
    land = np.array([e[0] for e in events])
    spans = np.diff(np.r_[now, land])
    ticks = np.maximum(1, np.round(spans * np.exp(edits[:, 2])))
    knots = np.r_[0, np.cumsum(ticks)]
    wall = np.arange(max(self.horizon + 2, int(knots[-1]) + 2))
    phase = np.minimum(
      np.interp(wall, knots, np.r_[now, land]) + np.maximum(wall - knots[-1], 0),
      land[-1] if len(events) == 1 else len(self.raw) - 1,
    )
    ids = np.rint(phase).astype(int)
    feet = sample_motion(self.xyz, phase)
    offsets = []
    for j, (at, side, off, end) in enumerate(events):
      dx = edits[j, :2] @ axes.T
      taps = np.stack(np.meshgrid(np.linspace(-1, 1, 7), [-1, 0, 1]), -1).reshape(-1, 2)
      xy = (
        self.centers[at, side, :2]
        + dx
        + (taps * (self.half[side] + 0.006)) @ self.rot[at, side, :2, :2].T
      )
      z, known = self.sample(xy)
      if not eligible_footprint(self.support_region, xy):
        reasons.append([index, j, "forbidden_support"])
        return None
      if not known.all():
        reasons.append([index, j, "unknown", round(float(known.mean()), 2)])
        return None
      if np.ptp(z) > 0.026:
        reasons.append([index, j, "nonplanar", round(float(np.ptp(z)), 3)])
        return None
      dz = float(np.median(z) - self.clearance[at, side])
      if index == 0 and abs(dz) > 0.035:
        reasons.append([index, j, "native_height", round(dz, 3)])
        return None
      shift = np.r_[dx, dz]
      offsets.append(shift)
      u = np.clip((phase - off) / max(1, at - off), 0, 1)
      release = 1 - smooth((phase - end) / max(1, at - off))
      feet[:, side] += smooth(u)[:, None] * release[:, None] * shift
      feet[:, side, 2] += np.sin(np.pi * u) ** 2 * edits[j, 3]
    if (
      index == 0
      and self.native
      and abs(now - self.step) < 1e-5
      and (len(events) > 1 or land[0] >= now + self.period)
    ):
      return dict(kind="raw")
    # Continue the stance correction that was already issued, until its toe-off.
    if self.last_phase is not None:
      for side in range(2):
        planted = np.logical_and.accumulate(self.support[ids, side])
        feet[planted, side] += self.targets[self.period, side] - feet[0, side]
    elif self.contact.any():
      for side in np.flatnonzero(self.contact):
        planted = np.logical_and.accumulate(self.support[ids, side])
        feet[planted, side] += self.actual[side] - feet[0, side]
    base = sample_motion(self.raw[:, :3], phase)
    start = np.zeros(3)
    speed = np.zeros(3)
    if self.last_phase is not None:
      start = self.body_path[self.period] - base[0]
      speed = (
        self.body_path[self.period + 1]
        - self.body_path[self.period]
        - (base[1] - base[0])
      ) / self.dt
    residual = CubicHermiteSpline(
      knots * self.dt,
      np.vstack([start, local_vectors(edits[:, 4:7], axes.T)]),
      np.vstack([speed, local_vectors(edits[:, 7:10], axes.T)]),
    )
    body = base + residual(np.minimum(wall, knots[-1]) * self.dt)
    # Enforce observed swing clearance and reject targets outside leg reach.
    for side in range(2):
      probes = self.centers[ids, side, :2] + feet[:, side, :2] - self.xyz[ids, side, :2]
      taps = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1], [0, 0]]) * self.half[side]
      xy = probes[:, None] + np.einsum("tij,kj->tki", self.rot[ids, side, :2, :2], taps)
      z, seen = self.sample(xy)
      bottom = self.clearance[ids, side] + feet[:, side, 2] - self.xyz[ids, side, 2]
      needed = np.where(seen, z + 0.008 - bottom[:, None], 0.0).max(1)
      feet[:, side, 2] += np.where(~self.support[ids, side], needed.clip(0, 0.18), 0)
      hip = body + Rotation.from_quat(self.raw[ids, 3:7], scalar_first=True).apply(
        self.hips[side]
      )
      if (
        np.linalg.norm(feet[:, side] - hip, axis=1)[: int(knots[-1]) + 1]
        > self.leg_span[side] + 0.035
      ).any():
        reasons.append([index, side, "reach"])
        return None
    if self.last_phase is not None:
      n = self.period
      blend = smooth(np.linspace(0, 1, n))[:, None, None]
      feet[:n] = self.targets[n : 2 * n] * (1 - blend) + feet[:n] * blend
    return dict(
      kind="edit",
      index=index,
      phase=phase,
      feet=feet,
      body=body,
      landing=land,
      offsets=np.array(offsets),
    )

  def apply_command(self, cmd):
    self.commands[self.step] = cmd
    self.native = cmd["kind"] == "raw"
    if self.native:
      self.last_phase = None
      self.last = None
      self.stance_window.anchors.clear()
      self.stance_window.preview.clear()
      return
    self.time_window = self.last_phase = cmd["phase"]
    self.targets = cmd["feet"]
    self.body_path = cmd["body"]
    ids = np.rint(self.time_window).astype(int)
    poses = sample_motion(self.raw, self.time_window)
    poses[:, 3:7] /= np.linalg.norm(poses[:, 3:7], axis=1, keepdims=True)
    if self.arm == "full":
      poses[:, :3] = self.body_path
    if cmd["kind"] == "continue" and self.arm == "full" and self.last is not None:
      continuation = np.minimum(np.arange(len(poses)) + self.period, len(self.last) - 1)
      poses = self.last[continuation].copy()
    elif cmd["kind"] == "hold" and self.arm == "full":
      anchor = self.last[self.period] if self.last is not None else self.raw[ids[0]]
      poses = np.repeat(anchor[None], len(poses), axis=0)
    else:
      for i, pose in enumerate(poses):
        for side in range(2):
          self.solve_leg(pose, side, self.targets[i, side], self.rot[ids[i], side])
    if self.arm == "full":
      self.install_contact_window(
        poses, self.time_window, fit=cmd["kind"] == "edit", hold=cmd["kind"] == "hold"
      )
      return
    self.last = poses
    self.set_window(poses)
    r = Rotation.from_quat(poses[:, 3:7], scalar_first=True)
    vel = (r[1:] * r[:-1].inv()).as_rotvec() / self.dt
    self.ref.root_ang_vel_w = torch.as_tensor(
      np.vstack([vel, vel[-1]]), device=self.device, dtype=torch.float32
    )

  def install_contact_window(self, poses, phase, *, fit=True, hold=False):
    """Publish fitted poses and inherit the realized foot and pelvis paths."""
    source_poses = (
      poses.copy() if fit and self.transfer in ("checked", "adaptive") else None
    )
    self.last_contact_check = None
    old = poses[: self.period + 2].copy() if fit and not self.issued else None
    if fit:
      poses = self.stance_window.fit(
        self,
        poses,
        phase,
        protect_release=self.transfer != "anchors",
        review=self.transfer in ("review", "checked", "adaptive"),
      )
    foot_reference = (
      poses.copy()
      if fit and self.transfer in ("force", "review", "checked", "adaptive")
      else None
    )
    if self.last is not None:
      old = self.last[self.period : self.period + self.period + 2]
    elif self.issued:
      indices = np.clip(self.step + np.arange(self.period + 2), 0, len(self.raw) - 1)
      old = self.raw[indices]
    if old is not None and not hold:
      # Preserve position and the first velocity interval from the preceding preview.
      n = min(len(poses), len(old))
      old = old[:n]
      weight = smooth((np.arange(n) - 1) / max(1, n - 2))
      rotations = Rotation.from_quat(poses[:n, 3:7], scalar_first=True)
      prior = Rotation.from_quat(old[:, 3:7], scalar_first=True)
      blended = (
        Rotation.from_rotvec(weight[:, None] * (rotations * prior.inv()).as_rotvec())
        * prior
      )
      poses[:n] = old + weight[:, None] * (poses[:n] - old)
      poses[:n, 3:7] = blended.as_quat(scalar_first=True)
    if fit and self.transfer in ("force", "review", "checked", "adaptive"):
      from stance_balance import balance_window

      projected = balance_window(self, poses, phase, foot_reference)
      if self.transfer in ("checked", "adaptive"):
        from stance_balance import select_contact_window

        projected = select_contact_window(
          self, poses, projected, phase, foot_reference, source_poses
        )
      poses = projected
    self.last = poses
    self.set_window(poses, previous_pose=self.issued[-1] if self.issued else None)
    if not self.issued:
      r = Rotation.from_quat(poses[:, 3:7], scalar_first=True)
      w = (r[1:] * r[:-1].inv()).as_rotvec() / self.dt
      self.ref.root_ang_vel_w = torch.as_tensor(
        np.vstack([w[0], (w[:-1] + w[1:]) / 2, w[-1]]),
        device=self.device,
        dtype=torch.float32,
      )
    self.targets = self.cache.copy()
    self.body_path = poses[:, :3].copy()
