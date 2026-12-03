"""Insert alternating contacts on an observed intermediate tread, on a separate wall clock."""

import mujoco
import numpy as np
from probe_g1_ankle_optimization import geometry
from scipy.linalg import solve_banded
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
from scipy.spatial.transform import Rotation, Slerp
from stance_window import StanceWindow


def ease(t):
  u = np.clip(t, 0, 1)
  return u**3 * (10 + u * (-15 + 6 * u))


def com_preview(pressure, start, end, height, dt):
  """Solve c - h/g * c'' = CoP in the horizontal plane with fixed endpoints."""
  weight = height / (9.81 * dt**2)
  n = len(pressure) - 2
  a = np.zeros((3, n))
  a[0, 1:] = a[2, :-1] = -weight
  a[1] = 1 + 2 * weight
  rhs = pressure[1:-1].copy()
  rhs[0] += weight * start
  rhs[-1] += weight * end
  return np.vstack((start, solve_banded((1, 1), a, rhs), end))


class AdaptiveStairReference:
  def __init__(self):
    self.start = None
    self.events = []
    self.finished = False
    self.last_side = None
    self.landed = {}
    self.waits = 0

  def target(self, planner, source, event, shift=None):
    side, on, _ = event
    xyz, rot, sole = geometry(planner.ik, source[on : on + 1])
    dx = np.zeros(3) if shift is None else shift
    return StanceWindow.landing(
      planner, side, xyz[0, side] + dx, rot[0, side], sole[0, side] + dx, review=True
    )

  def crossing(self, planner, source, now):
    ahead = sorted(
      (e for e in planner.stance_window.spans if now < e[1] <= now + planner.horizon),
      key=lambda e: e[1],
    )
    if len(ahead) < 2:
      return None
    near, far = ahead[:2]
    if near[0] == far[0] or not all(
      e in planner.stance_window.preview for e in (near, far)
    ):
      return None
    a, b = (planner.stance_window.preview[e] for e in (near, far))
    delta = a[0][2] - b[0][2]
    if abs(delta) < 0.06:
      return None
    direction = source[far[1], :2] - source[near[1], :2]
    norm = np.linalg.norm(direction)
    if norm < 0.05:
      return None
    direction /= norm
    # Probe between the two observed footprints on the incoming leg's track.
    xyz, _, _ = geometry(planner.ik, source[[near[1], far[1]]])
    incoming = xyz[1, far[0]]
    mid_xy = incoming[:2] + direction * (
      (a[0][:2] + b[0][:2]) * 0.5 - incoming[:2]
    ).dot(direction)
    middle = self.target(planner, source, far, np.r_[mid_xy - incoming[:2], 0.0])
    bottom, top = sorted((a[0][2], b[0][2]))
    if middle is None or not bottom + 0.025 < middle[0][2] < top - 0.025:
      return None
    # Two inserted touchdowns retain the side of every subsequent source event.
    # The near leg lands on the far tread before the original far leg joins it.
    lateral = np.array([-direction[1], direction[0]])
    width = (a[0][:2] - b[0][:2]) @ lateral
    if abs(width) < 0.10:
      return None
    gather_xy = b[0][:2] + width * lateral
    gather = self.target(
      planner,
      source,
      near,
      np.r_[gather_xy - xyz[0, near[0], :2], b[0][2] - xyz[0, near[0], 2]],
    )
    if gather is None or abs(gather[0][2] - b[0][2]) > 0.02:
      return None
    if (gather[0][:2] - b[0][:2]) @ lateral * np.sign(width) < 0.10:
      return None
    t0, t1 = near[1], far[1]
    return [
      (near[0], a, t0, "source"),
      (far[0], middle, t0 + (t1 - t0) / 3, "insert"),
      (near[0], gather, t0 + 2 * (t1 - t0) / 3, "insert"),
      (far[0], b, t1, "source"),
    ]

  def append_step(self, p, source, side, goal, end_phase, kind):
    ik = p.ik
    xyz, rot, sole = geometry(ik, self.poses[-1:])
    feet, angle = xyz[0], rot[0]
    stance = 1 - side
    end, flat = goal
    travel = np.linalg.norm(end - feet[side])
    already_swinging = (
      self.events[-1]["kind"] == "inherited" and self.events[-1]["side"] != side
    )
    transfer = max(0.32, np.linalg.norm(feet[stance, :2] - self.poses[-1, :2]) / 0.47)
    if already_swinging:
      transfer = 2 * p.dt
    swing = max(0.52, travel / 0.72)
    settle = max(0.36, np.linalg.norm(end[:2] - feet[stance, :2]) / 0.85)
    ticks = np.maximum(
      2, np.ceil(np.array([transfer, swing, settle]) / p.dt).astype(int)
    )
    ta, tb, tc = np.cumsum(ticks)
    elapsed = np.arange(tc + 1)
    u = np.clip((elapsed - ta) / ticks[1], 0, 1)
    w = ease(u) if already_swinging else ease((u - 0.12) / 0.76)
    targets = np.broadcast_to(feet, (tc + 1, 2, 3)).copy()
    targets[:, side] = feet[side] + w[:, None] * (end - feet[side])
    # Query the observed sweep under toe and heel; endpoint heights remain
    # available even when the near tread drops out of the latest depth image.
    sweep = targets[:, side, None, :2] + (
      sole[0, side].reshape(-1, 3)[:, :2] - feet[side, :2]
    )
    z, seen = p.sample(sweep)
    floor_offset = np.min(sole[0, side, ..., 2]) - feet[side, 2]
    apex = (
      max(end[2], feet[side, 2], np.max(np.where(seen, z - floor_offset, -np.inf)))
      + 0.045
    )
    targets[:, side, 2] = (
      feet[side, 2]
      + (apex - feet[side, 2]) * ease(u / 0.37)
      + (end[2] - apex) * ease((u - 0.64) / 0.36)
    )
    # When the trailing leg unloads, rotate about its toe on the tread.
    # Rotating about the ankle would sweep the front of the sole underground.
    forward = flat[:, 0]
    stride = (feet[stance] - feet[side]) @ forward
    heel_angle = np.clip(stride / 0.36, 0, 1) * np.deg2rad(25)
    pitch = Rotation.from_matrix(angle[side]).as_euler("xyz")[1]
    heel_angle = 0.0 if already_swinging else max(0.0, heel_angle - pitch)
    heel_phase = ease(elapsed / ta) * (1 - ease(u / 0.55))
    base = Slerp([0.0, 1.0], Rotation.from_matrix([angle[side], flat]))(ease(u))
    rocker = Rotation.from_rotvec(
      heel_phase[:, None] * np.array([0.0, heel_angle, 0.0])
    )
    turn = (base * rocker).as_matrix()
    points = sole[0, side].reshape(-1, 3)
    local = (points - feet[side]) @ angle[side]
    toe = local[local[:, 0] >= local[:, 0].max() - 0.005].mean(0)
    targets[:, side] += base.apply(np.tile(toe, (len(u), 1))) - turn @ toe
    rotation = np.broadcast_to(angle, (tc + 1, 2, 3, 3)).copy()
    rotation[:, side] = turn
    # As load transfers onto the new tread the old stance can roll off its
    # toe, leaving that point stationary until the next swing.
    stance_toe_angle = np.clip(
      (end - feet[stance]) @ forward / 0.36, 0, 1
    ) * np.deg2rad(22)
    settle_phase = ease((elapsed - tb) / ticks[2])
    stance_rock = Rotation.from_rotvec(
      settle_phase[:, None] * [0.0, stance_toe_angle, 0.0]
    )
    rotation[:, stance] = angle[stance] @ stance_rock.as_matrix()
    local = (sole[0, stance].reshape(-1, 3) - feet[stance]) @ angle[stance]
    toe = local[local[:, 0] >= local[:, 0].max() - 0.005].mean(0)
    targets[:, stance] += angle[stance] @ toe - rotation[:, stance] @ toe
    body = ik.model.body("robot/pelvis").id
    ik.data.qpos[:] = self.poses[-1]
    mujoco.mj_fwdPosition(ik.model, ik.data)
    initial = ik.data.subtree_com[body].copy()
    pad = sole[0, stance].reshape(-1, 3).mean(0)[:2] - feet[stance, :2]
    support = feet[stance, :2] + pad
    midpoint = (feet[stance, :2] + end[:2]) * 0.5 + pad
    forward_shift = (
      np.clip((end[:2] - feet[stance, :2]) @ forward[:2], 0, 0.10) * forward[:2]
    )
    pressure = (
      initial[:2]
      + ease(elapsed / ta)[:, None] * (support - initial[:2])
      + ease(u)[:, None] * forward_shift
      + ease((elapsed - tb) / ticks[2])[:, None] * (midpoint - support - forward_shift)
    )
    com = com_preview(pressure, initial[:2], midpoint, 0.68, p.dt)
    # Align touchdown with its source phase and retain it during double support.
    phase = self.phase[-1] + (end_phase - self.phase[-1]) * ease(elapsed / tb)
    phase[tb:] = end_phase
    # Interpolate upper-body and base orientation on the same stretched source clock.
    lo = np.floor(phase).astype(int)
    hi = np.minimum(lo + 1, len(source) - 1)
    frac = (phase - lo)[:, None]
    poses = (1 - frac) * source[lo] + frac * source[hi]
    rs = Rotation.from_quat(source[lo, 3:7], scalar_first=True)
    re = Rotation.from_quat(source[hi, 3:7], scalar_first=True)
    attitude = Rotation.from_rotvec(frac * (re * rs.inv()).as_rotvec()) * rs
    correction = (
      Rotation.from_quat(self.poses[-1, 3:7], scalar_first=True) * attitude[0].inv()
    )
    attitude = (
      Rotation.from_rotvec((1 - ease(elapsed / ta))[:, None] * correction.as_rotvec())
      * attitude
    )
    poses[:, 3:7] = attitude.as_quat(scalar_first=True)
    poses[:, 7:] += (1 - ease(elapsed / ta))[:, None] * (
      self.poses[-1, 7:] - poses[0, 7:]
    )
    poses[:, :2] = com - (initial[:2] - self.poses[-1, :2])
    z0 = self.poses[-1, 2]
    clearance = self.hip_clearance
    preferred = (
      feet[stance, 2]
      + clearance
      + ease((elapsed - tb) / ticks[2]) * (end[2] - feet[stance, 2]) * 0.5
    )
    preferred += (1 - ease(elapsed / ta)) * (z0 - preferred[0])
    cap = np.full(tc + 1, np.inf)
    for foot in (0, 1):
      hip_offset = attitude.apply(np.tile(p.hips[foot], (tc + 1, 1)))
      horizontal = poses[:, :2] + hip_offset[:, :2] - targets[:, foot, :2]
      cap = np.minimum(
        cap,
        targets[:, foot, 2]
        - hip_offset[:, 2]
        + np.sqrt(
          np.maximum(0, (p.leg_span[foot] - 0.015) ** 2 - (horizontal**2).sum(1))
        ),
      )
    low = np.minimum(preferred, cap)
    poses[:, 2] = np.minimum(gaussian_filter1d(minimum_filter1d(low, 5), 2), cap)
    # Relax the reserve at a join already near full extension. Match the
    # incoming pelvis height and one-frame velocity, then enter the reach cap.
    blend = 1 - ease(elapsed / max(3, round(0.24 / p.dt)))
    previous_z = self.poses[-1, 2] - self.poses[-2, 2]
    poses[:, 2] += blend * (
      z0 - poses[0, 2] + elapsed * (previous_z - (poses[1, 2] - poses[0, 2]))
    )
    poses[0] = self.poses[-1]
    errors = []
    for i in range(1, len(poses)):
      pose = poses[i]
      pose[ik.qaddr] = poses[i - 1, ik.qaddr]
      for iteration in range(3):
        for foot in (0, 1):
          p.solve_leg(pose, foot, targets[i, foot], rotation[i, foot])
        ik.data.qpos[:] = pose
        mujoco.mj_fwdPosition(ik.model, ik.data)
        err = com[i] - ik.data.subtree_com[body, :2]
        if np.linalg.norm(err) < 0.001 or iteration == 2:
          break
        pose[:2] += err
      errors.append(np.linalg.norm(ik.data.xpos[ik.ankles] - targets[i], axis=1).max())
    begin = self.start + len(self.poses) - 1
    self.events.append(
      dict(
        kind=kind,
        side=side,
        source_phase=float(end_phase),
        begin=begin,
        land=int(begin + tb),
        end=int(begin + tc),
        goal=end.tolist(),
        ik_peak_mm=float(1000 * max(errors)),
      )
    )
    self.phase = np.r_[self.phase, phase[1:]]
    self.poses = np.vstack([self.poses, poses[1:]])
    self.last_side = side
    self.landed[side] = goal

  def extend(self, p, source):
    """Append verified alternating contacts, or leave the existing prefix in place."""
    future = sorted(
      (
        e
        for e in p.stance_window.spans
        if e[0] != self.last_side and e[1] > self.phase[-1]
      ),
      key=lambda e: e[1],
    )
    if future:
      e = future[0]
      target = self.target(p, source, e)
      if target is not None:
        stance, flat = self.landed[self.last_side]
        delta = target[0] - stance
        forward = flat[:, 0]
        stride = delta @ forward
        if stride > 0.8 * min(p.leg_span):
          # Divide a long approach to the final contact into alternating
          # verified landings. Preserve the source leg at its original goal.
          span = (self.last_side, e[1], e[2])
          xyz = geometry(p.ik, source[e[1] : e[1] + 1])[0][0]
          offset = min(stride / 3, 0.65 * min(p.leg_span))
          first = self.target(
            p, source, e, target[0] - (stride - offset) * forward - xyz[e[0]]
          )
          second = self.target(
            p, source, span, stance + 2 * offset * forward - xyz[span[0]]
          )
          if (
            first is not None
            and second is not None
            and (
              0.05 < (first[0] - stance) @ forward < 0.85 * min(p.leg_span)
              and 0.05 < (second[0] - first[0]) @ forward < 0.85 * min(p.leg_span)
              and (target[0] - second[0]) @ forward > 0.05
            )
          ):
            initial_phase = self.phase[-1]
            fraction = (e[1] - initial_phase) * offset / stride
            self.append_step(p, source, e[0], first, initial_phase + fraction, "insert")
            self.append_step(
              p, source, span[0], second, initial_phase + 2 * fraction, "insert"
            )
        else:
          self.append_step(p, source, e[0], target, e[1], "source")
    else:
      # End the clip on the same verified surface with the trailing foot.
      side = 1 - self.last_side
      last, flat = self.landed[self.last_side]
      span = (side, len(source) - 1, len(source))
      xyz = geometry(p.ik, source[-1:])[0][0]
      width = (self.landed[side][0] - last) @ flat[:, 1]
      desired = last + flat[:, 1] * width
      target = self.target(p, source, span, desired - xyz[side])
      if target is not None and abs(last[2] - target[0][2]) < 0.02:
        self.append_step(p, source, side, target, len(source) - 1, "finish")
        self.finished = True

  def window(self, p, source, now, tick):
    n = p.horizon + 2
    if self.start is None:
      indices = np.minimum(int(now) + np.arange(n), len(source) - 1)
      p.install_contact_window(source[indices].copy(), indices)
      plan = self.crossing(p, source, now)
      if plan is None:
        return indices
      self.start = tick
      # Keep the near touchdown already present in the accepted preview.
      side, target, on, _ = plan[0]
      stop = min(len(indices), int(on - now) + 1)
      self.poses = p.last[:stop].copy()
      self.phase = indices[:stop].astype(float)
      self.last_side = side
      self.landed[side] = target
      self.events.append(
        dict(
          kind="inherited",
          side=side,
          source_phase=float(on),
          begin=tick,
          land=tick + int(on - now),
          end=tick + stop - 1,
          goal=target[0].tolist(),
        )
      )

      xyz = geometry(p.ik, self.poses[-1:])[0][0]
      self.hip_clearance = np.clip(self.poses[-1, 2] - xyz[side, 2], 0.61, 0.73)
      for side, target, t, kind in plan[1:]:
        self.append_step(p, source, side, target, t, kind)
    p.last_contact_check = None
    pos = tick - self.start
    if pos + n > len(self.phase) and not self.finished:
      self.extend(p, source)
    ids = np.minimum(pos + np.arange(n), len(self.phase) - 1)
    if not self.finished and pos + p.period >= len(self.phase):
      self.waits += 1
      # Commit the held prefix so a later observation cannot rewrite issued poses.
      count = pos + p.period + 2 - len(self.phase)
      self.poses = np.vstack((self.poses, np.repeat(self.poses[-1:], count, axis=0)))
      self.phase = np.r_[self.phase, np.repeat(self.phase[-1], count)]
    q = self.poses[ids]
    p.last = q
    p.set_window(q, previous_pose=p.issued[-1] if p.issued else None)
    p.targets = p.cache.copy()
    p.body_path = q[:, :3].copy()
    return self.phase[ids]
