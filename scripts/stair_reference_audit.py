"""Independent forward-kinematic scoring of a stair reference against scene geometry."""

import mujoco
import numpy as np


def landing_audit(ik, poses, phases, events, course):
  """Measure full-foot containment, touchdown height and planted-ankle drift after IK."""
  direction = np.array([np.cos(course.heading), np.sin(course.heading)])
  lateral = np.array([-direction[1], direction[0]])
  r = np.repeat(ik.model.geom_size[ik.geom, 0], 5, axis=1)
  pos = []
  soles = []
  for pose in poses:
    ik.data.qpos[:] = pose
    mujoco.mj_kinematics(ik.model, ik.data)
    pos.append(ik.data.xpos[ik.ankles].copy())
    soles.append(ik.sole_points().reshape(2, -1, 3))
  xyz = np.array(pos)
  soles = np.array(soles)
  off = 0
  result = []
  for e in events:
    if e["land"] <= phases[0]:
      continue
    ix = int(np.argmin(abs(phases - e["land"])))
    side = e["side"]
    target = np.array(e["point"])
    sole = soles[ix, side]
    center = (sole.max(0) + sole.min(0)) * 0.5
    center[2] = sole[:, 2].min()
    x = (sole[:, :2] - course.entry) @ direction
    y = (sole[:, :2] - course.entry) @ lateral
    level = round(target[2] / course.rise)
    lo, hi = (
      (0, course.tread)
      if level == 1
      else (course.tread, course.tread + course.platform)
    )
    margin = min(
      (x - r[side]).min() - lo,
      hi - (x + r[side]).max(),
      course.half_width - (abs(y) + r[side]).max(),
    )
    slip = np.linalg.norm(xyz[off : ix + 1, 1 - side, :] - xyz[off, 1 - side], axis=1)
    result.append(
      dict(
        side=side,
        level=level,
        frame=ix,
        margin_m=round(margin, 4),
        touch_error_m=round(abs(center[2] - course.rise * level), 4),
        stance_drift_m=round(max(slip), 4),
        landing_xy_error_m=round(np.linalg.norm(center[:2] - target[:2]), 4),
      )
    )
    off = ix
  return result
