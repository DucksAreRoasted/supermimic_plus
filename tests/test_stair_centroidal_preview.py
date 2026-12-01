from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np


def test_whole_body_pressure_moves_opposite_horizontal_acceleration(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  from stair_centroidal_preview import support_wrench

  model = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody><body name="robot/pelvis" pos="0 0 1">
      <freejoint/><geom type="sphere" size=".1" mass="3"/>
      <body name="left" pos="0 .1 -.8"><geom type="sphere" size=".03" mass="1"/></body>
      <body name="right" pos="0 -.1 -.98"><geom type="sphere" size=".02" mass="1"/></body>
    </body></worldbody></mujoco>""")
  data = mujoco.MjData(model)
  feet = [model.body(s).id for s in ("left", "right")]

  def soles():
    pts = data.xpos[feet, None, :].copy()
    pts[..., 2] -= [0.02]
    return pts

  ik = SimpleNamespace(
    model=model, data=data, ankles=feet, geom=np.array([[1], [2]]), sole_points=soles
  )
  dt = 0.02
  time = dt * np.arange(25)
  poses = np.tile(model.qpos0, (len(time), 1))
  poses[:, 0] += 0.5 * 1.5 * time**2
  result = support_wrench(ik, poses, time, [(1, 0)], [[0, 0, 0]], dt)
  np.testing.assert_allclose(result.normal_accel, 9.81, atol=1.0e-9)
  np.testing.assert_allclose(
    result.pressure_xy[:, 0], poses[:, 0] - result.height * 1.5 / 9.81, atol=1.0e-9
  )
  assert result.airborne.all()
  assert np.all(result.outside_m > 0.0)


def test_student_features_are_invariant_to_horizontal_world_frame():
  from scipy.spatial.transform import Rotation

  from supermimic.tasks.stair_centroidal_student import pose_edits, student_inputs

  poses = np.zeros((30, 36))
  poses[:, 3] = 1
  poses[:, 0] = np.arange(30) * 0.01
  legs = np.arange(7, 19).reshape(2, 6)
  events = [(28, 1)]
  goals = np.array([[0.3, 0.08, 0.16]])
  x, base, yaw, _ = student_inputs(poses, np.arange(30), events, goals, legs, 0.02)
  rotated = poses.copy()
  r = Rotation.from_euler("z", 0.74)
  offset = np.array([2.0, -1.0, 0.0])
  rotated[:, :3] = r.apply(poses[:, :3]) + offset
  rotated[:, 3:7] = r.as_quat(scalar_first=True)
  y, *_ = student_inputs(
    rotated, np.arange(30), events, r.apply(goals) + offset, legs, 0.02
  )
  np.testing.assert_allclose(x, y, atol=1e-6)
  np.testing.assert_allclose(pose_edits(base, base, yaw, legs), 0.0, atol=1e-8)


def test_horizontal_acceleration_changes_support_moment(monkeypatch):
  import torch

  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  from stair_student_momentum import moment_error

  t = torch.arange(9, dtype=torch.float64) * 0.02
  error = (0.5 * 1.5 * t.square()).view(1, -1, 1)
  jac = torch.zeros(1, len(t), 3, 1, dtype=t.dtype)
  jac[:, :, 0] = 1
  force = torch.zeros(1, len(t), 3, dtype=t.dtype)
  force[:, :, 2] = 9.81
  lever = torch.zeros_like(force)
  lever[:, :, 2] = 0.8
  loss = moment_error(
    error,
    jac,
    torch.zeros_like(jac),
    force,
    lever,
    torch.ones(1, len(t), dtype=torch.bool),
    0.02,
  )
  expected = (0.8 * 1.5 - 9.81 * error[:, 2:-2]).abs().mean() / (2 * 9.81)
  torch.testing.assert_close(loss, expected)
