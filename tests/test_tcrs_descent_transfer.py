from pathlib import Path

import numpy as np


def test_event_retiming_keeps_the_same_landing_and_duration(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  from tcrs_descent_refinement import warp

  q = np.zeros((100, 8))
  q[:, 3] = 1
  q[:, 7] = np.arange(len(q))
  knots = [0, 39, 40, 66, 68, 92, 93, 94, 99]
  delays = [0, 0, 0, -2, 2, 0, 0, 0, 0]
  out, phase = warp(q, knots, delays)
  np.testing.assert_array_equal(out[np.add(knots, delays)], q[knots])
  np.testing.assert_array_equal(phase[np.add(knots, delays)], knots)
  np.testing.assert_array_equal(out[:2], q[:2])
  assert len(out) == len(q) and (np.diff(phase) > 0).all()


def test_required_load_share_is_constrained_in_same_force_solution(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  from eval_tcrs_descent_transfer import feasible, longest

  # Two normal forces fixed to 30 N on the left and 70 N on the right.
  matrix = np.zeros((6, 2))
  matrix[2] = [1, 1]
  matrix[4] = [-1, 1]
  rhs = np.array([0, 0, 100, 0, 40, 0])
  mat, cap = np.eye(2), np.full(2, 100.0)
  assert feasible(matrix, rhs, mat, cap)
  assert feasible(matrix, rhs, mat, cap, np.array([False, True]))
  assert not feasible(matrix, rhs, mat, cap, np.array([True, False]))
  assert longest(np.array([True, True, False, True])) == 2
  assert longest(np.array([], dtype=bool)) == 0


def test_handoff_targets_real_wall_time_and_phase_boundary_forces(monkeypatch):
  from types import SimpleNamespace

  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  from tcrs_descent_refinement import handoff_rows

  # New foot lands at tick 2 and old foot releases at tick 4. The source
  # clock runs unevenly but the desired share is one half at wall tick 3.
  phase = np.array([0.0, 1.0, 2.0, 2.4, 4.0, 5.0])
  old = SimpleNamespace(begin=0, end=4, foot=0)
  new = SimpleNamespace(begin=2, end=6, foot=1)
  sides = [np.array(s) for s in ([0], [0, 1], [0, 1], [1])]
  matrix = handoff_rows(phase, [old, new], sides)
  expected = np.array([1.0, 1.0, 0.0, 0.5, 0.5, 1.0])
  residual = matrix @ expected
  np.testing.assert_allclose(residual[:4], 0)
  np.testing.assert_allclose(
    residual[4:].reshape(-1, 2), [[0, 0], [-0.125, 0.125], [-0.125, 0.125]]
  )
  jump = matrix @ np.array([1.0, 0.0, 1.0, 0.0, 1.0, 1.0])
  assert np.linalg.norm(jump) > np.linalg.norm(residual)


def test_release_preserves_planted_and_swing_boundary_velocities(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  from tcrs_descent_refinement import release_position

  anchor = np.array([-0.03, 0.05, 0.08])
  velocity = np.array([0.01, -0.02, 0.005])
  duration = 8

  def position(t):
    return release_position(t * velocity, anchor, velocity, duration, t)

  h = 1e-5
  np.testing.assert_allclose(position(0), anchor)
  np.testing.assert_allclose(position(duration), duration * velocity)
  np.testing.assert_allclose((position(h) - position(0)) / h, 0.0, atol=1e-6)
  np.testing.assert_allclose(
    (position(duration) - position(duration - h)) / h, velocity, atol=1e-6
  )


def test_final_pelvis_projection_limits_realized_spike(monkeypatch):
  from types import SimpleNamespace

  import mujoco

  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  from tcrs_descent_refinement import (
    DT,
    PELVIS_XY_ACCELERATION_BUDGET,
    limit_pelvis_acceleration,
  )

  model = mujoco.MjModel.from_xml_string(
    '<mujoco><worldbody><body><freejoint/><geom size=".1"/></body></worldbody></mujoco>'
  )
  planner = SimpleNamespace(
    ik=SimpleNamespace(model=model, data=mujoco.MjData(model), ankles=[0, 0]),
    solve_leg=lambda *_: None,
  )
  source = np.tile(model.qpos0, (9, 1))
  edited = source.copy()
  edited[4, :2] = [0.008, -0.016]
  target = np.zeros((9, 2, 3))
  rotations = np.tile(np.eye(3), (9, 2, 1, 1))
  result = limit_pelvis_acceleration(planner, source, edited, target, rotations)
  assert abs(result[4, 1]) > 0.0001
  assert (
    abs(np.diff(result[:, :2], n=2, axis=0)).max()
    <= PELVIS_XY_ACCELERATION_BUDGET * DT**2 + 1e-8
  )
  np.testing.assert_array_equal(result[[0, 1, -2, -1]], source[[0, 1, -2, -1]])


def test_height_fit_splices_velocity_and_resolves_neighbours(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  from tcrs_descent_refinement import smooth_height_drops

  lower = np.zeros(40)
  upper = np.full(40, 0.15)
  upper[:2] = upper[-2:] = 0
  target = np.full(40, 0.06)
  before = smooth_height_drops(lower, upper, target)
  # An unreachable frame forces the shared curve to start adjusting beforehand.
  upper[20] = 0.035
  after = smooth_height_drops(lower, upper, target)
  np.testing.assert_array_equal(after[[0, 1, -2, -1]], np.zeros(4))
  assert after[20] <= 0.035 and after[19] < before[19] - 0.005
  assert max(abs(np.diff(after[16:25], n=2))) < 0.01
