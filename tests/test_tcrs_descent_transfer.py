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
