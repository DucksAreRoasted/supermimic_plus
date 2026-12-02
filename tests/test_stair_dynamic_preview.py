from pathlib import Path

import mujoco
import numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation


def test_join_preserves_forecast_velocity_and_is_quaternion_sign_invariant(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  from stair_dynamic_preview import splice

  model = mujoco.MjModel.from_xml_string(
    '<mujoco><worldbody><body><freejoint/><geom size=".1"/></body></worldbody></mujoco>'
  )
  old = np.tile(model.qpos0, (18, 1))
  old[:, 0] = np.arange(len(old)) * 0.015
  new = old.copy()
  new[:, 0] += 0.17
  new[:, 3:7] = -Rotation.from_rotvec([0, 0, 0.3]).as_quat(scalar_first=True)
  out = splice(model, new, old, 12)
  np.testing.assert_array_equal(out[:2], old[:2])
  np.testing.assert_array_equal(out[12:], new[12:])
  np.testing.assert_allclose(np.linalg.norm(out[:, 3:7], axis=1), 1)
  angles = Rotation.from_quat(out[:, 3:7], scalar_first=True).as_rotvec()[:, 2]
  assert np.max(abs(np.diff(angles))) < 0.1


def test_timing_relaxes_only_conflicting_limits_and_preserves_phase(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  import stair_dynamic_preview as dyn

  poses = np.zeros((23, 7))
  poses[:, 3] = 1
  poses[:, 0] = np.arange(len(poses))
  matrix = sparse.csr_matrix(([1.0], ([0], [10])), shape=(1, len(poses) - 1))
  monkeypatch.setattr(dyn, "effort_rows", lambda *args: (matrix, np.array([0.36]), 1))
  out, phase, stats = dyn.retime(None, poses, poses[:, 0], [(11, 1)], [], 0.02)
  assert len(out) > len(poses)
  assert stats["optimized_excess"] < 1e-8
  np.testing.assert_array_equal(out[:2], poses[:2])
  np.testing.assert_allclose(out[-1], poses[-1])
  np.testing.assert_allclose(phase, out[:, 0])
  assert np.all(np.diff(phase) > 0)
  assert 11 in phase


def test_observed_floor_under_swing_foot_selects_single_support(monkeypatch):
  from types import SimpleNamespace

  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  from stair_dynamic_preview import support_schedule

  m = mujoco.MjModel.from_xml_string(
    '<mujoco><worldbody><body><freejoint/><geom size=".1"/></body></worldbody></mujoco>'
  )
  pts = np.array([[[0, 0, 0]], [[0.2, 0, 0.04]]])
  ik = SimpleNamespace(model=m, data=mujoco.MjData(m), sole_points=lambda: pts)
  planner = SimpleNamespace(
    ik=ik,
    sample=lambda xy: (np.zeros(xy.shape[:-1]), np.ones(xy.shape[:-1], dtype=bool)),
  )
  poses = np.tile(m.qpos0, (3, 1))
  support = support_schedule(planner, poses, np.arange(3), [(2, 1)], [[0.4, 0, 0.08]])
  np.testing.assert_array_equal(support, [0, 0, -1])
  planner.sample = lambda xy: (
    np.zeros(xy.shape[:-1]),
    np.zeros(xy.shape[:-1], dtype=bool),
  )
  np.testing.assert_array_equal(
    support_schedule(planner, poses, np.arange(3), [(2, 1)], [[0.4, 0, 0.08]]),
    [-1, -1, -1],
  )


def test_collision_free_splice_rejects_planted_ankle_slip(monkeypatch):
  from types import SimpleNamespace

  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  from stair_dynamic_preview import DynamicStairPreview

  planner = object.__new__(DynamicStairPreview)
  m = mujoco.MjModel.from_xml_string(
    '<mujoco><worldbody><body><freejoint/><geom size=".1"/>'
    '<body name="left"/><body name="right"/></body></worldbody></mujoco>'
  )
  planner.ik = SimpleNamespace(
    model=m, data=mujoco.MjData(m), ankles=[m.body("left").id, m.body("right").id]
  )
  planner.stair_events = [(3, 1)]
  planner.leg_index = 0
  planner.splice_clearance = lambda q: 0.0
  poses = np.tile(m.qpos0, (6, 1))
  assert planner.accept_splice(poses, np.arange(6), {})
  poses[2:, 0] += 0.08
  log = {}
  assert not planner.accept_splice(poses, np.arange(6), log)
  np.testing.assert_allclose(log["splice_stance_drift_m"], 0.08)
