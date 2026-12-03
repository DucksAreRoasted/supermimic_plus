from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation


def test_capsule_radius_clears_edge_and_unknown_surface_is_not_accepted(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  from stance_window import StanceWindow

  radius = 0.02
  ik = SimpleNamespace(
    geom=np.array([[0], [0]]),
    model=SimpleNamespace(geom_size=np.array([[radius, 0.06, 0]])),
  )
  planner = SimpleNamespace(ik=ik, support_region=None)
  ankle = np.array([0.075, 0, 0.09])
  sole = np.array([[[0.015, 0, 0.02], [0.135, 0, 0.02]]])
  planner.sample = lambda xy: (np.zeros(xy.shape[:-1]), xy[..., 0] >= 0)
  anchor, flat = StanceWindow.landing(planner, 0, ankle, np.eye(3), sole)
  assert anchor[0] - 0.06 - radius >= 0
  np.testing.assert_allclose(anchor[2], 0.07)
  np.testing.assert_allclose(flat, np.eye(3))
  planner.sample = lambda xy: (np.zeros(xy.shape[:-1]), np.zeros(xy.shape[:-1], bool))
  assert StanceWindow.landing(planner, 0, ankle, np.eye(3), sole) is None


def test_shifted_window_inherits_pose_velocity_and_hold_stops(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  from two_contact_reference import ContactTrial

  p = ContactTrial(None, "full")
  p.step = 4
  raw = np.zeros((20, 8))
  raw[:, 3:7] = Rotation.from_euler("z", np.arange(20)[:, None] * 0.02).as_quat(
    scalar_first=True
  )
  raw[:, 0] = np.arange(20) ** 2 / 1000
  p.issued = list(raw[:4])
  p.last = raw[:12].copy()
  p.ref = SimpleNamespace()
  p.sim = SimpleNamespace(step_dt=0.02)
  p.device = "cpu"
  p.address = [7]
  p.ik = None
  p.feet = SimpleNamespace()

  def fk(_, q):
    r = Rotation.from_quat(q[:, 3:7], scalar_first=True).as_matrix()
    return np.tile(q[:, None, :3], (1, 2, 1)), np.tile(r[:, None], (1, 2, 1, 1)), None

  monkeypatch.setattr("eval_g1_rolling_reference.geometry", fk)
  new = raw[4:16].copy()
  new[:, 0] += 0.1
  new[:, 3:7] *= -1
  p.install_contact_window(new, np.arange(4, 16), fit=False)
  np.testing.assert_allclose(p.last[:2, :3], raw[4:6, :3])
  np.testing.assert_allclose(p.ref.root_lin_vel_w[0, 0], (raw[5, 0] - raw[3, 0]) / 0.04)
  np.testing.assert_allclose(p.ref.root_ang_vel_w[0], [0, 0, 1], atol=1e-6)
  p.raw = raw
  p.apply_command(
    dict(
      kind="hold",
      phase=np.full(12, 8.0),
      feet=p.targets.copy(),
      body=p.body_path.copy(),
    )
  )
  np.testing.assert_allclose(p.last, np.tile(p.last[0], (len(p.last), 1)))


def test_pelvis_correction_obeys_unilateral_load_at_fixed_clock(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  from stance_balance import contact_displacement

  dt = 0.02
  # One vertical contact; gravity can be balanced, while an unsupported
  # horizontal acceleration must be removed from the predicted next pose.
  inertia = np.diag([10.0, 10.0, 10.0, 1.0, 1.0, 1.0])
  wrench = np.array([[0.0, 0.0, 100.0, 0.0, 0.0, 0.0]]).T
  desired = np.zeros(6)
  for vertical in (100.0, -50.0):
    required = np.array([20.0, 0.0, vertical, 0.0, 0.0, 0.0])
    delta = contact_displacement(inertia, wrench, required, desired, dt)
    realized = required + inertia @ delta / dt**2
    np.testing.assert_allclose(realized[[0, 1, 3, 4, 5]], 0, atol=1e-8)
    assert realized[2] >= -1e-8
    if vertical > 0:
      np.testing.assert_allclose(realized[2], vertical, atol=0.02)


def test_reviewed_touchdown_uses_observed_tread_under_source_xy(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  from stance_window import StanceWindow

  planner = SimpleNamespace(
    ik=SimpleNamespace(
      geom=np.array([[0], [0]]),
      model=SimpleNamespace(geom_size=np.array([[0.02, 0.06, 0]])),
    ),
    support_region=None,
  )
  # The source ankle is above the lower tread but the elevated, asymmetric
  # sole would make moving forward onto the higher tread a cheaper edit.
  ankle = np.array([-0.035, 0.0, 0.15])
  sole = np.array([[[-0.065, 0.0, 0.10], [0.085, 0.0, 0.10]]])
  planner.sample = lambda xy: (0.08 * (xy[..., 0] > 0), np.ones(xy.shape[:-1], bool))
  candidate = StanceWindow.landing(planner, 0, ankle, np.eye(3), sole, review=True)
  xyz, _ = candidate
  assert xyz[0] + 0.12 + 0.02 + 0.03 <= 1e-8
  np.testing.assert_allclose(xyz[2], 0.05)
  # Keep a verified static tread through occlusion, subject to the support mask.
  planner.sample = lambda xy: (np.zeros(xy.shape[:-1]), np.zeros(xy.shape[:-1], bool))
  assert (
    StanceWindow.landing(
      planner, 0, ankle, np.eye(3), sole, review=True, previous=candidate
    )
    is candidate
  )
  planner.support_region = lambda xy: np.full(xy.shape[:-1], -1)
  assert (
    StanceWindow.landing(
      planner, 0, ankle, np.eye(3), sole, review=True, previous=candidate
    )
    is None
  )
  # A later view that contradicts the cached surface must invalidate it.
  planner.support_region = None
  planner.sample = lambda xy: (
    np.full(xy.shape[:-1], 0.16),
    np.ones(xy.shape[:-1], bool),
  )
  changed, _ = StanceWindow.landing(
    planner, 0, ankle, np.eye(3), sole, review=True, previous=candidate
  )
  np.testing.assert_allclose(changed[2], 0.21)
