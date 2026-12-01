from pathlib import Path

import numpy as np


def test_local_projection_recovers_a_tread_missed_by_the_coarse_grid(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  from stair_swing_recovery import RecoveringStairReference

  from supermimic.tasks.contact_edit import ContactEdit, forward_reach

  planner = RecoveringStairReference(None, True)
  planner.dt = 0.02
  planner.half = np.array([[0.10, 0.035]] * 2)
  planner.centers = np.zeros((29, 2, 3))
  planner.centers[28, 1, 0] = 0.43
  support = np.zeros(3)
  prior = ContactEdit(np.array([0.46, -0.18, 0.08]), 0, 28)

  # Whole footprint fits only above x=.335; reach after the 8 cm rise is .45.
  def measured(xy):
    z = np.where(xy[..., 0] >= 0.335, 0.08, 0.0)
    return z, np.ones_like(z, bool)

  planner.sample = measured
  options, audit = planner.landing_options(
    (28, 1, 0, 29), prior, support, 0, np.array([1.0, 0.0]), "tread"
  )
  assert audit["candidates"] and abs(options[0].point[0] - 0.45) < 1e-5
  assert options[0].point[0] <= forward_reach(0.43, 0.08)
  # The next coarse point 3 cm behind the original straddles the riser.
  assert measured(np.array([[0.43 - 0.11, 0.0]]))[0].item() == 0


def test_airborne_sweep_requires_known_clearance_at_takeoff(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  from stair_swing_recovery import RecoveringStairReference

  planner = RecoveringStairReference(None, True)
  planner.half = np.array([[0.1, 0.03]] * 2)
  planner.last_support = [np.zeros(3), None]
  sweep = (np.zeros((1, 1, 1, 2)), np.full((1, 1, 1), 0.05), np.zeros(2), 0.05, False)
  planner.sweep_surface = lambda xy: (
    np.full(xy.shape[:-1], 0.08),
    np.ones(xy.shape[:-1], bool),
  )
  _, unknown, collision = planner.check_map(sweep, 1)
  assert collision and unknown == 0
  planner.sweep_surface = lambda xy: (
    np.zeros(xy.shape[:-1]),
    np.zeros(xy.shape[:-1], bool),
  )
  _, unknown, _ = planner.check_map(sweep, 1)
  assert unknown == 1


def test_recent_foot_volume_only_clears_its_observed_column(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  from stair_swing_recovery import RecoveringStairReference

  planner = RecoveringStairReference(None, True)
  planner.occupied_tree = None
  planner.occupied = [np.array([[0.0, 0.0, 0.06, 0.01]])]
  clear = planner.cleared_by_robot(
    np.array([[0.0, 0.0], [0.0, 0.0], [0.02, 0.0]]), np.array([0.052, 0.04, 0.09])
  )
  np.testing.assert_array_equal(clear, [True, False, False])
