from pathlib import Path
from types import SimpleNamespace

import numpy as np


def test_latched_drop_requires_observed_far_heel_and_toe(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  from gap_footholds import gap_options

  centers = np.zeros((2, 2, 3))
  centers[1, 1, 0] = 0.14
  planner = SimpleNamespace(
    centers=centers,
    rot=np.tile(np.eye(3), (2, 2, 1, 1)),
    half=np.array([[0.103, 0.036]] * 2),
    gap_events={},
  )
  event = (1, 1, 0, 2)
  forward = np.array([1.0, 0.0])
  # A missing pixel is not a return from the bottom of a trench.
  planner.sample = lambda xy: (np.zeros(xy.shape[:-1]), np.zeros(xy.shape[:-1], bool))
  assert gap_options(planner, event, forward, 0.0, 28) is None

  # A gentle downhill can also be 10 cm below the current stance height.
  planner.sample = lambda xy: (-0.10 - 0.16 * xy[..., 0], np.ones(xy.shape[:-1], bool))
  assert gap_options(planner, event, forward, 0.0, 28) is None
  assert not planner.gap_events

  def terrain(xy):
    x = xy[..., 0]
    return -0.15 * ((x > 0) & (x < 0.3)), np.ones_like(x, bool)

  planner.sample = terrain
  choices = gap_options(planner, event, forward, 0.0, 28)
  assert choices and all(c.point[0] - 0.103 > 0.3 for c in choices)
  # With only a narrow strip visible on the far bank a point foot would
  # pass. The whole sole cannot be verified, even with an earlier valid edit.
  planner.sample = lambda xy: (terrain(xy)[0], xy[..., 0] < 0.36)
  assert gap_options(planner, event, forward, 0.0, 28) == []


def test_gap_does_not_authorize_out_of_reach_or_crossed_stride(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  from gap_footholds import reachable

  from supermimic.tasks.contact_edit import ContactEdit

  choices = [
    ContactEdit(np.array([x, y, 0]), 0.0, 28)
    for x, y in ((0.65, -0.18), (0.94, -0.18), (0.61, 0.14))
  ]
  assert reachable(np.zeros(3), choices, 1, np.array([1.0, 0.0]), 0.02) == choices[:1]
