"""Guard against moving on flat ground, blind steps, and post-IK reversal."""

import numpy as np

from supermimic.tasks.geometric_foothold import GeometricFoothold


class PlanarFixture(GeometricFoothold):
  def __init__(self, edge, response=1.0, visible=True):
    self.edge, self.response, self.visible = edge, response, visible
    self.phase = 0
    self.origin = self.pelvis = np.zeros(3)
    self.raw = np.zeros((16, 3))
    self.rot = np.tile(np.eye(3), (16, 2, 1, 1))
    self.diagnostics = []

  def measure(self, xy):
    return 0.1 * (xy[..., 0] > self.edge), np.full(xy.shape[:-1], self.visible)

  def footprint(self, poses, foot):
    return poses[:, None, :] + np.array(
      [[x, y, 0.0] for x in (-0.04, 0.04) for y in (-0.02, 0.02)]
    )

  def preview(self, ids, shift):
    return np.column_stack((self.response * shift[:, 0], np.zeros(len(ids)))), None

  def choose(self, locked=None):
    ids = np.arange(16)
    return self.choose_geometry(
      0,
      6,
      15,
      ids,
      np.zeros((16, 2, 2)),
      ids >= 0,
      np.minimum(ids[:, None] / 6, 1.0),
      locked_offset=locked,
    )


def test_flat_and_unobserved_hold_nominal():
  for fixture in (PlanarFixture(99.0), PlanarFixture(0.05, visible=False)):
    np.testing.assert_array_equal(fixture.choose(), [0.0, 0.0])


def test_visible_edge_selects_safer_realizable_footprint():
  assert PlanarFixture(0.05).choose()[0] < 0.0


def test_reversed_ik_cannot_pass_footprint_check():
  np.testing.assert_array_equal(PlanarFixture(0.05, response=-1.0).choose(), [0.0, 0.0])


def test_unknown_perimeter_does_not_establish_an_edge():
  fixture = PlanarFixture(99.0)
  fixture.measure = lambda xy: (np.zeros(xy.shape[:-1]), abs(xy[..., 0]) < 0.06)
  np.testing.assert_array_equal(fixture.choose(), [0.0, 0.0])
  assert fixture.diagnostics[-1]["checked"] == 0


def test_ray_clearance_checks_first_return_fov_and_age():
  from supermimic.tasks.geometric_foothold import DepthFreeSpace

  v, u = np.indices((5, 7))
  directions = np.stack((np.ones_like(v), (u - 3) / 4, (v - 2) / 4), axis=-1).reshape(
    -1, 3
  )
  cache = DepthFreeSpace(directions, np.zeros_like(directions), (5, 7), 4)
  depth = np.ones((5, 7))
  cache.record(3, np.zeros(3), np.eye(3), depth)
  points = np.array(
    [[0.7, 0.02, 0.02], [0.98, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.5, 1.0, 0.0]]
  )
  np.testing.assert_array_equal(
    cache.observed_clear(points, 4), [True, False, False, False]
  )
  assert not cache.observed_clear(points, 8).any()
  depth[:] = 0.0
  cache.record(9, np.zeros(3), np.eye(3), depth)
  assert not cache.observed_clear(points, 9).any()


def test_locked_choice_is_rechecked_without_switching_to_a_different_offset():
  fixture = PlanarFixture(0.05)
  np.testing.assert_array_equal(fixture.choose(np.array([0.04, 0.0])), [0.0, 0.0])
  assert fixture.diagnostics[-1]["checked"] == 1
