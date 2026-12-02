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


def test_designated_shallow_gap_filters_ordinary_and_crossing_contacts(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  from eval_g1_gap_reference import GapScene
  from gap_footholds import eligible_footprint, gap_options, sole_corners
  from stair_reference import StairReference

  class ShallowGap(GapScene):
    depth = 0.02

  scene = ShallowGap(entry=(0.0, 0.0))
  event = (1, 1, 0, 2)
  forward = scene.forward
  planner = SimpleNamespace(
    centers=np.zeros((2, 2, 3)),
    half=np.array([[0.103, 0.036]] * 2),
    rot=np.tile(np.eye(3), (2, 2, 1, 1)),
    gap_events={},
    support_region=None,
  )
  planner.centers[1, 1, 0] = 0.14

  def sample(xy):
    return -scene.depth * (scene.support_region(xy) < 0), np.ones(xy.shape[:-1], bool)

  planner.sample = sample
  options = StairReference.candidates(planner, event, 28, forward)
  assert any(c.point[2] == -scene.depth for c in options)
  assert gap_options(planner, event, forward, 0, 28) is None

  planner.support_region = scene.support_region
  assert not StairReference.candidates(planner, event, 28, forward)
  options = gap_options(planner, event, forward, 0, 28)
  assert options
  for c in options:
    assert (scene.support_region(sole_corners(planner, event, c.point[:2])) == 1).all()
  planner.sample = lambda xy: (sample(xy)[0], xy[..., 0] < scene.width + 0.03)
  assert gap_options(planner, event, forward, 0, 28) == []
  # Endpoints can be allowed separately while the connecting sole bridges a cut.
  assert not eligible_footprint(scene.support_region, np.array([[-0.01, 0], [0.31, 0]]))


def test_gap_bottom_remains_visible_and_collidable(monkeypatch):
  import mujoco
  import torch

  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  from eval_g1_gap_reference import GapScene
  from try_two_contact_reference import Descent

  scene = GapScene(entry=(-0.6, 0.4), heading=0.7)
  spec = mujoco.MjSpec()
  spec.worldbody.add_geom(
    name="bottom", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.1]
  )
  scene(spec)
  model = spec.compile()
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  xy = scene.entry + np.array([[-0.2], [0.12], [0.5]]) * scene.forward
  np.testing.assert_array_equal(scene.support_region(xy), [0, -1, 1])
  heights = scene.height_at(torch.from_numpy(xy)).numpy()
  np.testing.assert_allclose(heights, [0, -scene.depth, 0])
  for p, z, name in zip(
    xy, heights, ("walking_surface", "bottom", "stair_top"), strict=True
  ):
    geom = np.array([-1], dtype=np.int32)
    hit = mujoco.mj_ray(
      model, data, np.r_[p, 1.0], np.array([0.0, 0.0, -1.0]), None, True, -1, geom
    )
    assert geom[0] == model.geom(name).id
    assert model.geom_contype[geom[0]] and model.geom_conaffinity[geom[0]]
    np.testing.assert_allclose(1.0 - hit, z, atol=1e-9)
  assert not hasattr(Descent(), "support_region")


def test_mixed_course_only_disallows_designed_trenches():
  from supermimic.tasks.walk_terrain import StepTrenchTerrain

  scene = StepTrenchTerrain(obstacle_scale=0.1)
  for c, w, dz in scene.bands():
    labels = scene.support_region(
      np.array([[c - w - 0.01, 0], [c, 0], [c + w + 0.01, 0]])
    )
    if dz < 0:
      assert labels[0] >= 0 and labels[1] == -1 and labels[2] > labels[0]
    else:
      assert (labels == labels[0]).all() and labels[0] >= 0


def test_network_contact_candidate_cannot_use_visible_trench_floor(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  from eval_g1_gap_reference import GapScene
  from two_contact_reference import ContactTrial

  scene = GapScene(entry=(0, 0))
  planner = SimpleNamespace(
    horizon=4,
    raw=np.zeros((8, 36)),
    xyz=np.zeros((8, 2, 3)),
    centers=np.zeros((8, 2, 3)),
    rot=np.tile(np.eye(3), (8, 2, 1, 1)),
    half=np.array([[0.10, 0.035]] * 2),
    support_region=scene.support_region,
    sample=lambda xy: (
      np.full(xy.shape[:-1], -scene.depth),
      np.ones(xy.shape[:-1], bool),
    ),
  )
  planner.centers[3, 1, 0] = 0.15
  for index in (0, 1):
    rejected = []
    assert (
      ContactTrial.build(
        planner, 0, [(3, 1, 1, 4)], np.eye(2), np.zeros((1, 10)), index, rejected
      )
      is None
    )
    assert rejected == [[index, 0, "forbidden_support"]]
