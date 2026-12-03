from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize("visible", [False, True])
def test_crossing_requires_observed_middle_tread_and_preserves_sides(
  monkeypatch, visible
):
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  import adaptive_stair_reference as adaptive

  near, far = (0, 8, 12), (1, 18, 22)
  src = np.zeros((24, 7))
  src[:, 0] = np.arange(24) * 0.07
  src[:, 3] = 1
  near_x, far_x = src[[8, 18], 0]
  mid = (near_x + far_x) / 2

  def fk(_, poses):
    feet = np.repeat(poses[:, None, :3], 2, axis=1)
    feet[:, :, 1] = [0.1, -0.1]
    feet[..., 2] = 0.04
    rot = np.tile(np.eye(3), (len(poses), 2, 1, 1))
    sole = feet[:, :, None, None, :] + np.array([[-0.08, 0, -0.04], [0.08, 0, -0.04]])
    return feet, rot, sole

  monkeypatch.setattr(adaptive, "geometry", fk)

  def sample(xy):
    x = xy[..., 0]
    middle = (x > (near_x + mid) / 2) & (x < (mid + far_x) / 2)
    z = np.where(x <= (near_x + mid) / 2, 0.24, np.where(middle, 0.12, 0.0))
    return z, np.ones_like(x, bool) if visible else ~middle

  goals = {
    near: (np.array([near_x, 0.1, 0.28]), np.eye(3)),
    far: (np.array([far_x, -0.1, 0.04]), np.eye(3)),
  }
  planner = SimpleNamespace(
    horizon=24,
    stance_window=SimpleNamespace(spans=[near, far], preview=goals),
    ik=SimpleNamespace(
      model=SimpleNamespace(geom_size=np.array([[0.01, 0, 0]])),
      geom=np.array([[0], [0]]),
    ),
    support_region=None,
    sample=sample,
  )
  schedule = adaptive.AdaptiveStairReference().crossing(planner, src, 0)
  if visible:
    assert [s[0] for s in schedule] == [0, 1, 0, 1]
    assert [s[3] for s in schedule] == ["source", "insert", "insert", "source"]
    assert near[1] < schedule[1][2] < schedule[2][2] < far[1]
    assert schedule[1][1][0][2] == pytest.approx(0.16)
    np.testing.assert_allclose(schedule[-1][1][0], goals[far][0])
  else:
    assert schedule is None
