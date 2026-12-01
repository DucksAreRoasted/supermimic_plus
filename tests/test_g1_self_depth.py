import mujoco
import numpy as np

from supermimic.tasks.self_depth import G1SelfDepth


def test_pose_conditioned_self_depth_keeps_nearer_terrain():
  model = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody>
    <geom type="sphere" size="0.05" pos=".3 0 0" group="0"/>
    <body name="robot/wrist"><freejoint/>
    <geom type="sphere" size=".1" group="2"/></body>
    </worldbody></mujoco>""")
  cast = G1SelfDepth(
    model, np.zeros((2, 3)), np.array([[1, 0, 0], [0.8, 0.6, 0]]), 0.05, 0.0001, 24
  )
  pose = model.qpos0.copy()
  pose[0] = 1
  depth = cast.predict(pose, np.zeros(3), np.eye(3))
  np.testing.assert_allclose(depth[0], 0.9)
  assert depth[1] < 0
  assert cast.keep(0.6, depth[0])
  assert not cast.keep(0.9, depth[0])
  assert not cast.keep(1.3, depth[0])
  pose[1] = 1
  miss = cast.predict(pose, np.zeros(3), np.eye(3))[0]
  assert miss < 0 and cast.keep(1.3, miss)
