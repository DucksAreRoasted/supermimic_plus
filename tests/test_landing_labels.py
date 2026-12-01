import mujoco
import numpy as np

from supermimic.tasks.landing_labels import landing_labels


def test_scrape_before_loaded_support_and_old_stance_is_ignored():
  contact = np.ones(20, bool)
  contact[[4, 5, 9]] = False
  margin = np.full(20, 4.0)
  margin[:9] = -2.0
  load = contact.astype(float) * 40
  result = landing_labels(contact, load, 100, margin, np.zeros(20), True)
  assert result["support_frame"] == 10
  assert result["scrape"] and result["support_ok"] and not result["ok"]
  load[6:9] = 2
  assert landing_labels(contact, load, 100, margin, np.zeros(20), True)["ok"]


def test_no_fresh_landing_or_no_upward_load():
  for contact, load in (
    (np.ones(30, bool), np.full(30, 40)),
    (np.arange(30) > 5, np.full(30, -40)),
  ):
    label = landing_labels(contact, load, 100, np.ones(30), np.zeros(30), True)
    assert label["support_frame"] is None and not label["ok"]


def test_netforce_primary_foot_on_floor_points_down_in_newtons():
  model = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody>
    <geom name="floor" type="plane" size="1 1 .1"/>
    <body name="foot" pos="0 0 .099"><freejoint/>
    <geom type="sphere" size=".1" mass="2"/></body></worldbody>
    <sensor><contact name="force" subtree1="foot" geom2="floor"
            data="force" reduce="netforce"/></sensor></mujoco>""")
  data = mujoco.MjData(model)
  mujoco.mj_step(model, data, nstep=1000)
  np.testing.assert_allclose(-data.sensordata, [0, 0, 19.62], atol=0.01)
