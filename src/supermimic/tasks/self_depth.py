"""Predict the first visible G1 surface using calibrated rays and measured joint pose."""

import mujoco
import numpy as np


class G1SelfDepth:
  def __init__(self, model, starts, directions, min_distance, epsilon, max_hops):
    if np.any(directions[:, 0] <= 0):
      raise ValueError("Pinhole depth requires forward-facing rays")
    if not np.allclose(starts, starts[:1], rtol=0, atol=1e-7):
      raise ValueError("Expected a calibrated single-origin pinhole camera")
    visible = model.geom_group == 2
    bodies = [model.body(int(b)).name for b in model.geom_bodyid[visible]]
    if not bodies or not all(name.startswith("robot/") for name in bodies):
      raise ValueError("Expected G1 visual meshes in geometry group 2")
    self.model = model
    self.data = mujoco.MjData(model)
    self.groups = np.array([0, 0, 1, 0, 0, 0], dtype=np.uint8)
    self.start = starts[0].copy()
    self.dirs = directions.copy()
    self.min_distance = min_distance
    self.epsilon = epsilon
    self.max_hops = max_hops

  def predict(self, qpos, position, rotation):
    self.data.qpos[:] = qpos
    mujoco.mj_fwdPosition(self.model, self.data)
    origin = position + rotation @ self.start
    directions = np.ascontiguousarray(self.dirs @ rotation.T, dtype=np.float64)
    count = len(directions)
    hit = np.empty(count, np.int32)
    dist = np.empty(count, np.float64)
    mujoco.mj_multiRay(
      self.model,
      self.data,
      origin,
      directions.ravel(),
      self.groups,
      False,
      -1,
      hit,
      dist,
      None,
      count,
      5.0,
    )
    for i in np.flatnonzero((dist >= 0) & (dist <= self.min_distance)):
      traveled = dist[i] + self.epsilon
      dist[i] = -1
      for _ in range(self.max_hops):
        step = mujoco.mj_ray(
          self.model,
          self.data,
          origin + traveled * directions[i],
          directions[i],
          self.groups,
          False,
          -1,
          hit[i : i + 1],
        )
        if step < 0:
          break
        traveled += step
        if traveled > self.min_distance:
          dist[i] = traveled
          break
        traveled += self.epsilon
    return dist * self.dirs[:, 0]

  @staticmethod
  def keep(measured, predicted, tolerance=0.025):
    # Retain a nearer obstacle. Behind a modeled occluder the surface is unknown.
    return (predicted < 0) | (measured < predicted - tolerance)
