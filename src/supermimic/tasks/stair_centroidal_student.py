"""A temporal reference network distilled from contact-constrained trajectory fits."""

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from torch import nn


def student_inputs(poses, phases, events, goals, legs, dt):
  """Encode a proposed motion in its own approach frame, including future contacts."""
  hold = round(0.28 / dt)
  raw = np.concatenate((poses, np.repeat(poses[-1:], hold, axis=0)))
  phases = np.r_[phases, np.repeat(phases[-1], hold)]
  raw = raw.copy()
  flips = np.sum(raw[1:, 3:7] * raw[:-1, 3:7], axis=1) < 0
  raw[1:, 3:7] *= np.cumprod(np.where(flips, -1, 1))[:, None]
  base = gaussian_filter1d(raw, 1.5, axis=0, mode="nearest")
  base[:, 3:7] /= np.linalg.norm(base[:, 3:7], axis=1, keepdims=True)
  base[0] = raw[0]
  orientation = Rotation.from_quat(raw[:, 3:7], scalar_first=True)
  heading = Rotation.from_euler("z", orientation[0].as_euler("ZYX")[0])
  axes = (heading.inv() * orientation).as_matrix()[:, :, :2].reshape(len(raw), 6)
  rel = heading.inv().apply(raw[:, :3] - raw[:1, :3])
  angles = raw[:, legs.ravel()]
  time = np.arange(len(raw)) * dt
  features = [
    rel,
    axes,
    angles,
    np.gradient(rel, dt, axis=0),
    np.gradient(angles, dt, axis=0) * 0.1,
    np.column_stack((time, time[-1] - time, raw[:, 2])),
  ]
  for i in range(3):
    j = min(i, len(events) - 1)
    target = heading.inv().apply(np.asarray(goals[j]) - raw[:, :3])
    features.extend(
      [
        target,
        np.column_stack(
          ((events[j][0] - phases) * dt, np.full(len(raw), 2 * events[j][1] - 1))
        ),
      ]
    )
  return np.column_stack(features).astype("f4"), base, heading, phases


def pose_edits(base, teacher, heading, legs):
  rotation = (
    Rotation.from_quat(base[:, 3:7], scalar_first=True).inv()
    * Rotation.from_quat(teacher[:, 3:7], scalar_first=True)
  ).as_rotvec()
  return np.column_stack(
    (
      heading.inv().apply(teacher[:, :3] - base[:, :3]),
      rotation,
      teacher[:, legs.ravel()] - base[:, legs.ravel()],
    )
  ).astype("f4")


class StairCentroidalStudent(nn.Module):
  def __init__(self, features, hidden=64):
    super().__init__()
    self.register_buffer("mean", torch.zeros(features))
    self.register_buffer("scale", torch.ones(features))
    self.register_buffer("edit_scale", torch.ones(18))
    self.input = nn.Conv1d(features, hidden, 1)
    self.blocks = nn.ModuleList(
      nn.Sequential(
        nn.Conv1d(hidden, hidden, 3, padding=d, dilation=d, padding_mode="replicate"),
        nn.SiLU(),
        nn.Conv1d(hidden, hidden, 1),
      )
      for d in [1, 2, 4, 8, 16]
    )
    self.output = nn.Conv1d(hidden, 18, 1)

  def forward(self, features):
    x = self.input(((features - self.mean) / self.scale).clamp(-5, 5).transpose(1, 2))
    for block in self.blocks:
      x = x + block(x)
    return self.output(x).transpose(1, 2) * self.edit_scale
