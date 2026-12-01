"""Reconstruct a full stair reference from the distilled whole-body corrections."""

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from stair_centroidal_preview import swing_targets
from stair_contact_preview import StairContactPreview

from supermimic.tasks.stair_centroidal_student import student_inputs


class StudentStairPreview(StairContactPreview):
  def make_sequence(self, events, goals, forward, lift=0.0):
    raw, phase = super().make_sequence(events, goals, forward, lift)
    features, base, yaw, phase = student_inputs(
      raw, phase, events, goals, self.ik.qaddr, self.dt
    )
    hold = len(phase) - len(raw)
    nominal = np.vstack((raw, np.repeat(raw[-1:], hold, axis=0)))
    ankles, orientation = swing_targets(self.ik, nominal, phase, events)
    with torch.inference_mode():
      edit = self.student(torch.from_numpy(features[None]))[0].numpy()
    base[:, :3] += yaw.apply(edit[:, :3])
    base[:, 3:7] = (
      Rotation.from_quat(base[:, 3:7], scalar_first=True)
      * Rotation.from_rotvec(edit[:, 3:6])
    ).as_quat(scalar_first=True)
    ix = self.ik.qaddr.ravel()
    base[:, ix] = np.clip(base[:, ix] + edit[:, 6:], *self.ik.limits.reshape(-1, 2).T)
    upper = np.setdiff1d(np.arange(7, base.shape[1]), ix)
    base[:, upper] = gaussian_filter1d(nominal[:, upper], 2.0, axis=0, mode="nearest")
    base[0] = raw[0]
    for i in range(1, len(base)):
      for side in (0, 1):
        self.solve_leg(base[i], side, ankles[i, side], orientation[i, side])
    return base, phase
