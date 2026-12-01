"""Linearized whole-body force and moment errors for reference distillation."""

import mujoco
import numpy as np
import torch
from stair_centroidal_preview import acceleration_at_frames, support_wrench


def momentum_maps(ik, teacher, phases, events, goals, heading, dt):
  model, data = ik.model, ik.data
  pelvis = model.body("robot/pelvis").id
  mass = model.body_subtreemass[pelvis]
  columns = np.r_[np.arange(6), ik.daddr.ravel()]
  com, inertia, center = [], [], []
  jac = np.zeros((3, model.nv))
  wrench = support_wrench(ik, teacher, phases, events, goals, dt)
  for pose in teacher:
    data.qpos[:] = pose
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    center.append(data.subtree_com[pelvis].copy())
    mujoco.mj_jacSubtreeCom(model, data, jac, pelvis)
    com.append(jac[:, columns].copy())
    mujoco.mj_angmomMat(model, data, jac, pelvis)
    inertia.append(jac[:, columns].copy() / mass)
  com, inertia, center = map(np.stack, (com, inertia, center))
  for matrix in (com, inertia):
    matrix[:, :, :3] = matrix[:, :, :3] @ heading.as_matrix()
  force = acceleration_at_frames(center, dt) - model.opt.gravity
  lever = center.copy()
  lever[:, :2] -= wrench.support_xy
  lever[:, 2] = wrench.height
  return tuple(v.astype("f4") for v in (com, inertia, force, lever))


def moment_error(edit_error, com_map, inertia_map, force, lever, mask, dt):
  """Penalize signed support moments before dividing by vertical ground force."""
  dc = (com_map @ edit_error.unsqueeze(-1)).squeeze(-1)
  dforce = dc.diff(n=2, dim=1) / dt**2
  # Angular momentum from centered generalized velocity. Only use real,
  # interior frames for both derivatives, excluding padding and endpoints.
  rate = (edit_error[:, 2:] - edit_error[:, :-2]) / (2 * dt)
  angular = (inertia_map[:, 1:-1] @ rate.unsqueeze(-1)).squeeze(-1)
  dangular = (angular[:, 2:] - angular[:, :-2]) / (2 * dt)
  sl = slice(2, -2)
  torque = (
    torch.linalg.cross(dc[:, sl], force[:, sl])
    + torch.linalg.cross(lever[:, sl], dforce[:, 1:-1])
    + dangular
  )
  valid = mask[:, 4:]
  return (
    torque[:, :, :2][valid].abs().mean() + 0.12 * dforce[:, 1:-1, 2][valid].abs().mean()
  ) / 9.81
