"""探索版算法: preview the nominal action, then correct visible G1 leg targets."""

import weakref

import torch
from torch import nn

from supermimic.models import MultiEncoderAE
from supermimic.tasks.imagined_vision import LATENT_DIM
from supermimic.tasks.online_terrain_adapter import (
  OnlineTerrainAdapter,
  adapter_inputs,
  sample_future_foot_terrain,
)


def add_exploration_observations(obs, state, aux, patch, motion, frames, origins):
  obs["preview_state"] = state
  obs["preview_aux"] = aux
  # Only the nearest reference horizon gates this control cycle. Keep the two
  # feet separate, including all five sole samples and their validity flags.
  samples = sample_future_foot_terrain(
    patch, obs["future_feet"][:, :, :1], motion, frames, aux, origins
  )
  obs["preview_soles"] = samples.reshape(len(state), 2, 5, 2)


class ExploratoryLegCorrection(nn.Module):
  def __init__(self, dynamics, context_width, history_width, goal_width, legs):
    super().__init__()
    # The runner owns this same, live WM. Do not register it with the Actor's
    # optimizer, EMA or checkpoint; the paired world_model.pt owns its weights.
    self._dynamics_ref = weakref.ref(dynamics)
    self.context_width = context_width
    self.register_buffer("legs", legs.flatten().clone(), persistent=False)
    if self.legs.numel() != 12 or self.legs.unique().numel() != 12:
      raise ValueError("Expected twelve distinct G1 leg joints")
    if not (dynamics.action_scale > 0).all():
      raise ValueError("Joint action scales must be positive")
    motion_width = goal_width + history_width + dynamics.action_scale.numel() + 2 * 3 * 9
    terrain_width = 49 * 2 + 2 * 5 * 2
    self.adapter = OnlineTerrainAdapter(motion_width + terrain_width + 2 * LATENT_DIM, 12, 0.12)

  def forward(self, obs, nominal):
    dynamics = self._dynamics_ref()
    current = obs["camera_latent"].detach()
    state, aux = obs["preview_state"], obs["preview_aux"]
    # Use the mean of the normalized dynamics context for the policy's preview.
    # Only the subsequent training transition may consume privileged DR values.
    with torch.no_grad():
      ctx = state.new_zeros((len(state), self.context_width))
      if dynamics.visual_input is None:
        _, following = dynamics(state, nominal, aux, ctx, sensed_terrain=obs["terrain"])
        forecast = dynamics.vision.next_latent(current, following, nominal)
      else:
        _, _, forecast = dynamics.joint_step(
          state, nominal, aux, ctx, current, sensed_terrain=obs["terrain"]
        )
    soles = obs["preview_soles"]
    features, _ = adapter_inputs(obs, nominal, soles)
    inputs = torch.cat((features, current, forecast), dim=-1)
    # Require coverage at each nominal sole center, independently for each leg.
    visible = (soles[:, :, 0, 1] > 0.5).repeat_interleave(6, dim=1)
    delta_rad = self.adapter(inputs, visible)
    leg_scale = dynamics.action_scale.flatten().index_select(0, self.legs)
    targets = nominal.index_select(1, self.legs) + delta_rad / leg_scale
    return nominal.index_copy(1, self.legs, targets)


class ExploratoryActor(MultiEncoderAE):
  """Keep baseline parameter names for exact transfer and paired evaluation."""

  def forward(self, obs_td):
    nominal = super().forward(obs_td)
    return self.exploratory_correction(obs_td, nominal)
