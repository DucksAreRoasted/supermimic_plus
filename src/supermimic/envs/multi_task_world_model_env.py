"""Multi-task differentiable world model env for concurrent encoder training."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from tensordict import TensorDict

from supermimic.envs.world_model_env import WorldModelEnv
from supermimic.representations import root_waypoints
from supermimic.tasks.task_spec import build_actor_obs_td

if TYPE_CHECKING:
  from supermimic.tasks.imagined_vision import DepthVision
  from supermimic.tasks.walk_terrain import TerrainObservation
  from supermimic.models import Dynamics
  from supermimic.replay_buffer import ReplayBuffer
  from supermimic.representations import StateRepresentation
  from supermimic.tasks.task_spec import TaskSpec


class MultiTaskWorldModelEnv(WorldModelEnv):
  """WM env for motion tracking with per-slot goal modalities.

  Reward is motion-tracking for every slot; tasks differ only in what
  ``goal_<name>`` key the actor's encoder consumes. ``get_observations``
  emits all per-task goal keys full-batch and the actor slices its own
  slot range. The obs-history ring (history_length > 1) lives in the base.
  """

  def __init__(
    self,
    dynamics: Dynamics,
    representation: StateRepresentation,
    env: Any,
    batch_size: int,
    replay_buffer: ReplayBuffer,
    task_specs: list[TaskSpec],
    history_length: int,
    termination_softness: float,
    device: str = "cpu",
    terrain_query: TerrainObservation | None = None,
    actor_sees_terrain: bool = False,
    use_root_waypoints: bool = False,
    vision: DepthVision | None = None,
  ) -> None:
    self.vision = vision
    self.exploratory_policy = False
    self.hold_imagined_vision = False
    self.imagined_camera = None
    self.future_feet = None
    self.rough_reference = None
    self._sensed_terrain = None
    self.task_specs = task_specs
    self.terrain_query = terrain_query
    self.actor_sees_terrain = actor_sees_terrain
    self.use_root_waypoints = use_root_waypoints
    assert task_specs[0].name == "motion", "task_specs[0] must be the motion task"
    super().__init__(
      dynamics=dynamics,
      representation=representation,
      env=env,
      batch_size=batch_size,
      replay_buffer=replay_buffer,
      history_length=history_length,
      termination_softness=termination_softness,
      device=device,
    )

  def _on_reset(self, batch: TensorDict) -> None:
    if self.future_feet is not None:
      self.terrain_query.bind_replay(batch)
    if self.vision is not None:
      from supermimic.tasks.imagined_vision import noise_ranges, unpack_depth
      with torch.no_grad():
        if self.vision.aligned:
          self.camera_env = batch["camera_env"]
          image = (self.imagined_camera.image(self.aux_state, self.rep_state, self.camera_env)
                   if self.imagined_camera is not None else batch["camera_pixels"])
        else:
          ranges = (self.imagined_camera.ranges(self.aux_state) if self.imagined_camera is not None
                    else unpack_depth(batch["camera_pixels"]))
          image = noise_ranges(ranges)
        self.camera_latent = self.vision.encode(image)
    super()._on_reset(batch)

  def _wm_step(self, rep_state, aux_state, action, last_action, sim_ctx):
    if self.vision is not None and self.dynamics.visual_input is not None:
      aux, state, z = self.dynamics.joint_step(rep_state, action, aux_state, sim_ctx, self.camera_latent,
                                                sensed_terrain=self._sensed_terrain)
      # Actor observations detach below; keep the recurrent dynamics path for BPTT.
      self.camera_latent = z
      return self._score_step(aux, state, action, last_action)
    result = super()._wm_step(rep_state, aux_state, action, last_action, sim_ctx,
                              sensed_terrain=self._sensed_terrain)
    vision = self.vision
    if vision is not None:
      from supermimic.tasks.imagined_vision import noise_ranges
      with torch.no_grad():
        next_aux, next_state = result[:2]
        if self.imagined_camera is not None:
          image = (self.imagined_camera.image(next_aux,next_state,self.camera_env) if vision.aligned
                   else noise_ranges(self.imagined_camera.ranges(next_aux)))
          self.camera_latent = vision.encode(image)
        elif not self.hold_imagined_vision:
          self.camera_latent = vision.next_latent(self.camera_latent, next_state, action)
    return result

  def _build_task_goals(self) -> None:
    # The anchor task's goal is the actor goal already built in _update_goal; reuse it.
    if self.rough_reference is not None:
      self._rough_future, now, after = self.rough_reference.targets(
        self.motion_times, self.aux_state, self.terrain_query
      )
      self._ref_body_state = self.rough_reference.body_targets(
        self._ref_body_state, now, after, self.representation.dt
      )
    anchor, *rest = self.task_specs
    self._task_goal_obs: dict[str, torch.Tensor] = {anchor.name: self._actor_goal_obs}
    for ts in rest:
      self._task_goal_obs[ts.name] = ts.extract_training_goal(
        self.motion, self.motion_times, self.aux_state
      ).clone()

  def get_observations(self) -> TensorDict:
    obs = build_actor_obs_td(
      self._task_goal_obs, self._sensor_history(), critic=self._critic_obs()
    )
    if self.terrain_query is not None:
      if self.future_feet is not None:
        patch, tokens = self.terrain_query.features_and_tokens(self.aux_state)
        obs["depth_tokens"] = tokens
        if self.rough_reference is None:
          obs["future_feet"] = self.future_feet(self.motion_times)
        else:
          obs["future_feet"] = self._rough_future
        # reset() and step() both rebuild observations from the current pose.
        self._sensed_terrain = patch if self.dynamics.terrain_query is self.terrain_query else None
      else:
        patch = self.terrain_query.features(self.aux_state)
      obs["critic"] = torch.cat([obs["critic"], patch], dim=-1)
      if self.actor_sees_terrain:
        obs["terrain"] = patch
    if self.vision is not None:
      obs["camera_latent"] = self.camera_latent.detach()
    if self.exploratory_policy:
      from supermimic.tasks.exploratory_policy import add_exploration_observations

      # Rough-terrain training colocates the parallel scenes (env_spacing=0).
      origins = torch.zeros_like(self.aux_state[:, :3])
      add_exploration_observations(obs, self.rep_state, self.aux_state, self.terrain_query,
                                   self.motion, self.motion_times, origins)
    if self.use_root_waypoints:
      obs["root_waypoints"] = root_waypoints(self._wm_goal_obs)
    return obs
