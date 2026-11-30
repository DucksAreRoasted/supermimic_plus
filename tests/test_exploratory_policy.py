from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from supermimic.representations import create_representation
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg, build_actor, build_dynamics
from supermimic.tasks.walk_terrain import TerrainObservation, WalkTerrain


def make_policy(joint):
  cfg = SuperMimicRunnerCfg(
    exploratory_policy=True, imagined_vision="latent", joint_visual_dynamics=joint,
    terrain_inputs="actor-world", depth_fusion="concat", shared_head_width=8,
    residual_correction=True, residual_shared_trunk=True, camera_profile="instinct",
    dynamics_hidden_dims=(24, 24), actor_hidden_dims=(24, 16), pelvis_motion_goal=True,
  )
  rep = create_representation("gencoord", 71, 29, 0.02, 4, torch.zeros(29), actor_obs_mode="rep_state")
  rep.pelvis_motion_goal = True
  names = [f"{side}_{joint}_joint" for joint in (
    "hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"
  ) for side in ("right", "left")]
  rep.fk = SimpleNamespace(joint_names=["upper"] * 17 + names)
  dynamics = build_dynamics(cfg, rep, 29, 3, torch.linspace(0.1, 0.6, 29), torch.zeros(29),
                            TerrainObservation(WalkTerrain(0)), "cpu")
  world = SimpleNamespace(dynamics=dynamics, representation=rep, sim_context=SimpleNamespace(mean=torch.zeros(3)),
                          num_goals=670, num_actions=29)
  actor = build_actor(cfg, world, "cpu")
  return actor, dynamics, rep


def observations(actor, batch=4):
  state = torch.randn(batch, 68) * 0.1
  aux = torch.zeros(batch, 7)
  aux[:, 3] = 1
  return TensorDict({
    "goal_motion": torch.randn(batch, actor.task_specs[0].goal_dim), "history": state[:, None],
    "future_feet": torch.randn(batch, 2, 3, 9), "depth_tokens": torch.rand(batch, 49, 4),
    "camera_latent": torch.randn(batch, 32), "terrain": torch.randn(batch, 15),
    "preview_state": state, "preview_aux": aux, "preview_soles": torch.ones(batch, 2, 5, 2),
  }, batch_size=[batch])


@pytest.mark.parametrize("joint", [False, True])
def test_exploratory_actor_updates_through_corrected_rollout(joint):
  torch.manual_seed(42)
  actor, dynamics, _ = make_policy(joint)
  dynamics.eval().requires_grad_(False)
  assert not ({id(p) for p in actor.parameters()} & {id(p) for p in dynamics.parameters()})
  optimizer = torch.optim.Adam(actor.parameters(), lr=1e-3)
  head = actor.exploratory_correction
  obs = observations(actor)
  obs["preview_soles"][:, 1] = 0
  original = obs.clone()
  nominal = []
  hook = head.register_forward_pre_hook(lambda _, inputs: nominal.append(inputs[1]))
  for step in range(2):
    obs = original.clone()
    loss = 0
    for t in range(3):
      action = actor(obs)
      base = nominal.pop()
      if step == 0:
        torch.testing.assert_close(action, base, atol=0, rtol=0)
      else:
        change = (action - base) * dynamics.action_scale
        assert change[:, head.legs[:6]].abs().max() > 0
        assert change.abs().max() <= 0.120001
        assert change.count_nonzero() == change[:, head.legs[:6]].count_nonzero()
      args = (obs["preview_state"], action, obs["preview_aux"], torch.zeros(len(obs), 3))
      if joint:
        aux, state, future = dynamics.joint_step(*args, obs["camera_latent"], sensed_terrain=obs["terrain"])
      else:
        aux, state = dynamics(*args, sensed_terrain=obs["terrain"])
        future = dynamics.vision.next_latent(obs["camera_latent"], state, action)
      loss = loss + state.square().mean()
      obs = obs.clone(False)
      obs.update({"preview_state": state, "preview_aux": aux, "history": state[:, None],
                  "camera_latent": future.detach()})
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    first, last = head.adapter.net[0].weight, head.adapter.net[-1].weight
    assert (first.grad.norm() > 0).item() == (step > 0)
    assert last.grad.norm() > 0 and actor.decoder[0].weight.grad.norm() > 0
    assert all(p.grad is None for p in dynamics.parameters())
    before = last.detach().clone()
    optimizer.step()
    assert not torch.equal(last, before)
  hook.remove()
  # Perturb only the forecast. Current measurement, feet, state and nominal action stay fixed.
  forecast_layer = dynamics.visual_delta if joint else dynamics.vision.transition[-1]
  reference = actor(original).detach()
  with torch.no_grad():
    forecast_layer.bias[0].add_(1.0)
  assert not torch.equal(actor(original), reference)
  compiled = torch.compile(actor, backend="aot_eager", fullgraph=True)
  compiled_action = compiled(original)
  torch.testing.assert_close(compiled_action, actor(original))
  optimizer.zero_grad(set_to_none=True)
  compiled_action.square().mean().backward()
  assert head.adapter.net[0].weight.grad.norm() > 0


def test_scratch_updates_world_model_vision_actor_correction_and_critic():
  from supermimic.learners.policy_learner import ActorCriticPolicyLearnerCfg
  from supermimic.learners.sim_calibrated_learner import SimulatorCalibratedActorCriticLearner

  torch.manual_seed(42)
  actor, dynamics, representation = make_policy(False)
  start = observations(actor)
  start["critic"] = start["preview_state"]
  # Drive the production learner with a small CPU batch and the real G1 dynamics.
  # A differentiable state penalty replaces the simulator-specific task score.
  class Env:
    max_step_reward = 1

    def __init__(self):
      self.dynamics = dynamics
      self.representation = representation

    def sample_initial_states(self):
      return start

    def reset(self, batch):
      self.obs = batch
      return self.obs

    def step(self, action):
      obs = self.obs
      aux, state = dynamics(obs["preview_state"], action, obs["preview_aux"],
                            action.new_zeros((len(action), 3)), sensed_terrain=obs["terrain"])
      latent = dynamics.vision.next_latent(obs["camera_latent"], state, action)
      self.obs = obs.clone(False)
      self.obs.update({"critic": state, "preview_state": state, "preview_aux": aux,
                       "history": state[:, None], "camera_latent": latent.detach()})
      return self.obs, -state.square().mean(-1), state.new_zeros(len(state)), {}

  critic = torch.nn.Linear(68, 1)
  learner = SimulatorCalibratedActorCriticLearner(actor, critic, Env(), ActorCriticPolicyLearnerCfg(
    num_batches=1, batch_size=len(start), horizon=3,
  ))
  from supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg

  wm = WorldModelLearner(dynamics, representation, WorldModelLearnerCfg(), device="cpu")
  batch, frames = len(start), 4
  full = torch.randn(batch, frames, 71) * 0.1
  full[..., 3:7] = torch.tensor([1., 0., 0., 0.])
  sequence = TensorDict({
    "state": full, "action": torch.randn(batch, frames, 29), "sim_ctx": torch.zeros(batch, frames, 3),
    "camera_pixels": torch.rand(batch, frames, 576), "camera_clean": torch.rand(batch, frames, 576),
  }, batch_size=[batch, frames])
  layers = [actor.encoders["motion"][0], actor.decoder[0], actor.exploratory_correction.adapter.net[0],
            actor.exploratory_correction.adapter.net[-1], critic, dynamics.mlp[0],
            dynamics.vision.encoder[0], dynamics.vision.decoder[0], dynamics.vision.transition[0]]
  initial = [layer.weight.detach().clone() for layer in layers]
  # Alternate the production optimizers twice: the second WM update must
  # re-enable parameters held fixed during the first policy update.
  with torch.compiler.set_stance("force_eager"):
    for _ in range(2):
      before_wm = dynamics.mlp[0].weight.detach().clone()
      wm_stats = wm.update([sequence])
      assert not torch.equal(dynamics.mlp[0].weight, before_wm)
      physical = [p.detach().clone() for p in dynamics.parameters()]
      policy_stats = learner.update()
      assert all(torch.isfinite(value).all() for value in (*wm_stats.values(), *policy_stats.values()))
      assert all(torch.equal(p, old) for p, old in zip(dynamics.parameters(), physical, strict=True))
  assert all(not torch.equal(layer.weight, old) for layer, old in zip(layers, initial, strict=True))


def test_foot_coverage_uses_nearest_reference_horizon_in_measured_map():
  from supermimic.tasks.exploratory_policy import add_exploration_observations

  # Only x >= 0 is covered. Each foot crosses the visibility boundary after
  # the first lookahead; distant reference poses must not open the gate.
  feet = torch.zeros(1, 2, 3, 9)
  feet[0, 0, :, 0] = torch.tensor([-0.3, 0.3, 0.3])
  feet[0, 1, :, 0] = torch.tensor([0.3, -0.3, -0.3])
  feet[..., 3] = feet[..., 7] = 1
  aux = torch.tensor([[0., 0., 0., 1., 0., 0., 0.]])
  patch = SimpleNamespace(sample=lambda _, xy: torch.stack((xy[..., 0], xy[..., 0] >= 0), -1))
  motion = SimpleNamespace(root_pos_w=aux[:, :3], root_quat_w=aux[:, 3:])
  obs = {"future_feet": feet}
  add_exploration_observations(obs, torch.zeros(1, 68), aux, patch, motion,
                               torch.tensor([0]), torch.zeros(1, 3))
  assert obs["preview_soles"].shape == (1, 2, 5, 2)
  torch.testing.assert_close(obs["preview_soles"][0, :, 0, 1], torch.tensor([0., 1.]))

@pytest.mark.parametrize("option", ["init_model_dir", "init_depth_adapter", "wandb_run_path"])
def test_scratch_rejects_weights_before_any_simulator_access(option):
  from supermimic.runners.supermimic_runner import SuperMimicRunner

  cfg = SuperMimicRunnerCfg(exploratory_policy=True)
  setattr(cfg, option, "unused-checkpoint")
  with pytest.raises(ValueError, match="from scratch"):
    SuperMimicRunner(None, cfg, "G1", device="cpu")
