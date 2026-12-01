from __future__ import annotations

import json
import os
import re
import shlex
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal

import torch
import torch.nn as nn
import tyro
import wandb
from rsl_rl.models import MLPModel
from tensordict import TensorDict

from supermimic.envs.motion_tracking_env import MotionTrackingEnv
from supermimic.envs.multi_task_world_model_env import MultiTaskWorldModelEnv
from supermimic.learners.policy_learner import (
  ActorCriticPolicyLearner,
  ActorCriticPolicyLearnerCfg,
  BpttPolicyLearner,
  BpttPolicyLearnerCfg,
)
from supermimic.learners.sim_calibrated_learner import (
  SimulatorCalibratedActorCriticLearner,
)
from supermimic.learners.imagined_critic import ImaginedCriticLearner
from supermimic.learners.twin_policy_learner import TwinActorCriticPolicyLearner
from supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
from supermimic.mirror import joint_mirror_permutation, joint_mirror_signs
from supermimic.models import Dynamics, MultiEncoderAE, ReferenceResidualPolicy, build_mlp
from supermimic.mjlab_cuda_graph_env import CapturedDeviceStep
from supermimic.replay_buffer import FieldSpec, ReplayBuffer
from supermimic.representations import StateRepresentation, create_representation, root_waypoints
from supermimic.runners.exporter import export_actor_as_onnx
from supermimic.runners.reset_sampling import ReturnSampler, ReturnSamplerCfg
from supermimic.runners.sim_calibration_window import SimulatorWindow
from supermimic.sim_context import SimContext
from supermimic.tasks.depth_mimic import DepthMemory, walking_camera
from supermimic.tasks.foot_depth_actor import FootDepthFusion, FutureFeet, MeasuredPatch, file_hash
from supermimic.tasks.walk_terrain import IrregularWalkTerrain, StepTrenchTerrain, TerrainObservation, WalkTerrain
from supermimic.tasks.task_spec import (
  TasksCfg,
  build_actor_obs_td,
  resolve_task_specs,
)
from supermimic.utils.helpers import (
  extract_action_scale_offset,
  unpack_obs_dims,
)
from supermimic.utils.logger import Logger
from supermimic.utils.wandb_artifacts import download_model_dir


@dataclass
class BaseRunnerCfg:
  """Shared configuration fields for all runners."""

  wandb_project: str = "supermimic"
  run_name: str | None = None
  wandb_run_path: str | None = None
  headless: bool = True
  buffer_size: int = 1000
  representation: str = "gencoord"  # "gencoord" or "maxcoord"
  actor_obs: str = "rep_state"  # "rep_state" or "proprio"
  log_interval: int = 10
  save_interval: int = 1000
  keep_iteration_checkpoints: bool = False
  pelvis_motion_goal: bool = False
  history_length: int = 1
  termination_softness: float = 0.05
  dynamics_hidden_dims: tuple[int, ...] = (2048, 2048, 2048)
  residual_correction: bool = False
  """Add a learned residual correction head to the physics-integrated WM."""
  residual_scale: float = 0.1
  """Initial residual contribution scale; kept small for stable warm-up."""
  residual_hidden_dims: tuple[int, ...] | None = None
  """Optional narrower residual head for lower-cost correction experiments."""
  residual_shared_trunk: bool = False
  """Share the World Model trunk and use a zero-initialized residual output head."""
  shared_head_width: int = 0
  """Hidden width per nonlinear world-model head; zero uses the original linear heads."""
  imagined_vision: Literal["none", "render", "latent"] = "none"
  max_iteration_compute_seconds: float = 0.0
  joint_visual_dynamics: bool = False
  camera_profile: Literal["pelvis", "instinct"] = "pelvis"
  vision_hidden_fusion: bool = False
  exploratory_policy: bool = False
  """探索版算法: nominal visual forecast plus a jointly trained leg correction."""
  hold_imagined_vision: bool = False
  terrain_curriculum: tuple[tuple[int, float], ...] = ()
  flat_depth_arm: Literal["base", "aux", "full"] | None = None
  depth_fusion: Literal["none", "concat"] = "none"
  cache_motion_reference: bool = False
  obstacle_scale: float = 0.0
  trench_width: float = 0.24
  terrain_landscape_seed: int | None = None
  residual_low_rank: int | None = None
  """Use low-rank factorized residual layers with this bottleneck rank."""
  reference_residual_policy: bool = False
  """Center raw Actor actions on the current reference joint pose."""
  reference_residual_scale: float = 0.25
  """Raw-action residual amplitude around the reference pose."""
  mirror_augmentation: bool = False
  """Augment generalized-coordinate world-model windows with a joint mirror."""
  cuda_graph_collection: bool = False
  """Use the explicit fixed-shape device collection graph."""
  terrain_height: float = 0.0
  """Walking course amplitude in meters. Zero selects the archived flat scene."""
  terrain_phase_cells: int = 0
  terrain_lateral_height: float = 0.0
  terrain_inputs: Literal["blind", "actor", "actor-world"] = "blind"
  """All rough-terrain arms use the same privileged Critic."""
  terrain_height_reset: bool = False
  """Add the ground elevation at the sampled pelvis XY to the initial pose."""
  use_root_waypoints: bool = False
  """Add the current and near-future reference root XY to the terrain policy."""
  wm: WorldModelLearnerCfg = field(default_factory=WorldModelLearnerCfg)

  rough_reference: Literal["off", "nominal", "camera", "oracle"] = "off"

  def configure_terrain(self, env_cfg) -> None:
    if self.exploratory_policy and (
      self.imagined_vision != "latent" or self.hold_imagined_vision
      or self.flat_depth_arm == "aux" or self.rough_reference != "off"
    ):
      raise ValueError("Exploratory policy requires live latent vision and raw motion references")
    if self.rough_reference != "off":
      from supermimic.tasks.rough_reference import configure_rough_rewards

      if self.depth_fusion == "none":
        raise ValueError("Rough foot references require the depth-enabled Actor")
      if self.rough_reference != "nominal":
        configure_rough_rewards(env_cfg)
    if self.joint_visual_dynamics and (self.imagined_vision != "latent" or self.hold_imagined_vision or self.wm.detach_visual_state):
      raise ValueError("Joint dynamics requires autoregressive latent vision and joint gradients")
    if self.vision_hidden_fusion and (self.imagined_vision == "none" or self.flat_depth_arm == "aux"):
      raise ValueError("Hidden visual fusion requires an active visual Actor")
    if self.hold_imagined_vision and self.imagined_vision != "latent":
      raise ValueError("Holding visual features requires the latent vision model")
    if self.terrain_curriculum and (
      self.terrain_curriculum[0][0] != 0 or self.terrain_landscape_seed is None
      or not self.terrain_height_reset or self.depth_fusion != "concat"
    ):
      raise ValueError("Terrain curriculum requires an initial stage, irregular terrain resets and depth sensing")
    if self.flat_depth_arm is not None:
      expected = "none" if self.flat_depth_arm == "base" else "latent"
      if (self.imagined_vision != expected or self.depth_fusion != "concat"
          or self.terrain_height != 0 or self.terrain_lateral_height != 0
          or self.terrain_landscape_seed is not None or self.representation != "gencoord"):
        raise ValueError("Invalid flat depth ablation configuration")
    if self.imagined_vision != "none" and (self.depth_fusion != "concat" or not self.shared_head_width):
      raise ValueError("Imagined vision requires the camera-enabled dual-head G1 model")
    if self.terrain_height_reset and (self.terrain_height <= 0 or self.cuda_graph_collection):
      raise ValueError("Terrain-height resets require a walking course and the motion-command reset path")
    if self.use_root_waypoints and (not self.terrain_height or self.terrain_inputs == "blind"):
      raise ValueError("Root waypoint transfer requires a terrain-conditioned actor")
    if self.terrain_lateral_height<0 or (self.terrain_lateral_height and self.terrain_height<=0):
      raise ValueError("Cross-slope training requires a positive course height and nonnegative lateral height")
    if self.depth_fusion != "none":
      if (self.terrain_inputs != "actor-world" or self.reference_residual_policy
          or self.mirror_augmentation or self.cuda_graph_collection):
        raise ValueError("Depth fusion needs actor-world terrain and a camera-enabled collection step")
      env_cfg.scene.sensors = (*env_cfg.scene.sensors, walking_camera(self.camera_profile))
    if self.terrain_height == 0 and self.terrain_inputs == "blind":
      return
    if self.flat_depth_arm is None and (self.terrain_height <= 0 or self.representation != "gencoord"):
      raise ValueError("Terrain conditioning requires a positive G1 walking-course height")
    if env_cfg.scene.spec_fn is not None:
      raise ValueError("The scene already has a custom MuJoCo model")
    env_cfg.scene.spec_fn = WalkTerrain(
      self.terrain_height, self.terrain_phase_cells, lateral_height=self.terrain_lateral_height
    )
    if self.terrain_landscape_seed is not None:
      terrain_args = dict(height=self.terrain_height, lateral_height=self.terrain_lateral_height,
                          landscape_seed=self.terrain_landscape_seed)
      env_cfg.scene.spec_fn = (StepTrenchTerrain(**terrain_args, obstacle_scale=self.obstacle_scale, trench_width=self.trench_width)
                               if self.obstacle_scale else IrregularWalkTerrain(**terrain_args))
      env_cfg.sim.nconmax = max(env_cfg.sim.nconmax or 0, 256)
      env_cfg.sim.njmax = max(env_cfg.sim.njmax or 0, 1024)
    env_cfg.scene.env_spacing = 0.
    if self.terrain_height_reset:
      from supermimic.tasks.terrain_reset import TerrainResetMotionCommandCfg

      env_cfg.commands["motion"] = TerrainResetMotionCommandCfg.from_motion(env_cfg.commands["motion"])


BpttCfg = Annotated[BpttPolicyLearnerCfg, tyro.conf.subcommand(name="bptt")]
ActorCriticCfg = Annotated[
  ActorCriticPolicyLearnerCfg, tyro.conf.subcommand(name="actor-critic")
]


@dataclass
class SuperMimicRunnerCfg(BaseRunnerCfg):
  actor_microbatch_size: int | None = None
  critic_epochs: int = 2
  critic_variant: Literal["official", "twin", "sim-calibrated", "imagined"] = "official"
  twin_actor_aggregation: Literal["mean", "min", "kappa"] = "mean"
  twin_aggregation_kappa: float = 0.0
  sim_calibration_weight: float = 0.1
  sim_calibration_horizon: int = 32
  sim_calibration_lambda: float = 1.0
  sim_calibration_interval: int = 1
  sim_calibration_epochs: int = 2
  """Number of Critic regression passes over each fixed simulator target."""
  init_depth_adapter: str | None = None
  init_model_dir: str | None = None
  """Optional local actor/world-model/critic checkpoint to warm-start from."""
  """Official single critic is unchanged; twin is an isolated experiment."""
  max_iterations: int = 1000000
  replay_ratio: int = 16
  failure_priority: bool = False
  """Prioritize replay windows from environments that recently failed."""
  failure_priority_decay: float = 0.95
  failure_priority_boost: float = 1.0
  ema_decay: float = 0.0
  """Exponential moving average decay for an optional deployment actor."""
  latent_dim: int = 32
  actor_hidden_dims: tuple[int, ...] = (2048, 1024, 512, 256)
  critic_hidden_dims: tuple[int, ...] = (256, 128)
  latent_bc_weight: float = 1e-1
  """Weight on the latent BC loss pulling non-anchor encoders toward the
  anchor encoder's latent on the same state. 0 disables."""
  latent_prior_weight: float = 0.0
  """Weight on conditional-prior matching for the motion latent."""
  latent_prior_mode: Literal["mse", "kl"] = "mse"
  """Conditional-prior objective used when ``latent_prior_weight`` is nonzero."""
  latent_prior_blend: float = 0.0
  """Fraction of the prior mean blended into the decoder latent."""
  latent_prior_hidden_dims: tuple[int, ...] = (512, 256)
  """Hidden layer widths for the conditional-prior head."""
  tasks: TasksCfg = field(default_factory=TasksCfg)
  """Per-task hyperparameters."""
  slot_mix: dict[str, float] = field(
    default_factory=lambda: {"motion": 1.0, "velocity": 0.0}
  )
  """Fractional slot allocation per task. Must sum to 1.0."""
  policy: BpttCfg | ActorCriticCfg = field(default_factory=ActorCriticCfg)

  sampling_mode: Literal["uniform", "adaptive", "start", "return"] = "return"
  """RSI reset distribution: 'return' (concentrate resets on the bins where the
  policy earns low return; see ReturnSampler) or one of mjlab's native modes.
  train.py resolves this into the motion command's cfg before the env is built
  ('return' drives mjlab's 'external' mode)."""
  return_sampler: ReturnSamplerCfg = field(default_factory=ReturnSamplerCfg)


@dataclass
class WorldModel:
  """The world model plus the env dimensions that sized it."""

  representation: StateRepresentation
  dynamics: Dynamics
  sim_context: SimContext
  num_goals: int
  num_actions: int
  terrain_query: TerrainObservation | None = None

  def bundle(self) -> dict:
    """The ``world_model.pt`` contents."""
    return {
      "shared_head_width": self.dynamics.shared_head_width,
      "dynamics": self.dynamics.state_dict(),
      "sim_context": self.sim_context.state_dict(),
    }

  def load_bundle(self, bundle: dict, *, initialize_new_heads: bool = False) -> None:
    """Load a ``world_model.pt`` bundle."""
    state = bundle["dynamics"]
    if (initialize_new_heads and self.dynamics.shared_head_width and not bundle.get("shared_head_width")
        and "residual_head.weight" in state and not any(k.startswith("head_mlps.") for k in state)):
      # Only a complete legacy linear pair may initialize the new zero-output branches.
      additions = {"head_mlps." + k: v for k, v in self.dynamics.head_mlps.state_dict().items()}
      for i in range(2):
        for field_name in ("weight", "bias"):
          key = f"head_mlps.{i}.2.{field_name}"
          additions[key] = torch.zeros_like(additions[key])
      state = {**state, **additions}
    self.dynamics.load_state_dict(state)
    self.sim_context.load_state_dict(bundle["sim_context"])


def extend_terrain_projection(state: dict, model: nn.Module, key: str,
                             allowed_widths: tuple[int, ...] = (TerrainObservation.num_features,)) -> None:
  """Copy flat inputs verbatim and initialize only the added height columns to zero."""
  weight = state[key]
  target = model.state_dict()[key]
  if weight.shape == target.shape:
    return
  extra = target.shape[1] - weight.shape[1]
  if weight.shape[0] != target.shape[0] or extra not in allowed_widths:
    raise ValueError(f"Unexpected checkpoint shape for {key}: {weight.shape} vs {target.shape}")
  state[key] = torch.nn.functional.pad(weight, (0, extra))


def build_world_model(cfg: BaseRunnerCfg, env, device: str) -> WorldModel:
  """Construct the representation and dynamics for ``env`` sized by ``cfg``.

  Resets ``env`` to read its observation dimensions.
  """
  if cfg.history_length > 1 and cfg.actor_obs not in ("proprio", "proprio_pelvis"):
    raise RuntimeError(
      "history_length > 1 requires actor_obs='proprio' (--runner.actor-obs proprio)"
    )

  obs, _ = env.reset()
  num_full_state, num_goals = unpack_obs_dims(obs)
  num_actions = env.num_actions

  print(f"[INFO] State Dim: {num_full_state}, Goal Dim: {num_goals}")

  sim_context = SimContext.from_env(env.unwrapped)
  sim_ctx_dim = sim_context.output_dim
  print(
    f"[INFO] Sim Context: {sim_ctx_dim} dim ({[s.name for s in sim_context.specs]})"
  )

  default_joint_pos = env.unwrapped.scene["robot"].data.default_joint_pos[0].to(device)
  representation = create_representation(
    cfg.representation,
    num_full_state,
    num_actions,
    env.unwrapped.step_dt,
    env.unwrapped.cfg.decimation,
    default_joint_pos,
    actor_obs_mode=cfg.actor_obs,
  ).to(device)

  representation.pelvis_motion_goal = cfg.pelvis_motion_goal
  representation.bind(env.unwrapped, sim_context)

  print(
    f"[INFO] Representation: {cfg.representation} "
    f"(full={representation.full_state_dim}, rep={representation.rep_state_dim}, "
    f"pred={representation.prediction_dim})"
  )

  action_scale, action_offset = extract_action_scale_offset(env)
  course = env.unwrapped.cfg.scene.spec_fn
  terrain_query = TerrainObservation(course).to(device) if isinstance(course, WalkTerrain) else None
  if cfg.terrain_height and terrain_query is None:
    raise ValueError("Walking course missing from the simulator")
  dynamics = build_dynamics(cfg, representation, num_actions, sim_ctx_dim, action_scale,
                            action_offset, terrain_query, device)
  return WorldModel(representation, dynamics, sim_context, num_goals, num_actions, terrain_query)


def build_dynamics(cfg, representation, num_actions, sim_ctx_dim, action_scale,
                   action_offset, terrain_query, device):
  dynamics = Dynamics(
    representation,
    num_actions,
    sim_ctx_dim,
    action_scale,
    action_offset,
    hidden_dims=cfg.dynamics_hidden_dims,
    residual_correction=cfg.residual_correction,
    residual_scale=cfg.residual_scale,
    residual_hidden_dims=cfg.residual_hidden_dims,
    residual_shared_trunk=cfg.residual_shared_trunk,
    shared_head_width=cfg.shared_head_width,
    residual_low_rank=cfg.residual_low_rank,
    terrain_query=terrain_query if cfg.terrain_inputs == "actor-world" else None,
  ).to(device)

  if cfg.imagined_vision != "none":
    from supermimic.tasks.imagined_vision import DepthVision, LATENT_DIM
    with torch.random.fork_rng(devices=[]):
      dynamics.vision = DepthVision(cfg.imagined_vision, representation.rep_state_dim, num_actions,
                                   joint=cfg.joint_visual_dynamics, camera_profile=cfg.camera_profile)
      if cfg.joint_visual_dynamics:
        dynamics.enable_joint_vision(LATENT_DIM)
      dynamics.to(device)

  return dynamics


def build_actor(
  cfg: SuperMimicRunnerCfg, wm: WorldModel, device: str
) -> nn.Module:
  """Actor sized by ``cfg``; the resolved task specs live on ``actor.task_specs``."""
  representation = wm.representation
  obs_dim = (
    representation.rep_state_dim
    if cfg.actor_obs == "rep_state"
    else representation.proprio_obs_dim(wm.num_actions)
  )
  actor_cls = MultiEncoderAE
  if cfg.exploratory_policy:
    from supermimic.tasks.exploratory_policy import ExploratoryActor, ExploratoryLegCorrection

    actor_cls = ExploratoryActor
  actor = actor_cls(
    obs_dim=obs_dim,
    action_dim=wm.num_actions,
    task_specs=resolve_task_specs(cfg.tasks, representation, wm.num_goals, device),
    slot_mix=cfg.slot_mix,
    latent_dim=cfg.latent_dim,
    hidden_dims=cfg.actor_hidden_dims,
    latent_bc_weight=cfg.latent_bc_weight,
    latent_prior_weight=cfg.latent_prior_weight,
    latent_prior_mode=cfg.latent_prior_mode,
    latent_prior_blend=cfg.latent_prior_blend,
    prior_hidden_dims=cfg.latent_prior_hidden_dims,
    history_length=cfg.history_length,
    terrain_obs_dim=TerrainObservation.num_features if cfg.terrain_inputs != "blind" else 0,
    use_root_waypoints=cfg.use_root_waypoints,
    zero_init_frame_suffix=4 if cfg.actor_obs == "proprio_pelvis" else 0,
  ).to(device)
  if cfg.depth_fusion != "none":
    actor.foot_depth_fusion = FootDepthFusion(cfg.depth_fusion, representation.fk.joint_names).to(device)
  if cfg.imagined_vision != "none" and cfg.flat_depth_arm != "aux":
    from supermimic.tasks.imagined_vision import LATENT_DIM
    with torch.random.fork_rng(devices=[]):
      width = actor.decoder[0].out_features if cfg.vision_hidden_fusion else wm.num_actions
      projection = nn.Linear(LATENT_DIM, width, bias=False).to(device)
      nn.init.zeros_(projection.weight)
      if cfg.vision_hidden_fusion:
        actor.visual_hidden = projection
      else:
        actor.visual_action = projection
  if cfg.exploratory_policy:
    if cfg.slot_mix.get("motion") != 1.0:
      raise ValueError("Exploratory leg correction requires motion goals for all slots")
    with torch.random.fork_rng(devices=[]):
      actor.exploratory_correction = ExploratoryLegCorrection(
        wm.dynamics, wm.sim_context.mean.numel(), cfg.history_length * obs_dim,
        actor.task_specs[0].goal_dim, actor.foot_depth_fusion.legs,
      ).to(device)
  if cfg.reference_residual_policy:
    return ReferenceResidualPolicy(
      actor,
      wm.dynamics.action_scale,
      wm.dynamics.action_offset,
      cfg.reference_residual_scale,
    ).to(device)
  return actor


def load_wandb_checkpoint(wandb_run_path: str, wm: WorldModel, device: str) -> None:
  """Warm-start ``wm`` from another W&B run's world-model bundle."""
  print(f"[INFO] Loading World Model from W&B: {wandb_run_path}")
  run = wandb.Api().run(wandb_run_path)
  wm.load_bundle(
    torch.load(download_model_dir(run) / "world_model.pt", map_location=device)
  )


class Ratio:
  def __init__(self, ratio: float) -> None:
    self._ratio = ratio
    self._prev: int | None = None

  def __call__(self, step: int) -> int:
    step = int(step)
    if self._ratio == 0:
      return 0
    if self._ratio < 0:
      return 1
    if self._prev is None:
      self._prev = step
      return 1
    repeats = int((step - self._prev) * self._ratio)
    self._prev += repeats / self._ratio
    return repeats


class BaseRunner[CfgT: BaseRunnerCfg]:
  """Base class with shared initialization for all runners.

  Handles: env dimension extraction, representation creation, world model
  setup, replay buffer, action manager, and logger. Subclasses implement
  ``_init_policy()`` for their specific policy setup.
  """

  cfg: CfgT

  def __init__(
    self,
    env,
    cfg: CfgT,
    task_id: str,
    registry_name: str | None = None,
    device: str = "cuda:0",
  ):
    self.env = env
    self.cfg = cfg
    self.task_id = task_id
    self.registry_name = registry_name
    self.device = device

    if cfg.exploratory_policy and any(
      getattr(cfg, field, None) is not None
      for field in ("init_model_dir", "init_depth_adapter", "wandb_run_path")
    ):
      raise ValueError("Exploratory training starts from scratch; omit pretrained weights")
    self._init_common()
    self._init_policy()
    self._load_initial_model()

    self.logger = Logger(
      run_name=cfg.run_name,
      num_envs=env.num_envs,
      max_episode_length=env.max_episode_length,
      device=device,
    )

  def _init_common(self) -> None:
    wm = build_world_model(self.cfg, self.env, self.device)
    self._wm = wm
    self._representation = wm.representation
    self._dynamics = wm.dynamics
    self._sim_context = wm.sim_context
    self._num_goals = wm.num_goals
    self._num_actions = wm.num_actions

    if self.cfg.wandb_run_path is not None:
      load_wandb_checkpoint(self.cfg.wandb_run_path, wm, self.device)

    self.action_manager = self.env.unwrapped.action_manager
    self.motion_cmd = self.env.unwrapped.command_manager.get_term("motion")
    self.motion = self.motion_cmd.motion
    self._captured_device_step: CapturedDeviceStep | None = None
    if self.cfg.cuda_graph_collection and self.device.startswith("cuda"):
      print("[INFO] Capturing explicit device collection graph")
      self._captured_device_step = CapturedDeviceStep(self.env.unwrapped)

    self.replay_buffer = ReplayBuffer(
      schema=self._buffer_schema(),
      buffer_size=self.cfg.buffer_size,
      num_envs=self.env.num_envs,
      device=self.device,
    )
    mirror_perm = None
    mirror_sign = None
    if self.cfg.mirror_augmentation and self.cfg.representation == "gencoord":
      mj_model = self.env.unwrapped.sim.mj_model
      joint_names = [
        mj_model.joint(i).name
        for i in range(mj_model.njnt)
        if mj_model.joint(i).type != 0
      ]
      perm, pairs = joint_mirror_permutation(joint_names)
      if len(perm) != self._num_actions:
        raise ValueError(
          f"Mirror joint count {len(perm)} does not match action count {self._num_actions}"
        )
      mirror_perm = torch.tensor(perm, device=self.device)
      mirror_sign = torch.tensor(joint_mirror_signs(joint_names), device=self.device)
      print(f"[INFO] Mirror augmentation enabled: {len(pairs)} joints")
    self.world_model_learner = WorldModelLearner(
      self._dynamics,
      self._representation,
      self.cfg.wm,
      device=self.device,
      mirror_perm=mirror_perm,
      mirror_sign=mirror_sign,
      mirror_context_slices={
        name: self._sim_context.find(name)
        for name in ("base_com", "encoder_bias")
      },
    )

    self.rough_reference = None
    self.depth_memory = None
    if self.cfg.depth_fusion != "none":
      sensor = self.env.unwrapped.scene["walk_depth"]
      self.depth_memory = DepthMemory(self.env.num_envs, self.device, self.env.unwrapped.step_dt, sensor.cfg.pattern)
      self.sim_depth = MeasuredPatch(wm.terrain_query.offsets)
      self.future_feet = FutureFeet(self.motion_cmd, cache_reference=self.cfg.cache_motion_reference)
      if self.cfg.rough_reference in ("camera", "oracle"):
        from supermimic.tasks.rough_reference import RoughFootReference

        self.rough_reference = RoughFootReference(self.future_feet, self.cfg.rough_reference, self._wm.terrain_query)
      self.imagination_depth = MeasuredPatch(wm.terrain_query.offsets)
      self._dynamics.terrain_query = self.imagination_depth
      self.world_model_learner.depth_patch = self.imagination_depth
    self._pending_norm_updates: list[tuple] = []
    self._sim_history: torch.Tensor | None = None
    # Keep only one finite simulator-return window. Storing every 4096-env
    # critic observation on GPU would grow without bound over a long run.
    self._sim_calibration_window = (
      SimulatorWindow(self.cfg.sim_calibration_horizon)
      if self.cfg.critic_variant == "sim-calibrated" and self.cfg.sim_calibration_weight > 0 else None
    )

  def _seed_sim_history(self) -> None:
    """Seed the real-sim obs-history ring with the noised current sensor."""
    if self.cfg.history_length == 1:
      return
    obs = self.env.get_observations()
    seed = self._representation.add_proprio_noise(self._sim_proprio(obs))
    self._sim_history = seed.unsqueeze(1).repeat(1, self.cfg.history_length, 1)

  def _sim_proprio(self, obs) -> torch.Tensor:
    sensor = obs["actor"].to(self.device)
    if self.cfg.actor_obs == "proprio_pelvis":
      rep = self._representation.represent(obs["full_state"].to(self.device))
      sensor = self._representation.append_pelvis_sensor(sensor, rep)
    return sensor

  def _collection_history(self, sensor: torch.Tensor) -> torch.Tensor:
    """The ``(B, history_length, sensor_dim)`` window for a real-sim actor step.
    history_length > 1 needs ``_seed_sim_history()`` first."""
    if self.cfg.history_length == 1:
      return sensor.unsqueeze(1)
    assert self._sim_history is not None
    return self._sim_history

  def _advance_sim_history(self, next_actor: torch.Tensor, dones: torch.Tensor) -> None:
    """Append the noised next sensor; rows whose episode just reset repeat that
    single realization, matching the warm-start padding."""
    if self.cfg.history_length == 1:
      return
    assert self._sim_history is not None
    next_sensor = self._representation.add_proprio_noise(next_actor)
    shifted = torch.cat([self._sim_history[:, 1:], next_sensor.unsqueeze(1)], dim=1)
    reset = dones.bool().view(-1, 1, 1)
    self._sim_history = torch.where(reset, next_sensor.unsqueeze(1), shifted)

  def _policy_input_dims(self) -> tuple[int, int]:
    """Compute actor and critic input dimensions from the representation."""
    actor_dim = self._representation.actor_obs_dim(
      self._num_actions, self._num_goals, self.cfg.history_length
    )
    critic_dim = (
      self._representation.rep_state_dim
      + self._num_goals
      + self._sim_context.output_dim
    )
    if self._wm.terrain_query is not None:
      critic_dim += TerrainObservation.num_features
    return actor_dim, critic_dim

  def _build_mlp(
    self,
    name: str,
    input_dim: int,
    output_dim: int,
    hidden_dims: tuple[int, ...],
    **kwargs: object,
  ) -> nn.Module:
    """Build an MLPModel with input obs normalization."""
    obs = TensorDict(
      {name: torch.zeros(1, input_dim, device=self.device)},
      batch_size=[1],
      device=self.device,
    )
    return MLPModel(
      obs=obs,
      obs_groups={name: [name]},
      obs_set=name,
      output_dim=output_dim,
      hidden_dims=hidden_dims,
      obs_normalization=True,
      **kwargs,
    ).to(self.device)

  def _create_wm_env(self, batch_size: int) -> MotionTrackingEnv:
    """Create a :class:`MotionTrackingEnv` bound to this runner's world model and buffer."""
    return MotionTrackingEnv(
      dynamics=self._dynamics,
      representation=self._representation,
      env=self.env,
      batch_size=batch_size,
      replay_buffer=self.replay_buffer,
      history_length=self.cfg.history_length,
      termination_softness=self.cfg.termination_softness,
      device=self.device,
    )

  @property
  def _stores_actor_obs(self) -> bool:
    """The buffer carries the real sensor only for its sole reader, the
    history warm-start (``WorldModelEnv.sample_initial_states``)."""
    return (
      self._representation.actor_obs_mode in ("proprio", "proprio_pelvis") and self.cfg.history_length > 1
    )

  def _buffer_schema(self) -> dict[str, FieldSpec]:
    """Override to customize the replay buffer schema (e.g. extra fields)."""
    schema = {
      "state": FieldSpec(self._representation.full_state_dim),
      "action": FieldSpec(self._num_actions),
      "prev_action": FieldSpec(self._num_actions),
      "motion_time": FieldSpec(dtype=torch.long),
      "terminated": FieldSpec(dtype=torch.bool),
      "truncated": FieldSpec(dtype=torch.bool),
    }
    if getattr(self.cfg, "depth_fusion", "none") != "none":
      if self.cfg.imagined_vision != "none":
        from supermimic.tasks.imagined_vision import PIXELS
        if self.cfg.camera_profile == "instinct":
          schema["camera_pixels"] = FieldSpec(576, torch.float16)
          schema["camera_clean"] = FieldSpec(576, torch.float16)
          schema["camera_env"] = FieldSpec(dtype=torch.long)
        else:
          schema["camera_pixels"] = FieldSpec(PIXELS, torch.uint8)
      schema["depth_image"] = FieldSpec(2 * 25 * 25, torch.float16)
      schema["depth_origin"] = FieldSpec(6)
    if self._stores_actor_obs:
      schema["actor_obs"] = FieldSpec(
        self._representation.proprio_obs_dim(self._num_actions)
      )
    schema["sim_ctx"] = FieldSpec(self._sim_context.output_dim)
    return schema

  def _init_policy(self) -> None:
    """Subclasses implement this to create their policy learner."""
    raise NotImplementedError

  def _load_initial_model(self) -> None:
    if self.cfg.init_model_dir is None:
      return
    model_dir = Path(self.cfg.init_model_dir).expanduser()
    required = [model_dir / "actor.pt", model_dir / "world_model.pt", model_dir / "critic.pt"]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
      raise FileNotFoundError(f"Warm-start checkpoint is missing: {missing}")
    actor = self.policy_learner.actor
    actor_state, wm_state, critic_state = [
      torch.load(path, map_location=self.device, weights_only=True) for path in required
    ]
    critics = getattr(self.policy_learner, "critics", None)
    if critics is None:
      critics = getattr(self.policy_learner, "critic", None)
    assert critics is not None
    if self.cfg.terrain_height:
      # Only the three known input projections may grow when transferring a flat policy.
      if self.cfg.terrain_inputs != "blind":
        key = "actor.decoder.0.weight" if self.cfg.reference_residual_policy else "decoder.0.weight"
        widths = (4, TerrainObservation.num_features + 4) if self.cfg.use_root_waypoints else (TerrainObservation.num_features,)
        extend_terrain_projection(actor_state, actor, key, widths)
      if self.cfg.terrain_inputs == "actor-world":
        extend_terrain_projection(wm_state["dynamics"], self._dynamics, "mlp.0.weight")
        if self._dynamics.residual_mlp is not None:
          extend_terrain_projection(wm_state["dynamics"], self._dynamics, "residual_mlp.0.weight")
      for key in critics.state_dict():
        if key == "0.weight" or key.endswith(".0.weight"):
          extend_terrain_projection(critic_state, critics, key)
    if self.cfg.init_depth_adapter:
      bundle = torch.load(self.cfg.init_depth_adapter, map_location=self.device, weights_only=True)
      if (bundle["mode"] != self.cfg.depth_fusion or bundle["joint_names"] != list(self.motion.fk.joint_names)
          or bundle["base_sha256"] != file_hash(required[0])
          or any(k.startswith("foot_depth_fusion.") for k in actor_state)):
        raise ValueError("Depth adapter must match the base Actor, joint order and configured fusion")
      actor_state.update({"foot_depth_fusion." + k: v for k, v in bundle["state_dict"].items()})
    # Transfer the verified dual-head baseline into a new visual branch. Strict loading
    # still checks every existing tensor and rejects partial visual checkpoints.
    if self.cfg.imagined_vision != "none":
      source_cfg = json.loads((model_dir / "run_manifest.json").read_text())["runner_cfg"]
      source_mode = source_cfg.get("imagined_vision", "none")
      if source_mode == "none":
        from_flat = (source_cfg["depth_fusion"] == "none" and source_cfg["terrain_inputs"] == "blind"
                     and source_cfg["terrain_height"] == 0 and self.cfg.depth_fusion == "concat")
        for field in ("shared_head_width", "residual_correction", "residual_shared_trunk",
                      "use_root_waypoints", "latent_prior_weight",
                      "latent_prior_blend", "sim_calibration_weight", "critic_variant"):
          if source_cfg[field] != getattr(self.cfg, field):
            raise ValueError(f"Visual transfer disagrees with source checkpoint on {field}")
        if from_flat:
          if not self.cfg.init_depth_adapter:
            if any(k.startswith("foot_depth_fusion.") for k in actor_state):
              raise ValueError("Flat Actor unexpectedly contains a depth adapter")
            # The modulator's final weight and bias start at zero, preserving base actions.
            actor_state.update({"foot_depth_fusion." + k: v for k, v in actor.foot_depth_fusion.state_dict().items()})
        elif source_cfg["depth_fusion"] != self.cfg.depth_fusion:
          raise ValueError("Visual transfer requires compatible depth fusion")
        if "visual_action.weight" in actor_state or any(k.startswith("vision.") for k in wm_state["dynamics"]):
          raise ValueError("Unexpected vision parameters in baseline checkpoint")
        projection = "visual_hidden" if self.cfg.vision_hidden_fusion else "visual_action"
        actor_state[projection + ".weight"] = torch.zeros_like(getattr(actor, projection).weight)
        wm_state["dynamics"] = {**wm_state["dynamics"], **{
          "vision." + k: v for k, v in self._dynamics.vision.state_dict().items()
        }}
      elif source_mode != self.cfg.imagined_vision:
        raise ValueError(f"Cannot initialize {self.cfg.imagined_vision} vision from {source_mode}")
    actor.load_state_dict(actor_state, strict=True)
    self._wm.load_bundle(wm_state, initialize_new_heads=True)
    critics.load_state_dict(critic_state, strict=True)
    print(f"[INFO] Warm-started actor, world model, and critic from {model_dir}")

  def _step_and_store(
    self,
    actions: torch.Tensor,
    curr_states: torch.Tensor,
    actor_td: TensorDict | None = None,
    extra_fields: dict[str, torch.Tensor] | None = None,
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict[str, object]]:
    """Step the env and write the transition to the replay buffer.

    When given, ``actor_td`` is queued for the actor-normalizer update.
    """
    motion_cmd = self.env.unwrapped.command_manager.get_term("motion")
    motion_times = motion_cmd.time_steps.clone()

    raw_actions = actions.detach().clone()
    prev_action = self.action_manager.action.clone()

    if self._captured_device_step is None:
      next_obs, rewards, dones, extras = self.env.step(actions)
    else:
      rewards, terminated, truncated, _ = self._captured_device_step(actions)
      next_obs = self.env.get_observations()
      dones = terminated | truncated
      extras = {"time_outs": truncated}

    truncated = extras.get(
      "time_outs",
      torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.device),
    )
    terminated = dones.bool() & ~truncated

    fields: dict[str, torch.Tensor] = {
      "state": curr_states,
      "action": raw_actions,
      "prev_action": prev_action,
      "motion_time": motion_times,
      "terminated": terminated,
      "truncated": truncated,
    }
    if extra_fields:
      fields.update(extra_fields)
    self.replay_buffer.insert(TensorDict(fields, batch_size=[self.env.num_envs]))

    if actor_td is not None:
      self._pending_norm_updates.append(
        (
          curr_states.clone(),
          raw_actions.clone(),
          actor_td.detach().clone(),
        )
      )
    return next_obs, rewards, dones, extras

  def _flush_normalization(self) -> None:
    """Apply queued normalizer updates. Call outside ``inference_mode()``."""
    if not self._pending_norm_updates:
      return
    states, actions, actor_inputs = zip(*self._pending_norm_updates, strict=True)
    self.world_model_learner.update_normalization(torch.cat(states), torch.cat(actions))
    self._update_actor_normalization(actor_inputs)
    self._pending_norm_updates.clear()

  def _update_actor_normalization(self, actor_inputs: tuple[TensorDict, ...]) -> None:
    """Subclasses override to update the actor obs normalizer."""
    raise NotImplementedError

  def _create_log_dir(self, *extra_parts: str) -> Path:
    """Create a labelled run directory and write its immutable manifest.

    Timestamp-only directories made it too easy to confuse official, twin,
    and calibration runs after copying results between machines.  Keep the
    timestamp for uniqueness, but put the explicit run label before it and
    record the complete launch metadata alongside TensorBoard/checkpoint
    files.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    raw_label = self.cfg.run_name or self._default_run_label()
    label = re.sub(r"[^A-Za-z0-9_.-]+", "-", raw_label).strip("-._")
    label = label[:160] or "unnamed-experiment"
    log_dir = Path("logs", self.task_id, label, *extra_parts, timestamp)
    log_dir.mkdir(parents=True, exist_ok=True)
    self.logger.set_log_dir(str(log_dir))
    print(f"[INFO] Logging to {log_dir}")
    manifest = {
      "task_id": self.task_id,
      "run_name": self.cfg.run_name,
      "run_label": label,
      "critic_variant": getattr(self.cfg, "critic_variant", None),
      "twin_actor_aggregation": getattr(self.cfg, "twin_actor_aggregation", None),
      "twin_aggregation_kappa": getattr(self.cfg, "twin_aggregation_kappa", None),
      "max_iterations": getattr(self.cfg, "max_iterations", None),
      "num_envs": self.env.num_envs,
      "device": self.device,
      "representation": getattr(self.cfg, "representation", None),
      "runner_cfg": asdict(self.cfg),
      "actor_obs": getattr(self.cfg, "actor_obs", None),
      "init_model_dir": getattr(self.cfg, "init_model_dir", None),
      "created_at": datetime.now().astimezone().isoformat(),
      "command": shlex.join(sys.argv),
    }
    if manifest["critic_variant"] == "sim-calibrated":
      manifest["imagined_rollouts_per_policy_update_batch"] = 1 if self.cfg.sim_calibration_weight == 0 else 2
    if self.cfg.keep_iteration_checkpoints or getattr(self.cfg, "depth_fusion", "none") != "none":
      manifest["motion_files"] = self.motion_cmd.cfg.motion_file
      manifest["seed"] = self.env.cfg.seed
      manifest["base_sha256"] = {name: file_hash(Path(self.cfg.init_model_dir) / name)
                                 for name in ("actor.pt", "world_model.pt", "critic.pt")} if self.cfg.init_model_dir else None
      manifest["adapter_sha256"] = file_hash(Path(self.cfg.init_depth_adapter)) if self.cfg.init_depth_adapter else None
    (log_dir / "run_manifest.json").write_text(
      json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
      encoding="utf-8",
    )
    print(f"[INFO] Run manifest: {log_dir / 'run_manifest.json'}")
    return log_dir

  def _default_run_label(self) -> str:
    """Build a useful label when a caller did not provide ``run_name``."""
    variant = getattr(self.cfg, "critic_variant", "unknown")
    aggregation = getattr(self.cfg, "twin_actor_aggregation", None)
    label = f"{self.task_id}-{variant}"
    if variant == "twin" and aggregation:
      label += f"-{aggregation}"
    max_iterations = getattr(self.cfg, "max_iterations", None)
    if max_iterations is not None:
      label += f"-{max_iterations}it"
    return label

  def _cleanup(self) -> None:
    """Close environment and TensorBoard writer."""
    env_close_fn = getattr(self.env, "close", None)
    if env_close_fn:
      env_close_fn()
    self.logger.close()


class SuperMimicRunner(BaseRunner[SuperMimicRunnerCfg]):
  """Trains WM + multi-encoder actor end-to-end via BPTT/AC.

  Slots are contiguous blocks of the env batch; each block routes through its
  task's encoder. Motion-tracking reward is the only reward path; tasks differ
  only in what goal modality their encoder consumes.
  """

  def _init_policy(self) -> None:
    actor = build_actor(self.cfg, self._wm, self.device)
    self._active_task_specs = [
      ts for ts in actor.task_specs if self.cfg.slot_mix.get(ts.name, 0.0) > 0.0
    ]

    print("[INFO] Sim slot ranges:")
    for ts, (lo, hi) in zip(
      actor.task_specs, actor.slot_ranges(self.env.num_envs), strict=True
    ):
      print(f"  {ts.name}: [{lo}, {hi}) — goal_dim={ts.goal_dim}")
    _, critic_input_dim = self._policy_input_dims()
    critic1 = build_mlp(
      critic_input_dim,
      self.cfg.critic_hidden_dims,
      output_dim=1,
    ).to(self.device)
    critic2 = None
    if self.cfg.critic_variant == "twin":
      critic2 = build_mlp(
        critic_input_dim,
        self.cfg.critic_hidden_dims,
        output_dim=1,
      ).to(self.device)

    policy_cfg = self.cfg.policy

    self.wm_env = MultiTaskWorldModelEnv(
      dynamics=self._dynamics,
      representation=self._representation,
      env=self.env,
      batch_size=policy_cfg.batch_size,
      replay_buffer=self.replay_buffer,
      task_specs=self._active_task_specs,
      terrain_query=self._wm.terrain_query,
      actor_sees_terrain=self.cfg.terrain_inputs != "blind",
      use_root_waypoints=self.cfg.use_root_waypoints,
      vision=self._dynamics.vision,
      history_length=self.cfg.history_length,
      termination_softness=self.cfg.termination_softness,
      device=self.device,
    )
    if self.cfg.depth_fusion != "none":
      self.wm_env.terrain_query = self.imagination_depth
      self.wm_env.future_feet = self.future_feet
      self.wm_env.rough_reference = self.rough_reference
      if self.cfg.cache_motion_reference:
        self.wm_env.reference_body_state = self.future_feet.body_state
    self.wm_env.exploratory_policy = self.cfg.exploratory_policy
    self.wm_env.hold_imagined_vision = self.cfg.hold_imagined_vision
    if self.cfg.imagined_vision == "render":
      from supermimic.tasks.imagined_vision import ImaginedCamera
      if self.cfg.camera_profile == "instinct":
        from supermimic.tasks.instinct_camera import TorsoRenderer
        self.wm_env.imagined_camera = TorsoRenderer(self.env.unwrapped, policy_cfg.batch_size, self.device)
      else:
        self.wm_env.imagined_camera = ImaginedCamera(self.env, self.device, policy_cfg.batch_size)
    if (
      (self.cfg.imagined_vision != "none" or self.cfg.flat_depth_arm is not None)
      and self.cfg.representation == "gencoord"
      and torch.device(self.device).type == "cuda"
      and (os.getenv("SUPERMIMIC_DISABLE_COMPILE") == "1" or os.getenv("TORCH_COMPILE_DISABLE") == "1")
    ):
      from supermimic.utils.warp_fk import WarpForwardKinematics
      self._representation.fk = WarpForwardKinematics(self._representation.fk)
      print("[INFO] Eager visual rollout uses fused G1 forward kinematics and its input adjoint")
    if torch.cuda.is_available() and os.getenv("SUPERMIMIC_DISABLE_COMPILE") != "1":
      self.wm_env.step = torch.compile(self.wm_env.step)
      self.wm_env.reset = torch.compile(self.wm_env.reset)

    self._configure_reset_sampling()

    if isinstance(policy_cfg, ActorCriticPolicyLearnerCfg):
      if self.cfg.actor_microbatch_size is not None and (
        self.cfg.critic_variant != "sim-calibrated"
        or self.cfg.slot_mix.get("motion") != 1.0 or self.cfg.actor_microbatch_size < 1
      ):
        raise ValueError("Actor microbatching supports motion-only sim-calibrated runs")
      if self.cfg.critic_variant in {"official", "sim-calibrated", "imagined"}:
        learner_cls = (
          SimulatorCalibratedActorCriticLearner
          if self.cfg.critic_variant == "sim-calibrated"
          else ActorCriticPolicyLearner
        )
        learner_kwargs = {}
        if self.cfg.critic_variant == "imagined":
          learner_cls = ImaginedCriticLearner
          learner_kwargs["critic_epochs"] = self.cfg.critic_epochs
        if self.cfg.critic_variant == "sim-calibrated":
          learner_kwargs["sim_calibration_weight"] = self.cfg.sim_calibration_weight
          learner_kwargs["actor_microbatch_size"] = self.cfg.actor_microbatch_size
          learner_kwargs["sim_lambda"] = self.cfg.sim_calibration_lambda
          learner_kwargs["sim_calibration_epochs"] = self.cfg.sim_calibration_epochs
          learner_kwargs["sim_calibration_horizon"] = self.cfg.sim_calibration_horizon
          if self.cfg.sim_calibration_weight > 0:
            learner_kwargs["sim_calibration_batch_size"] = policy_cfg.batch_size
            learner_kwargs["sim_critic_input_dim"] = critic_input_dim
        self.policy_learner = learner_cls(
          actor, critic1, self.wm_env, policy_cfg, device=self.device, **learner_kwargs
        )
      else:
        assert critic2 is not None
        self.policy_learner = TwinActorCriticPolicyLearner(
          actor,
          critic1,
          critic2,
          self.wm_env,
          policy_cfg,
          device=self.device,
          actor_aggregation=self.cfg.twin_actor_aggregation,
          aggregation_kappa=self.cfg.twin_aggregation_kappa,
        )
    else:
      self.policy_learner = BpttPolicyLearner(
        actor, self.wm_env, policy_cfg, device=self.device
      )
    if self.cfg.ema_decay:
      if not 0.0 < self.cfg.ema_decay < 1.0:
        raise ValueError("ema_decay must be in (0, 1) when enabled")
      self._ema_actor_state = {
        name: value.detach().clone()
        for name, value in self.policy_learner.actor.state_dict().items()
      }
    else:
      self._ema_actor_state = None

  def _update_ema_actor(self) -> None:
    if self._ema_actor_state is None:
      return
    decay = self.cfg.ema_decay
    for name, value in self.policy_learner.actor.state_dict().items():
      self._ema_actor_state[name].mul_(decay).add_(value.detach(), alpha=1.0 - decay)

  def _build_sim_obs_td(
    self,
    rep_state: torch.Tensor,
    aux_state: torch.Tensor,
    sim_actor_obs: torch.Tensor,
    motion_times: torch.Tensor,
    sim_ctx: torch.Tensor,
  ) -> TensorDict:
    proprio = self.cfg.actor_obs in ("proprio", "proprio_pelvis")
    sensor = self._representation.compute_actor_sensor(
      rep_state,
      sim_ctx,
      aux_state=aux_state,
      sim_actor_obs=sim_actor_obs if proprio else None,
      noisy=proprio and self.cfg.history_length == 1,
    )
    goals = {
      ts.name: ts.extract_training_goal(self.motion, motion_times, aux_state)
      for ts in self._active_task_specs
    }
    obs = build_actor_obs_td(goals, self._collection_history(sensor))
    if self.cfg.terrain_inputs != "blind":
      if self.cfg.depth_fusion == "none":
        obs["terrain"] = self._wm.terrain_query.features(aux_state)
      else:
        camera = self.env.unwrapped.scene["walk_depth"]
        if self.cfg.camera_profile == "instinct":
          noisy, self._camera_clean = camera.observe(self.depth_memory, aux_state, terrain_only=self.cfg.rough_reference != "off")
          self._camera_pixels = noisy
        else:
          data = self.env.unwrapped.scene["walk_depth"].data
          ranges = data.distances
          noisy = torch.where(ranges > 0, ranges + .005 * torch.randn_like(ranges), ranges)
          noisy = noisy.masked_fill(torch.rand_like(ranges) < .15, -1)
          self.depth_memory.update(noisy, data.pos_w, data.quat_w)
        if self._dynamics.vision is not None:
          obs["camera_latent"] = self._dynamics.vision.encode(noisy).detach()
        self.sim_depth.bind(*self.sim_depth.capture(self.depth_memory))
        obs["terrain"] = self.sim_depth.features(aux_state)
        obs["depth_tokens"] = self.sim_depth.tokens(aux_state)
        if self.rough_reference is None:
          obs["future_feet"] = self.future_feet(motion_times)
        else:
          future, now, after = self.rough_reference.targets(motion_times, aux_state, self.sim_depth)
          obs["future_feet"] = future
          self.motion_cmd.rough_ankle_targets = (
            self.rough_reference.body_indices, now, (after - now) / self.env.unwrapped.step_dt
          )
    if self.cfg.exploratory_policy:
      from supermimic.tasks.exploratory_policy import add_exploration_observations

      add_exploration_observations(obs, rep_state, aux_state, self.sim_depth, self.motion,
                                   motion_times, self.env.unwrapped.scene.env_origins)
    if self.cfg.use_root_waypoints:
      full_goal, _ = self._representation.compute_wm_goal(self.motion, motion_times, aux_state)
      obs["root_waypoints"] = root_waypoints(full_goal)
    return obs

  def _build_critic_obs(
    self,
    rep_state: torch.Tensor,
    aux_state: torch.Tensor,
    motion_times: torch.Tensor,
    sim_ctx: torch.Tensor,
  ) -> torch.Tensor:
    """Build the same privileged critic layout used by imagined rollouts.

    The simulator's native ``obs["critic"]`` is a separate 286-D observation
    and cannot be fed to the 771-D world-model critic.  Calibration must use
    the representation state, WM goal window, and simulator context in the
    exact order used by :meth:`WorldModelEnv._critic_obs`.
    """
    wm_goal, _ = self._representation.compute_wm_goal(
      self.motion, motion_times, aux_state
    )
    parts = [rep_state, wm_goal, sim_ctx]
    if self._wm.terrain_query is not None:
      parts.append(self._wm.terrain_query.features(aux_state))
    return torch.cat(parts, dim=-1)

  def _configure_reset_sampling(self) -> None:
    self._sampler: ReturnSampler | None = None
    env_mode = self.motion_cmd.cfg.sampling_mode
    expected = (
      "external" if self.cfg.sampling_mode == "return" else self.cfg.sampling_mode
    )
    if env_mode != expected:
      raise RuntimeError(
        f"runner sampling_mode='{self.cfg.sampling_mode}' needs the motion command "
        f"in '{expected}' mode but the env was built with '{env_mode}'; resolve it "
        "into the env cfg before env creation ('external' also needs an mjlab with "
        "MotionCommand external-mode support)"
      )
    if self.cfg.sampling_mode != "return":
      return
    self._sampler = ReturnSampler(
      cfg=self.cfg.return_sampler,
      bin_count=self.motion_cmd.bin_count,
      frame_count=self.motion.time_step_total,
      num_envs=self.env.num_envs,
      max_step_reward=self.wm_env.max_step_reward,
      device=self.device,
    )

  def step(self) -> int:
    with torch.inference_mode():
      obs = self.env.get_observations()
      curr_states = obs["full_state"].to(self.device)
      sim_actor_obs = obs["actor"].to(self.device)

      # Pre-step frames; env.step() advances time_steps in place.
      motion_times = self.motion_cmd.time_steps.to(self.device).clone()

      rep_state = self._representation.represent(curr_states)
      aux_state = self._representation.extract_aux_state(curr_states)
      sim_ctx = self._sim_context.read(self.env.unwrapped)
      actor_td = self._build_sim_obs_td(
        rep_state, aux_state, sim_actor_obs, motion_times, sim_ctx
      )
      window = self._sim_calibration_window
      if window is not None:
        critic_obs = self._build_critic_obs(
          rep_state, aux_state, motion_times, sim_ctx
        ).detach()

      actions = self.policy_learner.actor(actor_td)
      actions = actions + torch.randn_like(actions) * self.policy_learner.cfg.noise

      extra_fields = {"sim_ctx": sim_ctx}
      if self.depth_memory is not None:
        extra_fields["depth_image"] = self.sim_depth.image.flatten(1).to(torch.float16)
        extra_fields["depth_origin"] = self.sim_depth.origin
        if self._dynamics.vision is not None:
          from supermimic.tasks.imagined_vision import pack_depth
          if self.cfg.camera_profile == "instinct":
            extra_fields.update(camera_pixels=self._camera_pixels.half(), camera_clean=self._camera_clean.half(),
                                camera_env=torch.arange(len(curr_states),device=self.device))
          else:
            extra_fields["camera_pixels"] = pack_depth(self.env.unwrapped.scene["walk_depth"].data.distances)
      if self._stores_actor_obs:
        extra_fields["actor_obs"] = self._representation.append_pelvis_sensor(sim_actor_obs, rep_state)

      next_obs, rewards, dones, extras = self._step_and_store(
        actions,
        curr_states,
        actor_td=actor_td,
        extra_fields=extra_fields,
      )
      terminated = self.env.unwrapped.termination_manager.terminated
      manager = self.env.unwrapped.termination_manager
      truncated = manager.time_outs.to(self.device, torch.bool)
      if window is not None:
        next_full_state = next_obs["full_state"].to(self.device)
        next_rep_state = self._representation.represent(next_full_state)
        next_aux_state = self._representation.extract_aux_state(next_full_state)
        next_sim_ctx = self._sim_context.read(self.env.unwrapped)
        next_critic_obs = self._build_critic_obs(
          next_rep_state,
          next_aux_state,
          self.motion_cmd.time_steps.to(self.device),
          next_sim_ctx,
        ).detach()
        window.append(
          critic_obs, next_critic_obs, rewards, dones, terminated, manager.get_term("motion_end")
        )
      if self.depth_memory is not None:
        self.depth_memory.reset(dones.bool())
      self._advance_sim_history(self._sim_proprio(next_obs), dones)
      self.logger.process_env_step(
        rewards, dones.bool() if self.cfg.critic_variant in {"sim-calibrated", "imagined"} else terminated, extras
      )
      if self.cfg.failure_priority:
        self.replay_buffer.update_failure_priority(
          terminated.to(self.device, torch.bool) & ~truncated,
          decay=self.cfg.failure_priority_decay,
          boost=self.cfg.failure_priority_boost,
        )

      if self._sampler is not None:
        # A failure on a step that also times out counts as the time-out.
        clip_end = manager.get_term("motion_end").to(self.device, torch.bool)
        weights = self._sampler.record(
          motion_times,
          rewards,
          terminated.to(self.device, torch.bool) & ~truncated,
          clip_end,
          truncated & ~clip_end,
        )
        if weights is not None:
          self.motion_cmd.set_sampling_distribution(weights)

    self._flush_normalization()
    return self.env.num_envs

  def _update_actor_normalization(self, actor_inputs: tuple[TensorDict, ...]) -> None:
    self.policy_learner.actor.train()
    for actor_td in actor_inputs:
      self.policy_learner.actor.update_normalization(actor_td)

  def run(self) -> None:
    log_dir = self._create_log_dir()
    print(f"[INFO] TensorBoard logs: {log_dir}")

    stages = dict(self.cfg.terrain_curriculum)
    if stages:
      from supermimic.tasks.terrain_reset import TerrainHeightSchedule

      terrain_schedule = TerrainHeightSchedule(self.env.unwrapped.sim, self.motion_cmd, self._wm.terrain_query)
      terrain_schedule.apply(stages[0])
    self.env.reset()
    self._seed_sim_history()

    print(f"[INFO] Starting training loop for {self.cfg.max_iterations} iterations...")

    should_train = Ratio(
      self.env.num_envs
      / self.cfg.wm.num_batches
      / self.cfg.wm.batch_size
      / self.cfg.wm.horizon
      * self.cfg.replay_ratio
    )

    num_collected_steps = 0
    start_time = time.time()
    wm_learn_time = 0.0
    policy_learn_time = 0.0
    loss_dict: dict[str, torch.Tensor] = {}
    log_count = 0
    for step in range(self.cfg.max_iterations):
      if step in stages:
        print(f"[INFO] Terrain stage at {step}: scale={stages[step]}", flush=True)
        if step > 0:
          terrain_schedule.apply(stages[step])
          with torch.inference_mode():
            self.env.reset()
            self.depth_memory.reset(torch.ones(self.env.num_envs, dtype=torch.bool, device=self.device))
          self.replay_buffer.clear()
          self.logger.cur_reward_sum.zero_()
          self.logger.cur_episode_length.zero_()
          self._seed_sim_history()
      if self.cfg.max_iteration_compute_seconds:
        torch.cuda.synchronize(self.device)
        iteration_started = time.perf_counter()
      num_collected_steps += self.step()

      for _ in range(should_train(step)):
        if self.replay_buffer.num_transitions < self.cfg.wm.horizon:
          continue

        data = (
          self.replay_buffer.sample(self.cfg.wm.horizon, self.cfg.wm.batch_size)
          for _ in range(self.cfg.wm.num_batches)
        )

        start_wm_time = time.time()
        wm_logs = self.world_model_learner.update(data)
        wm_learn_time += time.time() - start_wm_time

        start_policy_time = time.time()
        window = self._sim_calibration_window
        if window is not None:
          self.policy_learner.clear_simulator_batch()
          if step % self.cfg.sim_calibration_interval == 0 and window.full:
            self.policy_learner.set_simulator_batch(*window.batch())
        policy_logs = self.policy_learner.update()
        self._update_ema_actor()
        policy_learn_time += time.time() - start_policy_time

        if self.cfg.shared_head_width:
          metrics = torch.stack([v.reshape(()) for v in (*wm_logs.values(), *policy_logs.values())])
          if not metrics.isfinite().all().item():
            raise FloatingPointError(f"Non-finite training metrics at iteration {step + 1}")
        loss_dict.update(wm_logs)
        loss_dict.update(policy_logs)

      if self.cfg.max_iteration_compute_seconds:
        torch.cuda.synchronize(self.device)
        seconds = time.perf_counter() - iteration_started
        with open("iteration-seconds.tsv", "a") as timing:
          print(step + 1, seconds, sep="\t", file=timing)
        if step >= 64 and seconds > self.cfg.max_iteration_compute_seconds:
          raise RuntimeError(f"Iteration {step + 1} compute time exceeded limit: {seconds:.3f}s")
      if step % self.cfg.log_interval == 0:
        elapsed_time = time.time() - start_time
        total_train_time = wm_learn_time + policy_learn_time
        collect_time = elapsed_time - total_train_time

        self.logger.log(
          it=step,
          total_it=self.cfg.max_iterations,
          collect_time=collect_time,
          wm_learn_time=wm_learn_time,
          policy_learn_time=policy_learn_time,
          loss_dict=loss_dict,
          num_collected_steps=num_collected_steps,
        )

        log_count += 1
        start_time = time.time()
        wm_learn_time = 0
        policy_learn_time = 0
        num_collected_steps = 0

      if (
        step + 1
      ) % self.cfg.save_interval == 0 or step + 1 == self.cfg.max_iterations:
        # The previous version must be logged before its files are overwritten.
        save_dir = log_dir
        if self.cfg.keep_iteration_checkpoints or self.cfg.depth_fusion != "none":
          checkpoints = log_dir / "checkpoints"
          save_dir = checkpoints / f".writing-{step + 1:06d}"
          save_dir.mkdir(parents=True)
          manifest = json.loads((log_dir / "run_manifest.json").read_text())
          manifest["iteration"] = step + 1
          (save_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        world_model_path = str(save_dir / "world_model.pt")
        actor_path = str(save_dir / "actor.pt")
        torch.save(self._wm.bundle(), world_model_path)
        torch.save(self.policy_learner.actor.state_dict(), actor_path)
        checkpoint_files = [world_model_path, actor_path]
        if self._ema_actor_state is not None:
          ema_actor_path = str(save_dir / "ema_actor.pt")
          torch.save(self._ema_actor_state, ema_actor_path)
          checkpoint_files.append(ema_actor_path)
        critics = getattr(self.policy_learner, "critics", None)
        if critics is None:
          critics = getattr(self.policy_learner, "critic", None)
        if critics is not None:
          critic_path = str(save_dir / "critic.pt")
          torch.save(critics.state_dict(), critic_path)
          checkpoint_files.append(critic_path)
        # Skip ONNX export on huge datasets.
        if (
          self._representation.actor_obs_mode == "proprio"
          and self.cfg.depth_fusion == "none"
          and self.motion.time_step_total <= 15_000
        ):
          checkpoint_files += export_actor_as_onnx(
            actor=self.policy_learner.actor,
            env=self.env.unwrapped,
            path=str(log_dir),
            run_name=self.cfg.run_name or self.task_id,
            term_widths=self._representation.proprio_term_widths(self._num_actions),
          )
        if save_dir != log_dir:
          saved = save_dir.rename(checkpoints / f"iter-{step + 1:06d}")
          link = log_dir / ".next-checkpoint"
          link.symlink_to(saved.relative_to(log_dir), target_is_directory=True)
          link.replace(log_dir / "latest")
          checkpoint_files = [str(saved / Path(f).name) for f in checkpoint_files]
        print(f"[INFO] Saved checkpoint: {', '.join(checkpoint_files)}")

    self._cleanup()
