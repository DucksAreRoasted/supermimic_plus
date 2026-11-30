"""Exploration probe: rank swing-leg actions with a frozen WM and check them in MuJoCo.

Run with SUPERMIMIC_DISABLE_COMPILE=1 TORCH_COMPILE_DISABLE=1. Each candidate
executes the same nominal open-loop sequence plus its own short correction.
The real terrain query is used exclusively for scoring realized outcomes.
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from eval_walk_terrain import checkpoint_config
from scipy.spatial import ConvexHull
from tensordict import TensorDict
from torch.nn import functional as F
from train_g1_dual_head_depth import ROOT, SuperMimicRunner, create_env, load_env_cfg

from supermimic.tasks.foot_depth_actor import file_hash
from supermimic.tasks.instinct_camera import OFFSET, ROTATION
from supermimic.tasks.walk_terrain import TerrainObservation

NAMES = ("jumps1_subject1", "fallAndGetUp2_subject2")
CANDIDATES = ("unmodified", "knee_flex", "ankle_dorsiflex")
HORIZONS = (4, 8, 12)


def array(tensor):
  return tensor.detach().cpu().numpy()


class Geometry:
  def __init__(self, sim):
    self.model = sim.sim.mj_model
    self.data = mujoco.MjData(self.model)
    robot = sim.scene["robot"]
    self.free = array(robot.indexing.free_joint_q_adr)
    self.joints = array(robot.indexing.joint_q_adr)
    self.feet = [
      self.model.site("robot/" + side + "_foot").id for side in ("left", "right")
    ]
    self.torso = self.model.body("robot/torso_link").id
    self.rotation = np.empty(9)
    mujoco.mju_quat2Mat(self.rotation, np.asarray(ROTATION))
    camera = sim.scene["walk_depth"]
    # Same calibration for all counterfactuals. Crop and resize the raw ray field
    # exactly as for the clean decoder target. Depth is axial, not radial.
    dirs = camera.ray_directions[:1]
    self.rays = self.resize_rays(dirs / dirs[..., :1])
    self.origins = self.resize_rays(camera.ray_starts[:1])
    self.fov = ConvexHull(self.rays[:, 1:]).equations

  @staticmethod
  def resize_rays(v):
    v = v.reshape(1, 27, 48, 3).permute(0, 3, 1, 2)
    return array(
      F.interpolate(
        v[:, :, 2:-2, 2:-2], (18, 32), mode="bilinear", align_corners=False
      )[0].permute(1, 2, 0)
    ).reshape(-1, 3)

  def pose(self, root, joints):
    self.data.qpos[self.free] = root
    self.data.qpos[self.joints] = joints
    mujoco.mj_kinematics(self.model, self.data)
    rotation = self.data.xmat[self.torso].reshape(3, 3)
    return (
      self.data.site_xpos[self.feet].copy(),
      rotation.copy(),
      self.data.xpos[self.torso] + rotation @ OFFSET,
    )

  def forecast_height(self, meters, torso, origin, foot):
    camera_rotation = torso @ self.rotation.reshape(3, 3)
    local = (foot - origin) @ camera_rotation - self.origins.mean(0)
    visible = bool(
      0.05 < local[0] < 2.0
      and np.all(self.fov[:, :2] @ (local[1:] / local[0]) + self.fov[:, 2] <= 1e-8)
    )
    points = origin + (self.origins + self.rays * meters[:, None]) @ camera_rotation.T
    # Local, near-ground estimate only. Reject saturated depth and body returns
    # well outside the known mild-course vertical envelope.
    near = np.linalg.norm(points[:, :2] - foot[:2], axis=1) < 0.08
    valid = near & (meters > 0.05) & (meters < 1.98) & (abs(points[:, 2]) < 0.08)
    return (float(np.median(points[valid, 2])) if valid.sum() >= 3 else None), visible


def landing_frames(heights, count):
  # Use only reference kinematics for sampling. Start eight frames before a
  # downward ankle crossing; retain separated events spanning the whole clip.
  result = []
  for t in range(9, len(heights) - 13):
    for side in (0, 1):
      z = heights[:, side]
      if (
        z[t - 1] > 0.12 >= z[t]
        and z[t - 8] > 0.16
        and (not result or t - 8 - result[-1][0] >= 24)
      ):
        result.append((t - 8, side))
  if not result:
    raise ValueError("No descending reference ankle crossings")
  return [
    result[i]
    for i in np.linspace(0, len(result) - 1, min(count, len(result)), dtype=int)
  ]


def initialize(runner, frame, history_steps, snapshot):
  sim = runner.env.unwrapped
  sim.reset(seed=42)
  cmd = runner.motion_cmd
  ids = torch.arange(sim.num_envs, device=sim.device)
  cmd.reset_to_frame(ids, frame - history_steps)
  sim.scene.write_data_to_sim()
  sim.sim.forward()
  sim.sim.sense()
  cmd.update_relative_body_poses()
  obs = sim.observation_manager.compute(update_history=True)
  runner.depth_memory.reset(torch.ones_like(ids, dtype=torch.bool))
  rep = runner._representation
  ctx = runner._sim_context.read(sim)
  torch.testing.assert_close(ctx, ctx[:1].expand_as(ctx))
  images = []
  for t in range(history_steps + 1):
    state = obs["full_state"]
    actor_obs = runner._build_sim_obs_td(
      rep.represent(state),
      rep.extract_aux_state(state),
      obs["actor"],
      cmd.time_steps,
      ctx,
    )
    if snapshot is not None:
      images.append(array(runner._camera_pixels[0]).copy())
    if t < history_steps:
      # All branches execute the first sensor's policy action during the approach.
      action = (
        runner.policy_learner.actor(actor_obs)[:1].expand(len(ids), -1).contiguous()
      )
      obs, _, term, trunc, _ = sim.step(action)
      if (term | trunc).any():
        return None
  if history_steps:
    # A common action history does not ensure identical GPU contact trajectories.
    # Fork the actual physical decision state, including the solver warm start.
    for key in ("qpos", "qvel", "act", "ctrl", "qacc_warmstart"):
      field = getattr(sim.sim.data, key)
      field.copy_(field[:1].clone().expand_as(field))
    sim.sim.forward()
    cmd.update_relative_body_poses()
    state = sim.observation_manager.compute(update_history=True)["full_state"]
  torch.testing.assert_close(state, state[:1].expand_as(state), atol=2e-5, rtol=1e-5)
  if snapshot is not None:
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
      snapshot,
      qpos=array(sim.sim.data.qpos[0]),
      qvel=array(sim.sim.data.qvel[0]),
      frames=np.arange(frame - history_steps, frame + 1),
      camera=np.stack(images),
      depth_map=array(runner.sim_depth.image[0]),
      origin=array(runner.sim_depth.origin[0]),
      previous_action=array(runner.action_manager.action[0]),
      context=array(ctx[0]),
    )
  assert (cmd.time_steps == frame).all()
  rows = TensorDict(
    dict(
      state=state,
      motion_time=cmd.time_steps.clone(),
      prev_action=runner.action_manager.action.clone(),
      sim_ctx=ctx,
      depth_image=runner.sim_depth.image.flatten(1),
      depth_origin=runner.sim_depth.origin,
      camera_env=ids,
      camera_pixels=runner._camera_pixels,
    ),
    batch_size=[len(ids)],
  )
  return runner.wm_env.reset(rows[:1].expand(len(ids)).clone())


def probe(runner, geo, ground, frame, side, history_steps=0, snapshot=None):
  sim, wm, motion = runner.env.unwrapped, runner.wm_env, runner.motion
  obs = initialize(runner, frame, history_steps, snapshot)
  if obs is None:
    return []
  actor = runner.policy_learner.actor
  idx = actor.foot_depth_fusion.legs[side]
  n = len(CANDIDATES)
  scores = np.zeros((3, n))
  alive = np.ones(n, dtype=bool)
  support = np.zeros(n, dtype=int)
  in_view = np.zeros(n, dtype=int)
  measured = np.zeros(n, dtype=int)
  rows = []
  predicted_views = []
  old_pred = old_actual = None
  for step in range(1, max(HORIZONS) + 1):
    action = actor(obs)[:1].repeat(n, 1)
    # Isolate the correction: use the unmodified candidate's nominal sequence
    # for all candidates, both for forecasting and for physical execution.
    if step <= 4:
      action[1, idx[3]] += 0.25
      action[2, idx[4]] -= 0.20
    obs, _, _, _ = wm.step(action)
    _, _, term, trunc, _ = sim.step(action)
    sim.sim.forward()
    alive &= ~array(term | trunc)
    reference = geo.pose(
      array(motion.root_pos_w[frame + step]).tolist()
      + array(motion.root_quat_w[frame + step]).tolist(),
      array(motion.joint_pos[frame + step]),
    )
    target_feet, ref_rot, _ = reference
    pred = [
      geo.pose(q, j)
      for q, j in zip(array(wm.aux_state), array(wm.joint_state[:, :29]), strict=True)
    ]
    meters = (
      array(
        F.interpolate(
          wm.vision.decoder(wm.camera_latent),
          (18, 32),
          mode="bilinear",
          align_corners=False,
        )
      ).reshape(n, -1)
      * 2
    )
    actual_feet = array(sim.sim.data.site_xpos[:, geo.feet])
    actual_torso = array(sim.sim.data.xmat[:, geo.torso]).reshape(n, 3, 3)
    pred_feet = np.stack([p[0] for p in pred])
    # Query the first environment's measured map for every candidate.
    xy = torch.as_tensor(pred_feet[:, side, :2], device=sim.device, dtype=torch.float32)
    heights, valid = runner.depth_memory.at_world(xy[None].expand(n, -1, -1))
    true_h = array(ground.height_at(sim.sim.data.site_xpos[:, geo.feet[side], :2]))
    for i, (feet, rot, origin) in enumerate(pred):
      forecast, visible = geo.forecast_height(meters[i], rot, origin, feet[side])
      if history_steps:
        # Ask earlier predicted cameras about this later foot position, including
        # the expected touchdown region at step eight. Never use later frames.
        estimates = [] if forecast is None else [forecast]
        for earlier_meters, earlier_pred in predicted_views:
          _, earlier_rot, earlier_origin = earlier_pred[i]
          height, inside = geo.forecast_height(
            earlier_meters[i], earlier_rot, earlier_origin, feet[side]
          )
          visible |= inside
          if height is not None:
            estimates.append(height)
        forecast = float(np.median(estimates)) if estimates else None
      in_view[i] += visible
      known = bool(valid[0, i])
      measured[i] += known
      measured_h = float(heights[0, i]) if known else None
      # Preserve measured terrain. Fill unknown cells only when supported by
      # nearby decoded points. Unknown cells have no clearance term.
      latent_h = measured_h if known else forecast
      support[i] += int(not known and forecast is not None)
      target_clear = max(0.0, target_feet[side, 2])
      for k, (pose, orient, h, prev) in enumerate(
        (
          (feet, rot, measured_h, old_pred),
          (feet, rot, latent_h, old_pred),
          (actual_feet[i], actual_torso[i], true_h[i], old_actual),
        )
      ):
        if k == 2 and not alive[i]:
          scores[k, i] += 1.0
          continue
        cost = 0.1 * np.linalg.norm(orient[:, 2] - ref_rot[:, 2])
        if h is not None:
          cost += max(0.0, target_clear - (pose[side, 2] - h))
        if prev is not None and target_feet[1 - side, 2] < 0.025:
          cost += np.linalg.norm(pose[1 - side, :2] - prev[i, 1 - side, :2])
        scores[k, i] += cost
    if history_steps:
      predicted_views.append((meters, pred))
    old_pred, old_actual = pred_feet, actual_feet.copy()
    if step in HORIZONS:
      rows.append(
        dict(
          horizon=step,
          foot_in_camera_steps=in_view.tolist(),
          measured_steps=measured.tolist(),
          latent_fill_steps=support.tolist(),
          map_cost=scores[0].tolist(),
          latent_cost=scores[1].tolist(),
          physical_cost=scores[2].tolist(),
          survived=alive.tolist(),
        )
      )
  return rows


@torch.no_grad()
def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("checkpoint", type=Path)
  p.add_argument("output", type=Path)
  p.add_argument("--windows", type=int, default=12)
  p.add_argument("--terrain-seed", type=int, default=1702)
  p.add_argument(
    "--history-steps",
    type=int,
    default=0,
    help="Warm up the real depth map and query previous forecast views",
  )
  a = p.parse_args()
  if a.history_steps < 0:
    p.error("history steps must be nonnegative")
  if a.windows < 1:
    p.error("windows must be positive")
  cfg = checkpoint_config(a.checkpoint)
  if (
    cfg.imagined_vision != "latent"
    or cfg.camera_profile != "instinct"
    or cfg.history_length != 1
  ):
    p.error("Expected the frozen single-frame Instinct latent policy")
  cfg.buffer_size = cfg.wm.horizon
  cfg.policy.batch_size = len(CANDIDATES)
  cfg.init_model_dir = None
  cfg.terrain_landscape_seed = a.terrain_seed
  cfg.terrain_height_reset = True
  ec = load_env_cfg("SuperMimic-GenCoord-G1", play=False)
  cfg.configure_terrain(ec)
  ec.events = {k: ec.events[k] for k in ("foot_friction", "base_com", "encoder_bias")}
  training_ranges = [
    (term.params, key, term.params[key])
    for term in ec.events.values()
    for key in ("ranges", "bias_range")
    if key in term.params
  ]
  ec.events["foot_friction"].params["ranges"] = (0.8, 0.8)
  ec.events["base_com"].params["ranges"] = {i: (0.0, 0.0) for i in range(3)}
  ec.events["encoder_bias"].params["bias_range"] = (0.0, 0.0)
  ec.seed = 42
  ec.sim.mujoco.ls_iterations = ec.sim.mujoco.iterations = 60
  for group in ec.observations.values():
    group.enable_corruption = False
  protocol = json.loads((ROOT / "docs/experiments/lafan40_seed42.json").read_text())
  clips = []
  for record in protocol["clips"]:
    path = ROOT / record["path"]
    if path.stem in NAMES:
      if file_hash(path) != record["sha256"]:
        raise ValueError(f"Motion checksum mismatch: {path}")
      clips.append(path)
  if len(clips) != len(NAMES):
    raise ValueError("Missing probe motion")
  cmd = ec.commands["motion"]
  cmd.motion_file = [str(path) for path in clips if path.stem in NAMES]
  cmd.pose_range, cmd.velocity_range, cmd.joint_position_range = {}, {}, (0.0, 0.0)
  cmd.sampling_mode = "external"
  torch.manual_seed(42)
  env = create_env(ec, len(CANDIDATES), "cuda:0")
  try:
    # The fixed startup draws are applied. Keep the checkpoint's context normalization.
    for params, key, value in training_ranges:
      params[key] = value
    runner = SuperMimicRunner(env, cfg, "SuperMimic-GenCoord-G1", device="cuda:0")
    runner.policy_learner.actor.load_state_dict(
      torch.load(a.checkpoint / "actor.pt", weights_only=True)
    )
    runner._wm.load_bundle(
      torch.load(a.checkpoint / "world_model.pt", weights_only=True)
    )
    runner.policy_learner.actor.eval()
    runner._dynamics.eval()
    geometry = Geometry(env.unwrapped)
    ground = TerrainObservation(ec.scene.spec_fn).to("cuda")
    starts = [0, *array(runner.motion.motion_ends).tolist()]
    results = []
    skipped = []
    for i, name in enumerate(runner.motion.motion_names):
      start, end = starts[i : i + 2]
      windows = landing_frames(
        array(runner.future_feet.xyz[start:end, :, 2]), a.windows
      )
      for local, side in windows:
        warmup = min(a.history_steps, local)
        snapshot = (
          a.output.with_suffix(".starts") / f"{name}-{local}.npz" if warmup else None
        )
        rows = probe(runner, geometry, ground, start + local, side, warmup, snapshot)
        if not rows:
          skipped.append(
            dict(motion=name, frame=local, reason="terminated_during_approach")
          )
        results.extend(
          dict(motion=name, frame=local, foot=side, history_steps=warmup, **row)
          for row in rows
        )
    report = dict(
      actor_sha256=file_hash(a.checkpoint / "actor.pt"),
      wm_sha256=file_hash(a.checkpoint / "world_model.pt"),
      terrain_seed=a.terrain_seed,
      candidates=CANDIDATES,
      skipped=skipped,
      requested_history_steps=a.history_steps,
      results=results,
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2, allow_nan=False))
  finally:
    env.close()


if __name__ == "__main__":
  main()
