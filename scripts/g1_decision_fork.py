"""Snapshot one G1 decision before reading the camera or choosing a reference."""

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp


class DecisionFork:
  """A continuous zero-intervention approach and its disk-backed decision state."""

  def __init__(self, path, *, capture):
    self.path = path
    self.capture = capture
    self.tick = 24 if capture else 0

  def exchange(self, env, command, camera, memory, probe, obs, history):
    sim = env.sim
    device = sim.device
    fields = int(mujoco.mjtState.mjSTATE_INTEGRATION)
    state = wp.zeros(
      (1, mujoco.mj_stateSize(sim.mj_model, fields)),
      dtype=wp.float32,
      device=sim.wp_device,
    )
    tensors = {
      "action": env.action_manager.action,
      "prev_action": env.action_manager.prev_action,
      "prev_prev_action": env.action_manager.prev_prev_action,
      "target": command.robot.data.joint_pos_target,
      "episode_steps": env.episode_length_buf,
      "time_left": command.time_left,
      "sensor_data": sim.data.sensordata,
      "noisy_depth": camera.noisy_image,
      "camera_xyz": camera.data.pos_w,
      "camera_quat": camera.data.quat_w_world,
      "camera_hits": camera._read_backend_hit_geom_ids(),
      "camera_frame": camera._frame,
      "camera_elapsed": camera._elapsed_since_refresh,
      "refresh": camera.refresh_mask,
      **{"image_" + k: v for k, v in camera.data.output.items()},
      **{"obs_" + k: v for k, v in obs.items() if torch.is_tensor(v)},
    }
    for prefix, grid in (("actor", memory), ("planner", probe.memory)):
      for field in ("x", "y", "z", "age"):
        tensors[f"{prefix}_{field}"] = getattr(grid, field)
    if self.capture:
      mjw.get_state(sim.wp_model, sim.wp_data, state, fields)
      packet = {k: v.detach().cpu().numpy() for k, v in tensors.items()}
      packet.update(
        integration=state.numpy(),
        qpos=sim.data.qpos.cpu().numpy(),
        qvel=sim.data.qvel.cpu().numpy(),
        phase=probe.phase,
        actor_tick=memory.tick,
        planner_tick=probe.memory.tick,
        contact_ticks=probe.contact_ticks,
        history=history.cpu().numpy(),
        anchors=np.stack(
          [np.full(3, np.nan) if a is None else a for a in probe.anchors]
        ),
        camera_rays=camera.ray_directions.cpu().numpy(),
        camera_starts=camera.ray_starts.cpu().numpy(),
        cpu_rng=torch.get_rng_state().numpy(),
        cuda_rng=torch.cuda.get_rng_state(device).numpy(),
        physics_counter=env._sim_step_counter,
        control_counter=env.common_step_counter,
      )
      temporary = self.path.with_suffix(".tmp.npz")
      np.savez_compressed(temporary, **packet)
      temporary.replace(self.path)
      probe.initial_obs = None
      return history
    with np.load(self.path, allow_pickle=False) as packet:
      if int(command.time_steps.item()) != int(packet["phase"]) or probe.phase != int(
        packet["phase"]
      ):
        raise ValueError("Decision phase does not match the saved continuous approach")
      camera.ray_directions.copy_(torch.as_tensor(packet["camera_rays"], device=device))
      camera.ray_starts.copy_(torch.as_tensor(packet["camera_starts"], device=device))
      if probe.self_renderer is not None:
        probe.self_renderer.dirs = packet["camera_rays"][0].copy()
        probe.self_renderer.start = packet["camera_starts"][0, 0].copy()
      state.assign(packet["integration"])
      mjw.set_state(sim.wp_model, sim.wp_data, state, fields)
      sim.forward()
      command.update_relative_body_poses()
      # Forward recomputes derived kinematics. Keep the recorded solver warm start.
      mjw.set_state(sim.wp_model, sim.wp_data, state, fields)
      mjw.get_state(sim.wp_model, sim.wp_data, state, fields)
      np.testing.assert_array_equal(state.numpy(), packet["integration"])
      for key, dst in tensors.items():
        dst.copy_(torch.as_tensor(packet[key], device=dst.device))
      for sensor in probe.contacts:
        sensor._cache_valid = False
      memory.tick, probe.memory.tick = (
        int(packet["actor_tick"]),
        int(packet["planner_tick"]),
      )
      probe.contact_ticks = packet["contact_ticks"].copy()
      probe.anchors = [
        None if np.isnan(a).all() else a.copy() for a in packet["anchors"]
      ]
      env._sim_step_counter = int(packet["physics_counter"])
      env.common_step_counter = int(packet["control_counter"])
      torch.set_rng_state(torch.from_numpy(packet["cpu_rng"]))
      torch.cuda.set_rng_state(torch.from_numpy(packet["cuda_rng"]), device)
      return torch.as_tensor(packet["history"], device=device)
