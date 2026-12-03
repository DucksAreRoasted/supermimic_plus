"""Paired reference-only replay of TCRS exports on five G1 stair treads."""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from xml.etree import ElementTree

import mujoco
import numpy as np
import torch
from eval_tcrs_descent_transfer import feasible, longest
from probe_g1_ankle_optimization import geometry
from probe_g1_terrain_reference import Scene, load_env_cfg
from scipy.spatial.transform import Rotation
from stair_centroidal_preview import generalized_velocities
from stance_window import StanceWindow
from two_contact_reference import ContactTrial

from supermimic.tasks.depth_mimic import DepthMemory, walking_camera
from supermimic.tasks.terrain_reference import TerrainLegReference


def project_scene(folder):
  boxes = ElementTree.parse(folder / "scene.xml").findall("./worldbody/geom")
  boxes = [g for g in boxes if g.get("name", "").startswith("level_")]
  if len(boxes) < 2 or [g.get("name") for g in boxes] != [
    f"level_{i}" for i in range(len(boxes))
  ]:
    raise ValueError("Expected consecutive level_0, level_1, ... stair surfaces")

  def course(spec):
    floor = next(g for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_PLANE)
    floor.pos[2] = -0.6
    for box in boxes:
      spec.worldbody.add_geom(
        name=box.get("name"),
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=np.fromstring(box.get("pos"), sep=" "),
        size=np.fromstring(box.get("size"), sep=" "),
        group=floor.group,
        condim=floor.condim,
        friction=floor.friction,
        contype=floor.contype,
        conaffinity=floor.conaffinity,
      )

  cfg = load_env_cfg("SuperMimic-GenCoord-G1", play=True)
  cfg.scene.num_envs = 1
  cfg.scene.spec_fn = course
  return Scene(cfg.scene, device="cpu").compile()


class CameraReplay:
  """Noiseless torso depth at the nominal pose, retaining self occlusion and map expiry."""

  def __init__(self, model):
    self.data = mujoco.MjData(model)
    self.torso = model.body("robot/torso_link").id
    cfg = walking_camera("instinct")
    self.memory = DepthMemory(1, "cpu", 0.02, cfg.pattern)
    self.min_distance = cfg.min_distance
    self.visible_pixels = []
    self.offset = np.array(cfg.offset.pos)
    self.rotation = Rotation.from_quat(cfg.offset.rot, scalar_first=True).as_matrix()
    w, h = cfg.pattern.width, cfg.pattern.height
    x, y = np.meshgrid((np.arange(w) + 0.5) / w - 0.5, (np.arange(h) + 0.5) / h - 0.5)
    rays = np.stack(
      (
        np.ones_like(x),
        -x * cfg.horizontal_aperture / cfg.focal_length,
        -y * cfg.vertical_aperture / cfg.focal_length,
      ),
      axis=-1,
    ).reshape(-1, 3)
    self.rays = rays / np.linalg.norm(rays, axis=1, keepdims=True)
    self.groups = np.isin(np.arange(6), cfg.include_geom_groups).astype(np.uint8)

  def observe(self, model, pose):
    self.data.qpos[:] = pose
    mujoco.mj_forward(model, self.data)
    rot = self.data.xmat[self.torso].reshape(3, 3)
    origin = self.data.xpos[self.torso] + rot @ self.offset
    rays = self.rays @ (rot @ self.rotation).T
    ids = np.empty(len(rays), np.int32)
    distances = np.empty(len(rays))
    mujoco.mj_multiRay(
      model,
      self.data,
      origin,
      rays.flatten(),
      self.groups,
      True,
      -1,
      ids,
      distances,
      None,
      len(rays),
      10.0,
    )
    # The camera origin is inside the torso mesh. Continue rays behind hits
    # in front of the near plane, retaining all occlusion beyond that plane.
    near = self.min_distance
    geom_id = np.empty(1, np.int32)
    for j in np.flatnonzero((distances >= 0) & (distances <= near)):
      ray = np.ascontiguousarray(rays[j])
      hit = mujoco.mj_ray(
        model, self.data, origin + near * ray, ray, self.groups, True, -1, geom_id
      )
      distances[j] = near + hit if hit >= 0 else -1
      ids[j] = geom_id[0]
    plane = distances * self.rays[:, 0]
    valid = (
      (distances > near)
      & (plane <= 2)
      & (ids >= 0)
      & (model.geom_bodyid[ids.clip(min=0)] == 0)
    )

    self.visible_pixels.append(int(valid.sum()))

    def tensor(x):
      return torch.as_tensor(x[None], dtype=torch.float32)

    self.memory.update_cloud(
      tensor(origin + rays * distances[:, None]),
      torch.from_numpy(valid[None]),
      tensor(pose[:3]),
      tensor(pose[3:7]),
    )

  def sample(self, xy):
    z, known = self.memory.at_world(
      torch.as_tensor(xy[None], dtype=torch.float32), min_coverage=0.65
    )
    return z[0].numpy(), known[0].numpy()


def tread_ids(model):
  count = sum(
    (model.geom(i).name or "").startswith("level_") for i in range(model.ngeom)
  )
  return [model.geom(f"level_{i}").id for i in range(count)]


def replay(folder, model, *, camera=False, transfer="anchors"):
  # TCRS exports store the 29 joint columns in the teacher's policy order.
  from stair_mppi.minimal_mppi_demo import JOINT_NAMES_POLICY_ORDER

  ids = [
    model.jnt_qposadr[model.joint("robot/" + n).id] for n in JOINT_NAMES_POLICY_ORDER
  ]
  raw, nominal = [], []
  for arm, result in (("raw", raw), ("optimized", nominal)):
    with np.load(next((folder / "export" / arm).glob("*.npz"))) as z:
      if float(z["fps"].item()) != 50:
        raise ValueError("Expected a 50 Hz reference")
      poses = np.tile(model.qpos0, (len(z["joint_pos"]), 1))
      poses[:, :3] = z["body_pos_w"][:, 0]
      poses[:, 3:7] = z["body_quat_w"][:, 0]
      poses[:, ids] = z["joint_pos"]
      result.extend(poses)
  nominal = np.asarray(nominal)
  p = ContactTrial(None, "full", transfer=transfer)
  p.ik = TerrainLegReference(model, None)
  p.address = ids
  p.dt = 0.02
  p.sim = SimpleNamespace(step_dt=p.dt)
  p.device = "cpu"
  p.feet = SimpleNamespace()
  p.ref = SimpleNamespace()
  p.issued = []
  xyz, _, soles = geometry(p.ik, raw)
  support = (soles[..., 2].min(axis=(-1, -2)) < 0.035) & (
    np.linalg.norm(np.gradient(xyz, axis=0), axis=-1) / p.dt < 0.45
  )
  p.stance_window = StanceWindow(support)
  p.set_leg_geometry()
  surfaces = tread_ids(model)
  ctr, size = model.geom_pos[surfaces], model.geom_size[surfaces]

  def sample(xy):
    inside = (np.abs(xy[..., None, :] - ctr[:, :2]) <= size[:, :2]).all(-1)
    h = np.where(inside, ctr[:, 2] + size[:, 2], -np.inf).max(-1)
    return np.where(inside.any(-1), h, 0), inside.any(-1)

  p.sample = sample  # Isolate reference geometry using a fully observed terrain map.
  sensor = CameraReplay(model) if camera else None
  if sensor is not None:
    p.sample = sensor.sample
  timings, seams, derivatives = [], [], []
  anchors = {}
  checks = []
  start = 0
  phases = []
  next_phase = 0.0
  adaptive = p.adaptive
  termination = "source_end"
  while True:
    p.step = start
    active = adaptive is not None and adaptive.start is not None
    if not active and start >= len(nominal):
      break
    if active and adaptive.finished and start >= adaptive.start + len(adaptive.poses):
      termination = "final_step_issued"
      break
    if active and start - adaptive.events[-1]["end"] > round(2 / p.dt):
      termination = "no_verified_foothold"
      break
    phase = np.minimum(start + np.arange(p.horizon + 2), len(nominal) - 1)
    if sensor is not None:
      for i in range(max(0, start - p.period + 1), start + 1):
        pose = (
          (p.issued[i] if i < start else p.last[p.period])
          if active and i >= adaptive.start
          else nominal[i]
        )
        sensor.observe(model, pose)
    old = p.last
    begin = perf_counter()
    if adaptive is None:
      p.install_contact_window(nominal[phase].copy(), phase)
    else:
      phase = adaptive.window(p, nominal, start if not active else next_phase, start)
      next_phase = float(phase[p.period])
    timings.append(1000 * (perf_counter() - begin))
    if p.last_contact_check is not None:
      checks.append(dict(start=start, **p.last_contact_check))
    for (side, on, off), (ankle, orientation) in p.stance_window.anchors.items():
      if on <= phase[min(p.period, len(phase) - 1)] and phase[0] < off:
        anchors[f"{side}/{on}/{off}"] = np.r_[ankle, orientation.ravel()].tolist()
    if old is not None:
      errors = generalized_velocities(model, np.stack([old[p.period], p.last[0]]), 1)
      seams.append(float(np.abs(errors).max()))
      velocities = [
        generalized_velocities(model, pair, p.dt)[0]
        for pair in (old[p.period : p.period + 2], p.last[:2])
      ]
      derivatives.append(float(np.abs(velocities[0] - velocities[1]).max()))
    count = p.period
    if adaptive is None or adaptive.start is None:
      count = min(count, len(nominal) - start)
    elif adaptive.finished:
      count = min(count, adaptive.start + len(adaptive.poses) - start)
    p.issued.extend(p.last[:count].copy())
    phases.extend(phase[:count].tolist())
    start += count
  np.testing.assert_allclose(p.issued[:2], nominal[:2], atol=1e-12)
  return (
    nominal,
    np.asarray(p.issued),
    dict(
      anchors=anchors,
      source_phase=phases,
      termination=termination,
      **(
        dict(trigger_frame=adaptive.start, events=adaptive.events, waits=adaptive.waits)
        if adaptive is not None
        else {}
      ),
      max_window_ms=max(timings),
      **({"contact_checks": checks} if checks else {}),
      median_terrain_pixels=float(np.median(sensor.visible_pixels)) if sensor else None,
      max_seam_pose=max(seams),
      max_seam_velocity=max(derivatives),
      p95_window_ms=float(np.percentile(timings, 95)),
    ),
  )


def audit(model, poses, *, trace_path=None, dt=0.02):
  ids = tread_ids(model)
  ctr, size = model.geom_pos[ids], model.geom_size[ids]
  ik = TerrainLegReference(model, None)
  d = ik.data
  dofs = model.jnt_dofadr[model.actuator_trnid[:, 0]]
  geom = np.zeros((len(poses), 2, len(ids)), bool)
  load = geom.copy()
  velocity = generalized_velocities(model, poses, dt)
  right_depth = []
  states = []
  failed_constraints = Counter()
  penetration = []
  jac = np.empty((3, model.nv))
  mass = np.empty((model.nv, model.nv))
  for i in range(1, len(poses) - 1):
    d.qpos[:] = poses[i]
    d.qvel[:] = velocity[i - 1 : i + 1].mean(0)
    mujoco.mj_forward(model, d)
    depth = max(
      [0.0] + [-c.dist for c in d.contact if (c.geom1 in ids) != (c.geom2 in ids)]
    )
    penetration.append(depth)
    right_depth.append(
      max(
        [0.0]
        + [
          -c.dist
          for c in d.contact
          if (c.geom1 in ik.geom[1] and c.geom2 == ids[1])
          or (c.geom2 in ik.geom[1] and c.geom1 == ids[1])
        ]
      )
    )
    columns, labels = [], []
    for side, foot in enumerate(ik.sole_points()):
      points = foot.reshape(-1, 3)
      radii = np.repeat(model.geom_size[ik.geom[side], 0], foot.shape[1])
      delta = abs(points[:, None, :2] - ctr[:, :2])
      whole = (delta + radii[:, None, None] <= size[:, :2] + 1e-8).all(axis=(0, 2))
      for j, level in np.argwhere((delta <= size[:, :2]).all(-1)):
        point = points[j]
        if not -0.005 <= point[2] - ctr[level, 2] - size[level, 2] <= 0.015:
          continue
        mujoco.mj_jac(model, d, jac, None, point, ik.ankles[side])
        if np.linalg.norm(jac @ d.qvel) > 0.25:
          continue
        geom[i, side, level] |= whole[level]
        mu = min(
          model.geom_friction[ids[level], 0],
          model.geom_friction[ik.geom[side, j // foot.shape[1]], 0],
        )
        columns.extend(
          np.array([[mu, 0, 1], [-mu, 0, 1], [0, mu, 1], [0, -mu, 1]]) @ jac
        )
        labels.extend([(side, level)] * 4)
    if depth > 0.005 or not columns:
      states.append("penetration" if depth > 0.005 else "no_contact")
      continue
    mujoco.mj_fullM(model, d, mass)
    rhs = mass @ ((velocity[i] - velocity[i - 1]) / dt) + d.qfrc_bias - d.qfrc_passive
    G = np.array(columns).T
    A = np.vstack((-G[dofs], G[dofs]))
    b = np.r_[
      model.actuator_forcerange[:, 1] - rhs[dofs],
      rhs[dofs] - model.actuator_forcerange[:, 0],
    ]
    valid = feasible(G, rhs, A, b)
    states.append("pass" if valid else "infeasible")
    if not valid:
      # Relax actuator bounds first, then the moment balance. Keep the same
      # contact candidates and friction cone in all three solves.
      if feasible(G, rhs, None, None):
        failed_constraints["actuator_bounds"] += 1
      elif feasible(G[:3], rhs[:3], None, None):
        failed_constraints["base_moment"] += 1
      else:
        failed_constraints["net_force"] += 1
    if valid:
      for side, level in np.argwhere(geom[i]):
        load[i, side, level] = feasible(
          G, rhs, A, b, np.array([x == (side, level) for x in labels])
        )

  def streaks(mask):
    return [
      max(longest(mask[:, s, level]) for s in range(2)) for level in range(1, len(ids))
    ]

  if trace_path is not None:
    np.savez(trace_path, state=states, whole=geom, load=load, depth=penetration)
  knee_ids = [model.joint(f"robot/{side}_knee_joint").id for side in ("left", "right")]
  knee_step = np.rad2deg(np.abs(np.diff(poses[:, model.jnt_qposadr[knee_ids]], axis=0)))
  frame, side = np.unravel_index(np.argmax(knee_step), knee_step.shape)
  return dict(
    counts=dict(Counter(states)),
    knee_step_deg_p95_peak=np.percentile(knee_step.max(axis=1), [95, 100]).tolist(),
    peak_knee_step=dict(
      from_frame=int(frame), to_frame=int(frame + 1), side=("left", "right")[side]
    ),
    root_acceleration_m_s2_p95_peak=np.percentile(
      np.linalg.norm(np.diff(velocity[:, :3], axis=0) / dt, axis=1), [95, 100]
    ).tolist(),
    peak_joint_speed_rad_s=float(np.abs(velocity[:, 6:]).max()),
    first_step_right=dict(
      majority_frames=np.flatnonzero(load[:, 1, 1]).tolist(),
      peak_pen_35_44_mm=1000 * max(right_depth[34:44])
      if len(right_depth) >= 35
      else None,
      penetrating_frames_35_44=[
        i for i in range(35, min(45, len(poses) - 1)) if right_depth[i - 1] > 0.005
      ],
    ),
    infeasible_breakdown=dict(failed_constraints),
    peak_pen_mm=1000 * max(penetration),
    geometric_frames=streaks(geom),
    majority_load_frames=streaks(load),
    end_both_feasible_frames=longest(
      geom[1:-1, :, -1].all(1) & (np.array(states) == "pass")
    ),
  )


if __name__ == "__main__":
  cli = argparse.ArgumentParser(description=__doc__)
  cli.add_argument(
    "folder",
    type=Path,
    help="Contains up/down scene.xml and raw/optimized TCRS exports",
  )
  cli.add_argument(
    "--compare-transfer",
    action="store_true",
    help="Compare the three rolling contact modes on paired camera frames",
  )
  cli.add_argument(
    "--compare-review",
    action="store_true",
    help="Compare original, reviewed footholds and checked publication on the same depth frames",
  )
  cli.add_argument(
    "--continuous",
    nargs="+",
    choices=["anchors", "checked", "adaptive"],
    help="Evaluate a continuous course with scene.xml and export/ in folder",
  )
  args = cli.parse_args()
  folder = args.folder
  result = {}
  if args.continuous:
    scene = project_scene(folder)
    for mode in args.continuous:
      _, issued, window = replay(folder, scene, camera=True, transfer=mode)
      np.save(folder / f"{mode}.npy", issued)
      result = dict(
        audit=audit(scene, issued, trace_path=folder / f"frames-{mode}.npz"),
        window=window,
      )
      (folder / f"{mode}.json").write_text(json.dumps(result, indent=2))
      print(mode, result["audit"], flush=True)
    raise SystemExit(0)
  for direction in ("up", "down"):
    scene = project_scene(folder / direction)
    if args.compare_review or args.compare_transfer:
      result[direction] = {}
      modes = (
        ("anchors", "force", "review", "checked")
        if args.compare_review
        else ("anchors", "clearance", "force")
      )
      for mode in modes:
        _, issued, window = replay(
          folder / direction, scene, camera=True, transfer=mode
        )
        result[direction][mode] = dict(audit=audit(scene, issued), window=window)
        np.save(folder / direction / f"transfer-{mode}.npy", issued)
        print(direction, mode, result[direction][mode]["audit"], flush=True)
      maps = [entry["window"]["anchors"] for entry in result[direction].values()]
      groups = (maps[:2], maps[2:]) if args.compare_review else (maps,)
      if any(mapping != group[0] for group in groups for mapping in group):
        raise ValueError("The transfer comparison changed a landing target")
      continue
    original, corrected, splice = replay(folder / direction, scene)
    result[direction] = dict(
      baseline=audit(scene, original), fitted=audit(scene, corrected), window=splice
    )
    _, observed, observed_seam = replay(folder / direction, scene, camera=True)
    result[direction]["depth"] = audit(scene, observed)
    result[direction]["depth_window"] = observed_seam
    np.save(folder / direction / "rolling-depth.npy", observed)
    np.save(folder / direction / "rolling-fitted.npy", corrected)
    print(direction, result[direction], flush=True)
  filename = "transfer-paired.json" if args.compare_transfer else "rolling-paired.json"
  if args.compare_review:
    filename = "review-paired.json"
  (folder / filename).write_text(json.dumps(result, indent=2))
