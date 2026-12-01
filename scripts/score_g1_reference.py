"""Learn and evaluate a frozen-tracker reference scorer from paired swing interventions."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from eval_g1_foothold_pair import GeometryProbe
from eval_g1_rolling_reference import digest
from eval_scene_flat_regression import evaluate
from probe_g1_ankle_optimization import geometry
from probe_g1_terrain_reference import poses_from_clip
from render_g1_foothold_pair import sole_bounds, touchdown_margins
from scipy.ndimage import binary_closing

from supermimic.tasks.landing_labels import landing_labels
from supermimic.tasks.reference_scorer import (
  CANDIDATES,
  body_features,
  geometric_choice,
  select,
)
from supermimic.tasks.terrain_reference import TerrainLegReference
from supermimic.tasks.walk_terrain import StepTrenchTerrain, TerrainObservation


def stance_events(mask):
  result = []
  for stance in mask.T:
    closed = binary_closing(stance, structure=np.ones(3))
    edges = np.diff(np.r_[False, closed, False].astype(int))
    spans = [
      (a, b)
      for a, b in zip(
        np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True
      )
      if b - a >= 4
    ]
    result.append(list(zip(spans[:-1], spans[1:], strict=True)))
  return result


class ReferenceProbe(GeometryProbe):
  def configure(self, cfg):
    super().configure(cfg)
    if getattr(self, "force_labels", False):
      for sensor in cfg.scene.sensors[-2:]:
        sensor.fields = ("found", "force")

  def record(self, step, active):
    super().record(step, active)
    if getattr(self, "force_labels", False):
      # MuJoCo reports the wrench exerted by primary (foot) on secondary (floor).
      ground_on_feet = -sum(
        sensor.data.force[0, self.order] for sensor in self.contacts
      )
      self.upward_n.append(ground_on_feet[:, 2].cpu().numpy().copy())

  def bind(self, sim, command, feet):
    super().bind(sim, command, feet)
    if getattr(self, "kinematic_phase", False):
      self.events = stance_events(self.support)
    forced_event = getattr(self, "source_event", None)
    if forced_event is not None:
      side, takeoff, land, end, release = forced_event
      self.events[side] = [
        ((takeoff - 4, takeoff), (land, end)),
        ((land, end), (release, release + 4)),
      ]
    self.upward_n = []
    model = sim.sim.mj_model
    self.body_weight_n = float(
      model.body_subtreemass[model.body("robot/pelvis").id] * abs(model.opt.gravity[2])
    )
    self.decisions = []
    self.moves = {}
    self.height_cache = {}
    self.touch_phase = {}
    self.initial_obs = None
    prior = getattr(self, "prior_map", None)
    if prior:
      self.memory.tick = prior["tick"]
      for name in ("age", "x", "y", "z"):
        getattr(self.memory, name).copy_(prior[name])

  def landing_height(self, side, land, planar):
    key = (side, land, *planar)
    if key not in self.height_cache:
      sole = self.footprint(self.raw[land : land + 1], side)[0]
      drift = self.origin[:2] + self.pelvis[:2] - self.raw[self.phase, :2]
      z, visible = self.measure(sole[:, :2] + drift + planar)
      height = 0.0
      if visible.mean() >= 0.75:
        height = np.median(z[visible]) - self.origin[2] - sole[:, 2].min()
      self.height_cache[key] = float(np.clip(height, -0.12, 0.12))
    return self.height_cache[key]

  def window(self, ids, moves):
    poses = self.raw[ids].copy()
    whole_body = getattr(self, "terrain_trajectory", False)
    feet = np.zeros((len(ids), 2, 3))
    pelvis = np.zeros((len(ids), 3))
    for (side, land), (start, end, release, c) in moves.items():
      if ids.max() < start or ids.min() >= release or not np.any(c[:3]):
        continue
      forward = self.rot[land, side, :2, 0].copy()
      forward /= np.linalg.norm(forward)
      planar = c[0] * forward + c[1] * np.array([-forward[1], forward[0]])
      u = np.clip((ids - start) / (land - start), 0.0, 1.0)
      touched = self.touch_phase.get((side, land))
      if touched is not None:
        u = np.minimum(u, (touched - start) / (land - start))
      v = np.clip((ids - end) / max(1, release - end), 0.0, 1.0)
      fade = u * u * (3 - 2 * u) * (1 - v * v * (3 - 2 * v))
      peak = np.where(u < c[3], u / c[3], (1 - u) / (1 - c[3]))
      lift = c[2] * peak**2 * (3 - 2 * peak)
      if touched is not None:
        lift *= np.clip(1 - (ids - touched) / 4, 0, 1)
      shift = np.column_stack((fade[:, None] * planar, lift))
      if whole_body:
        elevation = self.landing_height(side, land, planar)
        shift[:, 2] += elevation * fade
        feet[:, side] += shift
        pelvis += fade[:, None] * np.r_[0.35 * planar, 0.55 * elevation]
        continue
      dq = np.einsum("fji,fi->fj", self.response[ids, side], shift)
      joints = self.ik.qaddr[side]
      base = poses[:, joints]
      limits = self.ik.limits[side]
      poses[:, joints] = np.clip(
        base + dq.clip(-0.18, 0.18),
        np.minimum(base, limits[:, 0]),
        np.maximum(base, limits[:, 1]),
      )
    if whole_body and np.any(feet):
      pelvis = np.clip(pelvis, -0.07, 0.07)
      poses[:, :3] += pelvis
      for side, joints in enumerate(self.ik.qaddr):
        dq = np.einsum("fji,fi->fj", self.response[ids, side], feet[:, side] - pelvis)
        base = poses[:, joints]
        limits = self.ik.limits[side]
        poses[:, joints] = np.clip(
          base + dq.clip(-0.28, 0.28),
          np.minimum(base, limits[:, 0]),
          np.maximum(base, limits[:, 1]),
        )
    return poses

  def describe(self, side, land, start, end, release):
    frames = np.array([start + (land - start) // 2, land, min(end - 1, land + 4)])
    rows = []
    for c in CANDIDATES:
      moves = {**self.moves, (side, land): (start, end, release, c)}
      poses = self.window(frames, moves)
      sole = self.footprint(poses, side)
      ref = self.xyz[frames, side]
      rot = self.rot[land, side]
      center = sole.mean(1)
      xy = center[-2, :2] + self.origin[:2] + self.pelvis[:2] - self.raw[self.phase, :2]
      offsets = (
        np.array(
          [[x, y, 0] for x in (-0.15, -0.075, 0, 0.075, 0.15) for y in (-0.07, 0, 0.07)]
        )
        @ rot.T
      )
      heights, visible = self.measure(xy + offsets[:, :2])
      heights = heights - self.origin[2]
      rows.append(
        np.r_[
          c,
          (center - ref).flatten(),
          center[:, 2],
          self.velocity,
          side,
          land - self.phase,
          (ref[-2] - self.raw[self.phase, :3]),
          np.where(visible, heights, 0),
          visible,
        ]
      )
    return np.asarray(rows, dtype=np.float32)

  def choose(self, features, eligible=None):
    if getattr(self, "geometric", False):
      return geometric_choice(features, eligible)
    if self.model is None:
      return self.forced
    data = self.sim.sim.data
    enriched = body_features(
      features, data.qpos[0].cpu().numpy(), data.qvel[0].cpu().numpy()
    )
    return select(
      self.model, enriched, eligible, outcome_only=getattr(self, "outcome_only", False)
    )

  def horizontal_offsets(self, ids):
    for side, events in enumerate(self.events):
      for i, ((_, takeoff), (land, end)) in enumerate(events):
        if land > self.phase + 12:
          break
        key = (side, land)
        if not takeoff <= self.phase < land or key in self.moves:
          continue
        if self.only and key != self.only:
          continue
        release = events[i + 1][1][0] if i + 1 < len(events) else end + 12
        features = self.describe(side, land, self.phase, end, release)
        selected = self.choose(features)
        self.moves[key] = (self.phase, end, release, CANDIDATES[selected])
        self.decisions.append(
          dict(foot=side, land=int(land), index=selected, features=features.tolist())
        )
    return None

  def preview(self, ids, shift):
    return self.window(ids, self.moves), np.zeros((len(ids), 2), int)

  def adapt(self, obs, representation, times, aux):
    if self.initial_obs is None:
      self.initial_obs = np.concatenate(
        [v.cpu().numpy().flatten() for v in obs.values() if torch.is_tensor(v)]
      )
    super().adapt(obs, representation, times, aux)


def events_for(clip, model, seed, n):
  ik = TerrainLegReference(model, None)
  with np.load(clip["path"]) as data:
    poses = poses_from_clip(data, np.arange(len(data["joint_pos"])), model)
  xyz, _, soles = geometry(ik, poses)
  bands = StepTrenchTerrain(
    landscape_seed=seed, obstacle_scale=2, trench_width=0.3
  ).bands()
  edges = np.array([x + s * w for x, w, _ in bands for s in (-1, 1)])
  events = []
  ordinary = []
  for side, spans in enumerate(stance_events(soles[..., 2].min(axis=(-1, -2)) < 0.035)):
    for i, ((_, takeoff), (a, end)) in enumerate(spans):
      release = spans[i + 1][1][0] if i + 1 < len(spans) else end + 12
      event = tuple(map(int, (a, side, takeoff, end, release)))
      if (
        a - takeoff >= 12
        and 80 < a < len(poses) - 120
        and np.linalg.norm(poses[a, :2] - poses[a - 12, :2]) > 0.055
      ):
        if abs(poses[a, 1]) < 14 and np.min(abs(xyz[a, side, 0] - edges)) < 0.18:
          events.append(event)
        elif abs(poses[a, 1]) < 14:
          ordinary.append(event)
  events.sort()
  ordinary.sort()
  near = n - n // 3
  if n < 1 or len(events) < near or len(ordinary) < n - near:
    raise ValueError(
      f"Requested {near} edge and {n - near} ordinary swings; found {len(events)} and {len(ordinary)}"
    )
  return sorted(
    [events[i] for i in np.linspace(0, len(events) - 1, near, dtype=int)]
    + [ordinary[i] for i in np.linspace(0, len(ordinary) - 1, n - near, dtype=int)]
  )


def sample(args):
  manifest = json.loads(Path("docs/experiments/lafan40_seed42.json").read_text())
  (clip,) = [c for c in manifest["clips"] if Path(c["path"]).stem == args.motion]
  actor_sha = digest(args.checkpoint / "actor.pt")
  if digest(Path(clip["path"])) != clip["sha256"]:
    raise ValueError("Source motion differs from protocol")
  model = mujoco.MjModel.from_binary_path(str(args.scene))
  events = events_for(clip, model, args.seed, args.count)
  if args.lands:
    requested = set(args.lands)
    events = [event for event in events if event[0] in requested]
    if {event[0] for event in events} != requested:
      raise ValueError("Requested landing is outside this protocol's selected events")
  terrain = StepTrenchTerrain(
    landscape_seed=args.seed,
    obstacle_scale=2,
    trench_width=0.3,
    height=0.0225,
    lateral_height=0.01,
  )
  height = TerrainObservation(terrain)
  edges = np.array([x + s * w for x, w, _ in terrain.bands() for s in (-1, 1)])
  for land, side, takeoff, end, release in events:
    folder = args.output / f"{args.motion}-{args.seed}-{land}"
    folder.mkdir(parents=True, exist_ok=True)
    label_path = folder / "labels.json"
    if label_path.exists():
      archived = json.loads(label_path.read_text())
      if len(archived) != len(CANDIDATES) + 1 or any(
        (
          r["actor"] != actor_sha
          or r.get("terrain_trajectory", False) != args.terrain_trajectory
          or r.get("self_depth_filter", False) != args.self_depth_filter
          or ("scrape" in r) != args.force_labels
        )
        for r in archived
      ):
        raise ValueError(f"Incompatible existing labels in {folder}")
      continue
    path = folder / Path(clip["path"]).name
    with np.load(clip["path"]) as src:
      np.savez(
        path,
        **{
          k: (
            src[k][land - 60 : land + 110]
            if src[k].shape[0] == clip["frames"]
            else src[k]
          )
          for k in src
        },
      )
    protocol = dict(
      manifest,
      clips=[dict(path=str(path), frames=170, local_start=48, sha256=digest(path))],
    )
    warm = ReferenceProbe(path, True)
    warm.filter_self_depth = args.self_depth_filter
    warm.first, warm.only, warm.forced, warm.model, warm.map_seconds = (
      24,
      (-1, -1),
      0,
      None,
      0.8,
    )
    clip_cfg = protocol["clips"][0]
    clip_cfg["local_start"] = 24
    warm_start = folder / "approach.npz"
    evaluate(
      args.checkpoint,
      protocol,
      warm_start,
      "cuda:0",
      save_starts=not warm_start.exists(),
      rough_seed=args.seed,
      rough_scale=0.25,
      matched_scene=True,
      obstacle_scale=2,
      trench_width=0.3,
      max_steps=24,
      leg_ablation="on",
      rollout_probe=warm,
    )
    clip_cfg["local_start"] = 48
    prior = {k: getattr(warm.memory, k).clone() for k in ("age", "x", "y", "z")}
    prior["tick"] = warm.memory.tick
    warm_steps = len(warm.frames)
    prior["tick"] += 24 - warm_steps
    del warm
    rows = []
    initial = None
    for idx in [*range(len(CANDIDATES)), 0]:
      torch.manual_seed(42)
      probe = ReferenceProbe(path, True)
      probe.force_labels = args.force_labels
      probe.filter_self_depth = args.self_depth_filter
      probe.terrain_trajectory = args.terrain_trajectory
      probe.prior_map = prior
      offset = land - 60
      probe.source_event = (side, takeoff - offset, 60, end - offset, release - offset)
      probe.first, probe.only, probe.forced, probe.model, probe.map_seconds = (
        48,
        (side, 60),
        idx,
        None,
        0.8,
      )
      start_path = folder / "starts.npz"
      result = evaluate(
        args.checkpoint,
        protocol,
        start_path,
        "cuda:0",
        save_starts=not start_path.exists(),
        rough_seed=args.seed,
        rough_scale=0.25,
        matched_scene=True,
        obstacle_scale=2,
        trench_width=0.3,
        max_steps=52,
        leg_ablation="on",
        rollout_probe=probe,
      )
      if initial is None:
        initial = probe.initial_obs
      np.testing.assert_allclose(probe.initial_obs, initial, atol=1e-5, rtol=0)
      (dec,) = probe.decisions
      q, raw, target, contacts = map(np.asarray, zip(*probe.frames, strict=True))
      if args.keep_traces:
        np.savez_compressed(
          folder / f"branch-{len(rows):02d}.npz",
          q=q,
          raw=raw,
          target=target,
          contact=contacts,
          **(
            {
              "upward_n": np.asarray(probe.upward_n),
              "body_weight_n": probe.body_weight_n,
            }
            if args.force_labels
            else {}
          ),
        )
      bounds = []
      overhang = []
      for pose in q:
        probe.ik.data.qpos[:] = pose
        mujoco.mj_kinematics(probe.ik.model, probe.ik.data)
        pts = probe.ik.sole_points()
        bounds.append(sole_bounds(probe.ik, pts[..., :2]))
        z = height.height_at(
          torch.tensor(pts[side, ..., :2], dtype=torch.float32)
        ).numpy()
        overhang.append(float(np.mean(pts[side, ..., 2] - z > 0.035)))
      hits = touchdown_margins(contacts, np.asarray(bounds), edges)
      near = [h for h in hits if h["side"] == side and abs(h["t"] - 12) <= 12]
      hit = min(near, key=lambda h: abs(h["t"] - 12), default=None)
      margin = None
      unsupported = None
      transfer = False
      if hit:
        t = hit["t"]
        stance = np.arange(t, min(len(q), t + 6))
        stance = stance[contacts[stance, side]]
        lo, hi = np.array(bounds)[stance, side].T
        margin = float(np.maximum(lo[:, None] - edges, edges - hi[:, None]).min() * 100)
        unsupported = float(np.mean(np.array(overhang)[stance]))
        transfer = any(h["side"] != side and h["t"] > t for h in hits)
      stable = (
        len(q) == 52 and transfer and not result["per_motion"][0]["termination_terms"]
      )
      ok = stable and margin is not None and margin >= 1 and unsupported <= 0.25
      rows.append(
        dict(
          self_depth_filter=args.self_depth_filter,
          terrain_trajectory=args.terrain_trajectory,
          candidate=idx,
          x=dec["features"][idx],
          steps=len(q),
          transfer=transfer,
          margin=margin,
          overhang=unsupported,
          ok=bool(ok),
          warm_steps=warm_steps,
          actor=result["actor_sha256"],
        )
      )
      if args.force_labels:
        lo, hi = np.asarray(bounds)[:, side].T
        margins = np.maximum(lo[:, None] - edges, edges - hi[:, None]).min(axis=1) * 100
        measured = landing_labels(
          contacts[:, side],
          np.asarray(probe.upward_n)[:, side],
          probe.body_weight_n,
          margins,
          overhang,
          len(q) == 52 and not result["per_motion"][0]["termination_terms"],
        )
        rows[-1].update(measured, body_weight_n=probe.body_weight_n)
    tmp = folder / "labels.tmp"
    tmp.write_text(json.dumps(rows))
    tmp.replace(label_path)
    print("FINISHED", folder, flush=True)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--checkpoint", type=Path, required=True)
  p.add_argument("--scene", type=Path, required=True)
  p.add_argument("--output", type=Path, required=True)
  p.add_argument("--motion", required=True)
  p.add_argument("--seed", type=int, required=True)
  p.add_argument(
    "--lands", type=int, nargs="+", help="Replay these protocol landing frames"
  )
  p.add_argument(
    "--force-labels",
    action="store_true",
    help="Score swing scraping and vertical-load support separately",
  )
  p.add_argument("--self-depth-filter", action="store_true")
  p.add_argument("--terrain-trajectory", action="store_true")
  p.add_argument("--count", type=int, default=8)
  p.add_argument(
    "--keep-traces",
    action="store_true",
    help="Save joint and foot-contact traces for each intervention",
  )
  sample(p.parse_args())


if __name__ == "__main__":
  main()
