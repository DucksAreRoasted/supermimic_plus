"""Paired test of one- and two-touchdown online reference edits with a frozen G1."""

import argparse
import json
import subprocess
from pathlib import Path

import mujoco
import numpy as np
import torch
from eval_g1_rolling_reference import digest
from eval_scene_flat_regression import evaluate
from probe_g1_ankle_optimization import geometry
from probe_g1_terrain_reference import collision_scene, poses_from_clip
from stair_reference import StairReference, StairTrial

from supermimic.tasks.terrain_reference import TerrainLegReference
from supermimic.tasks.walk_terrain import TwoStepTerrain

# Straight walking ending in natural double support. The named frame is the
# intended first stair touchdown; a preceding natural step is available to sense.
CASES = {"right": (4651, 4717, 1), "left": (10925, 10996, 0)}
ARMS = ("raw", "fixed", "one", "two")


class OracleStairReference(StairReference):
  """Diagnostic replacement for measured map queries, isolated from scored arms."""

  def __init__(self, path, course):
    super().__init__(path, True)
    self.course = course
    self.lookahead = 2

  def sample(self, xy):
    z = self.course.height_at(torch.as_tensor(xy)).numpy()
    return z, np.ones_like(z, dtype=bool)


def geometry_audit(trial):
  """Replay issued references against the collision scene, outside the planner."""
  model = trial.ik.model
  data = mujoco.MjData(model)
  stairs = {model.geom(name).id for name in ("walking_surface", "stair_top", "terrain")}
  feet = set(trial.ik.geom.flatten().tolist())
  penetration = []
  for pose in trial.issued:
    data.qpos[:] = pose
    mujoco.mj_fwdPosition(model, data)
    depth = max(
      (
        max(0.0, -float(c.dist))
        for c in data.contact
        if (c.geom1 in feet and c.geom2 in stairs)
        or (c.geom2 in feet and c.geom1 in stairs)
      ),
      default=0.0,
    )
    penetration.append(depth)
  return dict(
    peak_penetration_m=max(penetration),
    frames_over_5mm=int((np.array(penetration) > 0.005).sum()),
  )


def score(trial, stairs, row):
  feet = np.array(trial.actual_feet)
  load = np.array(trial.loads)
  forward = np.array([np.cos(stairs.heading), np.sin(stairs.heading)])
  along = (feet[..., :2] - stairs.entry) @ forward
  # A riser scrape is not a load-bearing landing. Require vertical load,
  # sole-site location on the tread, and three consecutive samples.
  contacts = []
  for k, (lo, hi) in enumerate(
    ((0, stairs.tread), (stairs.tread, stairs.tread + stairs.platform))
  ):
    ok = (load[:, k] >= 25) & (along >= lo) & (along <= hi)
    contacts.append(
      ok
      & (feet[..., 2] > (k + 1) * stairs.rise - 0.025)
      & (feet[..., 2] < (k + 1) * stairs.rise + 0.04)
    )
  first, top = contacts
  events = []
  for k, active in enumerate((first, top)):
    if len(active) < 3:
      continue
    sustained = active[2:] & active[1:-1] & active[:-2]
    for tick, side in np.argwhere(
      sustained & ~np.vstack((np.zeros((1, 2), bool), sustained[:-1]))
    ):
      events.append((int(tick), int(side), k + 1))
  events.sort()
  follows = [
    (t, s)
    for t, s, k in events
    if k == 2 and any(a < t and b != s and c == 1 for a, b, c in events)
  ]
  dt = trial.sim.step_dt
  stable = int(np.ceil(0.4 / dt))
  root = np.asarray(trial.actual_root)
  both = top.all(1)
  top_settled = (
    any(
      both[t : t + stable].all()
      and np.linalg.norm(root[t + stable - 1] - root[t]) < 0.08
      for t in range(follows[0][0], len(both) - stable + 1)
    )
    if follows
    else False
  )
  timings = [p["planning_ms"] for p in trial.plans]
  stance = load.max(1) >= 25
  same = stance[:-1] & stance[1:]
  velocity = np.linalg.norm(np.diff(feet[:, :, :2], axis=0), axis=-1) / dt
  return dict(
    success=bool(top_settled),
    loaded_events=events,
    alternate_to_top=bool(follows),
    slip_m_s=float(velocity[same].mean()) if same.any() else None,
    geometry=geometry_audit(trial),
    first_tread=next(
      (
        dict(tick=t, side=s, along_m=float(along[t, s])) for t, s, k in events if k == 1
      ),
      None,
    ),
    reference_root_error_m=float(
      np.linalg.norm(root - np.array(trial.reference_root), axis=1).mean()
    ),
    steps=len(load),
    termination=row["per_motion"][0]["termination_terms"],
    max_double_support_s=dt
    * max(
      (
        len(b)
        for b in np.split(
          np.where(both)[0], np.where(np.diff(np.where(both)[0]) != 1)[0] + 1
        )
      ),
      default=0,
    ),
    p95_ms=float(np.percentile(timings, 95)) if timings else None,
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("output", type=Path)
  parser.add_argument("--arms", nargs="+", choices=(*ARMS, "oracle"), default=ARMS)
  parser.add_argument(
    "--checkpoint", type=Path, default=Path("outputs/support-latent-formal-30k")
  )
  parser.add_argument(
    "--motion",
    type=Path,
    default=Path("data/modelscope/LAFAN1_Retargeting_Dataset/npz/walk2_subject1.npz"),
  )
  parser.add_argument("--device", default="cuda:0")
  args = parser.parse_args()
  args.output.mkdir(parents=True, exist_ok=True)
  model, _ = collision_scene(42, flat=True)
  adapter = TerrainLegReference(model, None)
  with np.load(args.motion) as source:
    fields = dict(source)
  if float(fields["fps"].item()) != 50 or args.motion.stem != "walk2_subject1":
    raise ValueError("Registered phases require walk2_subject1 at 50 Hz")
  for name, (start, land, foot) in CASES.items():
    ids = np.arange(start, start + 250)
    clip = {
      k: (v[ids].copy() if k not in ("fps", "joint_names") else v)
      for k, v in fields.items()
    }
    clip["root_pos_w"][:, :2] -= clip["root_pos_w"][0, :2].copy()
    poses = poses_from_clip(clip, np.arange(len(ids)), model)
    _, _, sole = geometry(adapter, poses)
    forward = poses[land - start + 26, :2] - poses[land - start - 26, :2]
    forward /= np.linalg.norm(forward)
    xy = sole[land - start, foot].reshape(-1, 3)[:, :2].mean(0)
    for cm in (-8, 0, 8):
      entry = xy + forward * (cm / 100 - 0.18)
      course = TwoStepTerrain(
        entry=tuple(entry), heading=float(np.arctan2(*forward[::-1]))
      )
      folder = args.output / f"{name}-{cm:+d}"
      folder.mkdir(exist_ok=True)
      path = folder / args.motion.name
      if not path.exists():
        np.savez(path, **clip)
      else:
        with np.load(path) as existing:
          for key, value in clip.items():
            np.testing.assert_array_equal(value, existing[key])
      protocol = dict(
        seed=42,
        clips=[
          dict(path=str(path), sha256=digest(path), frames=len(ids), local_start=0)
        ],
      )
      for arm in args.arms:
        output = folder / (arm + ".json")
        if output.exists():
          raise FileExistsError(output)
        torch.manual_seed(42)
        if arm == "oracle":
          trial = OracleStairReference(path, course)
        elif arm in ("one", "two"):
          trial = StairReference(path, True)
          trial.lookahead = 1 if arm == "one" else 2
        else:
          trial = StairTrial(path, arm == "fixed")
        starts = folder / "starts.npz"
        row = evaluate(
          args.checkpoint,
          protocol,
          starts,
          args.device,
          save_starts=not starts.exists(),
          max_steps=205,
          matched_scene=True,
          scene_terrain=course,
          rollout_probe=trial,
        )
        result = score(trial, course, row)
        # An independent reader can audit physical contact, issued poses and source phase.
        np.savez_compressed(
          folder / (arm + "-tracking.npz"),
          sole=trial.actual_feet,
          root=trial.actual_root,
          reference=trial.issued,
          phase=trial.phases,
        )
        payload = dict(
          result=result,
          plans=trial.plans,
          trace=trial.trace,
          loads=trial.loads,
          actor_sha256=digest(args.checkpoint / "actor.pt"),
          starts_sha256=digest(starts),
          source_sha256=digest(args.motion),
          start=start,
          nominal_landing=land - start,
          entry=entry.tolist(),
          heading=course.heading,
          commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
          ).strip(),
        )
        tmp = output.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, allow_nan=False))
        tmp.replace(output)
        print(folder.name, arm, result, flush=True)


if __name__ == "__main__":
  main()
