"""Paired test of one- and two-touchdown online reference edits with a frozen G1."""

import argparse
import json
import subprocess
from itertools import product
from pathlib import Path

import mujoco
import numpy as np
import torch
from eval_g1_rolling_reference import digest
from eval_scene_flat_regression import evaluate
from g1_decision_fork import DecisionFork
from probe_g1_ankle_optimization import geometry
from probe_g1_terrain_reference import collision_scene, poses_from_clip
from stair_centroidal_preview import (
  CentroidalStairPreview,
  support_wrench,
  wrench_report,
)
from stair_contact_preview import StairContactPreview
from stair_dynamic_preview import DynamicStairPreview
from stair_reference import StairReference, StairTrial
from stair_reference_audit import landing_audit
from stair_student_preview import StudentStairPreview
from stair_swing_recovery import RecoveringStairReference

from supermimic.tasks.stair_centroidal_student import StairCentroidalStudent
from supermimic.tasks.stair_reference_residual import StairReferenceResidual
from supermimic.tasks.terrain_reference import TerrainLegReference
from supermimic.tasks.walk_terrain import TwoStepTerrain

# Straight walking ending in natural double support. The named frame is the
# intended first stair touchdown; a preceding natural step is available to sense.
# Paired, bounded interventions for fitted reference policies. Includes the geometry control.
REFERENCE_PROBES = [(0.0, 0.0, 0.0, 0.0), *product((-0.75, 0.75), repeat=4)]

CASES = {"right": (4651, 4717, 1), "left": (10925, 10996, 0)}
ARMS = ("raw", "fixed", "one", "two")
STUDENT_ARMS = ("student-preview", "dynamics-preview")
LEARNED_ARMS = ("learned-preview", "centroidal-preview", *STUDENT_ARMS)


class OracleStairReference(StairReference):
  """Diagnostic replacement for measured map queries, isolated from scored arms."""

  def __init__(self, path, course):
    super().__init__(path, True)
    self.course = course
    self.lookahead = 2

  def sample(self, xy):
    z = self.course.height_at(torch.as_tensor(xy)).numpy()
    return z, np.ones_like(z, dtype=bool)


def collision_depths(model, poses, feet, surfaces):
  data = mujoco.MjData(model)
  depths = []
  for pose in poses:
    data.qpos[:] = pose
    mujoco.mj_fwdPosition(model, data)
    depths.append(
      max(
        (
          max(0.0, -float(c.dist))
          for c in data.contact
          if (c.geom1 in feet and c.geom2 in surfaces)
          or (c.geom2 in feet and c.geom1 in surfaces)
        ),
        default=0.0,
      )
    )
  return np.asarray(depths)


def geometry_audit(trial):
  """Replay issued references against the collision scene, outside the planner."""
  model = trial.ik.model
  stairs = {model.geom(n).id for n in ("walking_surface", "stair_top", "terrain")}
  penetration = collision_depths(
    model, trial.issued, set(trial.ik.geom.flatten()), stairs
  )
  return dict(
    peak_penetration_m=float(penetration.max()),
    frames_over_5mm=int((penetration > 0.005).sum()),
  )


def recovery_score(trial, course, expected_foot, result):
  model = trial.ik.model
  tread = {model.geom("walking_surface").id, model.geom("stair_top").id}
  feet = set(trial.ik.geom[expected_foot])
  depths = collision_depths(model, trial.issued, feet, tread)
  windows = []
  for frame, foot, poses in trial.recovery_windows:
    depth = collision_depths(model, poses, set(trial.ik.geom[foot]), tread)
    windows.append(
      dict(
        frame=frame,
        side=foot,
        frames=len(poses),
        peak_stair_penetration_m=float(depth.max()),
      )
    )
  start = next(
    (p["step"] for p in trial.plans if p.get("recovery_attempts")), len(depths)
  )
  length = int(np.ceil(0.4 / trial.sim.step_dt))
  fwd = np.array([np.cos(course.heading), np.sin(course.heading)])
  xy = (np.asarray(trial.actual_feet)[..., :2] - course.entry) @ fwd
  floor = (
    (np.asarray(trial.floor_load) >= 25).all(1)
    & (xy < 0).all(1)
    & (np.abs(np.asarray(trial.actual_feet)[..., 2]) < 0.04).all(1)
    & (np.asarray(trial.loads).max(axis=(1, 2)) < 25)
  )
  floor[:start] = False
  roots = np.asarray(trial.actual_root)
  terminal = 0
  for i in range(len(floor) - 1, start - 1, -1):
    if not floor[i]:
      break
    terminal += 1
  ground_ref = any(p.get("recovery_level") == "ground" for p in trial.plans)
  stable = (
    ground_ref
    and terminal >= length
    and not result["termination"]
    and np.linalg.norm(roots[-length:] - roots[-length], axis=1).max() < 0.08
  )
  first = result["first_tread"]
  saved = bool(first and first["side"] == expected_foot and first["tick"] >= start)
  return dict(
    right_or_left=expected_foot,
    recovery_start=start,
    windows=windows,
    issued_stair_penetration_m=depths.tolist(),
    last_floor_support_s=terminal * trial.sim.step_dt,
    stable_before_stairs=bool(stable),
    first_step_saved=saved,
    outcome="tread_touchdown"
    if saved
    else "stable_ground_stop"
    if stable
    else "recovery_failed",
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
  parser.add_argument(
    "--arms",
    nargs="+",
    choices=(
      *ARMS,
      "oracle",
      "legacy-two",
      "preview",
      *LEARNED_ARMS,
      "collect-preview",
    ),
    default=ARMS,
  )
  parser.add_argument(
    "--checkpoint", type=Path, default=Path("outputs/support-latent-formal-30k")
  )
  parser.add_argument(
    "--motion",
    type=Path,
    default=Path("data/modelscope/LAFAN1_Retargeting_Dataset/npz/walk2_subject1.npz"),
  )
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument(
    "--case", choices=[f"{name}-{cm:+d}" for name in CASES for cm in (-8, 0, 8)]
  )
  parser.add_argument(
    "--recovery-from",
    type=int,
    default=0,
    help="Replay old decisions up to this control frame",
  )
  parser.add_argument(
    "--starts-from", type=Path, help="Use initial states saved by a previous paired run"
  )
  parser.add_argument("--offsets-cm", type=int, nargs="+", default=[-8, 0, 8])
  parser.add_argument("--reference-weights", type=Path)
  parser.add_argument("--student-weights", type=Path)
  parser.add_argument(
    "--decision-snapshot",
    type=Path,
    help="Replay one registered case from a saved decision",
  )
  parser.add_argument("--decision-tick", type=int, default=40)
  parser.add_argument(
    "--probe-ids",
    type=int,
    nargs="+",
    choices=range(len(REFERENCE_PROBES)),
    default=range(len(REFERENCE_PROBES)),
  )
  args = parser.parse_args()
  if args.decision_snapshot and not args.case:
    parser.error("A decision snapshot requires one matching --case")
  policy = None
  if any(arm in LEARNED_ARMS for arm in args.arms):
    if args.reference_weights is None:
      parser.error("learned-preview requires --reference-weights")
    bundle = torch.load(args.reference_weights, weights_only=True, map_location="cpu")
    if bundle["actor_sha256"] != digest(args.checkpoint / "actor.pt"):
      raise ValueError("Reference weights require their original frozen Actor")
    policy = StairReferenceResidual().eval()
    policy.load_state_dict(bundle["state_dict"])
  if any(arm in STUDENT_ARMS for arm in args.arms):
    if args.student_weights is None:
      parser.error("student-preview requires --student-weights")
    bundle = torch.load(args.student_weights, weights_only=True, map_location="cpu")
    if bundle["actor_sha256"] != digest(args.checkpoint / "actor.pt"):
      raise ValueError("Student weights require their original frozen Actor")
    student = StairCentroidalStudent(bundle["features"]).eval()
    student.load_state_dict(bundle["weights"])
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
    for cm in args.offsets_cm:
      if args.case and f"{name}-{cm:+d}" != args.case:
        continue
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
      arms = [
        label
        for name in args.arms
        for label in (
          [f"probe-{i:02d}" for i in args.probe_ids]
          if name == "collect-preview"
          else [name]
        )
      ]
      for arm in arms:
        output = folder / (arm + ".json")
        if output.exists():
          if arm.startswith("probe-"):
            continue
          raise FileExistsError(output)
        torch.manual_seed(42)
        if arm == "oracle":
          trial = OracleStairReference(path, course)
        elif arm in ("preview", *LEARNED_ARMS) or arm.startswith("probe-"):
          planner = {
            "centroidal-preview": CentroidalStairPreview,
            "student-preview": StudentStairPreview,
            "dynamics-preview": DynamicStairPreview,
          }.get(arm, StairContactPreview)
          trial = planner(path, True)
          if arm in LEARNED_ARMS:
            trial.policy = policy
            if arm in STUDENT_ARMS:
              trial.student = student
          elif arm.startswith("probe-"):
            trial.intervention = REFERENCE_PROBES[int(arm.split("-")[1])]
        elif arm in ("one", "two", "legacy-two"):
          trial = (StairReference if arm == "legacy-two" else RecoveringStairReference)(
            path, True
          )
          trial.recovery_from = args.recovery_from
          trial.lookahead = 1 if arm == "one" else 2
        else:
          trial = StairTrial(path, arm == "fixed")
        starts = (
          args.starts_from / folder.name if args.starts_from else folder
        ) / "starts.npz"
        if args.starts_from and not starts.is_file():
          raise FileNotFoundError(starts)
        fork = None
        if args.decision_snapshot:
          fork = DecisionFork(args.decision_snapshot, capture=False)
          fork.tick = args.decision_tick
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
          decision_fork=fork,
        )
        result = score(trial, course, row)
        if isinstance(trial, DynamicStairPreview):
          result["dynamic_reports"] = getattr(trial, "dynamic_reports", [])
          result["approach_wait"] = getattr(trial, "approach_wait", [])
        if isinstance(trial, RecoveringStairReference):
          result["recovery"] = recovery_score(trial, course, foot, result)
        if isinstance(trial, StairContactPreview):
          arrays = {}
          stair_geoms = {
            trial.ik.model.geom(n).id for n in ("walking_surface", "stair_top")
          }
          all_feet = set(trial.ik.geom.flatten())
          result["generated_windows"] = []
          planned_events = next(
            (p["events"] for p in trial.plans if "features" in p), []
          )
          for k, stage, poses, phases in trial.generated:
            arrays[f"q_{k}"] = poses
            arrays[f"phase_{k}"] = phases
            depth = collision_depths(trial.ik.model, poses, all_feet, stair_geoms)
            events = planned_events[stage:]
            pressure = support_wrench(
              trial.ik,
              poses,
              phases,
              [(e["land"], e["side"]) for e in events],
              [e["point"] for e in events],
              trial.dt,
            )
            result["generated_windows"].append(
              dict(
                support_wrench=wrench_report(pressure),
                landings=landing_audit(
                  trial.ik, poses, phases, planned_events[stage:], course
                ),
                tick=k,
                frames=len(poses),
                max_stair_penetration_m=float(depth.max()),
                frames_over_2mm=int((depth > 0.002).sum()),
              )
            )
          np.savez_compressed(folder / (arm + "-plans.npz"), **arrays)
          depth = collision_depths(trial.ik.model, trial.issued, all_feet, stair_geoms)
          result["issued_stair_penetration_m"] = float(depth.max())
        # An independent reader can audit physical contact, issued poses and source phase.
        np.savez_compressed(
          folder / (arm + "-tracking.npz"),
          sole=trial.actual_feet,
          root=trial.actual_root,
          reference=trial.issued,
          phase=trial.phases,
          floor_load=trial.floor_load,
          **(
            dict(measured_qpos=trial.measured_poses, tread_load=trial.loads)
            if isinstance(trial, StairContactPreview)
            else {}
          ),
        )
        payload = dict(
          result=result,
          snapshot_sha256=digest(args.decision_snapshot)
          if args.decision_snapshot
          else None,
          reference_weights_sha256=digest(args.reference_weights)
          if arm in LEARNED_ARMS
          else None,
          student_weights_sha256=digest(args.student_weights)
          if arm in STUDENT_ARMS
          else None,
          recovery_from=args.recovery_from,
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
        print(
          folder.name,
          arm,
          "steps",
          result["steps"],
          "first tread",
          result["first_tread"],
          "summit",
          result["success"],
          "recovery",
          result.get("recovery", {}).get("outcome"),
          flush=True,
        )


if __name__ == "__main__":
  main()
