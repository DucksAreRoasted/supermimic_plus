"""Compare original, geometric and learned online references on matched long windows."""

import argparse
import json
from functools import partial
from pathlib import Path

import mujoco
import numpy as np
import torch
from eval_g1_rolling_reference import digest
from eval_scene_flat_regression import evaluate
from g1_decision_fork import DecisionFork
from render_g1_foothold_pair import sole_bounds, touchdown_margins
from score_g1_reference import ReferenceProbe

from supermimic.tasks.landing_labels import landing_labels
from supermimic.tasks.reference_scorer import (
  CANDIDATES,
  Scorer,
  body_features,
  observed_candidates,
)
from supermimic.tasks.walk_terrain import StepTrenchTerrain, TerrainObservation


class LiveReference(ReferenceProbe):
  """Retain the conservative geometry veto for both nonzero selectors."""

  def bind(self, sim, command, feet):
    super().bind(sim, command, feet)
    self.ray_counts = dict(
      legacy_false_high=0, retained_false_high=0, legacy_edge=0, retained_edge=0
    )
    if getattr(self, "audit_edges", None) is not None:
      self.memory.audit = self.count_rays

  def count_rays(self, cloud, legacy, accepted):
    if not bool(self.camera.refresh_mask[0]):
      return
    ids = self.camera._read_backend_hit_geom_ids().long()
    static = (ids >= 0) & self.camera.static_geom[ids.clamp_min(0)]
    high = (ids >= 0) & ~static & (cloud[..., 2] > self.origin[2] + 0.15)
    edge = static & ((cloud[..., 0, None] - self.audit_edges).abs().amin(-1) <= 0.03)
    for key, mask in (("legacy", legacy), ("retained", accepted)):
      self.ray_counts[key + "_false_high"] += int((high & mask).sum())
      self.ray_counts[key + "_edge"] += int((edge & mask).sum())

  brake_at_contact = True

  def describe(self, side, land, start, end, release):
    features = super().describe(side, land, start, end, release)
    if getattr(self, "project_foot", False):
      self.projected_choices = self.project_choices(
        features, side, land, start, end, release
      )
    return features

  @torch.no_grad()
  def project_choices(self, features, side, land, start, end, release):
    data = self.sim.sim.data
    x = body_features(features, data.qpos[0].cpu().numpy(), data.qvel[0].cpu().numpy())
    scores, prediction = self.model(torch.from_numpy(x), with_landing=True)
    visible = observed_candidates(features)
    choices = []
    for idx, (c, p) in enumerate(zip(CANDIDATES, prediction.numpy(), strict=True)):
      if not visible[idx] or (idx and p[0] < 0):
        continue
      onset = int(np.clip(land + np.rint(10 * p[1]), start + 1, start + 24))
      ids = np.minimum(onset + np.array([0, 3, 5]), len(self.raw) - 1)
      moves = {**self.moves, (side, land): (start, end, release, c)}
      sole = self.footprint(self.window(ids, moves), side)
      center = self.landing_centers[idx] + self.landing_axes.T @ (0.1 * p[2:])
      sole[..., :2] += center - sole[0, :, :2].mean(axis=0)
      tier, _, measured_edge = self.assess_support(sole)
      if idx == 0:
        # A missing patch alone is never evidence for moving the reference.
        if tier >= 1 or not measured_edge:
          break
      elif tier >= 1:
        choices.append((tier, float(scores[idx, -1]), idx))
    if not visible[0]:
      return []
    return [c[2] for c in sorted(choices, reverse=True)]

  def choose(self, features, eligible=None):
    if not getattr(self, "project_foot", False):
      return super().choose(features, eligible)
    return next(
      (i for i in self.projected_choices if eligible is None or eligible[i]), 0
    )

  def horizontal_offsets(self, ids):
    first_new = len(self.decisions)
    super().horizontal_offsets(ids)
    for decision in self.decisions[first_new:]:
      side, land = decision["foot"], decision["land"]
      start, end, release, _ = self.moves[side, land]
      index = decision["index"]
      decision.update(
        start_step=int(self.step), lead=int(land - self.phase), proposal=index
      )
      eligible = np.ones(len(CANDIDATES), bool)
      vetoes = []
      reasons = {}
      while index:
        failed = self.veto_reasons(ids, side, land)
        if not failed:
          break
        reasons[index] = failed
        eligible[index] = False
        vetoes.append(index)
        index = self.choose(
          np.asarray(decision["features"], dtype=np.float32), eligible
        )
        self.moves[side, land] = (start, end, release, CANDIDATES[index])
      decision.update(index=index, vetoes=vetoes, veto_reasons=reasons)
    return None

  def veto_reasons(self, ids, side, land):
    start, end, release, c = self.moves[side, land]
    tested = np.array([land, min(end - 1, land + 3), min(end - 1, land + 6)])
    actual = self.footprint(self.window(tested, self.moves), side)
    zero = dict(self.moves)
    zero[side, land] = (start, end, release, CANDIDATES[0])
    original = self.footprint(self.window(tested, zero), side)
    f = self.rot[land, side, :2, 0].copy()
    f /= np.linalg.norm(f)
    desired = c[0] * f + c[1] * np.array([-f[1], f[0]])
    drift = self.map_shift(ids, None)[0, 0] + self.origin[:2]
    actual[..., :2] += drift
    original[..., :2] += drift
    margin, _, _ = self.assess_support(actual)
    miss = np.linalg.norm((actual - original)[..., :2].mean(1) - desired, axis=1).max()
    swing = np.arange(start, land)
    path = self.footprint(self.window(swing, self.moves), side)
    base = self.footprint(self.window(swing, zero), side)
    z, ok = self.measure(path[..., :2] + drift)
    z0, ok0 = self.measure(base[..., :2] + drift)
    changed = np.linalg.norm(path - base, axis=-1) > 1e-6
    ground = z - self.origin[2]
    penetrating = path[..., 2] < ground - 0.005
    collision = changed & (
      path[..., 2] - ground < np.minimum(0, base[..., 2] - z0 + self.origin[2]) - 0.005
    )
    checks = {
      "already_in_contact": self.contact[side],
      "insufficient_support": margin < 1,
      "missed_target": miss > 0.025,
      "unobserved_swing": (changed & (~ok | (penetrating & ~ok0))).any(),
      "reduced_clearance": (ok & ok0 & collision).any(),
    }
    return [name for name, failed in checks.items() if failed]


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--checkpoint", type=Path, required=True)
  p.add_argument("--scorer", type=Path, required=True)
  p.add_argument("--output", type=Path, required=True)
  p.add_argument("--motion", default="walk3_subject3")
  p.add_argument("--terrain-seed", type=int, default=1807)
  p.add_argument("--first", nargs="+", type=int, default=[1400, 3400, 5400])
  p.add_argument("--steps", type=int, default=450)
  p.add_argument(
    "--kinematic-phase",
    action="store_true",
    help="Detect nominal contacts from both ankle speed and sole height",
  )
  p.add_argument(
    "--paired-self-filter",
    action="store_true",
    help="Compare old/new maps for the same learned selector; audit ray retention",
  )
  p.add_argument(
    "--self-depth-filter",
    action="store_true",
    help="Use mesh filtering with a legacy scorer",
  )
  p.add_argument(
    "--compare-rules",
    action="store_true",
    help="Pair raw, ranked and outcome-only decisions on the same load-supervised weights",
  )
  p.add_argument(
    "--continuous-fork",
    action="store_true",
    help="Share the walking decision state across two raw controls and the learned selector",
  )
  p.add_argument(
    "--compare-projected-foot",
    action="store_true",
    help="Also check the predicted loaded footprint on the measured map",
  )
  args = p.parse_args()
  bundle = torch.load(args.scorer, weights_only=True, map_location="cpu")
  if (
    bundle["actor"] != digest(args.checkpoint / "actor.pt")
    or bundle["candidates"] != CANDIDATES.tolist()
  ):
    raise ValueError("Scorer must match its frozen Actor and candidate set")
  net = Scorer(
    len(bundle["weights"]["mean"]),
    force_labels=bundle.get("force_labels", False),
    predict_landing=bundle.get("predict_landing", False),
  )
  if args.compare_rules and (args.paired_self_filter or not net.force_labels):
    p.error("--compare-rules requires force labels and a fixed depth filter")
  if args.continuous_fork and (args.paired_self_filter or args.compare_rules):
    p.error("Continuous validation compares two raw controls and the learned selector")
  if args.compare_projected_foot and not (args.continuous_fork and net.predict_landing):
    p.error(
      "Projected-foot comparison requires continuous forks and landing predictions"
    )
  net.load_state_dict(bundle["weights"])
  net.eval()
  manifest = json.loads(Path("docs/experiments/lafan40_seed42.json").read_text())
  (clip,) = [c for c in manifest["clips"] if Path(c["path"]).stem == args.motion]
  manifest["clips"] = [clip]
  args.output.mkdir(parents=True, exist_ok=False)
  rows = []
  replay = partial(
    evaluate,
    args.checkpoint,
    manifest,
    device="cuda:0",
    rough_seed=args.terrain_seed,
    rough_scale=0.25,
    matched_scene=True,
    obstacle_scale=2,
    trench_width=0.3,
    leg_ablation="on",
  )
  for first in args.first:
    clip["local_start"] = first
    arms = (
      ("legacy", "filtered")
      if args.paired_self_filter
      else ("original", "geometric", "learned")
    )
    decision_path = args.output / f"decision-{first}.npz"
    if args.continuous_fork:
      torch.manual_seed(42)
      warm = LiveReference(Path(clip["path"]), True)
      warm.first, warm.only, warm.forced, warm.model, warm.map_seconds = (
        first,
        (-1, -1),
        0,
        None,
        0.8,
      )
      warm.filter_self_depth = args.self_depth_filter or bundle.get(
        "self_depth_filter", False
      )
      warm.force_labels = net.force_labels
      capture = DecisionFork(decision_path, capture=True)
      replay(
        args.output / f"approach-{first}.npz",
        save_starts=True,
        rollout_probe=warm,
        max_steps=capture.tick + 1,
        decision_fork=capture,
      )
      if not decision_path.is_file():
        rows.append(
          dict(
            arm="approach",
            first=first,
            steps=len(warm.frames),
            reached_decision=False,
            actor=bundle["actor"],
          )
        )
        (args.output / "results.json").write_text(json.dumps(rows, indent=2))
        continue
      clip["local_start"] = first + capture.tick
      arms = ("original", "original_repeat", "learned")
      if args.compare_projected_foot:
        arms += ("projected",)
    if args.compare_rules:
      arms = ("original", "learned", "outcome_only")
    for arm in arms:
      torch.manual_seed(42)
      probe = LiveReference(Path(clip["path"]), True)
      probe.first, probe.only, probe.forced, probe.map_seconds = (
        clip["local_start"],
        None,
        0,
        0.8,
      )
      probe.project_foot = arm == "projected"
      probe.predict_landing = net.predict_landing
      probe.force_labels = net.force_labels
      probe.terrain_trajectory = bundle.get("terrain_trajectory", False)
      probe.kinematic_phase = args.kinematic_phase
      probe.filter_self_depth = (
        arm == "filtered"
        if args.paired_self_filter
        else args.self_depth_filter or bundle.get("self_depth_filter", False)
      )
      if args.paired_self_filter:
        terrain = StepTrenchTerrain(
          landscape_seed=args.terrain_seed, obstacle_scale=2, trench_width=0.3
        )
        probe.audit_edges = torch.tensor(
          [x + s * w for x, w, _ in terrain.bands() for s in (-1, 1)], device="cuda:0"
        )
      probe.outcome_only = arm == "outcome_only"
      probe.model = (
        net
        if arm in ("learned", "legacy", "filtered", "outcome_only", "projected")
        else None
      )
      probe.geometric = arm == "geometric"
      restore = (
        DecisionFork(decision_path, capture=False) if args.continuous_fork else None
      )
      result = replay(
        args.output / f"start-{first}.npz",
        save_starts=arm == arms[0],
        max_steps=args.steps,
        rollout_probe=probe,
        decision_fork=restore,
      )
      if restore is not None:
        np.testing.assert_allclose(
          probe.initial_obs, warm.initial_obs, atol=1e-5, rtol=0
        )
        if arm.startswith("original"):
          np.testing.assert_allclose(
            restore.first_action, capture.first_action, atol=1e-5, rtol=0
          )
      terrain = StepTrenchTerrain(
        landscape_seed=args.terrain_seed,
        obstacle_scale=2,
        trench_width=0.3,
        height=0.0225,
        lateral_height=0.01,
      )
      edges = np.array([x + s * w for x, w, _ in terrain.bands() for s in (-1, 1)])
      ground = TerrainObservation(terrain)
      overhang = []
      bounds = []
      for q, *_ in probe.frames:
        probe.ik.data.qpos[:] = q
        mujoco.mj_kinematics(probe.ik.model, probe.ik.data)
        pts = probe.ik.sole_points()
        bounds.append(sole_bounds(probe.ik, pts[..., :2]))
        if probe.force_labels:
          z = ground.height_at(torch.tensor(pts[..., :2], dtype=torch.float32)).numpy()
          overhang.append((pts[..., 2] - z > 0.035).mean(axis=(1, 2)))
      contacts = np.array([frame[3] for frame in probe.frames])
      events = touchdown_margins(contacts, np.array(bounds), edges)
      if probe.force_labels:
        lo, hi = np.moveaxis(np.asarray(bounds), -1, 0)
        margins = 100 * np.maximum(lo[..., None] - edges, edges - hi[..., None]).min(-1)
        terminated = bool(result["per_motion"][0]["termination_terms"])
        for decision in probe.decisions:
          start, side = decision["start_step"], decision["foot"]
          stop = min(len(contacts), start + 52)
          if stop < start + 52 and not terminated:
            decision["landing"] = None
            continue
          sl = slice(start, stop)
          survived = stop - start == 52 and not (terminated and stop == len(contacts))
          decision["landing"] = landing_labels(
            contacts[sl, side],
            np.asarray(probe.upward_n)[sl, side],
            probe.body_weight_n,
            margins[sl, side],
            np.asarray(overhang)[sl, side],
            survived,
            expected_touch=decision["lead"],
          )
      row = dict(
        arm=arm,
        decision_sha=digest(decision_path) if restore is not None else None,
        decision_phase=clip["local_start"],
        self_depth_filter=probe.filter_self_depth,
        ray_counts=probe.ray_counts,
        touchdown_events=events,
        early_contacts=len(probe.touch_phase),
        first=first,
        steps=result["per_motion"][0]["steps"],
        decisions=probe.decisions,
        result=result["per_motion"][0],
        actor=bundle["actor"],
      )
      rows.append(row)
      (args.output / "results.json").write_text(json.dumps(rows, indent=2))
      print(
        "WINDOW",
        first,
        arm,
        row["steps"],
        sum(z["index"] != 0 for z in probe.decisions),
        flush=True,
      )


if __name__ == "__main__":
  main()
