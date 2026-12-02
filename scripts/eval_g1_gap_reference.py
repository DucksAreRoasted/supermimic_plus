"""Replay the showcase trench with the original and gap-aware online references."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from eval_g1_two_stairs import (
  DynamicStairPreview,
  StairCentroidalStudent,
  StairReferenceResidual,
  digest,
  evaluate,
)
from probe_g1_ankle_optimization import geometry
from probe_g1_terrain_reference import Scene, load_env_cfg

from supermimic.tasks.terrain_reference import TerrainLegReference
from supermimic.tasks.walk_terrain import TwoStepTerrain


class GapScene(TwoStepTerrain):
  """The two bank names match the contact-force channels of the frozen-policy probe."""

  width = 0.30
  depth = 0.15

  def support_region(self, xy):
    """0 and 1 identify the two box tops. The exposed collision plane returns -1."""
    dx, dy = xy[..., 0] - self.entry[0], xy[..., 1] - self.entry[1]
    c, s = self.forward
    along, across = dx * c + dy * s, dy * c - dx * s
    near = (along >= -8) & (along <= 0) & (abs(across) <= 2)
    far = (along >= self.width) & (along <= 8) & (abs(across) <= 2)
    return near * 1 + far * 2 - 1

  def __call__(self, spec):
    plane = next(g for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_PLANE)
    plane.pos[2] = -self.depth
    for name, lo, hi in [
      ("walking_surface", -8.0, 0.0),
      ("stair_top", self.width, 8.0),
    ]:
      center = self.entry + (lo + hi) / 2 * self.forward
      spec.worldbody.add_geom(
        name=name,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[*center, -self.depth / 2],
        size=[(hi - lo) / 2, 2, self.depth / 2],
        quat=[np.cos(self.heading / 2), 0, 0, np.sin(self.heading / 2)],
        group=plane.group,
        contype=plane.contype,
        conaffinity=plane.conaffinity,
        friction=plane.friction,
        condim=plane.condim,
        rgba=[0.57, 0.65, 0.69, 1],
      )

  def height_at(self, xy):
    return (self.support_region(xy) < 0).to(xy.dtype) * -self.depth


class DepthProbe(DynamicStairPreview):
  def replan(self):
    # Score in a known scene coordinate system; these samples never enter the planner.
    z, seen = self.sample(self.probe_xy)
    self.samples.append((self.step, z, seen))
    return super().replan()


def intervals(mask):
  changes = np.flatnonzero(np.diff(np.r_[False, mask, False]))
  return np.column_stack((changes[::2], changes[1::2] - 1)).tolist()


def score(model, scene, track, output):
  ik = TerrainLegReference(model, None)
  radius = np.repeat(model.geom_size[ik.geom, 0], 5, axis=1)
  results = {}
  for field in ("reference", "measured_qpos"):
    pts = geometry(ik, np.asarray(track[field]))[2].reshape(len(track[field]), 2, -1, 3)
    along = (pts[..., :2] - scene.entry) @ scene.forward
    lo = (along - radius).min(-1)
    hi = (along + radius).max(-1)
    z = pts[..., 2].min(-1)
    far = lo >= scene.width
    row = dict(
      both_far=intervals(far.all(1)),
      right_far=intervals(far[:, 1]),
      fully_far_low=intervals(far[:, 1] & (np.abs(z[:, 1]) < 0.035)),
      low_over_gap=intervals(
        (lo[:, 1] > 0) & (hi[:, 1] < scene.width) & (z[:, 1] < 0.035)
      ),
    )
    if field == "measured_qpos":
      row.update(
        far_full_load=intervals(
          far[:, 1] & (np.asarray(track["tread_load"])[:, 1, 1] >= 25)
        ),
        floor_load=intervals(np.asarray(track["floor_load"])[:, 1] >= 25),
      )
    np.savez_compressed(output / (field + "-geometry.npz"), lo=lo, hi=hi, z=z, pts=pts)
    results[field] = row
  return results


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--case",
    type=Path,
    default=Path("outputs/stair-dynamics-final/paired-six/right-+8"),
  )
  parser.add_argument(
    "--starts",
    type=Path,
    default=Path("outputs/g1-two-stairs-5af5175/right-+8/starts.npz"),
  )
  parser.add_argument(
    "--actor", type=Path, default=Path("outputs/support-latent-formal-30k")
  )
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--device", default="cuda:0")
  args = parser.parse_args()
  args.output.mkdir(parents=True, exist_ok=True)
  original = json.loads((args.case / "dynamics-preview.json").read_text())
  heading = original["heading"]
  direction = np.array([np.cos(heading), np.sin(heading)])
  scene = GapScene(
    entry=tuple(np.array(original["entry"]) - 0.05 * direction), heading=heading
  )
  clip = args.case / "walk2_subject1.npz"
  protocol = dict(
    seed=42,
    clips=[dict(path=str(clip), sha256=digest(clip), frames=250, local_start=0)],
  )
  cfg = load_env_cfg("SuperMimic-GenCoord-G1", play=True)
  cfg.scene.num_envs = 1
  cfg.scene.spec_fn = scene
  model = Scene(cfg.scene, device="cpu").compile()
  mujoco.mj_saveModel(model, str(args.output / "scene.mjb"))
  weights = Path("docs/experiments/stair_reference_30k")
  reference = torch.load(
    weights / "reference.pt", weights_only=True, map_location="cpu"
  )
  momentum = torch.load(
    weights / "whole_body/momentum.pt", weights_only=True, map_location="cpu"
  )
  actor_hash = digest(args.actor / "actor.pt")
  if not actor_hash == momentum["actor_sha256"] == reference["actor_sha256"]:
    raise ValueError("Frozen 30K checkpoint mismatch")
  ss = np.arange(-0.6, 1.01, 0.025)
  yy = np.array([-0.16, -0.10, -0.04, 0.02, 0.08, 0.14, 0.20])
  probes = (
    scene.entry
    + ss[:, None, None] * direction
    + yy[None, :, None] * np.array([-direction[1], direction[0]])
  )
  for label in ("before", "after"):
    output = args.output / label
    output.mkdir(exist_ok=True)
    torch.manual_seed(42)
    trial = DepthProbe(clip, True)
    trial.plan_gaps = label == "after"
    trial.probe_xy = probes
    trial.samples = []
    trial.policy = StairReferenceResidual().eval()
    trial.policy.load_state_dict(reference["state_dict"])
    trial.student = StairCentroidalStudent(momentum["features"]).eval()
    trial.student.load_state_dict(momentum["weights"])
    result = evaluate(
      args.actor,
      protocol,
      args.starts,
      args.device,
      max_steps=205,
      matched_scene=True,
      scene_terrain=scene,
      rollout_probe=trial,
    )
    track = dict(
      reference=trial.issued,
      measured_qpos=trial.measured_poses,
      phase=trial.phases,
      floor_load=trial.floor_load,
      tread_load=trial.loads,
      sole=trial.actual_feet,
    )
    np.savez_compressed(output / "tracking.npz", **track)
    np.savez_compressed(
      output / "depth.npz",
      along=ss,
      lateral=yy,
      ticks=[v[0] for v in trial.samples],
      z=[v[1] for v in trial.samples],
      known=[v[2] for v in trial.samples],
    )
    row = dict(
      start_sha256=digest(args.starts),
      actor_sha256=actor_hash,
      clip_sha256=digest(clip),
      heading=heading,
      entry=scene.entry,
      width=scene.width,
      depth=scene.depth,
      termination=result["per_motion"][0]["termination_terms"],
      events=trial.events,
      plans=trial.plans,
    )
    (output / "plans.json").write_text(json.dumps(row, indent=2))
    (output / "metrics.json").write_text(
      json.dumps(score(model, scene, track, output), indent=2)
    )


if __name__ == "__main__":
  main()
