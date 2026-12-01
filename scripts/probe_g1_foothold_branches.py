"""Intervene at a common saved mid-swing reset, then close the loop per candidate."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from eval_g1_foothold_pair import GeometryProbe
from eval_g1_rolling_reference import digest
from eval_scene_flat_regression import evaluate
from render_g1_foothold_pair import sole_bounds, touchdown_margins

from supermimic.tasks.walk_terrain import StepTrenchTerrain


class ForcedCandidate(GeometryProbe):
  # Intentionally intervene even when a production gate would veto the candidate.
  respect_early_contact = False

  def bind(self, sim, command, feet):
    super().bind(sim, command, feet)
    if not any(
      previous[1] <= self.first < self.land == stance[0]
      for previous, stance in self.events[self.side]
    ):
      raise ValueError("Branch start must lie in the specified nominal swing")

  def choose_geometry(self, foot, land, *args):
    if (foot, land) != (self.side, self.land):
      return np.zeros(2)
    forward = self.rot[land, foot, :2, 0].copy()
    forward /= np.linalg.norm(forward)
    return self.dx * forward + self.dy * np.array([-forward[1], forward[0]])

  def adapt(self, obs, representation, times, aux):
    if self.step == 0:
      self.initial = {
        k: v.cpu().numpy().copy() for k, v in obs.items() if torch.is_tensor(v)
      }
      self.initial["qvel"] = self.sim.sim.data.qvel[0].cpu().numpy().copy()
    super().adapt(obs, representation, times, aux)


def landing_event(ik, q, contact, side, phase):
  bands = StepTrenchTerrain(
    landscape_seed=1802, obstacle_scale=2, trench_width=0.3
  ).bands()
  edges = np.array([x + sign * w for x, w, _ in bands for sign in (-1, 1)])
  bounds = []
  for pose in q:
    ik.data.qpos[:] = pose
    mujoco.mj_kinematics(ik.model, ik.data)
    bounds.append(sole_bounds(ik, ik.sole_points()[..., :2]))
  events = touchdown_margins(contact, np.array(bounds), edges)
  near = [e for e in events if e["side"] == side and abs(e["t"] - phase) <= 12]
  return min(near, key=lambda e: abs(e["t"] - phase), default=None)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--checkpoint", type=Path, required=True)
  p.add_argument("--output", type=Path, required=True)
  p.add_argument("--land", type=int, default=2129)
  p.add_argument("--side", type=int, choices=(0, 1), default=1)
  p.add_argument("--ahead", type=int, default=12)
  p.add_argument("--steps", type=int, default=52)
  args = p.parse_args()
  if not 1 <= args.ahead <= 24 or args.steps <= args.ahead:
    p.error("Branch within the 24-frame lookahead and run past nominal touchdown")
  args.output.mkdir(parents=True, exist_ok=False)
  first = args.land - args.ahead
  manifest = json.loads(Path("docs/experiments/lafan40_seed42.json").read_text())
  (clip,) = [c for c in manifest["clips"] if Path(c["path"]).stem == "walk2_subject1"]
  manifest["clips"] = [clip]
  clip["local_start"] = first
  lattice = [
    (x, y) for x in (0.0, -0.04, 0.04, -0.08, 0.08) for y in (0.0, -0.035, 0.035)
  ]
  reference = None
  rows = []
  for i, (dx, dy) in enumerate([*lattice, (0.0, 0.0)]):
    torch.manual_seed(manifest["seed"])
    probe = ForcedCandidate(Path(clip["path"]), True)
    probe.first, probe.horizontal, probe.map_seconds = first, True, 0.8
    probe.side, probe.land, probe.dx, probe.dy = args.side, args.land, dx, dy
    result = evaluate(
      args.checkpoint,
      manifest,
      args.output / "starts.npz",
      "cuda:0",
      save_starts=i == 0,
      rough_seed=1802,
      rough_scale=0.25,
      matched_scene=True,
      obstacle_scale=2,
      trench_width=0.3,
      max_steps=args.steps,
      leg_ablation="on",
      rollout_probe=probe,
    )
    if reference is None:
      reference = probe.initial
    q, raw, target, contact = map(np.asarray, zip(*probe.frames, strict=True))
    np.savez_compressed(
      args.output / f"branch-{i:02}.npz", q=q, raw=raw, target=target, contact=contact
    )
    max_diff = {
      k: float(np.max(np.abs(v - reference[k]))) for k, v in probe.initial.items()
    }
    if max(max_diff.values()) > 1e-5:
      raise RuntimeError(f"Branch initial observations differ: {max_diff}")
    entry = dict(
      landing=landing_event(probe.ik, q, contact, args.side, args.ahead),
      branch=i,
      offset=[dx, dy],
      land=args.land,
      side=args.side,
      first=first,
      initial_max_diff=max_diff,
      actor_sha256=result["actor_sha256"],
      starts_sha256=digest(args.output / "starts.npz"),
      result=result["per_motion"][0],
    )
    rows.append(entry)
    (args.output / "branches.json").write_text(json.dumps(rows, indent=2))
    print("branch", i, entry["result"]["steps"], max_diff, flush=True)


if __name__ == "__main__":
  main()
