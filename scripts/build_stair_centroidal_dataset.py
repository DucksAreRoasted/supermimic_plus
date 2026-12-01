"""Generate contact-constrained teacher labels for stored training interventions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from probe_g1_terrain_reference import collision_scene
from stair_centroidal_preview import fit_centroidal_window

from supermimic.tasks.terrain_reference import TerrainLegReference


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("rollouts", type=Path)
  parser.add_argument("output", type=Path)
  args = parser.parse_args()
  model, _ = collision_scene(42, flat=True)
  ik = TerrainLegReference(model, None)
  args.output.mkdir(parents=True, exist_ok=True)
  for file in sorted(args.rollouts.glob("*/probe-*.json")):
    row = json.loads(file.read_text())
    windows = row["result"]["generated_windows"]
    if not windows:
      continue
    targets = next(plan["events"] for plan in row["plans"] if "features" in plan)
    with np.load(file.with_name(file.stem + "-plans.npz")) as saved:
      for window in windows:
        tick = window["tick"]
        poses = saved[f"q_{tick}"]
        phase = saved[f"phase_{tick}"]
        remaining = [event for event in targets if event["land"] > phase[0]]
        if not remaining:
          continue
        events = [(e["land"], e["side"]) for e in remaining]
        goals = [e["point"] for e in remaining]
        teacher, clock = fit_centroidal_window(ik, poses, phase, events, goals, 0.02)
        if len(teacher) == len(poses):
          continue
        output = args.output / f"{file.parent.name}_{file.stem}_{tick}.npz"
        np.savez_compressed(
          output,
          raw=poses,
          teacher=teacher,
          phase=clock,
          goals=goals,
          events=events,
          heading=row["heading"],
          legs=ik.qaddr,
          actor=row["actor_sha256"],
          source=hashlib.sha256(file.read_bytes()).hexdigest(),
        )


if __name__ == "__main__":
  main()
