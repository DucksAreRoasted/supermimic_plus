"""Fit bounded trajectory edits to paired, frozen-Actor stair rollouts."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from supermimic.tasks.stair_reference_residual import StairReferenceResidual


def geometry_cost(windows):
  cost = 0.0
  for window in windows:
    cost = max(
      cost, min(8.0, 125 * max(0.0, window["max_stair_penetration_m"] - 0.002))
    )
    for e in window["landings"]:
      error = max(
        0.0,
        -e["margin_m"],
        e["stance_drift_m"] - 0.005,
        e["touch_error_m"] - 0.006,
        e["landing_xy_error_m"] - 0.01,
      )
      cost = max(cost, min(12.0, 100 * error))
  return cost


def sequence_score(row, lead):
  """Reward support in order and distinguish a clean follow-through from a retry."""
  r = row["result"]
  events = r["loaded_events"]
  first = r["first_tread"]
  lead_ok = first is not None and first["side"] == lead
  opposite = next(
    ((t, h) for t, s, h in events if lead_ok and t > first["tick"] and s != lead), None
  )
  second = opposite[0] if opposite and opposite[1] == 2 else None
  third = next(
    (
      t
      for t, s, h in events
      if second is not None and t > second and s == lead and h == 2
    ),
    None,
  )
  retry = third is not None and any(
    second < t < third and s == lead and h == 1 for t, s, h in events
  )
  clean = third is not None and not retry
  return (
    -geometry_cost(r.get("generated_windows", []))
    + 2 * lead_ok
    + 3 * (second is not None)
    + 3 * clean
    + 5 * (r["success"] and clean)
    + 1.5 * r["success"]
    + min(0.4, r["max_double_support_s"]) / 0.4
    - min(4.0, 50 * r["geometry"]["peak_penetration_m"])
    - 0.025 * r["geometry"]["frames_over_5mm"]
  )


def load_groups(folder):
  observations, targets, groups, actors = [], [], [], set()
  probe_names = None
  for scene in sorted(folder.iterdir()):
    if not scene.is_dir():
      continue
    names = {p.name for p in scene.glob("probe-*.json")}
    if probe_names is None:
      probe_names = names
    elif names != probe_names:
      raise ValueError(f"Incomplete paired probe set in {scene}")
    records = []
    start_hashes = set()
    for file in sorted(scene.glob("probe-*.json")):
      row = json.loads(file.read_text())
      entry = next((p for p in row["plans"] if "residual" in p), None)
      if entry is None:
        continue
      actors.add(row["actor_sha256"])
      start_hashes.add(row["starts_sha256"])
      records.append(
        (file, entry, sequence_score(row, int(scene.name.startswith("right"))))
      )
    if not records:
      continue
    baseline = next((r for r in records if not np.any(r[1]["residual"])), None)
    if baseline is None or len(start_hashes) != 1 or len(records) < 2:
      raise ValueError(f"Missing paired zero or interventions for {scene}")
    best = max(records, key=lambda r: r[2])
    # Prefer zero if a nonzero edit buys less than half a contact milestone.
    selected = best if best[2] - baseline[2] >= 1 else baseline
    observations.append(baseline[1]["features"])
    targets.append(selected[1]["residual"])
    groups.append(
      dict(
        scene=scene.name,
        selected=selected[0].name,
        score=selected[2],
        baseline_score=baseline[2],
        scores={r[0].name: r[2] for r in records},
        input_sha256={
          r[0].name: hashlib.sha256(r[0].read_bytes()).hexdigest() for r in records
        },
      )
    )
  if len(actors) != 1 or len(groups) < 2:
    raise ValueError("Need paired scenes from one frozen Actor")
  return torch.tensor(observations), torch.tensor(targets), groups, actors.pop()


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("data", type=Path)
  parser.add_argument("output", type=Path)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--epochs", type=int, default=350)
  args = parser.parse_args()
  x, y, groups, actor = load_groups(args.data)
  torch.manual_seed(args.seed)
  model = StairReferenceResidual()
  model.mean.copy_(x.mean(0))
  model.scale.copy_(x.std(0, unbiased=False).clamp_min(0.05))
  optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.015)
  for _ in range(args.epochs):
    prediction = model(x)
    loss = (
      F.smooth_l1_loss(prediction, y, beta=0.2) + 0.015 * prediction.square().mean()
    )
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
  args.output.mkdir(parents=True, exist_ok=True)
  commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
  manifest = dict(
    commit=commit,
    seed=args.seed,
    epochs=args.epochs,
    architecture="24-32-4",
    actor_sha256=actor,
    labels=groups,
    loss=float(loss.detach()),
  )
  torch.save(
    dict(state_dict=model.state_dict(), actor_sha256=actor, commit=commit),
    args.output / "reference.pt",
  )
  (args.output / "training.json").write_text(json.dumps(manifest, indent=2))
  print(
    f"Trained on {len(groups)} paired entry states with {sum(len(g['scores']) for g in groups)} rollouts"
  )


if __name__ == "__main__":
  main()
