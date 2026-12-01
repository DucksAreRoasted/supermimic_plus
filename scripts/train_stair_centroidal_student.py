"""Distill measured-terrain reference windows; split by entire stair placement and phase."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from supermimic.tasks.stair_centroidal_student import (
  StairCentroidalStudent,
  pose_edits,
  student_inputs,
)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("data", type=Path)
  parser.add_argument("output", type=Path)
  parser.add_argument("--epochs", type=int, default=450)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument(
    "--momentum-loss",
    action="store_true",
    help="Fit the teacher's native-rate force and angular momentum as well as pose.",
  )
  args = parser.parse_args()
  if args.momentum_loss:
    from probe_g1_terrain_reference import collision_scene
    from stair_student_momentum import moment_error, momentum_maps

    from supermimic.tasks.terrain_reference import TerrainLegReference

    model, _ = collision_scene(42, flat=True)
    ik = TerrainLegReference(model, None)
  dynamics = []
  torch.manual_seed(args.seed)
  rng = np.random.default_rng(args.seed)
  device = "cuda" if torch.cuda.is_available() else "cpu"
  rows = []
  actors = set()
  sources = {}
  for file in sorted(args.data.glob("*.npz")):
    with np.load(file, allow_pickle=False) as a:
      raw, teacher, phase = a["raw"], a["teacher"], a["phase"]
      x, base, yaw, _ = student_inputs(
        raw, phase[: len(raw)], a["events"], a["goals"], a["legs"], 0.02
      )
      y = pose_edits(base, teacher, yaw, a["legs"])
      if args.momentum_loss:
        dynamics.append(
          momentum_maps(ik, teacher, phase, a["events"], a["goals"], yaw, 0.02)
        )
      group = file.name.split("_")[0]
      actors.add(str(a["actor"].item()))
      rows.append((group, x, y))
      sources[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
  if len(actors) != 1:
    raise ValueError("Expected teacher data from exactly one frozen Actor")
  validation = {"left--4", "right-+4"}
  train = [i for i, r in enumerate(rows) if r[0] not in validation]
  valid = [i for i, r in enumerate(rows) if r[0] in validation]
  if not train or not valid:
    raise ValueError("Need complete training and validation placements")
  length = max(len(r[1]) for r in rows)

  def pad(a):
    return np.pad(a, ((0, length - len(a)),) + ((0, 0),) * (a.ndim - 1), mode="edge")

  x = torch.tensor(np.stack([pad(r[1]) for r in rows]), device=device)
  y = torch.tensor(np.stack([pad(r[2]) for r in rows]), device=device)
  mask = torch.tensor(
    np.stack([np.arange(length) < len(r[1]) for r in rows]), device=device
  )
  maps = [
    torch.tensor(np.stack([pad(a) for a in group]), device=device)
    for group in zip(*dynamics, strict=True)
  ]
  model = StairCentroidalStudent(x.shape[-1]).to(device)
  model.mean.copy_(x[train][mask[train]].mean(0))
  model.scale.copy_(x[train][mask[train]].std(0).clamp_min(0.035))
  model.edit_scale.copy_(y[train][mask[train]].std(0).clamp_min(0.012))
  opt = torch.optim.AdamW(model.parameters(), lr=0.001)

  def loss(ids):
    error = model(x[ids]) - y[ids]
    diff = error / model.edit_scale
    sel = mask[ids]
    cost = (
      F.smooth_l1_loss(diff[sel], torch.zeros_like(diff[sel]), beta=0.2)
      + 0.25 * diff.diff(dim=1)[sel[:, 1:]].abs().mean()
    )

    if args.momentum_loss:
      cost = cost + moment_error(error, *(m[ids] for m in maps), sel, 0.02)
    return cost

  args.output.mkdir(parents=True, exist_ok=True)
  manifest = dict(
    commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    seed=args.seed,
    epochs=args.epochs,
    momentum_loss=args.momentum_loss,
    actor_sha256=actors.pop(),
    training_windows=len(train),
    validation_windows=len(valid),
    validation=sorted(validation),
    input_hashes=sources,
    device=device,
  )
  (args.output / "training.json").write_text(json.dumps(manifest, indent=2))
  best = float("inf")
  for epoch in range(args.epochs):
    for chunk in np.array_split(
      rng.permutation(train), max(1, (len(train) + 15) // 16)
    ):
      opt.zero_grad()
      cost = loss(chunk)
      cost.backward()
      torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
      opt.step()
    with torch.no_grad():
      score = loss(valid).item()
    if score < best:
      best = score
      torch.save(
        dict(
          weights=model.state_dict(),
          features=x.shape[-1],
          actor_sha256=manifest["actor_sha256"],
          epoch=epoch + 1,
          validation_loss=score,
        ),
        args.output / "student.pt",
      )
    if epoch % 50 == 0:
      print(epoch + 1, score, flush=True)
  manifest.update(best_validation_loss=best)
  (args.output / "training.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
  main()
