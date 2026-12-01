"""Fit a paired reference-trajectory ranker; evaluate held-out branch selection."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from supermimic.tasks.reference_scorer import (
  CANDIDATES,
  Scorer,
  body_features,
  geometric_choice,
  select,
)


def quality(row):
  # Hierarchical units keep completion/transfer ahead of signed sole margin.
  return (
    float(row["steps"] == 52) * 6
    + float(row["transfer"]) * 3
    + (np.clip(row["margin"], -15, 15) / 15 if row["margin"] is not None else -2.0)
    - 0.5 * (row["overhang"] if row["overhang"] is not None else 1.0)
  )


def groups(path):
  output = []
  for file in sorted(path.glob("*/labels.json")):
    records = json.loads(file.read_text())
    if [r["candidate"] for r in records] != [*range(len(CANDIDATES)), 0]:
      raise ValueError(f"Incomplete intervention set in {file}")
    x = torch.tensor([r["x"] for r in records[:-1]], dtype=torch.float32)
    with np.load(file.parent / "starts.npz") as initial:
      x = torch.from_numpy(
        body_features(x.numpy(), initial["qpos"][0], initial["qvel"][0])
      )
    ok = torch.tensor([r["ok"] for r in records[:-1]], dtype=torch.float32)
    utility = torch.tensor([quality(r) for r in records[:-1]], dtype=torch.float32)
    noise = abs(quality(records[0]) - quality(records[-1]))
    output.append((file.parent.name, x, ok, utility, max(0.05, noise), records))
  if not output:
    raise ValueError(f"No labeled decision states in {path}")
  return output


def fit(train):
  torch.manual_seed(42)
  x = torch.stack([g[1] for g in train])
  labels = torch.stack([g[2] for g in train])
  util = torch.stack([g[3] for g in train])
  band = torch.tensor([g[4] for g in train])[:, None, None]
  better = (util[:, :, None] - util[:, None, :]) > band
  model = Scorer(x.shape[-1])
  model.mean.copy_(x.mean((0, 1)))
  model.std.copy_(x.flatten(0, 1).std(0).clamp_min(0.02))
  opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
  for _ in range(160):
    logits, scores = model(x).unbind(-1)
    delta = scores[:, :, None] - scores[:, None, :]
    loss = F.binary_cross_entropy_with_logits(logits, labels)
    if better.any():
      loss = loss + F.softplus(-delta[better]).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
  return model.eval()


def report(model, test):
  stats = []
  for i, (name, x, ok, u, noise, records) in enumerate(test):
    k = select(model, x.numpy())
    geo = geometric_choice(x.numpy())
    # Keep the actual visibility gate. Only the network receives another
    # decision's height/visibility patch for the same candidate index.
    other = x.clone()
    other[:, -30:] = test[(i + 1) % len(test)][1][:, -30:]
    shuffled = select(model, x.numpy(), score_features=other.numpy())
    with torch.no_grad():
      logits, scores = model(x).unbind(-1)
    pairs = u[:, None] - u[None, :] > noise
    concordant = (scores[:, None] > scores[None, :]) & pairs
    stats.append(
      dict(
        group=name,
        comparable_pairs=int(pairs.sum()),
        correctly_ordered=int(concordant.sum()),
        brier=float((logits.sigmoid() - ok).square().mean()),
        all_feasible_count=int(ok.sum()),
        chosen=k,
        geometric=geo,
        shuffled=shuffled,
        shuffled_ok=bool(ok[shuffled]),
        geometric_delta=float(u[geo] - u[0]),
        shuffled_delta=float(u[shuffled] - u[0]),
        chosen_margin=records[k]["margin"],
        raw_margin=records[0]["margin"],
        selected_ok=bool(ok[k]),
        raw_ok=bool(ok[0]),
        geometry_ok=bool(ok[geo]),
        any_ok=bool(ok.any()),
        delta=float(u[k] - u[0]),
        raw_quality=float(u[0]),
        selected_quality=float(u[k]),
        best_quality=float(u.max()),
        noise=float(noise),
      )
    )
  return stats


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("root", type=Path)
  args = p.parse_args()
  train, test = groups(args.root / "train"), groups(args.root / "test")
  profiles = {
    r.get("terrain_trajectory", False) for group in train + test for r in group[-1]
  }
  if len(profiles) != 1:
    raise ValueError("Train and test must use the same trajectory generator")
  filters = {
    r.get("self_depth_filter", False) for group in train + test for r in group[-1]
  }
  if len(filters) != 1:
    raise ValueError("Train and test must use the same depth filter")
  hashes = {r["actor"] for group in train + test for r in group[-1]}
  if len(hashes) != 1:
    raise ValueError("Expected a single frozen Actor")
  train_domains = {g[0].rsplit("-", 2)[0] for g in train}
  test_domains = {g[0].rsplit("-", 2)[0] for g in test}
  train_terrains = {g[0].rsplit("-", 2)[1] for g in train}
  test_terrains = {g[0].rsplit("-", 2)[1] for g in test}
  if train_domains & test_domains or train_terrains & test_terrains:
    raise ValueError("Hold out both motion clips and terrain seeds")
  model = fit(train)
  torch.save(
    dict(
      self_depth_filter=filters.pop(),
      terrain_trajectory=profiles.pop(),
      weights=model.state_dict(),
      actor=hashes.pop(),
      candidates=CANDIDATES.tolist(),
    ),
    args.root / "scorer.pt",
  )
  result = dict(
    train_groups=len(train),
    test_groups=len(test),
    train=report(model, train),
    test=report(model, test),
  )
  (args.root / "ranking.json").write_text(json.dumps(result, indent=2))
  print(json.dumps(result["test"], indent=2))


if __name__ == "__main__":
  main()
