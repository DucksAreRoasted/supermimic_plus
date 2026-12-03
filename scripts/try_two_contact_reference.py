"""Collect, fit and evaluate a two-contact reference on disjoint stair placements."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from eval_g1_gap_reference import GapScene, intervals
from eval_g1_two_stairs import (
  StairCentroidalStudent,
  StairReferenceResidual,
  digest,
  evaluate,
)
from probe_g1_ankle_optimization import geometry
from torch.nn import functional as F
from two_contact_reference import SCALE, ContactNetwork, ContactTrial, local_vectors

from supermimic.tasks.walk_terrain import TwoStepTerrain

CK = Path("outputs/support-latent-formal-30k")
CASES = Path("outputs/stair-dynamics-final/paired-six")
STARTS = Path("outputs/g1-two-stairs-5af5175")
TEACHER = Path("docs/experiments/stair_reference_30k")
SEED = 42
EPOCHS = 140


class Descent(TwoStepTerrain):
  """Same two 8-cm drops and 36-cm middle tread as the paired obstacle panel."""

  def __call__(self, spec):
    import mujoco

    plane = next(g for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_PLANE)
    plane.pos[2] = -2 * self.rise
    for name, lo, hi, z, thickness in [
      ("walking_surface", -8, 0, 0, 0.16),
      ("stair_top", 0, self.tread, -self.rise, 0.08),
    ]:
      xy = np.asarray(self.entry) + (lo + hi) * 0.5 * self.forward
      spec.worldbody.add_geom(
        name=name,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[*xy, z - thickness / 2],
        size=[(hi - lo) / 2, 1.0, thickness / 2],
        quat=[np.cos(self.heading / 2), 0, 0, np.sin(self.heading / 2)],
        group=plane.group,
        contype=plane.contype,
        conaffinity=plane.conaffinity,
        friction=plane.friction,
        condim=plane.condim,
      )

  def height_at(self, xy):
    a = (xy - xy.new_tensor(self.entry)) @ xy.new_tensor(self.forward)
    b = (xy - xy.new_tensor(self.entry)) @ xy.new_tensor(
      [-self.forward[1], self.forward[0]]
    )
    return torch.where(
      (a >= -8) & (a <= 0) & (b.abs() <= 1),
      0.0,
      torch.where(
        (a >= 0) & (a <= self.tread) & (b.abs() <= 1), -self.rise, -2 * self.rise
      ),
    )


def metrics(p, course, kind):
  f = np.array([np.cos(course.heading), np.sin(course.heading)])
  site = np.array(p.actual_feet)
  x = (site[..., :2] - course.entry) @ f
  q = np.array(p.measured_poses)
  load = np.array(p.loads)
  floor = np.array(p.floor_load)
  pts = geometry(p.ik, q)[2].reshape(len(q), 2, -1, 3)
  r = np.repeat(p.ik.model.geom_size[p.ik.geom, 0], 5, axis=1)
  rear = ((pts[..., :2] - course.entry) @ f - r).min(-1)
  first = (
    (x >= 0)
    & (x <= course.tread)
    & (abs(site[..., 2] - (0.08 if kind == "up" else -0.08)) < 0.035)
    & (load[:, 0 if kind == "up" else 1] >= 25)
  )
  line = course.width if kind == "gap" else course.tread
  height = {"gap": 0, "down": -0.16, "up": 0.16}[kind]
  last = (abs(site[..., 2] - height) < 0.035) & (
    (floor if kind == "down" else load[:, 1]) >= 25
  )
  last &= (x >= line) if kind == "up" else (rear >= line)

  def events(mask):
    return sorted(
      (a, i, b) for i in (0, 1) for a, b in intervals(mask[:, i]) if b - a >= 2
    )

  mid, low = events(first), events(last)
  ordered = any(b > a and i != j for a, i, _ in mid for b, j, _ in low)
  stable = max((b - a + 1 for a, b in intervals(last.all(1))), default=0)
  if kind == "up":
    done = ordered and any(
      last[t : t + 20].all() and np.linalg.norm(q[t + 19, :3] - q[t, :3]) < 0.08
      for t in range(len(q) - 19)
    )
  else:
    done = (
      (kind == "gap" or ordered)
      and len(q) == 205
      and (rear[-20:] >= line).all()
      and len({i for _, i, _ in events(last[-20:])}) == 2
    )
  logged = p.commands.get(40, {})
  return dict(
    success=bool(done),
    first=mid if kind != "gap" else [],
    lower_or_far=low,
    bottom_contact=events(floor >= 25) if kind == "gap" else [],
    stable_s=0.02 * stable,
    n=len(q),
    phase40=p.phases[40] if len(q) > 40 else None,
    command40=logged.get("kind"),
    delta40=np.asarray(logged.get("offsets", [])).tolist(),
    commands={
      k: sum(cmd["kind"] == k for cmd in p.commands.values())
      for k in ["raw", "edit", "hold", "continue"]
    },
    pelvis_tracking_cm=float(
      100 * np.linalg.norm(q[:, :3] - np.array(p.issued)[:, :3], axis=1).mean()
    ),
  )


def labels(p, kind):
  """Use issued references, retaining two-event segments with physical support near both goals."""
  q, ref, phases = map(np.asarray, (p.measured_poses, p.issued, p.phases))
  load = np.maximum(np.array(p.loads).max(1), p.floor_load)
  if kind == "gap":
    load = np.array(p.loads).max(1)  # A trench-bottom strike is a failed landing.
  ankles = geometry(p.ik, ref)[0]
  actual = geometry(p.ik, q)[0]
  rows = []
  for t, now, events, axes, patch, state in p.examples:
    delta = np.zeros((2, 10))
    prior, prior_wall = now, t
    for j, (land, side, _off, _) in enumerate(events):
      loc = np.flatnonzero((np.arange(len(q)) > prior_wall) & (phases >= land))
      if not len(loc):
        break
      tick = loc[0]
      support = np.arange(max(t, tick - 5), min(len(q), tick + 13))
      good = (load[support, side] >= 25) & (
        np.linalg.norm(actual[support, side] - ankles[tick, side], axis=1) < 0.13
      )
      if not any(b - a >= 2 for a, b in intervals(good)):
        break
      delta[j, :2] = (ankles[tick, side, :2] - p.xyz[land, side, :2]) @ axes
      delta[j, 2] = np.log((tick - prior_wall) / (land - prior))
      swing = np.arange(max(t, prior_wall), tick + 1)
      ids = np.rint(phases[swing]).astype(int)
      delta[j, 3] = (
        np.max(ankles[swing, side, 2] - p.xyz[ids, side, 2])
        if tick > prior_wall
        else 0.0
      )
      delta[j, 4:7] = local_vectors(ref[tick, :3] - p.raw[land, :3], axes)
      vel = (
        ref[tick, :3] - ref[tick - 1, :3] - (p.raw[land, :3] - p.raw[land - 1, :3])
      ) / p.dt
      delta[j, 7:] = local_vectors(vel, axes)
      prior, prior_wall = land, tick
    else:
      rows.append((patch, state, (delta / SCALE).clip(-1, 1)))
  return rows


def demonstrated_descent(p, stats):
  """Recover late but successful landings using their physical, rather than nominal, times."""
  if not stats["success"] or stats["terrain"] != "down" or p.arm != "raw":
    return []
  rows = []
  poses = np.array(p.measured_poses)
  ankles = geometry(p.ik, poses)[0]
  for tick, now, events, axes, patch, state in p.examples:
    land, side, off, _ = events[0]
    if land < now + 3 or land - now > 40:
      continue
    physical = next(
      (
        (a, b)
        for a, i, _ in stats["first"]
        for b, j, _ in stats["lower_or_far"]
        if tick < a < b
        and i == side
        and j == events[1][1]
        and abs(a - land) <= 32
        and abs(b - events[1][0]) <= 40
      ),
      None,
    )
    if physical is None:
      continue
    edit = np.zeros((2, 10))
    prev, nominal_prev = tick, now
    for k, (frame, (land, side, _off, _)) in enumerate(
      zip(physical, events, strict=True)
    ):
      edit[k, :2] = (ankles[frame, side, :2] - p.xyz[land, side, :2]) @ axes
      edit[k, 2] = np.log((frame - prev) / (land - nominal_prev))
      mid = (prev + frame) // 2
      edit[k, 3] = ankles[mid, side, 2] - p.xyz[int((nominal_prev + land) / 2), side, 2]
      edit[k, 4:7] = local_vectors(poses[frame, :3] - p.raw[land, :3], axes)
      velocity = (
        (poses[frame, :3] - poses[frame - 3, :3])
        - (p.raw[land, :3] - p.raw[land - 3, :3])
      ) / (3 * p.dt)
      edit[k, 7:] = local_vectors(velocity, axes)
      prev, nominal_prev = frame, land
    rows.extend(
      [(patch, state, (edit / SCALE).clip(-1, 1)), (patch, state, np.zeros_like(edit))]
    )
  return rows


def episode(args, kind, side, offset, arm, network=None, replay=None):
  case = side + "-+0"
  directory = CASES / case
  setup = json.loads((directory / "dynamics-preview.json").read_text())
  f = np.array([np.cos(setup["heading"]), np.sin(setup["heading"])])
  entry = np.array(setup["entry"]) + (offset / 100 - (0.05 if kind == "gap" else 0)) * f
  course = {"up": TwoStepTerrain, "down": Descent, "gap": GapScene}[kind](
    entry=tuple(entry), heading=setup["heading"]
  )
  clip, start = directory / "walk2_subject1.npz", STARTS / case / "starts.npz"
  torch.manual_seed(SEED)
  transfer = getattr(args, "transfer", "anchors")
  p = ContactTrial(clip, arm, network, replay, args.prefix, transfer=transfer)
  w = torch.load(TEACHER / "reference.pt", map_location="cpu", weights_only=True)
  s = torch.load(
    TEACHER / "whole_body/momentum.pt", map_location="cpu", weights_only=True
  )
  actor_hash = digest(CK / "actor.pt")
  if not actor_hash == s["actor_sha256"] == w["actor_sha256"]:
    raise ValueError("Unexpected actor")
  p.policy = StairReferenceResidual().eval()
  p.policy.load_state_dict(w["state_dict"])
  p.student = StairCentroidalStudent(s["features"]).eval()
  p.student.load_state_dict(s["weights"])
  proto = dict(
    seed=SEED,
    clips=[dict(path=str(clip), sha256=digest(clip), frames=250, local_start=0)],
  )
  result = evaluate(
    CK,
    proto,
    start,
    args.device,
    max_steps=205 if replay is None else min(205, max(replay) + p.period),
    matched_scene=True,
    scene_terrain=course,
    rollout_probe=p,
  )
  stats = metrics(p, course, kind)
  stats.update(
    prefix=args.prefix,
    transfer=transfer,
    terrain=kind,
    offset=offset,
    side=side,
    arm=arm,
    actor_sha256=actor_hash,
    clip_sha256=digest(clip),
    start_sha256=digest(start),
    entry=list(entry),
    termination=result["per_motion"][0]["termination_terms"],
  )
  folder = args.output / args.mode / f"{kind}-{side}-{offset:+d}" / arm
  folder.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(
    folder / "tracking.npz",
    actual=p.measured_poses,
    reference=p.issued,
    phase=p.phases,
    tread=p.loads,
    floor=p.floor_load,
  )
  (folder / "metrics.json").write_text(json.dumps(stats, indent=2))
  if p.rejections:
    (folder / "candidate-audit.json").write_text(json.dumps(p.rejections))
  if args.mode == "collect":
    rows = labels(p, kind) + demonstrated_descent(p, stats)
    if rows:
      a, b, c = map(np.stack, zip(*rows, strict=False))
      np.savez_compressed(folder / "samples.npz", patch=a, state=b, edit=c)
    print("samples", len(rows), flush=True)
  print(
    "RESULT",
    kind,
    side,
    offset,
    arm,
    stats["n"],
    stats["success"],
    stats["commands"],
    flush=True,
  )
  return p.commands


def fit(args):
  files = sorted((args.output / "collect").glob("*/*/samples.npz"))
  sets = [np.load(f) for f in files]
  patch, state, target = [
    torch.as_tensor(
      np.concatenate([b[k] for b in sets]), dtype=torch.float32, device=args.device
    )
    for k in ("patch", "state", "edit")
  ]
  zero = target.abs().amax((1, 2)) < 0.03
  if zero.all() or not zero.any():
    raise ValueError("Both physical nominal and edited examples required")
  torch.manual_seed(SEED)
  model = ContactNetwork(state.shape[1]).to(args.device)
  (args.output / "fit.json").write_text(
    json.dumps(
      dict(
        seed=SEED,
        epochs=EPOCHS,
        device=args.device,
        actor_sha256=digest(CK / "actor.pt"),
        lr=0.002,
        optimizer="AdamW",
        batch=64,
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        samples=len(target),
        zero=int(zero.sum()),
        sources={
          str(f): dict(sha256=digest(f), n=len(b["edit"]))
          for f, b in zip(files, sets, strict=True)
        },
      ),
      indent=2,
    )
  )
  opt = torch.optim.AdamW(model.parameters(), lr=0.002)
  for _ in range(EPOCHS):
    for batch in torch.randperm(len(target), device=args.device).split(64):
      edits, score = model(patch[batch], state[batch])
      err = (edits - target[batch, None]).square().mean((2, 3))
      best, index = err.min(dim=1)
      which = torch.where(zero[batch], 0, index + 1)
      loss = best.mean() + 0.05 * err.mean() + 0.15 * F.cross_entropy(score, which)
      opt.zero_grad()
      loss.backward()
      opt.step()
  torch.save(
    dict(model=model.state_dict(), state_dim=state.shape[1]), args.output / "network.pt"
  )


def main():
  cli = argparse.ArgumentParser(description=__doc__)
  cli.add_argument("mode", choices=["collect", "fit", "eval"])
  cli.add_argument("--output", type=Path, required=True)
  cli.add_argument("--device", default="cuda:0")
  cli.add_argument(
    "--terrain", nargs="+", choices=["up", "down", "gap"], default=["down", "up", "gap"]
  )
  cli.add_argument(
    "--transfer",
    choices=("anchors", "clearance", "force", "review", "checked", "adaptive"),
    default="anchors",
  )
  cli.add_argument("--prefix", type=int, choices=range(0, 41, 4), default=0)
  cli.add_argument("--offset", type=int, nargs="+")
  cli.add_argument("--side", choices=["left", "right"])
  args = cli.parse_args()
  args.output.mkdir(parents=True, exist_ok=True)
  torch.set_num_threads(1)
  if args.mode == "fit":
    return fit(args)
  model = None
  if args.mode == "eval" and args.transfer != "adaptive":
    ck = torch.load(args.output / "network.pt", weights_only=True, map_location="cpu")
    model = ContactNetwork(ck["state_dim"]).eval()
    model.load_state_dict(ck["model"])
  for terrain in args.terrain:
    for shift in args.offset or ([-4, 4, 12] if args.mode == "collect" else [8]):
      side = args.side or ("left" if args.mode == "collect" else "right")
      if args.mode == "collect":
        for arm in ["raw", "teacher"]:
          episode(args, terrain, side, shift, arm)
      else:
        for arm in ["raw", "rule"]:
          episode(args, terrain, side, shift, arm)
        commands = episode(args, terrain, side, shift, "full", model)
        episode(args, terrain, side, shift, "feet", model, commands)


if __name__ == "__main__":
  main()
