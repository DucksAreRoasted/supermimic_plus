"""Paired horizontal foothold / bilateral modulation ablation on a saved G1 start."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from eval_g1_rolling_reference import PhaseLockedReference, digest
from eval_scene_flat_regression import evaluate
from scipy.ndimage import binary_closing


class FootholdProbe(PhaseLockedReference):
  def bind(self, sim, command, feet):
    super().bind(sim, command, feet)
    self.phase = self.first
    self.frames = []
    self.choices = {}
    self.events = []
    for foot in range(2):
      stance = binary_closing(self.clearance[:, foot] < 0.035, structure=np.ones(3))
      edges = np.diff(np.r_[False, stance, False].astype(int))
      spans = [
        (a, b)
        for a, b in zip(
          np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True
        )
        if b - a >= 4
      ]
      self.events.append(list(zip(spans[:-1], spans[1:], strict=True)))

  def choose(self, foot, touchdown):
    # Probe the sole and a small surrounding margin using camera memory only.
    rot = self.rot[touchdown, foot]
    forward = rot[:2, 0].copy()
    forward /= max(np.linalg.norm(forward), 1e-6)
    lateral = np.array([-forward[1], forward[0]])
    offsets = np.array(
      [
        x * forward + y * lateral
        for x in (0.0, -0.04, 0.04, -0.08, 0.08)
        for y in (0.0, -0.035, 0.035)
      ]
    )
    taps = np.array(
      [[x, y, 0.0] for x in (-0.065, 0.0, 0.075, 0.14) for y in (-0.045, 0.0, 0.045)]
    )
    xy = (self.xyz[touchdown, foot] + self.origin + taps @ rot.T)[:, :2]
    points = torch.as_tensor(
      xy[None] + offsets[:, None], dtype=torch.float32, device=self.device
    )
    heights, valid = self.memory.at_world(points[None])
    heights, valid = heights[0].cpu().numpy(), valid[0].cpu().numpy()
    spread = np.ptp(heights, axis=1)
    # Require measured evidence of an edge at the nominal target before moving.
    if valid[0].sum() < 4 or np.ptp(heights[0, valid[0]]) < 0.035:
      return np.zeros(2)
    ok = valid.all(1) & (spread < 0.03)
    if not ok.any():
      return np.zeros(2)
    score = np.linalg.norm(offsets, axis=1) + 0.5 * spread
    return offsets[np.argmin(np.where(ok, score, np.inf))]

  def horizontal_offsets(self, ids):
    if not self.horizontal:
      return None
    shift = np.zeros((len(ids), 2, 2))
    for foot, events in enumerate(self.events):
      previous = np.zeros(2)
      for (_, takeoff), (land, end) in events:
        if takeoff > ids[-1]:
          break
        key = (foot, land)
        if end > ids[0]:
          # Lock once a useful target is visible, or when entering contact.
          if key not in self.choices and self.phase < land and land - self.phase <= 24:
            selected = self.choose(foot, land)
            if np.any(selected) or land - self.phase <= self.period:
              self.choices[key] = selected
          offset = self.choices.get(key, np.zeros(2))
          mask = (ids >= takeoff) & (ids < end)
          u = np.clip((ids[mask] - takeoff) / max(1, land - takeoff), 0.0, 1.0)
          alpha = (u * u * (3 - 2 * u))[:, None]
          shift[mask, foot] = previous * (1 - alpha) + offset * alpha
        previous = self.choices.get(key, np.zeros(2))
    return shift

  def adapt(self, obs, representation, times, aux):
    phase = self.phase
    assert int(times[0]) == phase
    super().adapt(obs, representation, times, aux)
    ref = self.last[self.step % self.period] if self.use_window else self.raw[phase]
    self.frames.append(
      (
        self.sim.sim.data.qpos[0].cpu().numpy().copy(),
        self.raw[phase].copy(),
        ref.copy(),
        self.contact.copy(),
      )
    )


def main():
  p = argparse.ArgumentParser(description=__doc__)
  for name in ("checkpoint", "starts", "output"):
    p.add_argument("--" + name, required=True, type=Path)
  p.add_argument(
    "--manifest", type=Path, default=Path("docs/experiments/lafan40_seed42.json")
  )
  p.add_argument("--motion", default="walk2_subject1")
  p.add_argument("--first", type=int, default=1975)
  p.add_argument("--steps", type=int, default=450)
  args = p.parse_args()
  args.output.mkdir(parents=True, exist_ok=True)
  manifest = json.loads(args.manifest.read_text())
  (clip,) = [c for c in manifest["clips"] if Path(c["path"]).stem == args.motion]
  clip["local_start"] = args.first
  manifest["clips"] = [clip]
  for arm, xy, leg in [
    ("A", False, "off"),
    ("B", False, "on"),
    ("C", True, "off"),
    ("D", True, "on"),
  ]:
    torch.manual_seed(manifest["seed"])
    probe = FootholdProbe(Path(clip["path"]), True)
    probe.first, probe.horizontal = args.first, xy
    result = evaluate(
      args.checkpoint,
      manifest,
      args.starts,
      "cuda:0",
      rough_seed=1802,
      rough_scale=0.25,
      matched_scene=True,
      obstacle_scale=2,
      trench_width=0.3,
      max_steps=args.steps,
      leg_ablation=leg,
      rollout_probe=probe,
    )
    choices = [
      dict(side=int(side), frame=int(frame), xy=offset.tolist())
      for (side, frame), offset in probe.choices.items()
    ]
    np.savez_compressed(
      args.output / f"{arm}.npz",
      **dict(
        zip(
          ("q", "raw", "target", "contact"),
          map(np.asarray, zip(*probe.frames, strict=True)),
          strict=True,
        )
      ),
    )
    (args.output / f"{arm}.json").write_text(
      json.dumps(
        dict(
          result=result,
          choices=choices,
          actor_sha256=digest(args.checkpoint / "actor.pt"),
          start_sha256=digest(args.starts),
          first=args.first,
          horizontal=xy,
          leg=leg,
        ),
        indent=2,
      )
    )
    print(arm, result["per_motion"][0], flush=True)


if __name__ == "__main__":
  main()
