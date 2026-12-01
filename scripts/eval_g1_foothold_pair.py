"""Paired horizontal foothold / bilateral modulation ablation on a saved G1 start."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from eval_g1_rolling_reference import PhaseLockedReference, digest
from eval_scene_flat_regression import evaluate
from scipy.ndimage import binary_closing

from supermimic.tasks.geometric_foothold import DepthFreeSpace, GeometricFoothold


class FootholdProbe(PhaseLockedReference):
  respect_early_contact = False

  def bind(self, sim, command, feet):
    super().bind(sim, command, feet)
    self.phase = self.first
    self.frames = []
    self.choices = {}
    self.early_contacts = {}
    self.events = []
    self.diagnostics = []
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
          mask = (ids >= takeoff) & (ids < end)
          u = np.clip((ids[mask] - takeoff) / max(1, land - takeoff), 0.0, 1.0)
          alpha = (u * u * (3 - 2 * u))[:, None]
          if (
            self.respect_early_contact
            and takeoff <= self.phase < land
            and self.contact[foot]
          ):
            # The physical foot can land before the reference clock. Do not keep
            # increasing the swing offset after seeing contact.
            if key not in self.early_contacts:
              u_contact = (self.phase - takeoff) / max(1, land - takeoff)
              self.early_contacts[key] = u_contact**2 * (3 - 2 * u_contact)
              self.choices.setdefault(key, np.zeros(2))
          if key in self.early_contacts:
            alpha = np.minimum(alpha, self.early_contacts[key])
          shift[mask, foot] = previous * (1 - alpha)
          if (
            self.respect_early_contact
            and self.phase < land
            and key not in self.early_contacts
            and key in self.choices
            and np.any(self.choices[key])
          ):
            self.choices[key] = self.choose_geometry(
              foot, land, end, ids, shift, mask, alpha, self.choices[key]
            )
          if key not in self.choices and self.phase < land and land - self.phase <= 24:
            if isinstance(self, GeometricFoothold):
              selected = self.choose_geometry(foot, land, end, ids, shift, mask, alpha)
            else:
              selected = self.choose(foot, land)
            if np.any(selected) or land - self.phase <= self.period:
              self.choices[key] = selected
          shift[mask, foot] += self.choices.get(key, np.zeros(2)) * alpha
        fraction = self.early_contacts.get(key, 1.0)
        previous = (
          previous * (1 - fraction) + self.choices.get(key, np.zeros(2)) * fraction
        )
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


class GeometryProbe(GeometricFoothold, FootholdProbe):
  respect_early_contact = True
  ray_clearance = False

  def observe_map(self, aux):
    super().observe_map(aux)
    if self.free_space is not None and bool(self.camera.refresh_mask[0]):
      from scipy.spatial.transform import Rotation

      data = self.camera.data
      mat = Rotation.from_quat(
        data.quat_w_world[0].cpu().numpy(), scalar_first=True
      ).as_matrix()
      self.free_space.record(
        self.step,
        data.pos_w[0].cpu().numpy(),
        mat,
        data.output["distance_to_image_plane"][0, ..., 0].cpu().numpy(),
      )

  def bind(self, sim, command, feet):
    super().bind(sim, command, feet)
    self.memory.max_age = round(self.map_seconds / sim.step_dt)
    self.free_space = None
    if self.ray_clearance:
      self.free_space = DepthFreeSpace(
        self.camera.ray_directions[0].cpu().numpy(),
        self.camera.ray_starts[0].cpu().numpy(),
        tuple(self.camera.image_shape),
        self.memory.max_age,
      )

    # Increasing the horizon requires invalidating unobserved cells at the new age.
    self.memory.reset(torch.ones(1, device=self.device, dtype=torch.bool))


class OracleGeometryProbe(GeometryProbe):
  """Diagnostic upper bound on map quality; Actor and vertical IK still see camera data."""

  def bind(self, sim, command, feet):
    super().bind(sim, command, feet)
    from supermimic.tasks.walk_terrain import TerrainObservation

    self.oracle_ground = TerrainObservation(sim.cfg.scene.spec_fn).to(self.device)

  def measure(self, xy):
    if not self.use_oracle:
      return super().measure(xy)
    points = torch.as_tensor(xy, dtype=torch.float32, device=self.device)
    heights = self.oracle_ground.height_at(points).cpu().numpy()
    return heights, np.ones_like(heights, dtype=bool)

  def choose_geometry(self, *args):
    self.use_oracle = self.oracle_control
    selected = super().choose_geometry(*args)
    primary = self.diagnostics[-1]
    if self.shadow_oracle:
      # Score the exact same state, candidates, vertical IK, history and reference
      # window twice. Only the support / swing map changes; no simulator advance.
      self.use_oracle = not self.oracle_control
      super().choose_geometry(*args)
      primary["alternate_map"] = self.diagnostics.pop()
    self.use_oracle = self.oracle_control
    return selected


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
  p.add_argument(
    "--geometry",
    action="store_true",
    help="Use odometry-aligned terrain and post-IK support checks in the paired experiment",
  )
  p.add_argument(
    "--save-start",
    action="store_true",
    help="Create a new paired start for the first requested arm",
  )
  p.add_argument("--arms", nargs="+", choices=list("ABCD"), default=list("ABCD"))
  p.add_argument(
    "--oracle-support",
    action="store_true",
    help="Geometry diagnostic using the known heightfield only for candidate scoring",
  )
  p.add_argument(
    "--shadow-map",
    action="store_true",
    help="Also score the alternate map at exactly the same decision state, without executing it",
  )
  p.add_argument(
    "--map-seconds",
    type=float,
    default=0.8,
    help="Static measured terrain retention in geometry mode",
  )
  p.add_argument(
    "--ray-clearance",
    action="store_true",
    help="Check airborne sole samples against recent depth images when terrain below is unknown",
  )
  args = p.parse_args()
  if not 0 < args.map_seconds <= 3:
    p.error("map retention must be in (0, 3] seconds")
  if (
    args.oracle_support or args.shadow_map or args.ray_clearance
  ) and not args.geometry:
    p.error("Support-map and ray-clearance options require --geometry")
  probe_type = (
    OracleGeometryProbe
    if (args.oracle_support or args.shadow_map)
    else GeometryProbe
    if args.geometry
    else FootholdProbe
  )
  args.output.mkdir(parents=True, exist_ok=True)
  manifest = json.loads(args.manifest.read_text())
  (clip,) = [c for c in manifest["clips"] if Path(c["path"]).stem == args.motion]
  clip["local_start"] = args.first
  manifest["clips"] = [clip]
  save_start = args.save_start
  for arm, xy, leg in [
    ("A", False, "off"),
    ("B", False, "on"),
    ("C", True, "off"),
    ("D", True, "on"),
  ]:
    if arm not in args.arms:
      continue
    torch.manual_seed(manifest["seed"])
    probe = probe_type(Path(clip["path"]), True)
    probe.ray_clearance = args.ray_clearance
    probe.map_seconds = args.map_seconds
    probe.oracle_control, probe.shadow_oracle = args.oracle_support, args.shadow_map
    probe.first, probe.horizontal = args.first, xy
    result = evaluate(
      args.checkpoint,
      manifest,
      args.starts,
      "cuda:0",
      save_starts=save_start,
      rough_seed=1802,
      rough_scale=0.25,
      matched_scene=True,
      obstacle_scale=2,
      trench_width=0.3,
      max_steps=args.steps,
      leg_ablation=leg,
      rollout_probe=probe,
    )
    save_start = False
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
          geometry=args.geometry,
          oracle_support=args.oracle_support,
          shadow_map=args.shadow_map,
          ray_clearance=args.ray_clearance,
          map_seconds=args.map_seconds if args.geometry else None,
          decisions=probe.diagnostics,
          replan_ms=[v["planning_ms"] for v in probe.plans],
          early_contacts=[
            dict(foot=int(k[0]), land=int(k[1]), fraction=float(v))
            for k, v in probe.early_contacts.items()
          ],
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
