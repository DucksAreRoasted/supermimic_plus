"""A low-step walking course with matching MuJoCo and differentiable geometry."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class WalkTerrain:
  """Repeating ramps and low step edges with optional transverse ridges."""

  height: float = 0.05
  phase_cells: int = 0
  cell_size: float = 0.05
  half_cells: int = 320
  half_width: float = 16.0
  lateral_height: float = 0.0

  def cross_profile(self) -> np.ndarray:
    if self.lateral_height < 0:
      raise ValueError("Cross-slope amplitude must be nonnegative")
    if not self.lateral_height:
      return np.zeros(2, dtype=np.float32)
    y = np.linspace(-self.half_width, self.half_width, 129)
    return (
      self.lateral_height * np.sin(2 * np.pi * y / 1.6 + self.phase_cells * 0.11)
    ).astype(np.float32)

  def profile(self) -> np.ndarray:
    """Unclipped elevation; low portions lie beneath the original ground plane."""
    if self.height < 0 or self.cell_size <= 0 or self.half_width <= 0:
      raise ValueError(
        "Expected a nonnegative course height and positive width and cell size"
      )
    phase = (np.arange(-self.half_cells, self.half_cells + 1) + self.phase_cells) % 80
    # Each 4 m cycle includes a long ramp, a level area and a one-cell step edge.
    return np.interp(
      phase,
      [0, 9, 25, 32, 48, 55, 56, 66, 67, 79],
      [
        -0.02,
        -0.02,
        self.height,
        self.height,
        -0.02,
        -0.02,
        self.height,
        self.height,
        -0.02,
        -0.02,
      ],
    ).astype(np.float32)

  def surface(self) -> np.ndarray:
    return self.profile()[None, :] + self.cross_profile()[:, None]

  def __call__(self, spec: mujoco.MjSpec) -> None:
    surface = self.surface()
    if self.height == 0 and self.lateral_height == 0:
      return
    (ground,) = [g for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_PLANE]
    lo, hi = float(surface.min()), float(surface.max())
    normalized = (surface - lo) / (hi - lo)
    field = spec.add_hfield(
      name="walking_course",
      size=[self.cell_size * self.half_cells, self.half_width, hi - lo, 0.02],
      ncol=surface.shape[1],
      nrow=surface.shape[0],
      userdata=normalized.flatten().tolist(),
    )
    spec.worldbody.add_geom(
      name="walking_surface",
      type=mujoco.mjtGeom.mjGEOM_HFIELD,
      hfieldname=field.name,
      pos=(0, 0, lo),
      contype=ground.contype,
      conaffinity=ground.conaffinity,
      friction=ground.friction,
      condim=ground.condim,
    )


@dataclass(frozen=True)
class IrregularWalkTerrain(WalkTerrain):
  """Independent two-dimensional rough ground for testing beyond periodic courses."""

  landscape_seed: int = 1

  def surface(self):
    rng = np.random.default_rng(self.landscape_seed)
    x = np.arange(-self.half_cells, self.half_cells + 1) * self.cell_size
    y = np.linspace(-self.half_width, self.half_width, 257)

    def layer(spacing):
      gx = np.arange(x.min() - spacing, x.max() + 2 * spacing, spacing)
      gy = np.arange(y.min() - spacing, y.max() + 2 * spacing, spacing)
      vertices = rng.uniform(-1.0, 1.0, size=(len(gy), len(gx)))
      along_x = np.stack([np.interp(x, gx, row) for row in vertices])
      return np.stack([np.interp(y, gy, col) for col in along_x.T], axis=1)

    return (
      self.height * (0.35 + 0.8 * layer(0.52)) + self.lateral_height * layer(0.21)
    ).astype(np.float32)


@dataclass(frozen=True)
class StepTrenchTerrain(IrregularWalkTerrain):
  """Low platforms and narrow depressions interleaved with ordinary rough ground."""

  obstacle_scale: float = 1.0
  trench_width: float = 0.24

  @property
  def floor(self):
    return min(-0.12, -0.05 * self.obstacle_scale - 0.02)

  def bands(self):
    rng = np.random.default_rng(self.landscape_seed + 3100)
    centers = np.arange(-14.0, 14.1, 1.5) + rng.uniform(-0.22, 0.22, 19)
    return [(float(c), 0.25 if i % 2 == 0 else self.trench_width / 2,
             (0.05 if i % 2 == 0 else -0.05) * self.obstacle_scale)
            for i, c in enumerate(centers) if abs(c) > 0.45]

  def support_region(self, xy):
    """Label strips separated by designed trenches; -1 marks forbidden support."""
    x, y = xy[..., 0], xy[..., 1]
    cuts = [(c, w) for c, w, dz in self.bands() if dz < 0]
    region = np.searchsorted([c for c, _ in cuts], x)
    for center, half_width in cuts:
      region = np.where(abs(x - center) <= half_width, -1, region)
    return np.where(abs(y) <= self.half_width, region, 0)

  def surface(self):
    z = np.maximum(super().surface(), 0)
    x = np.arange(-self.half_cells, self.half_cells + 1) * self.cell_size
    for center, half_width, delta in self.bands():
      z[:, abs(x - center) <= half_width] += delta
    # Blend the margins into the backing plane, including beyond the finite field.
    y = np.linspace(-self.half_width, self.half_width, len(z))
    edge = np.minimum((x[-1] - abs(x))[None,:], (self.half_width - abs(y))[:,None])
    return (self.floor + np.clip(edge / 0.5, 0, 1) * (z - self.floor)).astype(np.float32)

  def __call__(self, spec):
    (plane,) = [g for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_PLANE]
    plane.pos[2] = self.floor
    super().__call__(spec)


class TerrainObservation(nn.Module):
  """Query the same collision height field at a real or imagined root pose (wxyz)."""

  num_features = 15

  def __init__(self, terrain: WalkTerrain):
    super().__init__()
    self.box_stairs = terrain if isinstance(terrain, TwoStepTerrain) else None
    self.cell_size = terrain.cell_size
    self.half_width = terrain.half_width
    self.half_cells = terrain.half_cells
    self.cross_slopes = bool(terrain.lateral_height)
    self.floor = getattr(terrain, "floor", 0.0)
    self.grade = getattr(terrain, "grade", 0.0)
    grid = (
      torch.from_numpy(terrain.surface())
      if isinstance(terrain, IrregularWalkTerrain)
      else None
    )
    self.register_buffer("surface_grid", grid, persistent=False)
    self.register_buffer(
      "cross_profile", torch.from_numpy(terrain.cross_profile()), persistent=False
    )
    self.register_buffer(
      "profile", torch.from_numpy(terrain.profile()), persistent=False
    )
    ahead = torch.tensor([-0.25, 0.0, 0.25, 0.50, 0.75])
    lateral = torch.tensor([-0.18, 0.0, 0.18])
    self.register_buffer(
      "offsets", torch.cartesian_prod(ahead, lateral), persistent=False
    )

  def height_at(self, xy: torch.Tensor) -> torch.Tensor:
    if self.box_stairs is not None:
      return self.box_stairs.height_at(xy)
    if self.grade:
      return self.grade * xy[..., 0]
    u = xy[..., 0] / self.cell_size + self.half_cells
    inside = (
      (u >= 0) & (u <= 2 * self.half_cells) & (xy[..., 1].abs() <= self.half_width)
    )
    left = u.floor().long().clamp(0, 2 * self.half_cells - 1)
    if self.surface_grid is not None:
      # MuJoCo splits each rectangular heightfield cell along its (0,0)-(1,1) diagonal.
      grid = self.surface_grid
      v = (xy[..., 1] / self.half_width + 1.0) * ((grid.shape[0] - 1) / 2)
      bottom = v.floor().long().clamp(0, grid.shape[0] - 2)
      dx = (u - left).clamp(0, 1)
      dy = (v - bottom).clamp(0, 1)
      lower = grid[bottom, left]
      corner = grid[bottom + 1, left + 1]
      mid = torch.where(dx >= dy, grid[bottom, left + 1], grid[bottom + 1, left])
      high = torch.maximum(dx, dy)
      low = torch.minimum(dx, dy)
      h = (1 - high) * lower + (high - low) * mid + low * corner
      return torch.where(inside, h.clamp_min(self.floor), self.floor)
    profile = self.profile.to(dtype=xy.dtype)
    h = torch.lerp(profile[left], profile[left + 1], (u - left).clamp(0.0, 1.0))
    if self.cross_slopes:
      last = len(self.cross_profile) - 1
      v = (xy[..., 1] / self.half_width + 1.0) * (last / 2)
      bottom = v.floor().long().clamp(0, last - 1)
      cross = self.cross_profile.to(dtype=xy.dtype)
      h = h + torch.lerp(
        cross[bottom],
        cross[bottom + 1],
        (v - bottom).clamp(0.0, 1.0),
      )
    return torch.where(inside, h.clamp_min(self.floor), self.floor)

  def forward(self, root: torch.Tensor) -> torch.Tensor:
    w, x, y, z = root[..., 3:7].unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    c, s = yaw.cos().unsqueeze(-1), yaw.sin().unsqueeze(-1)
    dx, dy = self.offsets.unbind(-1)
    world = root[..., None, :2] + torch.stack([c * dx - s * dy, s * dx + c * dy], -1)
    return self.height_at(world)

  def features(self, root: torch.Tensor) -> torch.Tensor:
    """Use decimeters for network inputs; collision geometry stays in meters."""
    return self(root) * 10.0


@dataclass(frozen=True)
class TwoStepTerrain(WalkTerrain):
  """Two box treads along the approach direction, including vertical risers."""

  entry: tuple[float, float] = (0.8, 0.0)
  heading: float = 0.0
  rise: float = 0.08
  tread: float = 0.36
  platform: float = 3.0
  half_width: float = 0.5

  @property
  def forward(self):
    return np.array([np.cos(self.heading), np.sin(self.heading)])

  def __call__(self, spec):
    plane = next(g for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_PLANE)
    forward = self.forward
    for name, start, end, height in (
      ("walking_surface", 0.0, self.tread, self.rise),
      ("stair_top", self.tread, self.tread + self.platform, 2 * self.rise),
    ):
      xy = self.entry + (start + end) * 0.5 * forward
      spec.worldbody.add_geom(
        name=name,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[*xy, height / 2],
        size=[(end - start) / 2, self.half_width, height / 2],
        quat=[np.cos(self.heading / 2), 0, 0, np.sin(self.heading / 2)],
        group=plane.group,
        contype=plane.contype,
        conaffinity=plane.conaffinity,
        friction=plane.friction,
        condim=plane.condim,
      )

  def height_at(self, xy):
    d = xy - xy.new_tensor(self.entry)
    c, s = np.cos(self.heading), np.sin(self.heading)
    along = d[..., 0] * c + d[..., 1] * s
    across = -d[..., 0] * s + d[..., 1] * c
    inside = (
      (across.abs() <= self.half_width)
      & (along >= 0)
      & (along <= self.tread + self.platform)
    )
    return inside * self.rise * (1 + (along >= self.tread).to(xy.dtype))
