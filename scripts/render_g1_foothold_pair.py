"""Render the paired closed loops and score projected sole clearance at touchdown."""

import argparse
import json
from pathlib import Path

import imageio.v2 as io
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from supermimic.tasks.terrain_reference import TerrainLegReference
from supermimic.tasks.walk_terrain import StepTrenchTerrain


def sole_bounds(ik, xy):
  radii = ik.model.geom_size[ik.geom, 0]
  return np.stack(
    ((xy[..., 0].min(-1) - radii).min(-1), (xy[..., 0].max(-1) + radii).max(-1)), axis=1
  )


def touchdown_margins(contact, bounds, edges):
  events = []
  for t in range(3, len(contact) - 1):
    for side in range(2):
      if not contact[t - 3 : t, side].any() and contact[t : t + 2, side].all():
        lo, hi = bounds[t, side]
        margin = np.maximum(lo - edges, edges - hi).min()
        events.append(dict(t=t, side=side, margin_cm=float(margin * 100)))
  return events


def score(folder, model, edges, arms="ABCD"):
  ik = TerrainLegReference(model, None)
  runs, report = {}, {}
  for arm in arms:
    run = dict(np.load(folder / f"{arm}.npz"))
    info = json.loads((folder / f"{arm}.json").read_text())
    for key in ("raw", "target", "q"):
      center, bounds = [], []
      for pose in run[key]:
        ik.data.qpos[:] = pose
        mj.mj_kinematics(model, ik.data)
        xy = ik.sole_points()[..., :2]
        center.append(xy.mean(axis=(1, 2)))
        bounds.append(sole_bounds(ik, xy))
      run[key + "xy"] = np.asarray(center)
      if key == "q":
        run["bounds"] = np.asarray(bounds)
    contact = run["contact"]
    events = touchdown_margins(contact, run["bounds"], edges)
    run["events"] = events
    runs[arm] = run
    margins = [e["margin_cm"] for e in events]
    shifted = [c for c in info["choices"] if np.linalg.norm(c["xy"]) > 0]
    report[arm] = dict(
      steps=len(contact),
      choices=shifted,
      touchdowns=len(events),
      straddles=sum(x <= 0 for x in margins),
      worst_cm=min(margins, default=None),
      events=events,
    )
  for off, on in [("A", "C"), ("B", "D")]:
    if off not in runs or on not in runs:
      continue
    baseline, changed = runs[off], runs[on]
    projected = []
    for c in report[on]["choices"]:
      land = c["frame"] - json.loads((folder / f"{on}.json").read_text())["first"]
      side = c["side"]
      contacts = []
      for run in (baseline, changed):
        near = [
          e["t"]
          for e in run["events"]
          if e["side"] == side and abs(e["t"] - land) <= 12
        ]
        if not near:
          break
        contacts.append(min(near, key=lambda t: abs(t - land)))
      if len(contacts) == 2:
        i, j = contacts
        unit = c["xy"] / np.linalg.norm(c["xy"])
        actual = changed["qxy"][j, side] - baseline["qxy"][i, side]
        projected.append(
          dict(
            frame=c["frame"],
            planned_cm=float(np.linalg.norm(c["xy"]) * 100),
            projected_cm=float((actual @ unit) * 100),
            contacts=contacts,
          )
        )
    report[on]["paired_shift"] = projected
  return runs, report


def render(folder, model, bands, runs):
  font = ImageFont.truetype(
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 18, index=2
  )
  data = mj.MjData(model)
  cam = mj.MjvCamera()
  travel = runs["A"]["raw"][-1, :2] - runs["A"]["raw"][0, :2]
  cam.azimuth = np.degrees(np.arctan2(travel[1], travel[0])) + 75
  cam.distance, cam.elevation = 2.85, -14
  colors = ["#bfc6ca", "#ffb84c", "#42edda"]
  with (
    mj.Renderer(model, height=224, width=352) as renderer,
    io.get_writer(
      folder / "paired.mp4", fps=25, codec="libx264", quality=8, macro_block_size=1
    ) as writer,
  ):
    for t in range(0, max(len(d["q"]) for d in runs.values()), 2):
      canvas = Image.new("RGB", (1120, 552), "#14232e")
      draw = ImageDraw.Draw(canvas)
      for index, (arm, d) in enumerate(runs.items()):
        x, y = (index % 2) * 560, (index // 2) * 276
        label = f"{arm}   水平选点{'开' if index >= 2 else '关'}   双腿调节{'开' if index % 2 else '关'}"
        draw.text((x + 5, y + 2), label, font=font, fill="white")
        if t >= len(d["q"]):
          draw.text((x + 10, y + 60), "本组已结束", font=font, fill="white")
          continue
        data.qpos[:] = d["q"][t]
        mj.mj_forward(model, data)
        cam.lookat[:] = data.qpos[:3]
        cam.lookat[2] -= 0.15
        renderer.update_scene(data, cam)
        canvas.paste(Image.fromarray(renderer.render()), (x, y + 28))
        # World-aligned inset centered on the same nominal pelvis across all panels.
        cx, cy = d["raw"][t, :2]
        inset = Image.new("RGB", (206, 224), "#23353c")
        pen = ImageDraw.Draw(inset)

        def pixel(xy, cx=cx, cy=cy):
          return (103 + (xy[0] - cx) * 155, 112 - (xy[1] - cy) * 155)

        for center, half, h in bands:
          a, b = pixel((center - half, cy))[0], pixel((center + half, cy))[0]
          pen.rectangle(
            (a, 0, b, 224), fill="#574b3b" if h > 0 else "#29465d", outline="#afae95"
          )
        for e in d["events"]:
          if not 0 <= t - e["t"] < 90:
            continue
          for key, col, r in zip(
            ("rawxy", "targetxy", "qxy"), colors, (7, 5, 3), strict=True
          ):
            px, py = pixel(d[key][e["t"], e["side"]])
            pen.ellipse((px - r, py - r, px + r, py + r), outline=col, width=2)
        canvas.paste(inset, (x + 352, y + 28))
        draw.text(
          (x + 4, y + 251), f"{t * 0.02:.2f}s    触地脚印", font=font, fill="white"
        )
        for j, (name, col) in enumerate(
          zip(("原始", "计划", "实际"), colors, strict=True)
        ):
          draw.text((x + 359 + j * 64, y + 251), name, font=font, fill=col)
      writer.append_data(np.asarray(canvas))


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("folder", type=Path)
  parser.add_argument("scene", type=Path)
  args = parser.parse_args()
  model = mj.MjModel.from_binary_path(str(args.scene))
  bands = StepTrenchTerrain(
    landscape_seed=1802, obstacle_scale=2, trench_width=0.3
  ).bands()
  edges = np.array(
    [center + sign * half for center, half, _ in bands for sign in (-1, 1)]
  )
  runs, report = score(args.folder, model, edges)
  (args.folder / "metrics.json").write_text(json.dumps(report, indent=2))
  render(args.folder, model, bands, runs)


if __name__ == "__main__":
  main()
