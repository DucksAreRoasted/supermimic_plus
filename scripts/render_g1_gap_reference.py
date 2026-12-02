"""Render the paired reference and measured motion saved by eval_g1_gap_reference."""

import argparse
import json
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def render(out):
  p = json.loads((out / "before/plans.json").read_text())
  angle = p["heading"]
  fw = np.array([np.cos(angle), np.sin(angle)])
  entry = np.array(p["entry"])
  width = p["width"]
  W, H = 500, 188
  m = mj.MjModel.from_binary_path(str(out / "scene.mjb"))
  m.vis.map.znear = 0.003
  m.vis.headlight.ambient[:] = [0.53, 0.53, 0.53]
  m.vis.headlight.diffuse[:] = [0.68, 0.68, 0.68]
  m.geom_matid[m.geom("terrain").id] = -1
  m.geom_rgba[m.geom("terrain").id] = [0.28, 0.32, 0.34, 1.0]
  for side, clr in [("left", [0.86, 0.44, 0.55, 1]), ("right", [0.18, 0.77, 0.78, 1])]:
    for i in range(m.ngeom):
      if (
        m.body(m.geom_bodyid[i]).name.endswith(side + "_ankle_roll_link")
        and m.geom_group[i] <= 2
      ):
        m.geom_rgba[i] = clr
        m.geom_matid[i] = -1
  data = mj.MjData(m)
  ren = mj.Renderer(m, H, W)
  cam = mj.MjvCamera()
  cam.azimuth = np.degrees(angle) + 90 + 4
  cam.elevation = -7
  cam.distance = 2.67
  fpath = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
  hdr, tag, tiny = [ImageFont.truetype(fpath, size, index=2) for size in (21, 17, 14)]
  white = "#ecf1f4"
  pink = "#f486a9"
  teal = "#36d8de"
  A = [np.load(out / k / "tracking.npz") for k in ("before", "after")]
  cols = ("reference", "measured_qpos")
  geom = {
    (j, k): np.load(out / n / (k + "-geometry.npz"))
    for j, n in enumerate(("before", "after"))
    for k in cols
  }
  ww = 2 * W
  hh = 632
  ff = subprocess.Popen(
    [
      "ffmpeg",
      "-hide_banner",
      "-loglevel",
      "error",
      "-y",
      "-f",
      "rawvideo",
      "-pix_fmt",
      "rgb24",
      "-s",
      f"{ww}x{hh}",
      "-framerate",
      "25",
      "-i",
      "-",
      "-c:v",
      "libx264",
      "-threads",
      "2",
      "-crf",
      "19",
      "-pix_fmt",
      "yuv420p",
      "-movflags",
      "+faststart",
      str(out / "gap-comparison.mp4"),
    ],
    stdin=subprocess.PIPE,
  )
  for t in range(min(len(a["phase"]) for a in A)):
    im = Image.new("RGB", (ww, hh), "#142530")
    d = ImageDraw.Draw(im)
    d.text((10, 3), "G1 越沟   ·   宽 30 cm，深 15 cm", font=hdr, fill=white)
    d.text(
      (ww - 235, 6), f"控制帧 {t:03}   |   {t * 0.02:.2f} 秒", font=tag, fill=white
    )
    base_xy = np.mean([a["measured_qpos"][t, :2] for a in A], axis=0)
    cam.lookat[:] = [*(base_xy + 0.06 * fw), 0.54]
    for j, label in enumerate(("原参考", "整足支撑与两步落点修正")):
      d.text((j * W + 12, 34), label, font=hdr, fill=white)
      for row, k in enumerate(cols):
        y = 64 + row * 265
        x = j * W
        data.qpos[:] = A[j][k][t]
        mj.mj_forward(m, data)
        ren.update_scene(data, camera=cam)
        im.paste(Image.fromarray(ren.render()), (x, y))
        d.rectangle(
          (x + 4, y + 3, x + (90 if not row else 179), y + 24), fill="#142530"
        )
        d.text(
          (x + 9, y + 3),
          "下发参考" if not row else "冻结 30K 实际执行",
          fill=white,
          font=tag,
        )
        g = geom[j, k]
        yy = y + H
        d.rectangle((x, yy, x + W, yy + 68), fill="#233743")

        # Fixed side view of the lowest material points along each capsule.
        def sx(s, left=x):
          return left + W * 0.47 + s * 225

        def sy(z, top=yy):
          return top + 31 - z * 150

        d.polygon(
          [
            (x, sy(0)),
            (sx(0), sy(0)),
            (sx(0), sy(-0.15)),
            (sx(width), sy(-0.15)),
            (sx(width), sy(0)),
            (x + W, sy(0)),
            (x + W, yy + 65),
            (x, yy + 65),
          ],
          fill="#716f63",
        )
        for side, col in enumerate((pink, teal)):
          pt = g["pts"][t, side].reshape(-1, 5, 3)
          s = (pt[..., :2] - entry) @ fw
          for ss, zz in zip(s, pt[..., 2], strict=True):
            d.line(
              [(sx(s0), sy(z)) for s0, z in zip(ss, zz, strict=True)], fill=col, width=3
            )
        if row:
          load = max(0.0, A[j]["tread_load"][t, 1, 1])
          d.text(
            (x + 7, yy + 44), f"对岸右脚载荷   {load:.0f} N", font=tiny, fill=white
          )
    d.line((W, 34, W, 590), fill="#87969b", width=2)
    d.text((11, 601), "左脚", font=tag, fill=pink)
    d.text((72, 601), "右脚", font=tag, fill=teal)
    d.text(
      (140, 601),
      "侧视图按沟沿固定   ·   0.5 倍速   ·   相同起点与权重",
      font=tag,
      fill=white,
    )
    if t == 100:
      im.save(out / "frame-100.png")
    ff.stdin.write(im.tobytes())
  ff.stdin.close()
  assert ff.wait() == 0
  ren.close()


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  render(parser.parse_args().directory)
