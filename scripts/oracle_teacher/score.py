import csv

import numpy as np
from paths import formal
from paths import out as p

rows = []
swings = []
for src in sorted(p.glob("*-raw.npz")):
  seed, scene, _ = src.stem.split("-")
  other = p / f"{seed}-{scene}-teacher.npz"
  if not other.exists():
    continue
  group = [dict(np.load(n)) for n in (src, other)]
  n = min(len(g["q"]) for g in group)
  clip = np.load(formal / "multiseed/1716" / scene / "walk2_subject1.npz")
  ref = group[0]["ref"]
  gap = group[0]["gap"]
  np.testing.assert_array_equal(ref, group[1]["ref"])
  rows2 = []
  for f in (0, 1):
    dif = np.diff(np.r_[False, gap[:, f] > 0.02, False].astype(int))
    for lift, e in zip(
      np.flatnonzero(dif == 1), np.flatnonzero(dif == -1), strict=True
    ):
      if not lift or e >= n - 1 or e - lift < 5:
        continue
      v = ref[e, f, :2] - ref[lift, f, :2]
      length = np.linalg.norm(v)
      if length < 1e-6:
        raise ValueError("zero nominal stride")
      axis = v / length
      pair = []
      for arm, g in zip(("raw", "teacher"), group, strict=True):
        ct = g["contact"][:n, f]
        ankle = g["ankle"][:n, f, :2]
        hits = np.flatnonzero(~ct[:-3] & ~ct[1:-2] & ct[2:-1] & ct[3:]) + 2
        hit = hits[(hits >= lift + 2) & (hits <= min(e + 8, n - 2))]
        r = dict(
          seed=seed,
          scene=scene,
          arm=arm,
          foot=f,
          lift=lift,
          end=e,
          touch=None,
          liftoff=None,
          landing_cm=None,
          step_cm=None,
          step_abs_err_cm=None,
          stride_cm=None,
          stride_abs_err_cm=None,
          nominal_stride_cm=100 * length,
          scheduled_cm=100 * np.linalg.norm(ankle[e] - ref[e, f, :2]),
        )
        if len(hit):
          h = hit[0]
          r.update(touch=h, landing_cm=100 * np.linalg.norm(ankle[h] - ref[e, f, :2]))
          r["step_cm"] = 100 * (ankle[h] - g["ankle"][h, 1 - f, :2]) @ axis
          nominal_step = 100 * (ref[e, f, :2] - ref[e, 1 - f, :2]) @ axis
          r["step_abs_err_cm"] = abs(r["step_cm"] - nominal_step)
          st = np.flatnonzero(ct[: h - 1] & ct[1:h]) + 1
          if len(st) and lift - 8 <= st[-1] <= e:
            stride = 100 * (ankle[h] - ankle[st[-1]]) @ axis
            r.update(
              liftoff=st[-1],
              stride_cm=stride,
              stride_abs_err_cm=abs(stride - 100 * length),
            )
        pair.append(r)
      for r in pair:
        r["common_touch"] = all(item["touch"] is not None for item in pair)
        r["common_stride"] = all(item["stride_cm"] is not None for item in pair)
      rows2.extend(pair)
  swings.extend(rows2)
  for arm, g in zip(("raw", "teacher"), group, strict=True):

    def avg(k, filter_key=None, *, rows2=rows2, arm=arm):
      x = [r[k] for r in rows2 if r["arm"] == arm and (not filter_key or r[filter_key])]
      return np.mean(x) if x else np.nan

    c = g["contact"][:n]
    s = g["speed"][1 : n - 1]
    mask = c[:-2] & c[1:-1] & c[2:]
    ok = mask & np.isfinite(s)
    rows.append(
      dict(
        seed=seed,
        scene=scene,
        arm=arm,
        steps=len(g["q"]),
        stance_samples=mask.sum(),
        matched_contacts=ok.sum(),
        slip_cm_s=100 * s[ok].mean(),
        pelvis_3d_cm=100
        * np.linalg.norm(g["q"][:n, :3] - clip["root_pos_w"][:n, :3], axis=-1).mean(),
        pelvis_cm=100
        * np.linalg.norm((g["q"][:n, :2] - clip["root_pos_w"][:n, :2]), axis=-1).mean(),
        scheduled_cm=avg("scheduled_cm"),
        landing_cm=avg("landing_cm", "common_touch"),
        step_cm=avg("step_cm", "common_touch"),
        step_abs_err_cm=avg("step_abs_err_cm", "common_touch"),
        stride_cm=avg("stride_cm", "common_stride"),
        stride_abs_err_cm=avg("stride_abs_err_cm", "common_stride"),
      )
    )
for file, data in [("trials.csv", rows), ("swings.csv", swings)]:
  if data:
    with (p / file).open("w") as fd:
      w = csv.DictWriter(fd, data[0])
      w.writeheader()
      w.writerows(data)
if rows:
  for sc in ["all", "backward", "slow_backward", "forward", "return"]:
    pairs = [
      (a, b)
      for a, b in zip(rows[::2], rows[1::2], strict=True)
      if sc == "all" or a["scene"] == sc
    ]
    if not pairs:
      continue
    print(sc, len(pairs))
    for k in (
      "step_cm",
      "step_abs_err_cm",
      "stride_cm",
      "stride_abs_err_cm",
      "landing_cm",
      "scheduled_cm",
      "pelvis_cm",
      "pelvis_3d_cm",
      "slip_cm_s",
    ):
      x = np.array([[a[k], b[k]] for a, b in pairs])
      x = x[np.isfinite(x).all(1)]
      print(k, len(x), np.mean(x, axis=0).round(2), sum(x[:, 1] < x[:, 0])) if len(
        x
      ) else None
