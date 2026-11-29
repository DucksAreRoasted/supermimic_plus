import csv

import numpy as np
from paths import out as p


def read(name):
  with (p / name).open() as h:
    return list(csv.DictReader(h))


t = read("trials.csv")
s = read("swings.csv")
assert len(t) == 64
for motion in ["all", "backward", "slow_backward", "forward", "return"]:
  a = [r for r in t if motion == "all" or r["scene"] == motion]
  b = [r for r in s if motion == "all" or r["scene"] == motion]
  print(
    motion,
    "touch/stride paired",
    sum(r["common_touch"] == "True" for r in b[::2]),
    sum(r["common_stride"] == "True" for r in b[::2]),
    len(b) // 2,
  )
  print(
    "touch found",
    *[
      sum(r["touch"] != "" for r in b if r["arm"] == arm) for arm in ("raw", "teacher")
    ],
  )
  for k in (
    "landing_cm",
    "stride_abs_err_cm",
    "scheduled_cm",
    "pelvis_cm",
    "slip_cm_s",
  ):
    vals = np.array(
      [
        [
          np.mean(
            [float(r[k]) for r in a if r["seed"] == str(seed) and r["arm"] == arm]
          )
          for arm in ("raw", "teacher")
        ]
        for seed in range(2000, 2008)
      ]
    )
    print(
      k,
      "seed improvements",
      sum(vals[:, 1] < vals[:, 0]),
      "delta range",
      np.round(np.ptp(vals, axis=1).max(), 2),
    )
for lift in (45, 60, 110, 131):
  b = [
    r
    for r in s
    if r["scene"] == "backward"
    and r["lift"] == str(lift)
    and r["common_stride"] == "True"
  ]
  print(
    "lift",
    lift,
    len(b) // 2,
    [
      (
        arm,
        np.round(
          [
            np.mean([float(r[k]) for r in b if r["arm"] == arm])
            for k in (
              "nominal_stride_cm",
              "stride_cm",
              "stride_abs_err_cm",
              "landing_cm",
            )
          ],
          2,
        ).tolist(),
      )
      for arm in ("raw", "teacher")
    ],
  )
print(
  "matched contacts",
  [
    (
      arm,
      sum(int(r["matched_contacts"]) for r in t if r["arm"] == arm),
      sum(int(r["stance_samples"]) for r in t if r["arm"] == arm),
    )
    for arm in ("raw", "teacher")
  ],
)
