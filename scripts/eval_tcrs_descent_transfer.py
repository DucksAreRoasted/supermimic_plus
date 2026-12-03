"""Compare paired offline TCRS descent references at 50 Hz, without a tracker."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np
from probe_g1_ankle_optimization import geometry
from scipy.optimize import linprog
from stair_centroidal_preview import generalized_velocities
from stair_contact_preview import StairContactPreview
from tcrs_descent_refinement import (
  DT,
  contact_fit,
  infer_stances,
  refine,
  runs,
  terrain_hit,
  warp,
)

from supermimic.tasks.terrain_reference import TerrainLegReference


def feasible(G, rhs, A, b, share=None):
  mat, cap = A, b
  if share is not None:
    # Require positive load and at least half of total normal force.
    if not share.any():
      return False
    mat = np.vstack((A, 0.5 - share, -share.astype(float)))
    cap = np.r_[b, 0.0, -25.0]
  args = dict(
    c=np.ones(G.shape[1]),
    A_eq=G[:6],
    b_eq=rhs[:6],
    A_ub=mat,
    b_ub=cap,
    bounds=(0, None),
  )
  sol = linprog(**args, method="highs")
  if sol.status not in (0, 2):
    sol = linprog(**args, method="highs-ipm", options={"presolve": False})
  if sol.status not in (0, 2):
    # The same force cone in normalized force units can resolve degenerate
    # contact rays. Scale inequality bounds too, including the minimum load.
    scale = max(1.0, np.max(np.abs(rhs[:6])))
    scaled = dict(args, b_eq=rhs[:6] / scale, b_ub=None if cap is None else cap / scale)
    sol = linprog(**scaled, method="highs-ds", options={"presolve": False})
  if sol.status not in (0, 2):
    raise RuntimeError(f"Contact LP: {sol.message}")
  return sol.success


def audit(ik, q, phase, inspect_frame=None):
  """Screen FK material points from scratch, independent of the planned stances."""
  m, d = ik.model, ik.data
  terrain = {m.geom(n).id for n in ("terrain", "walking_surface", "stair_top")}
  actuators = m.jnt_dofadr[m.actuator_trnid[:, 0]]
  mass = np.empty((m.nv, m.nv))
  jac = np.empty((6, m.nv))
  v = generalized_velocities(m, q, DT)
  rows = []
  for i in range(1, len(q) - 1):
    d.qpos[:] = q[i]
    d.qvel[:] = (v[i - 1] + v[i]) / 2
    mujoco.mj_forward(m, d)
    pen = max(
      (
        -c.dist
        for c in d.contact
        if {c.geom1, c.geom2} & terrain and not {c.geom1, c.geom2} <= terrain
      ),
      default=0.0,
    )
    columns, sides, surfaces, sites_used = [], [], [], []
    points = ik.sole_points()
    for side, ankle in enumerate(ik.ankles):
      for gi, sites in enumerate(points[side]):
        for p in sites:
          z, gid = terrain_hit(m, d, p[:2])
          if not -0.005 <= p[2] - z <= 0.015:
            continue
          mujoco.mj_jac(m, d, jac[:3], jac[3:], p, int(ankle))
          if np.linalg.norm(jac[:3] @ d.qvel) > 0.25:
            continue
          mu = min(m.geom_friction[ik.geom[side, gi], 0], m.geom_friction[gid, 0])
          rays = np.array([[mu, 0, 1], [-mu, 0, 1], [0, mu, 1], [0, -mu, 1]])
          columns.append(jac[:3].T @ rays.T)
          if inspect_frame is not None:
            sites_used.append(p.copy())
          sides.extend([side] * 4)
          surfaces.extend([gid] * 4)
    state = "penetration" if pen > 0.005 else "no_contact"
    left = right = False
    if columns and pen <= 0.005:
      mujoco.mj_fullM(m, d, mass)
      rhs = mass @ ((v[i] - v[i - 1]) / DT) + d.qfrc_bias - d.qfrc_passive
      G = np.column_stack(columns)
      D = G[actuators]
      A = np.vstack((-D, D))
      b = np.r_[
        m.actuator_forcerange[:, 1] - rhs[actuators],
        rhs[actuators] - m.actuator_forcerange[:, 0],
      ]

      state = "pass" if feasible(G, rhs, A, b) else "infeasible"
      if state == "pass" and 38 <= phase[i] < 94:
        left = feasible(
          G,
          rhs,
          A,
          b,
          (np.array(sides) == 0) & (np.array(surfaces) == m.geom("walking_surface").id),
        )
        right = feasible(
          G,
          rhs,
          A,
          b,
          (np.array(sides) == 1) & (np.array(surfaces) == m.geom("stair_top").id),
        )
      if inspect_frame is not None and 40 <= phase[i] < 94:
        inspect_frame(i, G, rhs, np.asarray(sides), np.asarray(sites_used), state)
    rows.append(
      dict(
        frame=i,
        phase=float(phase[i]),
        screen=state,
        left_majority=left,
        right_majority=right,
        penetration_mm=max(0.0, pen) * 1000,
      )
    )
  return rows


def longest(mask):
  return max((b - a for a, b in runs(mask)), default=0).item() if np.any(mask) else 0


def summarize(rows, ik, q, phase, stances):
  def window(lo, hi):
    return [r for r in rows if lo <= r["phase"] < hi]

  w = window(40, 94)
  failed = np.array([r["screen"] != "pass" for r in w])
  right = [(a, b) for a, b in runs([r["right_majority"] for r in w]) if b - a >= 3]
  left = [(a, b) for a, b in runs([r["left_majority"] for r in w]) if b - a >= 3]
  br = next(((a, b) for a, b in right if any(x < a for x, _ in left)), None)
  transfer = None
  if br is not None:
    a = br[0]
    end_left = max(min(b, a) for x, b in left if x < a)
    transfer = dict(
      last_left_frame=w[end_left - 1]["frame"],
      first_right_frame=w[a]["frame"],
      longest_failed_frames=longest(failed[end_left:a]),
    )
  _, _, pts = geometry(ik, q)
  centers = pts.mean(axis=(2, 3))
  errors = {}
  for s in stances:
    if s.begin in (66, 92):
      i = int(np.argmin(abs(phase - s.begin)))
      assert abs(phase[i] - s.begin) < 1e-8
      errors[str(s.begin)] = float(
        1000 * np.linalg.norm(centers[i, s.foot, :2] - s.center)
      )

  def spans(which):
    return [[w[a]["frame"], w[b - 1]["frame"]] for a, b in which]

  return dict(
    duration_s=(len(q) - 1) * DT,
    window_s=len(w) * DT,
    counts=dict(Counter(r["screen"] for r in w)),
    longest_failed_frames=longest(failed),
    failed_spans=spans(runs(failed)),
    left_majority_spans=spans(left),
    right_majority_spans=spans(right),
    transfer=transfer,
    landing_xy_error_mm=errors,
    whole_clip_counts=dict(Counter(r["screen"] for r in rows)),
    max_joint_limit_violation_rad=float(
      np.maximum(
        0,
        np.maximum(
          ik.model.jnt_range[1:, 0] - q[:, ik.model.jnt_qposadr[1:]],
          q[:, ik.model.jnt_qposadr[1:]] - ik.model.jnt_range[1:, 1],
        ),
      ).max()
    ),
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--case", type=Path, default=Path("outputs/terrain-teachers/stride-sweep/down_08")
  )
  parser.add_argument(
    "--source", type=Path, default=Path("outputs/terrain-teachers/raw.npy")
  )
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument(
    "--handoff",
    action="store_true",
    help="Couple vertical foot loads across the support exchange",
  )
  args = parser.parse_args()
  args.output.mkdir(exist_ok=True, parents=True)
  model_path = args.case / "scene.mjb"
  q_path = args.case / "tcrs.npy"
  q = np.load(q_path)
  ik = TerrainLegReference(mujoco.MjModel.from_binary_path(str(model_path)), None)
  planner = StairContactPreview(None, True)
  planner.ik = ik
  stances = infer_stances(ik, np.load(args.source), q)
  if not {(s.foot, s.begin, s.end) for s in stances} >= {
    (0, 38, 68),
    (1, 66, 94),
    (0, 92, 122),
  }:
    raise ValueError("Expected right-leading, two-step descent contact clock")
  fit = contact_fit(planner, q, stances, 30, 139)
  phase = np.arange(len(q))
  report = dict(
    inputs={
      str(f): hashlib.sha256(f.read_bytes()).hexdigest()
      for f in (args.source, model_path, q_path)
    },
    handoff=args.handoff,
    optimizer=[],
    arms={},
  )

  def save(name, poses, times):
    np.testing.assert_array_equal(poses[:2], q[:2])
    np.testing.assert_array_equal(times[[0, -1]], phase[[0, -1]])
    rows = audit(ik, poses, times)
    metrics = summarize(rows, ik, poses, times, stances)
    if max(metrics["landing_xy_error_mm"].values()) > 1:
      raise ValueError(f"{name}: landing changed by more than 1 mm: {metrics}")
    report["arms"][name] = metrics
    np.savez_compressed(args.output / (name + ".npz"), qpos=poses, source_phase=times)
    with (args.output / (name + ".csv")).open("w") as stream:
      writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
      writer.writeheader()
      writer.writerows(rows)

  save("original", q, phase)
  save("contact_fit", fit, phase)
  # Fixed-time outer search. Each candidate has the same start/end of the
  # crossing and total duration. The independent audit is never a selection cost.
  knots = [0, 39, 40, 66, 68, 92, 93, 94, len(q) - 1]
  best = None
  same_clock = None
  for td, off in [(0, 0), (-1, 1), (-2, 2), (0, 2), (-2, 0), (1, 1)]:
    warped, times = warp(fit, knots, [0, 0, 0, td, off, 0, 0, 0, 0])
    edited, history = refine(
      planner, warped, times, stances, 34, 128, handoff=args.handoff
    )
    if (td, off) == (0, 0):
      same_clock = edited
    score = history[-1]["selection_cost"]
    report["optimizer"].append(
      dict(
        right_touch_shift=td, left_release_shift=off, iterations=history, score=score
      )
    )
    if best is None or score < best[0]:
      best = score, edited, times, td, off
  _, edited, times, td, off = best
  report["selected_shifts_frames"] = [td, off]
  save("dynamics", edited, times)
  # Counterfactuals are evaluated only after selecting the primary result.
  clock_only, _ = warp(fit, knots, [0, 0, 0, td, off, 0, 0, 0, 0])
  report["timing_diagnostics"] = {}
  for label, poses, clock in (
    ("timing_only", clock_only, times),
    ("posture_only", same_clock, phase),
  ):
    rows = audit(ik, poses, clock)
    report["timing_diagnostics"][label] = summarize(rows, ik, poses, clock, stances)
  report["max_kinematic_pelvis_lowering_cm"] = float(np.max(q[:, 2] - fit[:, 2]) * 100)
  (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
  print(json.dumps(report["arms"], indent=2))


if __name__ == "__main__":
  main()
