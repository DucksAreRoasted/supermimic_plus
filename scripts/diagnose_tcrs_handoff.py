"""Compare two paired TCRS references and diagnose contact-force feasibility at 50 Hz."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
import mujoco
import numpy as np
from eval_tcrs_descent_transfer import audit
from scipy.optimize import linprog
from tcrs_descent_refinement import infer_stances, realized_cost

from supermimic.tasks.terrain_reference import TerrainLegReference


def solve_force(matrix, rhs, bounds_matrix=None, bounds_rhs=None):
  args = dict(
    c=np.ones(matrix.shape[1]),
    A_eq=matrix,
    b_eq=rhs,
    A_ub=bounds_matrix,
    b_ub=bounds_rhs,
    bounds=(0, None),
  )
  result = linprog(**args, method="highs")
  if result.status not in (0, 2):
    result = linprog(**args, method="highs-ipm", options={"presolve": False})
  if result.status not in (0, 2):
    raise RuntimeError(result.message)
  return result


def representative_force(G, rhs, limits, scale):
  """One inverse-dynamics estimate. Prefer exact translation and always respect torque limits."""
  dofs, low, high = limits
  D = G[dofs]
  A = np.vstack((-D, D))
  b = np.r_[high - rhs[dofs], rhs[dofs] - low]
  exact = solve_force(G[:6], rhs[:6], A, b)
  if exact.success:
    return exact.x, 0.0
  translation = solve_force(G[:3], rhs[:3], A, b).success
  active = slice(3, 6) if translation else slice(0, 6)
  rows = G[active] / scale[active, None]
  target = rhs[active] / scale[active]
  n = G.shape[1]
  inequalities = np.vstack(
    (
      np.c_[A, np.zeros(len(A))],
      np.c_[rows, -np.ones(len(rows))],
      np.c_[-rows, -np.ones(len(rows))],
    )
  )
  sol = linprog(
    np.r_[np.zeros(n), 1.0],
    A_ub=inequalities,
    b_ub=np.r_[b, target, -target],
    A_eq=np.c_[G[:3], np.zeros(3)] if translation else None,
    b_eq=rhs[:3] if translation else None,
    bounds=(0, None),
    method="highs",
  )
  if not sol.success:
    return None, None
  return sol.x[:-1], float(sol.x[-1])


def inspect_arm(ik, q, phase):
  m, d = ik.model, ik.data
  dofs = m.jnt_dofadr[m.actuator_trnid[:, 0]]
  knees = np.array(
    [m.joint("robot/" + s + "_knee_joint").id for s in ("left", "right")]
  )
  knee_dofs = m.jnt_dofadr[knees]
  knee_act = np.isin(dofs, knee_dofs)
  pelvis = m.body("robot/pelvis").id
  weight = -m.body_subtreemass[pelvis] * m.opt.gravity[2]
  scale = np.r_[[weight] * 3, [weight * 0.2] * 3]
  rows = []

  def inspect(i, G, rhs, sides, sites, state):
    mujoco.mj_subtreeVel(m, d)
    row = dict(
      frame=i,
      source_phase=phase[i],
      screen=state,
      com_vertical_m_s=d.subtree_linvel[pelvis, 2],
      left_points=int(sum(sides == 0) // 4),
      right_points=int(sum(sides == 1) // 4),
    )
    # Express floating-base balance as a world wrench about the contact plane.
    center = sites.mean(axis=0)
    jac = np.empty((6, m.nv))
    mujoco.mj_jac(m, d, jac[:3], jac[3:], center, pelvis)
    world = np.linalg.solve(jac[:, :6].T, G[:6])
    wrench = np.linalg.solve(jac[:, :6].T, rhs[:6])
    heading = d.geom_xmat[m.geom("walking_surface").id].reshape(3, 3)
    along, lateral = (heading.T @ wrench[:3])[:2]
    row["required_forward_n"] = along
    row["required_lateral_n"] = lateral
    row["required_fz_n"] = wrench[2]
    row["required_horizontal_l1_n"] = np.abs(wrench[:2]).sum()
    row["required_horizontal_norm_n"] = np.linalg.norm(wrench[:2])
    row["max_patch_mu"] = np.max(np.abs(world[:2]).sum(0) / world[2])
    row["translation_feasible"] = solve_force(world[:3], wrench[:3]).success
    row["no_torque_limits_feasible"] = solve_force(world, wrench).success
    row["force_roll_pitch_feasible"] = solve_force(world[:5], wrench[:5]).success
    # This distance includes finite contact-patch and friction constraints;
    # it ignores yaw and actuator limits. Divide the moment gap by normal force.
    row["moment_gap_equivalent_mm"] = None
    if row["translation_feasible"] and wrench[2] > 1:
      moment = world[3:5]
      A = np.vstack((np.c_[moment, -np.ones(2)], np.c_[-moment, -np.ones(2)]))
      sol = linprog(
        np.r_[np.zeros(G.shape[1]), 1.0],
        A_eq=np.c_[world[:3], np.zeros(3)],
        b_eq=wrench[:3],
        A_ub=A,
        b_ub=np.r_[wrench[3:5], -wrench[3:5]],
        bounds=(0, None),
        method="highs",
      )
      if not sol.success:
        raise RuntimeError(sol.message)
      row["moment_gap_equivalent_mm"] = 1000 * sol.x[-1] / wrench[2]
    D = G[dofs]
    lo, hi = m.actuator_forcerange.T
    for key, keep in (
      ("knees_only_feasible", knee_act),
      ("no_knee_limits_feasible", ~knee_act),
    ):
      row[key] = solve_force(
        world,
        wrench,
        np.vstack((-D[keep], D[keep])),
        np.r_[hi[keep] - rhs[dofs][keep], rhs[dofs][keep] - lo[keep]],
      ).success
    forces, residual = representative_force(G, rhs, (dofs, lo, hi), scale)
    row["force_fit_error"] = residual
    for side, name in enumerate(("left", "right")):
      row[name + "_fz_n"] = None if forces is None else forces[sides == side].sum()
      row[name + "_knee_nm"] = (
        None if forces is None else rhs[knee_dofs[side]] - G[knee_dofs[side]] @ forces
      )
    rows.append(row)

  screened = audit(ik, q, phase, inspect)
  # Keep the same CSV columns and use missing values on frames without a usable patch.
  data = {r["frame"]: r for r in rows}
  for r in screened:
    if 40 <= r["phase"] < 94 and r["frame"] not in data:
      rows.append(dict(frame=r["frame"], source_phase=r["phase"], screen=r["screen"]))
  return sorted(rows, key=lambda r: r["frame"])


def plot(directory, comparison):
  matplotlib.use("Agg")
  from matplotlib import pyplot as plt
  from matplotlib.font_manager import FontProperties
  from matplotlib.lines import Line2D

  font = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
  fig, axes = plt.subplots(
    3, 2, figsize=(11, 6.5), sharex=True, sharey="row", layout="constrained"
  )
  panels = [
    (("left_fz_n", "right_fz_n"), "足底竖直力（N）"),
    (("com_vertical_m_s",), "重心竖直速度（m/s）"),
    (("left_knee_nm", "right_knee_nm"), "膝关节力矩（N·m）"),
  ]
  colors = ("#3174ad", "#c46324")
  for col, (name, rows) in enumerate(comparison.items()):
    frames = np.array([r["frame"] for r in rows])
    valid = np.array([r["screen"] == "pass" for r in rows])
    axes[0, col].set_title(
      "上一版" if name == "previous" else "加入双脚载荷交接", fontproperties=font
    )
    for (keys, label), ax in zip(panels, axes[:, col], strict=True):
      for k, key in enumerate(keys):
        kinematic = len(keys) == 1
        field = key if kinematic else "planned_" + key
        vals = np.array([r.get(field) for r in rows], dtype=float)
        color = "#394852" if kinematic else colors[k]
        ax.plot(frames, vals, color=color, linestyle="-" if kinematic else "--", lw=1.4)
        if not kinematic:
          ax.scatter(
            frames[valid],
            np.array([r.get(key) for r in rows], dtype=float)[valid],
            c=color,
            s=23,
            zorder=4,
          )
      ax.axvline(41, color="0.7", lw=1)
      ax.axhline(0, color="0.7", lw=0.7)
      ax.grid(alpha=0.18)
      if col == 0:
        ax.set_ylabel(label, fontproperties=font)
    axes[2, col].set_xlabel("回放帧（20 ms / 帧）", fontproperties=font)
  fig.legend(
    handles=[
      Line2D([0], [0], color=c, label=n)
      for c, n in zip(colors, ("左脚 / 左膝", "右脚 / 右膝"), strict=True)
    ]
    + [
      Line2D([0], [0], linestyle="--", color="0.4", label="优化器拟合的力与力矩"),
      Line2D([0], [0], marker="o", linestyle="", color="0.4", label="独立检查的可行解"),
    ],
    loc="outside lower center",
    ncol=4,
    prop=font,
  )
  fig.savefig(directory / "handoff-signals.png", dpi=160)
  plt.close(fig)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument(
    "--case", type=Path, default=Path("outputs/terrain-teachers/stride-sweep/down_08")
  )
  p.add_argument(
    "--source", type=Path, default=Path("outputs/terrain-teachers/raw.npy")
  )
  p.add_argument(
    "--previous", type=Path, default=Path("outputs/tcrs-descent-transfer/results")
  )
  p.add_argument(
    "--output",
    type=Path,
    required=True,
    help="Completed --handoff evaluation directory",
  )
  args = p.parse_args()
  model = args.case / "scene.mjb"
  ik = TerrainLegReference(mujoco.MjModel.from_binary_path(str(model)), None)
  stances = infer_stances(ik, np.load(args.source), np.load(args.case / "tcrs.npy"))
  knees = [ik.model.joint("robot/" + s + "_knee_joint").id for s in ("left", "right")]
  knee_act = [
    np.flatnonzero(ik.model.actuator_trnid[:, 0] == joint).item() for joint in knees
  ]
  comparison = {}
  hashes = []
  for name, folder in (("previous", args.previous), ("handoff", args.output)):
    report = json.loads((folder / "report.json").read_text())
    hashes.append(report["inputs"])
    if hashlib.sha256(model.read_bytes()).hexdigest() not in hashes[-1].values():
      raise ValueError("Model hash differs from paired evaluation")
    with np.load(folder / "dynamics.npz") as trace:
      q, phase = trace["qpos"], trace["source_phase"]
      comparison[name] = inspect_arm(ik, q, phase)
      # Same window as the saved fit; force knots exclude both endpoints.
      loads, torques = realized_cost(
        ik,
        q[34:129],
        phase[34:129],
        stances,
        report.get("handoff", False),
        return_profile=True,
      )
      for row in comparison[name]:
        i = row["frame"] - 35
        for side, label in enumerate(("left", "right")):
          row["planned_" + label + "_fz_n"] = loads[i, side]
          row["planned_" + label + "_knee_nm"] = torques[i, knee_act[side]]

    rows = comparison[name]
    with (args.output / (name + "-signals.csv")).open("w") as fp:
      writer = csv.DictWriter(
        fp,
        lineterminator="\n",
        fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
      )
      writer.writeheader()
      writer.writerows(rows)
  if hashes[0] != hashes[1]:
    raise ValueError("Experiment inputs differ")
  plot(args.output, comparison)


if __name__ == "__main__":
  main()
