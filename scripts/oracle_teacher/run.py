import mujoco as mj
import numpy as np
import torch
from eval_g1_foothold_synthesis import synthesize
from eval_g1_rolling_reference import RollingReference, digest, evaluate
from paths import ck, formal, masks, out


def height_fn(m):
  gid = m.geom("walking_surface").id
  addr = m.geom_dataid[gid]
  nx = int(m.hfield_ncol[addr])
  ny = int(m.hfield_nrow[addr])
  sx, sy, sz, _ = m.hfield_size[addr]
  pos = m.geom_pos[gid]
  grid = m.hfield_data.reshape(ny, nx)

  def height(xy, flip=False):
    xy = np.asarray(xy)
    xx = (xy[..., 0] - pos[0] + sx) * (nx - 1) / (2 * sx)
    yy = (xy[..., 1] - pos[1] + sy) * (ny - 1) / (2 * sy)
    i = xx.astype(int)
    j = yy.astype(int)
    assert (
      (i >= 0).all() and (i < nx - 1).all() and (j >= 0).all() and (j < ny - 1).all()
    )
    x = xx - i
    y = yy - j
    a, b, c, d = grid[j, i], grid[j, i + 1], grid[j + 1, i], grid[j + 1, i + 1]
    z = (
      np.where(
        x + y < 1,
        a + x * (b - a) + y * (c - a),
        d + (1 - x) * (c - d) + (1 - y) * (b - d),
      )
      if flip
      else np.where(x > y, a + x * (b - a) + y * (d - b), a + y * (c - a) + x * (d - c))
    )
    return np.maximum(0, pos[2] + sz * z)

  data = mj.MjData(m)
  mj.mj_forward(m, data)
  xy = np.random.default_rng(42).uniform(-2.0, 2.0, (256, 2))
  truth = np.array(
    [
      max(
        0,
        2.0 - mj.mj_rayHfield(m, data, gid, np.r_[pt, 2.0], np.array([0.0, 0.0, -1.0])),
      )
      for pt in xy
    ]
  )
  flip = min((False, True), key=lambda flag: abs(height(xy, flag) - truth).max())
  np.testing.assert_allclose(height(xy, flip), truth, atol=2e-6, rtol=0)
  return lambda xy: height(xy, flip)


class Trial(RollingReference):
  def bind(self, env, cmd, feet):
    super().bind(env, cmd, feet)
    self.states = []
    self.changes = []
    self.data = mj.MjData(self.ik.model)
    self.groundids = {self.ik.model.geom(k).id for k in ("terrain", "walking_surface")}
    self.fg = {int(g): i for i, geoms in enumerate(self.ik.geom) for g in geoms}
    if self.enabled:
      path = out / (self.key + "-reference.npz")
      if path.exists():
        adapt = np.load(path)["poses"]
      else:
        seq, events = synthesize(self.ik, self.raw, height_fn(env.sim.mj_model))
        adapt = seq["clearance_optimized"]
        np.savez_compressed(path, poses=adapt, raw=self.raw)
      jv = self.ref.joint_vel
      rv = self.ref.root_lin_vel_w
      self.set_window(adapt)
      delta = adapt - self.raw
      self.ref.joint_vel = jv + torch.as_tensor(
        np.gradient(delta[:, self.address], env.step_dt, axis=0),
        device=self.device,
        dtype=jv.dtype,
      )
      self.ref.root_lin_vel_w = rv + torch.as_tensor(
        np.gradient(delta[:, :3], env.step_dt, axis=0),
        device=self.device,
        dtype=rv.dtype,
      )

  def adapt(self, obs, rep, ts, aux):
    if self.enabled:
      g = rep.compute_wm_goal(self.ref, ts, aux)[1]
      self.changes.append((g - obs["goal_motion"]).abs().max().item())
      obs["goal_motion"] = g
      obs["future_feet"] = self.feet(ts)
    m = self.ik.model
    d = self.data
    d.qpos[:] = self.sim.sim.data.qpos[0].cpu().numpy()
    d.qvel[:] = self.sim.sim.data.qvel[0].cpu().numpy()
    mj.mj_forward(m, d)
    tangents = [[], []]
    for c in d.contact:
      i, j = map(int, c.geom)
      fg = j if i in self.groundids else i if j in self.groundids else -1
      if fg not in self.fg or c.dist > 0:
        continue
      jac = np.empty((3, m.nv))
      mj.mj_jac(m, d, jac, None, c.pos, int(m.geom_bodyid[fg]))
      vel = jac @ d.qvel
      n = c.frame[:3]
      tangents[self.fg[fg]].append(np.linalg.norm(vel - n * (n @ vel)))
    self.states.append(
      (
        d.qpos.copy(),
        self.actual.copy(),
        self.contact.copy(),
        [np.mean(v) if v else np.nan for v in tangents],
      )
    )


if __name__ == "__main__":
  with torch.inference_mode():
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    for seed in (2004, 2005, 2006, 2007, 2000, 2001, 2002, 2003):
      for sc in ("backward", "slow_backward", "forward", "return"):
        clip = formal / "multiseed/1716" / sc / "walk2_subject1.npz"
        key = f"{seed}-{sc}"
        start = (
          masks
          / ("seeds-2000-2003" if seed < 2004 else "seeds-2004-2007")
          / "starts"
          / (key + ".npz")
        )
        for arm in ("raw", "teacher"):
          dest = out / f"{key}-{arm}.npz"
          if dest.exists():
            continue
          torch.manual_seed(42)
          probe = Trial(clip, arm == "teacher")
          probe.key = key
          r = evaluate(
            ck,
            dict(
              seed=42,
              clips=[
                dict(
                  path=str(clip),
                  frames=len(np.load(clip)["joint_pos"]),
                  local_start=0,
                  sha256=digest(clip),
                )
              ],
            ),
            start,
            "cuda:0",
            rough_seed=seed,
            rough_scale=0.45,
            max_steps=150,
            rollout_probe=probe,
          )["per_motion"][0]
          q, a, c, v = map(np.array, zip(*probe.states, strict=True))
          assert len(q) == r["steps"] and np.array_equal(
            q[0], np.load(start)["qpos"][0]
          )
          if arm == "teacher":
            assert max(probe.changes) > 1e-5
          np.savez_compressed(
            dest,
            q=q,
            ankle=a,
            contact=c,
            speed=v,
            ref=probe.xyz,
            gap=probe.clearance,
            goal_change=probe.changes,
            termination=r["termination_terms"],
          )
          print("DONE", key, arm, len(q), flush=True)
