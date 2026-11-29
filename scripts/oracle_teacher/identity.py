import numpy as np
import torch
from eval_g1_rolling_reference import digest, evaluate
from paths import ck, formal, masks
from run import Trial


class Identity(Trial):
  def bind(self, env, cmd, feet):
    super().bind(env, cmd, feet)
    v = self.ref.joint_vel
    rv = self.ref.root_lin_vel_w
    self.set_window(self.raw.copy())
    self.ref.joint_vel = v
    self.ref.root_lin_vel_w = rv
    self.errors = []

  def adapt(self, obs, rep, ts, aux):
    a = rep.compute_wm_goal(self.ref, ts, aux)[1]
    b = self.feet(ts)
    self.errors.append(
      [
        (a - obs["goal_motion"]).abs().max().item(),
        (b - obs["future_feet"]).abs().max().item(),
      ]
    )


with torch.inference_mode():
  clip = formal / "multiseed/1716/backward/walk2_subject1.npz"
  probe = Identity(clip, False)
  torch.manual_seed(42)
  result = evaluate(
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
    masks / "seeds-2004-2007/starts/2004-backward.npz",
    "cuda:0",
    rough_seed=2004,
    rough_scale=0.45,
    max_steps=150,
    rollout_probe=probe,
  )
  err = np.array(probe.errors)
  print("IDENTITY", len(err), "max goal and feet", err.max(0), flush=True)
  assert len(err) == 150 and np.max(err) < 1e-4
