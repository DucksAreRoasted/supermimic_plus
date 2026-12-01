"""Train from the checksum-pinned raw LAFAN40 motions on mild irregular terrain."""

import argparse
import json
import subprocess
from pathlib import Path

from mjlab.utils.torch import configure_torch_backends

from train_g1_dual_head_depth import ROOT, build_scratch_runner, protocol_clips
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--iterations", type=int, default=40000)
  parser.add_argument("--obstacle-parent", type=Path)
  parser.add_argument("--obstacle-scale", type=float, default=1.0)
  parser.add_argument("--trench-width", type=float, default=0.24)
  args = parser.parse_args()
  configure_torch_backends()
  cfg = SuperMimicRunnerCfg(
    run_name="g1-fixed-reference-latent-2048",
    max_iterations=args.iterations,
    critic_variant="imagined",
    critic_epochs=2,
    sim_calibration_weight=0,
    residual_shared_trunk=True,
    residual_correction=True,
    shared_head_width=128,
    depth_fusion="concat",
    imagined_vision="latent",
    camera_profile="instinct",
    pelvis_motion_goal=True,
    cache_motion_reference=True,
    terrain_inputs="actor-world",
    terrain_landscape_seed=1701,
    terrain_height=0.0225,
    terrain_lateral_height=0.01,
    keep_iteration_checkpoints=True,
    save_interval=1000,
    log_interval=10,
  )
  if args.obstacle_parent:
    cfg.init_model_dir = str(args.obstacle_parent.resolve())
    cfg.obstacle_scale = args.obstacle_scale
    cfg.trench_width = args.trench_width
    cfg.terrain_landscape_seed = 1801
    cfg.terrain_height_reset = True
    cfg.save_interval = 5000
    cfg.run_name = "g1-step-trench-latent-2048"
  cfg.wm.batch_size = cfg.policy.batch_size = 2048
  cfg.return_sampler.focus_share = 0.4
  clips = protocol_clips(ROOT / "docs/experiments/lafan40_seed42.json")
  commit = subprocess.check_output(
    ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
  ).strip()
  Path("source.json").write_text(
    json.dumps(dict(commit=commit, environments=2048, seed=42))
  )
  runner = build_scratch_runner(cfg, 2048, 42, clips=clips)
  runner.run()


if __name__ == "__main__":
  main()
