"""Run the upstream policy on the matched scene and snapshot each completed 1K."""

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import mjlab.tasks  # noqa: F401
import torch
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.torch import configure_torch_backends
import supermimic.tasks  # noqa: F401
from supermimic.runners import supermimic_runner as upstream
from supermimic.scripts.train_utils import create_env

ROOT = Path(__file__).resolve().parents[1]
PIN = "5efbf114e11f725c31d83e217be987c13c0e4ce2"


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--iterations", type=int, default=40000)
  parser.add_argument("--obstacle-parent", type=Path)
  parser.add_argument("--obstacle-scale", type=float, default=1.0)
  parser.add_argument("--trench-width", type=float, default=0.24)
  args = parser.parse_args()
  source = Path(upstream.__file__).resolve().parents[3]
  commit = subprocess.check_output(
    ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
  ).strip()
  if commit != PIN or subprocess.check_output(
    ["git", "-C", str(source), "diff", "HEAD", "--", "src"]
  ):
    raise RuntimeError("Load the unmodified pinned upstream checkout via PYTHONPATH")
  # The scene is shared with the candidate. All learning modules are from upstream.
  sys.path.append(str(ROOT / "src/supermimic/tasks"))
  from walk_terrain import IrregularWalkTerrain

  configure_torch_backends()
  torch.manual_seed(42)
  task = "SuperMimic-GenCoord-G1"
  env_cfg = load_env_cfg(task, play=False)
  env_cfg.seed = 42
  env_cfg.scene.env_spacing = 0.0
  env_cfg.scene.spec_fn = IrregularWalkTerrain(
    height=0.0225, lateral_height=0.01, landscape_seed=1701
  )
  if args.obstacle_parent:
    supermimic.tasks.__path__.append(str(ROOT / "src/supermimic/tasks"))
    from supermimic.tasks.terrain_reset import TerrainResetMotionCommandCfg
    from supermimic.tasks.walk_terrain import StepTrenchTerrain
    env_cfg.scene.spec_fn = StepTrenchTerrain(height=.0225, lateral_height=.01, landscape_seed=1801,
                                              obstacle_scale=args.obstacle_scale, trench_width=args.trench_width)
    env_cfg.commands["motion"] = TerrainResetMotionCommandCfg.from_motion(env_cfg.commands["motion"])
  env_cfg.sim.mujoco.iterations = env_cfg.sim.mujoco.ls_iterations = 60
  env_cfg.sim.nconmax = max(env_cfg.sim.nconmax or 0, 256)
  env_cfg.sim.njmax = max(env_cfg.sim.njmax or 0, 1024)
  env_cfg.events = {
    k: v
    for k, v in env_cfg.events.items()
    if k in ("foot_friction", "base_com", "encoder_bias")
  }
  clips = json.loads((ROOT / "docs/experiments/lafan40_seed42.json").read_text())[
    "clips"
  ]
  files = [ROOT / clip["path"] for clip in clips]
  for path, entry in zip(files, clips, strict=True):
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
      raise ValueError(f"Training data mismatch: {path}")
  env_cfg.commands["motion"].motion_file = list(map(str, files))
  env_cfg.commands["motion"].sampling_mode = "external"
  cfg = upstream.SuperMimicRunnerCfg(
    run_name="g1-pinned-official-2048", max_iterations=args.iterations
  )
  cfg.wm.batch_size = cfg.policy.batch_size = 2048
  env = create_env(env_cfg, 2048, "cuda:0")
  runner = upstream.SuperMimicRunner(env, cfg, task, device="cuda:0")
  parent_hashes = {}
  if args.obstacle_parent:
    for module, filename in [(runner.policy_learner.actor, "actor.pt"),
                             (runner.policy_learner.critic, "critic.pt"), (runner._wm, "world_model.pt")]:
      path = args.obstacle_parent / filename
      weights = torch.load(path, map_location="cuda:0", weights_only=True)
      if filename == "world_model.pt":
        module.load_bundle(weights)
      else:
        module.load_state_dict(weights)
      parent_hashes[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
  metadata = dict(
    trench_width=args.trench_width,
    parent_hashes=parent_hashes, obstacle_scale=args.obstacle_scale if args.obstacle_parent else 0,
    commit=PIN,
    harness_commit=subprocess.check_output(
      ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
    ).strip(),
    runner_cfg=asdict(cfg),
    seed=42,
    num_envs=2048,
    max_iterations=args.iterations,
    terrain_seed=1801 if args.obstacle_parent else 1701,
    motion_files=list(map(str, files)),
    critic_variant="official",
    run_name=cfg.run_name,
    task_id=task,
    representation=cfg.representation,
  )
  Path("source.json").write_text(json.dumps(metadata, indent=2))
  count = 0
  original_step = runner.step

  def snapshot():
    folder = Path("checkpoints") / f".writing-{count:06d}"
    folder.mkdir(parents=True)
    torch.save(runner.policy_learner.actor.state_dict(), folder / "actor.pt")
    torch.save(runner.policy_learner.critic.state_dict(), folder / "critic.pt")
    torch.save(runner._wm.bundle(), folder / "world_model.pt")
    (folder / "run_manifest.json").write_text(
      json.dumps(dict(metadata, iteration=count), indent=2)
    )
    folder.rename(folder.with_name(f"iter-{count:06d}"))

  def collect():
    nonlocal count
    if count and count % (5000 if args.obstacle_parent else 1000) == 0:
      snapshot()
    count += 1
    return original_step()

  runner.step = collect
  runner.run()
  if count != args.iterations:
    raise RuntimeError(f"Unexpected collection count {count}")
  snapshot()


if __name__ == "__main__":
  main()
