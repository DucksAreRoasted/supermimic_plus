"""Fixed motion/frame × previously unused terrain seeds. Run prepare before workers."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import score_g1_reference as experiment
from render_g1_foothold_pair import sole_bounds

OUT = Path(__file__).resolve().parent
OLD = OUT.parent / "continuous-v1"
SCENE = Path("outputs/g1-step10-1201/demo55k/scene.mjb")
CK = Path("outputs/g1-fixed40-1130/research-formal/logs/SuperMimic-GenCoord-G1/g1-fixed-reference-latent-2048/2026-11-30_13-03-46/checkpoints/iter-040000")
SEEDS = list(range(3101, 3229))
MOTIONS = [("run2_subject4", 4284), ("walk2_subject3", 7889), ("walk1_subject2", None), ("run1_subject5", None)]


def settings():
    manifest = json.loads(Path("docs/experiments/lafan40_seed42.json").read_text())
    model = mujoco.MjModel.from_binary_path(str(SCENE))
    ik = experiment.TerrainLegReference(model, None)
    bands = [experiment.StepTrenchTerrain(landscape_seed=s, obstacle_scale=2, trench_width=0.3).bands() for s in SEEDS]
    edges = np.array([[x+t*w for x,w,h in field for t in (-1,1)] for field in bands], dtype=object)
    rows = []
    for name, fixed in MOTIONS:
        clip = next(c for c in manifest["clips"] if Path(c["path"]).stem == name)
        if fixed is not None:
            previous = next((OLD/"test").glob(f"{name}-*-{fixed}/protocol.json"))
            events = [json.loads(previous.read_text())["event"]]
        else:
            events = experiment.events_for(clip, model, SEEDS[0], 12)
        candidates = []
        with np.load(clip["path"]) as data:
            for event in events:
                land, side, *_ = event
                pose, = experiment.poses_from_clip(data, [land], model)
                ik.data.qpos[:] = pose
                mujoco.mj_kinematics(model, ik.data)
                lo, hi = sole_bounds(ik, ik.sole_points()[..., :2])[side]
                margins = np.array([np.maximum(lo-e, e-hi).min() for e in edges], float)
                if fixed is not None or margins.min() < -0.04 and margins.max() > 0.12:
                    candidates.append((event, [float(lo),float(hi)], margins))
        if not candidates:
            raise RuntimeError(f"No terrain contrast available for {name}")
        event, bounds, margins = candidates[len(candidates)//2]
        chosen = []
        for label, target in [("deepest_crossing", margins.min()), ("closest_to_boundary", 0), ("near_clear", 0.07), ("farthest", margins.max())]:
            i = next(int(j) for j in np.argsort(abs(margins-target), kind="stable") if int(j) not in chosen)
            chosen.append(i)
            rows.append(dict(motion=name, event=list(map(int,event)), seed=SEEDS[i], nominal_bound_x=bounds,
                             nominal_signed_margin_cm=float(margins[i]*100), stratum=label, prior_diagnostic=fixed is not None))
    return dict(commit=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
                actor=experiment.digest(CK/"actor.pt"), scorer=experiment.digest(OLD/"scorer.pt"),
                seed_range=SEEDS[::len(SEEDS)-1], design="two existing diagnostic frames; two new clips median eligible event; analytical terrain bands only for stratification; two zero controls then 5 corrections per admitted decision",
                decision_gate="continuous-v1", jobs=rows)


if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("task", choices=["prepare","worker"])
    cli.add_argument("motion", nargs="?")
    args=cli.parse_args()
    path=OUT/"protocol.json"
    if args.task=="prepare":
        cfg=settings()
        if path.exists() and json.loads(path.read_text())!=cfg:
            raise ValueError("refusing to replace the registered conditions")
        path.write_text(json.dumps(cfg, indent=2))
        for j in cfg["jobs"]:
            print(j["motion"], j["event"][0], j["seed"], round(j["nominal_signed_margin_cm"],1))
    else:
        cfg=json.loads(path.read_text())
        assert cfg["actor"] == experiment.digest(CK/"actor.pt")
        assert cfg["scorer"] == experiment.digest(OLD/"scorer.pt")
        for j in cfg["jobs"]:
            if j["motion"] != args.motion:
                continue
            event=tuple(j["event"])
            par=SimpleNamespace(checkpoint=CK,scene=SCENE,output=OUT/"forks",motion=j["motion"],seed=j["seed"],count=1,lands=[event[0]],force_labels=True,self_depth_filter=True,terrain_trajectory=True,continuous_fork=True,keep_traces=True)
            with patch.object(experiment,"events_for",return_value=[event]):
                experiment.sample(par)
