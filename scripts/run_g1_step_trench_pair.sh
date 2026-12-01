#!/usr/bin/env bash
# Resume both 40K policies. Isolate the pinned baseline's python imports.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
out=$(realpath -m "${1:?new output directory}")
parents=$(realpath "${2:?previous paired run}")
upstream=$(realpath "${3:?official checkout}")
py=$repo/.venv/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 WANDB_MODE=disabled MUJOCO_GL=egl PYTHONUNBUFFERED=1
mkdir "$out"
cd "$repo"
git rev-parse HEAD >"$out/commit"
trap 'echo "failed: line $LINENO ($BASH_COMMAND)" >>"$out/status"' ERR
export PYTHONPATH="$repo/src:$repo/scripts"
protocol=docs/experiments/lafan40_seed42.json
"$py" - "$protocol" "$out/pilot.json" <<'PY'
import sys,json
from pathlib import Path
d=json.loads(Path(sys.argv[1]).read_text())
d["clips"]=[c for c in d["clips"] if Path(c["path"]).stem in {"walk1_subject1","run1_subject2","sprint1_subject2","jumps1_subject1"}]
assert len(d["clips"])==4
Path(sys.argv[2]).write_text(json.dumps(d))
PY
scale=1
pair_eval() {
  local folder=$1 protocol_path=$2 extra_steps=$3 seed=$4 obstacle=$5 increment=$6
  mkdir -p "$folder"
  for arm in research official; do
    echo "eval $folder $arm" >"$out/status"
    local ckpt
    if (( increment == 0 )); then
      ckpt=$(cat "$parents/$arm-formal/checkpoint")
    else
      ckpt=$(find "$out/$arm" -type d -name "$(printf 'iter-%06d' "$increment")")
    fi
    test -f "$ckpt/actor.pt"
    local extra=()
    if [[ $arm == research ]]; then extra+=(--save-starts); fi
    if ((extra_steps)); then extra+=(--max-steps "$extra_steps"); fi
    PYTHONPATH="$repo/src:$repo/scripts" "$py" scripts/eval_scene_flat_regression.py "$ckpt" "$protocol_path" "$folder/starts.npz" "$folder/$arm.json" --rough-seed "$seed" --rough-scale .25 --obstacle-scale "$obstacle" --matched-scene --measure-stance-slip "${extra[@]}" >"$folder/$arm.log" 2>&1
  done
}
pair_eval "$out/pilot" "$out/pilot.json" 1200 1800 1 0
scale=$("$py" - "$out/pilot" <<'PY'
import json,sys
from pathlib import Path
rows=[json.loads(p.read_text())["per_motion"] for p in [Path(sys.argv[1])/f"{a}.json" for a in ("official","research")]]
rates=[sum(r["obstacle_bands_crossed"] for r in g)/max(1,sum(r["obstacle_bands_encountered"] for r in g)) for g in rows]
print(1.5 if min(rates)>.95 and all(sum(r["obstacle_bands_encountered"] for r in g)>=4 for g in rows) else .6 if max(rates)<.20 and all(any(r["obstacle_bands_encountered"] for r in g) for g in rows) else 1.)
PY
)
echo "$scale" >"$out/obstacle_scale"
for arm in research official; do
  mkdir "$out/$arm"
  cd "$out/$arm"
  echo "training $arm" >"$out/status"
  entry=train_g1_fixed_reference.py
  export PYTHONPATH="$repo/src:$repo/scripts"
  if [[ $arm == official ]]; then
    entry=train_g1_pinned_official.py
    export PYTHONPATH="$upstream/src"
  fi
  "$py" "$repo/scripts/$entry" --obstacle-parent "$(cat "$parents/$arm-formal/checkpoint")" --obstacle-scale "$scale" --iterations 20000 >train.log 2>&1
done
cd "$repo"
for increment in 0 5000 10000 20000; do
  for seed in 1802 1803 1702; do
    obstacle=$scale
    if [[ $seed == 1702 ]]; then obstacle=0; fi
    pair_eval "$out/eval/$((40000+increment))/$seed" "$protocol" 0 "$seed" "$obstacle" "$increment"
  done
done
echo complete >"$out/status"
