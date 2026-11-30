#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
out=$(realpath -m "${1:?new experiment directory}")
upstream=$(realpath "${2:?pinned upstream checkout}")
python_bin=${G1_PYTHON:-$repo/.venv/bin/python}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 WANDB_MODE=disabled MUJOCO_GL=egl PYTHONUNBUFFERED=1
mkdir "$out"
trap 'echo "failed at line $LINENO" >> "$out/status"' ERR
git -C "$repo" rev-parse HEAD > "$out/commit"
git -C "$upstream" rev-parse HEAD > "$out/upstream"
for arm in research official; do
  if [[ $arm == research ]]; then
    export PYTHONPATH="$repo/src:$repo/scripts"
    entry="$repo/scripts/train_g1_fixed_reference.py"
  else
    export PYTHONPATH="$upstream/src"
    entry="$repo/scripts/train_g1_pinned_official.py"
  fi
  # Verify a full update and a fresh reload before investing in the 40K job.
  for stage in smoke formal; do
    folder="$out/$arm-$stage"
    mkdir "$folder"
    cd "$folder"
    echo "$arm $stage" > "$out/status"
    iterations=40000
    if [[ $stage == smoke ]]; then iterations=32; fi
    "$python_bin" "$entry" --iterations "$iterations" >train.log 2>&1
    checkpoint=$(find . -type d -name "$(printf 'iter-%06d' "$iterations")")
    test -f "$checkpoint/actor.pt"
    realpath "$checkpoint" > "$folder/checkpoint"
    if [[ $stage == smoke ]]; then
      cd "$repo"
      PYTHONPATH="$repo/src:$repo/scripts" "$python_bin" scripts/eval_scene_flat_regression.py \
        "$(cat "$folder/checkpoint")" docs/experiments/g1_moves_heldout6.json \
        "$folder/starts.npz" "$folder/reload.json" --save-starts --max-steps 3 >"$folder/reload.log" 2>&1
    fi
  done
done
cd "$repo"
export PYTHONPATH="$repo/src:$repo/scripts"
for suite in lafan40_seed42 g1_moves_heldout6; do
  for terrain in flat 1702 1703 1704; do
    panel="$out/evaluation/$suite/$terrain"
    mkdir -p "$panel"
    args=(--measure-stance-slip --matched-scene)
    if [[ $terrain != flat ]]; then args+=(--rough-seed "$terrain" --rough-scale 0.25); fi
    for arm in research official; do
      echo "evaluating $suite $terrain $arm" > "$out/status"
      extra=()
      if [[ $arm == research ]]; then extra+=(--save-starts); fi
      "$python_bin" scripts/eval_scene_flat_regression.py "$(cat "$out/$arm-formal/checkpoint")" \
        "docs/experiments/$suite.json" "$panel/starts.npz" "$panel/$arm.json" \
        "${args[@]}" "${extra[@]}" >"$panel/$arm.log" 2>&1
    done
  done
done
echo complete > "$out/status"
