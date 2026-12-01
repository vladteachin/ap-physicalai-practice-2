#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
export XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl
while pgrep -f "train.py --exp_name num_envs_2048" >/dev/null; do sleep 30; done
[ -f logs/num_envs_2048/result.json ] || python3 run_experiment.py num_envs_2048 --skip_train
[ -f logs/box_target_strong/result.json ] || python3 run_experiment.py box_target_strong --reward_scale box_target=40.0
[ -f logs/qpos_strong/result.json ] || python3 run_experiment.py qpos_strong --reward_scale robot_target_qpos=30.0
[ -f logs/learning_rate_3e-4/result.json ] || python3 run_experiment.py learning_rate_3e-4 --learning_rate 3e-4
cd logs && rm -f /content/results.zip
for d in */; do
  d=${d%/}
  last=$(ls "$d"/model_*.pt | awk -F'model_' '{print $2+0, $0}' | sort -n | tail -1 | cut -d' ' -f2)
  zip -q -r /content/results.zip "$d" -x "$d/model_*.pt" "$d/git/*"
  zip -q /content/results.zip "$last"
done
ls -la /content/results.zip
