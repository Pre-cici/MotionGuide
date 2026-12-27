#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

case ${1:-} in
  main)
    out=eval/comparison
    title='Velocity tracking'
    labels=(Distillation RL 'RL + AMP' Ours)
    runs=(distillation rl amp motionguide)
    columns=2
    ;;
  components)
    out=eval/ablation/components
    title='Component ablation'
    labels=(RL 'RL + Motion Guidance' Ours)
    runs=(rl guidance motionguide)
    columns=3
    ;;
  *) echo "Usage: $0 {main|components}" >&2; exit 2 ;;
esac

run_args=()
methods=()
for i in "${!labels[@]}"; do
  run_args+=(--run "${labels[i]}" "runs/${runs[i]}")
  methods+=(--method "${labels[i]}")
done

uv run python -m tools.experiments.compare_velocity_command "${run_args[@]}" --output "$out/velocity"
uv run python -m tools.experiments.compare_motion_tracking "${run_args[@]}" --output "$out/motion"
uv run python -m tools.experiments.render --only velocity "${run_args[@]}" \
  --columns "$columns" --output "$out/video"
uv run python -m tools.experiments.summarize_results "$out" "${methods[@]}" \
  --title "$title" --intro 'MuJoCo, seed 0.'
