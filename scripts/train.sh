#!/bin/sh
# Launch Velocity Command training; all parameters go to the training entry.
# Examples:
#   scripts/train.sh experiment=rl
#   scripts/train.sh --background experiment=frozen_motion_teacher training.log_dir=runs/teacher_seed0
set -eu
cd "$(dirname "$0")/.."
exec .venv/bin/python -m tools.experiments.launch_training "$@"
