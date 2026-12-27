# Training and checkpoints

Follow the [installation steps](../README.md#quick-start) first. Run commands from the repository root. The launcher reads the environment in `.venv` and accepts Hydra overrides.

## Inspect a run before training

```bash
./scripts/train.sh --check experiment=motionguide training.log_dir=runs/motionguide
```

`--check` validates the configuration, assets, source weights and simulation backend. The default backend is MJWarp. For a small MuJoCo run, use the [two-update example](../README.md#run-two-local-updates).

## Run in the background

```bash
./scripts/train.sh --background experiment=motionguide algo.seed=0 training.log_dir=runs/motionguide
./scripts/train.sh --status runs/motionguide
./scripts/training_status.sh runs/motionguide --port 6006
```

The last command serves TensorBoard. The run directory contains `train.jsonl` for per-update metrics, `console.log` for process output and `summary.json` for final statistics. Use `run_config.json` and `last.pt` together for evaluation.

## Resume training

```bash
./scripts/train.sh experiment=motionguide \
  training.resume_checkpoint=runs/motionguide/last.pt algo.iterations=2500 \
  training.log_dir=runs/continued
```

Use the same experiment and model settings as the original run. `algo.iterations` sets the total update count. `training.resume_checkpoint` restores the optimizer and iteration counter. To initialize a new training stage from saved weights, use `training.warm_start_checkpoint` instead. Each launch writes to a new directory.

## Inspect a policy

```bash
./scripts/launch_viewer.sh runs/motionguide --port 8080
uv run unisupermimic-eval-velocity --run-dir runs/motionguide --backend mujoco \
  --commands '0,0,0;0.7,0,0;0,0.35,0;0.5,0,0.6' --output eval/commands.json
```

In the viewer, **Velocity Command** runs the student. **Motion Tracking (Velocity prediction)** lets the frozen teacher track the student's predicted motion. The [comparison presets](../docs/experiments.md#reproduction) evaluate the student directly.
