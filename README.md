# MotionGuide

MotionGuide trains a simulated Unitree G1 to follow forward, lateral and yaw-rate commands while retaining a separate whole-body motion tracking interface. The velocity controller uses **Motion Teacher guidance and heading correction**. At deployment, the student maps observation history and a velocity command directly to 29 joint actions.

## How it works

1. A differentiable world model rolls out the student's actions for 32 control steps. A frozen motion tracker reads ten predicted frames at a time and supplies a target for the current action. The target is detached before training the velocity encoder.
2. The motion and velocity encoders share an action decoder. Motion returns update the motion encoder and decoder. Velocity gradients pass through the decoder to the velocity encoder.
3. The controller integrates commanded yaw rate from the initial heading. The actor and critic observe relative heading, and the velocity reward penalizes accumulated heading error. This helps when the robot tracks speed in its own frame while drifting off the commanded path.

[Method and equations (中文)](docs/method.md) · [Training and evaluation commands (中文)](scripts/README.md)

## Quick start

Use Python 3.10–3.13 and [uv](https://docs.astral.sh/uv/). Run commands from the repository root. The default training backend uses MJWarp on CUDA. The short check below uses MuJoCo and a small replay buffer.

```bash
uv sync --locked
uv run tools/prepare_supermimic_assets.py
mkdir -p runs
curl -fL --retry 3 -o runs/lafan1_ckpt_012000.pt \
  https://github.com/Motphys/Uni-SuperMimic/releases/download/checkpoints-v1/lafan1_ckpt_012000.pt
```

The asset tool downloads G1 meshes and 40 retargeted LAFAN1 clips. On first launch, UniLab may also fetch robot assets from Hugging Face. The checkpoint initializes the motion policy, frozen teacher and world model. Its SHA-256 is `2ee3cb2a4e4c12518087bd595a23e6ab9a0e47e2f53170d14dc449539f8a8ff3`.

### Run two updates locally

```bash
./scripts/train.sh experiment=rl_teacher task=g1_super_mimic/mujoco \
  env.commands.motion.heading_weight=2.0 algo.num_envs=2 algo.motion_num_envs=2 \
  algo.pi_batch=2 algo.buffer_steps=32 algo.warmup_steps=12 algo.iterations=2 \
  algo.critic_epochs=1 algo.critic_minibatches=1 training.checkpoint_interval=0 \
  training.log_dir=runs/smoke
```

### Train and evaluate

Use a fresh output directory for each run. The full preset uses 2,048 environments per interface and 2,000 updates. `rl_teacher` sets the teacher weight to 0.1. The heading override enables both heading observations and the reward term.

```bash
./scripts/train.sh experiment=rl_teacher algo.seed=0 \
  env.commands.motion.heading_weight=2.0 training.log_dir=runs/teacher_seed0

uv run unisupermimic-eval-velocity --run-dir runs/teacher_seed0 --backend mujoco \
  --commands '0,0,0;0.7,0,0;1.8,0,0' --output eval/velocity.json
```

For the paired comparison in the [script guide](scripts/README.md), train a second student with `env.commands.motion.heading_weight=0.0 training.log_dir=runs/teacher_no_heading`. Keep `run_config.json` beside `last.pt`. The distribution is named `motionguide`. The Python namespace and CLI prefix remain `unisupermimic` for compatibility with saved Hydra configurations and existing commands.

## Simulation results

Each policy ran the same 94 MuJoCo trials at update 2,000. The two grids pair forward speed with lateral speed or yaw rate. Each score averages the last two seconds of absolute tracking errors on all three axes, normalized by 0.15 m/s, 0.15 m/s and 0.30 rad/s. Lower scores are better.

| Policy | Lateral grid ↓ | Turning grid ↓ | Mean XY error ↓ | Motion windows ↑ |
| --- | ---: | ---: | ---: | ---: |
| Distillation | 1.754 | 1.466 | 2.734 m | 40/40 |
| RL | 0.576 | 0.504 | 0.730 m | 39/40 |
| RL + AMP | 0.651 | 0.691 | 0.587 m | 40/40 |
| Motion Teacher only | 0.559 | 0.577 | 1.252 m | 40/40 |
| **Motion Teacher + heading** | **0.400** | **0.500** | **0.477 m** | **40/40** |

Mean XY error measures distance from the command-integrated path over 1,750 shared steps of walking, running, stopping, sidestepping and turning. At fixed teacher weight, heading correction reduced this error by 61.9%. A heading-only RL control would be needed to isolate the teacher's contribution under heading correction. These results cover one seed and 40 five-second windows from training clips. Completing a window means the robot stayed within the height and tilt limits. Joint and root errors can still vary.

## Development

```bash
make check
uv run pytest -q
```

The standard tests require the G1 robot assets. `uv run tools/prepare_supermimic_assets.py --robot-only` prepares them without downloading the motion library. Generated assets, checkpoints, logs and evaluation outputs stay local.

## Related work and credits

- [SuperMimic](https://supermimic.github.io/) introduces the differentiable world model and motion tracking framework. This project adapts code and uses the pretrained checkpoint from [Motphys/Uni-SuperMimic](https://github.com/Motphys/Uni-SuperMimic) on [UniLab](https://pypi.org/project/unilab/).
- [DeepMimic](https://doi.org/10.1145/3197517.3201311) and [AMP](https://doi.org/10.1145/3450626.3459670) provide background on reference tracking and adversarial motion priors. [HOVER](https://arxiv.org/abs/2410.21229) studies humanoid control across command interfaces.
- [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) provides the motion data. The asset tool uses the [G1 retargeting](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset).

Code is distributed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) and [third-party licenses](LICENSES/) for attribution. Downloaded models and datasets retain their own terms.
