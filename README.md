# MotionGuide

**Training humanoid velocity policies with predicted motion references**

MotionGuide trains a simulated Unitree G1 to walk, run, sidestep and turn in response to forward speed, lateral speed and yaw rate commands. During training, a pretrained motion tracker uses the robot's predicted movement to guide its next action. At inference, the velocity policy controls 29 joints at 50 Hz in a single forward pass.

[![Distillation, RL, AMP and MotionGuide following the same velocity commands in MuJoCo](assets/comparison.webp)](https://raw.githubusercontent.com/Pre-cici/MotionGuide/main/assets/comparison.mp4)

Distillation, RL, AMP and MotionGuide (bottom right) follow the same commands. [Download the full-resolution comparison (35 s, MP4)](https://raw.githubusercontent.com/Pre-cici/MotionGuide/main/assets/comparison.mp4)

[Quick start](#quick-start) · [Weights](https://github.com/Pre-cici/MotionGuide/releases/tag/v0.1.0) · [Method](#method) · [Results](#results) · [Reproduction](docs/experiments.md#reproduction)

On two continuous command sequences, MotionGuide reduced mean path error from **0.730 m to 0.477 m** compared with direct reinforcement learning. The same controller also completed **40 of 40** whole-body motion tracking windows.

## Method

### Motion Guidance

A motion tracker needs a reference trajectory. A command such as “run at 1.8 m/s while turning at 0.55 rad/s” leaves the joint motion unspecified. MotionGuide uses the student's own predictions as the reference, so the tracker can supervise commands sampled independently of recorded clips.

![The velocity student predicts a motion through the world model. The frozen teacher tracks it and supplies an action target.](assets/motion_teacher.png)

A frozen world model rolls out the student policy for 32 steps. At each valid step, the tracker sees the next ten predicted frames and returns a target for the **current** action. The student learns to match this target while optimizing velocity tracking. Gradients stop at the teacher target.

The velocity and motion encoders share an action decoder. Motion tracking updates the motion encoder and decoder. Velocity gradients pass through the decoder to train the velocity encoder. The resulting policy supports both velocity commands and whole-body reference tracking.

### Heading correction

A robot can match its commanded forward speed while facing a few degrees off course. Even after the yaw rate returns to zero, that offset keeps pushing the robot away from the intended path.

![A persistent yaw offset causes drift. Heading feedback steers the robot back to the commanded direction.](assets/heading_feedback.png)

MotionGuide integrates the commanded yaw rate from the initial heading. The actor and critic observe the difference between the target and actual headings, and the reward penalizes this angular error. In the last two seconds of the running turn, adding heading feedback reduced mean absolute heading error from **47.6° to 5.9°**.

[Method and equations](docs/method.md) · [中文方法说明](docs/method.zh-CN.md) · [Component ablation](docs/experiments.md#component-ablation)

## Quick start

Use Python 3.10–3.13 and [uv](https://docs.astral.sh/uv/). You can run the released policies locally in MuJoCo on CPU. Full training uses MJWarp on an NVIDIA GPU with CUDA.

### Install and prepare the assets

```bash
git clone https://github.com/Pre-cici/MotionGuide.git
cd MotionGuide
uv sync --locked
uv run tools/prepare_supermimic_assets.py
mkdir -p runs
```

The asset tool prepares the G1 model and 40 retargeted LAFAN1 motions. UniLab downloads additional robot assets on first use.

### Run the released policy

```bash
curl -fL --retry 3 -o runs/motionguide.zip \
  https://github.com/Pre-cici/MotionGuide/releases/download/v0.1.0/motionguide.zip
unzip -n runs/motionguide.zip -d runs
./scripts/launch_viewer.sh runs/motionguide --port 8080
```

Open [the viewer](http://127.0.0.1:8080) and select **Velocity Command** to drive the student. To evaluate the same policy without a browser, run the following command from the repository root.

```bash
uv run unisupermimic-eval-velocity --run-dir runs/motionguide --backend mujoco \
  --commands '0.7,0,0;0,0.35,0;1.8,0,0.55' --output eval/motionguide.json
```

| Inference weights | Training updates | Download |
| --- | ---: | --- |
| MotionGuide | 2,000 | [motionguide.zip](https://github.com/Pre-cici/MotionGuide/releases/download/v0.1.0/motionguide.zip) |
| RL | 2,000 | [rl.zip](https://github.com/Pre-cici/MotionGuide/releases/download/v0.1.0/rl.zip) |
| AMP | 2,000 | [amp.zip](https://github.com/Pre-cici/MotionGuide/releases/download/v0.1.0/amp.zip) |
| Distillation | 2,000 | [distillation.zip](https://github.com/Pre-cici/MotionGuide/releases/download/v0.1.0/distillation.zip) |

Each archive contains `last.pt`, `run_config.json` and the weight license and attribution. Use an empty destination for each policy. The inference packages omit optimizer and critic states. [SHA-256 checksums](https://github.com/Pre-cici/MotionGuide/releases/download/v0.1.0/SHA256SUMS) · [Compare all four policies](docs/experiments.md#evaluate-the-released-policies)

## Training

### Download the pretrained tracker

```bash
curl -fL --retry 3 -o runs/lafan1_ckpt_012000.pt \
  https://github.com/Motphys/Uni-SuperMimic/releases/download/checkpoints-v1/lafan1_ckpt_012000.pt
```

The [Uni-SuperMimic checkpoint](https://github.com/Motphys/Uni-SuperMimic/releases/tag/checkpoints-v1) initializes the motion policy, teacher and world model. It also provides the reference tracker for the four-policy comparison.

### Run two local updates

This small run checks the training and evaluation pipeline. Choose a new output directory each time.

```bash
./scripts/train.sh experiment=motionguide task=g1_super_mimic/mujoco \
  algo.num_envs=2 algo.motion_num_envs=2 \
  algo.pi_batch=2 algo.buffer_steps=32 algo.warmup_steps=12 algo.iterations=2 \
  algo.critic_epochs=1 algo.critic_minibatches=1 training.checkpoint_interval=0 \
  training.log_dir=runs/smoke

uv run unisupermimic-eval-velocity --run-dir runs/smoke --backend mujoco \
  --commands '0,0,0;0.7,0,0;1.8,0,0' --output eval/smoke.json
```

Each triple gives forward and lateral speed in m/s and yaw rate in rad/s. The evaluator resets the robot before each command and saves the measurements in `eval/smoke.json`.

### Train and inspect MotionGuide

```bash
./scripts/train.sh experiment=motionguide algo.seed=0 training.log_dir=runs/motionguide_local
./scripts/launch_viewer.sh runs/motionguide_local --port 8080
```

The [MotionGuide preset](src/unisupermimic/conf/supermimic/experiment/motionguide.yaml) enables both motion guidance and heading correction. It runs [2,000 updates with 2,048 environments per interface](src/unisupermimic/conf/supermimic/velocity_command.yaml). Keep `last.pt` and `run_config.json` together. Open [the viewer](http://127.0.0.1:8080) and select **Velocity Command** to drive the student.

[Training options and checkpoints](scripts/README.md) · [Baseline training, evaluation and plotting](docs/experiments.md#reproduction)

## Results

We evaluated the four policies in MuJoCo after 2,000 training updates with seed 0. Each policy received the same 94 velocity trials and 40 five-second reference windows from the training clips.

| Method | Lateral ↓ | Turning ↓ | Position (m) ↓ | Motion ↑ |
| --- | ---: | ---: | ---: | ---: |
| Distillation | 1.754 | 1.466 | 2.734 | 40/40 |
| RL | 0.576 | 0.504 | 0.730 | 39/40 |
| AMP | 0.651 | 0.691 | 0.587 | 40/40 |
| **Ours (MotionGuide)** | **0.400** | **0.500** | **0.477** | **40/40** |

**Lateral** and **Turning** measure normalized velocity error on two grids. **Position** measures mean distance from the path obtained by integrating the commands. **Motion** counts completed tracking windows.

### Fixed commands

![Normalized velocity errors on the lateral and turning grids. Darker blue means larger error.](assets/velocity_grid.png)

Dots mark the lowest error for each command. MotionGuide led on 37 of 49 lateral commands and 28 of 49 turning commands. At a lateral speed of 0.75 m/s, it reduced forward speed error by 57.9% relative to RL.

### Continuous commands

![Commanded and measured paths for walking, running, stopping, sidestepping and turning](assets/xy_paths.png)

The dotted line follows the commanded path. Open circles mark the stop command and filled circles mark the final position. RL and MotionGuide scored within 0.004 on the turning grid. When the robot received the stop command after a running turn, their position errors were 1.49 m and 0.49 m respectively.

[Four-policy comparison (35 s)](assets/comparison.mp4) · [Component ablation (35 s)](assets/components.mp4) · [Command grids and velocity traces](docs/experiments.md)

## Development

```bash
make check
uv run pytest -q
```

For tests that only need the G1 model, run `uv run tools/prepare_supermimic_assets.py --robot-only` after installation.

## Related work and credits

- [SuperMimic](https://supermimic.github.io/) introduces the differentiable world model and motion tracking framework. MotionGuide builds on the [Apache-2.0 revision of Uni-SuperMimic](https://github.com/Motphys/Uni-SuperMimic/tree/d78a5e2bc26ee26c3a94ae10418b7fb9018836ee) and uses [UniLab](https://pypi.org/project/unilab/) for simulation.
- [DeepMimic](https://doi.org/10.1145/3197517.3201311) and [AMP](https://doi.org/10.1145/3450626.3459670) provide background on reference tracking and adversarial motion priors. [HOVER](https://arxiv.org/abs/2410.21229) studies humanoid control across command interfaces.
- [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) provides the motion data. The asset tool uses the [G1 retargeting](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset).

Code is distributed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) and [third-party licenses](LICENSES/) for attribution. The inference packages include the [upstream weight terms](https://github.com/Motphys/Uni-SuperMimic/blob/5d88ec57bbb85d3e79ac2f1fb3cbdbbd5e6f6e79/LICENSE), including the restrictions in Section 2. LAFAN1 is distributed separately under [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).
