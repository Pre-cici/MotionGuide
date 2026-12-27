# Velocity tracking and motion retention

The experiments compare how closely G1 follows commanded velocities, how far it drifts during command changes and how well it retains its original motion tracking interface. All methods start from the same Uni-SuperMimic checkpoint. Training used one NVIDIA GeForce RTX 4080 SUPER, seed 0 and 2,000 updates. Evaluation used MuJoCo at 50 Hz.

## Comparison

| Method | Lateral ↓ | Turning ↓ | Position (m) ↓ | Motion ↑ |
| --- | ---: | ---: | ---: | ---: |
| Distillation | 1.754 | 1.466 | 2.734 | 40/40 |
| RL | 0.576 | 0.504 | 0.730 | 39/40 |
| AMP | 0.651 | 0.691 | 0.587 | 40/40 |
| **Ours** | **0.400** | **0.500** | **0.477** | **40/40** |

Distillation learns from reference motions. RL optimizes the velocity command directly and reduces error on both grids. AMP adds a discriminator trained on locomotion clips. Its mean path error is lower than RL's even though its fixed-command errors are higher. MotionGuide uses the student's predicted motion to obtain a teacher action for the current state, including when the command was sampled independently of a reference clip.

### Fixed commands

![Velocity errors on the lateral and turning grids](../assets/velocity_grid.png)

Each column shows one policy. Darker cells indicate higher error. Dots mark the lowest error for each command among policies that all completed the trial. The color scale saturates at 1.2. Rankings use the original scores.

The two 7 × 7 grids pair forward speed with either lateral speed or yaw rate. The third command is zero. Seven straight commands appear in both grids, giving 91 unique trials. Each trial lasts five seconds. For the last two seconds, we divide the mean absolute errors in forward speed, lateral speed and yaw rate by 0.15 m/s, 0.15 m/s and 0.30 rad/s respectively, then average the three values.

MotionGuide has the lowest error in 37 of 49 lateral cells. At a lateral command magnitude of 0.75 m/s, its forward speed error is 57.9% lower than RL's. On the turning grid, yaw-rate error falls from 0.136 to 0.114 rad/s, while lateral error rises from 0.085 to 0.098 m/s. This leaves the aggregate scores close at 0.500 and 0.504.

![Forward and lateral errors as the lateral command increases](../assets/translation.png)

Each point averages seven forward speeds. At nonzero lateral speeds we pool left and right commands, giving 14 trials per point. At the highest lateral speed, MotionGuide reduces forward error from 0.124 to 0.052 m/s and lateral error from 0.132 to 0.097 m/s relative to RL.

### Continuous commands

![Commanded and measured velocities during the two sequences](../assets/command_response.png)

The black steps show the commands. Each colored trace averages the preceding 0.20 s of measured velocity. The first sequence covers walking, running and stopping over 16 s. The second covers sidesteps and turns at walking and running speeds over 19 s. The robot resets between sequences and moves continuously within each one. A separate 25 s standing trial brings the total to 94.

![Reference and measured XY trajectories](../assets/xy_paths.png)

**Position** averages the planar distance between the robot and the integrated command path over 1,750 shared steps. Starting at the initial pose, we integrate yaw rate and rotate the requested body-frame velocity into the world frame using the commanded heading. This metric captures accumulated drift even when instantaneous speed errors are small.

**Motion** uses the motion encoder and shared decoder. We take the central five seconds of each of 40 LAFAN1 training clips and count how many windows the robot finishes within the height and tilt limits.

[Watch the synchronized comparison](../assets/comparison.mp4)

## Component ablation

| Method | Lateral ↓ | Turning ↓ | Position (m) ↓ | Motion ↑ |
| --- | ---: | ---: | ---: | ---: |
| RL | 0.576 | 0.504 | 0.730 | 39/40 |
| RL + Motion Guidance | 0.559 | 0.577 | 1.252 | 40/40 |
| **RL + Motion Guidance + Heading** | **0.400** | **0.500** | **0.477** | **40/40** |

![Paths in both sequences and absolute heading error during the turning sequence](../assets/components.png)

Motion Guidance improves the lateral score and completes all 40 motion windows. Its action target follows the student's predicted trajectory, which can already contain a heading error. Adding the integrated heading target gives the controller a way to correct that error. At a fixed guidance weight of 0.1, mean path error falls from 1.252 m to 0.477 m, a 61.9% reduction.

![Distance from the commanded path in the main comparison and component ablation](../assets/distance.png)

The lower right panel shows the effect during the running turn at 12–16 s. With guidance alone, position error grew from 0.96 to 4.59 m. With heading feedback it fell from 0.58 to 0.49 m. The curves show the original 50 Hz measurements on an inverse hyperbolic sine scale, with ticks in meters.

[Watch the component ablation](../assets/components.mp4)

## Reproduction

Start with [installation and asset preparation](../README.md#install-and-prepare-the-assets) and [download the pretrained tracker](../README.md#download-the-pretrained-tracker) for the motion reference. Run the commands from the repository root.

### Evaluate the released policies

The following commands download the four inference packages and verify their checksums. Use a fresh checkout or keep `runs/{distillation,rl,amp,motionguide}` available for the release. `unzip -n` preserves any files already present.

```bash
base=https://github.com/Pre-cici/MotionGuide/releases/download/v0.1.0
for file in motionguide.zip rl.zip amp.zip distillation.zip SHA256SUMS; do
  curl -fL --retry 3 -o "runs/$file" "$base/$file" || exit 1
done
(cd runs && shasum -a 256 -c SHA256SUMS) || exit 1
for policy in motionguide rl amp distillation; do
  unzip -n "runs/$policy.zip" -d runs
done
bash scripts/compare.sh main
uv run python -m tools.experiments.plot_command_response
```

The component ablation also needs the guidance-only policy. Train `experiment=rl_teacher` in `runs/guidance` using the command below, then run `bash scripts/compare.sh components` and repeat the plotting command.

### Train all policies

Use new run directories for training. The following commands assume a fresh `runs/` directory containing only the pretrained tracker. The training launcher preserves existing run directories.

```bash
uv run python -m tools.experiments.prepare_amp restore
./scripts/train.sh experiment=distillation algo.seed=0 training.log_dir=runs/distillation
./scripts/train.sh experiment=rl algo.seed=0 training.log_dir=runs/rl
./scripts/train.sh experiment=rl_amp algo.seed=0 training.log_dir=runs/amp
./scripts/train.sh experiment=rl_teacher algo.seed=0 training.log_dir=runs/guidance
./scripts/train.sh experiment=motionguide algo.seed=0 training.log_dir=runs/motionguide
```

The AMP preparation command reconstructs 146 reviewed segments from local LAFAN1 files and checks each segment against the [selection and checksums](../tools/experiments/amp_clips.json). Only the AMP baseline uses these segments. The [MotionGuide preset](../src/unisupermimic/conf/supermimic/experiment/motionguide.yaml) inherits the guidance weight of 0.1 from `rl_teacher` and sets the heading reward weight to 2.0.

```bash
bash scripts/compare.sh main
bash scripts/compare.sh components
uv run python -m tools.experiments.plot_command_response
```

Use fresh output directories. Video rendering requires an OpenGL context. On a headless Linux GPU machine, set `MUJOCO_GL=egl` before running the comparisons.

The comparison scripts write to `eval/comparison/` and `eval/ablation/components/`. Each directory contains `report.md`, `velocity/tracking.csv`, `motion/per_clip.csv`, `video/velocity.csv` and `video/velocity.mp4`. The plotting command reads those results and exports PNG and PDF figures to `eval/figures/`. It expects all 91 grid trials and both sequences to finish. For runs that end early, use the individual comparison reports, which score shared samples and mark incomplete trials.
