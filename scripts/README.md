# MotionGuide 脚本使用指南

以下命令在仓库根目录执行。`scripts/` 提供常用入口，`tools/experiments/` 放实验评估和数据工具。训练使用已有的 `.venv`（可以是软链接），不会自动安装依赖。

## 1. 训练：`scripts/train.sh`

```bash
# 预检配置、权重、资产和仿真后端，不创建运行目录
./scripts/train.sh --check experiment=rl_teacher env.commands.motion.heading_weight=2.0 training.log_dir=runs/teacher_seed0

# 本地 MuJoCo 短测：两次更新
./scripts/train.sh experiment=rl_teacher env.commands.motion.heading_weight=2.0 task=g1_super_mimic/mujoco \
  algo.num_envs=2 algo.motion_num_envs=2 algo.pi_batch=2 algo.buffer_steps=32 \
  algo.warmup_steps=12 algo.iterations=2 algo.critic_epochs=1 algo.critic_minibatches=1 \
  training.checkpoint_interval=0 training.log_dir=runs/smoke/teacher

# 服务器 GPU 后台训练；SSH 断开后继续
./scripts/train.sh --background experiment=rl_teacher env.commands.motion.heading_weight=2.0 \
  algo.seed=0 training.log_dir=runs/teacher_seed0
./scripts/train.sh --status runs/teacher_seed0
```

`experiment=` 可选 `distillation`、`rl`、`joint_rl`、`rl_amp`、`rl_teacher`、`frozen_motion`、`frozen_motion_amp`、`frozen_motion_teacher`。默认 `mjwarp` 需要 CUDA，正式预设每接口 2,048 个环境、2,000 次更新。换成 MuJoCo 不会自动缩小预算。两种 Teacher 预设默认权重为 `0.1`，可用 `algo.teacher_weight=0.3` 覆盖。`rl_teacher` 按纯 RL 更新 Motion Encoder 和共享 Decoder，动作目标仍由独立冻结的预训练教师生成。

默认前台运行，每次只启动一个 run，不支持 `-m`。加 `--cfg job --resolve` 可只查看 Hydra 配置。每次训练都要指定一个**尚不存在**的输出目录。`training.warm_start_checkpoint=...` 是用已有权重开始新阶段；`training.resume_checkpoint=...` 会恢复优化器和迭代计数。两者都写入新目录。

`launch.json` 和 `launch_config.yaml` 记录启动命令、进程、源码指纹与解析配置；`run_config.json` 记录实际训练配置。`console.log` 收集终端输出，`train.log` 记录运行消息，`train.jsonl` 和 `tensorboard/` 保存逐次更新指标。结束后查看 `exit_code.txt`、`summary.json` 和 `last.pt`。

## 2. 查看与下载训练结果

```bash
# 打开实时 TensorBoard，无需转换 JSONL
./scripts/training_status.sh runs/teacher_seed0 --port 6006

# 用 Viser 查看同一策略的两个控制接口
./scripts/launch_viewer.sh runs/teacher_seed0 --port 8080 \
  --source-checkpoint runs/lafan1_ckpt_012000.pt

# 拉取服务器运行产物，替换主机、端口和目录
bash scripts/pull_checkpoint.sh -p 22 user@host:/path/to/runs/teacher_seed0 runs/teacher_seed0
```

Viewer 的 `Velocity Command` 是训练后学生；`Motion Tracking (Velocity prediction)` 是用预训练教师实时跟踪预测轨迹的诊断模式，两者不要混作同一评估结果。

## 3. 评估和画图

先将 `BASE` 和 `OTHER` 改成已有的运行目录（含 `run_config.json` 与 `last.pt`）。正式评估输出目录必须尚不存在。

```bash
BASE=runs/teacher_no_heading
OTHER=runs/teacher_seed0
OUT=eval/diagnostics/teacher_heading_comparison

# 快速测试一份权重的站、走、跑，每条指令单独重置
uv run --no-sync unisupermimic-eval-velocity --run-dir "$OTHER" --backend mujoco \
  --commands '0,0,0;0.7,0,0;1.8,0,0' --output eval/diagnostics/teacher_velocity/result.json

# 配对速度评估：两个指令网格、连续切换、25 秒零指令
uv run --no-sync python -m tools.experiments.compare_velocity_command \
  --run teacher "$BASE" --run heading "$OTHER" --output "$OUT/velocity"

# 配对 Motion Tracking，自动加入原始预训练策略
uv run --no-sync python -m tools.experiments.compare_motion_tracking \
  --source runs/lafan1_ckpt_012000.pt --run teacher "$BASE" --run heading "$OTHER" \
  --output "$OUT/motion"

# 相同指令下的同步回放和 50 Hz 轨迹
uv run --no-sync python -m tools.experiments.render --only velocity \
  --run teacher "$BASE" --run heading "$OTHER" --output "$OUT/video"

# 从上面三组输出生成指标表、PNG 与矢量 PDF
uv run --no-sync python -m tools.experiments.summarize_results "$OUT" \
  --method teacher --method heading --title 'RL Teacher 朝向对照' \
  --intro 'Teacher 权重为 0.1，两组均直接部署学生。'
```

增加 `--run LABEL RUN_DIR` 可加入 AMP 或其他方法。Motion 默认测训练参考片段；留出评估用 `--motion-files` 指定片段。速度网格是控制指标，不衡量同速下的脚滑和步态质量。

## 4. 准备数据与其他工具

```bash
# 准备 G1 资产及默认 LAFAN1 动作；仅准备机器人时加 --robot-only
uv run tools/prepare_supermimic_assets.py

# 提取 AMP 候选，再用浏览器逐段审阅
uv run --no-sync python -m tools.experiments.prepare_amp extract --output data/amp_candidates
uv run --no-sync python -m tools.experiments.prepare_amp review \
  --manifest data/amp_candidates/manifest.json --port 8082
```

AMP 训练使用审核后的动作片段，具体参数见 `uv run python -m tools.experiments.prepare_amp --help`。其他入口如下。

| 入口 | 用途 |
|---|---|
| `uv run unisupermimic-train` | 原版 Motion Tracking 训练，与 `scripts/train.sh` 的多接口训练分开 |
| `uv run unisupermimic-eval --backend mujoco --ckpt runs/lafan1_ckpt_012000.pt` | 单个 Motion checkpoint 的首帧全片跟踪评估 |
| `uv run unisupermimic-video` / `uv run unisupermimic-video-velocity` | 导出 Motion / Velocity 回放视频 |
| `uv run unisupermimic-boneseed` / `uv run tools/prepare_boneseed.py` | 可选 BONES-SEED 数据准备 |
| `uv run pytest` / `make check` | 本地测试 / 静态检查 |

方法见[教师指导方法](../docs/method.md)，实验结果见[项目主页](../README.md)。
