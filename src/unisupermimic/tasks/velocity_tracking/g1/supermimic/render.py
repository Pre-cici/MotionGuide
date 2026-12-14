"""Render a velocity-conditioned rollout with command/actual velocity overlays."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

from unisupermimic.rl.algos.supermimic import networks
from unisupermimic.rl.algos.supermimic.geometry import mat_to_quat, unflatten_state
from unisupermimic.rl.algos.supermimic.networks import WorldModel
from unisupermimic.rl.contracts.supermimic import VELOCITY_STATE_KEY, VELOCITY_TRANSITION_KEY, State
from unisupermimic.tasks.motion_tracking.g1.supermimic.render import (
    flattened_qpos,
    load_comparison_model,
)
from unisupermimic.tasks.velocity_tracking.g1.supermimic.evaluate import (
    build_policy,
    load_run_config,
)
from unisupermimic.tasks.velocity_tracking.g1.supermimic.mdp import heading_velocity

DEFAULT_COMMANDS = ((0.0, 0.0, 0.0), (0.7, 0.0, 0.0), (0.5, 0.0, 0.6), (0.0, 0.3, 0.0))


def _state(info: dict[str, torch.Tensor], suffix: str = "s") -> State:
    return cast(State, unflatten_state(info[suffix]))


def _qpos(state: State) -> torch.Tensor:
    position, rotation, _, _, q, _ = state
    return torch.cat((position, mat_to_quat(rotation), q), -1)


def _text_frame(image: np.ndarray, lines: list[str]) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont

    frame = Image.fromarray(image)
    draw = ImageDraw.Draw(frame)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 20)
    except OSError:
        font = ImageFont.load_default()
    for index, text in enumerate(lines):
        xy = (18, 14 + index * 28)
        bounds = draw.textbbox(xy, text, font=font)
        draw.rectangle(
            (bounds[0] - 5, bounds[1] - 3, bounds[2] + 5, bounds[3] + 3),
            fill=(255, 255, 255),
        )
        draw.text(xy, text, fill=(20, 20, 20), font=font)
    return np.asarray(frame)


@torch.inference_mode()
def render(
    run_dir: Path,
    checkpoint: str,
    commands: list[tuple[float, float, float]],
    seconds: float,
    output: Path,
    seed: int,
    width: int,
    height: int,
    fps: int,
    wm_ghost: bool = False,
) -> int:
    import imageio.v2 as imageio
    import mujoco
    from omegaconf import DictConfig
    from unilab.base.config_adapter import EnvConfigAdapter, create_env

    mujoco = cast(Any, mujoco)

    cfg = load_run_config(run_dir)
    if not isinstance(cfg, DictConfig):
        raise TypeError("run_config must resolve to a mapping")
    if output.suffix.lower() != ".mp4":
        raise ValueError("output must be an .mp4 path")
    if seconds <= 0 or width <= 0 or height <= 0 or 50 % fps:
        raise ValueError("invalid seconds/width/height/fps; fps must divide 50")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = create_env(
        cfg,
        num_envs=1,
        env_cfg_override=EnvConfigAdapter(
            cfg, root_dir=Path.cwd(), algo_name="velocity"
        ).build_task_env_cfg_override(),
        sim_backend=str(cfg.training.sim_backend),
    )
    model = (
        load_comparison_model(Path("src/unisupermimic/assets/robots/g1/scene_supermimic.xml"))
        if wm_ghost
        else mujoco.MjModel.from_xml_path("src/unisupermimic/assets/robots/g1/scene_supermimic.xml")
    )
    model.vis.headlight.ambient[:] = 0.45
    model.vis.headlight.diffuse[:] = 0.55
    model.vis.global_.offwidth = max(width, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(height, model.vis.global_.offheight)
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.distance = 3.2
    camera.azimuth = 135
    camera.elevation = -12
    renderer = mujoco.Renderer(model, height=height, width=width)
    mdp = env.velocity_command.velocity_mdp
    stride = 50 // fps
    written = 0
    try:
        checkpoint_data = torch.load(run_dir / checkpoint, map_location=device, weights_only=True)
        policy = build_policy(checkpoint_data, env, device)
        wm: WorldModel | None = None
        if wm_ghost:
            source_args = checkpoint_data["args"]
            wm = WorldModel(
                hidden=tuple(source_args["wm_hidden"]),
                num_joints=mdp.base.num_joints,
                context_dim=mdp.base.context_dim,
                structured=bool(source_args.get("wm_structured", False)),
            ).to(device)
            wm.load_state_dict(checkpoint_data["wm"])
            wm.eval()
            networks.AMP_DTYPE = (
                torch.bfloat16 if checkpoint_data.get("args", {}).get("amp") == "bf16" else None
            )
        output.parent.mkdir(parents=True, exist_ok=True)
        with imageio.get_writer(
            output,
            fps=fps,
            codec="libx264",
            quality=8,
            macro_block_size=None,
            ffmpeg_params=["-pix_fmt", "yuv420p"],
        ) as writer:
            writer = cast(Any, writer)
            for command_index, command in enumerate(commands):
                fixed = torch.tensor([command], dtype=torch.float32, device=env.device)
                env.velocity_command.fixed_command = fixed
                _, info = env.reset(seed=seed + command_index)
                current = info[VELOCITY_STATE_KEY]
                history: torch.Tensor | None = None
                wm_state: State | None = (
                    cast(State, tuple(value.to(device) for value in _state(current)))
                    if wm is not None
                    else None
                )
                for step in range(int(seconds * 50)):
                    obs: torch.Tensor = mdp.obs(
                        cast(State, tuple(value.to(device) for value in _state(current))),
                        current["a_prev"].to(device),
                        current["xi"].to(device),
                        current["heading"].to(device) if mdp.heading_weight else None,
                    )
                    history = (
                        obs.unsqueeze(1).repeat(1, policy.hist, 1)
                        if history is None
                        else torch.cat((history[:, 1:], obs.unsqueeze(1)), 1)
                    )
                    action = policy.forward_velocity(history, current["cmd"].to(device))
                    if wm is not None and wm_state is not None:
                        wm_state = wm.step(
                            wm_state, action, mdp.base.normalize_context(current["xi"].to(device))
                        )
                    state = env.step(action.to(env.device))
                    transition = state.info[VELOCITY_TRANSITION_KEY]
                    final = cast(
                        State,
                        tuple(value.to(env.device) for value in _state(transition, "s1")),
                    )
                    actual = heading_velocity(final)[0]
                    if step % stride == 0:
                        qpos = flattened_qpos(transition["s1"])[0].cpu().numpy()
                        if wm is not None and wm_state is not None:
                            data.qpos[: qpos.size] = qpos
                            data.qpos[qpos.size :] = _qpos(wm_state)[0].cpu().numpy()
                        else:
                            data.qpos[:] = qpos
                        mujoco.mj_kinematics(model, data)
                        camera.lookat[:] = [qpos[0], qpos[1], 0.75]
                        renderer.update_scene(data, camera=camera)
                        lines = [
                            f"target  vx={command[0]:.2f} vy={command[1]:.2f} wz={command[2]:.2f}",
                            f"actual  vx={float(actual[0]):.2f} vy={float(actual[1]):.2f} wz={float(actual[2]):.2f}",
                            f"segment {command_index + 1}/{len(commands)}  t={step / 50:.2f}s",
                        ]
                        if wm is not None and wm_state is not None:
                            wm_actual = heading_velocity(wm_state)[0]
                            lines.insert(
                                2,
                                "wm_pred vx={:.2f} vy={:.2f} wz={:.2f}".format(
                                    float(wm_actual[0]),
                                    float(wm_actual[1]),
                                    float(wm_actual[2]),
                                ),
                            )
                            lines.append("solid: real MuJoCo   blue: WM prediction")
                        writer.append_data(_text_frame(renderer.render(), lines))
                        written += 1
                    current = state.info[VELOCITY_STATE_KEY]
                    if bool(transition["done"][0]):
                        break
    finally:
        renderer.close()
        env.close()
        env.backend.close()
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--checkpoint", default="last.pt")
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--commands",
        default=None,
        help='semicolon-separated triples, e.g. "0,0,0;0.5,0,0;1.0,0,0"',
    )
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument(
        "--wm-ghost", action="store_true", help="overlay the WM predicted robot in blue"
    )
    parser.add_argument("--output", type=Path, default=Path("velocity.mp4"))
    args = parser.parse_args()
    commands: list[tuple[float, float, float]] = list(DEFAULT_COMMANDS)
    if args.commands:
        parsed = [
            tuple(float(value) for value in item.split(",")) for item in args.commands.split(";")
        ]
        if any(len(command) != 3 for command in parsed):
            raise ValueError("--commands must contain 3 values per semicolon-separated case")
        commands = [(command[0], command[1], command[2]) for command in parsed]
    frames = render(
        Path(args.run_dir),
        args.checkpoint,
        commands,
        args.seconds,
        args.output,
        args.seed,
        args.width,
        args.height,
        args.fps,
        wm_ghost=args.wm_ghost,
    )
    print(f"wrote {frames} frames to {args.output}")


if __name__ == "__main__":
    main()
