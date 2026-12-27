"""Export continuous G1 policy comparisons as real-time MuJoCo MP4s."""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from unilab.base.config_adapter import create_env
from unilab.training import ensure_registries

from tools.experiments.method_names import display_name
from tools.experiments.viewer import append_history, load_takeover, predict_velocity_future
from unisupermimic.rl.algos.supermimic import networks
from unisupermimic.rl.algos.supermimic.geometry import unflatten_state
from unisupermimic.rl.contracts.supermimic import (
    MOTION_STATE_KEY,
    MOTION_TRANSITION_KEY,
    VELOCITY_STATE_KEY,
    VELOCITY_TRANSITION_KEY,
)
from unisupermimic.scripts.train_velocity_command import env_override, motion_config
from unisupermimic.tasks.motion_tracking.g1.supermimic.evaluate import policy_from_checkpoint
from unisupermimic.tasks.motion_tracking.g1.supermimic.motion import (
    CONTROL_DT,
    predicted_teacher_action,
)
from unisupermimic.tasks.motion_tracking.g1.supermimic.render import flattened_qpos
from unisupermimic.tasks.velocity_tracking.g1.supermimic.evaluate import (
    build_policy,
    load_run_config,
)
from unisupermimic.tasks.velocity_tracking.g1.supermimic.mdp import heading_velocity

DEFAULT_RUNS = {
    "Distillation": "distillation_seed0",
    "RL": "rl_seed0",
    "Joint RL": "joint_rl_seed0",
    "RL + AMP": "rl_amp_seed0",
    "RL + Teacher 0.1": "rl_teacher_seed0",
    "Frozen Motion": "frozen_motion_seed0",
    "Frozen Motion + AMP": "frozen_motion_amp_seed0",
    "Frozen Motion + Teacher 0.1": "frozen_motion_teacher_seed0",
    "Frozen Motion + Teacher 0.3": "frozen_motion_teacher_w03_seed0",
}
TAKEOVER = ("Frozen Motion", "Frozen Motion + Teacher 0.3")
PRETRAINED = "Original Motion (pretrained)"
SECTIONS = ("velocity", "motion", "takeover")
TRAINING_GROUPS = (
    (
        "Method comparison / Training recipes",
        (PRETRAINED, "Distillation", "RL", "Joint RL", "Frozen Motion"),
    ),
    (
        "Method comparison / Frozen AMP vs Teacher",
        ("Frozen Motion + AMP", "Frozen Motion + Teacher 0.1"),
    ),
    (
        "Training ablation / Frozen: AMP, Teacher and teacher weight",
        (
            "Frozen Motion",
            "Frozen Motion + AMP",
            "Frozen Motion + Teacher 0.1",
            "Frozen Motion + Teacher 0.3",
        ),
    ),
    ("Training ablation / RL: AMP or Teacher", ("RL", "RL + AMP", "RL + Teacher 0.1")),
)
FPS = 25
HZ = round(1 / CONTROL_DT)
STRIDE = HZ // FPS
WIDTH, HEIGHT, BANNER = 448, 288, 70
VELOCITY_PANEL_SIZE = (1280, 685)
PANEL_HEADER = 54
INK = "#182027"
MUTED = "#52616b"
RULE = "#d7dddf"
PAPER = "#f7f8f7"
IDEAL_COLOR = "#67747d"
ACTUAL_COLOR = "#007c83"
CPU = torch.device("cpu")
ZERO = (0.0, 0.0, 0.0)
WALK = (0.7, 0.0, 0.0)
RUN = (1.8, 0.0, 0.0)
Command = tuple[float, float, float]
Phase = tuple[str, int, Command]
VELOCITY_CASES = (
    (
        "Walk / run / stop",
        (
            ("Stand", 2, ZERO),
            ("Walk", 3, WALK),
            ("Run", 3, RUN),
            ("Walk", 3, WALK),
            ("Stop", 5, ZERO),
        ),
    ),
    (
        "Side steps and turning",
        (
            ("Stand", 2, ZERO),
            ("Step left", 3, (0.0, 0.35, 0.0)),
            ("Step right", 3, (0.0, -0.35, 0.0)),
            ("Forward + turn", 4, (0.5, 0.0, 0.6)),
            ("Run + turn", 4, (1.8, 0.0, 0.55)),
            ("Stop", 3, ZERO),
        ),
    ),
)
FORK_STEP = 3 * HZ
TAKEOVER_STEPS = 3 * HZ


@dataclass
class Sample:
    step: int
    pose: np.ndarray
    actual: np.ndarray
    phase: str
    command: Command | None = None
    end: str = ""
    action_delta: float | None = None
    joint_mae_deg: float | None = None
    root_error_cm: float | None = None
    reward: float | None = None


@dataclass
class Track:
    label: str
    samples: list[Sample] = field(default_factory=list)
    offset: int = 0


@dataclass
class Scene:
    title: str
    steps: int
    columns: int
    tracks: list[Track]
    group: str = ""
    camera_tracks: list[Track] | None = None


@dataclass
class PlanarPath:
    ideal: np.ndarray
    actual: np.ndarray
    error: np.ndarray
    distance: np.ndarray


def planar_path(samples: list[Sample]) -> PlanarPath:
    """Integrate each heading-relative command as a constant planar twist."""
    pose = np.stack([row.pose for row in samples]).astype(np.float64)
    w, x, y, z = pose[:, 3:7].T
    actual_yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    actual = np.column_stack((pose[:, :2], actual_yaw))
    commands = np.asarray([row.command for row in samples[1:]], dtype=np.float64).reshape(-1, 3)
    vx, vy, yaw_rate = commands.T
    turn = yaw_rate * CONTROL_DT
    yaw = actual_yaw[0] + np.r_[0.0, np.cumsum(turn)]
    middle = yaw[:-1] + turn / 2
    dt = CONTROL_DT * np.sinc(turn / (2 * np.pi))
    dx = dt * (vx * np.cos(middle) - vy * np.sin(middle))
    dy = dt * (vx * np.sin(middle) + vy * np.cos(middle))
    ideal = np.column_stack(
        (pose[0, 0] + np.r_[0.0, np.cumsum(dx)], pose[0, 1] + np.r_[0.0, np.cumsum(dy)], yaw)
    )
    error = actual - ideal
    error[:, 2] = (error[:, 2] + np.pi) % (2 * np.pi) - np.pi
    return PlanarPath(ideal, actual, error, np.linalg.norm(error[:, :2], axis=1))


def training_chapters(scenes: list[Scene]) -> list[Scene]:
    """Reuse the same simulated trial when a checkpoint anchors multiple chapters."""
    chapters = []
    for group, labels in TRAINING_GROUPS:
        for scene in scenes:
            tracks = {track.label: track for track in scene.tracks}
            selected = [tracks[label] for label in labels if label in tracks]
            chapters.append(
                Scene(scene.title, scene.steps, len(selected), selected, group, scene.tracks)
            )
    return chapters


def sample(step, state, phase, command=None, **metrics) -> Sample:
    return Sample(
        step,
        flattened_qpos(state)[0].cpu().numpy(),
        heading_velocity(unflatten_state(state))[0].cpu().numpy(),
        phase,
        command,
        **metrics,
    )


def ending(transition, failure: str) -> str:
    if bool(transition["term"][0]):
        return failure
    return "Ended early" if bool(transition["done"][0]) else ""


@contextmanager
def environment(cfg, task: str) -> Iterator:
    command = cfg.env.commands.motion
    command.eval_mode = True
    command.reset_noise = False
    for name in ("timeout", "clip_end"):
        cfg.env.terminations.pop(name, None)
    env = create_env(
        cfg, num_envs=1, sim_backend="mujoco", task_name=task, env_cfg_override=env_override(cfg)
    )
    try:
        yield env
    finally:
        try:
            env.close()
        finally:
            env.backend.close()


def reset_at(env, frame: torch.Tensor, key: str):
    env.reset(seed=0)
    return env.reset_to_frames(frame)[1][key]


def verify_state(current, expected):
    for name in ("s", "f", "xi", "a_prev", "ep_step"):
        torch.testing.assert_close(current[name], expected[name], atol=0, rtol=0, msg=name)


def velocity_rollout(
    env,
    policy,
    label,
    phases: tuple[Phase, ...],
    initial,
    *,
    fork=None,
    lead_in=None,
    takeover=None,
    takeover_start=FORK_STEP,
):
    term = env.velocity_command
    mdp = term.velocity_mdp
    term.fixed_command = torch.tensor([phases[0][2]])
    current = reset_at(env, torch.tensor([0]), VELOCITY_STATE_KEY)
    verify_state(current, initial)
    track = Track(label)
    track.samples.append(sample(0, current["s"], phases[0][0], phases[0][2]))
    history = None
    for name, seconds, command in phases:
        term.fixed_command = torch.tensor([command])
        for _ in range(seconds * HZ):
            step = len(track.samples) - 1
            state = unflatten_state(current["s"])
            heading = current["heading"] if mdp.heading_weight else None
            obs = mdp.obs(state, current["a_prev"], current["xi"], heading)
            history = append_history(history, obs, policy.hist)
            if fork is not None and step == FORK_STEP:
                if not fork:
                    fork.update({key: value.clone() for key, value in current.items()})
                    fork["history"] = history.clone()
                verify_state(current, fork)
                torch.testing.assert_close(history, fork["history"], atol=0, rtol=0)
            if takeover is not None and step >= takeover_start:
                teacher, wm, horizon = takeover
                future = predict_velocity_future(
                    policy,
                    wm,
                    mdp,
                    state,
                    current["xi"],
                    history,
                    term.fixed_command,
                    horizon,
                    heading,
                )
                action = predicted_teacher_action(teacher, history, state, future)
            else:
                actor = lead_in if lead_in is not None and step < FORK_STEP else policy
                action = actor.forward_velocity(history, term.fixed_command)
            delta = float((action - current["a_prev"]).square().mean().sqrt())
            result = env.step(action)
            transition = result.info[VELOCITY_TRANSITION_KEY]
            end = ending(transition, "Fall")
            track.samples.append(
                sample(step + 1, transition["s1"], name, command, end=end, action_delta=delta)
            )
            if end:
                return track
            current = result.info[VELOCITY_STATE_KEY]
    return track


def velocity_scenes(
    cfg,
    model,
    paths,
    source,
    sections,
    grouped: bool,
    takeover_labels=(),
    velocity_case=None,
    columns: int | None = None,
) -> dict[str, list[Scene]]:
    columns = columns or {4: 2, 8: 4}.get(len(paths), 3)
    velocity_cases = [
        (name, phases)
        for name, phases in VELOCITY_CASES
        if not velocity_case or name == velocity_case
    ]
    same_command = [
        Scene(name, sum(s * HZ for _, s, _ in phases), columns, [])
        for name, phases in velocity_cases
    ]
    direct, predicted = [], []
    requested = paths if "velocity" in sections else {label: paths[label] for label in TAKEOVER}
    with TemporaryDirectory(prefix="g1-render-") as cache:
        stand_path = Path(cache) / "stand.csv"
        stand = model.key("stand").qpos
        src_fps = float(cfg.env.commands.motion.src_fps)
        stand_seconds = max(sum(s for _, s, _ in phases) for _, phases in VELOCITY_CASES) + 2
        np.savetxt(
            stand_path,
            np.tile(
                np.r_[stand[:3], stand[4:7], stand[3], stand[7:]],
                (round(stand_seconds * src_fps), 1),
            ),
            delimiter=",",
        )
        cfg.env.commands.motion.motion_files = [str(stand_path)]
        with environment(cfg, "G1SuperMimicVelocity") as env:
            env.velocity_command.fixed_command = torch.tensor([ZERO])
            initial = reset_at(env, torch.tensor([0]), VELOCITY_STATE_KEY)
            fork = {}
            takeover = None
            if "takeover" in sections or takeover_labels:
                checkpoint = torch.load(source, map_location=CPU, weights_only=True)
                takeover = load_takeover(checkpoint, env.velocity_command.velocity_mdp)
                del checkpoint
            if "takeover" in sections:
                proposer = build_policy(
                    torch.load(paths[TAKEOVER[0]], map_location=CPU, weights_only=True), env, CPU
                )
            for label, path in requested.items():
                checkpoint = torch.load(path, map_location=CPU, weights_only=True)
                policy = build_policy(checkpoint, env, CPU)
                del checkpoint
                networks.AMP_DTYPE = None
                deployed = takeover if label in takeover_labels else None
                if "velocity" in sections:
                    for scene, (_, phases) in zip(same_command, velocity_cases):
                        scene.tracks.append(
                            velocity_rollout(
                                env,
                                policy,
                                label,
                                phases,
                                initial,
                                takeover=deployed,
                                takeover_start=0,
                            )
                        )
                if "takeover" in sections and label in TAKEOVER:
                    # Use ordinary Frozen for the lead-in in all four arms. Switch
                    # proposer only at the fork, carrying forward the same history.
                    phases = (
                        ("Frozen prefix", FORK_STEP // HZ, RUN),
                        ("After fork", TAKEOVER_STEPS // HZ, RUN),
                    )
                    for arms, mode in ((direct, "Direct Velocity"), (predicted, "Motion takeover")):
                        track = velocity_rollout(
                            env,
                            policy,
                            f"{label} | {mode}",
                            phases,
                            initial,
                            fork=fork,
                            lead_in=proposer,
                            takeover=takeover if arms is predicted else None,
                        )
                        if len(track.samples) <= FORK_STEP or track.samples[FORK_STEP].end:
                            raise RuntimeError(
                                "Ordinary Frozen terminated before the takeover fork"
                            )
                        track.offset = FORK_STEP
                        arms.append(track)
                print(f"Velocity rollouts: {label}", flush=True)
    return {
        "velocity": training_chapters(same_command)
        if grouped and "velocity" in sections
        else same_command,
        "takeover": [
            Scene(
                "Same-state fork | Command: 1.8 m/s forward",
                TAKEOVER_STEPS,
                2,
                [track for pair in zip(direct, predicted) for track in pair],
                "Inference ablation / Direct Velocity vs Motion takeover",
            )
        ],
    }


def motion_scene(cfg, paths, source, clip, seconds) -> Scene:
    cfg = motion_config(cfg)
    cfg.env.commands.motion.motion_files = [str(clip)]
    with environment(cfg, "G1SuperMimic") as env:
        mdp = env.motion_mdp
        steps = min(seconds * HZ, int(mdp.motion.clip_len[0]) - 1)
        if steps < STRIDE:
            raise ValueError(f"Reference is too short: {clip}")
        start = mdp.motion.clip_start + (mdp.motion.clip_len - 1 - steps) // 2
        initial = reset_at(env, start, MOTION_STATE_KEY)
        scene = Scene(
            f"Motion tracking | Reference: {clip.stem} / frame {int(start[0])}", steps, 5, []
        )
        for label, path in {PRETRAINED: source, **paths}.items():
            checkpoint = torch.load(path, map_location=CPU, weights_only=True)
            policy = policy_from_checkpoint(mdp, checkpoint, CPU)
            horizon = int(checkpoint["args"]["goal_frames"])
            del checkpoint
            networks.AMP_DTYPE = None
            current = reset_at(env, start, MOTION_STATE_KEY)
            verify_state(current, initial)
            history = None
            track = Track(label, [sample(0, current["s"], clip.stem)])
            scene.tracks.append(track)
            for step in range(1, steps + 1):
                frame = current["f"]
                obs = mdp.obs(
                    unflatten_state(current["s"]), current["a_prev"], current["xi"], frame
                )
                history = append_history(history, obs, policy.hist)
                result = env.step(policy(history, mdp.goal(frame, horizon)))
                transition = result.info[MOTION_TRANSITION_KEY]
                actual = unflatten_state(transition["s1"])
                ref = mdp.motion.ref_state(frame + 1)
                end = ending(transition, "Tracking terminated")
                track.samples.append(
                    sample(
                        step,
                        transition["s1"],
                        clip.stem,
                        end=end,
                        joint_mae_deg=float((actual[4] - ref[4]).abs().mean().rad2deg()),
                        root_error_cm=float((actual[0] - ref[0]).norm() * 100),
                        reward=float(transition["r"][0]),
                    )
                )
                if end:
                    break
                current = result.info[MOTION_STATE_KEY]
            print(f"Motion rollout: {label}", flush=True)
    return scene


def write_trace(path: Path, scenes: list[Scene], positions=None):
    fields = (
        "comparison_group",
        "scene",
        "method",
        "step",
        "scene_time_s",
        "phase",
        "display_window",
        "end",
        "command_vx",
        "command_vy",
        "command_yaw",
        "actual_vx",
        "actual_vy",
        "actual_yaw",
        "action_delta_rmse",
        "joint_mae_deg",
        "root_error_cm",
        "reward",
    )
    if positions is not None:
        fields += (
            "ideal_x_m",
            "ideal_y_m",
            "ideal_yaw_rad",
            "actual_x_m",
            "actual_y_m",
            "actual_yaw_rad",
            "error_x_m",
            "error_y_m",
            "error_yaw_rad",
            "position_error_m",
        )
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for scene in scenes:
            for track in scene.tracks:
                trajectory = positions.get(id(track)) if positions is not None else None
                for index, row in enumerate(track.samples):
                    position = ()
                    if trajectory is not None:
                        position = (
                            *trajectory.ideal[index],
                            *trajectory.actual[index],
                            *trajectory.error[index],
                            trajectory.distance[index],
                        )
                    elif positions is not None:
                        position = (None,) * 10
                    writer.writerow(
                        (
                            scene.group,
                            scene.title,
                            track.label,
                            row.step,
                            round((row.step - track.offset) / HZ, 2),
                            row.phase,
                            track.offset < row.step <= track.offset + scene.steps,
                            row.end,
                            *(row.command or (None, None, None)),
                            *row.actual,
                            row.action_delta,
                            row.joint_mae_deg,
                            row.root_error_cm,
                            row.reward,
                            *position,
                        )
                    )


def fixed_camera(scene: Scene, aspect: float, fovy: float):
    """Use the same world-space camera for every arm of a scene."""
    positions = np.asarray(
        [
            sample.pose[:2]
            for track in scene.camera_tracks or scene.tracks
            for sample in track.samples[track.offset :]
        ]
    )
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation = 90, -12
    camera.lookat[:] = (0, 0, 0.60)
    camera.distance = 3.25
    if len(positions):
        lower, upper = positions.min(axis=0), positions.max(axis=0)
        camera.lookat[:2] = (lower + upper) / 2
        x, depth = np.abs(positions - camera.lookat[:2]).T
        half_width_per_meter = aspect * np.tan(np.deg2rad(fovy / 2))
        # Keep the robot and its stride inside the frame at both ends of the path.
        distance = depth + (x + 0.65) / half_width_per_meter
        camera.distance = max(3.25 + float(depth.max()), float(distance.max()) + 0.25)
    return camera


def comparison_camera(scene: Scene, aspect: float):
    """Frame all paths together with a fixed orthographic side view."""
    elevation = -12
    xy = np.stack([row.pose[:2] for track in scene.tracks for row in track.samples])
    low, high = xy.min(axis=0), xy.max(axis=0)
    span_x, span_y = high - low
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation = 90, elevation
    camera.lookat[:2] = (low + high) / 2
    camera.lookat[2] = 0.78
    camera.distance = 8.0 + float(span_y) / 2
    frame_height = max(
        2.7 + float(span_y) * abs(np.sin(np.deg2rad(elevation))),
        (float(span_x) + 1.4) / aspect,
    )
    return camera, frame_height


def display_font(size: int, bold: bool = False):
    name = "Arial Bold.ttf" if bold else "Arial.ttf"
    for path in (Path("/System/Library/Fonts/Supplemental") / name, Path(name)):
        try:
            return ImageFont.truetype(str(path), size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def command_caption(command: Command) -> str:
    vx, vy, yaw = command
    parts = []
    if vx:
        parts.append(f"{abs(vx):g} m/s {'forward' if vx > 0 else 'backward'}")
    if vy:
        parts.append(f"{abs(vy):g} m/s {'left' if vy > 0 else 'right'}")
    if yaw:
        parts.append(f"{abs(yaw):g} rad/s {'left turn' if yaw > 0 else 'right turn'}")
    return "   ·   ".join(parts) or "Zero velocity"


def panel_text(draw, x, y, track, row, fonts, size, position_error=None):
    width, height, header = size
    title, detail = fonts
    detail_y = y + header // 2 + 2
    draw.rectangle((x, y, x + width - 1, y + header - 1), fill=PAPER)
    draw.line((x, y + header - 1, x + width - 1, y + header - 1), fill=RULE)
    labels = track.label.split(" | ", maxsplit=1)
    draw.text((x + 16, y + header // 10), display_name(labels[0]), font=title, fill=INK)
    if position_error is not None:
        draw.text(
            (x + width - 16, detail_y),
            f"XY error  {position_error:.2f} m",
            font=detail,
            fill=ACTUAL_COLOR,
            anchor="rt",
        )
    actual = " / ".join(f"{v:+.2f}" for v in row.actual)
    if len(labels) == 2:
        text = f"{labels[1]}   |   actual {actual}"
    elif row.command is not None:
        if position_error is not None:
            text = f"Measured   {row.actual[0]:+.2f}, {row.actual[1]:+.2f} m/s   ·   {row.actual[2]:+.2f} rad/s"
        else:
            target = " / ".join(f"{v:+.2f}" for v in row.command)
            text = f"Command {target}   ·   Measured {actual}"
    elif row.joint_mae_deg is not None:
        text = f"Joint MAE {row.joint_mae_deg:.1f} deg   |   Root error {row.root_error_cm:.1f} cm"
    else:
        text = f"actual {actual}"
    draw.text((x + 16, detail_y), text, font=detail, fill=MUTED)
    if row.end:
        bottom = y + height
        footer = header // 2 + 2
        draw.rectangle((x, bottom - footer, x + width - 1, bottom - 1), fill="#69322a")
        draw.text(
            (x + 10, bottom - footer + 4),
            f"{row.end} at {row.step / HZ:.2f}s",
            font=detail,
            fill="white",
        )


def path_map_bounds(scenes_tracks, positions):
    points = [
        path[:, :2]
        for track in scenes_tracks
        if (trajectory := positions.get(id(track))) is not None
        for path in (trajectory.ideal[track.offset :], trajectory.actual[track.offset :])
    ]
    if not points:
        return None
    xy = np.concatenate(points)
    return xy.min(axis=0), xy.max(axis=0)


def draw_path_map(draw, trajectory, start, index, bounds, x, y, size):
    width, height, header = size
    map_width, map_height = max(136, width // 5), max(84, min(130, height // 4))
    left, top = x + width - map_width - 15, y + header + 14
    draw.rectangle((left, top, left + map_width, top + map_height), fill=PAPER, outline=RULE)
    draw_paths(draw, trajectory, start, index, bounds, (left, top, map_width, map_height))


def draw_paths(draw, trajectory, start, index, bounds, area):
    left, top, map_width, map_height = area
    # Keep the same world scale and orientation in all four panels.
    center = np.array((left + map_width / 2, top + map_height / 2))
    lower, upper = bounds
    span = np.maximum(upper - lower, 0.25)
    scale = min((map_width - 20) / span[0], (map_height - 20) / span[1])
    origin = (upper + lower) / 2
    paths = (
        (trajectory.ideal, IDEAL_COLOR, draw.rectangle),
        (trajectory.actual, ACTUAL_COLOR, draw.ellipse),
    )
    endpoints = [
        tuple((path[index, :2] - origin) * (scale, -scale) + center) for path, _, _ in paths
    ]
    draw.line(endpoints, fill="#a0a9ad", width=1)
    for path, color, marker in paths:
        pixels = (path[start : index + 1 : STRIDE, :2] - origin) * (scale, -scale) + center
        end_x, end_y = (path[index, :2] - origin) * (scale, -scale) + center
        if len(pixels) > 1:
            draw.line(
                [tuple(point) for point in pixels] + [(end_x, end_y)],
                fill=color,
                width=2 if color == IDEAL_COLOR else 3,
            )
        marker((end_x - 3, end_y - 3, end_x + 3, end_y + 3), fill=color)


def draw_tracking_readout(draw, trajectory, track, index, bounds, right, top, width, font):
    vx, vy, yaw = track.samples[index].actual
    speed = f"{vx:+.2f}, {vy:+.2f} m/s   ·   {yaw:+.2f} rad/s"
    # Reserve room for each sign and two integer digits without measuring live text.
    box_width = max(
        width // 4, round(draw.textlength("+88.88, +88.88 m/s   ·   +88.88 rad/s", font=font)) + 32
    )
    left = right - box_width
    text_height = 2 * font.size + 28
    plot_height = max(78, min(110, width // 11))
    draw.rounded_rectangle(
        (left, top, right, top + text_height + plot_height),
        radius=12,
        fill=(255, 255, 255, 48),
        outline=(82, 97, 107, 85),
        width=1,
    )
    draw.text(
        (left + 16, top + 11),
        f"XY error  {trajectory.distance[index]:.2f} m",
        font=font,
        fill=INK,
        anchor="lt",
    )
    draw.text((left + 16, top + 19 + font.size), speed, font=font, fill=MUTED, anchor="lt")
    draw.line((left + 16, top + text_height, right - 16, top + text_height), fill=(82, 97, 107, 55))
    draw_paths(
        draw,
        trajectory,
        track.offset,
        index,
        bounds,
        (left + 8, top + text_height, box_width - 16, plot_height),
    )


def write_video(
    path: Path,
    model,
    renderer,
    scenes: list[Scene],
    size,
    positions=None,
    *,
    clean_captions: bool = False,
) -> None:
    width, height, header = size
    cols = max(scene.columns for scene in scenes)
    rows = max((len(scene.tracks) + scene.columns - 1) // scene.columns for scene in scenes)
    frame_height = rows * height + BANNER
    frame_height += frame_height % 2  # yuv420p needs an even height.
    data = mujoco.MjData(model)
    fonts = (
        ImageFont.load_default(size=round(header * 0.35)),
        ImageFont.load_default(size=round(header * 0.28)),
    )
    banner_font = ImageFont.load_default(size=min(28, round(header * 0.35)))
    legend_font = ImageFont.load_default(size=min(24, round(header * 0.30)))
    if clean_captions:
        caption_font = display_font(round(header * 0.43), bold=True)
        phase_font = display_font(40, bold=True)
        command_font = display_font(29)
        readout_font = display_font(min(26, round(header * 0.32)))
        inset = 18
        clip_mask = Image.new("L", (width - 2 * inset, height - header))
        ImageDraw.Draw(clip_mask).rounded_rectangle(
            (0, 0, clip_mask.width - 1, clip_mask.height - 1),
            radius=16,
            fill=255,
        )
    with imageio.get_writer(
        path,
        fps=FPS,
        codec="libx264",
        quality=9 if width > WIDTH else 8,
        macro_block_size=None,
        pixelformat="yuv420p",
        ffmpeg_params=["-movflags", "+faststart"],
    ) as writer:
        for scene in scenes:
            aspect = renderer.width / renderer.height
            phase_commands = {}
            if clean_captions:
                captions = {track.label: display_name(track.label) for track in scene.tracks}
                if set(captions) == {"RL", "RL + Motion Guidance", "Ours"}:
                    captions["Ours"] = "RL + Motion Guidance + Heading"
                camera, frame_height_m = comparison_camera(scene, aspect)
                phases = next(phases for name, phases in VELOCITY_CASES if name == scene.title)
                phase_end = 0
                for phase, duration, command in phases:
                    phase_end += duration * HZ
                    phase_commands[phase_end] = phase, command
            else:
                camera = fixed_camera(scene, aspect, model.vis.global_.fovy)
            margin = (cols - scene.columns) * width // 2
            bounds = (
                path_map_bounds(scene.camera_tracks or scene.tracks, positions)
                if positions is not None
                else None
            )
            for step in range(STRIDE, scene.steps + 1, STRIDE):
                frame = Image.new("RGB", (cols * width, frame_height), PAPER)
                draw = ImageDraw.Draw(frame, "RGBA")
                live = next(
                    (
                        t.samples[t.offset + step]
                        for t in scene.tracks
                        if len(t.samples) > t.offset + step
                    ),
                    None,
                )
                heading = scene.title
                shared_command = bounds is not None and path.stem in {"velocity", "takeover"}
                if shared_command and live is not None:
                    vx, vy, yaw = live.command
                    heading = (
                        f"{live.phase}     Command  {vx:+.2f}, {vy:+.2f} m/s   ·   {yaw:+.2f} rad/s"
                    )
                if clean_captions:
                    phase, command = next(
                        entry for end, entry in phase_commands.items() if step <= end
                    )
                    caption = command_caption(command)
                    draw.text((inset, BANNER // 2), phase, font=phase_font, fill=INK, anchor="lm")
                    draw.text(
                        (inset + round(draw.textlength(phase, font=phase_font)) + 30, BANNER // 2),
                        caption,
                        font=command_font,
                        fill=MUTED,
                        anchor="lm",
                    )
                else:
                    if scene.group:
                        draw.text((16, 8), scene.group, font=legend_font, fill=MUTED)
                    draw.text((16, 34 if scene.group else 22), heading, font=banner_font, fill=INK)
                if bounds is not None and cols * width >= 800:
                    time = f"{(step - STRIDE) / HZ:.1f} s"
                    right = cols * width - 16
                    legend = (
                        ("Actual path", ACTUAL_COLOR, draw.ellipse),
                        ("Ideal path", IDEAL_COLOR, draw.rectangle),
                    )
                    if not clean_captions:
                        legend = ((time, MUTED, None), *legend)
                    for text, color, marker in legend:
                        draw.text((right, 24), text, font=legend_font, fill=color, anchor="rt")
                        right -= round(draw.textlength(text, font=legend_font))
                        if marker is not None:
                            marker((right - 20, 29, right - 10, 39), fill=color)
                            right -= 20
                        right -= 26
                if not clean_captions:
                    draw.line((0, BANNER - 1, cols * width, BANNER - 1), fill=RULE)
                for index, track in enumerate(scene.tracks):
                    x = margin + index % scene.columns * width
                    y = index // scene.columns * height + BANNER
                    sample_index = min(track.offset + step, len(track.samples) - 1)
                    row = track.samples[sample_index]
                    data.qpos[:] = row.pose
                    mujoco.mj_kinematics(model, data)
                    renderer.update_scene(data, camera=camera)
                    if clean_captions:
                        # Free-camera orthographic projection is unavailable in some MuJoCo builds.
                        for eye in renderer.scene.camera:
                            eye.orthographic = 1
                            eye.frustum_top = frame_height_m / 2
                            eye.frustum_bottom = -eye.frustum_top
                    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = True
                    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = False
                    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_HAZE] = False
                    image = Image.fromarray(renderer.render())
                    if clean_captions:
                        frame.paste(image, (x + inset, y), clip_mask)
                        draw_tracking_readout(
                            draw,
                            positions[id(track)],
                            track,
                            sample_index,
                            bounds,
                            x + width - inset - 16,
                            y + 16,
                            width,
                            readout_font,
                        )
                        label = captions[track.label]
                        if row.end:
                            label = f"{label}   ·   {row.end}"
                        draw.text(
                            (x + width // 2, y + height - header // 2),
                            label,
                            font=caption_font,
                            fill=INK,
                            anchor="mm",
                        )
                        continue
                    frame.paste(image, (x, y + header))
                    trajectory = positions.get(id(track)) if positions is not None else None
                    error = trajectory.distance[sample_index] if trajectory is not None else None
                    panel_text(
                        draw, x, y, track, row, fonts, size, error if shared_command else None
                    )
                    if bounds is not None and trajectory is not None:
                        draw_path_map(
                            draw,
                            trajectory,
                            track.offset,
                            sample_index,
                            bounds,
                            x,
                            y,
                            size,
                        )
                    draw.line((x, y, x, y + height - 1), fill=RULE, width=2)
                    draw.line((x, y, x + width - 1, y), fill=RULE)
                writer.append_data(np.asarray(frame))
                # The last real pose stays visible if the trial ends before its peers.
            print(
                f"{path.name}: {scene.group} | {scene.title}"
                if scene.group
                else f"{path.name}: {scene.title}",
                flush=True,
            )


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--source", type=Path, default=Path("runs/lafan1_ckpt_012000.pt"))
    parser.add_argument(
        "--takeover",
        action="append",
        default=[],
        metavar="LABEL",
        help="use rolling Motion takeover for this --run label; repeat per method",
    )
    parser.add_argument(
        "--run",
        action="append",
        nargs=2,
        metavar=("LABEL", "RUN_DIR"),
        help="replace the default method list; repeat per method, in display order",
    )
    parser.add_argument(
        "--motion-file",
        type=Path,
        help="reference CSV (default: dance1_subject1 from the saved config)",
    )
    parser.add_argument("--motion-seconds", type=int, default=6)
    parser.add_argument("--only", nargs="+", choices=SECTIONS, help="export only selected videos")
    parser.add_argument(
        "--velocity-case",
        choices=[name for name, _ in VELOCITY_CASES],
        help="render only this continuous command sequence in velocity.mp4",
    )
    parser.add_argument(
        "--columns",
        type=int,
        help="panels per row for same-command velocity videos (default: 2 for four, 4 for eight)",
    )
    parser.add_argument(
        "--panel-size",
        nargs=2,
        type=int,
        metavar=("WIDTH", "HEIGHT"),
        help="pixel size of each panel (default: 1280×685 with velocity, 448×288 otherwise)",
    )
    parser.add_argument(
        "--position-overlay",
        action="store_true",
        help="draw ideal and measured XY paths for velocity commands and export position errors",
    )
    parser.add_argument(
        "--clean-captions",
        action="store_true",
        help="compatibility flag; captioned panels are the default for velocity",
    )
    args = parser.parse_args()
    sections = set(args.only or SECTIONS)
    default_size = VELOCITY_PANEL_SIZE if "velocity" in sections else (WIDTH, HEIGHT)
    width, height = args.panel_size or default_size
    if width < WIDTH or width % 2 or height < HEIGHT:
        parser.error(f"--panel-size requires an even width >= {WIDTH} and height >= {HEIGHT}")
    header = max(PANEL_HEADER, height // 7)
    if args.output is None:
        args.output = Path("eval/diagnostics/demo_seed0")
    paths = (
        {label: Path(path) / "last.pt" for label, path in args.run}
        if args.run
        else {label: Path("runs") / run / "last.pt" for label, run in DEFAULT_RUNS.items()}
    )
    grouped = args.run is None
    videos = [section for section in SECTIONS if section in sections]
    if args.takeover and (set(args.takeover) - paths.keys() or sections != {"velocity"}):
        parser.error("--takeover requires a matching --run label and --only velocity")
    if args.velocity_case and "velocity" not in sections:
        parser.error("--velocity-case requires a velocity export")
    if args.run and (len(args.run) != len(paths) or PRETRAINED in paths):
        parser.error("--run labels must be unique; the pretrained label is reserved")
    if "takeover" in sections and not all(label in paths for label in TAKEOVER):
        parser.error(f"takeover requires --run labels {TAKEOVER[0]!r} and {TAKEOVER[1]!r}")
    if args.motion_seconds < 1:
        parser.error("--motion-seconds must be positive")
    if args.output.exists():
        parser.error(f"output directory already exists: {args.output}")
    for path in [
        *paths.values(),
        *([args.source] if args.takeover or sections & {"motion", "takeover"} else []),
    ]:
        if not path.is_file():
            parser.error(f"checkpoint not found: {path}")
    configs = {label: load_run_config(path.parent) for label, path in paths.items()}
    cfg = configs.get("RL", next(iter(configs.values())))
    model_file = cfg.env.scene.model_file
    if any(
        c.env.scene.model_file != model_file
        or c.env.commands.motion.schema != cfg.env.commands.motion.schema
        for c in configs.values()
    ):
        parser.error("all runs must use the same robot model and observation schema")
    clip = args.motion_file
    if "motion" in sections:
        if clip is None:
            clip = next(
                (
                    Path(p)
                    for p in cfg.env.commands.motion.motion_files
                    if Path(p).stem == "dance1_subject1"
                ),
                None,
            )
        if clip is None or not clip.is_file():
            parser.error("provide an existing reference CSV with --motion-file")
    ensure_registries()
    torch.set_num_threads(2)
    model = mujoco.MjModel.from_xml_path(str(model_file))
    ground = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, "groundplane")
    grid = model.texture(ground).data if ground >= 0 else None
    checker = (
        np.where(grid[..., :1] > 140, (215, 220, 221), (200, 207, 209))
        if grid is not None
        else None
    )
    for texture in np.flatnonzero(model.tex_type == mujoco.mjtTexture.mjTEXTURE_SKYBOX):
        model.texture(int(texture)).data[:] = (246, 247, 248)
    model.vis.global_.offwidth = max(width, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(height - header, model.vis.global_.offheight)
    manifest = {
        "checkpoints": {label: str(path) for label, path in paths.items()},
        "pretrained_checkpoint": str(args.source),
        "rolling_takeover_labels": args.takeover,
        "velocity_case": args.velocity_case,
        "columns": args.columns,
        "videos": [f"{section}.mp4" for section in videos],
        "training_groups": dict(TRAINING_GROUPS) if grouped else None,
        "fps": FPS,
        "panel_size": [width, height],
        "camera": {
            section: "shared fixed orthographic view per scene"
            if section == "velocity"
            else "fixed per scene"
            for section in videos
        },
        "position_reference": (
            "World-frame XY from the initial base pose; integrate requested vx/vy at the "
            "commanded heading and yaw rate. Position error is actual minus ideal."
            if args.position_overlay or "velocity" in sections
            else None
        ),
        "control_hz": HZ,
        "seed": 0,
        "motion_clip": str(clip) if clip else None,
        "takeover_lead_in_s": FORK_STEP / HZ,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{args.output.name}-", dir=args.output.parent) as stage:
        output = Path(stage)
        # Build the Motion configuration before replacing the Velocity reference with stand.
        scenes = {}
        if "motion" in sections:
            motion = [motion_scene(cfg, paths, args.source, clip, args.motion_seconds)]
            scenes["motion"] = training_chapters(motion) if grouped else motion
        if sections - {"motion"}:
            scenes.update(
                velocity_scenes(
                    cfg,
                    model,
                    paths,
                    args.source,
                    sections,
                    grouped,
                    args.takeover,
                    args.velocity_case,
                    args.columns,
                )
            )
        (output / "config.json").write_text(json.dumps(manifest, indent=2) + "\n")
        for section in videos:
            clean_captions = section == "velocity"
            model.vis.headlight.ambient[:] = 0.8 if clean_captions else 0.62
            model.vis.headlight.diffuse[:] = 0.35 if clean_captions else 0.38
            if grid is not None:
                if clean_captions:
                    grid[:] = (249, 249, 248)
                    grid[:2] = grid[:, :2] = (224, 226, 227)
                else:
                    grid[:] = checker
            positions = None
            if args.position_overlay or clean_captions:
                tracks = {
                    id(track): track
                    for scene in scenes[section]
                    for track in scene.camera_tracks or scene.tracks
                    if track.samples[0].command is not None
                }
                positions = {key: planar_path(track.samples) for key, track in tracks.items()}
            write_trace(
                output / f"{section}.csv",
                scenes[section],
                positions,
            )
            viewport_width = width - 36 if clean_captions else width
            with mujoco.Renderer(model, height=height - header, width=viewport_width) as renderer:
                write_video(
                    output / f"{section}.mp4",
                    model,
                    renderer,
                    scenes[section],
                    (width, height, header),
                    positions,
                    clean_captions=clean_captions,
                )
        if args.output.exists():
            raise FileExistsError(args.output)
        output.rename(args.output)
    print(f"Exported comparisons to {args.output}")


if __name__ == "__main__":
    main()
