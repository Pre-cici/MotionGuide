"""Play both G1 control interfaces on one continuous local MuJoCo simulation."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from threading import Event
from typing import Any

import mujoco
import numpy as np
import torch
from unilab.base.config_adapter import EnvConfigAdapter, create_env
from unilab.training import ensure_registries

from unisupermimic.rl.algos.supermimic.geometry import (
    mat_to_quat,
    matvec,
    unflatten_state,
    yaw_mat,
)
from unisupermimic.rl.algos.supermimic.networks import MultiInterfacePolicy, WorldModel
from unisupermimic.rl.contracts.supermimic import VELOCITY_STATE_KEY, VELOCITY_TRANSITION_KEY, State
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
from unisupermimic.tasks.velocity_tracking.g1.supermimic.mdp import (
    VelocityMDP,
    advance_heading,
    heading_velocity,
)

MOTION = "Motion Tracking"
ORIGINAL = "Original Motion (pretrained)"
VELOCITY = "Velocity Command"
PREDICTED = "Motion Tracking (Velocity prediction)"
SETTLE_STEPS = 15
ZERO = (0.0, 0.0, 0.0)


def standing(state: State) -> bool:
    """Velocity/upright gate, not a claim that a particular joint pose was reached."""
    velocity = heading_velocity(state)[0]
    return (
        bool(state[0][0, 2] > 0.55)
        and bool(state[1][0, 2, 2] > 0.9)
        and bool(torch.linalg.vector_norm(velocity[:2]) < 0.2)
        and bool(velocity[2].abs() < 0.3)
    )


def append_history(history: torch.Tensor | None, obs: torch.Tensor, size: int) -> torch.Tensor:
    obs = obs[:, None]
    return obs.repeat(1, size, 1) if history is None else torch.cat((history[:, 1:], obs), 1)


def predict_velocity_future(
    policy: MultiInterfacePolicy,
    wm: WorldModel,
    mdp: VelocityMDP,
    state: State,
    context: torch.Tensor,
    history: torch.Tensor,
    command: torch.Tensor,
    steps: int,
    heading: torch.Tensor | None = None,
) -> list[State]:
    """Roll out the Velocity proposer without advancing the live simulator."""
    future = []
    normalized = mdp.base.normalize_context(context)
    for _ in range(steps):
        action = policy.forward_velocity(history, command)
        state = wm.step(state, action, normalized)
        future.append(state)
        if heading is not None:
            heading = advance_heading(heading, command)
        history = append_history(history, mdp.obs(state, action, context, heading), policy.hist)
    return future


def load_takeover(checkpoint: dict, mdp: VelocityMDP):
    """Load the original Motion policy and world model for CPU evaluation."""
    args = checkpoint["args"]
    teacher = policy_from_checkpoint(mdp.base, checkpoint, "cpu")
    wm = WorldModel(
        hidden=args.get("test_hidden_dims") or args["wm_hidden"],
        num_joints=mdp.base.num_joints,
        context_dim=mdp.base.context_dim,
        structured=args.get("wm_structured", False),
    ).eval()
    wm.load_state_dict(checkpoint["wm"])
    return teacher, wm, int(args["goal_frames"])


class Session:
    """One environment; references and policy history live outside the simulator."""

    def __init__(self, env: Any, checkpoint: dict, clip: str, original: dict | None = None):
        self.env = env
        self.command = env.velocity_command
        self.velocity_mdp = self.command.velocity_mdp
        self.mdp = self.velocity_mdp.base
        self.library = self.mdp.motion
        self.names = tuple(self.library.names)
        self.policy = build_policy(checkpoint, env, torch.device("cpu"))
        self.goal_frames = int(checkpoint["args"]["goal_frames"])
        self.original_policy = None
        self.original_goal_frames = None
        self.wm = None
        if original is not None:
            args = original["args"]
            if "wm" in original or "wm" in checkpoint:
                self.wm = (
                    WorldModel(
                        hidden=args.get("test_hidden_dims") or args["wm_hidden"],
                        structured=args.get("wm_structured", False),
                    )
                    .eval()
                    .requires_grad_(False)
                )
                self.wm.load_state_dict(checkpoint["wm"] if "wm" in checkpoint else original["wm"])
            self.original_goal_frames = int(args["goal_frames"])
            # The policy loader sets a shared precision flag.
            self.original_policy = policy_from_checkpoint(
                self.mdp,
                {
                    "pi": original["pi"],
                    "args": {**args, "amp": checkpoint["args"].get("amp", "none")},
                },
                "cpu",
            )
        self.applied = torch.zeros((1, 3), device=env.device)
        self.command.fixed_command = self.applied
        self.reset(MOTION, clip)

    def reset(self, mode: str, clip: str, *, clear_counts: bool = True) -> None:
        """Reset playback to a reference start, without sharing policy history."""
        self.mode = mode
        self.pending = mode == VELOCITY
        self.quiet = 0
        if clear_counts:
            self.falls = self.ticks = 0
        self.motion_history = self.velocity_history = None
        self.predicted_pose = None
        self.applied.zero_()
        start_clip = self.names[0] if mode == VELOCITY else clip
        start = self.library.clip_start[self.names.index(start_clip)].reshape(1)
        _, info = self.env.reset_to_frames(start)
        self.current = info[VELOCITY_STATE_KEY]
        self._start_clip(clip)

    def _start_clip(self, clip: str) -> None:
        self.clip = clip
        index = self.names.index(clip)
        self.frame = self.library.clip_start[index].reshape(1)
        self.end = int(self.library.clip_end[index])
        p, rotation = self.library.ref_state(self.frame)[:2]
        live_p, live_r = unflatten_state(self.current["s"])[:2]
        # Align only the reference's ground position and heading to the live robot.
        self.anchor = yaw_mat(live_r) @ yaw_mat(rotation).transpose(-1, -2)
        self.offset = live_p - matvec(self.anchor, p)
        self.offset[:, 2] = 0
        self.motion_history = None

    @property
    def pose(self) -> np.ndarray:
        return flattened_qpos(self.current["s"])[0].cpu().numpy()

    def reference_pose(self) -> np.ndarray | None:
        if self.mode == PREDICTED:
            return self.predicted_pose
        if self.mode == VELOCITY or self.pending:
            return None
        p, r, _, _, joints, _ = self.library.ref_state(self.frame)
        return (
            torch.cat(
                (matvec(self.anchor, p) + self.offset, mat_to_quat(self.anchor @ r), joints), -1
            )[0]
            .cpu()
            .numpy()
        )

    def _predicted_action(self, state: State, context: torch.Tensor) -> torch.Tensor:
        assert (
            self.wm is not None and self.original_policy is not None and self.original_goal_frames
        )
        history = self.velocity_history
        assert history.shape[1] == self.original_policy.hist
        future = predict_velocity_future(
            self.policy,
            self.wm,
            self.velocity_mdp,
            state,
            context,
            history,
            self.applied,
            self.original_goal_frames,
            self.current["heading"] if self.velocity_mdp.heading_weight else None,
        )
        p, r, _, _, q, _ = future[0]
        self.predicted_pose = torch.cat((p, mat_to_quat(r), q), -1)[0].cpu().numpy()
        return predicted_teacher_action(self.original_policy, self.velocity_history, state, future)

    def step(
        self,
        requested: str,
        clip: str,
        goal: tuple[float, float, float],
        *,
        skip_wait: bool = False,
    ) -> tuple[float, ...]:
        info = self.current
        if requested == PREDICTED:
            self.mode, self.pending, self.quiet = PREDICTED, False, 0
        elif requested == ORIGINAL:
            if self.original_policy is None:
                raise ValueError("Original Motion requires an original policy checkpoint")
            if (
                self.mode != ORIGINAL
                or self.pending
                or clip != self.clip
                or int(self.frame[0]) >= self.end
            ):
                # The original checkpoint cannot perform a zero-velocity handoff.
                # Start it on the exact reference frame, with fresh policy history.
                self.reset(ORIGINAL, clip, clear_counts=self.mode != ORIGINAL)
                info = self.current
        elif requested == MOTION:
            if (
                self.mode != MOTION
                or self.pending
                or clip != self.clip
                or int(self.frame[0]) >= self.end
            ):
                # Motion can take over from the live pose; only Velocity entry waits for standing.
                self.mode, self.pending, self.quiet = MOTION, False, 0
                self._start_clip(clip)
        state = unflatten_state(info["s"])
        if requested == VELOCITY:
            if self.mode == PREDICTED:
                self.mode, self.pending, self.quiet = VELOCITY, False, 0
            elif requested != self.mode:
                self.pending = True
            if self.pending:
                self.quiet = self.quiet + 1 if standing(state) else 0
                if self.quiet >= SETTLE_STEPS or skip_wait:
                    self.mode, self.pending, self.quiet = VELOCITY, False, 0

        heading = info["heading"] if self.velocity_mdp.heading_weight else None
        obs = self.velocity_mdp.obs(state, info["a_prev"], info["xi"], heading)
        self.velocity_history = append_history(self.velocity_history, obs, self.policy.hist)
        if self.pending or self.mode not in (VELOCITY, PREDICTED) or goal == ZERO:
            self.applied.zero_()
        else:
            target = self.applied.new_tensor([goal])
            limit = self.applied.new_tensor([2.0, 2.0, 5.0]) * CONTROL_DT
            self.applied.add_((target - self.applied).clamp(-limit, limit))
        tracking = self.mode in (MOTION, ORIGINAL) and not self.pending
        if self.mode == PREDICTED:
            action = self._predicted_action(state, info["xi"])
        elif tracking:
            p, r, v, w, q, qd = state
            inv = self.anchor.transpose(-1, -2)
            local_state = (
                matvec(inv, p - self.offset),
                inv @ r,
                matvec(inv, v),
                matvec(inv, w),
                q,
                qd,
            )
            obs = self.mdp.obs(local_state, info["a_prev"], info["xi"], self.frame)
            policy = self.original_policy if self.mode == ORIGINAL else self.policy.motion_policy
            goal_frames = self.original_goal_frames if self.mode == ORIGINAL else self.goal_frames
            assert policy is not None and goal_frames is not None
            self.motion_history = append_history(self.motion_history, obs, policy.hist)
            action = policy(self.motion_history, self.mdp.goal(self.frame, goal_frames))
        else:
            action = self.policy.forward_velocity(self.velocity_history, self.applied)
        result = self.env.step(action)
        self.ticks += 1
        self.current = result.info[VELOCITY_STATE_KEY]
        transition = result.info[VELOCITY_TRANSITION_KEY]
        if bool(transition["done"][0]):
            # Clear history after the environment's automatic fall reset.
            self.falls += 1
            self.velocity_history = self.motion_history = None
            self.predicted_pose = None
            self.pending, self.quiet = True, 0
            self.applied.zero_()
        elif tracking:
            self.frame = self.frame + 1
        return tuple(heading_velocity(unflatten_state(self.current["s"]))[0].tolist())


def serve(args: argparse.Namespace, session: Session, scene_path: Path) -> None:
    import viser
    from unilab.visualization.viser_scene import MujocoViserScene

    model = mujoco.MjModel.from_xml_path(str(scene_path))
    reference_model = mujoco.MjModel.from_xml_path(str(scene_path))
    reference_model.geom_rgba[:] = (0.24, 0.61, 1.0, 0.30)
    data, reference_data = mujoco.MjData(model), mujoco.MjData(reference_model)
    server = viser.ViserServer(host="127.0.0.1", port=args.port, label="G1 policy viewer")
    try:
        server.initial_camera.position = (2.7, -3.2, 1.5)
        server.initial_camera.look_at = (0.0, 0.0, 0.75)
        live = MujocoViserScene(server, model, name_prefix="/live")
        ghost_root = server.scene.add_frame("/reference", show_axes=False)
        ghost = MujocoViserScene(
            server, reference_model, name_prefix="/reference/g1", render_plane=False
        )
        gui = server.gui
        modes = (
            (MOTION, VELOCITY, ORIGINAL)
            if session.original_policy is not None
            else (MOTION, VELOCITY)
        )
        if session.wm is not None:
            modes = (*modes, PREDICTED)
        mode = gui.add_dropdown("Control mode", modes)
        clip = gui.add_dropdown("Reference clip", session.names, initial_value=session.clip)
        restart = Event()
        skip_wait = Event()

        @gui.add_button("Reset simulation").on_click
        def _reset(_: Any) -> None:
            restart.set()

        gui.add_markdown(
            "Blue robot: clip reference, or the next predicted pose in Velocity prediction mode."
        )
        if session.original_policy is not None:
            gui.add_markdown(
                "Original Motion uses the pretrained checkpoint. Entering it or changing its clip resets to the reference start; it has no velocity command input."
            )
        velocity_controls = gui.add_folder("Velocity command")
        with velocity_controls:
            preset = gui.add_dropdown("Action", ("Stand", "Walk", "Run"))
            sliders = {}
            for name, low, high, default in (("Walk", 0.1, 1.0, 0.7), ("Run", 1.0, 2.0, 1.8)):
                with gui.add_folder(name):
                    sliders[name] = (
                        gui.add_slider("Forward (m/s)", low, high, 0.01, default),
                        gui.add_slider("Sideways (m/s)", -1.32, 1.32, 0.01, 0.0),
                        gui.add_slider("Turn (rad/s)", -3.35, 3.35, 0.01, 0.0),
                    )
            gui.add_markdown("Walk and Run are speed presets. They do not select a gait.")
            send_now = gui.add_button("Skip standing wait")

            @send_now.on_click
            def _skip_wait(_: Any) -> None:
                skip_wait.set()

        status = gui.add_text("State", "Motion Tracking", disabled=True)
        target = gui.add_text("Requested vx / vy / yaw", "—", disabled=True)
        sent = gui.add_text("Sent vx / vy / yaw", "—", disabled=True)
        actual = gui.add_text("Actual vx / vy / yaw", "—", disabled=True)
        reference = gui.add_text("Reference vx / vy / yaw", "—", disabled=True)
        falls = gui.add_number("Fall resets", 0, disabled=True)
        start = time.monotonic()
        while not args.seconds or time.monotonic() - start < args.seconds:
            tick = time.monotonic()
            clients = server.get_clients()
            command = tuple(float(slider.value) for slider in sliders.get(preset.value, ())) or ZERO
            velocity_visible = mode.value in (VELOCITY, PREDICTED)
            clip.visible = not velocity_visible
            if velocity_controls.visible != velocity_visible:
                velocity_controls.visible = velocity_visible
            requested_text = (
                " / ".join(f"{value:.2f}" for value in command) if velocity_visible else "—"
            )
            if target.value != requested_text:
                target.value = requested_text
            bypass = skip_wait.is_set()
            if bypass:
                skip_wait.clear()
            if restart.is_set():
                restart.clear()
                session.reset(mode.value, clip.value)
                actual.value = "—"
            elif clients:
                measured = session.step(mode.value, clip.value, command, skip_wait=bypass)
                if session.ticks % 5 == 0:
                    actual.value = " / ".join(f"{value:.2f}" for value in measured)
            sent_text = (
                " / ".join(f"{value:.2f}" for value in session.applied[0].tolist())
                if session.pending or session.mode in (VELOCITY, PREDICTED)
                else "—"
            )
            if sent.value != sent_text:
                sent.value = sent_text
            reference_text = "—"
            if session.mode in (MOTION, ORIGINAL) and not session.pending:
                ref_speed = heading_velocity(session.library.ref_state(session.frame))[0]
                reference_text = " / ".join(f"{value:.2f}" for value in ref_speed.tolist())
            if reference.value != reference_text:
                reference.value = reference_text
            can_skip = mode.value == VELOCITY and session.pending
            if send_now.disabled == can_skip:
                send_now.disabled = not can_skip
            phase = (
                "Waiting for policy to stand at zero command" if session.pending else session.mode
            )
            if status.value != phase:
                status.value = phase
            if falls.value != session.falls:
                falls.value = session.falls
            data.qpos[:] = session.pose
            mujoco.mj_forward(model, data)
            live.update(data)
            pose = session.reference_pose()
            ghost_root.visible = pose is not None
            if pose is not None:
                reference_data.qpos[:] = pose
                mujoco.mj_forward(reference_model, reference_data)
                ghost.update(reference_data)
            time.sleep(max(0.0, CONTROL_DT - (time.monotonic() - tick)))
    finally:
        server.stop()


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--source-checkpoint",
        type=Path,
        help="override the pretrained Motion weights from the run config",
    )
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--seconds", type=float, default=0, help="optional viewer smoke-test limit")
    args = parser.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(2)
    ensure_registries()
    cfg = load_run_config(args.run_dir)
    cfg.env.terminations.pop("timeout", None)
    cfg.env.terminations.pop("clip_end", None)
    cfg.env.commands.motion.eval_mode = True
    cfg.env.commands.motion.reset_noise = False
    env = create_env(
        cfg,
        num_envs=1,
        sim_backend="mujoco",
        env_cfg_override=EnvConfigAdapter(
            cfg, root_dir=Path.cwd(), algo_name="velocity"
        ).build_task_env_cfg_override(),
    )
    try:
        checkpoint = torch.load(args.run_dir / "last.pt", map_location="cpu", weights_only=True)
        source_path = args.source_checkpoint or Path(str(cfg.training.source_checkpoint))
        original = None
        if args.source_checkpoint is not None or source_path.is_file():
            original = torch.load(source_path, map_location="cpu", weights_only=True)
            if not {"pi", "args"} <= original.keys():
                raise ValueError(f"Original Motion requires pretrained pi and args: {source_path}")
        else:
            print(f"Original Motion unavailable: {source_path} (override with --source-checkpoint)")
        scene_path = Path(cfg.env.scene.model_file)
        session = Session(env, checkpoint, env.velocity_command.motion.names[0], original)
        serve(args, session, scene_path)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            env.close()
        finally:
            env.backend.close()


if __name__ == "__main__":
    main()
