"""Online multi-interface collection, value fitting and optional dynamics fine-tuning."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import tempfile
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from unisupermimic.rl.contracts.supermimic import (
    MOTION_STATE_KEY,
    MOTION_TRANSITION_KEY,
    VELOCITY_STATE_KEY,
    VELOCITY_TRANSITION_KEY,
    MotionMdpProtocol,
    State,
    VelocityMdpProtocol,
)
from unisupermimic.tasks.motion_tracking.g1.supermimic.env import SuperMimicManagerBasedRlEnv
from unisupermimic.tasks.motion_tracking.g1.supermimic.evaluate import load_policy
from unisupermimic.tasks.motion_tracking.g1.supermimic.motion import predicted_teacher_action
from unisupermimic.tasks.velocity_tracking.g1.supermimic.commands import advance_commands
from unisupermimic.tasks.velocity_tracking.g1.supermimic.env import VelocityEnv
from unisupermimic.tasks.velocity_tracking.g1.supermimic.mdp import advance_heading

from . import networks
from .amp import (
    MODE_NAMES,
    AmpDiscriminator,
    AmpPrior,
    command_modes,
    load_amp_demos,
    locomotion_mask,
    lsgan_loss,
)
from .geometry import unflatten_state
from .learner import SuperMimicConfig
from .networks import Critic, MultiInterfacePolicy, Policy, WorldModel
from .replay import ReplayBuffer, VelocityReplay
from .returns import lambda_returns


def alignment_loss(
    student: torch.Tensor, teacher: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    error = ((student - teacher.detach()) ** 2).mean(-1)
    return (error * mask).sum() / mask.sum().clamp(min=1)


Method = Literal["distillation", "rl", "joint_rl"]


@contextmanager
def freeze_parameters(*modules: nn.Module) -> Iterator[None]:
    flags = {p: p.requires_grad for module in modules for p in module.parameters()}
    try:
        for parameter in flags:
            parameter.requires_grad_(False)
        yield
    finally:
        for parameter, enabled in flags.items():
            parameter.requires_grad_(enabled)


@dataclass(frozen=True)
class ActorStart:
    state: State
    history: torch.Tensor  # Already encoded by the corresponding task's observation function.
    previous_action: torch.Tensor
    context: torch.Tensor
    frames: torch.Tensor


@dataclass(frozen=True)
class VelocityCommand:
    value: torch.Tensor
    reference: torch.Tensor  # Bool mask: True for reference commands.
    remaining: torch.Tensor
    heading: torch.Tensor | None = None


@dataclass(frozen=True)
class CommandSchedule:
    reference: torch.Tensor  # Frame-indexed (vx, vy, yaw rate).
    advance: Callable[[VelocityCommand, torch.Tensor, torch.Generator | None], VelocityCommand]
    period: int = 250


@dataclass(frozen=True)
class ValueHead:
    critic: Critic
    mean: torch.Tensor | float = 0.0
    std: torch.Tensor | float = 1.0

    def __call__(self, features: torch.Tensor) -> torch.Tensor:
        return self.critic(features) * self.std + self.mean


@dataclass(frozen=True)
class ActorRollout:
    task_loss: torch.Tensor
    rewards: torch.Tensor
    termination: torch.Tensor
    critic_features: torch.Tensor
    alignment: torch.Tensor | None = None
    style_rewards: torch.Tensor | None = None
    teacher_mse: torch.Tensor | None = None
    teacher_windows: torch.Tensor | None = None


def module_hash(module: nn.Module) -> str:
    return state_hash(module.state_dict())


def state_hash(state: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, tensor in state.items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().float().contiguous().numpy().tobytes())
    return digest.hexdigest()


class MultiInterfaceLearner:
    """Two online replays, one Actor optimizer, and two independent Critic optimizers."""

    def __init__(
        self,
        motion_env: SuperMimicManagerBasedRlEnv,
        velocity_env: VelocityEnv,
        cfg: SuperMimicConfig,
        source: dict[str, Any],
        device: torch.device,
        *,
        method: Method,
        encoder_hidden: tuple[int, ...],
        alignment_weight: float,
        velocity_weight: float,
        collect_steps: int,
        teacher_weight: float = 0.0,
        wm_finetune_lr: float | None = None,
        freeze_motion: bool = False,
    ) -> None:
        if freeze_motion and (method != "rl" or wm_finetune_lr is not None):
            raise ValueError("Frozen Motion requires plain RL and a frozen world model")
        if teacher_weight and wm_finetune_lr is not None:
            raise ValueError("Teacher guidance requires a frozen world model")
        if min(cfg.iterations, cfg.pi_batch, cfg.critic_epochs, collect_steps) <= 0:
            raise ValueError("Training sizes must be positive")
        if cfg.warmup_steps <= 0 or cfg.buffer_steps < cfg.hist:
            raise ValueError("Collection warmup must be positive and replay must fit history")
        if not 1 <= cfg.critic_minibatches <= cfg.pi_batch * cfg.horizon:
            raise ValueError("Invalid number of critic minibatches")
        if cfg.amp not in ("none", "bf16") or cfg.no_critic:
            raise ValueError("Multi-interface training requires critics and none/bf16 precision")
        amp_dir = cfg.amp_dir
        if cfg.amp_prior:
            if method not in ("rl", "joint_rl") or wm_finetune_lr is not None:
                raise ValueError("AMP requires RL or Joint RL with a frozen world model")
            if amp_dir is None:
                raise ValueError("algo.amp_prior requires algo.amp_dir")
            if not math.isfinite(cfg.amp_weight) or cfg.amp_weight < 0:
                raise ValueError("AMP style weight must be finite and nonnegative")
            if cfg.amp_batch < 1 or cfg.amp_steps < 1:
                raise ValueError("AMP needs a positive batch size and step count")
            if not math.isfinite(cfg.amp_lr) or cfg.amp_lr <= 0:
                raise ValueError("AMP learning rate must be finite and positive")
            if not math.isfinite(cfg.amp_weight_decay) or cfg.amp_weight_decay < 0:
                raise ValueError("AMP weight decay must be finite and nonnegative")
        self.envs = (motion_env, velocity_env)
        self.cfg, self.device, self.collect_steps = cfg, device, collect_steps
        self.source_args = source["args"]
        for name in ("hist", "goal_frames", "z_dim"):
            if int(self.source_args[name]) != getattr(cfg, name):
                raise ValueError(f"Checkpoint {name} is incompatible with training config")
        policy = load_policy(motion_env, source, device).train()
        self.frozen_motion_hash = module_hash(policy) if freeze_motion else None
        networks.AMP_DTYPE = torch.bfloat16 if cfg.amp == "bf16" else None
        networks.RunningNorm.no_sync = False
        self.wm = WorldModel(
            hidden=self.source_args.get("test_hidden_dims") or self.source_args["wm_hidden"],
            structured=self.source_args.get("wm_structured", False),
        ).to(device)
        self.wm.load_state_dict(source["wm"])
        self.wm.eval().requires_grad_(False)
        self.wm_hash = module_hash(self.wm)
        self.wm_optimizer = None
        if wm_finetune_lr is not None:
            if method != "rl" or not math.isfinite(wm_finetune_lr) or wm_finetune_lr <= 0:
                raise ValueError("Expected RL and a finite, positive world-model learning rate")
            if cfg.wm_batch < 2 or not 1 <= cfg.wm_window <= min(
                cfg.warmup_steps, cfg.buffer_steps
            ):
                raise ValueError("World-model fitting needs both replay sources and a valid window")
            self.wm_optimizer = torch.optim.Adam(self.wm.parameters(), lr=wm_finetune_lr)
        self.motion = motion_env.motion_mdp.to(device)
        term = velocity_env.velocity_command
        self.velocity: VelocityMdpProtocol = term.velocity_mdp.to(device)
        self.amp: AmpPrior | None = None
        self.amp_optimizer: torch.optim.Adam | None = None
        self.amp_rng: torch.Generator | None = None
        if cfg.amp_prior:
            assert amp_dir is not None
            demos = load_amp_demos(amp_dir, self.velocity.base.kin, device)
            # Isolate AMP from policy initialization, commands and rollout sampling.
            with torch.random.fork_rng(devices=[]):
                discriminator = AmpDiscriminator(self.motion.num_joints, cfg.amp_hidden)
            discriminator = discriminator.to(device)
            self.amp_rng = torch.Generator().manual_seed(torch.initial_seed())
            self.amp = AmpPrior(discriminator, demos)
            self.amp_optimizer = torch.optim.Adam(
                discriminator.parameters(), lr=cfg.amp_lr, weight_decay=cfg.amp_weight_decay
            )
        self.buffers = (
            ReplayBuffer(cfg.buffer_steps, motion_env.num_envs, device),
            VelocityReplay(
                cfg.buffer_steps,
                velocity_env.num_envs,
                device,
                track_heading=bool(self.velocity.heading_weight),
            ),
        )
        self.histories = [
            torch.zeros(env.num_envs, cfg.hist, policy.obs_norm.mean.numel(), device=device)
            for env in self.envs
        ]
        self.steps = [0, 0]
        reference, low, high = term.reference.to(device), term.low.to(device), term.high.to(device)
        period = term.velocity_cfg.command_period
        probability = term.velocity_cfg.reference_probability

        def advance(
            command: VelocityCommand, frames: torch.Tensor, generator: torch.Generator | None
        ) -> VelocityCommand:
            return VelocityCommand(
                *advance_commands(
                    command.value,
                    command.reference,
                    command.remaining,
                    frames,
                    reference,
                    low,
                    high,
                    period,
                    probability,
                    generator,
                )
            )

        motion, velocity = (self._current(index) for index in range(2))
        with torch.no_grad():
            motion_dim = (
                self.motion.critic_features(
                    unflatten_state(motion["s"]),
                    motion["f"],
                    self.motion.normalize_context(motion["xi"]),
                ).shape[-1]
                + self.motion.goal_frame_dim * cfg.goal_frames
            )
            velocity_dim = self.velocity.critic_features(
                unflatten_state(velocity["s"]),
                velocity["a_prev"],
                velocity["xi"],
                velocity["cmd"],
                velocity["source"],
                velocity["remaining"],
                velocity["f"],
                cfg.goal_frames,
                period,
                velocity["heading"] if self.velocity.heading_weight else None,
            ).shape[-1]
        self.critics = tuple(
            Critic(dim, cfg.critic_hidden).to(device) for dim in (motion_dim, velocity_dim)
        )
        self.critic_optimizers = tuple(
            torch.optim.Adam(head.parameters(), lr=cfg.lr) for head in self.critics
        )
        self._init_policy_updates(
            method,
            policy,
            self.wm,
            self.motion,
            self.velocity,
            ValueHead(self.critics[0]),
            ValueHead(self.critics[1]),
            CommandSchedule(reference, advance, period),
            horizon=cfg.horizon,
            goal_frames=cfg.goal_frames,
            gamma=cfg.gamma,
            lr=cfg.lr,
            encoder_hidden=encoder_hidden,
            alignment_weight=alignment_weight,
            teacher_weight=teacher_weight,
            velocity_weight=velocity_weight,
            amp=self.amp,
            amp_weight=cfg.amp_weight,
            freeze_motion=freeze_motion,
        )
        self.encoder_hidden = encoder_hidden

    def _current(self, index: int) -> dict[str, torch.Tensor]:
        env = self.envs[index]
        state = env.state
        if state is None:
            state = env.init_state()
        if index == 1 and VELOCITY_STATE_KEY in state.info:
            key = VELOCITY_STATE_KEY
        else:
            key = MOTION_STATE_KEY
        return {key: value.to(self.device) for key, value in state.info[key].items()}

    def _observe(self, index: int, data: dict[str, torch.Tensor]) -> torch.Tensor:
        state = unflatten_state(data["s"])
        obs = (
            self.motion.obs(state, data["a_prev"], data["xi"], data["f"])
            if index == 0
            else self.velocity.obs(
                state,
                data["a_prev"],
                data["xi"],
                data.get("heading") if self.velocity.heading_weight else None,
            )
        )
        return self.motion.add_noise(obs)

    @torch.no_grad()
    def collect(self, steps: int) -> None:
        for _ in range(steps):
            for index, env in enumerate(self.envs):
                current = self._current(index)
                obs = self._observe(index, current).unsqueeze(1)
                history = torch.cat((self.histories[index][:, 1:], obs), dim=1)
                history = torch.where((current["ep_step"] == 0)[:, None, None], obs, history)
                self.histories[index] = history
                if index == 0:
                    goal = self.motion.goal(current["f"], self.cfg.goal_frames)
                    action = self.policy.forward_motion(history, goal)
                    key = MOTION_TRANSITION_KEY
                else:
                    action = self.policy.forward_velocity(history, current["cmd"])
                    key = VELOCITY_TRANSITION_KEY
                action = (action + self.cfg.action_noise * torch.randn_like(action)).clamp(-20, 20)
                result = env.step(action.to(env.device))
                transition = {k: v.to(self.device) for k, v in result.info[key].items()}
                if not torch.isfinite(transition["s1"]).all():
                    raise FloatingPointError("Non-finite simulator observation")
                self.buffers[index].add(transition)
                self.steps[index] += env.num_envs

    def _sample(self, index: int) -> tuple[ActorStart, dict[str, torch.Tensor]]:
        starts, histories, count = [], [], 0
        for _ in range(32):
            start, history = self.buffers[index].sample_starts(2 * self.cfg.pi_batch, self.cfg.hist)
            task = self.motion if index == 0 else self.velocity.base
            valid = task.valid_imagination_start(start["f"], self.cfg.horizon + 1)
            ids = valid.nonzero().flatten()[: self.cfg.pi_batch - count]
            starts.append({k: v[ids] for k, v in start.items()})
            histories.append({k: v[ids] for k, v in history.items()})
            count += ids.numel()
            if count == self.cfg.pi_batch:
                data = {k: torch.cat([part[k] for part in starts]) for k in start}
                window = {k: torch.cat([part[k] for part in histories]) for k in history}
                return ActorStart(
                    unflatten_state(data["s"]),
                    self._observe(index, window),
                    data["a_prev"],
                    data["xi"],
                    data["f"],
                ), data
        raise RuntimeError("Too few replay starts with a valid reference window")

    def _init_policy_updates(
        self,
        method: Method,
        policy: Policy,
        wm: WorldModel,
        motion: MotionMdpProtocol,
        velocity: VelocityMdpProtocol,
        motion_value: ValueHead,
        velocity_value: ValueHead,
        schedule: CommandSchedule,
        *,
        horizon: int,
        goal_frames: int,
        gamma: float,
        lr: float,
        encoder_hidden: tuple[int, ...] = (256, 256),
        alignment_weight: float = 0.1,
        teacher_weight: float = 0.0,
        velocity_weight: float = 1.0,
        amp: AmpPrior | None = None,
        amp_weight: float = 1.0,
        freeze_motion: bool = False,
    ) -> None:
        if method not in ("distillation", "rl", "joint_rl"):
            raise ValueError(f"Unknown multi-interface method: {method}")
        if min(horizon, goal_frames, schedule.period) <= 0:
            raise ValueError("Actor horizon, goal frames and command period must be positive")
        if not all(p.requires_grad for p in policy.parameters()):
            raise ValueError("The Motion policy must be trainable")
        if freeze_motion and method != "rl":
            raise ValueError("A frozen Motion policy requires plain RL")
        if motion_value.critic is velocity_value.critic:
            raise ValueError("The interfaces require separate critics")
        if amp is not None and method == "distillation":
            raise ValueError("The AMP prior shapes the velocity interface, not distillation")
        if amp is not None and amp_weight < 0:
            raise ValueError("The AMP style weight must be nonnegative")
        self.method = method
        self.freeze_motion = freeze_motion
        if not math.isfinite(teacher_weight) or teacher_weight < 0:
            raise ValueError("teacher_weight must be finite and nonnegative")
        if teacher_weight and (method != "rl" or amp is not None or horizon < goal_frames):
            raise ValueError("Teacher guidance requires RL, no AMP and horizon >= goal_frames")
        self.teacher_weight = teacher_weight
        if freeze_motion:
            policy.requires_grad_(False).eval()
        self.teacher_policy = None
        if teacher_weight:
            self.teacher_policy = (
                policy if freeze_motion else deepcopy(policy).requires_grad_(False).eval()
            )
        self.policy = MultiInterfacePolicy(policy, encoder_hidden).to(policy.obs_norm.mean.device)
        self.wm, self.motion, self.velocity = wm, motion, velocity
        self.motion_value, self.velocity_value = motion_value, velocity_value
        self.schedule = schedule
        self.horizon, self.goal_frames, self.gamma = horizon, goal_frames, gamma
        self.alignment_weight, self.velocity_weight = alignment_weight, velocity_weight
        self.amp, self.amp_weight = amp, amp_weight
        self.policy_optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, self.policy.parameters()), lr=lr, betas=(0.9, 0.95)
        )

    def motion_loss(self, start: ActorStart, *, observation_noise: bool = True) -> ActorRollout:
        return self._rollout(start, None, observation_noise, None)

    def velocity_loss(
        self,
        start: ActorStart,
        command: VelocityCommand,
        *,
        observation_noise: bool = True,
        generator: torch.Generator | None = None,
    ) -> ActorRollout:
        return self._rollout(start, command, observation_noise, generator)

    def _rollout(
        self,
        start: ActorStart,
        command: VelocityCommand | None,
        observation_noise: bool,
        generator: torch.Generator | None,
    ) -> ActorRollout:
        state, history = start.state, start.history
        previous, context, frames = start.previous_action, start.context, start.frames
        normalized_context = self.motion.normalize_context(context)
        motion_interface = command is None
        distillation = self.method == "distillation"
        value = self.motion_value if motion_interface else self.velocity_value
        schedule = self.schedule
        heading = command.heading if command is not None else None
        if not motion_interface and distillation:
            assert command is not None
            command = VelocityCommand(
                schedule.reference[frames], torch.ones_like(command.reference), command.remaining
            )
        rewards, termination, features = [], [], []
        styles = []
        teacher = self.teacher_policy if not motion_interface else None
        states, histories, actions = [], [], []
        students, teachers, masks = [], [], []
        decoder = self.policy.motion_policy.dec
        decoder_scope = (
            freeze_parameters(decoder)
            if not motion_interface and self.method != "joint_rl"
            else nullcontext()
        )
        amp_modules = (self.amp.discriminator,) if self.amp is not None else ()
        with freeze_parameters(self.wm, value.critic, *amp_modules), decoder_scope:
            for step in range(self.horizon + 1):
                goal = self.motion.goal(frames, self.goal_frames)
                if command is None:
                    features.append(
                        torch.cat(
                            (self.motion.critic_features(state, frames, normalized_context), goal),
                            -1,
                        )
                    )
                else:
                    features.append(
                        self.velocity.critic_features(
                            state,
                            previous,
                            context,
                            command.value,
                            command.reference,
                            command.remaining,
                            frames,
                            self.goal_frames,
                            schedule.period,
                            heading,
                        )
                    )
                if step == self.horizon:
                    break
                if command is None:
                    action = self.policy.forward_motion(history, goal)
                else:
                    action = self.policy.forward_velocity(history, command.value)
                    if not distillation:
                        # Alignment must not reach the decoder through imagined history.
                        students.append(
                            self.policy.velocity_latent(history.detach(), command.value)
                        )
                        with torch.no_grad():
                            teachers.append(self.policy.motion_latent(goal))
                        masks.append(command.reference)
                previous_state = state
                if teacher is not None:
                    states.append(state)
                    histories.append(history.detach())
                    actions.append(action)
                state = self.wm.step(state, action, normalized_context)
                next_frames = frames + 1
                if command is None or distillation:
                    rewards.append(self.motion.reward(state, next_frames, action, previous))
                    termination.append(self.motion.soft_termination(state, next_frames))
                else:
                    if heading is not None:
                        heading = advance_heading(heading, command.value)
                    reward = self.velocity.reward(state, command.value, action, previous, heading)
                    if self.amp is not None:
                        style = self.amp.style(previous_state, state, command.value)
                        styles.append(style.detach())
                        reward = reward + self.amp_weight * style
                    rewards.append(reward)
                    termination.append(self.velocity.soft_termination(state))

                if command is None:
                    obs = self.motion.obs(state, action, context, next_frames)
                else:
                    obs = self.velocity.obs(state, action, context, heading)
                    if distillation:
                        command = VelocityCommand(
                            schedule.reference[next_frames], command.reference, command.remaining
                        )
                    else:
                        command = schedule.advance(command, next_frames, generator)
                if observation_noise:
                    obs = self.motion.add_noise(obs)
                history = torch.cat((history[:, 1:], obs.unsqueeze(1)), dim=1)
                frames, previous = next_frames, action

            reward, done = torch.stack(rewards), torch.stack(termination)
            alive = torch.cumprod(1 - done, dim=0)
            continuation = torch.cat((torch.ones_like(alive[:1]), alive[:-1]))
            discount = self.gamma ** torch.arange(self.horizon, device=reward.device)
            returns = (discount[:, None] * continuation * reward).sum(0)
            returns = returns + self.gamma**self.horizon * alive[-1] * value(features[-1])
        align = (
            alignment_loss(torch.stack(students), torch.stack(teachers), torch.stack(masks))
            if students
            else None
        )
        teacher_mse = teacher_windows = None
        if teacher is not None:
            states.append(state)
            # A predicted fall ends all subsequent eligible windows in that batch lane.
            valid = (done.detach() < 0.5).int().cumprod(0).bool()[self.goal_frames - 1 :]
            errors = []
            for t in range(len(valid)):
                target = predicted_teacher_action(
                    teacher,
                    histories[t],
                    states[t],
                    states[t + 1 : t + 1 + self.goal_frames],
                )
                errors.append((actions[t] - target).square().mean(-1))
            teacher_windows = valid.sum()
            teacher_mse = torch.stack(errors).masked_fill(
                ~valid, 0
            ).sum() / teacher_windows.clamp_min(1)
        return ActorRollout(
            -returns.mean(),
            reward.detach(),
            done.detach(),
            torch.stack([x.detach() for x in features]),
            align,
            torch.stack(styles) if styles else None,
            teacher_mse,
            teacher_windows,
        )

    def policy_step(self, loss: torch.Tensor) -> torch.Tensor:
        """Apply the actor optimizer; also used for isolated objective checks."""
        self.policy_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0, error_if_nonfinite=True)
        if not torch.isfinite(loss.detach()):
            raise FloatingPointError("Non-finite multi-interface actor loss")
        self.policy_optimizer.step()
        return norm

    def policy_update(
        self, motion_start: ActorStart, velocity_start: ActorStart, command: VelocityCommand
    ) -> tuple[ActorRollout, ActorRollout]:
        if self.freeze_motion:
            raise RuntimeError("Use velocity_policy_update for a frozen Motion policy")
        motion = self.motion_loss(motion_start)
        velocity = self.velocity_loss(velocity_start, command)
        self.policy_step(motion.task_loss + self._velocity_objective(velocity))
        return motion, velocity

    def _velocity_objective(self, velocity: ActorRollout) -> torch.Tensor:
        loss = self.velocity_weight * velocity.task_loss
        if velocity.alignment is not None:
            loss = loss + self.alignment_weight * velocity.alignment
        if velocity.teacher_mse is not None:
            loss = loss + self.teacher_weight * velocity.teacher_mse
        return loss

    def velocity_policy_update(self, start: ActorStart, command: VelocityCommand) -> ActorRollout:
        if not self.freeze_motion:
            raise RuntimeError("Velocity-only updates require a frozen Motion policy")
        rollout = self.velocity_loss(start, command)
        self.policy_step(self._velocity_objective(rollout))
        return rollout

    def _fit_critic(self, index: int, rollout: ActorRollout) -> float:
        critic, optimizer = self.critics[index], self.critic_optimizers[index]
        features = rollout.critic_features
        with torch.no_grad():
            critic.norm.update(features)
            targets = lambda_returns(
                rollout.rewards, rollout.termination, critic(features), self.cfg.gamma, self.cfg.lam
            ).flatten()
        inputs = features[:-1].flatten(0, 1)
        losses = []
        for _ in range(self.cfg.critic_epochs):
            ids = torch.randperm(len(targets), device=self.device)
            for batch in ids.tensor_split(self.cfg.critic_minibatches):
                loss = (critic(inputs[batch]) - targets[batch]).square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), 1, error_if_nonfinite=True)
                optimizer.step()
                losses.append(loss.detach())
        return float(torch.stack(losses).mean())

    def _fit_world_model(self) -> float:
        optimizer = self.wm_optimizer
        assert optimizer is not None
        optimizer.zero_grad(set_to_none=True)
        self.wm.requires_grad_(True)
        try:
            n = self.wm.num_joints
            floor = self.wm.inc_norm.mean.new_tensor(
                [0.003] * 3 + [0.005] * 3 + [0.02] * 3 + [0.05] * 3 + [0.003] * n + [0.05] * n
            )
            scale = torch.maximum(self.wm.inc_norm.std(), floor)
            losses = []
            half = self.cfg.wm_batch // 2
            for buffer, size in zip(self.buffers, (half, self.cfg.wm_batch - half), strict=True):
                data = buffer.sample_windows(size, self.cfg.wm_window)
                state = unflatten_state(data["s"][:, 0])
                errors = []
                for step in range(self.cfg.wm_window):
                    context = self.motion.normalize_context(data["xi"][:, step])
                    state = self.wm.step(state, data["a"][:, step], context)
                    target = unflatten_state(data["s1"][:, step])
                    errors.append((self.wm.state_error(state, target) / scale).square().mean(-1))
                mask = data["mask"]
                losses.append((torch.stack(errors, dim=1) * mask).sum() / mask.sum())
            loss = torch.stack(losses).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite world-model loss")
            loss.backward()
            nn.utils.clip_grad_norm_(self.wm.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
            return float(loss.detach())
        finally:
            optimizer.zero_grad(set_to_none=True)
            self.wm.requires_grad_(False)

    def _fit_amp(self) -> dict[str, float]:
        amp, optimizer, rng = self.amp, self.amp_optimizer, self.amp_rng
        assert amp is not None and optimizer is not None and rng is not None
        buffer = self.buffers[1]
        losses: list[torch.Tensor] = []
        real_logits = fake_logits = torch.zeros(())
        for _ in range(self.cfg.amp_steps):
            data = buffer.sample_transitions(self.cfg.amp_batch, rng)
            keep = locomotion_mask(data["cmd"]).nonzero().flatten()
            if keep.numel() == 0:
                continue
            fake_state = unflatten_state(data["s"][keep])
            fake_next = unflatten_state(data["s1"][keep])
            fake_mode = command_modes(data["cmd"][keep])
            real_state, real_next = amp.demos.sample_like(fake_mode, rng)
            real_features = amp.features(real_state, real_next)
            fake_features = amp.features(fake_state, fake_next)
            # Both sources share one input normalizer; the rollout only reads it.
            amp.discriminator.norm.update(torch.cat((real_features, fake_features)))
            real_logits = amp.discriminator(real_features, fake_mode)
            fake_logits = amp.discriminator(fake_features, fake_mode)
            loss = lsgan_loss(real_logits, fake_logits)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite AMP discriminator loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(amp.discriminator.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.detach())
        if not losses:
            return {"amp_updates": 0}
        return {
            "amp_updates": len(losses),
            "amp_loss": float(torch.stack(losses).mean()),
            "amp_real": float(real_logits.detach().mean()),
            "amp_fake": float(fake_logits.detach().mean()),
        }

    def save_checkpoint(self, path: Path, iteration: int) -> None:
        current_hash = module_hash(self.wm)
        if self.wm_optimizer is None and current_hash != self.wm_hash:
            raise RuntimeError("Frozen world-model parameters or buffers changed")
        if (
            self.frozen_motion_hash is not None
            and module_hash(self.policy.motion_policy) != self.frozen_motion_hash
        ):
            raise RuntimeError("Frozen Motion parameters or buffers changed")
        payload = {
            "method": self.method,
            "freeze_motion": self.freeze_motion,
            "args": {**self.source_args, "amp": self.cfg.amp},
            "pi": self.policy.motion_policy.state_dict(),
            "encoder": self.policy.velocity_encoder.state_dict(),
            "encoder_hidden": self.encoder_hidden,
            "critics": [head.state_dict() for head in self.critics],
            "world_model_sha256": current_hash,
            "teacher_weight": self.teacher_weight,
            "velocity_reward_profile": self.velocity.reward_profile,
            "velocity_heading_weight": self.velocity.heading_weight,
            "iteration": iteration,
            "actor_optimizer": self.policy_optimizer.state_dict(),
            "critic_optimizers": [opt.state_dict() for opt in self.critic_optimizers],
        }
        if self.wm_optimizer is not None:
            payload.update(
                wm=self.wm.state_dict(),
                wm_optimizer=self.wm_optimizer.state_dict(),
                source_world_model_sha256=self.wm_hash,
            )
        if self.amp is not None:
            assert self.amp_optimizer is not None and self.amp_rng is not None
            payload.update(
                amp=self.amp.discriminator.state_dict(),
                amp_optimizer=self.amp_optimizer.state_dict(),
                amp_rng=self.amp_rng.get_state(),
                amp_modes=MODE_NAMES,
                amp_weight=self.cfg.amp_weight,
            )
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as tmp:
            temporary = Path(tmp.name)
            try:
                torch.save(payload, tmp)
                tmp.flush()
                os.fsync(tmp.fileno())
                tmp.close()
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)

    def load_checkpoint(self, path: Path, *, resume: bool) -> int:
        logging.getLogger(__name__).info(
            "Loading %s checkpoint: %s", "resume" if resume else "warm-start", path
        )
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if (resume or self.freeze_motion) and saved.get(
            "freeze_motion", False
        ) != self.freeze_motion:
            raise ValueError("Frozen Motion checkpoint mode differs")
        if resume and saved.get("teacher_weight", 0.0) != self.teacher_weight:
            raise ValueError("Teacher weight differs; use a warm start for a new experiment")
        source_hash = saved.get("source_world_model_sha256", saved["world_model_sha256"])
        same_method = saved["method"] == self.method
        joint_from_rl = not resume and saved["method"] == "rl" and self.method == "joint_rl"
        if not (same_method or joint_from_rl) or source_hash != self.wm_hash:
            raise ValueError("Checkpoint method and source world model must match the new run")
        saved_profile = saved.get("velocity_reward_profile", "baseline")
        if resume and saved_profile != self.velocity.reward_profile:
            raise ValueError("Velocity reward profile changed; use a warm start instead of resume")
        if resume and saved.get("velocity_heading_weight", 0.0) != self.velocity.heading_weight:
            raise ValueError("Velocity heading weight changed; use a warm start instead of resume")
        has_amp = "amp" in saved
        # An AMP arm may start from the same plain RL weights as its control.
        # Resume, unlike warm start, must restore the full training configuration.
        if (has_amp and self.amp is None) or (resume and has_amp != (self.amp is not None)):
            raise ValueError("Checkpoint AMP mode differs from the run")
        if has_amp and tuple(saved["amp_modes"]) != MODE_NAMES:
            raise ValueError("Checkpoint AMP modes must match the new run")
        if resume and has_amp and float(saved["amp_weight"]) != self.cfg.amp_weight:
            raise ValueError("Checkpoint AMP weight must match the resumed run")
        has_wm = "wm" in saved
        if (has_wm and self.wm_optimizer is None) or (
            resume and has_wm != (self.wm_optimizer is not None)
        ):
            raise ValueError("World-model fine-tuning mode differs from the checkpoint")
        if has_wm:
            self.wm.load_state_dict(saved["wm"])
            if module_hash(self.wm) != saved["world_model_sha256"]:
                raise ValueError("Saved world-model checksum does not match its weights")
            if resume:
                assert self.wm_optimizer is not None
                self.wm_optimizer.load_state_dict(saved["wm_optimizer"])
        if tuple(saved["encoder_hidden"]) != tuple(self.encoder_hidden):
            raise ValueError("Checkpoint velocity encoder dimensions must match")
        iteration = 0
        if resume:
            if not {"iteration", "actor_optimizer", "critic_optimizers"} <= saved.keys():
                raise ValueError(
                    "Checkpoint has no optimizer state; use training.warm_start_checkpoint"
                )
            iteration = int(saved["iteration"])
            if not 0 < iteration < self.cfg.iterations:
                raise ValueError("algo.iterations must exceed the checkpoint's saved iteration")
        self.policy.motion_policy.load_state_dict(saved["pi"])
        self.policy.velocity_encoder.load_state_dict(saved["encoder"])
        if (
            self.frozen_motion_hash is not None
            and module_hash(self.policy.motion_policy) != self.frozen_motion_hash
        ):
            raise ValueError("Checkpoint Motion policy differs from the frozen pretrained policy")
        for critic, state in zip(self.critics, saved["critics"], strict=True):
            critic.load_state_dict(state)
        if has_amp:
            assert self.amp is not None
            self.amp.discriminator.load_state_dict(saved["amp"])
            if resume:
                assert self.amp_optimizer is not None and self.amp_rng is not None
                self.amp_optimizer.load_state_dict(saved["amp_optimizer"])
                self.amp_rng.set_state(saved["amp_rng"])
        if resume:
            self.policy_optimizer.load_state_dict(saved["actor_optimizer"])
            for opt, state in zip(self.critic_optimizers, saved["critic_optimizers"], strict=True):
                opt.load_state_dict(state)
        return iteration

    def train(
        self,
        log_dir: Path,
        *,
        checkpoint_interval: int = 500,
        resume: Path | None = None,
        warm_start: Path | None = None,
    ) -> dict[str, Any]:
        if checkpoint_interval < 0:
            raise ValueError("checkpoint_interval must be nonnegative (0 saves only last.pt)")
        if resume is not None and warm_start is not None:
            raise ValueError("Choose either resume or warm start")
        start_iteration = 0
        if resume is not None:
            start_iteration = self.load_checkpoint(resume, resume=True)
        elif warm_start is not None:
            self.load_checkpoint(warm_start, resume=False)
        blocks: dict[str, nn.Module] = {
            "motion_encoder": self.policy.motion_policy.enc,
            "decoder": self.policy.motion_policy.dec,
            "velocity_encoder": self.policy.velocity_encoder,
            "motion_critic": self.critics[0].net,
            "velocity_critic": self.critics[1].net,
        }
        if self.amp is not None:
            blocks["amp_discriminator"] = self.amp.discriminator
        before = {name: module_hash(module) for name, module in blocks.items()}
        teacher = self.teacher_policy
        teacher_hash = module_hash(teacher) if teacher is not None else None
        logger = logging.getLogger(__name__)
        logger.info("Collecting replay warmup: %d steps per environment", self.cfg.warmup_steps)
        self.collect(self.cfg.warmup_steps)
        with (
            (log_dir / "train.jsonl").open("x", encoding="utf-8") as stream,
            SummaryWriter(str(log_dir / "tensorboard"), flush_secs=5) as writer,
        ):
            for iteration in range(start_iteration + 1, self.cfg.iterations + 1):
                self.collect(self.collect_steps)
                wm_metrics = (
                    {"wm_loss": self._fit_world_model()} if self.wm_optimizer is not None else {}
                )
                amp_metrics = self._fit_amp() if self.amp is not None else {}
                motion = None if self.freeze_motion else self._sample(0)[0]
                velocity, data = self._sample(1)
                command = VelocityCommand(
                    data["cmd"], data["source"], data["remaining"], data.get("heading")
                )
                motion_metrics = {}
                if motion is None:
                    velocity_rollout = self.velocity_policy_update(velocity, command)
                else:
                    motion_rollout, velocity_rollout = self.policy_update(motion, velocity, command)
                    motion_metrics = {
                        "motion_actor_loss": float(motion_rollout.task_loss.detach()),
                        "motion_critic_loss": self._fit_critic(0, motion_rollout),
                    }
                metrics = {
                    "iteration": iteration,
                    "velocity_actor_loss": float(velocity_rollout.task_loss.detach()),
                    "velocity_critic_loss": self._fit_critic(1, velocity_rollout),
                    **motion_metrics,
                    **wm_metrics,
                    **amp_metrics,
                }
                style = velocity_rollout.style_rewards
                if velocity_rollout.teacher_mse is not None:
                    assert velocity_rollout.teacher_windows is not None
                    metrics["teacher_action_mse"] = float(velocity_rollout.teacher_mse.detach())
                    metrics["teacher_valid_windows"] = int(velocity_rollout.teacher_windows)
                if style is not None:
                    metrics["amp_style_reward"] = float(style.mean())
                stream.write(json.dumps(metrics, allow_nan=False) + "\n")
                stream.flush()
                for tag, value in metrics.items():
                    if tag != "iteration":
                        writer.add_scalar(tag, value, iteration)
                if (
                    iteration == start_iteration + 1
                    or iteration == self.cfg.iterations
                    or iteration % max(1, self.cfg.log_every) == 0
                ):
                    logger.info(
                        "Update %d/%d: %s",
                        iteration,
                        self.cfg.iterations,
                        json.dumps(metrics, allow_nan=False),
                    )
                if checkpoint_interval and iteration % checkpoint_interval == 0:
                    self.save_checkpoint(log_dir / f"ckpt_{iteration:06d}.pt", iteration)
                    logger.info("Saved checkpoint at update %d", iteration)
        self.save_checkpoint(log_dir / "last.pt", self.cfg.iterations)
        summary = {
            "method": self.method,
            "freeze_motion": self.freeze_motion,
            "motion_policy_unchanged": (
                module_hash(self.policy.motion_policy) == self.frozen_motion_hash
                if self.frozen_motion_hash is not None
                else None
            ),
            "actor_updates": self.cfg.iterations - start_iteration,
            "start_iteration": start_iteration,
            "final_iteration": self.cfg.iterations,
            "motion_steps": self.steps[0],
            "velocity_steps": self.steps[1],
            "amp": self.amp is not None,
            "amp_weight": self.cfg.amp_weight,
            "world_model_unchanged": module_hash(self.wm) == self.wm_hash,
            "parameters_changed": {
                name: module_hash(module) != before[name] for name, module in blocks.items()
            },
        }
        if teacher is not None:
            summary["teacher_policy_unchanged"] = module_hash(teacher) == teacher_hash
        (log_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        return summary
