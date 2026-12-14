"""Reuse G1 physical/reset plumbing with a distinct velocity command lifecycle."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from unilab.base.reset_selectors import resolve_reset_env_ids

from unisupermimic.tasks.motion_tracking.g1.supermimic.manager_terms import (
    SuperMimicCommand,
    SuperMimicCommandCfg,
)

from .commands import advance_commands, sample_commands
from .mdp import VelocityMDP, heading_angle, reference_commands

if TYPE_CHECKING:
    from unilab.managers.types import ManagerBasedRlEnv


@dataclass(kw_only=True)
class VelocityCommandCfg(SuperMimicCommandCfg):
    schema: str = "heading_upright"
    reward_profile: str = "baseline"
    heading_weight: float = 0.0
    command_period: int = 250
    reference_probability: float = 0.5
    command_low: tuple[float, float, float] = (-1.5, -1.32, -3.35)
    command_high: tuple[float, float, float] = (2.0, 1.32, 3.35)

    def build(self, env: ManagerBasedRlEnv) -> VelocityCommand:
        return VelocityCommand(self, env)


class VelocityCommand(SuperMimicCommand):
    def __init__(self, cfg: VelocityCommandCfg, env: ManagerBasedRlEnv):
        if cfg.command_period <= 0 or not 0 <= cfg.reference_probability <= 1:
            raise ValueError("Invalid velocity command period/probability")
        super().__init__(cfg, env)
        self.velocity_mdp = VelocityMDP(
            self.mdp, cfg.schema, cfg.reward_profile, cfg.heading_weight
        )
        self.reference = reference_commands(self.mdp)
        self.low = torch.tensor(cfg.command_low, device=self._device)
        self.high = torch.tensor(cfg.command_high, device=self._device)
        if (
            not torch.isfinite(self.low).all()
            or not torch.isfinite(self.high).all()
            or not (self.low < self.high).all()
        ):
            raise ValueError("Velocity command bounds must be finite and ordered")
        self.velocity = torch.zeros(self.num_envs, 3, device=self._device)
        self.target_heading = torch.zeros_like(self.velocity[:, 0])
        self.source = torch.zeros(self.num_envs, dtype=torch.bool, device=self._device)
        self.remaining = torch.full_like(self.f, cfg.command_period)
        self.fixed_command: torch.Tensor | None = None
        self.max_episode_steps = cfg.max_episode_steps

    @property
    def command(self) -> torch.Tensor:
        return self.velocity

    @property
    def velocity_cfg(self) -> VelocityCommandCfg:
        return cast(VelocityCommandCfg, self.cfg)

    def observation(self) -> torch.Tensor:
        state = self.state()
        heading = None
        if self.velocity_mdp.heading_weight:
            heading = torch.where(self.ep_step == 0, heading_angle(state[1]), self.target_heading)
        return self.velocity_mdp.obs(state, self.a_prev, self.xi, heading)

    def reset(
        self, env_ids: torch.Tensor | slice | None = None, *, publish_metrics: bool = True
    ) -> dict[str, float]:
        # Uniform reference starts: velocity returns must not update motion curriculum bins.
        result = super().reset(env_ids, publish_metrics=publish_metrics)
        ids = resolve_reset_env_ids(
            env_ids, num_envs=self.num_envs, device=self._device, owner="VelocityCommand.reset"
        )
        self.velocity[ids], self.source[ids] = sample_commands(
            self.f[ids],
            self.reference,
            self.low,
            self.high,
            self.velocity_cfg.reference_probability,
        )
        self.remaining[ids] = self.velocity_cfg.command_period
        if self.fixed_command is not None:
            self.velocity[ids] = self.fixed_command[ids]
            self.source[ids] = False
        return result

    def _update_command(self) -> None:
        end = self.motion.clip_end[self.motion.clip_id[self.f]]
        self.f.copy_(torch.minimum(self.f + 1, end - 1))
        self.ep_step.add_(1)
        self.a_prev.copy_(self._env.action_manager.action)
        cmd, source, remaining = advance_commands(
            self.velocity,
            self.source,
            self.remaining,
            self.f,
            self.reference,
            self.low,
            self.high,
            self.velocity_cfg.command_period,
            self.velocity_cfg.reference_probability,
        )
        self.velocity.copy_(cmd)
        self.source.copy_(source)
        self.remaining.copy_(remaining)
        if self.fixed_command is not None:
            self.velocity.copy_(self.fixed_command.expand_as(self.velocity))
            self.source.zero_()
        self.last_episode_stats = {}


def command_term(env: ManagerBasedRlEnv, command_name: str = "motion") -> VelocityCommand:
    command = env.command_manager.get_term(command_name)
    if not isinstance(command, VelocityCommand):
        raise TypeError("Expected VelocityCommand")
    return cast(VelocityCommand, command)


def velocity_reward(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    command = command_term(env, command_name)
    return command.velocity_mdp.reward(
        command.state(),
        command.velocity,
        env.action_manager.action,
        command.a_prev,
        command.target_heading if command.velocity_mdp.heading_weight else None,
    )


def velocity_termination(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    command = command_term(env, command_name)
    return command.velocity_mdp.termination(command.state())


def velocity_clip_end(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    command = command_term(env, command_name)
    end = command.motion.clip_end[command.motion.clip_id[command.f]]
    return command.source & (command.f + 1 >= end)
