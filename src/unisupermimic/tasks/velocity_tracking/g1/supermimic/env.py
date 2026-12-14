"""Velocity-specific snapshots around the shared G1 Manager reset boundary."""

from __future__ import annotations

from typing import cast

import torch
from unilab.base.torch_env import TorchEnvState
from unilab.envs.manager_based_rl_env import ManagerBasedRlEnvCfg

from unisupermimic.rl.algos.supermimic.geometry import unflatten_state
from unisupermimic.rl.contracts.supermimic import (
    MOTION_STATE_KEY,
    MOTION_TRANSITION_KEY,
    VELOCITY_STATE_KEY,
    VELOCITY_TRANSITION_KEY,
)
from unisupermimic.tasks.motion_tracking.g1.supermimic.env import (
    SuperMimicManagerBasedRlEnv,
    make_supermimic_env,
)

from .manager_terms import VelocityCommand
from .mdp import advance_heading, heading_angle


class VelocityEnv(SuperMimicManagerBasedRlEnv):
    @property
    def velocity_command(self) -> VelocityCommand:
        command = self._supermimic_command
        if not isinstance(command, VelocityCommand):
            raise TypeError("VelocityEnv requires VelocityCommand")
        return command

    def _current_info(self) -> dict[str, torch.Tensor]:
        result = super()._current_info()
        command = self.velocity_command
        heading = heading_angle(unflatten_state(result["s"])[1])
        result.update(
            cmd=command.velocity.detach().clone(),
            source=command.source.clone(),
            remaining=command.remaining.clone(),
            heading=torch.where(command.ep_step == 0, heading, command.target_heading),
        )
        return result

    def apply_action(self, actions: torch.Tensor, state: TorchEnvState) -> torch.Tensor:
        self._velocity_pre = self._current_info()
        command = self.velocity_command
        applied = command.velocity if command.fixed_command is None else command.fixed_command
        command.target_heading.copy_(advance_heading(self._velocity_pre["heading"], applied))
        return super().apply_action(actions, state)

    def _update_state_in_read_phase(self, state: TorchEnvState) -> TorchEnvState:
        updated = super()._update_state_in_read_phase(state)
        current = updated.info[MOTION_STATE_KEY]
        transition = dict(updated.info[MOTION_TRANSITION_KEY])
        transition.update(
            {key: self._velocity_pre[key] for key in ("cmd", "source", "remaining", "heading")}
        )
        transition["cmd_next"] = current["cmd"].clone()
        transition["truncated"] = updated.truncated.detach().clone()
        updated.info[VELOCITY_TRANSITION_KEY] = transition
        updated.info[VELOCITY_STATE_KEY] = current
        return updated

    def reset(self, env_ids=None, *, seed=None, options=None):
        obs, info = super().reset(env_ids, seed=seed, options=options)
        assert self._state is not None
        info[VELOCITY_STATE_KEY] = self._state.info[MOTION_STATE_KEY]
        self._state.info[VELOCITY_STATE_KEY] = info[VELOCITY_STATE_KEY]
        return obs, info


def make_velocity_env(
    cfg: ManagerBasedRlEnvCfg, num_envs: int = 1, backend_type: str = "mjwarp"
) -> VelocityEnv:
    return cast(
        VelocityEnv, make_supermimic_env(cfg, num_envs, backend_type, env_class=VelocityEnv)
    )
