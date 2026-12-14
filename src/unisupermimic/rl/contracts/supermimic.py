# Modified for MotionGuide. See NOTICE.
"""Task contracts for Motion Tracking and Velocity Command training."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import torch

State = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]

MOTION_STATE_KEY = "motion_state"
MOTION_TRANSITION_KEY = "motion_transition"
VELOCITY_STATE_KEY = "velocity_state"
VELOCITY_TRANSITION_KEY = "velocity_transition"


@runtime_checkable
class MotionMdpProtocol(Protocol):
    """Differentiable task functions for tracking reference motion."""

    num_joints: int
    context_dim: int
    obs_dim: int
    goal_frame_dim: int
    max_step_reward: float

    def obs(
        self,
        state: State,
        previous_action: torch.Tensor,
        context: torch.Tensor,
        frames: torch.Tensor,
    ) -> torch.Tensor: ...

    def add_noise(self, obs: torch.Tensor) -> torch.Tensor: ...

    def goal(self, frames: torch.Tensor, num_frames: int) -> torch.Tensor: ...

    def reward(
        self,
        state: State,
        frames: torch.Tensor,
        action: torch.Tensor,
        previous_action: torch.Tensor,
    ) -> torch.Tensor: ...

    def soft_termination(self, state: State, frames: torch.Tensor) -> torch.Tensor: ...

    def critic_features(
        self,
        state: State,
        frames: torch.Tensor,
        normalized_context: torch.Tensor,
    ) -> torch.Tensor: ...

    def normalize_context(self, context: torch.Tensor) -> torch.Tensor: ...

    def valid_imagination_start(self, frames: torch.Tensor, horizon: int) -> torch.Tensor: ...

    def to(self, device: str | torch.device) -> MotionMdpProtocol:
        """Return a copy on ``device`` for learner-side use off the env device."""
        ...


class VelocityMdpProtocol(Protocol):
    """Task functions for tracking a velocity command instead of reference frames."""

    reward_profile: str
    heading_weight: float
    # The Motion task backing geometry, context and kinematics; typed loosely to avoid a
    # contracts -> task import cycle.
    base: Any

    def obs(
        self,
        state: State,
        previous: torch.Tensor,
        context: torch.Tensor,
        heading: torch.Tensor | None = None,
    ) -> torch.Tensor: ...

    def reward(
        self,
        state: State,
        command: torch.Tensor,
        action: torch.Tensor,
        previous: torch.Tensor,
        heading: torch.Tensor | None = None,
    ) -> torch.Tensor: ...

    def soft_termination(self, state: State) -> torch.Tensor: ...

    def critic_features(
        self,
        state: State,
        previous: torch.Tensor,
        context: torch.Tensor,
        command: torch.Tensor,
        source: torch.Tensor,
        remaining: torch.Tensor,
        frames: torch.Tensor,
        goal_frames: int,
        period: int,
        heading: torch.Tensor | None = None,
    ) -> torch.Tensor: ...


@runtime_checkable
class SupportsMotionMdpProtocol(Protocol):
    """Environment exposing its Motion Tracking MDP."""

    @property
    def motion_mdp(self) -> MotionMdpProtocol: ...


def get_motion_mdp(env: Any) -> MotionMdpProtocol:
    """Return the injected task MDP, failing closed for unsupported envs."""
    if not isinstance(env, SupportsMotionMdpProtocol):
        raise TypeError(f"{type(env).__name__} does not provide the Motion Tracking MDP contract")
    return env.motion_mdp


__all__ = [
    "MOTION_STATE_KEY",
    "MOTION_TRANSITION_KEY",
    "State",
    "MotionMdpProtocol",
    "SupportsMotionMdpProtocol",
    "VELOCITY_STATE_KEY",
    "VELOCITY_TRANSITION_KEY",
    "VelocityMdpProtocol",
    "get_motion_mdp",
]
