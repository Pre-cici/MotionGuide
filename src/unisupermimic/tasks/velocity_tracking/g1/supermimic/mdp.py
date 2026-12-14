"""99D observation adapter and differentiable velocity reward heads."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from unisupermimic.rl.algos.supermimic.geometry import (
    invariant_features,
    mat_to_6d,
    matvec,
    yaw_mat,
)
from unisupermimic.rl.contracts.supermimic import State
from unisupermimic.tasks.motion_tracking.g1.supermimic.mdp import MDP
from unisupermimic.tasks.motion_tracking.g1.supermimic.motion import CONTROL_DT


def heading_velocity(state: State) -> torch.Tensor:
    linear = matvec(yaw_mat(state[1]).transpose(-1, -2), state[2])
    return torch.cat((linear[..., :2], state[3][..., 2:3]), -1)


def heading_angle(rotation: torch.Tensor) -> torch.Tensor:
    return torch.atan2(rotation[..., 1, 0], rotation[..., 0, 0])


def advance_heading(heading: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
    return heading + CONTROL_DT * command[..., 2]


class VelocityMDP:
    """Keep the source motion MDP for geometry/context, not for velocity goals."""

    max_step_reward = 4 * CONTROL_DT

    def __init__(
        self,
        motion_mdp: MDP,
        schema: str = "heading_upright",
        reward_profile: str = "baseline",
        heading_weight: float = 0.0,
    ):
        if schema not in ("heading_upright", "identity"):
            raise ValueError(f"Unknown velocity observation schema: {schema}")
        if reward_profile not in ("baseline", "command_aware"):
            raise ValueError(f"Unknown velocity reward profile: {reward_profile}")
        self.base = motion_mdp
        self.schema = schema
        self.reward_profile = reward_profile
        self.heading_weight = heading_weight
        self.torso = motion_mdp.kin.body_names.index("torso_link")
        self.command_scale = motion_mdp.default_q.new_tensor([2.0, 1.32, 3.35])

    def to(self, device: str | torch.device) -> VelocityMDP:
        return VelocityMDP(
            self.base.to(device), self.schema, self.reward_profile, self.heading_weight
        )

    def obs(
        self,
        state: State,
        previous: torch.Tensor,
        context: torch.Tensor,
        heading: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _, rotation, _, angular, q, qd = state
        relative = rotation.transpose(-1, -2) @ yaw_mat(rotation)
        if self.schema == "identity":
            relative = torch.eye(3, device=q.device).expand_as(relative)
        if heading is not None:
            c, s = heading.cos(), heading.sin()
            z, o = torch.zeros_like(c), torch.ones_like(c)
            target = torch.stack((c, -s, z, s, c, z, z, z, o), -1).reshape_as(rotation)
            relative = rotation.transpose(-1, -2) @ target
        return torch.cat(
            (
                q - self.base.default_q - context[..., 1:30],
                qd,
                matvec(rotation.transpose(-1, -2), angular),
                -rotation[..., 2, :],
                previous,
                mat_to_6d(relative),
            ),
            -1,
        )

    def reward_terms(
        self,
        state: State,
        command: torch.Tensor,
        action: torch.Tensor,
        previous: torch.Tensor,
        heading: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        velocity = heading_velocity(state)
        _, rotations, _, angular = self.base.kin.forward(*state, all_bodies=True)
        heading_t = yaw_mat(state[1]).transpose(-1, -2)
        torso_z = matvec(heading_t, rotations[..., self.torso, :, 2])
        torso_w = matvec(heading_t, angular[..., self.torso, :])
        q = state[4]
        action_rate = (action - previous).square().sum(-1)
        terms = {
            "linear": 2 * torch.exp(-((velocity[..., :2] - command[..., :2]) ** 2).sum(-1) / 0.25),
            "yaw": 2 * torch.exp(-((velocity[..., 2] - command[..., 2]) ** 2) / 0.5),
            "action_rate": -0.3 * action_rate,
            "joint_limit": -2
            * (F.relu(q - self.base.soft_hi) + F.relu(self.base.soft_lo - q)).sum(-1),
            "lean": -4 * torso_z[..., 1] ** 2,
            "angular": -0.05 * (torso_w[..., :2] ** 2).sum(-1),
        }
        if self.reward_profile == "command_aware":
            planar = command[..., :2].norm(dim=-1)
            yaw = command[..., 2].abs()
            standing = planar + yaw <= 0.1
            translating = (planar > 0.1) & (yaw <= 0.1)
            # Prioritize translation for near-straight commands without raising
            # the total possible tracking reward (3 + 1 instead of 2 + 2).
            terms["linear"] = torch.where(translating, 1.5 * terms["linear"], terms["linear"])
            terms["yaw"] = torch.where(translating, 0.5 * terms["yaw"], terms["yaw"])
            terms["action_rate"] = torch.where(standing, terms["action_rate"], -0.1 * action_rate)
            # Unitree-style quiet stance; uses predicted joints, not simulator contacts.
            pose_error = (q - self.base.default_q).square().sum(-1)
            terms["stand_pose"] = torch.where(standing, -pose_error, 0.0)
        if heading is not None:
            error = heading - heading_angle(state[1])
            terms["heading"] = -self.heading_weight * (1.0 - error.cos())
        return terms

    def reward(
        self,
        state: State,
        command: torch.Tensor,
        action: torch.Tensor,
        previous: torch.Tensor,
        heading: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return (
            torch.stack(
                list(self.reward_terms(state, command, action, previous, heading).values())
            ).sum(0)
            * CONTROL_DT
        )

    @staticmethod
    def termination(state: State) -> torch.Tensor:
        return (state[0][..., 2] < 0.35) | (state[1][..., 2, 2] < 0.3)

    @staticmethod
    def soft_termination(state: State) -> torch.Tensor:
        return 1 - torch.sigmoid((state[0][..., 2] - 0.35) / 0.02) * torch.sigmoid(
            (state[1][..., 2, 2] - 0.3) / 0.04
        )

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
    ) -> torch.Tensor:
        goal = self.base.goal(frames, goal_frames)
        features = torch.cat(
            (
                invariant_features(state),
                previous,
                self.base.normalize_context(context),
                command / self.command_scale,
                source.float().unsqueeze(-1),
                remaining.float().unsqueeze(-1) / period,
                torch.where(source.unsqueeze(-1), goal, 0.0),
            ),
            -1,
        )
        if heading is not None:
            error = heading - heading_angle(state[1])
            features = torch.cat(
                (features, error.sin().unsqueeze(-1), error.cos().unsqueeze(-1)), -1
            )
        return features


def reference_commands(mdp: MDP) -> torch.Tensor:
    """Centered 25-control-frame mean, padded per clip without crossing boundaries."""
    motion = mdp.motion
    frames = torch.arange(motion.num_frames, device=mdp.default_q.device)
    velocities = heading_velocity(motion.ref_state(frames))
    result = torch.empty_like(velocities)
    for start, end in zip(motion.clip_start.tolist(), motion.clip_end.tolist(), strict=True):
        data = velocities[start : end + 1].T.unsqueeze(0)
        result[start : end + 1] = F.avg_pool1d(
            F.pad(data, (12, 12), mode="replicate"), 25, stride=1
        )[0].T
    return result
