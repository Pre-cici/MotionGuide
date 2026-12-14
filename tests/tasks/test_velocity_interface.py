"""Focused tests for the repository-compatible velocity interface."""

from __future__ import annotations

from typing import Any, cast

import torch

from unisupermimic.rl.algos.supermimic.multi_interface_learner import alignment_loss
from unisupermimic.rl.algos.supermimic.networks import MultiInterfacePolicy, Policy, run_mlp
from unisupermimic.rl.algos.supermimic.replay import VelocityReplay
from unisupermimic.tasks.velocity_tracking.g1.supermimic.commands import (
    advance_commands,
    sample_commands,
)
from unisupermimic.tasks.velocity_tracking.g1.supermimic.mdp import (
    VelocityMDP,
    heading_velocity,
)


def test_command_schedule_holds_uniform_and_advances_reference() -> None:
    reference = torch.tensor([[1.0, 0.0, 0.0], [1.1, 0.0, 0.1], [1.2, 0.0, 0.2]])
    low, high = torch.tensor([-1.5, -1.32, -3.35]), torch.tensor([2.0, 1.32, 3.35])
    generator = torch.Generator().manual_seed(4)
    frames = torch.tensor([0, 1])
    command, source = sample_commands(frames, reference, low, high, 1.0, generator)
    assert source.all()
    assert torch.allclose(command, reference[frames])
    held, source, remaining = advance_commands(
        command,
        source,
        torch.tensor([2, 2]),
        torch.tensor([1, 2]),
        reference,
        low,
        high,
        2,
        1.0,
        generator,
    )
    assert (remaining >= 1).all()
    # With a reference source the per-step command never lags the reference frame.
    assert torch.allclose(held, reference[torch.tensor([1, 2])])
    uniform, source = sample_commands(frames, reference, low, high, 0.0, generator)
    assert not source.any()
    assert ((uniform >= low) & (uniform <= high)).all()
    unchanged, source, remaining = advance_commands(
        uniform,
        source,
        torch.tensor([2, 2]),
        torch.tensor([1, 2]),
        reference,
        low,
        high,
        2,
        0.0,
        generator,
    )
    assert not source.any() and torch.equal(unchanged, uniform)
    assert torch.equal(remaining, torch.tensor([1, 1]))


def test_heading_velocity_rotates_into_yaw_frame() -> None:
    rotation = torch.tensor([[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]])
    state = (
        torch.zeros(1, 3),
        rotation,
        torch.tensor([[1.0, 0.0, 0.0]]),
        torch.tensor([[0.0, 0.0, 0.7]]),
        torch.zeros(1, 29),
        torch.zeros(1, 29),
    )
    velocity = heading_velocity(state)
    assert torch.allclose(velocity, torch.tensor([[0.0, -1.0, 0.7]]), atol=1e-6)


def test_velocity_encoder_learns_while_source_decoder_stays_frozen() -> None:
    motion = Policy(obs_dim=4, goal_dim=2, hist=2, z_dim=3, num_joints=2, hidden=(8,))
    policy = MultiInterfacePolicy(motion.requires_grad_(False), hidden=(8,))
    history = torch.randn(5, 2, 4)
    command = torch.randn(5, 3)
    loss = policy.forward_velocity(history, command).square().mean()
    loss.backward()
    assert all(parameter.grad is None for parameter in motion.dec.parameters())
    assert any(
        parameter.grad is not None and parameter.grad.abs().sum() > 0
        for parameter in policy.velocity_encoder.parameters()
    )


def test_shared_policy_preserves_both_forwards_and_motion_checkpoint_keys() -> None:
    motion = Policy(obs_dim=4, goal_dim=2, hist=2, z_dim=3, num_joints=2, hidden=(8,))
    motion_keys = set(motion.state_dict())
    policy = MultiInterfacePolicy(motion, hidden=(8,))
    history, goal, command = torch.randn(5, 2, 4), torch.randn(5, 2), torch.randn(5, 3)
    features = motion.obs_norm(history).flatten(-2)
    motion_latent = torch.tanh(run_mlp(motion.enc, motion.goal_norm(goal)))
    velocity_latent = torch.tanh(
        run_mlp(policy.velocity_encoder, torch.cat((command / policy.command_scale, features), -1))
    )
    assert policy.motion_policy is motion
    assert set(policy.motion_policy.state_dict()) == motion_keys
    for output, latent in (
        (policy.forward_motion(history, goal), motion_latent),
        (policy.forward_velocity(history, command), velocity_latent),
    ):
        torch.testing.assert_close(
            output, run_mlp(motion.dec, torch.cat((latent, features), -1)), atol=0, rtol=0
        )


def test_alignment_masks_steps_and_stops_teacher_gradient() -> None:
    student = torch.randn(3, 4, 2, requires_grad=True)
    teacher = torch.randn(3, 4, 2, requires_grad=True)
    loss = alignment_loss(student, teacher, torch.tensor([[True] * 4, [False] * 4, [True] * 4]))
    loss.backward()
    assert student.grad is not None and student.grad[1].abs().sum() == 0
    assert teacher.grad is None


def test_velocity_replay_exposes_command_metadata() -> None:
    replay = VelocityReplay(4, 2, "cpu")
    for _ in range(4):
        replay.add(
            {
                "s": torch.zeros(71),
                "s1": torch.zeros(71),
                "a": torch.zeros(29),
                "a_prev": torch.zeros(29),
                "xi": torch.zeros(33),
                "r": torch.tensor(0.0),
                "f": torch.tensor(0),
                "ep_step": torch.tensor(0),
                "done": torch.tensor(False),
                "cmd": torch.ones(3),
                "cmd_next": torch.ones(3),
                "source": torch.tensor(True),
                "remaining": torch.tensor(3),
                "term": torch.tensor(False),
                "truncated": torch.tensor(False),
            }
        )
    start, history = replay.sample_starts(2, 2)
    assert set(("cmd", "source", "remaining")) <= start.keys()
    assert history["cmd"].shape == (2, 2, 3)


def test_velocity_termination_thresholds() -> None:
    good = (
        torch.tensor([[0.0, 0.0, 0.8]]),
        torch.eye(3).unsqueeze(0),
        torch.zeros(1, 3),
        torch.zeros(1, 3),
        torch.zeros(1, 29),
        torch.zeros(1, 29),
    )
    low = (
        torch.tensor([[0.0, 0.0, 0.3]]),
        torch.eye(3).unsqueeze(0),
        torch.zeros(1, 3),
        torch.zeros(1, 3),
        torch.zeros(1, 29),
        torch.zeros(1, 29),
    )
    assert not VelocityMDP.termination(good).any()
    assert VelocityMDP.termination(low).all()


class _FakeKinematics:
    body_names = ("pelvis", "torso_link")

    @staticmethod
    def forward(p, rotation, lin, ang, q, qd, all_bodies=False):
        del q, qd, all_bodies
        count = p.shape[0]
        positions = torch.zeros(count, 2, 3, device=p.device)
        rotations = torch.eye(3, device=p.device).expand(count, 2, 3, 3).clone()
        linear = torch.zeros_like(positions)
        angular = torch.zeros_like(positions)
        return positions, rotations, linear, angular


def _fake_base():
    from types import SimpleNamespace

    return SimpleNamespace(
        kin=_FakeKinematics(),
        default_q=torch.zeros(29),
        soft_lo=torch.full((29,), -1.0),
        soft_hi=torch.full((29,), 1.0),
    )


def test_velocity_reward_is_ideal_at_command_and_dt_weighted_once() -> None:
    mdp = VelocityMDP(cast(Any, _fake_base()))
    state = (
        torch.tensor([[0.0, 0.0, 0.8]]),
        torch.eye(3).unsqueeze(0),
        torch.tensor([[0.5, 0.0, 0.0]]),
        torch.tensor([[0.0, 0.0, 0.2]]),
        torch.zeros(1, 29),
        torch.zeros(1, 29),
    )
    reward = mdp.reward(
        state, torch.tensor([[0.5, 0.0, 0.2]]), torch.zeros(1, 29), torch.zeros(1, 29)
    )
    assert torch.allclose(reward, torch.tensor([mdp.max_step_reward]))


def test_command_aware_reward_gates_stance_and_translation_by_command() -> None:
    mdp = VelocityMDP(cast(Any, _fake_base()), reward_profile="command_aware")
    command = torch.tensor([[0.0, 0, 0], [0.7, 0, 0], [0.0, 0, 0.7], [0.7, 0, 0.7]])
    action = torch.zeros(4, 29)
    action[:, 0] = 0.5
    q = action.clone().requires_grad_()
    v = torch.cat((command[:, :2], torch.zeros(4, 1)), -1).requires_grad_()
    w = torch.cat((torch.zeros(4, 2), command[:, 2:]), -1)
    state = (torch.zeros(4, 3), torch.eye(3).expand(4, 3, 3), v, w, q, torch.zeros_like(q))
    previous = torch.zeros_like(action)
    terms = mdp.reward_terms(state, command, action, previous)
    torch.testing.assert_close(terms["linear"], torch.tensor([2.0, 3.0, 2.0, 2.0]))
    torch.testing.assert_close(terms["yaw"], torch.tensor([2.0, 1.0, 2.0, 2.0]))
    torch.testing.assert_close(terms["action_rate"], torch.tensor([-0.075, -0.025, -0.025, -0.025]))
    torch.testing.assert_close(terms["stand_pose"], torch.tensor([-0.25, 0.0, 0.0, 0.0]))
    # At half speed the linear term must still push the robot toward the command.
    reward = mdp.reward((state[0], state[1], v * 0.5, *state[3:]), command, action, previous)
    dq, dv = torch.autograd.grad(reward.sum(), (q, v))
    assert dq[0, 0] < 0 and torch.count_nonzero(dq[1:]) == 0
    assert dv[1, 0] > 0


def test_upright_observation_tail_is_identity_relative_rotation() -> None:
    mdp = VelocityMDP(cast(Any, _fake_base()))
    state = (
        torch.zeros(1, 3),
        torch.eye(3).unsqueeze(0),
        torch.zeros(1, 3),
        torch.zeros(1, 3),
        torch.zeros(1, 29),
        torch.zeros(1, 29),
    )
    obs = mdp.obs(state, torch.zeros(1, 29), torch.zeros(1, 33))
    assert torch.allclose(obs[0, -6:], torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]))
