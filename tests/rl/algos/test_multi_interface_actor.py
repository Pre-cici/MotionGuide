"""Gradient and optimizer checks on the G1 world-model actor objectives."""

from __future__ import annotations

import csv
import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from unisupermimic.rl.algos.supermimic.amp import AmpDiscriminator, AmpPrior, load_amp_demos
from unisupermimic.rl.algos.supermimic.geometry import mat_to_6d, matvec, so3_exp
from unisupermimic.rl.algos.supermimic.multi_interface_learner import (
    ActorStart,
    CommandSchedule,
    Method,
    MultiInterfaceLearner,
    ValueHead,
    VelocityCommand,
)
from unisupermimic.rl.algos.supermimic.networks import Critic, Policy, WorldModel
from unisupermimic.scripts.train_velocity_command import main as train_velocity_command
from unisupermimic.tasks.motion_tracking.g1.supermimic.kinematics import G1Kinematics
from unisupermimic.tasks.motion_tracking.g1.supermimic.mdp import MDP
from unisupermimic.tasks.motion_tracking.g1.supermimic.motion import (
    CONTROL_DT,
    MotionLib,
    predicted_teacher_action,
)
from unisupermimic.tasks.motion_tracking.g1.supermimic.robot import default_joint_pos_list
from unisupermimic.tasks.velocity_tracking.g1.supermimic.commands import advance_commands
from unisupermimic.tasks.velocity_tracking.g1.supermimic.mdp import VelocityMDP, reference_commands

MJCF = Path(__file__).resolve().parents[3] / "src/unisupermimic/assets/robots/g1/supermimic.xml"


@dataclass(frozen=True)
class ActorCase:
    actor: MultiInterfaceLearner
    motion_start: ActorStart
    velocity_start: ActorStart
    command: VelocityCommand


@pytest.fixture(scope="module")
def g1_mdp(tmp_path_factory: pytest.TempPathFactory) -> MDP:
    path = tmp_path_factory.mktemp("multi_interface") / "reference.csv"
    defaults = default_joint_pos_list()
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        for frame in range(30):
            joints = [angle + 0.001 * frame for angle in defaults]
            writer.writerow((0.03 * frame, 0.005 * frame, 0.78, 0, 0, 0, 1, *joints))
    kin = G1Kinematics(str(MJCF), "cpu")
    return MDP(kin, MotionLib([str(path)], kin, "cpu"), torch.tensor(defaults))


@pytest.fixture
def actors(g1_mdp: MDP, request: pytest.FixtureRequest) -> dict[Method, ActorCase]:
    motion = g1_mdp
    velocity = VelocityMDP(motion)
    frames = torch.tensor([3, 7, 11])
    state = motion.motion.ref_state(frames)
    context = torch.zeros(len(frames), motion.context_dim)
    previous = torch.full((len(frames), motion.num_joints), 0.17)
    motion_obs = motion.obs(state, previous, context, frames)
    velocity_obs = velocity.obs(state, previous, context)
    motion_start = ActorStart(state, motion_obs[:, None].repeat(1, 2, 1), previous, context, frames)
    velocity_start = ActorStart(
        state, velocity_obs[:, None].repeat(1, 2, 1), previous, context, frames
    )
    reference = reference_commands(motion)
    reference_mask = torch.tensor([True, False, True])
    command = VelocityCommand(
        torch.where(reference_mask[:, None], reference[frames], torch.tensor([0.2, -0.4, 0.1])),
        reference_mask,
        torch.tensor([2, 1, 3]),  # Exercise resampling as well as held commands.
    )
    low, high = torch.tensor([-1.5, -1.32, -3.35]), torch.tensor([2.0, 1.32, 3.35])

    def advance(current, next_frames, generator):
        return VelocityCommand(
            *advance_commands(
                current.value,
                current.reference,
                current.remaining,
                next_frames,
                reference,
                low,
                high,
                250,
                0.5,
                generator,
            )
        )

    goal = motion.goal(frames, 2)
    motion_dim = motion.critic_features(state, frames, motion.normalize_context(context)).shape[-1]
    velocity_dim = velocity.critic_features(
        state,
        previous,
        context,
        command.value,
        command.reference,
        command.remaining,
        frames,
        2,
        250,
    ).shape[-1]
    result: dict[Method, ActorCase] = {}
    methods: tuple[Method, ...] = ("distillation", "rl", "joint_rl")
    with torch.random.fork_rng(devices=[]):
        for method in methods:
            torch.random.default_generator.manual_seed(324)
            actor = MultiInterfaceLearner.__new__(MultiInterfaceLearner)
            actor._init_policy_updates(
                method,
                Policy(motion.obs_dim, goal.shape[-1], hist=2, hidden=(16,)),
                WorldModel(hidden=(16,)),
                motion,
                velocity,
                ValueHead(Critic(motion_dim + goal.shape[-1], (16,))),
                ValueHead(Critic(velocity_dim, (16,))),
                CommandSchedule(reference, advance),
                horizon=3,
                goal_frames=2,
                gamma=0.99,
                lr=2e-4,
                encoder_hidden=(16,),
                teacher_weight=0.1 if method == "rl" and hasattr(request, "param") else 0.0,
                freeze_motion=method == "rl" and getattr(request, "param", None) == "frozen",
            )
            result[method] = ActorCase(actor, motion_start, velocity_start, command)
    return result


def test_teacher_from_reference_reconstructs_motion_action(actors):
    case = actors["rl"]
    start, actor = case.motion_start, case.actor
    lib = actor.motion.motion
    future = [lib.ref_state(start.frames + k) for k in (1, 2)]
    predicted = predicted_teacher_action(
        actor.policy.motion_policy, case.velocity_start.history, start.state, future
    )
    expected = actor.policy.forward_motion(start.history, actor.motion.goal(start.frames, 2))
    torch.testing.assert_close(predicted, expected)
    assert not predicted.requires_grad


def test_teacher_goal_is_heading_invariant_and_uses_future_body_velocities(actors):
    case = actors["rl"]
    actor, start = case.actor, case.velocity_start
    frames = start.frames
    lib = actor.motion.motion
    yaw = so3_exp(torch.tensor([[0.0, 0.0, 0.8]]).expand(len(frames), -1))
    offset = torch.tensor([2.0, -3.0, 0.0])

    def transform(state):
        p, r, v, w, q, qd = state
        return matvec(yaw, p) + offset, yaw @ r, matvec(yaw, v), matvec(yaw, w), q, qd

    anchor = transform(lib.ref_state(frames))
    future = [transform(lib.ref_state(frames + k)) for k in (1, 2)]
    # Add tilt and world-frame velocities: future velocities must use the full R^T, not yaw.
    tilt = so3_exp(torch.tensor([[0.25, -0.15, 0.0]]).expand(len(frames), -1))
    p, r, _, _, q, qd = future[1]
    future[1] = (p, r @ tilt, torch.ones_like(p), p * 0.1, q, qd)
    captured = {}

    def query(history, goal):
        captured.update(history=history, goal=goal)
        return history[:, -1, :29]

    predicted_teacher_action(query, start.history, anchor, future)
    packed = captured["goal"].reshape(len(frames), 2, -1)
    for i, (p, r, v, w, q, qd) in enumerate(future):
        torch.testing.assert_close(packed[:, i, :3], matvec(yaw.transpose(-1, -2), p - anchor[0]))
        torch.testing.assert_close(packed[:, i, 3:9], mat_to_6d(yaw.transpose(-1, -2) @ r))
        torch.testing.assert_close(packed[:, i, 9:12], matvec(r.transpose(-1, -2), v))
        torch.testing.assert_close(packed[:, i, 12:15], matvec(r.transpose(-1, -2), w))
        torch.testing.assert_close(packed[:, i, 15:44], q)
        torch.testing.assert_close(packed[:, i, 44:], qd * 0.1)
    torch.testing.assert_close(captured["history"][..., :-6], start.history[..., :-6])
    torch.testing.assert_close(
        captured["history"][..., -6:], mat_to_6d(torch.eye(3)).expand_as(start.history[..., -6:])
    )


@pytest.mark.parametrize("actors", ["frozen"], indirect=True)
def test_teacher_windows_exclude_falls_and_targets_are_detached(actors):
    case = actors["rl"]
    actor = case.actor
    deaths = [torch.tensor(x, dtype=torch.float32) for x in ((0, 1, 0), (0, 0, 0), (0, 0, 1))]
    anchors, futures, targets = [], [], []
    actual_query = predicted_teacher_action

    def query(policy, history, anchor, future):
        anchors.append(anchor)
        futures.append(future)
        target = actual_query(policy, history, anchor, future)
        targets.append(target)
        return target

    with (
        patch.object(actor.velocity, "soft_termination", side_effect=deaths),
        patch(
            "unisupermimic.rl.algos.supermimic.multi_interface_learner.predicted_teacher_action",
            side_effect=query,
        ),
    ):
        rollout = actor.velocity_loss(case.velocity_start, case.command, observation_noise=False)
    assert rollout.teacher_windows == 3  # 2 windows lane 0, none lane 1, first only lane 2.
    assert len(targets) == 2
    assert all(not target.requires_grad for target in targets)
    assert all(a is b for a, b in zip(futures[0][0], anchors[1], strict=True))
    assert all(a is b for a, b in zip(anchors[0], case.velocity_start.state, strict=True))
    _checked_step(actor, rollout.teacher_mse, {"velocity"})


@pytest.mark.parametrize("actors", ["frozen", "trainable"], indirect=True)
def test_teacher_supervision_alone_updates_velocity_encoder(actors):
    case = actors["rl"]
    actor = case.actor
    teacher = actor.teacher_policy
    assert teacher is not None and not teacher.training
    assert not any(p.requires_grad for p in teacher.parameters())
    assert (teacher is actor.policy.motion_policy) == actor.freeze_motion
    rollout = actor.velocity_loss(case.velocity_start, case.command, observation_noise=False)
    assert rollout.teacher_windows == 6  # 3 lanes, two complete length-2 windows each
    _checked_step(actor, rollout.teacher_mse, {"velocity"})
    if not actor.freeze_motion:
        before = deepcopy(teacher.state_dict())
        _checked_step(actor, actor.motion_loss(case.motion_start).task_loss, {"motion", "decoder"})
        for key, value in teacher.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)


def _checked_step(actor: MultiInterfaceLearner, loss: torch.Tensor, changed: set[str]) -> None:
    assert torch.isfinite(loss)
    modules: dict[str, nn.Module] = {
        "motion": actor.policy.motion_policy.enc,
        "velocity": actor.policy.velocity_encoder,
        "decoder": actor.policy.motion_policy.dec,
        "wm": actor.wm,
        "motion_critic": actor.motion_value.critic,
        "velocity_critic": actor.velocity_value.critic,
    }
    if actor.amp is not None:
        modules["discriminator"] = actor.amp.discriminator
    before = {name: deepcopy(module.state_dict()) for name, module in modules.items()}
    actor.policy_step(loss)
    for name, module in modules.items():
        gradients = [p.grad for p in module.parameters() if p.grad is not None]
        weights_changed = any(
            not torch.equal(value, before[name][key]) for key, value in module.state_dict().items()
        )
        if name in changed:
            assert gradients and all(torch.isfinite(grad).all() for grad in gradients), name
            assert any(torch.count_nonzero(grad) for grad in gradients), name
            assert weights_changed, name
        else:
            assert not gradients, name  # A zero gradient could still move Adam parameters.
            assert not weights_changed, name


@pytest.fixture
def amp_library(tmp_path: Path) -> tuple[Path, list[dict[str, str | None]]]:
    labels = {"walk": "walk", "run": "run", "stand": "stand", "side": "side_left"}
    clips = [{"file": f"{name}.csv", "label": label} for name, label in labels.items()]
    raw = json.dumps({"clips": clips}).encode()
    (tmp_path / "manifest.json").write_bytes(raw)
    for i, name in enumerate(("walk", "run")):
        with (tmp_path / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            for frame in range(6):
                writer.writerow((10 * i + frame * 0.03, 0, 0.78, 0, 0, 0, 1, *([0] * 29)))
    digest = hashlib.sha256(raw).hexdigest()
    records: list[dict[str, str | None]] = [
        {"file": clip["file"], "manifest_sha256": digest, "decision": "accept"} for clip in clips
    ]
    records.append({**records[-1], "decision": None})
    return tmp_path, records


def _write_reviews(path: Path, records: list[dict[str, str | None]]) -> None:
    (path / "review.jsonl").write_text("\n".join(map(json.dumps, records)), encoding="utf-8")


def test_amp_demo_reviews_and_same_clip_pairs(amp_library, g1_mdp: MDP) -> None:
    path, records = amp_library
    with pytest.raises(FileNotFoundError, match="review log"):
        load_amp_demos(path, g1_mdp.kin, "cpu")
    _write_reviews(path, [{**record, "manifest_sha256": "stale"} for record in records])
    with pytest.raises(ValueError, match="No accepted"):
        load_amp_demos(path, g1_mdp.kin, "cpu")
    _write_reviews(path, records)
    demos = load_amp_demos(path, g1_mdp.kin, "cpu")
    assert len(demos) == demos.motion.num_frames - 2
    assert torch.equal(demos.motion.clip_id[demos.frames], demos.motion.clip_id[demos.next_frames])
    modes = torch.tensor([1, 0, 1, 1, 0])
    state, next_state = demos.sample_like(modes, torch.Generator().manual_seed(17))
    assert torch.equal(state[0][:, 0] > 5, modes.bool())
    assert torch.equal(next_state[0][:, 0] > 5, modes.bool())


@pytest.mark.parametrize("method", ["rl", "joint_rl"])
def test_amp_only_gradients_route_through_frozen_models(
    amp_library, g1_mdp: MDP, actors, method: Method
) -> None:
    path, records = amp_library
    _write_reviews(path, records)
    case = actors[method]
    actor = case.actor
    disc = AmpDiscriminator(hidden=())
    with torch.no_grad():
        # Fresh world models zero-init their output layer; emulate a trained, action-dependent one.
        wm_output = actor.wm.net[-1]
        assert isinstance(wm_output, nn.Linear)
        wm_output.weight[-29, 0] = 0.2
        linear = disc.net[0]
        assert isinstance(linear, nn.Linear)
        linear.weight.zero_()
        linear.weight[0, -2 - 29] = 0.01  # Next-state joint velocity.
        linear.bias.zero_()
        disc.norm.count.fill_(1)
    actor.amp = AmpPrior(disc, load_amp_demos(path, g1_mdp.kin, "cpu"))
    actor.wm.requires_grad_(False)
    disc.eval()
    command = VelocityCommand(
        torch.tensor([[0.0, 0, 0], [0.0, 0.7, 0], [1.3, 0.3, 0.4]]),
        torch.zeros_like(case.command.reference),
        torch.full_like(case.command.remaining, 10),
    )
    with (
        patch.object(actor.velocity, "reward", return_value=torch.zeros(3)),
        patch.object(actor.velocity, "soft_termination", return_value=torch.zeros(3)),
        patch.object(Critic, "forward", return_value=torch.zeros(3)),
    ):
        rollout = actor.velocity_loss(case.velocity_start, command, observation_noise=False)
    assert actor.motion_loss(case.motion_start, observation_noise=False).style_rewards is None
    style = rollout.style_rewards
    assert style is not None and torch.equal(rollout.rewards, style)
    assert torch.count_nonzero(style[:, :2]) == 0
    assert (style[:, 2] > 0).all() and (style <= CONTROL_DT).all()
    changed = {"velocity", "decoder"} if method == "joint_rl" else {"velocity"}
    _checked_step(actor, rollout.task_loss, changed)


def test_velocity_entry_point_requires_training_method() -> None:
    cfg = OmegaConf.create({"algo": {}, "training": {}})
    with pytest.raises(ValueError, match="requires algo.method"):
        train_velocity_command(cfg)


@pytest.mark.parametrize("method,finetune", [("distillation", False), ("rl", True)])
def test_amp_entry_point_rejects_unsupported_training(method, finetune: bool) -> None:
    cfg = OmegaConf.create(
        {"algo": {"method": method, "finetune_wm": finetune, "amp_prior": True}, "training": {}}
    )
    with pytest.raises(ValueError, match="frozen world model"):
        train_velocity_command(cfg)


@pytest.mark.parametrize("method", ["distillation", "rl", "joint_rl"])
def test_motion_return_updates_motion_encoder_and_decoder(actors, method: Method) -> None:
    case = actors[method]
    rollout = case.actor.motion_loss(case.motion_start, observation_noise=False)
    _checked_step(case.actor, rollout.task_loss, {"motion", "decoder"})


def test_distillation_uses_motion_reward_and_termination(actors) -> None:
    case = actors["distillation"]
    actor = case.actor
    with (
        patch.object(actor.motion, "reward", wraps=actor.motion.reward) as motion_reward,
        patch.object(actor.motion, "soft_termination", wraps=actor.motion.soft_termination) as end,
        patch.object(actor.velocity, "reward", wraps=actor.velocity.reward) as velocity_reward,
        patch.object(actor.velocity, "soft_termination") as velocity_end,
        patch.object(
            actor.policy, "forward_velocity", wraps=actor.policy.forward_velocity
        ) as forward,
    ):
        rollout = actor.velocity_loss(case.velocity_start, case.command, observation_noise=False)
    assert motion_reward.call_count == end.call_count == actor.horizon
    velocity_reward.assert_not_called()
    velocity_end.assert_not_called()
    for step, call in enumerate(forward.call_args_list):
        torch.testing.assert_close(
            call.args[1], actor.schedule.reference[case.velocity_start.frames + step]
        )
    assert rollout.alignment is None
    _checked_step(actor, rollout.task_loss, {"velocity"})


def test_rl_and_joint_rl_differ_only_in_decoder_reachability(actors) -> None:
    rl, joint = actors["rl"], actors["joint_rl"]
    for key, tensor in rl.actor.policy.state_dict().items():
        torch.testing.assert_close(tensor, joint.actor.policy.state_dict()[key], rtol=0, atol=0)

    def rollout(case: ActorCase):
        actor = case.actor
        with (
            patch.object(actor.motion, "reward") as motion_reward,
            patch.object(actor.motion, "soft_termination") as motion_end,
            patch.object(actor.velocity, "reward", wraps=actor.velocity.reward) as reward,
            patch.object(
                actor.velocity, "soft_termination", wraps=actor.velocity.soft_termination
            ) as end,
        ):
            result = actor.velocity_loss(
                rl.velocity_start,
                rl.command,
                observation_noise=False,
                generator=torch.Generator().manual_seed(832),
            )
        motion_reward.assert_not_called()
        motion_end.assert_not_called()
        assert reward.call_count == end.call_count == actor.horizon
        return result

    first, second = rollout(rl), rollout(joint)
    for name in ("task_loss", "rewards", "termination", "critic_features"):
        torch.testing.assert_close(getattr(first, name), getattr(second, name), rtol=0, atol=0)
    _checked_step(rl.actor, first.task_loss, {"velocity"})
    _checked_step(joint.actor, second.task_loss, {"velocity", "decoder"})
    for left, right in zip(
        rl.actor.policy.velocity_encoder.parameters(),
        joint.actor.policy.velocity_encoder.parameters(),
        strict=True,
    ):
        torch.testing.assert_close(left.grad, right.grad, atol=1e-7, rtol=1e-5)


@pytest.mark.parametrize("method", ["rl", "joint_rl"])
def test_alignment_only_updates_velocity_encoder_after_multiple_steps(
    actors, method: Method
) -> None:
    case = actors[method]
    rollout = case.actor.velocity_loss(
        case.velocity_start,
        case.command,
        observation_noise=False,
        generator=torch.Generator().manual_seed(832),
    )
    assert rollout.alignment is not None
    _checked_step(case.actor, rollout.alignment, {"velocity"})


@pytest.mark.parametrize("method", ["distillation", "rl", "joint_rl"])
def test_combined_update_then_isolated_velocity_step(actors, method: Method) -> None:
    case = actors[method]
    actor = case.actor
    before = {name: p.detach().clone() for name, p in actor.policy.named_parameters()}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(513)
        actor.policy_update(case.motion_start, case.velocity_start, case.command)
    for prefix in ("motion_policy.enc.", "motion_policy.dec.", "velocity_encoder."):
        assert any(
            not torch.equal(p, before[name])
            for name, p in actor.policy.named_parameters()
            if name.startswith(prefix)
        ), prefix
    # Adam now has momentum for the decoder from the Motion objective.
    rollout = actor.velocity_loss(
        case.velocity_start,
        case.command,
        observation_noise=False,
        generator=torch.Generator().manual_seed(832),
    )
    changed = {"velocity", "decoder"} if method == "joint_rl" else {"velocity"}
    _checked_step(actor, rollout.task_loss, changed)
