"""Adversarial motion prior: mode-conditional discriminator and style reward.

The discriminator is fit on reviewable demonstration clips and on real velocity
replay transitions. Only its parameters are frozen inside the imagined rollout;
the style reward still carries gradients back through the predicted state.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import torch
from torch import nn

from unisupermimic.rl.contracts.supermimic import State
from unisupermimic.tasks.motion_tracking.g1.supermimic.kinematics import G1Kinematics
from unisupermimic.tasks.motion_tracking.g1.supermimic.motion import CONTROL_DT, MotionLib

from .geometry import invariant_features
from .networks import RunningNorm, mlp, run_mlp

# Stand tolerances and the Walk/Run split follow the extraction rules.
STAND_SPEED = 0.08
STAND_TURN = 0.12
RUN_SPEED = 1.30

# Standing has too few reviewed clips for its own discriminator, so the prior
# covers locomotion only and standing commands keep the plain velocity reward.
MODE_NAMES = ("walk", "run")
LABEL_MODES = {
    "walk": 0,
    "side_left": 0,
    "side_right": 0,
    "turn_left": 0,
    "turn_right": 0,
    "run": 1,
}
EXCLUDED_LABELS = ("stand",)


def transition_dim(num_joints: int) -> int:
    """Width of ``cat(invariant_features(state), invariant_features(next))``."""
    return 2 * (13 + 2 * num_joints)


def command_modes(command: torch.Tensor) -> torch.Tensor:
    """Return the AMP mode index for heading-frame ``(vx, vy, yaw rate)`` commands."""
    return (command[..., 0] >= RUN_SPEED).long()


def locomotion_mask(command: torch.Tensor) -> torch.Tensor:
    """Exclude standing and pure lateral commands; retain turns and diagonal motion."""
    return (command[..., 0].abs() > STAND_SPEED) | (command[..., 2].abs() > STAND_TURN)


def lsgan_loss(real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
    """Least-squares discriminator objective used by AMP."""
    return 0.5 * (real - 1.0).square().mean() + 0.5 * fake.square().mean()


class AmpDiscriminator(nn.Module):
    """Score a transition as a real demonstration for one locomotion mode."""

    def __init__(
        self,
        num_joints: int = 29,
        hidden: Sequence[int] = (1024, 512),
        num_modes: int = len(MODE_NAMES),
    ):
        super().__init__()
        self.feature_dim = transition_dim(num_joints)
        self.num_modes = num_modes
        self.norm = RunningNorm(self.feature_dim)
        self.net = mlp(self.feature_dim + num_modes, hidden, 1)

    def forward(self, features: torch.Tensor, mode: torch.Tensor) -> torch.Tensor:
        if features.shape[-1] != self.feature_dim:
            raise ValueError(
                f"AMP features have width {features.shape[-1]}, expected {self.feature_dim}"
            )
        onehot = nn.functional.one_hot(mode.long(), self.num_modes).to(features.dtype)
        return run_mlp(self.net, torch.cat((self.norm(features), onehot), -1)).squeeze(-1)


class AmpDemos:
    """Reviewed clips on the control grid, paired into one-frame transitions."""

    def __init__(self, motion: MotionLib, modes: Sequence[int]):
        if len(modes) != len(motion.names):
            raise ValueError("AMP demo modes must match the number of loaded clips")
        frames = torch.arange(motion.num_frames, device=motion.device)
        # The last frame of a clip has no successor inside the same clip.
        keep = frames != motion.clip_end[motion.clip_id[frames]]
        self.motion = motion
        self.frames = frames[keep]
        self.next_frames = self.frames + 1
        self.modes = torch.tensor(modes, dtype=torch.long, device=motion.device)[
            motion.clip_id[self.frames]
        ]

        self.mode_rows = tuple(
            (self.modes == mode).nonzero().flatten() for mode in range(len(MODE_NAMES))
        )
        if any(rows.numel() == 0 for rows in self.mode_rows):
            raise ValueError("AMP needs reviewed Walk and Run clips with valid transitions")

    def __len__(self) -> int:
        return int(self.frames.numel())

    def sample_like(self, modes: torch.Tensor, generator: torch.Generator) -> tuple[State, State]:
        """Sample one demo per fake mode, in the same order."""
        ids = torch.zeros_like(modes)
        for mode, rows in enumerate(self.mode_rows):
            positions = (modes == mode).nonzero().flatten()
            draw = torch.randint(
                rows.numel(), positions.shape, device=generator.device, generator=generator
            )
            ids[positions] = rows[draw.to(rows.device)]
        return self.motion.ref_state(self.frames[ids]), self.motion.ref_state(self.next_frames[ids])


def _review_decisions(path: Path, digest: str) -> dict[str, str | None]:
    decisions: dict[str, str | None] = {}
    for line in path.read_text().splitlines():
        record = json.loads(line)
        if record.get("manifest_sha256") != digest:
            continue
        decisions[record["file"]] = record["decision"]
    return decisions


def load_amp_demos(
    directory: str | Path,
    kin: G1Kinematics,
    device: str | torch.device,
) -> AmpDemos:
    """Load accepted locomotion clips from a reviewed candidate directory."""
    directory = Path(directory)
    raw = (directory / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    review = directory / "review.jsonl"
    if not review.is_file():
        raise FileNotFoundError(f"AMP demos require a review log: {review}")
    decisions = _review_decisions(review, digest)
    files, modes = [], []
    for clip in manifest["clips"]:
        name = clip["file"]
        if decisions.get(name) != "accept":
            continue
        label = clip["label"]
        if label in EXCLUDED_LABELS:
            continue
        if label not in LABEL_MODES:
            raise ValueError(f"AMP demo {name} has an unsupported label: {label}")
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(f"AMP demo clip is missing: {path}")
        files.append(str(path))
        modes.append(LABEL_MODES[label])
    if not files:
        raise ValueError(f"No accepted AMP demo clips under {directory}")
    return AmpDemos(MotionLib(files, kin, device), modes)


class AmpPrior:
    """Conditional discriminator plus the demonstrations it was trained on."""

    def __init__(self, discriminator: AmpDiscriminator, demos: AmpDemos):
        if discriminator.feature_dim != transition_dim(demos.motion.q.shape[-1]):
            raise ValueError("AMP discriminator and demonstrations use different feature widths")
        self.discriminator = discriminator
        self.demos = demos

    @staticmethod
    def features(state: State, next_state: State) -> torch.Tensor:
        return torch.cat((invariant_features(state), invariant_features(next_state)), -1)

    def score(self, state: State, next_state: State, mode: torch.Tensor) -> torch.Tensor:
        return self.discriminator(self.features(state, next_state), mode)

    def style(self, state: State, next_state: State, command: torch.Tensor) -> torch.Tensor:
        """Style reward in ``[0, CONTROL_DT]``, zero for stand and pure side commands."""
        logit = self.score(state, next_state, command_modes(command))
        reward = (1.0 - 0.25 * (logit - 1.0).square()).clamp(min=0.0)
        active = locomotion_mask(command) & (self.discriminator.norm.count > 0)
        return torch.where(active, reward, 0.0) * CONTROL_DT


__all__ = [
    "AmpDemos",
    "AmpDiscriminator",
    "AmpPrior",
    "MODE_NAMES",
    "command_modes",
    "load_amp_demos",
    "locomotion_mask",
    "lsgan_loss",
    "transition_dim",
]
