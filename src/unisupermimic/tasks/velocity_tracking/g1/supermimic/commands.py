"""Shared real/imagined command process; source=True means reference."""

from __future__ import annotations

import torch


def sample_commands(
    frames: torch.Tensor,
    reference: torch.Tensor,
    low: torch.Tensor,
    high: torch.Tensor,
    reference_probability: float,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    source = (
        torch.rand(frames.shape, device=frames.device, generator=generator) < reference_probability
    )
    uniform = low + (high - low) * torch.rand(
        (*frames.shape, 3), device=frames.device, generator=generator
    )
    zero = torch.rand(frames.shape, device=frames.device, generator=generator) < 0.1
    uniform = torch.where(zero.unsqueeze(-1), 0.0, uniform)
    return torch.where(source.unsqueeze(-1), reference[frames], uniform), source


def advance_commands(
    command: torch.Tensor,
    source: torch.Tensor,
    remaining: torch.Tensor,
    next_frames: torch.Tensor,
    reference: torch.Tensor,
    low: torch.Tensor,
    high: torch.Tensor,
    period: int,
    reference_probability: float,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    remaining = remaining - 1
    changed = remaining <= 0
    sampled, sampled_source = sample_commands(
        next_frames, reference, low, high, reference_probability, generator
    )
    command = torch.where(source.unsqueeze(-1), reference[next_frames], command)
    return (
        torch.where(changed.unsqueeze(-1), sampled, command),
        torch.where(changed, sampled_source, source),
        torch.where(changed, period, remaining),
    )
