"""Shared detached TD(lambda) targets in physical reward units."""

import torch


def lambda_returns(
    rewards: torch.Tensor, dones: torch.Tensor, values: torch.Tensor, gamma: float, lam: float
) -> torch.Tensor:
    target = values[-1]
    targets = []
    for index in range(rewards.shape[0] - 1, -1, -1):
        target = rewards[index] + gamma * (1 - dones[index]) * (
            (1 - lam) * values[index + 1] + lam * target
        )
        targets.append(target)
    return torch.stack(targets[::-1])
