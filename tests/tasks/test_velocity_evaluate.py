"""Regression coverage for signed velocity and fixed-endpoint evaluation."""

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from unisupermimic.rl.contracts.supermimic import VELOCITY_STATE_KEY, VELOCITY_TRANSITION_KEY
from unisupermimic.tasks.velocity_tracking.g1.supermimic import evaluate as evaluator


@pytest.mark.parametrize(
    "end_step,fell,completed", [(4, False, True), (2, False, False), (4, True, False)]
)
def test_actual_velocity_and_incomplete_window(monkeypatch, end_step, fell, completed):
    state = (
        torch.tensor([[0.0, 0.0, 0.8]]),
        torch.eye(3)[None],
        torch.tensor([[0.4, 0.0, 0.0]]),
        torch.zeros(1, 3),
        torch.zeros(1, 29),
        torch.zeros(1, 29),
    )
    monkeypatch.setattr(evaluator, "_state", lambda *args, **kwargs: state)
    current = {
        "a_prev": torch.zeros(1, 29),
        "xi": torch.zeros(1, 33),
        "ep_step": torch.zeros(1),
        "cmd": torch.tensor([[3.0, 0.0, 0.0]]),
    }

    mdp = SimpleNamespace(obs=lambda *args: torch.zeros(1, 4), heading_weight=0.0)
    mdp.to = lambda device: mdp

    class Env:
        device = torch.device("cpu")
        velocity_command = SimpleNamespace(velocity_mdp=mdp)
        step_count = 0

        def reset(self, seed=None):
            return None, {VELOCITY_STATE_KEY: current}

        def step(self, action):
            self.step_count += 1
            return SimpleNamespace(
                info={
                    VELOCITY_STATE_KEY: current,
                    VELOCITY_TRANSITION_KEY: {
                        "cmd": current["cmd"],
                        "term": torch.tensor([fell and self.step_count == end_step]),
                        "done": torch.tensor([self.step_count == end_step]),
                    },
                }
            )

    class Policy:
        hist = 2
        obs_dim = 4
        command_scale = torch.ones(3)

        def forward_velocity(self, *args):
            return torch.zeros(1, 29)

    row = evaluator.evaluate(cast(Any, Policy()), Env(), current["cmd"], 4, steady_steps=2)[0]
    assert row["completed"] == completed
    if completed:
        assert row["steady_mean_actual"][0] == pytest.approx(0.4, abs=1e-6)
        assert row["steady_rmse"][0] == pytest.approx(2.6)
    else:
        assert row["steady_mean_actual"] is None
        assert row["steady_steps"] == 0
    assert evaluator.aggregate_seeds([row], 1)[0]["all_failed"] == (not completed)
