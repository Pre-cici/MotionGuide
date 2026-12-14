import torch
from tools.experiments.viewer import append_history, standing


def test_standing_gate_checks_height_tilt_and_speed() -> None:
    position = torch.tensor([[0.0, 0.0, 0.76]])
    rotation = torch.eye(3)[None]
    linear, angular = torch.zeros(1, 3), torch.zeros(1, 3)
    joints = torch.zeros(1, 29)
    assert standing((position, rotation, linear, angular, joints, joints))
    assert not standing((position, rotation, linear + 0.2, angular, joints, joints))
    assert not standing((position, rotation, linear, angular + 0.4, joints, joints))
    assert not standing((position * 0.5, rotation, linear, angular, joints, joints))
    tilted = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]])
    assert not standing((position, tilted, linear, angular, joints, joints))


def test_history_keeps_order_after_policy_handoff() -> None:
    obs = torch.tensor([[1.0, 2.0]])
    history = append_history(None, obs, 3)
    updated = append_history(history, obs + 1, 3)
    torch.testing.assert_close(updated, torch.tensor([[[1.0, 2.0], [1.0, 2.0], [2.0, 3.0]]]))
