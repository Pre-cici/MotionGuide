import json
import subprocess
import sys

import pytest
from omegaconf import OmegaConf
from tools.experiments import launch_training as launch

from unisupermimic.scripts.train_velocity_command import main as train


def test_supervisor_records_failure_and_console(tmp_path, monkeypatch):
    (tmp_path / "launch.json").write_text("{}")
    popen = subprocess.Popen

    def failing_child(_command, **kwargs):
        return popen(
            [sys.executable, "-c", "print('child error', flush=True); raise SystemExit(7)"],
            **kwargs,
        )

    monkeypatch.setattr(launch.subprocess, "Popen", failing_child)
    monkeypatch.setattr(launch, "identity", lambda pid: "test-start")
    monkeypatch.setattr(launch.signal, "signal", lambda *args: None)
    assert launch.supervise(tmp_path, True) == 7
    assert (tmp_path / "exit_code.txt").read_text() == "7\n"
    assert "child error" in (tmp_path / "console.log").read_text()
    assert json.loads((tmp_path / "launch.json").read_text())["training_pid"] > 0


def test_prepared_run_refuses_existing_outputs(tmp_path, monkeypatch):
    import unisupermimic.scripts.train_velocity_command as entry

    monkeypatch.setattr(entry, "_validate", lambda cfg: None)
    (tmp_path / "last.pt").write_bytes(b"existing checkpoint")
    with pytest.raises(ValueError, match="already exists"):
        train(OmegaConf.create({"training": {"log_dir": str(tmp_path)}}), prepared=True)
    assert (tmp_path / "last.pt").read_bytes() == b"existing checkpoint"
