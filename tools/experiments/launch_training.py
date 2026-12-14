"""Run-scoped training launcher and detached supervisor."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import signal
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

ROOT = Path(__file__).resolve().parents[2]
MODULE = "tools.experiments.launch_training"


def atomic_text(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def identity(pid: int) -> str:
    result = subprocess.run(
        ["ps", "-p", str(pid), "-o", "lstart="], capture_output=True, text=True, check=False
    )
    return result.stdout.strip()


def preflight(cfg) -> None:
    import torch

    from unisupermimic.scripts.train_velocity_command import _validate

    _validate(cfg)
    if Path(cfg.training.log_dir).exists():
        raise FileExistsError(f"Output directory already exists: {cfg.training.log_dir}")
    for key in ("source_checkpoint", "warm_start_checkpoint", "resume_checkpoint"):
        path = cfg.training.get(key)
        if path:
            saved = torch.load(path, map_location="cpu", weights_only=True)
            required = (
                {"args", "pi", "wm"} if key == "source_checkpoint" else {"args", "pi", "encoder"}
            )
            if not required <= saved.keys():
                raise ValueError(f"{path}: missing checkpoint keys {required - saved.keys()}")
    paths = [cfg.env.scene.model_file, *cfg.env.commands.motion.motion_files]
    if cfg.algo.get("amp_prior", False):
        from unisupermimic.rl.algos.supermimic.amp import load_amp_demos
        from unisupermimic.tasks.motion_tracking.g1.supermimic.kinematics import G1Kinematics

        load_amp_demos(
            Path(cfg.algo.amp_dir), G1Kinematics(str(cfg.env.scene.model_file), "cpu"), "cpu"
        )
    for path in paths:
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    if cfg.training.sim_backend == "mjwarp":
        import warp as wp

        if not torch.cuda.is_available() or not wp.get_cuda_devices():
            raise RuntimeError("mjwarp requires usable CUDA devices in both PyTorch and Warp")


def supervise(directory: Path, background: bool) -> int:
    metadata = json.loads((directory / "launch.json").read_text())
    metadata.update(pid=os.getpid(), process_start=identity(os.getpid()))
    atomic_text(directory / "launch.json", json.dumps(metadata, indent=2) + "\n")
    code = 1
    child = None
    with (directory / "console.log").open("a", buffering=1) as console:
        try:
            child = subprocess.Popen(
                [sys.executable, "-u", "-m", MODULE, "--execute", str(directory)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
            metadata["training_pid"] = child.pid
            atomic_text(directory / "launch.json", json.dumps(metadata, indent=2) + "\n")

            def forward(signum, _frame):
                if child.poll() is None:
                    try:
                        os.killpg(child.pid, signum)
                    except ProcessLookupError:
                        pass

            for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                signal.signal(sig, forward)
            assert child.stdout is not None
            for line in child.stdout:
                console.write(line)
                if not background:
                    print(line, end="", flush=True)
            code = child.wait()
            if code < 0:
                code = 128 - code
        finally:
            if child is not None and child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
            atomic_text(directory / "exit_code.txt", f"{code}\n")
    return code


def main() -> None:
    os.chdir(ROOT)
    args = sys.argv[1:]
    if args and args[0] == "--execute":
        from unisupermimic.scripts.train_velocity_command import main as train

        logging.basicConfig(
            level=logging.INFO, format="[%(asctime)s][%(name)s][%(levelname)s] %(message)s"
        )
        cfg = OmegaConf.load(Path(args[1]) / "launch_config.yaml")
        assert isinstance(cfg, DictConfig)
        train(cfg, prepared=True)
        return
    if args and args[0] == "--supervise":
        raise SystemExit(supervise(Path(args[1]), True))
    if args and args[0] == "--status":
        if len(args) != 2:
            raise SystemExit("Usage: scripts/train.sh --status RUN_DIR")
        directory = Path(args[1])
        metadata = json.loads((directory / "launch.json").read_text())
        exit_file = directory / "exit_code.txt"
        if exit_file.exists():
            print(f"Finished: exit={exit_file.read_text().strip()}")
        else:
            pid = metadata.get("pid")
            live = (
                metadata.get("host") == os.uname().nodename
                and pid
                and metadata.get("process_start")
                and identity(pid) == metadata["process_start"]
            )
            print("Running" if live else "Not running / launch incomplete (no exit code)")
        log = directory / "train.log"
        if not log.exists():
            log = directory / "console.log"
        if log.exists():
            print("\n".join(log.read_text().splitlines()[-10:]))
        return
    background, check = "--background" in args, "--check" in args
    args = [arg for arg in args if arg not in ("--background", "--check")]
    entry = [sys.executable, "-m", "unisupermimic.scripts.train_velocity_command"]
    if any(arg in args for arg in ("--cfg", "--help", "-h", "--info")):
        raise SystemExit(subprocess.call([*entry, *args]))
    if "-m" in args or "--multirun" in args:
        raise SystemExit(
            "Launch one run per invocation; multirun is not supported by this supervisor"
        )
    result = subprocess.run(
        [*entry, *args, "--cfg", "job", "--resolve"], capture_output=True, text=True
    )
    if result.returncode:
        raise SystemExit(result.stderr)
    cfg = OmegaConf.create(result.stdout)
    cfg.training.log_dir = str(Path(cfg.training.log_dir).resolve())
    preflight(cfg)
    if check:
        print(f"Preflight passed: {cfg.training.log_dir}")
        return
    directory = Path(cfg.training.log_dir)
    directory.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, directory / "launch_config.yaml")
    digest = hashlib.sha256()
    for path in sorted((ROOT / "src").rglob("*")):
        if path.suffix in (".py", ".yaml"):
            digest.update(str(path.relative_to(ROOT)).encode())
            digest.update(path.read_bytes())
    metadata = dict(
        command=[str(ROOT / "scripts/train.sh"), *sys.argv[1:]],
        started=datetime.now(timezone.utc).isoformat(),
        host=os.uname().nodename,
        code_sha256=digest.hexdigest(),
        python=sys.executable,
    )
    atomic_text(directory / "launch.json", json.dumps(metadata, indent=2) + "\n")
    if background:
        with (directory / "console.log").open("a") as console:
            process = subprocess.Popen(
                [sys.executable, "-m", MODULE, "--supervise", str(directory)],
                stdin=subprocess.DEVNULL,
                stdout=console,
                stderr=console,
                start_new_session=True,
            )
        print(f"Started supervisor PID {process.pid}: {directory}")
    else:
        raise SystemExit(supervise(directory, False))


if __name__ == "__main__":
    main()
