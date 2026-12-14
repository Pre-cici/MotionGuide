"""Velocity Command training entry point."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from dataclasses import fields
from pathlib import Path
from typing import Any, cast

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from unilab.base.config_adapter import EnvConfigAdapter, create_env
from unilab.base.process_device import configure_backend_process_device
from unilab.training import ensure_registries
from unilab.training.experiment import write_run_config_snapshot
from unilab.training.seed import apply_configured_training_seed
from unilab.utils.device import get_default_device

from unisupermimic.rl.algos.supermimic.learner import SuperMimicConfig
from unisupermimic.rl.algos.supermimic.multi_interface_learner import MultiInterfaceLearner


def learner_config(cfg: DictConfig) -> SuperMimicConfig:
    raw = OmegaConf.to_container(cfg.algo, resolve=True)
    if not isinstance(raw, dict):
        raise TypeError("cfg.algo must resolve to a mapping")
    values = {
        field.name: raw[field.name] for field in fields(SuperMimicConfig) if field.name in raw
    }
    for name in ("wm_hidden", "policy_hidden", "critic_hidden", "amp_hidden", "test_hidden_dims"):
        if values.get(name) is not None:
            values[name] = tuple(values[name])
    return SuperMimicConfig(**values)


def motion_config(cfg: DictConfig) -> DictConfig:
    """Restore the Motion task's original command/reward/termination targets."""
    result = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    if not isinstance(result, DictConfig):
        raise TypeError("Velocity config must resolve to a mapping")
    result = cast(DictConfig, result)
    command = result.env.commands.motion
    command._target_ = (
        "unisupermimic.tasks.motion_tracking.g1.supermimic.manager_terms.SuperMimicCommandCfg"
    )
    for key in (
        "schema",
        "reward_profile",
        "heading_weight",
        "command_period",
        "reference_probability",
        "command_low",
        "command_high",
    ):
        command.pop(key, None)
    command.max_episode_steps = 500
    result.env.terminations.hard.func = (
        "unisupermimic.tasks.motion_tracking.g1.supermimic.manager_terms.supermimic_termination"
    )
    result.env.terminations.clip_end.func = (
        "unisupermimic.tasks.motion_tracking.g1.supermimic.manager_terms.supermimic_clip_end"
    )
    result.reward.tracking.func = (
        "unisupermimic.tasks.motion_tracking.g1.supermimic.manager_terms.supermimic_reward"
    )
    return result


def env_override(cfg: DictConfig) -> dict[str, Any]:
    return cast(
        dict[str, Any],
        EnvConfigAdapter(
            cfg, root_dir=Path.cwd(), algo_name="velocity"
        ).build_task_env_cfg_override(),
    )


def main(cfg: DictConfig, *, prepared: bool = False) -> None:
    _validate(cfg)
    log_dir = Path(str(cfg.training.log_dir))
    if prepared:
        if {p.name for p in log_dir.iterdir()} - {
            "launch.json",
            "console.log",
            "launch_config.yaml",
        }:
            raise ValueError(f"Training output already exists in {log_dir}")
    else:
        log_dir.mkdir(parents=True, exist_ok=False)
    root = logging.getLogger()
    level = root.level
    handler = logging.FileHandler(log_dir / "train.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("[%(asctime)s][%(name)s][%(levelname)s] %(message)s"))
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    logger = logging.getLogger(__name__)
    try:
        logger.info("Starting training: method=%s output=%s", cfg.algo.method, log_dir)
        _train(cfg)
    except Exception:
        logger.exception("Training failed")
        raise
    finally:
        root.removeHandler(handler)
        handler.close()
        root.setLevel(level)


def _validate(cfg: DictConfig) -> None:
    method = cfg.algo.get("method")
    if method not in ("distillation", "rl", "joint_rl"):
        raise ValueError(
            f"Velocity Command requires algo.method=distillation, rl, or joint_rl; got {method!r}"
        )
    resume = cfg.training.get("resume_checkpoint")
    warm_start = cfg.training.get("warm_start_checkpoint")
    finetune_wm = bool(cfg.algo.get("finetune_wm", False))
    freeze_motion = bool(cfg.training.get("freeze_motion", False))
    if freeze_motion and (method != "rl" or finetune_wm):
        raise ValueError("freeze_motion requires RL and a frozen world model")
    if cfg.algo.get("amp_prior", False) and (method not in ("rl", "joint_rl") or finetune_wm):
        raise ValueError(
            "algo.amp_prior requires multi-interface RL or Joint RL with a frozen world model"
        )
    if finetune_wm and method != "rl":
        raise ValueError("World-model fine-tuning is currently an opt-in RL comparison")
    teacher_weight = float(cfg.algo.get("teacher_weight", 0.0))
    if not math.isfinite(teacher_weight) or teacher_weight < 0:
        raise ValueError("teacher_weight must be finite and nonnegative")
    if teacher_weight and (
        method != "rl"
        or finetune_wm
        or cfg.algo.amp_prior
        or cfg.algo.horizon < cfg.algo.goal_frames
    ):
        raise ValueError(
            "Teacher guidance requires RL, frozen WM, no AMP and horizon >= goal_frames"
        )
    if resume is not None and warm_start is not None:
        raise ValueError("Choose resume_checkpoint or warm_start_checkpoint, not both")
    reward_profile = cfg.env.commands.motion.get("reward_profile", "baseline")
    heading_weight = float(cfg.env.commands.motion.get("heading_weight", 0.0))
    if not math.isfinite(heading_weight) or heading_weight < 0:
        raise ValueError("heading_weight must be finite and nonnegative")
    if heading_weight and method == "distillation":
        raise ValueError("Heading correction requires a velocity task objective")
    if reward_profile not in ("baseline", "command_aware"):
        raise ValueError(f"Unknown velocity reward profile: {reward_profile}")
    if reward_profile != "baseline" and (method not in ("rl", "joint_rl") or finetune_wm):
        raise ValueError("command_aware rewards require RL or Joint RL with a frozen world model")
    if float(cfg.algo.gamma) != float(cfg.env.commands.motion.gamma):
        raise ValueError("Velocity requires algo.gamma == env.commands.motion.gamma")


def _train(cfg: DictConfig) -> None:
    method = cfg.algo.method
    resume = cfg.training.get("resume_checkpoint")
    warm_start = cfg.training.get("warm_start_checkpoint")
    finetune_wm = bool(cfg.algo.get("finetune_wm", False))
    freeze_motion = bool(cfg.training.get("freeze_motion", False))
    ensure_registries()
    apply_configured_training_seed(cfg, torch_runtime=True, cuda=True)
    device = get_default_device()
    bound = configure_backend_process_device(str(cfg.training.sim_backend), device)
    if bound is not None:
        device = bound
    log_dir = Path(str(cfg.training.log_dir))
    source_path = Path(str(cfg.training.source_checkpoint))
    source = torch.load(source_path, map_location="cpu", weights_only=True)
    logging.getLogger(__name__).info("Loaded source checkpoint: %s; device=%s", source_path, device)
    if not {"wm", "pi", "args"} <= source.keys():
        raise ValueError("Source checkpoint must contain wm, pi and args")
    motion_cfg = motion_config(cfg)
    if method == "distillation":
        cfg.env.commands.motion.reference_probability = 1.0
        cfg.env.commands.motion.max_episode_steps = motion_cfg.env.commands.motion.max_episode_steps
        cfg.env.terminations.hard.func = motion_cfg.env.terminations.hard.func
        cfg.env.terminations.clip_end.func = motion_cfg.env.terminations.clip_end.func
        cfg.reward.tracking.func = motion_cfg.reward.tracking.func
    envs = []
    try:
        velocity_env = create_env(
            cfg, num_envs=int(cfg.algo.num_envs), env_cfg_override=env_override(cfg)
        )
        envs.append(velocity_env)
        motion_env = create_env(
            motion_cfg,
            num_envs=int(cfg.algo.motion_num_envs),
            env_cfg_override=env_override(motion_cfg),
            task_name="G1SuperMimic",
        )
        envs.append(motion_env)
        write_run_config_snapshot(
            log_dir,
            run_metadata={
                "algo": "velocity",
                "method": method,
                "world_model_frozen": not finetune_wm,
                "source": str(source_path),
                "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
                "device": str(device),
                "backend": str(cfg.training.sim_backend),
                "seed": int(cfg.algo.seed),
            },
            full_cfg=cfg,
        )
        learner = MultiInterfaceLearner(
            motion_env,
            velocity_env,
            learner_config(cfg),
            source,
            torch.device(device),
            method=method,
            encoder_hidden=tuple(cfg.algo.encoder_hidden),
            alignment_weight=float(cfg.algo.alignment_weight),
            teacher_weight=float(cfg.algo.teacher_weight),
            velocity_weight=float(cfg.algo.velocity_weight),
            collect_steps=int(cfg.algo.collect_steps),
            wm_finetune_lr=float(cfg.algo.wm_finetune_lr) if finetune_wm else None,
            freeze_motion=freeze_motion,
        )
        summary = learner.train(
            log_dir,
            checkpoint_interval=int(cfg.training.checkpoint_interval),
            resume=Path(str(resume)) if resume is not None else None,
            warm_start=Path(str(warm_start)) if warm_start is not None else None,
        )
        logging.getLogger(__name__).info("Training complete:\n%s", json.dumps(summary, indent=2))
    finally:
        for env in envs:
            env.close()
            env.backend.close()


@hydra.main(version_base="1.3", config_path="../conf/supermimic", config_name="velocity_command")
def hydra_main(cfg: DictConfig) -> None:
    main(cfg)


if __name__ == "__main__":
    hydra_main()
