"""Seeded fixed-command velocity evaluation from a saved run config."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any, cast

import torch
from omegaconf import OmegaConf
from unilab.base.config_adapter import EnvConfigAdapter, create_env
from unilab.training import ensure_registries
from unilab.training.seed import apply_configured_training_seed

from unisupermimic.rl.algos.supermimic.networks import MultiInterfacePolicy
from unisupermimic.rl.contracts.supermimic import VELOCITY_STATE_KEY, VELOCITY_TRANSITION_KEY, State
from unisupermimic.tasks.motion_tracking.g1.supermimic.evaluate import policy_from_checkpoint
from unisupermimic.tasks.motion_tracking.g1.supermimic.motion import CONTROL_DT
from unisupermimic.tasks.velocity_tracking.g1.supermimic.mdp import heading_velocity

DEFAULT_COMMANDS = (
    (0.0, 0.0, 0.0),
    (0.3, 0.0, 0.0),
    (0.7, 0.0, 0.0),
    (0.5, 0.0, 0.6),
    (0.5, 0.0, -0.6),
    (0.0, 0.3, 0.0),
    (0.0, -0.3, 0.0),
)


def load_run_config(run_dir: Path) -> Any:
    payload = json.loads((run_dir / "run_config.json").read_text())
    cfg = OmegaConf.create(payload["config"])
    if cfg.algo.get("method") == "distillation":
        # Evaluate external velocity commands using the same task as RL, not the
        # reference-motion termination used only during distillation training.
        terms = "unisupermimic.tasks.velocity_tracking.g1.supermimic.manager_terms"
        cfg.env.terminations.hard.func = f"{terms}.velocity_termination"
        cfg.env.terminations.clip_end.func = f"{terms}.velocity_clip_end"
        cfg.reward.tracking.func = f"{terms}.velocity_reward"
    return cfg


def build_policy(
    checkpoint: dict[str, Any], env: Any, device: torch.device, use_live_encoder: bool = False
) -> MultiInterfacePolicy:
    mdp = env.velocity_command.velocity_mdp
    mdp.heading_weight = float(checkpoint.get("velocity_heading_weight", 0.0))
    motion_policy = policy_from_checkpoint(mdp.base, checkpoint, device)
    policy = MultiInterfacePolicy(motion_policy, tuple(checkpoint["encoder_hidden"]))
    policy.to(device)
    state = (
        checkpoint["encoder"]
        if use_live_encoder
        else checkpoint.get("encoder_avg", checkpoint["encoder"])
    )
    policy.velocity_encoder.load_state_dict(state)
    policy.eval()
    return policy


def _mean_metrics(errors: torch.Tensor, steps: int, command: torch.Tensor) -> dict[str, Any]:
    """Metrics over a finite error window; ``steps == 0`` means no valid sample."""
    if steps == 0:
        return {
            "mean_error": None,
            "mae": None,
            "rmse": None,
            "error_norm": None,
            "relative_error": None,
        }
    selected = errors[-steps:]
    mean_error = selected.mean(0)
    norm = float(command.norm())
    return {
        "mean_error": mean_error.tolist(),
        "mae": selected.abs().mean(0).tolist(),
        "rmse": selected.square().mean(0).sqrt().tolist(),
        "error_norm": float(mean_error.norm()),
        "relative_error": float(mean_error.norm()) / norm if norm > 0 else None,
    }


@torch.inference_mode()
def evaluate(
    policy: MultiInterfacePolicy,
    env: Any,
    commands: torch.Tensor,
    max_steps: int,
    seed: int | None = None,
    steady_steps: int = 100,
) -> list[dict[str, Any]]:
    if max_steps <= 0 or not 0 < steady_steps <= max_steps:
        raise ValueError("Require 0 < steady_steps <= max_steps")
    hist_len = policy.hist
    device = policy.command_scale.device
    mdp = env.velocity_command.velocity_mdp.to(device)
    commands = commands.to(env.device)
    env.velocity_command.fixed_command = commands
    _, info = env.reset(seed=seed)
    current = info[VELOCITY_STATE_KEY]
    active = torch.ones(len(commands), dtype=torch.bool, device=env.device)
    history = torch.zeros(len(commands), hist_len, policy.obs_dim, device=device)
    errors: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    falls = torch.zeros(len(commands), dtype=torch.bool, device=env.device)
    for _ in range(max_steps):
        obs = mdp.obs(
            cast(State, tuple(value.to(device) for value in _state(current))),
            current["a_prev"].to(device),
            current["xi"].to(device),
            current["heading"].to(device) if mdp.heading_weight else None,
        )
        fresh = (current["ep_step"] == 0).to(device)
        history = torch.cat((history[:, 1:], obs.unsqueeze(1)), 1)
        history = torch.where(fresh[:, None, None], obs.unsqueeze(1), history)
        action = policy.forward_velocity(history, current["cmd"].to(device))
        state = env.step(action.to(env.device))
        transition = state.info[VELOCITY_TRANSITION_KEY]
        final = cast(
            State, tuple(value.to(env.device) for value in _state(transition, suffix="s1"))
        )
        error = heading_velocity(final) - transition["cmd"]
        errors.append(error)
        masks.append(active.clone())
        falls |= transition["term"] & active
        active &= ~transition["done"]
        current = state.info[VELOCITY_STATE_KEY]
        if not bool(active.any()):
            break
    error_tensor = torch.stack(errors)  # (T, N, 3)
    mask_tensor = torch.stack(masks)  # (T, N)
    rows = []
    for index, command in enumerate(commands.tolist()):
        valid = error_tensor[mask_tensor[:, index], index]
        count = len(valid)
        full = _mean_metrics(valid, count, commands[index])
        completed = count == max_steps and not bool(falls[index])
        steady_count = int(steady_steps) if completed else 0
        steady = _mean_metrics(valid, steady_count, commands[index])
        actual = (
            [commands[index][axis].item() + steady["mean_error"][axis] for axis in range(3)]
            if steady["mean_error"] is not None
            else None
        )
        rows.append(
            {
                "command": command,
                "steps": count,
                "completed": completed,
                "duration_seconds": count * CONTROL_DT,
                "fell": bool(falls[index]),
                "seed": seed,
                "steady_steps": steady_count,
                "mean_error": full["mean_error"],
                "mae": full["mae"],
                "rmse": full["rmse"],
                "relative_error": full["relative_error"],
                "steady_mean_error": steady["mean_error"],
                "steady_mean_actual": actual,
                "steady_mae": steady["mae"],
                "steady_rmse": steady["rmse"],
                "steady_error_norm": steady["error_norm"],
                "steady_relative_error": steady["relative_error"],
            }
        )
    return rows


def _state(info: dict[str, torch.Tensor], suffix: str = "s") -> State:
    from unisupermimic.rl.algos.supermimic.geometry import unflatten_state

    return cast(State, unflatten_state(info[suffix]))


def aggregate_seeds(rows: list[dict[str, Any]], num_commands: int) -> list[dict[str, Any]]:
    """Per-command median over complete non-fallen episodes, preserving failures."""
    result = []
    for index in range(num_commands):
        command = rows[index]["command"]
        seed_rows = [row for row in rows if row["command"] == command]
        alive = [
            row
            for row in seed_rows
            if row["completed"] and row["steady_relative_error"] is not None
        ]
        finite = [
            row for row in seed_rows if row["completed"] and row["steady_error_norm"] is not None
        ]
        if not finite:
            result.append(
                {
                    "command": command,
                    "seeds": len(seed_rows),
                    "falls": sum(row["fell"] for row in seed_rows),
                    "completed": len(finite),
                    "all_failed": True,
                    "median_steady_error_norm": None,
                    "median_steady_relative_error": None,
                    "median_steady_rmse": None,
                    "median_steady_actual": None,
                }
            )
            continue

        def median(values: list[float]) -> float:
            return float(statistics.median(values))

        result.append(
            {
                "command": command,
                "seeds": len(seed_rows),
                "falls": sum(row["fell"] for row in seed_rows),
                "completed": len(finite),
                "all_failed": False,
                "median_steady_error_norm": median([row["steady_error_norm"] for row in finite]),
                "median_steady_relative_error": (
                    median([row["steady_relative_error"] for row in alive]) if alive else None
                ),
                "median_steady_rmse": [
                    median([row["steady_rmse"][axis] for row in finite]) for axis in range(3)
                ],
                "median_steady_actual": [
                    median([row["steady_mean_actual"][axis] for row in finite]) for axis in range(3)
                ],
            }
        )
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--checkpoint", default="last.pt")
    parser.add_argument("--backend", default=None)
    parser.add_argument("--max-steps", type=int, default=250)
    parser.add_argument(
        "--steady-steps",
        type=int,
        default=100,
        help="fixed final N steps (100 steps = 2 s at 50 Hz)",
    )
    parser.add_argument("--seed", type=int, default=0, help="single seed when --seeds is omitted")
    parser.add_argument("--seeds", default=None, help="comma-separated reset seeds, e.g. 0,1,2,3,4")
    parser.add_argument(
        "--commands",
        default=None,
        help='semicolon-separated triples, e.g. "0,0,0;1.5,0,0;2.0,0,0"',
    )
    parser.add_argument("--encoder", choices=("avg", "live"), default="avg")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default=None)
    parser.add_argument("--output", default=None)
    return parser


def main() -> None:
    args = _parser().parse_args()
    ensure_registries()
    run_dir = Path(args.run_dir)
    cfg = load_run_config(run_dir)
    cfg.algo.seed = args.seed
    apply_configured_training_seed(cfg, torch_runtime=True, cuda=True)
    if args.backend is not None:
        cfg.training.sim_backend = args.backend
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    override = EnvConfigAdapter(
        cfg, root_dir=Path.cwd(), algo_name="velocity"
    ).build_task_env_cfg_override()
    commands = torch.tensor(DEFAULT_COMMANDS, dtype=torch.float32)
    if args.commands:
        commands = torch.tensor(
            [tuple(float(value) for value in item.split(",")) for item in args.commands.split(";")],
            dtype=torch.float32,
        )
        if commands.ndim != 2 or commands.shape[1] != 3:
            raise ValueError("--commands must contain 3 values per semicolon-separated case")
    env = create_env(
        cfg,
        num_envs=len(commands),
        env_cfg_override=override,
        sim_backend=str(cfg.training.sim_backend),
    )
    seeds = [int(value) for value in (args.seeds or str(args.seed)).split(",")]
    try:
        checkpoint = torch.load(run_dir / args.checkpoint, map_location=device, weights_only=True)
        policy = build_policy(checkpoint, env, device, use_live_encoder=args.encoder == "live")
        all_rows = []
        for seed in seeds:
            all_rows.extend(
                evaluate(policy, env, commands, args.max_steps, seed, args.steady_steps)
            )
        cases = aggregate_seeds(all_rows, len(commands))
        result = {
            "run_dir": str(run_dir),
            "checkpoint": args.checkpoint,
            "seeds": seeds,
            "encoder": args.encoder,
            "max_steps": args.max_steps,
            "steady_steps": args.steady_steps,
            "steady_seconds": args.steady_steps * CONTROL_DT,
            "startup_seed": args.seed,
            "error_definition": "actual - command; error_norm is norm of mean signed error, not RMSE",
            "cases": cases,
            "runs": all_rows,
        }
        output = Path(args.output) if args.output else run_dir / "eval" / "fixed_commands.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
        with output.with_suffix(".csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                (
                    "seed",
                    "vx",
                    "vy",
                    "wz",
                    "steps",
                    "completed",
                    "fell",
                    "steady_steps",
                    "steady_error_norm",
                    "steady_relative_error",
                    "steady_mean_x",
                    "steady_mean_y",
                    "steady_mean_z",
                    "steady_actual_x",
                    "steady_actual_y",
                    "steady_actual_z",
                    "steady_rmse_x",
                    "steady_rmse_y",
                    "steady_rmse_z",
                )
            )
            for row in all_rows:
                writer.writerow(
                    (
                        row["seed"],
                        *row["command"],
                        row["steps"],
                        row["completed"],
                        row["fell"],
                        row["steady_steps"],
                        row["steady_error_norm"],
                        row["steady_relative_error"],
                        *(row["steady_mean_error"] or [None] * 3),
                        *(row["steady_mean_actual"] or [None] * 3),
                        *(row["steady_rmse"] or [None] * 3),
                    )
                )
        print(json.dumps({key: value for key, value in result.items() if key != "runs"}, indent=2))
        print("\nPer-command medians over completed, non-fallen episodes:")
        for case in cases:
            print(json.dumps(case))
    finally:
        env.close()
        env.backend.close()


if __name__ == "__main__":
    main()
