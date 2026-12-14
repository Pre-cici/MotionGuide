"""Compare saved Velocity policies in paired, unassisted MuJoCo trials."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from unilab.base.config_adapter import EnvConfigAdapter, create_env
from unilab.training import ensure_registries

from tools.experiments.viewer import append_history, load_takeover, predict_velocity_future
from unisupermimic.rl.algos.supermimic import networks
from unisupermimic.rl.algos.supermimic.geometry import unflatten_state
from unisupermimic.rl.contracts.supermimic import VELOCITY_STATE_KEY, VELOCITY_TRANSITION_KEY
from unisupermimic.tasks.motion_tracking.g1.supermimic.motion import (
    CONTROL_DT,
    predicted_teacher_action,
)
from unisupermimic.tasks.velocity_tracking.g1.supermimic.evaluate import (
    build_policy,
    load_run_config,
)
from unisupermimic.tasks.velocity_tracking.g1.supermimic.mdp import heading_velocity

DEFAULTS = {
    "distillation": "distillation_seed0",
    "rl": "rl_seed0",
    "joint_rl": "joint_rl_seed0",
    "frozen_motion": "frozen_motion_seed0",
}
AXES = ("vx", "vy", "yaw")
FORWARD = (-1.0, -0.5, 0.0, 0.25, 0.7, 1.2, 1.8)
PLANES = (
    ("vx × vy (yaw = 0)", 1, (-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75)),
    ("vx × yaw (vy = 0)", 2, (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)),
)
SCALE = (0.15, 0.15, 0.30)  # m/s, m/s, rad/s; also used as response tolerances.
ZERO = (0.0, 0.0, 0.0)
WALK = (0.7, 0.0, 0.0)
RUN = (1.8, 0.0, 0.0)
Command = tuple[float, float, float]
Phase = tuple[Command, float]
Case = tuple[str, str, tuple[Phase, ...]]


def grid_command(vx: float, axis: int, value: float) -> Command:
    return (vx, value, 0.0) if axis == 1 else (vx, 0.0, value)


def cases() -> list[Case]:
    rows: list[Case] = [("stand", "stand_25s", ((ZERO, 25),))]
    commands = dict.fromkeys(
        grid_command(vx, axis, v) for _, axis, values in PLANES for vx in FORWARD for v in values
    )
    for cmd in commands:
        rows.append(("grid", f"grid_{cmd[0]:+.2f}_{cmd[1]:+.2f}_{cmd[2]:+.2f}", ((cmd, 5),)))
    rows.extend(
        (
            (
                "transition",
                "stand_walk_run_walk_stop",
                ((ZERO, 2), (WALK, 5), (RUN, 5), (WALK, 5), (ZERO, 25)),
            ),
            ("transition", "run_stop", ((RUN, 5), (ZERO, 25))),
        )
    )
    return rows


def tracking_metrics(actual: np.ndarray, command: Command) -> dict[str, float | None]:
    """Compute per-phase metrics on samples from a complete trajectory."""
    error = np.abs(actual - command)
    window = error[-round(2 / CONTROL_DT) :]
    mae = window.mean(axis=0)
    within = (error <= SCALE).all(axis=1)
    dwell = round(0.5 / CONTROL_DT)
    hits = (
        np.flatnonzero(np.convolve(within, np.ones(dwell, dtype=int), mode="valid") == dwell)
        if len(within) >= dwell
        else []
    )
    result: dict[str, float | None] = {
        "score": float((mae / SCALE).mean()),
        "response_s": float((hits[0] + 1) * CONTROL_DT) if len(hits) else None,
    }
    for i, axis in enumerate(AXES):
        result[f"actual_{axis}"] = float(actual[-len(window) :, i].mean())
        result[f"mae_{axis}"] = float(mae[i])
    return result


def score_cell(row: dict) -> str:
    if row["completed"]:
        return f"{row['score']:.3f}"
    return "Fall" if row["trial_fell"] else "—"


def write_report(output: Path, rows: list[dict], labels: list[str]) -> None:
    fields = [
        "method",
        "group",
        "case",
        "phase",
        "target_vx",
        "target_vy",
        "target_yaw",
        "planned",
        "steps",
        "completed",
        "trial_completed",
        "trial_fell",
        "score",
        "response_s",
        *(f"{name}_{axis}" for name in ("actual", "mae") for axis in AXES),
    ]
    with (output / "tracking.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Velocity command tracking",
        "",
        "Same standing initial state and commands in MuJoCo, without assistance. One deterministic trial per case.",
        "Per-phase score = mean of the last 2 s MAE divided by (0.15 m/s, 0.15 m/s, 0.30 rad/s); lower is better.",
        "Response time is the first entry into that error band held for 0.5 s. A dash means no valid result.",
        "Every grid command runs for 5 s. The fixed third axis is included in the score to penalize drift.",
        "The two grids share the straight-line column; those trials are reused. Fall means the trial fell.",
        "Distillation may use a different training recipe; these are checkpoint comparisons, not a controlled training ablation.",
    ]
    grid = {
        (r["method"], tuple(r[f"target_{axis}"] for axis in AXES)): r
        for r in rows
        if r["group"] == "grid"
    }
    for title, axis, values in PLANES:
        commands = [grid_command(vx, axis, v) for vx in FORWARD for v in values]
        shared = [cmd for cmd in commands if all(grid[label, cmd]["completed"] for label in labels)]
        lines += [
            "",
            f"## {title}",
            "",
            "Mean scores below use only cells completed by **all** methods; completion is reported separately.",
            "",
            "| Method | Cells complete | Falls | Mean score on common cells ↓ |",
            "|---|---:|---:|---:|",
        ]
        for label in labels:
            count = sum(grid[label, cmd]["completed"] for cmd in commands)
            falls = sum(grid[label, cmd]["trial_fell"] for cmd in commands)
            mean = (
                f"{np.mean([grid[label, cmd]['score'] for cmd in shared]):.3f}" if shared else "—"
            )
            lines.append(
                f"| {label} | {count}/{len(commands)} | {falls} | {mean} ({len(shared)} cells) |"
            )
        for label in labels:
            units = "m/s" if axis == 1 else "rad/s"
            lines += [
                "",
                f"### {label}",
                "",
                f"| vx (m/s) × {AXES[axis]} ({units}) | "
                + " | ".join(f"{v:+.2f}" for v in values)
                + " |",
                "|" + "---:|" * (len(values) + 1),
            ]
            for vx in FORWARD:
                cells = [score_cell(grid[label, grid_command(vx, axis, v)]) for v in values]
                lines.append(f"| {vx:+.2f} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Standing and continuous command changes",
        "",
        "| Case / phase | Target vx / vy / yaw | " + " | ".join(labels) + " |",
        "|---|---|" + "---:|" * len(labels),
    ]
    by_key = {(r["case"], r["phase"], r["method"]): r for r in rows}
    for r in rows:
        if r["method"] != labels[0] or r["group"] == "grid":
            continue
        cells = [score_cell(by_key[r["case"], r["phase"], label]) for label in labels]
        target = " / ".join(f"{r[f'target_{axis}']:.2f}" for axis in AXES)
        lines.append(f"| {r['case']} / {r['phase']} | {target} | " + " | ".join(cells) + " |")
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("eval/diagnostics/velocity"))
    parser.add_argument(
        "--takeover", metavar="LABEL", help="use rolling Motion takeover for this run label"
    )
    parser.add_argument("--source", type=Path, default=Path("runs/lafan1_ckpt_012000.pt"))
    parser.add_argument(
        "--run",
        action="append",
        nargs=2,
        metavar=("LABEL", "RUN_DIR"),
        help="repeat with distinct labels to override the default comparison",
    )
    args = parser.parse_args()
    runs = (
        dict(args.run)
        if args.run is not None
        else {k: Path("runs") / v for k, v in DEFAULTS.items()}
    )
    if (len(runs) < 2 and not args.takeover) or (
        args.run is not None and len(args.run) != len(runs)
    ):
        parser.error("provide at least two distinct --run labels")
    if args.takeover and (args.takeover not in runs or not args.source.is_file()):
        parser.error("--takeover needs a matching run label and an existing --source checkpoint")
    runs = {label: Path(path) for label, path in runs.items()}
    configs = {label: load_run_config(path) for label, path in runs.items()}
    cfg = configs.get("rl", next(iter(configs.values())))
    for c in configs.values():
        if (
            c.env.scene.model_file != cfg.env.scene.model_file
            or c.env.commands.motion.schema != cfg.env.commands.motion.schema
        ):
            raise ValueError("All runs must use the same robot model and observation schema")
    for path in runs.values():
        if not (path / "last.pt").is_file():
            raise FileNotFoundError(path / "last.pt")

    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    (output / "runs.json").write_text(
        json.dumps({label: str(path.resolve()) for label, path in runs.items()}, indent=2) + "\n"
    )
    suite = cases()
    if args.takeover:
        (output / "takeover.json").write_text(
            json.dumps({args.takeover: str(args.source.resolve())}, indent=2) + "\n"
        )
    command_cfg = cfg.env.commands.motion
    command_cfg.eval_mode = True
    command_cfg.reset_noise = False
    for name in ("timeout", "clip_end"):
        cfg.env.terminations.pop(name, None)
    model = mujoco.MjModel.from_xml_path(str(cfg.env.scene.model_file))
    stand = model.key("stand").qpos
    stand_path = output / "standing_keyframe.csv"
    seconds = max(sum(duration for _, duration in phases) for _, _, phases in suite) + 2
    np.savetxt(
        stand_path,
        np.tile(
            np.r_[stand[:3], stand[4:7], stand[3], stand[7:]],
            (round(float(command_cfg.src_fps) * seconds) + 1, 1),
        ),
        delimiter=",",
    )
    command_cfg.motion_files = [str(stand_path)]
    ensure_registries()
    torch.set_num_threads(2)
    networks.AMP_DTYPE = None
    env = create_env(
        cfg,
        num_envs=1,
        sim_backend="mujoco",
        env_cfg_override=EnvConfigAdapter(
            cfg, root_dir=Path.cwd(), algo_name="velocity"
        ).build_task_env_cfg_override(),
    )
    rows: list[dict] = []
    starts: dict[tuple[str, str], torch.Tensor] = {}
    try:
        term = env.velocity_command
        mdp = term.velocity_mdp
        takeover = None
        if args.takeover:
            takeover = load_takeover(
                torch.load(args.source, map_location="cpu", weights_only=True), mdp
            )
        with (output / "trials.jsonl").open("x") as stream:
            for label, path in runs.items():
                ckpt = torch.load(path / "last.pt", map_location="cpu", weights_only=True)
                policy = build_policy(ckpt, env, torch.device("cpu"))
                del ckpt
                networks.AMP_DTYPE = None
                for group, case, phases in suite:
                    term.fixed_command = torch.tensor([phases[0][0]], dtype=torch.float32)
                    env.reset(seed=0)
                    _, info = env.reset_to_frames(torch.tensor([0]))
                    current = info[VELOCITY_STATE_KEY]
                    for field in ("s", "xi", "a_prev"):
                        expected = starts.setdefault((case, field), current[field].clone())
                        torch.testing.assert_close(current[field], expected, atol=0, rtol=0)
                    history, done, fell = None, False, False
                    trace, trial_rows = [], []
                    for phase, (target, duration) in enumerate(phases, start=1):
                        term.fixed_command = torch.tensor([target], dtype=torch.float32)
                        planned = round(duration / CONTROL_DT)
                        samples = []
                        for _ in range(planned):
                            if done:
                                break
                            state = unflatten_state(current["s"])
                            heading = current["heading"] if mdp.heading_weight else None
                            obs = mdp.obs(state, current["a_prev"], current["xi"], heading)
                            history = append_history(history, obs, policy.hist)
                            if takeover is not None and label == args.takeover:
                                teacher, wm, horizon = takeover
                                future = predict_velocity_future(
                                    policy,
                                    wm,
                                    mdp,
                                    state,
                                    current["xi"],
                                    history,
                                    term.fixed_command,
                                    horizon,
                                    heading,
                                )
                                action = predicted_teacher_action(teacher, history, state, future)
                            else:
                                action = policy.forward_velocity(history, term.fixed_command)
                            result = env.step(action)
                            tr = result.info[VELOCITY_TRANSITION_KEY]
                            actual = heading_velocity(unflatten_state(tr["s1"]))[0].tolist()
                            samples.append(actual)
                            done, fell = bool(tr["done"][0]), bool(tr["term"][0])
                            current = result.info[VELOCITY_STATE_KEY]
                        completed = len(samples) == planned and not done
                        record = dict(
                            method=label,
                            group=group,
                            case=case,
                            phase=phase,
                            planned=planned,
                            steps=len(samples),
                            completed=completed,
                            **dict(zip((f"target_{a}" for a in AXES), target)),
                        )
                        if completed:
                            record.update(tracking_metrics(np.asarray(samples), target))
                        trial_rows.append(record)
                        trace.append({"target": target, "actual": samples})
                    for record in trial_rows:
                        record.update(trial_completed=not done, trial_fell=fell)
                    rows.extend(trial_rows)
                    stream.write(
                        json.dumps(
                            dict(method=label, case=case, fell=fell, done=done, phases=trace),
                            allow_nan=False,
                        )
                        + "\n"
                    )
                print(f"{label}: {len(suite)} trials finished", flush=True)
    finally:
        try:
            env.close()
        finally:
            env.backend.close()
    write_report(output, rows, list(runs))
    print(output / "report.md")


if __name__ == "__main__":
    main()
