"""Compare the Motion interface before and after Velocity RL in paired MuJoCo rollouts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import torch
from unilab.base.config_adapter import create_env
from unilab.training import ensure_registries

from tools.experiments.viewer import append_history
from unisupermimic.rl.algos.supermimic import networks
from unisupermimic.rl.algos.supermimic.geometry import unflatten_state
from unisupermimic.rl.contracts.supermimic import MOTION_STATE_KEY, MOTION_TRANSITION_KEY
from unisupermimic.scripts.train_velocity_command import env_override, motion_config
from unisupermimic.tasks.motion_tracking.g1.supermimic.evaluate import policy_from_checkpoint
from unisupermimic.tasks.motion_tracking.g1.supermimic.motion import CONTROL_DT
from unisupermimic.tasks.velocity_tracking.g1.supermimic.evaluate import load_run_config

DEFAULT_RL = Path("runs/rl_seed0")
DEFAULT_JOINT = Path("runs/joint_rl_seed0")


def training_setup(label: str, checkpoint: Path) -> dict:
    """Describe which objectives updated each module, independently of the weight check."""
    modules = (
        "motion_encoder",
        "shared_decoder",
        "velocity_encoder",
        "motion_critic",
        "velocity_critic",
        "world_model",
    )
    if label == "pretrained":
        return {
            "stage": "Original pretrained checkpoint; no downstream training",
            "updates": dict.fromkeys(modules, "Not trained in this comparison"),
        }
    cfg = load_run_config(checkpoint.parent)
    algo, training = cfg.algo, cfg.training
    method = algo.method
    frozen = training.get("freeze_motion", False)
    distillation = method == "distillation"
    amp = algo.get("amp_prior", False)
    profile = cfg.env.commands.motion.get("reward_profile", "baseline")
    motion_reward = "Motion tracking return"
    velocity_reward = motion_reward if distillation else f"Velocity tracking return (`{profile}`)"
    if amp:
        velocity_reward += " + AMP style reward"
    alignment = float(algo.get("alignment_weight", 0))
    teacher_weight = float(algo.get("teacher_weight", 0))
    velocity_actor = velocity_reward
    if alignment and not distillation:
        velocity_actor += f" + reference-command latent alignment (weight {alignment:g})"
    if teacher_weight:
        velocity_actor += f" + frozen Motion teacher action loss (weight {teacher_weight:g})"
    return {
        "stage": "Downstream training",
        "method": method,
        "source_checkpoint": str(training.source_checkpoint),
        "resume_checkpoint": training.get("resume_checkpoint"),
        "warm_start_checkpoint": training.get("warm_start_checkpoint"),
        "seed": int(algo.seed),
        "configured_updates": int(algo.iterations),
        "reference_clips": len(cfg.env.commands.motion.motion_files),
        "motion_envs": int(algo.motion_num_envs),
        "velocity_envs": int(algo.num_envs),
        "amp": bool(amp),
        "teacher_weight": teacher_weight,
        "updates": {
            "motion_encoder": "Frozen" if frozen else motion_reward,
            "shared_decoder": (
                "Frozen"
                if frozen
                else f"{motion_reward} + {velocity_reward}"
                if method == "joint_rl"
                else motion_reward
            ),
            "velocity_encoder": velocity_actor,
            "motion_critic": "Not fitted" if frozen else f"TD(λ) targets from {motion_reward}",
            "velocity_critic": f"TD(λ) targets from {velocity_reward}",
            "world_model": "Prediction loss on simulator replay"
            if algo.get("finetune_wm", False)
            else "Frozen",
        },
    }


def write_report(output: Path, rows: list[dict], weights: dict, scopes: dict) -> None:
    with (output / "per_clip.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    setups = {
        label: training_setup(label, Path(path)) for label, path in scopes["checkpoints"].items()
    }
    weight_report = {
        label: {**changes, "training": setups[label]} for label, changes in weights.items()
    }
    (output / "weights.json").write_text(
        json.dumps(weight_report, indent=2, ensure_ascii=False) + "\n"
    )

    labels = list(weights)
    clips = {r["clip"] for r in rows}
    common = clips - {r["clip"] for r in rows if not r["completed"]}
    lines = [
        "# Motion tracking retention",
        "",
        "Paired MuJoCo rollouts from the same reference frames. Each policy uses its Motion interface, not Velocity.",
        scopes["protocol"],
        "Normalized return divides by the full planned window's maximum reward, including on failures.",
        f"Tracking errors average only the {len(common)} windows completed by all policies; all failures are counted separately.",
        "A termination means the Motion hard tracking criterion fired; it is not necessarily a physical fall.",
        "",
        "| Method | Completed | Hard terminations | Normalized return ↑ | Joint MAE (deg) ↓ | Root position error (cm) ↓ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label in labels:
        selected = [r for r in rows if r["method"] == label]
        matched = [r for r in selected if r["clip"] in common]
        errors = (
            (
                f"{mean(r['joint_mae_deg'] for r in matched):.2f} | "
                f"{mean(r['root_error_cm'] for r in matched):.2f}"
            )
            if matched
            else "— | —"
        )
        lines.append(
            f"| {label} | {sum(r['completed'] for r in selected)}/{len(selected)} | "
            f"{sum(r['terminated'] for r in selected)} | "
            f"{mean(r['normalized_return'] for r in selected):.3f} | {errors} |"
        )
    lines.extend(
        [
            "",
            "## What was trained and with which objective",
            "",
            "This table describes downstream training, not what runs during Motion evaluation. A frozen module can still pass gradients to the Velocity Encoder.",
            "",
            "| Method | Motion Encoder | Shared Decoder | Velocity Encoder | Motion Critic | Velocity Critic | World Model |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for label in labels:
        lines.append(f"| {label} | " + " | ".join(setups[label]["updates"].values()) + " |")
    lines.extend(["", "Training sources and budget:"])
    for label in labels:
        setup = setups[label]
        if label == "pretrained":
            lines.append(
                f"- `{label}`: original checkpoint `{Path(scopes['checkpoints'][label]).name}`; evaluation only."
            )
            continue
        start = (
            f"resume `{setup['resume_checkpoint']}`"
            if setup["resume_checkpoint"]
            else f"warm start `{setup['warm_start_checkpoint']}`"
            if setup["warm_start_checkpoint"]
            else "no resume or warm start"
        )
        lines.append(
            f"- `{label}`: source `{setup['source_checkpoint']}`, {start}; {setup['reference_clips']} reference clips, "
            f"{setup['configured_updates']} configured updates, seed {setup['seed']}, AMP {'on' if setup['amp'] else 'off'}; "
            f"{setup['motion_envs']} Motion and {setup['velocity_envs']} Velocity simulation environments."
        )
    lines.extend(
        [
            "",
            "## Parameter check against the original pretrained checkpoint",
            "",
            "`weights.json` stores this equality check and the training setup, not model tensors. `true` means at least one parameter differs. The check covers the Motion Encoder and shared Decoder, not the Velocity Encoder or critics.",
            "",
            "| Method | Motion Encoder weights changed | Shared Decoder weights changed |",
            "|---|---|---|",
        ]
    )
    for label in labels:
        changes = weights[label]
        lines.append(f"| {label} | {changes['encoder_changed']} | {changes['decoder_changed']} |")
    lines.extend(
        [
            "",
            "## Normalized return by clip",
            "",
            "| Clip | " + " | ".join(labels) + " |",
            "|---|" + "---:|" * len(labels),
        ]
    )
    table = {(r["method"], r["clip"]): r for r in rows}
    for clip in sorted(clips):
        cells = []
        for label in labels:
            r = table[label, clip]
            status = "" if r["completed"] else " (early stop)"
            cells.append(f"{r['normalized_return']:.3f}{status}")
        lines.append(f"| {clip} | " + " | ".join(cells) + " |")
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/lafan1_ckpt_012000.pt"))
    parser.add_argument("--rl", type=Path, default=DEFAULT_RL)
    parser.add_argument("--joint-rl", type=Path, default=DEFAULT_JOINT)
    parser.add_argument("--frozen-motion", type=Path, help="include the frozen Motion RL run")
    parser.add_argument("--amp", type=Path, help="include the RL + AMP run")
    parser.add_argument(
        "--run",
        action="append",
        nargs=2,
        metavar=("LABEL", "RUN_DIR"),
        help="evaluate these downstream runs instead of the preset runs; pretrained is always included",
    )
    parser.add_argument("--output", type=Path, default=Path("eval/diagnostics/motion"))
    parser.add_argument("--motion-files", nargs="+", type=Path, help="override the reference clips")
    parser.add_argument("--seconds", type=float, default=5.0, help="centered window per clip")
    parser.add_argument("--num-envs", type=int, default=8)
    args = parser.parse_args()
    if not 0 < args.seconds or args.num_envs < 1:
        parser.error("--seconds and --num-envs must be positive")
    if args.run:
        runs = {label: Path(path) for label, path in args.run}
        if len(runs) != len(args.run) or "pretrained" in runs:
            parser.error("--run labels must be unique; pretrained is reserved")
    else:
        runs = {"rl": args.rl, "joint_rl": args.joint_rl}
        if args.frozen_motion is not None:
            runs["frozen_motion"] = args.frozen_motion
        if args.amp is not None:
            runs["rl_amp"] = args.amp
    paths = {"pretrained": args.source, **{k: p / "last.pt" for k, p in runs.items()}}
    run_dirs = runs.values()
    configs = [load_run_config(path) for path in run_dirs]
    if any(c.env.scene.model_file != configs[0].env.scene.model_file for c in configs[1:]):
        raise ValueError("All runs must use the same G1 model")
    cfg = motion_config(configs[0])
    command = cfg.env.commands.motion
    training_files = [
        {Path(f).resolve() for f in c.env.commands.motion.motion_files} for c in configs
    ]
    if args.motion_files:
        command.motion_files = [str(f) for f in args.motion_files]
    refs = list(command.motion_files)
    overlap = sum(Path(f).resolve() in set().union(*training_files) for f in refs)
    command.eval_mode = True
    command.reset_noise = False
    # The evaluator enforces a reference window that never crosses a clip boundary.
    for name in ("timeout", "clip_end"):
        cfg.env.terminations.pop(name, None)
    nenv = min(args.num_envs, len(refs))
    ensure_registries()
    torch.set_num_threads(2)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    protocol = (
        f"One centered window (up to {args.seconds:g} s) per clip; {overlap}/{len(refs)} input files "
        "overlap the evaluated RL runs' training by path. This does not check pretraining overlap."
    )
    scopes = {
        "protocol": protocol,
        "motion_files": refs,
        "checkpoints": {label: str(path.resolve()) for label, path in paths.items()},
    }
    (output / "config.json").write_text(json.dumps(scopes, indent=2) + "\n")
    env = create_env(
        cfg,
        num_envs=nenv,
        sim_backend="mujoco",
        task_name="G1SuperMimic",
        env_cfg_override=env_override(cfg),
    )
    rows: list[dict] = []
    weights: dict = {}
    try:
        mdp = env.motion_mdp
        lib = mdp.motion
        device = torch.device(env.device)
        steps = torch.minimum(
            lib.clip_len - 1,
            torch.full_like(lib.clip_len, max(1, round(args.seconds / CONTROL_DT))),
        )
        if not bool((steps > 0).all()) or len(set(lib.names)) != len(lib.names):
            raise ValueError("Motion clips must have unique names and at least two frames")
        starts = lib.clip_start + (lib.clip_len - 1 - steps) // 2
        paired = {}
        source_weights = None
        for label, path in paths.items():
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            policy = policy_from_checkpoint(mdp, checkpoint, device)
            goal_frames = int(checkpoint["args"]["goal_frames"])
            del checkpoint
            networks.AMP_DTYPE = None
            blocks = {
                name: list(module.parameters())
                for name, module in (("encoder", policy.enc), ("decoder", policy.dec))
            }
            if source_weights is None:
                source_weights = {
                    name: [p.cpu().clone() for p in params] for name, params in blocks.items()
                }
            weights[label] = {
                f"{name}_changed": len(params) != len(source_weights[name])
                or any(not torch.equal(p.cpu(), q) for p, q in zip(params, source_weights[name]))
                for name, params in blocks.items()
            }
            for first in range(0, len(lib.names), nenv):
                size = min(nenv, len(lib.names) - first)
                ids = torch.arange(first, first + size, device=device)
                ids = torch.cat((ids, ids[-1:].expand(nenv - size)))
                env.reset(seed=0)
                _, info = env.reset_to_frames(starts[ids])
                current = info[MOTION_STATE_KEY]
                for name in ("s", "f", "xi", "a_prev"):
                    initial = paired.setdefault((first, name), current[name].clone())
                    torch.testing.assert_close(initial, current[name], atol=0, rtol=0)
                planned = steps[ids]
                active = torch.arange(nenv, device=device) < size
                count = torch.zeros_like(planned)
                terminated = torch.zeros_like(active)
                sums = torch.zeros((3, nenv), dtype=torch.float64, device=device)
                history = None
                while bool(active.any()):
                    f = current["f"]
                    obs = mdp.obs(
                        unflatten_state(current["s"]), current["a_prev"], current["xi"], f
                    )
                    history = append_history(history, obs, policy.hist)
                    result = env.step(policy(history, mdp.goal(f, goal_frames)))
                    tr = result.info[MOTION_TRANSITION_KEY]
                    actual = unflatten_state(tr["s1"])
                    ref = lib.ref_state(torch.minimum(f + 1, lib.clip_end[lib.clip_id[f]]))
                    values = torch.stack(
                        (
                            tr["r"],
                            (actual[4] - ref[4]).abs().mean(dim=-1),
                            (actual[0] - ref[0]).norm(dim=-1),
                        )
                    )
                    sums += torch.where(active, values, 0)
                    count += active
                    terminated |= active & tr["term"]
                    active &= (count < planned) & ~tr["done"]
                    current = result.info[MOTION_STATE_KEY]
                for i in range(size):
                    n, horizon = int(count[i]), int(planned[i])
                    ret, joint, root = sums[:, i].tolist()
                    rows.append(
                        dict(
                            method=label,
                            clip=lib.names[first + i],
                            start_offset=int(starts[ids[i]] - lib.clip_start[ids[i]]),
                            planned_steps=horizon,
                            steps=n,
                            terminated=bool(terminated[i]),
                            completed=n == horizon and not bool(terminated[i]),
                            normalized_return=ret / (horizon * mdp.max_step_reward),
                            joint_mae_deg=joint / n * (180 / torch.pi),
                            root_error_cm=root / n * 100,
                        )
                    )
            print(f"{label}: {len(lib.names)} Motion windows", flush=True)
    finally:
        try:
            env.close()
        finally:
            env.backend.close()
    write_report(output, rows, weights, scopes)
    print(output / "report.md")


if __name__ == "__main__":
    main()
