"""AMP demonstration pipeline: extract LAFAN1 candidates, then review them in Viser."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from queue import SimpleQueue

import numpy as np

DEFAULT_SOURCE = Path("src/unisupermimic/assets/motions/g1/lafan1_supermimic")
FPS = 30
TARGET_FRAMES = 90
HARD_MIN_FRAMES = 45
PAD_FRAMES = 10
MIN_BEHAVIOUR_FRAMES = 15
MIN_ROOT_HEIGHT = 0.62
ARMS_OUT_ROLL = 0.9
MIN_UPRIGHT = float(np.cos(np.deg2rad(35.0)))
LABELS = ("stand", "walk", "run", "side_left", "side_right", "turn_left", "turn_right")
SCARCITY = ("side_left", "side_right", "run", "turn_left", "turn_right", "walk", "stand")
MIN_COVERAGE = {"run": 0.85}
PADDED = {"run", "side_left", "side_right", "turn_left", "turn_right"}
MAX_MEAN_TURN = {"walk": 1.0, "run": 1.0}
DEFAULT_CAPS = {
    "stand": 30,
    "walk": 50,
    "run": 20,
    "side_left": 20,
    "side_right": 20,
    "turn_left": 25,
    "turn_right": 25,
}


def motion_features(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-transition heading-frame velocity; per-frame root up and height."""
    quat = rows[:, 3:7]
    norms = np.linalg.norm(quat, axis=1, keepdims=True)
    if np.any(norms < 1e-6):
        raise ValueError("Invalid root quaternion")
    x, y, z, w = (quat / norms).T
    yaw = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y**2 + z**2)))
    heading = (yaw[:-1] + yaw[1:]) / 2
    dx, dy = (np.diff(rows[:, :2], axis=0) * FPS).T
    c, s = np.cos(heading), np.sin(heading)
    velocities = np.column_stack((c * dx + s * dy, -s * dx + c * dy, np.diff(yaw) * FPS))
    return velocities, 1 - 2 * (x**2 + y**2), rows[:, 2]


def label_transitions(velocity: np.ndarray) -> np.ndarray:
    """Assign one label per transition; ``""`` means no label."""
    vx, vy, wz = velocity.T
    planar = np.hypot(vx, vy)
    out = np.full(len(vx), "", dtype=object)
    masks = {
        "stand": (planar <= 0.08) & (np.abs(wz) <= 0.12),
        "walk": (vx >= 0.35) & (vx < 1.30),
        "run": vx >= 1.30,
        "side_left": (vy >= 0.15)
        & (planar >= 0.25)
        & (np.abs(vx) <= 0.80 * np.abs(vy))
        & (np.abs(wz) <= 0.80),
        "side_right": (-vy >= 0.15)
        & (planar >= 0.25)
        & (np.abs(vx) <= 0.80 * np.abs(vy))
        & (np.abs(wz) <= 0.80),
        "turn_left": (wz >= 0.40) & (planar <= 0.30),
        "turn_right": (-wz >= 0.40) & (planar <= 0.30),
    }
    for label in LABELS:
        keep = masks[label] & (out == "")
        out[keep] = label
    return out


def maximal_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    runs, start = [], None
    for index, value in enumerate(mask):
        if value and start is None:
            start = index
        elif not value and start is not None:
            runs.append((start, index))
            start = None
    if start is not None:
        runs.append((start, len(mask)))
    return runs


def pad_window(a: int, b: int, valid: np.ndarray, pad: bool) -> list[tuple[int, int, int]]:
    """Center the behaviour in a window; also report how much of the window it fills."""
    behaviour = b - a
    if behaviour < MIN_BEHAVIOUR_FRAMES:
        return []
    if behaviour >= 2 * TARGET_FRAMES:
        count = max(1, round(behaviour / TARGET_FRAMES))
        edges = np.linspace(a, b, count + 1).round().astype(int)
        return [
            (int(edges[i]), int(edges[i + 1]), int(edges[i + 1] - edges[i])) for i in range(count)
        ]
    desired = behaviour
    if pad:
        desired = min(TARGET_FRAMES, max(behaviour + 2 * PAD_FRAMES, round(behaviour / 0.6)))
    need = desired - behaviour
    left_reach = right_reach = 0
    while left_reach + right_reach < need:
        grew = False
        if a - left_reach > 0 and valid[a - left_reach - 1]:
            left_reach += 1
            grew = True
        if (
            left_reach + right_reach < need
            and b + right_reach < len(valid)
            and valid[b + right_reach]
        ):
            right_reach += 1
            grew = True
        if not grew:
            break
    start, end = a - left_reach, b + right_reach
    if end - start < HARD_MIN_FRAMES:
        return []
    return [(start, end, min(b, end) - max(a, start))]


def select(clips: list[dict], cap: int) -> list[dict]:
    """Round-robin over source files so kept windows do not cluster in one motion."""
    ordered = lambda items: sorted(  # noqa: E731
        items, key=lambda c: (c["label"], c["source"], c["start_frame"])
    )
    if cap <= 0 or len(clips) <= cap:
        return ordered(clips)
    by_source: dict[str, list[dict]] = defaultdict(list)
    for clip in clips:
        by_source[clip["source"]].append(clip)
    sources = sorted(by_source, key=lambda name: -len(by_source[name]))
    for windows in by_source.values():
        windows.sort(key=lambda c: c["end_frame_exclusive"] - c["start_frame"], reverse=True)
    kept: list[dict] = []
    depth = 0
    while len(kept) < cap:
        progressed = False
        for name in sources:
            if depth < len(by_source[name]):
                kept.append(by_source[name][depth])
                progressed = True
                if len(kept) == cap:
                    break
        if not progressed:
            break
        depth += 1
    return ordered(kept)


def prepare(source: Path, output: Path, caps: dict[str, int], dry_run: bool) -> dict:
    paths = sorted(source.glob("*.csv"))
    if len(paths) != 40:
        raise ValueError(f"Expected the complete 40-clip LAFAN1 library, found {len(paths)}")
    if not dry_run:
        output.mkdir(parents=True, exist_ok=False)

    sources, candidates = [], []
    for path in paths:
        raw = path.read_bytes()
        lines = [
            line for line in raw.splitlines() if line.strip() and not line.lstrip().startswith(b"#")
        ]
        rows = np.loadtxt(lines, delimiter=",", ndmin=2)
        if rows.shape[1] != 36 or len(rows) < 2 or not np.isfinite(rows).all():
            raise ValueError(f"Expected finite G1 poses in a 36-column CSV: {path}")
        velocity, upright, height = motion_features(rows)
        # Every LAFAN1 take opens with an arms-out calibration pose; drop those frames.
        arms_out = (np.abs(rows[:-1, 7 + 16]) > ARMS_OUT_ROLL) & (
            np.abs(rows[:-1, 7 + 23]) > ARMS_OUT_ROLL
        )
        valid = (height[:-1] >= MIN_ROOT_HEIGHT) & (upright[:-1] >= MIN_UPRIGHT) & ~arms_out
        labels = label_transitions(velocity)
        labels[~valid] = ""
        subject = path.stem.rsplit("_", 1)[-1]
        family = "".join(ch for ch in path.stem.split("_")[0] if not ch.isdigit())
        sources.append(
            dict(
                file=path.name,
                sha256=hashlib.sha256(raw).hexdigest(),
                frames=len(rows),
                subject=subject,
                family=family,
            )
        )
        per_source = []
        for label in LABELS:
            for run_start, run_end in maximal_runs(labels == label):
                pad = label in PADDED
                for start, end, covered in pad_window(run_start, run_end, valid, pad):
                    if covered / (end - start) < MIN_COVERAGE.get(label, 0.5):
                        continue
                    segment = velocity[max(start, run_start) : min(end, run_end)]
                    mean = segment.mean(axis=0)
                    if abs(mean[2]) > MAX_MEAN_TURN.get(label, np.inf):
                        continue
                    per_source.append(
                        dict(
                            file=(
                                Path(label) / f"{path.stem}_{start:06d}_{end:06d}.csv"
                            ).as_posix(),
                            label=label,
                            source=path.name,
                            subject=subject,
                            family=family,
                            start_frame=start,
                            end_frame_exclusive=end,
                            behavior_frames=covered,
                            coverage=round(covered / (end - start), 3),
                            mean_vx_vy_yaw=mean.tolist(),
                            min_root_height=float(height[start:end].min()),
                            _lines=lines,
                        )
                    )
        candidates.extend(per_source)

    chosen: list[dict] = []
    for label in LABELS:
        pool = [c for c in candidates if c["label"] == label]
        chosen.extend(select(pool, caps.get(label, 0)))
    # Overlapping windows inside one source would duplicate the same seconds.
    # Scarce behaviours keep their slot; the rest is dropped.
    by_source: dict[str, list[dict]] = defaultdict(list)
    for clip in chosen:
        by_source[clip["source"]].append(clip)
    selected: list[dict] = []
    for windows in by_source.values():
        taken: list[tuple[int, int]] = []
        for clip in sorted(
            windows,
            key=lambda c: (SCARCITY.index(c["label"]), -c["coverage"], c["start_frame"]),
        ):
            span = (clip["start_frame"], clip["end_frame_exclusive"])
            if all(span[1] <= a or b <= span[0] for a, b in taken):
                taken.append(span)
                selected.append(clip)

    for clip in selected:
        name = clip["file"]
        start, end = clip["start_frame"], clip["end_frame_exclusive"]
        if dry_run:
            clip.pop("_lines")
        else:
            (output / name).parent.mkdir(exist_ok=True)
            (output / name).write_bytes(b"\n".join(clip.pop("_lines")[start:end]) + b"\n")

    counts = Counter(c["label"] for c in selected)
    report = {}
    for label in LABELS:
        pool = [c for c in candidates if c["label"] == label]
        report[label] = dict(
            candidates=len(pool),
            seconds=round(sum(c["end_frame_exclusive"] - c["start_frame"] for c in pool) / FPS, 1),
            sources=len({c["source"] for c in pool}),
            subjects=len({c["subject"] for c in pool}),
            kept=counts[label],
        )
    manifest = dict(
        status="candidate_unreviewed",
        version=4,
        source_fps=FPS,
        window_frames=dict(target=TARGET_FRAMES, hard_min=HARD_MIN_FRAMES),
        rules=dict(
            min_root_height=MIN_ROOT_HEIGHT,
            min_upright=round(MIN_UPRIGHT, 4),
            excluded="both |shoulder_roll| > 0.9 rad (LAFAN1 arms-out opening pose)",
            stand="planar<=0.08 m/s and |wz|<=0.12 rad/s",
            walk="0.35<=vx<1.30 m/s (any heading change)",
            run="vx>=1.30 m/s (any heading change)",
            side="|vy|>=0.15, planar>=0.25, |vx|<=0.80|vy|, |wz|<=0.80",
            turn="|wz|>=0.40 rad/s, planar<=0.30 m/s",
        ),
        caps=caps,
        sources=sources,
        coverage=report,
        counts={label: counts[label] for label in LABELS},
        clips=selected,
    )
    if not dry_run:
        (output / "manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n"
        )
    print(json.dumps(dict(coverage=report, counts=manifest["counts"]), indent=2))
    return manifest


def _manifest(directory: Path) -> tuple[dict, str]:
    raw = (directory / "manifest.json").read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _decisions(directory: Path, digest: str) -> dict[str, str]:
    """Last decision per clip; a cleared mark removes the clip from the dict."""
    decisions: dict[str, str] = {}
    path = directory / "review.jsonl"
    if not path.is_file():
        return decisions
    for line in path.read_text().splitlines():
        record = json.loads(line)
        if record["manifest_sha256"] != digest:
            continue
        if record["decision"] is None:
            decisions.pop(record["file"], None)
        else:
            decisions[record["file"]] = record["decision"]
    return decisions


def _pose_ok(rows: np.ndarray) -> bool:
    """Reject clips containing the arms-out opening pose or a fallen/tilted root."""
    _, upright, height = motion_features(rows)
    arms_out = (np.abs(rows[:, 7 + 16]) > ARMS_OUT_ROLL) & (np.abs(rows[:, 7 + 23]) > ARMS_OUT_ROLL)
    return bool(
        np.all(height >= MIN_ROOT_HEIGHT)
        and np.all(upright >= MIN_UPRIGHT)
        and not np.any(arms_out)
    )


def merge(base: Path, extra: Path, output: Path, overlap: float) -> dict:
    """Combine two reviewed candidate sets, keeping accepted and disjoint windows."""
    base_manifest, base_digest = _manifest(base)
    extra_manifest, extra_digest = _manifest(extra)
    base_decisions = _decisions(base, base_digest)
    extra_decisions = _decisions(extra, extra_digest)
    output.mkdir(parents=True, exist_ok=False)

    counts: Counter[str] = Counter()
    kept: list[dict] = []
    spans: dict[str, list[tuple[int, int]]] = defaultdict(list)

    def add(directory: Path, clip: dict, provenance: str) -> None:
        name = clip["file"]
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((directory / name).read_bytes())
        record = dict(clip)
        record["provenance"] = provenance
        record.setdefault(
            "family", "".join(ch for ch in record["source"].split("_")[0] if not ch.isdigit())
        )
        kept.append(record)
        spans[clip["source"]].append((clip["start_frame"], clip["end_frame_exclusive"]))
        counts[clip["label"]] += 1

    for clip in base_manifest["clips"]:
        if base_decisions.get(clip["file"]) == "accept":
            add(base, clip, "base")
    dropped = dict(no_review=0, duplicate=0, pose=0)
    for clip in extra_manifest["clips"]:
        if extra_decisions.get(clip["file"]) != "accept":
            dropped["no_review"] += 1
            continue
        a, b = clip["start_frame"], clip["end_frame_exclusive"]
        if any(
            max(0, min(b, y) - max(a, x)) / min(b - a, y - x) >= overlap
            for x, y in spans.get(clip["source"], [])
        ):
            dropped["duplicate"] += 1
            continue
        rows = np.loadtxt((extra / clip["file"]).read_bytes().splitlines(), delimiter=",", ndmin=2)
        if not _pose_ok(rows):
            dropped["pose"] += 1
            continue
        add(extra, clip, "extra")

    if len({clip["file"] for clip in kept}) != len(kept):
        raise ValueError("Merged clips must have unique paths")
    manifest = dict(
        status="main",
        version=1,
        source_fps=base_manifest["source_fps"],
        base=str(base),
        extra=str(extra),
        overlap_threshold=overlap,
        rules=base_manifest["rules"],
        sources=base_manifest["sources"],
        counts={label: counts[label] for label in LABELS},
        dropped=dropped,
        clips=kept,
    )
    raw = json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    (output / "manifest.json").write_text(raw)
    digest = hashlib.sha256(raw.encode()).hexdigest()
    with (output / "review.jsonl").open("w", encoding="utf-8") as handle:
        for clip in kept:
            handle.write(
                json.dumps(dict(file=clip["file"], decision="accept", manifest_sha256=digest))
                + "\n"
            )
    print(json.dumps(dict(counts=manifest["counts"], dropped=dropped, kept=len(kept)), indent=2))
    return manifest


def extract_main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--dry-run", action="store_true", help="Report coverage without writing files"
    )
    parser.add_argument("--max-per-label", type=int, default=None, help="Override every label cap")
    parser.add_argument(
        "--merge",
        nargs=2,
        type=Path,
        metavar=("BASE", "EXTRA"),
        help="Merge two reviewed candidate sets instead of scanning the source library",
    )
    parser.add_argument(
        "--overlap", type=float, default=0.4, help="Max shared fraction per merged clip"
    )
    args = parser.parse_args()
    if args.merge is not None:
        if args.output is None:
            parser.error("--output is required with --merge")
        merge(args.merge[0], args.merge[1], args.output, args.overlap)
        return
    caps = dict(DEFAULT_CAPS)
    if args.max_per_label is not None:
        caps = {label: args.max_per_label for label in LABELS}
    if not args.dry_run and args.output is None:
        parser.error("--output is required unless --dry-run is set")
    prepare(args.source, args.output, caps, args.dry_run)


# ------------------------- Viser review stage --------------------------


import mujoco
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from unilab.base.config_adapter import create_env
from unilab.training import ensure_registries

import unisupermimic
from unisupermimic.rl.algos.supermimic import networks
from unisupermimic.rl.algos.supermimic.geometry import unflatten_state
from unisupermimic.rl.contracts.supermimic import MOTION_STATE_KEY, MOTION_TRANSITION_KEY
from unisupermimic.scripts.train_supermimic import build_env_override
from unisupermimic.tasks.motion_tracking.g1.supermimic.evaluate import load_policy
from unisupermimic.tasks.motion_tracking.g1.supermimic.motion import CONTROL_DT
from unisupermimic.tasks.motion_tracking.g1.supermimic.render import flattened_qpos, reference_qpos

DEFAULT_MANIFEST = Path("data/lafan1_amp_candidates_v1/manifest.json")


def load_manifest(path: Path) -> tuple[dict, list[Path], str]:
    raw = path.read_bytes()
    manifest = json.loads(raw)
    files = [(path.parent / item["file"]).resolve() for item in manifest["clips"]]
    root = path.parent.resolve()
    if not files or len({p.stem for p in files}) != len(files):
        raise ValueError("Expected a nonempty manifest with unique clip names")
    if any(not p.is_relative_to(root) or not p.is_file() for p in files):
        raise ValueError("A manifest clip is missing or outside the dataset directory")
    if len(files) != sum(manifest["counts"].values()):
        raise ValueError("Manifest counts do not match the number of clips")
    return manifest, files, hashlib.sha256(raw).hexdigest()


def rollout(env, policy, goal_frames: int, index: int) -> tuple[np.ndarray, np.ndarray, bool]:
    mdp = env.motion_mdp
    motion = mdp.motion
    frames = torch.arange(
        int(motion.clip_start[index]), int(motion.clip_end[index]) + 1, device=env.device
    )
    _, info = env.reset_to_frames(frames[:1])
    current = info[MOTION_STATE_KEY]
    history = None
    poses = [flattened_qpos(current["s"])[0].clone()]
    terminated = False
    for frame in frames[:-1]:
        frame = frame.reshape(1)
        obs = mdp.obs(unflatten_state(current["s"]), current["a_prev"], current["xi"], frame)[
            :, None
        ]
        history = (
            obs.repeat(1, policy.hist, 1)
            if history is None
            else torch.cat((history[:, 1:], obs), 1)
        )
        result = env.step(policy(history, mdp.goal(frame, goal_frames)))
        transition = result.info[MOTION_TRANSITION_KEY]
        poses.append(flattened_qpos(transition["s1"])[0].clone())
        if bool(transition["done"][0]):
            terminated = bool(transition["term"][0])
            break
        current = result.info[MOTION_STATE_KEY]
    return (
        reference_qpos(motion, frames).cpu().numpy(),
        torch.stack(poses).cpu().numpy(),
        terminated,
    )


def serve(args, manifest, digest, env, policy, goal_frames, scene_path) -> None:
    import viser
    from unilab.visualization.viser_scene import MujocoViserScene

    clips = manifest["clips"]
    review_path = args.manifest.with_name("review.jsonl")
    labels = [f"{i + 1:03d} | {c['label']} | {Path(c['file']).stem}" for i, c in enumerate(clips)]
    index_for = {name: i for i, name in enumerate(labels)}
    reviewed = {}
    if review_path.is_file():
        for line in review_path.read_text().splitlines():
            record = json.loads(line)
            if record["manifest_sha256"] == digest:
                if record["decision"] is None:
                    reviewed.pop(record["file"], None)
                else:
                    reviewed[record["file"]] = record["decision"]

    def next_unreviewed(index: int) -> int:
        order = [(index + step) % len(clips) for step in range(1, len(clips) + 1)]
        return next((i for i in order if clips[i]["file"] not in reviewed), index)

    model = mujoco.MjModel.from_xml_path(str(scene_path))
    ref_model = mujoco.MjModel.from_xml_path(str(scene_path))
    ref_model.geom_rgba[:] = (0.24, 0.61, 1.0, 0.30)
    data, ref_data = mujoco.MjData(model), mujoco.MjData(ref_model)
    server = viser.ViserServer(host="127.0.0.1", port=args.port, label="LAFAN1 motion review")
    try:
        server.initial_camera.position = (4.5, -5.5, 2.2)
        server.initial_camera.look_at = (0, 0, 0.75)
        live = MujocoViserScene(server, model, name_prefix="/policy")
        ref_scene = MujocoViserScene(
            server, ref_model, name_prefix="/reference", render_plane=False
        )
        gui = server.gui
        gui.add_markdown("**Blue: source reference. Solid: original Motion policy.**")
        gui.add_markdown(
            " · ".join(f"{label}: {count}" for label, count in manifest["counts"].items())
        )
        select = gui.add_dropdown(
            "Clip", tuple(labels), initial_value=labels[next_unreviewed(len(clips) - 1)]
        )
        details = gui.add_text("Source and review", "", disabled=True)
        progress = gui.add_text("Reviewed", "", disabled=True)
        status = gui.add_text("Playback", "", disabled=True)
        paused = gui.add_checkbox("Pause", False)
        events: SimpleQueue[tuple[str, str]] = SimpleQueue()
        for action in ("Previous", "Next", "Replay", "Accept", "Reject", "Clear mark"):
            gui.add_button(action).on_click(
                lambda _, action=action: events.put((action, select.value))
            )

        active = -1
        i = frame = 0
        started = time.monotonic()
        with review_path.open("a", encoding="utf-8") as output:
            while not args.seconds or time.monotonic() - started < args.seconds:
                tick = time.monotonic()
                while not events.empty():
                    action, selected = events.get()
                    i = index_for[selected]
                    if action in ("Next", "Previous"):
                        select.value = labels[(i + (1 if action == "Next" else -1)) % len(clips)]
                    elif action == "Replay":
                        frame = 0
                    else:
                        key = clips[i]["file"]
                        decision = {"Accept": "accept", "Reject": "reject", "Clear mark": None}[
                            action
                        ]
                        output.write(
                            json.dumps(dict(file=key, decision=decision, manifest_sha256=digest))
                            + "\n"
                        )
                        output.flush()
                        if decision is None:
                            reviewed.pop(key, None)
                        else:
                            reviewed[key] = decision
                            if select.value == selected:
                                select.value = labels[next_unreviewed(i)]
                i = index_for[select.value]
                clip = clips[i]
                if i != active:
                    reference, poses, terminated = rollout(env, policy, goal_frames, i)
                    # Center the path once for display, without moving the camera or changing the rollout.
                    xy = reference[:, :2]
                    center = (xy.min(axis=0) + xy.max(axis=0)) / 2
                    reference[:, :2] -= center
                    poses[:, :2] -= center
                    frame, active = 0, i
                details.value = f"{clip['source']} [{clip['start_frame']}, {clip['end_frame_exclusive']}) | {reviewed.get(clip['file']) or 'unreviewed'}"
                progress.value = f"{sum(bool(v) for v in reviewed.values())} / {len(clips)}"
                ref_frame = min(frame, len(reference) - 1)
                status.value = f"{ref_frame * CONTROL_DT:.2f} s" + (
                    f" | Policy ended at {(len(poses) - 1) * CONTROL_DT:.2f} s; blue reference continues"
                    if (terminated or len(poses) < len(reference)) and ref_frame >= len(poses) - 1
                    else ""
                )
                data.qpos[:] = poses[min(ref_frame, len(poses) - 1)]
                ref_data.qpos[:] = reference[ref_frame]
                mujoco.mj_kinematics(model, data)
                mujoco.mj_kinematics(ref_model, ref_data)
                live.update(data)
                ref_scene.update(ref_data)
                if not paused.value and server.get_clients():
                    frame = (frame + 1) % (len(reference) + 25)
                time.sleep(max(0, CONTROL_DT - (time.monotonic() - tick)))
    finally:
        server.stop()


@torch.inference_mode()
def review_main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/lafan1_ckpt_012000.pt"))
    parser.add_argument("--port", type=int, default=8082)
    parser.add_argument("--seconds", type=float, default=0, help="Optional viewer smoke-test limit")
    args = parser.parse_args()
    manifest, paths, digest = load_manifest(args.manifest)
    ensure_registries()
    torch.set_num_threads(2)
    config_dir = Path(unisupermimic.__file__).resolve().parent / "conf" / "supermimic"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(config_name="config", overrides=["task=g1_super_mimic/mujoco"])
    cfg.env.commands.motion.motion_files = [str(path) for path in paths]
    cfg.env.commands.motion.src_fps = manifest["source_fps"]
    env = create_env(
        cfg,
        num_envs=1,
        task_name="G1SuperMimic",
        sim_backend="mujoco",
        env_cfg_override=build_env_override(cfg, eval_mode=True, learner_device="cpu"),
    )
    try:
        checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
        policy = load_policy(env, checkpoint, "cpu")
        networks.AMP_DTYPE = None
        if list(env.motion_mdp.motion.names) != [p.stem for p in paths]:
            raise RuntimeError("The motion loader did not preserve manifest order")
        serve(
            args,
            manifest,
            digest,
            env,
            policy,
            int(checkpoint["args"]["goal_frames"]),
            Path(cfg.env.scene.model_file),
        )
    except KeyboardInterrupt:
        pass
    finally:
        try:
            env.close()
        finally:
            env.backend.close()


def restore_clips() -> None:
    parser = argparse.ArgumentParser(description="Rebuild the reviewed AMP clips from LAFAN1")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=Path("data/lafan1_amp_main"))
    args = parser.parse_args()
    selection = json.loads(Path(__file__).with_name("amp_clips.json").read_text())
    clips = []
    contents = {}
    for name, expected in selection.items():
        source, start, end = Path(name).stem.rsplit("_", 2)
        raw = (args.source / f"{source}.csv").read_bytes()
        frames = [
            line for line in raw.splitlines() if line.strip() and not line.lstrip().startswith(b"#")
        ]
        data = b"\n".join(frames[int(start) : int(end)]) + b"\n"
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"LAFAN1 frame mismatch for {name}")
        contents[name] = data
        clips.append(
            dict(
                file=name,
                label=Path(name).parent.name,
                source=f"{source}.csv",
                start_frame=int(start),
                end_frame_exclusive=int(end),
            )
        )
    args.output.mkdir(parents=True)
    for name, data in contents.items():
        path = args.output / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
    counts = Counter(clip["label"] for clip in clips)
    manifest = json.dumps(dict(source_fps=FPS, counts=counts, clips=clips), indent=2).encode()
    (args.output / "manifest.json").write_bytes(manifest)
    digest = hashlib.sha256(manifest).hexdigest()
    with (args.output / "review.jsonl").open("w") as log:
        for name in selection:
            print(json.dumps(dict(file=name, decision="accept", manifest_sha256=digest)), file=log)
    print(f"Restored {len(clips)} clips in {args.output}")


def main() -> None:
    import sys

    argv = list(sys.argv)
    commands = {"extract": extract_main, "review": review_main, "restore": restore_clips}
    if len(argv) < 2 or argv[1] not in commands:
        raise SystemExit("usage: prepare_amp.py {restore|extract|review} [options ...]")
    sys.argv = argv[:1] + argv[2:]
    commands[argv[1]]()


if __name__ == "__main__":
    main()
