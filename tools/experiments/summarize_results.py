"""Report speed tracking, mean position error and Motion task completion."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from itertools import pairwise
from math import hypot
from pathlib import Path
from statistics import mean

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, MultipleLocator


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def table(header, rows) -> str:
    rule = "| " + " | ".join("---" for _ in header) + " |"
    body = ("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join(["| " + " | ".join(header) + " |", rule, *body])


def phase_average(values, boundaries):
    """Average over up to 15 samples, centered and clipped to the command phase."""
    return [
        mean(values[max(start, index - 7) : min(end, index + 8)])
        for start, end in pairwise(boundaries)
        for index in range(start, end)
    ]


def draw_tracking_panels(fig, methods, scenes):
    colors = ("#4C5157", "#28699A", "#3A8068", "#B94428")
    markers = ("o", "s", "^", "D")
    labels = ("XY error (m)", "Velocity error (m/s)")
    phase_labels = {"Step left": "Left", "Step right": "Right", "Forward + turn": "Walk + turn"}
    durations = [float(tracks[0][-1]["scene_time_s"]) for tracks in scenes.values()]
    with rc_context({"axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6}):
        axes = fig.subplots(
            2,
            len(scenes),
            sharex="col",
            sharey="row",
            squeeze=False,
            gridspec_kw={"width_ratios": durations},
        )
        fig.subplots_adjust(
            left=0.092,
            right=0.975,
            bottom=0.15,
            top=0.76,
            wspace=0.14,
            hspace=0.27,
        )
        for column, (scene, tracks) in enumerate(scenes.items()):
            reference = tracks[0]
            times = [float(row["scene_time_s"]) for row in reference]
            boundaries = [
                0,
                *(
                    index
                    for index, (before, after) in enumerate(pairwise(reference), start=1)
                    if before["phase"] != after["phase"]
                ),
                len(times),
            ]
            phases = [(0.0, reference[0]["phase"])] + [
                (times[index - 1], reference[index]["phase"]) for index in boundaries[1:-1]
            ]
            top = axes[0, column]
            top.set_title(scene, fontsize=11, loc="left", pad=20)
            for index, ((start, phase), (end, _)) in enumerate(
                pairwise([*phases, (times[-1], "")])
            ):
                top.axvspan(
                    start,
                    end,
                    1.045,
                    1.205,
                    clip_on=False,
                    edgecolor="none",
                    facecolor=("#eff2f4", "#e4e9ed")[index % 2],
                )
                top.text(
                    (start + end) / 2,
                    1.125,
                    phase_labels.get(phase, phase),
                    transform=top.get_xaxis_transform(),
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color="#303841",
                )
            for index, (method, rows) in enumerate(zip(methods, tracks)):
                vx, vy = (
                    [float(row[f"actual_{axis}"]) - float(row[f"command_{axis}"]) for row in rows]
                    for axis in ("vx", "vy")
                )
                series = (
                    [float(row["position_error_m"]) for row in rows],
                    list(map(hypot, vx, vy)),
                )
                for metric, (axis, values) in enumerate(zip(axes[:, column], series)):
                    axis.plot(
                        times,
                        phase_average(values, boundaries) if metric else values,
                        color=colors[index],
                        marker=markers[index],
                        markevery=(25 + 18 * index, 100),
                        markeredgecolor="white",
                        markeredgewidth=0.45,
                        markersize=3.2,
                        linewidth=1.3,
                        label=method,
                    )
            for row, axis in enumerate(axes[:, column]):
                for start, _ in phases[1:]:
                    axis.plot(
                        [start, start],
                        [0, 0.055],
                        transform=axis.get_xaxis_transform(),
                        color="#aeb7be",
                        linewidth=0.7,
                        zorder=1,
                    )
                axis.set_xlim(0, times[-1])
                axis.xaxis.set_major_locator(MultipleLocator(4))
                axis.yaxis.set_major_locator(MaxNLocator(nbins=3))
                axis.grid(axis="y", color="#e7ebee", linewidth=0.6)
                axis.set_axisbelow(True)
                axis.tick_params(length=2.5, width=0.6, labelsize=9, color="#6f7981")
                axis.tick_params(axis="x", bottom=row == 1)
                if column == 0:
                    axis.set_ylabel(labels[row])
            axes[-1, column].set_xlabel("Time (s)")
        handles, legend_labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(
            handles,
            legend_labels,
            loc="upper center",
            ncols=len(methods),
            frameon=False,
            handlelength=1.9,
            columnspacing=1.45,
        )
        return axes


def plot_tracking_errors(root, methods, scenes) -> None:
    groups = [slice(start, start + 4) for start in range(0, len(methods), 4)]
    with rc_context({"font.family": "STIXGeneral", "font.size": 10, "pdf.fonttype": 42}):
        fig = Figure(figsize=(7.4, 3.65 * len(groups)), facecolor="white")
        sections = fig.subfigures(len(groups), 1, squeeze=False)[:, 0]
        panels = [
            draw_tracking_panels(
                section, methods[group], {name: tracks[group] for name, tracks in scenes.items()}
            )
            for section, group in zip(sections, groups)
        ]
        for row_groups in zip(*panels):
            ymax = max(
                line.get_ydata().max()
                for row in row_groups
                for axis in row
                for line in axis.lines
                if not line.get_label().startswith("_")
            )
            for row in row_groups:
                row[0].set_ylim(0, ymax * 1.06 if ymax else 1)
        for suffix in ("pdf", "png"):
            fig.savefig(root / f"tracking_errors.{suffix}", dpi=240)


def velocity_results(root, methods):
    rows = [row for path in sorted(root.glob("velocity*/tracking.csv")) for row in read(path)]
    paired = {method: {} for method in methods}
    for row in rows:
        if row["method"] in paired:
            paired[row["method"]][row["case"], row["phase"]] = row
    keys = paired[methods[0]].keys()
    if not keys or any(trials.keys() != keys for trials in paired.values()):
        raise ValueError("Velocity tracking requires the same trials for every method")
    grid = [
        key
        for key in keys
        if paired[methods[0]][key]["group"] == "grid"
        and all(paired[method][key]["completed"] == "True" for method in methods)
    ]
    planes = [
        [key for key in grid if float(paired[methods[0]][key][axis]) == 0]
        for axis in ("target_yaw", "target_vy")
    ]
    scores = [
        [mean(float(paired[m][k]["score"]) for k in plane) for m in methods] for plane in planes
    ]
    axes = [
        [mean(float(paired[m][k][f"mae_{axis}"]) for k in grid) for m in methods]
        for axis in ("vx", "vy", "yaw")
    ]
    falls = [
        len({case for (case, _), row in paired[m].items() if row["trial_fell"] == "True"})
        for m in methods
    ]
    return scores, axes, falls, [len(plane) for plane in planes], len({case for case, _ in keys})


def aligned_rollouts(root, methods):
    traces = defaultdict(dict)
    for row in read(root / "video" / "velocity.csv"):
        if row["method"] in methods and int(row["step"]) > 0:
            traces[row["scene"], row["method"]][int(row["step"])] = row
    scenes, lengths = {}, []
    command_fields = ("scene_time_s", "phase", "command_vx", "command_vy", "command_yaw")
    for scene in dict.fromkeys(scene for scene, _ in traces):
        tracks = [traces[scene, method] for method in methods]
        steps = sorted(set.intersection(*(set(track) for track in tracks)))
        if not steps:
            raise ValueError(f"No shared rollout samples for {scene}")
        aligned = [[track[step] for step in steps] for track in tracks]
        for samples in zip(*aligned):
            if any(len({sample[field] for sample in samples}) > 1 for field in command_fields):
                raise ValueError(f"Rollout commands or timestamps differ across methods in {scene}")
        scenes[scene] = aligned
        lengths.append([len(track) for track in tracks])
    if not scenes:
        raise ValueError("No velocity rollout samples")
    return scenes, lengths


def position_results(scenes):
    errors = [
        [mean(float(row["position_error_m"]) for row in rows) for rows in tracks]
        for tracks in scenes.values()
    ]
    counts = [len(tracks[0]) for tracks in scenes.values()]
    pooled = [
        sum(value * count for value, count in zip(column, counts)) / sum(counts)
        for column in zip(*errors)
    ]
    return errors, pooled, counts


def motion_results(root, methods, shared):
    rows = read(root / "motion" / "per_clip.csv")
    clips = defaultdict(dict)
    for row in rows:
        clips[row["method"]][row["clip"]] = row["completed"] == "True"
    labels = ["pretrained", *methods]
    reference = clips["pretrained"].keys()
    records = [clips[shared.get(method, method)] for method in labels]
    if not reference or any(record.keys() != reference for record in records):
        raise ValueError("Motion completion requires the same reference windows for every method")
    return labels, [sum(record.values()) for record in records], len(reference)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--method", action="append", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--intro", required=True)
    parser.add_argument("--shares", action="append", default=[], metavar="LABEL=BASE")
    args = parser.parse_args()
    root, methods = args.root, args.method
    scores, axes, falls, cells, trials = velocity_results(root, methods)
    scenes, lengths = aligned_rollouts(root, methods)
    errors, pooled, counts = position_results(scenes)
    shared = dict(item.split("=", 1) for item in args.shares)
    labels, completed, total = motion_results(root, methods, shared)

    plot_tracking_errors(root, methods, scenes)

    lines = [
        f"# {args.title}",
        args.intro,
        "## 速度指令跟踪",
        f"每组 {trials} 次 MuJoCo 试验。两张网格分别取所有组共同完成的 {cells[0]} 和 {cells[1]} 格。归一化 MAE 将三轴误差分别除以 0.15 m/s、0.15 m/s 和 0.30 rad/s，再取平均。三轴 MAE 使用两张网格共同完成格的并集，直行格计一次。",
        table(
            (
                "方法",
                "前进＋侧移误差 ↓",
                "前进＋转向误差 ↓",
                "前向 MAE (m/s) ↓",
                "侧向 MAE (m/s) ↓",
                "转速 MAE (rad/s) ↓",
                "摔倒",
            ),
            [
                (method, *(f"{value:.3f}" for value in values), fall)
                for method, *values, fall in zip(methods, *scores, *axes, falls)
            ],
        ),
        "## 平均位置误差",
        "从每条序列的初始位姿积分原始指令得到理想 XY 路径，逐步计算实测位置到理想位置的欧氏距离。每条序列只比较各方法都实际执行的共同时间步，合计按样本数加权。",
        table(
            ("方法", *scenes, "合计均值 (m) ↓"),
            [
                (method, *(f"{value:.3f}" for value in values))
                for method, *values in zip(methods, *errors, pooled)
            ],
        ),
        "共同时间步数（50 Hz）为 "
        + "、".join(f"{scene} {count} 步" for scene, count in zip(scenes, counts))
        + "。",
    ]
    if any(len(set(samples)) > 1 for samples in lengths):
        lines.append(table(("方法", *scenes), list(zip(methods, *lengths))))
    lines += [
        "## Motion 任务完成度",
        f"每组使用同一套 {total} 个参考窗口，报告完整走完的窗口数和完成率。"
        + ("接管组在 Motion 接口使用其底座策略。" if shared else ""),
        table(
            ("方法", "完成窗口 ↑", "完成率 ↑"),
            [
                (method, f"{value}/{total}", f"{value / total:.1%}")
                for method, value in zip(labels, completed)
            ],
        ),
        "## 连续指令下的逐时刻误差",
        "两列对应视频中的两条指令序列。顶端时间带标出各段指令。XY 位置误差使用原始 50 Hz 样本。平面速度误差为前向与侧向误差的欧氏范数，采用 0.30 秒居中滑动平均，窗口在指令切换处截断。原始逐帧记录见 [CSV](video/velocity.csv)。",
        "![连续指令下的逐时刻误差](tracking_errors.png)",
        "[矢量 PDF](tracking_errors.pdf)",
        "## 定性视频",
        "[并排视频](video/velocity.mp4) 展示走、跑、停、左右侧移、边走边转和边跑边转。每段内部连续执行，各组使用相同指令和固定镜头。",
        "本轮使用种子 0。每个方法对每条指令执行一次确定性试验，Motion 窗口来自训练参考片段。",
    ]
    (root / "report.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    print(root / "report.md")


if __name__ == "__main__":
    main()
