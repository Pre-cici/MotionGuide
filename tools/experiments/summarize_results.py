"""Report speed tracking, mean position error and Motion task completion."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from itertools import pairwise
from math import hypot
from pathlib import Path
from statistics import mean

from matplotlib import style
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, MultipleLocator, StrMethodFormatter

from tools.experiments.method_names import display_name
from tools.experiments.plot_velocity_grid import (
    BLUE,
    SECTION,
    STYLE,
    plot_velocity_grids,
    section_body,
)


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def table(header, rows) -> str:
    rule = "| --- |" + " ---: |" * (len(header) - 1)
    body = ("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join(["| " + " | ".join(header) + " |", rule, *body])


def phase_average(values, boundaries):
    """Average over up to 15 samples, centered and clipped to the command phase."""
    return [
        mean(values[max(start, index - 7) : min(end, index + 8)])
        for start, end in pairwise(boundaries)
        for index in range(start, end)
    ]


TRACKING_CAPTION = (
    "Each panel shows the distance to the commanded path at 50 Hz, with ticks in meters on an "
    "inverse hyperbolic sine scale. Shading separates command phases. The [planar velocity error]"
    "(speed_errors.png) uses a centered 0.30 s average within each phase. "
    "[Velocity PDF](speed_errors.pdf) · [Samples](video/velocity.csv)"
)


def plot_tracking_errors(root, methods, scenes) -> None:
    for metric in ("tracking_errors", "speed_errors"):
        plot_error_series(root, methods, scenes, metric)


def plot_error_series(root, methods, scenes, metric):
    position = metric == "tracking_errors"
    styles = [
        ("#788492", (0, (4, 2))),
        ("#cf7843", "solid"),
        ("#318e89", (0, (2, 1.4))),
        (BLUE, "solid"),
    ]
    fixed = {
        "Distillation": 0,
        "RL": 1,
        "AMP": 2,
        "Ours": 3,
        "RL + Motion Guidance (0.1) + Heading": 3,
        "RL + Motion Guidance": 2,
        "RL + Motion Guidance (0.1)": 2,
        "RL + Motion Guidance (0.3)": 0,
        "RL + Motion Guidance (0.3) + Heading": 1,
    }
    counts = [len(tracks[0]) for tracks in scenes.values()]
    peak = 2 if position else 0
    blocks = (len(methods) + 3) // 4
    with style.context(STYLE):
        wide = any(len(display_name(m, methods)) > 25 for m in methods)
        footer = 0.90 if wide else 0.68
        height = (2.48 if position else 1.87) + footer
        fig = Figure(figsize=(7.93, height * blocks))
        all_axes = []
        for block, section in enumerate(fig.subfigures(blocks, 1, squeeze=False).flat):
            group = methods[4 * block : 4 * block + 4]
            names = list(map(display_name, group))
            reserved = {fixed.get(name) for name in names}
            remaining = iter(i for i in (3, 2, 1, 0) if i not in reserved)
            indices = [fixed[name] if name in fixed else next(remaining) for name in names]
            axes = section.subplots(
                1, len(scenes), sharey=True, squeeze=False, gridspec_kw={"width_ratios": counts}
            )[0]
            section.subplots_adjust(
                left=0.078 if position else 0.087,
                right=0.98,
                bottom=footer / height,
                top=1 - (0.57 if position else 0.54) / height,
                wspace=0.09 if position else 0.085,
            )
            for col, (scene, tracks) in enumerate(scenes.items()):
                ax = axes[col]
                all_axes.append(ax)
                ref = tracks[0]
                times = [float(row["scene_time_s"]) for row in ref]
                bounds = [
                    0,
                    *(i for i, (a, b) in enumerate(pairwise(ref), 1) if a["phase"] != b["phase"]),
                    len(ref),
                ]
                if position:
                    ax.set_title(
                        scene, loc="left", weight="bold", fontsize=10.5, pad=20, color="#203249"
                    )
                else:
                    ax.set_title(scene, weight="bold", fontsize=10, pad=17)
                for i, (a, b) in enumerate(pairwise(bounds)):
                    start, end = times[a - 1] if a else 0, times[b - 1]
                    phase = (
                        ref[a]["phase"].replace("Step ", "").replace("Forward", "Walk").capitalize()
                    )
                    ax.text(
                        (start + end) / 2,
                        1.025,
                        phase,
                        transform=ax.get_xaxis_transform(),
                        ha="center",
                        va="bottom",
                        fontsize=8,
                        color="#51657b",
                        clip_on=False,
                    )
                    if position and i % 2:
                        ax.axvspan(start, end, color="#eff4f9", lw=0, zorder=0)
                    elif not position and a:
                        ax.axvline(start, color="#a7b5c5", lw=0.55, ls=(0, (3, 3)), zorder=1)
                for k in range(4 * block, min(4 * block + 4, len(methods))):
                    method = methods[k]
                    rows = tracks[k]
                    values = (
                        [float(r["position_error_m"]) for r in rows]
                        if position
                        else phase_average(
                            [
                                hypot(
                                    float(r["actual_vx"]) - float(r["command_vx"]),
                                    float(r["actual_vy"]) - float(r["command_vy"]),
                                )
                                for r in rows
                            ],
                            bounds,
                        )
                    )
                    peak = max(peak, max(values))
                    index = indices[k % 4]
                    color, ls = styles[index]
                    widths = (1.2, 1.7) if position else (1.1, 1.45)
                    ax.plot(
                        times,
                        values,
                        color=color,
                        ls=ls,
                        lw=widths[1] if index == 3 else widths[0],
                        label=display_name(method, methods),
                        zorder=4 if index == 3 else 3,
                    )
                if position:
                    ax.set_yscale("asinh", linear_width=0.5)
                    ax.minorticks_off()
                    ax.tick_params(length=0, pad=4, labelsize=8.5, colors="#394b60")
                    ax.grid(axis="y", color="#d7e1ea", lw=0.5)
                    ax.spines[["left", "bottom"]].set_visible(False)
                else:
                    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 3, 5, 10]))
                    ax.tick_params(length=2, pad=2, width=0.45, labelsize=8.5)
                    ax.grid(axis="y", color="#dfe6ee", lw=0.4)
                    ax.spines[["left", "bottom"]].set_color("#a7b5c5")
                ax.set_xlim(0, times[-1])
                ax.xaxis.set_major_locator(MultipleLocator(2))
                ax.set_xlabel("Time (s)", fontsize=9, labelpad=2 if position else 1)
                ax.set_axisbelow(True)
                if col == 0:
                    ax.set_ylabel(
                        "Position error (m, asinh scale)" if position else "Speed error (m/s)",
                        fontsize=9,
                    )
            handles, labels = axes[0].get_legend_handles_labels()
            section.legend(
                handles,
                labels,
                loc="lower center",
                frameon=False,
                ncols=2 if wide else len(labels),
                fontsize=9,
                columnspacing=1.6,
                handlelength=2.3,
                handletextpad=0.4,
            )
        for ax in all_axes:
            if position:
                ticks = [0, 0.25, 0.5, 1, 2, 4, 6, 8, 12, 16, 24]
                ax.set_yticks([t for t in ticks if t <= peak * 1.18 and (peak < 8 or t != 6)])
                ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
            ax.set_ylim(0, peak * (1.2 if position else 1.08) or 1)
        for suffix in ("pdf", "png"):
            fig.savefig(root / f"{metric}.{suffix}", dpi=240)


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


def result_table(methods, scores, pooled, completed, total):
    columns = [*scores, pooled]
    minima = [min(column) for column in columns]
    rows = []
    for method, *values, count in zip(methods, *columns, completed, strict=True):
        name = display_name(method, methods)
        highlight = method in ("Ours", "Teacher 0.1 + heading")
        cells = [
            f"**{value:.3f}**" if value == best else f"{value:.3f}"
            for value, best in zip(values, minima, strict=True)
        ]
        motion = f"{count}/{total}"
        if highlight:
            name = f"**{name}**"
            if count == max(completed):
                motion = f"**{motion}**"
        rows.append((name, *cells, motion))
    return table(("Method", "Lateral ↓", "Turning ↓", "Position (m) ↓", "Motion ↑"), rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--method", action="append", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--intro", required=True)
    parser.add_argument("--shares", action="append", default=[], metavar="LABEL=BASE")
    args = parser.parse_args()
    root, methods = args.root, args.method
    scores, _, _, cells, trials = velocity_results(root, methods)
    scenes, lengths = aligned_rollouts(root, methods)
    _, pooled, counts = position_results(scenes)
    shared = dict(item.split("=", 1) for item in args.shares)
    _, completed, total = motion_results(root, methods, shared)

    plot_tracking_errors(root, methods, scenes)
    plot_velocity_grids(root, methods)

    lines = [
        f"# {args.title}",
        args.intro,
        "## Metrics",
        result_table(methods, scores, pooled, completed[1:], total),
        f"Each policy ran {trials} MuJoCo trials. Lateral and Turning average normalized errors "
        f"on the {cells[0]} lateral and {cells[1]} turning commands that all policies completed.",
        f"Position averages distance to the integrated command path over shared time steps. "
        f"Motion counts completed windows out of {total} shared references."
        + (" Takeover runs use their base policy for motion tracking." if shared else ""),
        "Shared samples at 50 Hz include "
        + " and ".join(f"{count} for {scene}" for scene, count in zip(scenes, counts, strict=True))
        + ".",
    ]
    if any(len(set(samples)) > 1 for samples in lengths):
        names = [display_name(method, methods) for method in methods]
        lines.append(table(("Method", *scenes), list(zip(names, *lengths, strict=True))))
    lines += [
        SECTION,
        section_body(root),
        "## Position error",
        TRACKING_CAPTION,
        "![Distance to the commanded path](tracking_errors.png)",
        "[Position PDF](tracking_errors.pdf)",
        "## Continuous commands",
        "[Watch the policies side by side](video/velocity.mp4) as they walk, run, stop, "
        "sidestep and turn. All panels use the same commands and a fixed camera for each sequence.",
    ]
    (root / "report.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    print(root / "report.md")


if __name__ == "__main__":
    main()
