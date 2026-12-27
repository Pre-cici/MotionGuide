import argparse
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PatchCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FixedLocator, StrMethodFormatter

from tools.experiments.summarize_results import read

MAIN = ("Distillation", "RL", "AMP", "MotionGuide")
ABLATION = ("RL", "RL + guidance", "MotionGuide")
STYLES = {
    "Distillation": ("#616774", (0, (4, 2)), "s"),
    "RL": ("#bc4b13", (0, (6, 1.7, 1.2, 1.7)), "^"),
    "AMP": ("#007c70", (0, (1.5, 1.5)), "D"),
    "RL + guidance": ("#834891", (0, (3, 1.6)), "s"),
    "MotionGuide": ("#154eab", "-", "o"),
    "Command": ("#181818", "-", ""),
    "Reference": ("#181818", (0, (1, 1.5)), ""),
}
SCENES = ("Walk / run / stop", "Side steps and turning")
TITLES = ("Straight sequence", "Turning sequence")
BREAKS = ((0, 2, 5, 8, 11, 16), (0, 2, 5, 8, 12, 16, 19))
HZ = 50


def load_results(root, labels):
    grids, traces = {}, {}
    reference = next(iter(labels.values()))
    grid = read(root / "velocity" / "tracking.csv")
    samples = read(root / "video" / "velocity.csv")
    for raw, label in labels.items():
        grids[label] = {
            tuple(float(row[f"target_{k}"]) for k in ("vx", "vy", "yaw")): tuple(
                float(row[k]) for k in ("score", "mae_vx", "mae_vy", "mae_yaw")
            )
            for row in grid
            if row["method"] == raw and row["group"] == "grid" and row["trial_completed"] == "True"
        }
        if len(grids[label]) != 91:
            raise ValueError(f"Incomplete grid for {label}")
        for i, scene in enumerate(SCENES):
            rows = [r for r in samples if r["method"] == raw and r["scene"] == scene]
            if not rows:
                raise ValueError(f"Missing {scene} for {raw} in {root}")
            series = {
                key: np.array([float(r[key]) for r in rows])
                for key in rows[0]
                if key.startswith(("actual_", "command_", "ideal_", "error_"))
                or key in ("scene_time_s", "position_error_m")
            }
            np.testing.assert_allclose(
                series["scene_time_s"], np.arange(BREAKS[i][-1] * HZ + 1) / HZ
            )
            if (i, reference) in traces:
                for key in (
                    "command_vx",
                    "command_vy",
                    "command_yaw",
                    "ideal_x_m",
                    "ideal_y_m",
                ):
                    np.testing.assert_allclose(series[key], traces[i, reference][key], atol=1e-7)
            traces[i, label] = series
    return grids, traces


def canvas(height):
    fig = Figure(figsize=(5.5, height))
    FigureCanvasAgg(fig)
    return fig


def save(fig, output, name):
    fig.canvas.draw()
    extent = fig.get_tightbbox(fig.canvas.get_renderer())
    if any(not fig.bbox_inches.contains(*corner) for corner in (extent.min, extent.max)):
        raise ValueError(f"{name}: {extent.extents} outside canvas {fig.get_size_inches()}")
    fig.savefig(output / f"{name}.png", dpi=360)
    fig.savefig(output / f"{name}.pdf", metadata={"CreationDate": None, "Creator": "MotionGuide"})
    print(output / f"{name}.png")


def style(label):
    color, line, _ = STYLES[label]
    return dict(color=color, ls=line, lw=1.25 if label == "MotionGuide" else 1.0)


def legend(fig, methods, y, markers):
    ablation = "RL + guidance" in methods
    names = (
        {
            "RL + guidance": "RL + Motion Guidance",
            "MotionGuide": "RL + Motion Guidance + Heading",
        }
        if ablation
        else {}
    )
    keys = [
        Line2D([], [], **style(m), marker=STYLES[m][2] if markers else "", ms=3.4) for m in methods
    ]
    fig.legend(
        keys,
        [names.get(m, m) for m in methods],
        loc="center",
        bbox_to_anchor=(0.51, y),
        ncol=len(keys),
        frameon=False,
        borderpad=0,
        fontsize=7.6 if ablation else 8.5,
        columnspacing=0.8 if ablation else 1.25,
        handletextpad=0.45,
        handlelength=1.8 if ablation else 2.2,
    )


def plot_grid(output, grids):
    fig = canvas(2.95)
    axes = fig.subplots(2, 4)
    fig.subplots_adjust(left=0.09, right=0.995, bottom=0.193, top=0.92, wspace=0.15, hspace=0.12)
    scale = mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, 1.2), cmap="Blues")
    cells = [
        FancyBboxPatch((x - 0.42, y - 0.42), 0.84, 0.84, boxstyle="round,pad=0,rounding_size=0.16")
        for y, x in np.ndindex(7, 7)
    ]
    vx = sorted({c[0] for c in grids["RL"]})
    for row, (axis, unit) in enumerate(((1, r"$v_y^*$ (m/s)"), (2, r"$\omega_z^*$ (rad/s)"))):
        vertical = sorted({c[axis] for c in grids["RL"]})
        keys = [(x, v, 0) if axis == 1 else (x, 0, v) for v in vertical for x in vx]
        scores = np.array([[grids[m][k][0] for k in keys] for m in MAIN]).reshape(4, 7, 7)
        for col, ax in enumerate(axes[row]):
            colors = scale.to_rgba(scores[col].ravel())
            ax.add_collection(PatchCollection(cells, facecolors=colors, edgecolors="none"))
            ax.set(xlim=(-0.5, 6.5), ylim=(-0.5, 6.5), aspect="equal")
            y, x = np.where(scores[col] == scores.min(axis=0))
            ax.scatter(x, y, s=9, c="#111827", edgecolors="white", linewidths=0.5, zorder=3)
            ax.tick_params(length=0, pad=2)
            ax.set_xticks([0, 2, 4, 6], ["−1", "0", "0.7", "1.8"] if row else ["", "", "", ""])
            ax.set_yticks(
                [0, 3, 6],
                [f"{v:g}".replace("-", "−") for v in vertical[::3]] if not col else ["", "", ""],
            )
            ax.spines[:].set_visible(False)
            ax.grid(False)
            if col == 0:
                ax.set_ylabel(unit, labelpad=3)
            if row == 0:
                ax.set_title(MAIN[col], pad=4, weight="bold")
    fig.text(0.33, 0.054, r"Commanded forward velocity $v_x^*$ (m/s)", ha="center")
    fig.text(0.72, 0.064, "Normalized error", ha="right", va="bottom")
    bar = fig.colorbar(
        scale,
        cax=fig.add_axes([0.744, 0.074, 0.225, 0.032]),
        orientation="horizontal",
        ticks=[0, 0.3, 0.6, 0.9, 1.2],
        extend="max",
    )
    bar.solids.set_rasterized(False)
    bar.solids.set_edgecolor("face")
    bar.outline.set_visible(False)
    bar.ax.tick_params(axis="x", length=0, pad=1)
    save(fig, output, "velocity_grid")


def time_axis(ax, scene, start, end):
    ax.set_xlim(start, end)
    ax.set_xticks([t for t in BREAKS[scene] if start <= t <= end])
    for k, (a, b) in enumerate(zip(BREAKS[scene], BREAKS[scene][1:])):
        if k % 2 and a < end and b > start:
            ax.axvspan(a, b, facecolor="#edf2f7", linewidth=0, zorder=-1)


def path(ax, traces, scene, methods):
    ref = traces[scene, "RL"]
    x, y = ref["ideal_x_m"], ref["ideal_y_m"]
    ax.plot(x, y, **style("Reference"), zorder=4)
    ax.plot(x[-1], y[-1], "*", color="#111111", ms=6.5, zorder=6)
    ax.plot(x[0], y[0], "s", color="#111111", ms=3, zorder=6)
    stop = BREAKS[scene][-2] * HZ
    for m in methods:
        d = traces[scene, m]
        x, y = d["actual_x_m"], d["actual_y_m"]
        ax.plot(x, y, **style(m))
        ax.plot(x[stop], y[stop], "o", mec=STYLES[m][0], mfc="white", ms=4, mew=1, zorder=5)
        ax.plot(x[-1], y[-1], "o", color=STYLES[m][0], ms=3, zorder=5)
    ax.set_aspect("equal", adjustable="box")
    ax.set_ylabel("Y (m)", labelpad=1)
    ax.set_xlabel("X (m)", labelpad=0)
    ax.set_xticks([-6, -4, -2, 0, 2, 4, 6] if scene else range(0, 11, 2))
    if not scene:
        ax.set_xlim(-0.3, 11.1)
        ax.set_ylim((-0.83, 1.58) if methods == ABLATION else (-0.85, 0.85))
        ax.set_yticks([0, 1] if methods == ABLATION else [-0.5, 0, 0.5])


def plot_ablation(output, traces):
    fig = canvas(3.08)
    top = fig.add_axes([0.08, 0.661, 0.87, 0.274])
    path(top, traces, 0, ABLATION)
    top.set_title(TITLES[0], pad=3)
    turn = fig.add_axes([0.07, 0.155, 0.42, 0.387])
    path(turn, traces, 1, ABLATION)
    turn.set_xlim(-6, 2)
    turn.set_ylim(-5.2, 2.6)
    turn.set_yticks([-4, -2, 0, 2])
    turn.set_title(TITLES[1], pad=3)
    head = fig.add_axes([0.56, 0.155, 0.418, 0.387])
    time_axis(head, 1, 0, 19)
    for m in ABLATION:
        d = traces[1, m]
        head.plot(d["scene_time_s"], abs(np.rad2deg(d["error_yaw_rad"])), **style(m))
    head.set_xlabel("Time (s)", labelpad=0)
    head.set_ylabel("Absolute error (deg)", labelpad=1)
    head.set_title("Heading in the turning sequence", pad=3)
    head.set_ylim(0, 65)
    head.set_yticks([0, 20, 40, 60])
    legend(fig, ("Reference", *ABLATION), 0.036, False)
    save(fig, output, "components")


def plot_axes(output, grids):
    fig = canvas(1.72)
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.098, right=0.98, bottom=0.325, top=0.855, wspace=0.24)
    for axis, ax in enumerate(axes, 1):
        for m in ABLATION:
            cols = grids[m]
            x = sorted({abs(c[1]) for c in cols})
            y = [
                np.mean([v[axis] for c, v in cols.items() if c[2] == 0 and abs(c[1]) == a])
                for a in x
            ]
            ax.plot(x, y, **style(m), marker=STYLES[m][2], ms=3.6)
        ax.set_xticks(x, ["0", "0.25", "0.50", "0.75"])
        ax.set_title(("Forward velocity", "Lateral velocity")[axis - 1])
        ax.set_ylim(0, 0.145)
        ax.set_yticks([0, 0.04, 0.08, 0.12])
    axes[0].set_ylabel("MAE (m/s)")
    fig.text(0.53, 0.155, r"Lateral command magnitude $|v_y^*|$ (m/s)", ha="center")
    legend(fig, ABLATION, 0.057, True)
    save(fig, output, "translation")


def plot_response(output, traces):
    fig = canvas(2.78)
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=0.105, right=0.975, top=0.912, bottom=0.195, wspace=0.30, hspace=0.54)
    for ax, (scene, key, start, end, title) in zip(
        axes.flat,
        (
            (0, "vx", 0, 16, "Walking and running"),
            (1, "vx", 8, 19, "Turning at two speeds"),
            (1, "vy", 0, 8, "Sidestep reversal"),
            (1, "yaw", 8, 19, "Turning and stopping"),
        ),
        strict=True,
    ):
        time_axis(ax, scene, start, end)
        ref = traces[scene, "RL"]
        t = ref["scene_time_s"]
        ax.step(t, ref["command_" + key], where="pre", **style("Command"), zorder=4)
        for m in MAIN:
            v = traces[scene, m]["actual_" + key][1:]
            count = np.arange(1, len(v) + 1)
            sums = np.r_[0, v.cumsum()]
            mean = (sums[count] - sums[np.maximum(0, count - 10)]) / np.minimum(count, 10)
            ax.plot(t[1:], mean, **style(m))
        ax.set_title(title)
        if key == "vx":
            ax.set(ylim=(-0.25, 2.2), yticks=[0, 1, 2])
        elif key == "vy":
            ax.set(ylim=(-0.58, 0.58), yticks=[-0.5, 0, 0.5])
        else:
            ax.set(ylim=(-0.8, 1.2), yticks=[-0.5, 0, 0.5, 1])
        ax.set_ylabel(
            {"vx": "Forward (m/s)", "vy": "Lateral (m/s)", "yaw": "Yaw rate (rad/s)"}[key]
        )
    fig.text(0.54, 0.086, "Time (s)", ha="center")
    legend(fig, ("Command", *MAIN), 0.037, False)
    save(fig, output, "command_response")


def plot_paths(output, traces):
    fig = canvas(3.55)
    top = fig.add_axes([0.085, 0.746, 0.88, 0.192])
    path(top, traces, 0, MAIN)
    top.set_title(TITLES[0])
    for i, m in enumerate(MAIN):
        ax = fig.add_axes([0.06 + 0.48 * (i % 2), 0.438 - 0.315 * (i // 2), 0.411, 0.212])
        path(ax, traces, 1, [m])
        ax.set_xlim(-6, 6)
        ax.set_ylim(-2.9, 3.25)
        ax.set_yticks([-2, 0, 2])
        ax.set_title(f"Turning · {m}", pad=2)
        if i < 2:
            ax.set_xlabel("")
    legend(fig, ("Reference", *MAIN), 0.026, False)
    save(fig, output, "xy_paths")


def plot_errors(output, traces, components):
    position = components is not None
    fig = canvas(2.77 if position else 1.48)
    methods = [MAIN, ABLATION] if position else [MAIN]
    axes = fig.subplots(len(methods), 2, squeeze=False)
    fig.subplots_adjust(
        left=0.096,
        right=0.974,
        top=0.906 if position else 0.845,
        bottom=0.185 if position else 0.35,
        wspace=0.19,
        hspace=0.65,
    )
    for i, group in enumerate(methods):
        for scene, ax in enumerate(axes[i]):
            time_axis(ax, scene, 0, BREAKS[scene][-1])
            if i == 0:
                ax.set_title(TITLES[scene])
            for m in group:
                d = (components if i else traces)[scene, m]
                err = (
                    d["position_error_m"]
                    if position
                    else np.hypot(
                        d["actual_vx"] - d["command_vx"], d["actual_vy"] - d["command_vy"]
                    )
                )
                ax.plot(d["scene_time_s"][1:], err[1:], **style(m))
            if scene == 0:
                ax.set_ylabel("Distance (m)" if position else "Error (m/s)")
            if position:
                ax.set_yscale("asinh", linear_width=0.4)
                ax.set_ylim(0, 12 if not i else 6)
                ax.yaxis.set_major_locator(
                    FixedLocator([0, 0.5, 1, 2, 5, 10] if not i else [0, 0.5, 1, 2, 5])
                )
                ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
            else:
                ax.set(ylim=(0, 2.05), yticks=[0, 1, 2])
        legend(fig, group, (0.525 if i == 0 else 0.035) if position else 0.062, False)
    fig.text(0.54, 0.08 if position else 0.147, "Time (s)", ha="center")
    save(fig, output, "distance" if position else "speed")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Draw the MotionGuide comparison and ablation figures"
    )
    parser.add_argument("--root", type=Path, default=Path("eval"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.root / "figures"
    output.mkdir(exist_ok=True, parents=True)
    mpl.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 8.5,
            "pdf.fonttype": 42,
            "axes.titlesize": 9,
            "axes.titlepad": 3,
            "axes.labelpad": 2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#98a3af",
            "axes.linewidth": 0.55,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#d6dde4",
            "grid.linewidth": 0.4,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.major.pad": 2,
            "ytick.major.pad": 2,
            "text.color": "#152535",
        }
    )
    grids, traces = load_results(
        args.root / "comparison",
        {
            "Distillation": "Distillation",
            "RL": "RL",
            "RL + AMP": "AMP",
            "Ours": "MotionGuide",
        },
    )
    plot_grid(output, grids)
    plot_response(output, traces)
    plot_paths(output, traces)
    plot_errors(output, traces, None)
    components = args.root / "ablation" / "components"
    if not components.exists():
        return
    extra_grids, extra_traces = load_results(
        components,
        {
            "RL": "RL",
            "RL + Motion Guidance": "RL + guidance",
            "Ours": "MotionGuide",
        },
    )
    plot_ablation(output, extra_traces)
    plot_axes(output, extra_grids)
    plot_errors(output, traces, extra_traces)


if __name__ == "__main__":
    main()
