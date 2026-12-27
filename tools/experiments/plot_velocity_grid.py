"""Draw SuperMimic-style square-grid heatmaps from paired velocity trials.

Reads ``velocity*/tracking.csv`` written by ``compare_velocity_command.py`` and
shows absolute errors by method, with optional paired rings following Figure 7.
"""

from __future__ import annotations

import argparse
import csv
import textwrap
from pathlib import Path

import numpy as np
from matplotlib import rc_context
from matplotlib.collections import PatchCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Wedge

from tools.experiments.method_names import display_name

# Must match compare_velocity_command.py (kept local so plotting stays asset-free).
FORWARD = (-1.0, -0.5, 0.0, 0.25, 0.7, 1.2, 1.8)
PLANES = (
    ("vx (m/s) × vy (m/s), yaw = 0", "target_vy", (-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75)),
    ("vx (m/s) × yaw (rad/s), vy = 0", "target_yaw", (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)),
)
CAP = 1.2
SECTION = "## Velocity tracking by command"
STYLE = {
    "font.family": "STIXGeneral",
    "mathtext.fontset": "cm",
    "font.size": 9,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.45,
    "axes.edgecolor": "#888888",
    "xtick.color": "#888888",
    "ytick.color": "#888888",
    "xtick.labelcolor": "black",
    "ytick.labelcolor": "black",
}
BLUE, ORANGE = "#084fa3", "#bc5a29"


def read_rows(root: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in sorted(root.glob("velocity*/tracking.csv")):
        with path.open(newline="") as stream:
            rows.extend(csv.DictReader(stream))
    if not rows:
        raise FileNotFoundError(f"No velocity*/tracking.csv under {root}")
    return rows


def method_order(rows: list[dict[str, str]]) -> list[str]:
    return list(dict.fromkeys(row["method"] for row in rows))


def plane_cells(
    rows: list[dict[str, str]], method: str, field: str, values: tuple[float, ...]
) -> dict[tuple[float, float], dict[str, str]]:
    other = "target_yaw" if field == "target_vy" else "target_vy"
    return {
        (float(row["target_vx"]), float(row[field])): row
        for row in rows
        if row["method"] == method
        and row["group"] == "grid"
        and float(row[other]) == 0
        and float(row["target_vx"]) in FORWARD
        and float(row[field]) in values
    }


def common_mean(
    cells: dict[tuple[float, float], dict[str, str]], shared: set[tuple[float, float]]
) -> float | None:
    scores = [float(cells[key]["score"]) for key in shared if key in cells]
    return float(np.mean(scores)) if scores else None


def command_errors(cells, values):
    scores = np.full((len(FORWARD), len(values)), np.nan)
    for i, vx in enumerate(FORWARD):
        for j, v in enumerate(values):
            cell = cells.get((vx, v))
            if cell and cell["completed"] == "True":
                scores[i, j] = float(cell["score"])
    return scores


def reference_seconds():
    """Bin the training reference commands, projecting out the third axis."""
    import torch

    from unisupermimic.tasks.motion_tracking.g1.supermimic.kinematics import G1Kinematics
    from unisupermimic.tasks.motion_tracking.g1.supermimic.mdp import MDP
    from unisupermimic.tasks.motion_tracking.g1.supermimic.motion import CONTROL_DT, MotionLib
    from unisupermimic.tasks.motion_tracking.g1.supermimic.robot import default_joint_pos_list
    from unisupermimic.tasks.velocity_tracking.g1.supermimic.mdp import reference_commands

    assets = Path("src/unisupermimic/assets")
    files = sorted((assets / "motions/g1/lafan1_supermimic").glob("*.csv"))
    if len(files) != 40:
        raise ValueError("Expected 40 LAFAN1 clips")
    kin = G1Kinematics(str(assets / "robots/g1/supermimic.xml"), "cpu")
    motion = MotionLib(list(map(str, files)), kin, "cpu")
    commands = reference_commands(MDP(kin, motion, torch.tensor(default_joint_pos_list()))).numpy()

    def edges(values):
        delta = np.diff(values) / 2
        return np.r_[values[0] - delta[0], np.array(values[:-1]) + delta, values[-1] + delta[-1]]

    return np.array(
        [
            np.histogram2d(commands[:, 0], commands[:, i], bins=(edges(FORWARD), edges(values)))[0]
            * CONTROL_DT
            for i, (_, _, values) in enumerate(PLANES, 1)
        ]
    )


def reference_index(methods):
    for name in ("Ours", "Teacher 0.1 + heading", "RL", "Frozen Motion"):
        if name in methods:
            return methods.index(name)
    return 0


def best_cells(scores):
    """Compare methods within each plane on jointly completed commands, keeping ties."""
    return np.isfinite(scores).all(axis=1, keepdims=True) & (
        scores == scores.min(axis=1, keepdims=True)
    )


def plot_velocity_grids(
    root: Path,
    methods: list[str] | None = None,
    rows: list[dict[str, str]] | None = None,
    relative: bool = False,
) -> list[Path]:
    rows = rows if rows is not None else read_rows(root)
    methods = methods or method_order(rows)
    planes = [
        plane_cells(rows, method, field, values)
        for method in methods
        for _, field, values in PLANES
    ]
    shared = [
        {
            key
            for key in planes[column]
            if all(
                key in planes[row * 2 + column]
                and planes[row * 2 + column][key]["completed"] == "True"
                for row in range(len(methods))
            )
        }
        for column in range(2)
    ]
    if any(not cells for cells in planes):
        raise ValueError("Missing grid trials for a requested method or plane")
    focus = reference_index(methods)
    paired = relative and len(methods) > 1
    others = [k for k in range(len(methods)) if not paired or k != focus]
    columns = min(4, len(others))
    blocks = (len(others) + columns - 1) // columns
    scores = np.array(
        [
            [command_errors(c, values).T for c in planes[i::2]]
            for i, (_, _, values) in enumerate(PLANES)
        ]
    )
    winners = best_cells(scores)
    colors = LinearSegmentedColormap.from_list(
        "error", ["#f6f8fc", "#e2ebf8", "#c6d9ed", "#a7c1df", "#829fc6"]
    )
    scale = np.nanmax(scores) if np.isfinite(scores).any() else 1
    scale = max(scale, 1e-9)
    coverage_path = root / "reference_seconds.npy"
    coverage = np.load(coverage_path) if coverage_path.exists() and paired else None
    green = LinearSegmentedColormap.from_list("reference", ["#ffffff", "#cfead9", "#79c79c"])
    with rc_context(STYLE):
        width = max(4.25, 1.82 * columns + 0.65)
        header = 0.76 if any(len(display_name(methods[k], methods)) > 21 for k in others) else 0.56
        footer, gap, spacing = 0.96, 0.24, 0.67
        height = 4.7 * blocks + 0.19 + header
        if not paired:
            header -= 0.20
            footer, gap = 0.86, 0.12
            spacing = 0.12 if blocks == 1 else 0.45
            side = min(1.6, (width - 0.78) / (columns + gap * (columns - 1)))
            height = header + footer + side * (2 * blocks + spacing * (2 * blocks - 1))
        fig = Figure(figsize=(width, height))
        grid = fig.add_gridspec(
            blocks * 2,
            columns,
            left=0.64 / width,
            right=1 - 0.14 / width,
            top=1 - header / height,
            bottom=footer / height,
            wspace=gap,
            hspace=spacing,
        )
        for i, (_, _, values) in enumerate(PLANES):
            for pos, k in enumerate(others):
                block, col = divmod(pos, columns)
                ax = fig.add_subplot(grid[block * 2 + i, col])
                ax.set_aspect("equal")
                ax.set(xlim=(-0.5, 6.5), ylim=(-0.5, 6.5))
                if coverage is not None:
                    mesh = ax.pcolormesh(
                        np.arange(8) - 0.5,
                        np.arange(8) - 0.5,
                        coverage[i].T.clip(0.1),
                        cmap=green,
                        norm=LogNorm(0.1, 2000),
                    )
                if paired:
                    for y, x in np.ndindex(7, 7):
                        a, b = scores[i, [focus, k], y, x]
                        if not np.isfinite(a + b):
                            fell = any(
                                planes[j * 2 + i].get((FORWARD[x], values[y]), {}).get("trial_fell")
                                == "True"
                                for j in (focus, k)
                            )
                            ax.text(
                                x, y, "×" if fell else "–", ha="center", va="center", fontsize=12
                            )
                            continue
                        inner, outer = 0.46 * np.sqrt(np.sort([a, b]) / scale)
                        color = BLUE if a < b else ORANGE if a > b else "#777777"
                        ax.add_patch(
                            Wedge(
                                (x, y),
                                outer,
                                0,
                                360,
                                width=outer - inner,
                                facecolor=color,
                                edgecolor=color,
                                lw=0.35,
                            )
                        )
                else:
                    ax.spines[["left", "bottom"]].set_visible(False)
                    tiles = [
                        FancyBboxPatch(
                            (x - 0.43, y - 0.43),
                            0.86,
                            0.86,
                            boxstyle="round,pad=0,rounding_size=0.16",
                        )
                        for y, x in np.ndindex(scores[i, k].shape)
                    ]
                    mesh = PatchCollection(
                        tiles,
                        cmap=colors,
                        edgecolors="#19354a1a",
                        linewidths=0.45,
                        norm=Normalize(0, CAP),
                    )
                    mesh.set_array(scores[i, k].ravel())
                    ax.add_collection(mesh)
                    y, x = np.where(winners[i, k])
                    ax.scatter(
                        x, y, marker="o", s=12, color="#385970", edgecolors="white", linewidths=0.6
                    )
                    for y, x in zip(*np.where(~np.isfinite(scores[i, k])), strict=True):
                        fell = (
                            planes[2 * k + i].get((FORWARD[x], values[y]), {}).get("trial_fell")
                            == "True"
                        )
                        ax.text(x, y, "×" if fell else "–", ha="center", va="center", fontsize=12)
                ids = [0, 2, 4, 6]
                ax.set_xticks(ids, [f"{FORWARD[j]:g}" for j in ids])
                ax.set_yticks([0, 3, 6], [f"{v:g}" for v in values[::3]])
                ax.tick_params(labelsize=8, length=2.6, width=0.4, pad=2)
                if not paired:
                    ax.tick_params(
                        left=col == 0,
                        labelleft=col == 0,
                        bottom=i == 1,
                        labelbottom=i == 1,
                        length=0,
                    )
                if paired or i == 1:
                    ax.set_xlabel(r"$v_x$ (m/s)", labelpad=1)
                if col == 0:
                    ax.set_ylabel(r"$v_y$ (m/s)" if i == 0 else r"$\omega_z$ (rad/s)", labelpad=1)
                if i == 0:
                    name = textwrap.fill(display_name(methods[k], methods), 21)
                    ax.text(
                        0.5,
                        1.15 if paired else 1.04,
                        rf"$\mathbf{{({chr(97 + pos)})}}$ " + name if paired else name,
                        ha="center",
                        transform=ax.transAxes,
                        fontsize=9,
                        weight="normal" if paired else "bold",
                        va="bottom",
                    )
                if not paired:
                    continue
                ax.text(0.02, 1.04, "Mean", transform=ax.transAxes, fontsize=8.5)
                for j, at, color in [(focus, 0.46, BLUE), (k, 0.8, ORANGE)]:
                    avg = common_mean(planes[2 * j + i], shared[i])
                    ax.text(
                        at,
                        1.04,
                        "—" if avg is None else f"{avg:.3f}",
                        color=color,
                        ha="center",
                        transform=ax.transAxes,
                        fontsize=8.5,
                    )
        if paired:
            for y, color, name in [
                (0.49, BLUE, display_name(methods[focus], methods)),
                (0.28, ORANGE, "Column method"),
            ]:
                fig.text(0.48 / width, y / height, "○", color=color, fontsize=12, va="center")
                fig.text(0.65 / width, y / height, name + " better", fontsize=8.5, va="center")
            if np.isnan(scores).any():
                fig.text(0.48 / width, 0.095 / height, "× Fall     – Incomplete", fontsize=8)
        else:
            center = min((width + 0.50) / 2, width - 2.08)
            fig.text(
                (center - 1.95) / width,
                0.25 / height,
                r"$\bullet$  Best per command",
                fontsize=9,
                va="center",
                color="#385970",
            )
            if np.isnan(scores).any():
                fig.text(
                    (center - 1.95) / width, 0.08 / height, "× Fall     – Incomplete", fontsize=8
                )
        if coverage is not None or not paired:
            if paired:
                cax = fig.add_axes([1 - 1.86 / width, 0.33 / height, 1.58 / width, 0.09 / height])
            else:
                fig.text(
                    (center - 0.60) / width,
                    0.25 / height,
                    "Normalized error ↓",
                    va="center",
                    fontsize=9,
                )
                cax = fig.add_axes(
                    [(center + 0.46) / width, 0.205 / height, 1.43 / width, 0.09 / height]
                )
            bar = fig.colorbar(
                mesh,
                cax=cax,
                orientation="horizontal",
                ticks=[0.1, 10, 2000] if paired else np.linspace(0, CAP, 5),
            )
            bar.solids.set_rasterized(False)
            bar.ax.minorticks_off()
            bar.ax.tick_params(length=2, width=0.4, labelsize=8, pad=1)
            if paired:
                bar.set_ticklabels(["0.1", "10", "2000"])
            else:
                bar.set_ticklabels(["0", "0.3", "0.6", "0.9", f"≥{CAP:g}"])
            if paired:
                bar.ax.set_title("Reference motion per cell (s)", fontsize=8.5, pad=3)
            else:
                bar.outline.set_visible(False)
        outputs = [root / f"velocity_grid.{suffix}" for suffix in ("png", "pdf")]
        for path in outputs:
            fig.savefig(path, dpi=240)
    return outputs


def update_report(root: Path, relative: bool = False) -> None:
    report = root / "report.md"
    if not report.is_file():
        return
    text = report.read_text(encoding="utf-8")
    block = f"{SECTION}\n\n{section_body(root, relative)}"
    if SECTION in text:
        start = text.index(SECTION)
        end = text.find("\n## ", start + len(SECTION))
        text = text[:start] + block + "\n" + (text[end:] if end != -1 else "")
    elif "\n## Position error" in text:
        text = text.replace("\n## Position error", f"\n{block}\n\n## Position error", 1)
    else:
        text += f"\n\n{block}\n"
    report.write_text(text, encoding="utf-8")


def section_body(root: Path, relative: bool = False) -> str:
    caption = (
        f"Darker cells indicate larger errors. Colors saturate at {CAP:g}. "
        "Dots mark the lowest raw score for each command completed by all policies, including ties."
    )
    if relative:
        caption = (
            "A blue ring favors the reference policy and an orange ring favors the column policy. "
            "Ring area shows the difference in normalized error. Means use shared trials."
        )
        if (root / "reference_seconds.npy").exists():
            caption += " Green shading shows LAFAN1 coverage in seconds on a logarithmic scale."
    return (
        f"{caption} A cross marks a fall and a dash marks an incomplete trial.\n\n"
        "![Velocity tracking by command](velocity_grid.png)\n\n[Vector PDF](velocity_grid.pdf)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument(
        "--method", action="append", help="method order; default is first appearance"
    )
    parser.add_argument(
        "--no-report", action="store_true", help="skip inserting the report section"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--paired", action="store_true", help="compare each method with the reference using rings"
    )
    mode.add_argument(
        "--absolute", action="store_true", help="show all methods with best-cell markers (default)"
    )
    parser.add_argument(
        "--lafan1",
        action="store_true",
        help="compute the projected coverage of the 40 LAFAN1 clips",
    )
    args = parser.parse_args()
    coverage = reference_seconds() if args.lafan1 else None
    for root in args.roots:
        if coverage is not None:
            np.save(root / "reference_seconds.npy", coverage)
        outputs = plot_velocity_grids(root, args.method, relative=args.paired)
        if not args.no_report:
            update_report(root, relative=args.paired)
        print(outputs[0])


if __name__ == "__main__":
    main()
