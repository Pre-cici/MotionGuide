"""Asset-free tests for the square-grid velocity heatmap tool."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from tools.experiments.plot_velocity_grid import (
    FORWARD,
    PLANES,
    SECTION,
    best_cells,
    common_mean,
    method_order,
    plane_cells,
    plot_velocity_grids,
    read_rows,
    update_report,
)

FIELDS = [
    "method",
    "group",
    "target_vx",
    "target_vy",
    "target_yaw",
    "completed",
    "trial_fell",
    "score",
]


def write_trials(root: Path) -> None:
    velocity = root / "velocity"
    velocity.mkdir(parents=True)
    rows = []
    for method in ("A", "B"):
        for _, field, values in PLANES:
            for vx in FORWARD:
                for value in values:
                    target = {"target_vx": vx, "target_vy": 0.0, "target_yaw": 0.0}
                    target[field] = value
                    fell = method == "B" and vx == 1.8 and value == values[-1]
                    incomplete = method == "A" and vx == -1.0 and value == values[0]
                    rows.append(
                        dict(
                            method=method,
                            group="grid",
                            **target,
                            completed=str(not fell and not incomplete),
                            trial_fell=str(fell),
                            score="0.25" if method == "A" else "0.5",
                        )
                    )
    with (velocity / "tracking.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def test_best_cells_rank_each_plane_before_color_clipping() -> None:
    scores = np.array([[[1.2, 0.3, np.nan], [1.1, 0.3, 0.2]], [[0.1, 0.5, 0.4], [0.2, 0.1, 0.3]]])
    assert best_cells(scores).tolist() == [
        [[False, True, False], [True, True, False]],
        [[True, False, False], [False, True, True]],
    ]


def test_plot_and_report(tmp_path: Path) -> None:
    write_trials(tmp_path)
    rows = read_rows(tmp_path)
    assert method_order(rows) == ["A", "B"]
    outputs = plot_velocity_grids(tmp_path)
    assert [path.name for path in outputs] == ["velocity_grid.png", "velocity_grid.pdf"]
    assert all(path.stat().st_size > 0 for path in outputs)

    (tmp_path / "report.md").write_text("# T\n\n## Metrics\n\nx\n\n## Position error\n\ny\n")
    update_report(tmp_path)
    text = (tmp_path / "report.md").read_text()
    assert SECTION in text
    assert text.index(SECTION) < text.index("## Position error")
    update_report(tmp_path)
    assert (tmp_path / "report.md").read_text().count(SECTION) == 1


def test_common_cells_exclude_falls_and_timeouts(tmp_path: Path) -> None:
    write_trials(tmp_path)
    rows = read_rows(tmp_path)
    _, field, values = PLANES[0]
    cells_a = plane_cells(rows, "A", field, values)
    cells_b = plane_cells(rows, "B", field, values)
    assert len(cells_a) == len(FORWARD) * len(values)
    shared = {
        key
        for key in cells_a
        if cells_a[key]["completed"] == "True" and cells_b[key]["completed"] == "True"
    }
    assert (-1.0, values[0]) not in shared
    assert (1.8, values[-1]) not in shared
    assert common_mean(cells_a, shared) == 0.25
    assert common_mean(cells_b, shared) == 0.5
