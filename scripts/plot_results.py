#!/usr/bin/python3
"""
plot_results.py - Turns the two logged runs into the figures on the homepage.

What it does
    Reads results/basic_run.csv and results/avoid_run.csv (either may be
    missing) and saves five PNG figures in docs/media/. It needs no Gazebo,
    only the CSV files the run scripts saved.

        trajectories_xyz.png  desired vs actual x, y, z of the hand over time.
                              The designed run lies on the dashed line; the
                              basic run leaves it at 3.1 s.
        paths_3d.png          the desired line, both hand paths and the ball.
        tracking_error.png    distance between the hand and its target, on a
                              log scale so both runs fit.
        clearance.png         gap between the arm and the ball over time. The
                              basic run drops to 0 (contact); the designed run
                              stays above 67 mm.
        joint_angles.png      the seven joint angles of both runs, which shows
                              how differently the joints move for the same
                              hand path.

How it fits with the other files
    Uses     the CSVs from run_basic.py and run_avoid.py, arm_meshes.py (the
             real gap) and avoidance.py (the ball and the capsule gap).
    Used by  animate_results.py reuses load_run(), RUNS and POINT_A/B.

How it works
    1. load_run() reads a CSV into arrays: t, p_desired, p and q.
    2. Tracking error = |p - p_desired| on every logged pass.
    3. The gap to the ball is recomputed from each logged q with the collision
       meshes (arm_meshes.mesh_clearance()), not taken from the CSV, because the
       CSV holds the controller's capsule gap.
    4. Each plot_*() function draws one figure; main() saves them and prints a
       summary: largest and final error, and closest approach with the meshes
       and with the capsules.

Run it after both controllers have run in Gazebo:
    /usr/bin/python3 scripts/plot_results.py
Needs matplotlib:  sudo apt install python3-matplotlib
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw straight to files; no window needed
import matplotlib.pyplot as plt
import numpy as np

from arm_meshes import mesh_clearance
from avoidance import BALL_CENTER, BALL_RADIUS, arm_clearance

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUTPUT = ROOT / "docs" / "media"

# The same timing and end points as run_basic.py.
MOVE_TIME = 8.0
POINT_A = np.array([0.35, -0.15, 0.25])
POINT_B = np.array([0.60, 0.15, 0.35])

# One entry per run: (key, label, line color, CSV file). The colors match the
# trails drawn in Gazebo by path_markers.py.
RUNS = [
    ("basic", "Basic controller", "#f47230", RESULTS / "basic_run.csv"),
    ("avoid", "Designed controller", "#257de0", RESULTS / "avoid_run.csv"),
]

# Neutral colors for text, the grid, the desired path and the ball.
INK = "#1a1a1a"
INK_SECONDARY = "#6b6b6b"
GRID = "#e7e7e7"
DESIRED = "#3a3a3a"
BALL = "#ec4647"


def load_run(path):
    """Return a run's time, desired position, actual position and joint angles.

    The result is a dict of arrays: t (n,) [s], p_desired and p (n, 3) [m],
    q (n, 7) [rad], one row per pass of the control loop.
    """
    data = np.genfromtxt(path, delimiter=",", names=True)
    return {
        "t": data["t"],
        "p_desired": np.column_stack([data["x_des"], data["y_des"], data["z_des"]]),
        "p": np.column_stack([data["x"], data["y"], data["z"]]),
        "q": np.column_stack([data[f"q{i}"] for i in range(1, 8)]),
    }


def style_axes(ax):
    """Quiet axes: no top or right frame, light grid, gray tick labels."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_SECONDARY)
    ax.tick_params(colors=INK_SECONDARY, labelcolor=INK_SECONDARY)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def label_line_end(ax, x, y, text):
    """Write a series name just right of its last point, in text color."""
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=9, color=INK)


def plot_xyz(runs):
    """Small multiples: x, y and z of the hand over time, desired vs actual."""
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 6.6), sharex=True)
    for axis_index, (ax, name) in enumerate(zip(axes, ("x", "y", "z"))):
        style_axes(ax)
        for _key, run, label, color in runs:
            ax.plot(run["t"], run["p"][:, axis_index], color=color, linewidth=2, label=label)
        # Drawn last, on top, so it stays visible where the hand tracks it exactly.
        first = runs[0][1]
        ax.plot(first["t"], first["p_desired"][:, axis_index], color=DESIRED,
                linewidth=1.4, linestyle=(0, (5, 4)), label="Desired", zorder=3)
        ax.set_ylabel(f"{name} [m]")
    axes[-1].set_xlabel("Time [s]")
    axes[0].legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK, ncol=3)
    fig.suptitle("Hand position: desired vs actual", color=INK, fontsize=12, x=0.02, ha="left")
    fig.tight_layout()
    return fig


def plot_paths_3d(runs):
    """The desired line, each actual path, points A and B, and the ball, in 3D."""
    fig = plt.figure(figsize=(7.5, 6.6))
    ax = fig.add_subplot(projection="3d")

    # The ball, drawn as a light wireframe so the paths behind it stay visible.
    u, v = np.mgrid[0:2 * np.pi:24j, 0:np.pi:12j]
    ax.plot_wireframe(
        BALL_CENTER[0] + BALL_RADIUS * np.cos(u) * np.sin(v),
        BALL_CENTER[1] + BALL_RADIUS * np.sin(u) * np.sin(v),
        BALL_CENTER[2] + BALL_RADIUS * np.cos(v),
        color=BALL, linewidth=0.6, alpha=0.6,
    )

    for _key, run, label, color in runs:
        ax.plot(*run["p"].T, color=color, linewidth=2, label=label)
        ax.text(*run["p"][-1], f"  {label.split()[0]}", color=INK, fontsize=9)
    # Drawn last, on top, so it stays visible where the hand tracks it exactly.
    ax.plot(*np.vstack([POINT_A, POINT_B]).T, color=DESIRED, linewidth=1.4,
            linestyle=(0, (5, 4)), label="Desired")

    for point, name in ((POINT_A, "A"), (POINT_B, "B")):
        ax.scatter(*point, color=INK, s=24, depthshade=False)
        ax.text(*(point + np.array([0.0, 0.0, 0.025])), name, color=INK, fontsize=10)
    ax.text(*(BALL_CENTER + np.array([0.0, 0.0, BALL_RADIUS + 0.02])), "ball", color=INK, fontsize=9)

    # Equal scale on all three axes, so distances look right.
    points = np.vstack([run["p"] for _k, run, _l, _c in runs] + [POINT_A, POINT_B, BALL_CENTER])
    low = np.minimum(points.min(axis=0), BALL_CENTER - BALL_RADIUS) - 0.03
    high = np.maximum(points.max(axis=0), BALL_CENTER + BALL_RADIUS) + 0.03
    ax.set_xlim(low[0], high[0])
    ax.set_ylim(low[1], high[1])
    ax.set_zlim(low[2], high[2])
    ax.set_box_aspect(high - low)
    ax.set_xlabel("x [m]", color=INK)
    ax.set_ylabel("y [m]", color=INK)
    ax.set_zlabel("z [m]", color=INK)
    ax.view_init(elev=24, azim=-58)
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK)
    ax.set_title("Hand paths and the obstacle", color=INK, fontsize=12, loc="left")
    fig.tight_layout()
    return fig


def plot_error(runs):
    """Tracking error over time, on a log scale so both runs are readable."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    style_axes(ax)
    for _key, run, label, color in runs:
        error_mm = 1000.0 * np.linalg.norm(run["p"] - run["p_desired"], axis=1)
        error_mm = np.maximum(error_mm, 1e-3)  # a log scale can't show 0
        ax.plot(run["t"], error_mm, color=color, linewidth=2, label=label)
        label_line_end(ax, run["t"][-1], error_mm[-1], f"{label.split()[0]}  (max {error_mm.max():.1f} mm)")
    ax.axvline(MOVE_TIME, color=INK_SECONDARY, linewidth=1, linestyle=":")
    ax.annotate("move ends", (MOVE_TIME, 1.0), xytext=(-4, 4), textcoords="offset points",
                xycoords=("data", "axes fraction"), ha="right", va="top", fontsize=9, color=INK_SECONDARY)
    ax.set_yscale("log")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Tracking error [mm]")
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK)
    ax.set_title("Distance between the hand and its target", color=INK, fontsize=12, loc="left")
    ax.margins(x=0.02)
    fig.tight_layout()
    return fig


def plot_clearance(runs):
    """Gap between the arm's collision meshes and the ball over time."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    style_axes(ax)
    for _key, run, label, color in runs:
        clearance_mm = 1000.0 * np.array([mesh_clearance(q) for q in run["q"]])
        ax.plot(run["t"], clearance_mm, color=color, linewidth=2, label=label)
        closest = "touches it" if clearance_mm.min() < 0.5 else f"min {clearance_mm.min():.0f} mm"
        label_line_end(ax, run["t"][-1], clearance_mm[-1], f"{label.split()[0]}  ({closest})")
        run["clearance_mm"] = clearance_mm
    ax.axhline(0.0, color=INK_SECONDARY, linewidth=1, linestyle=":")
    ax.annotate("touching the ball", (0.0, 0.0), xytext=(4, 4), textcoords="offset points",
                fontsize=9, color=INK_SECONDARY)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Arm-to-ball gap [mm]")
    # The space between the two curves after the basic arm touches the ball is empty.
    ax.legend(loc="center", bbox_to_anchor=(0.6, 0.33), ncol=1, frameon=False,
              fontsize=9, labelcolor=INK)
    ax.set_title("Clearance between the arm and the ball", color=INK, fontsize=12, loc="left")
    ax.margins(x=0.02)
    fig.tight_layout()
    return fig


def plot_joints(runs):
    """Small multiples: each joint angle over time, one panel per joint."""
    fig, axes = plt.subplots(4, 2, figsize=(7.5, 8.2), sharex=True)
    axes = axes.ravel()
    for joint in range(7):
        ax = axes[joint]
        style_axes(ax)
        for _key, run, label, color in runs:
            ax.plot(run["t"], np.degrees(run["q"][:, joint]), color=color, linewidth=1.8, label=label)
        ax.set_title(f"Joint {joint + 1}", color=INK, fontsize=10, loc="left")
        ax.set_ylabel("[deg]")
    # Joints 6 and 7 are the lowest panels in their columns, so they get the time axis.
    for ax in (axes[5], axes[6]):
        ax.tick_params(labelbottom=True)
        ax.set_xlabel("Time [s]")
    # The eighth panel only holds the legend.
    axes[-1].axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[-1].legend(handles, labels, loc="center", frameon=False, fontsize=10, labelcolor=INK)
    fig.suptitle("Joint angles: basic vs designed", color=INK, fontsize=12, x=0.02, ha="left")
    fig.tight_layout()
    return fig


def main():
    # Load whichever runs exist.
    runs = []
    for key, label, color, path in RUNS:
        if path.exists():
            runs.append((key, load_run(path), label, color))
        else:
            print(f"Skipping {label}: {path} not found. Run its controller first.")
    if not runs:
        print("No results to plot.")
        return 1

    OUTPUT.mkdir(parents=True, exist_ok=True)
    figures = {
        "trajectories_xyz.png": plot_xyz(runs),
        "paths_3d.png": plot_paths_3d(runs),
        "tracking_error.png": plot_error(runs),
        "clearance.png": plot_clearance(runs),
        "joint_angles.png": plot_joints(runs),
    }
    for name, fig in figures.items():
        fig.savefig(OUTPUT / name, dpi=160, facecolor="white")
        plt.close(fig)
        print(f"Saved {OUTPUT / name}")

    # A short summary for the README results table.
    print()
    for _key, run, label, _color in runs:
        error_mm = 1000.0 * np.linalg.norm(run["p"] - run["p_desired"], axis=1)
        capsule_mm = 1000.0 * min(arm_clearance(q)[0] for q in run["q"])
        print(f"{label}: largest error {error_mm.max():.1f} mm, final error {error_mm[-1]:.1f} mm, "
              f"closest approach {run['clearance_mm'].min():.1f} mm (collision meshes), "
              f"{capsule_mm:.1f} mm (capsule model)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
