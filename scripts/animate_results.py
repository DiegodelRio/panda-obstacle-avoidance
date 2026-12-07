#!/usr/bin/python3
"""
animate_results.py - Replays the two logged runs side by side as a 3D video.

What it does
    Builds docs/media/comparison.mp4 (basic run on the left, designed run on
    the right) and a still frame at t = 4 s, docs/media/comparison_still.png.
    Each frame shows:
        the arm's collision meshes at the logged joint angles, red on contact
        the ball, points A and B, and the desired straight line (dashed)
        the path the hand has followed so far
        a title line: time | clearance in mm | CLEAR or COLLISION
    It is a replay of the logged data, so the runs can be seen without Gazebo.

How it fits with the other files
    Uses  the CSVs from run_basic.py and run_avoid.py, plot_results.py
          (load_run(), RUNS, POINT_A/B), arm_meshes.py (arm triangles and the
          real gap) and avoidance.py (the ball).

How it works
    1. Frame times: FPS frames per simulated second, so the video plays in
       real time, plus a short hold at the start and the end.
    2. For each frame, take the last logged row at or before that time
       (frame_rows()).
    3. Place the arm's triangles at that row's q (arm_meshes.arm_triangles())
       and shade them by the angle to a fixed light (shade()).
    4. The gap comes from arm_meshes.mesh_clearance(), the same meshes Gazebo
       uses for contact. Below CONTACT (0.5 mm) the frame shows COLLISION and
       the arm turns red.
    5. matplotlib draws the frame and FFMpegWriter adds it to an H.264 video
       that plays in any browser.

Run it after both controllers have run in Gazebo:
    /usr/bin/python3 scripts/animate_results.py
Needs matplotlib and ffmpeg:  sudo apt install python3-matplotlib ffmpeg
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw straight to files; no window needed
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from arm_meshes import arm_triangles, mesh_clearance
from avoidance import BALL_CENTER, BALL_RADIUS
from plot_results import POINT_A, POINT_B, RUNS, load_run

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "docs" / "media"

FPS = 25                 # frames per second of simulated time, so it plays in real time
HOLD_START = 0.5         # s to show the first frame before the move
HOLD_END = 1.5           # s to show the last frame after the run
STILL_TIME = 4.0         # s, the moment saved as the still image
CONTACT = 0.0005         # m; a gap below this counts as touching (contacts settle at about 0)

# Camera: degrees around the vertical axis and above the ground.
AZIMUTH = 25
ELEVATION = 22

# Axis limits [m]. In both runs the arm stays within x -0.17 to 0.70,
# y -0.33 to 0.29 and z 0 to 0.87.
X_LIMITS = (-0.2, 0.75)
Y_LIMITS = (-0.4, 0.35)
Z_LIMITS = (0.0, 0.9)

# Colors (red, green, blue), each from 0 to 1.
ARM_CLEAR = np.array([0.80, 0.84, 0.89])
ARM_CONTACT = np.array([0.96, 0.66, 0.66])
BALL_COLOR = np.array([0.80, 0.30, 0.17])
TEXT = "#1a1a1a"
CONTACT_TEXT = "#b3261e"
# Unit vector pointing toward the light, used for shading.
LIGHT = np.array([0.4, -0.3, 0.87]) / np.linalg.norm([0.4, -0.3, 0.87])


def sphere_triangles(center, radius, rings=14, segments=28):
    """Return a sphere as an (n, 3, 3) array of triangles."""
    theta = np.linspace(0, np.pi, rings + 1)        # from the top to the bottom
    phi = np.linspace(0, 2 * np.pi, segments + 1)   # around the vertical
    grid = np.stack([
        np.outer(np.sin(theta), np.cos(phi)),
        np.outer(np.sin(theta), np.sin(phi)),
        np.outer(np.cos(theta), np.ones_like(phi)),
    ], axis=-1) * radius + center
    triangles = []
    for i in range(rings):
        for j in range(segments):
            # Split each patch between two rings and two segments into two triangles.
            a, b, c, d = grid[i, j], grid[i, j + 1], grid[i + 1, j], grid[i + 1, j + 1]
            triangles += [(a, c, b), (b, c, d)]
    return np.array(triangles)


BALL = sphere_triangles(BALL_CENTER, BALL_RADIUS)


def shade(triangles, base_color):
    """Give each triangle a brightness from the angle between its normal and the light."""
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    # abs() lights both sides, so the result does not depend on the mesh's winding.
    brightness = 0.45 + 0.55 * np.abs(normals @ LIGHT)
    return np.clip(brightness[:, None] * base_color, 0, 1)


def frame_rows(times, frame_times):
    """For each frame time, the index of the last logged row at or before it."""
    return np.clip(np.searchsorted(times, frame_times, side="right") - 1, 0, len(times) - 1)


def setup_axes(ax):
    """Fixed parts of one panel: limits, labels, view, dashed path, A and B."""
    ax.set_xlim(*X_LIMITS)
    ax.set_ylim(*Y_LIMITS)
    ax.set_zlim(*Z_LIMITS)
    ax.set_box_aspect([np.ptp(X_LIMITS), np.ptp(Y_LIMITS), np.ptp(Z_LIMITS)], zoom=1.0)
    ax.view_init(elev=ELEVATION, azim=AZIMUTH)
    ax.set_xlabel("X (m)", fontsize=9)
    ax.set_ylabel("Y (m)", fontsize=9)
    ax.set_zlabel("Z (m)", fontsize=9)
    ax.tick_params(labelsize=8)
    # Draw in the order the artists are added (meshes first, lines on top),
    # so the paths stay visible through the arm.
    ax.computed_zorder = False
    ax.plot(*np.vstack([POINT_A, POINT_B]).T, color="black", linestyle=(0, (4, 3)), linewidth=1.2, zorder=3)
    ax.scatter(*POINT_A, color="#2e9b4a", s=30, zorder=4, depthshade=False)
    ax.scatter(*POINT_B, color="#c2189b", s=30, zorder=4, depthshade=False)
    ax.text(*(POINT_A + [0, -0.03, -0.06]), "A", fontsize=9, zorder=4)
    ax.text(*(POINT_B + [0, 0.02, -0.06]), "B", fontsize=9, zorder=4)


def main():
    runs = []
    for _key, label, color, path in RUNS:
        if not path.exists():
            print(f"{path} not found. Run both controllers first.")
            return 1
        runs.append((label, color, load_run(path)))

    # Frame times in simulated seconds: hold on the start, play the run, hold on the end.
    end = max(run["t"][-1] for _l, _c, run in runs)
    move_frames = np.arange(0.0, end, 1.0 / FPS)
    frame_times = np.concatenate([
        np.zeros(int(HOLD_START * FPS)), move_frames, np.full(int(HOLD_END * FPS), end)
    ])

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    panels = []
    for i, (label, color, run) in enumerate(runs):
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        setup_axes(ax)
        # Gap to the ball for every frame of this run, computed once.
        rows = frame_rows(run["t"], frame_times)
        unique_rows = np.unique(rows)
        gaps = dict(zip(unique_rows, (mesh_clearance(run["q"][r]) for r in unique_rows)))
        ax.text2D(0.5, 1.0, label, transform=ax.transAxes, ha="center",
                  fontsize=12, fontweight="bold", color=color)
        status = ax.text2D(0.5, 0.95, "", transform=ax.transAxes, ha="center", fontsize=10)
        trail, = ax.plot([], [], [], color=color, linewidth=2.2, zorder=5)
        panels.append({"ax": ax, "run": run, "rows": rows, "gaps": gaps,
                       "status": status, "trail": trail, "meshes": None})
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.04, top=0.95, wspace=0.02)

    def draw(frame):
        """Update both panels to one frame."""
        for panel in panels:
            row = panel["rows"][frame]
            run = panel["run"]
            gap = panel["gaps"][row]
            touching = gap < CONTACT

            arm = arm_triangles(run["q"][row])
            triangles = np.concatenate([arm, BALL])
            colors = np.concatenate([shade(arm, ARM_CONTACT if touching else ARM_CLEAR),
                                     shade(BALL, BALL_COLOR)])
            if panel["meshes"] is not None:
                panel["meshes"].remove()
            # One collection for the arm and the ball, so matplotlib sorts all
            # their triangles by depth together.
            panel["meshes"] = panel["ax"].add_collection3d(
                Poly3DCollection(triangles, facecolors=colors, edgecolors="none", zorder=1))

            path = run["p"][: row + 1]
            panel["trail"].set_data_3d(path[:, 0], path[:, 1], path[:, 2])

            # While touching, the meshes can sink a fraction of a millimeter into
            # the ball; show that as 0.0 mm rather than a tiny negative number.
            gap_mm = max(gap, 0.0) * 1000.0 if touching else gap * 1000.0
            panel["status"].set_text(f"t = {run['t'][row]:.2f} s  |  clearance = {gap_mm:.1f} mm  |  "
                                     + ("COLLISION" if touching else "CLEAR"))
            panel["status"].set_color(CONTACT_TEXT if touching else TEXT)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    video = OUTPUT / "comparison.mp4"
    # H.264 video in the yuv420p pixel format plays in every browser.
    writer = FFMpegWriter(fps=FPS, codec="libx264",
                          extra_args=["-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "23"])
    with writer.saving(fig, str(video), dpi=100):
        for frame in range(len(frame_times)):
            draw(frame)
            writer.grab_frame()
            if frame % 50 == 0:
                print(f"  frame {frame} of {len(frame_times)}")
    print(f"Saved {video}")

    draw(int(np.argmin(np.abs(frame_times - STILL_TIME))))
    fig.savefig(OUTPUT / "comparison_still.png", dpi=100)
    print(f"Saved {OUTPUT / 'comparison_still.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
