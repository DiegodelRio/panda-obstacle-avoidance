#!/usr/bin/python3
"""
run_basic.py - Moves the end-effector from A to B with the basic controller.

Role in the project: the desired path, the basic controller and the control
loop. run_avoid.py reuses the path, the constants and the loop structure, and
only swaps the controller.
    Uses:     kinematics.py (fk, space_jacobian), gz_panda.py (Gazebo
              connection), path_markers.py (optional drawing in Gazebo).
    Produces: results/basic_run.csv, one row per pass.

Each pass of the control loop, about 100 times a second:
    1. Read the joint angles q and Gazebo's clock    GzPanda.read_with_time()
    2. Where the hand should be now: p_d and v_d     desired_motion(t)
    3. Joint speeds that move the hand that way      basic_controller()
    4. q_target += qdot * dt, sent to Gazebo         GzPanda.send()

Restart the simulator before each run so the arm begins at point A:

    Terminal 1: bash run_sim.sh
    Terminal 2: /usr/bin/python3 scripts/run_basic.py

Options: --view iso|front|top|side|none sets the camera before the run (default iso),
--no-markers skips drawing the paths in Gazebo, and --wait waits for Enter
before moving the arm, so you can start a screen recording first.

Each run saves its data to results/basic_run.csv, which plot_results.py reads.
"""

import csv
import sys
import time
from pathlib import Path

import numpy as np

from kinematics import fk, skew, space_jacobian
from path_markers import BASIC_TRAIL_COLOR, PathMarkers, parse_run_args

# The end-effector path [m]. These match the dots in panda_world.sdf.
POINT_A = np.array([0.35, -0.15, 0.25])
POINT_B = np.array([0.60, 0.15, 0.35])

# Joint angles [rad] that put the end-effector at point A with the hand down.
START_POSE = np.array(
    [-0.303918, -0.404112, -0.104118, -2.705802, -0.054971, 2.302898, 0.422461]
)

# Timing.
MOVE_TIME = 8.0  # s, time to go from A to B
HOLD_TIME = 1.0  # s, time to stay at B after the move
LOOP_HZ = 100.0
DT = 1.0 / LOOP_HZ

# Hand orientation to hold during the whole move: pointing straight down.
# Columns: hand x along base x, hand y along base -y, hand z along base -z.
HAND_DOWN = np.diag([1.0, -1.0, -1.0])

# Feedback gains [1/s]. They pull the hand back onto the path if it drifts.
K_POSITION = 4.0
K_ORIENTATION = 4.0

# Real Panda joint limits [rad]. Joint 4 uses its real upper limit here, which is
# tighter than the one in model.sdf.
Q_MIN = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
Q_MAX = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])

# Largest joint speed sent to Gazebo [rad/s]. model.sdf caps it at 1.5.
SPEED_LIMIT = 1.5

# How far the arm may be from START_POSE when a run begins [rad].
START_TOLERANCE = 0.02

RESULTS_FILE = Path(__file__).resolve().parent.parent / "results" / "basic_run.csv"

# Command-line help text, and the color of the actual path drawn in Gazebo.
DESCRIPTION = "Move the Panda from A to B with the basic controller."
TRAIL_COLOR = BASIC_TRAIL_COLOR


def desired_motion(t):
    """Return the desired end-effector position p_d [m] and velocity v_d [m/s].

    t is the time since the move started [s]. Both results are 3-vectors in
    the base frame. After MOVE_TIME the hand should stay at B.
    """
    # tau goes from 0 at the start to 1 at the end of the move, then stays at 1.
    tau = min(t / MOVE_TIME, 1.0)

    # Quintic time scaling: s goes from 0 to 1 with zero speed and zero
    # acceleration at both ends, so the arm starts and stops smoothly.
    s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    s_dot = (30 * tau**2 - 60 * tau**3 + 30 * tau**4) / MOVE_TIME
    if t >= MOVE_TIME:
        s_dot = 0.0

    p_desired = POINT_A + s * (POINT_B - POINT_A)
    v_desired = s_dot * (POINT_B - POINT_A)
    return p_desired, v_desired


def orientation_error(R, R_desired):
    """Return the small rotation vector [rad] that turns R toward R_desired.

    R and R_desired are 3x3 rotation matrices in the base frame. Each column of R is one of the hand's axes. Crossing it with its desired
    direction gives a vector along the rotation that lines the two up, so half
    the sum over the three axes is the rotation still needed.
    """
    error = np.zeros(3)
    for i in range(3):
        error += np.cross(R[:, i], R_desired[:, i])
    return 0.5 * error


def basic_controller(q, p_desired, v_desired):
    """Return seven joint speeds [rad/s] that track the desired motion.

    q: seven joint angles [rad]. p_desired [m] and v_desired [m/s] come from
    desired_motion(). The hand is kept pointing down (HAND_DOWN).
    """
    # Where the hand is now.
    T = fk(q)
    R = T[:3, :3]
    p = T[:3, 3]

    # Space Jacobian: twist = J_s @ qdot, with rows (w, v_s).
    J_s = space_jacobian(q)
    J_w = J_s[:3, :]
    J_vs = J_s[3:, :]

    # Change v_s to the velocity of the hand point itself: p_dot = v_s - [p] w.
    J = np.vstack([J_w, J_vs - skew(p) @ J_w])

    # Desired hand motion, plus feedback that corrects any drift.
    w_command = K_ORIENTATION * orientation_error(R, HAND_DOWN)
    v_command = v_desired + K_POSITION * (p_desired - p)
    twist = np.concatenate([w_command, v_command])

    # 7 joints and 6 numbers to control, so many joint speeds give this twist.
    # The pseudoinverse (Lecture 16), J+ = J^T (J J^T)^-1, picks the smallest.
    J_pinv = J.T @ np.linalg.inv(J @ J.T)
    return J_pinv @ twist


def save_log(rows):
    """Write one line per loop pass to RESULTS_FILE.

    Columns: t [s], desired x, y, z [m], actual x, y, z [m], q1 to q7 [rad].
    """
    RESULTS_FILE.parent.mkdir(exist_ok=True)
    with RESULTS_FILE.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["t", "x_des", "y_des", "z_des", "x", "y", "z"]
            + [f"q{i}" for i in range(1, 8)]
        )
        writer.writerows(rows)


def main(argv=None):
    """Connect to Gazebo, run the move from A to B, save the log and print the errors."""
    args = parse_run_args(argv, DESCRIPTION)

    # Imported here, not at the top, so the tests can import this file on a
    # computer without Gazebo. Only a real run needs the connection.
    from gz_panda import GzPanda
    panda = GzPanda()

    print("Waiting for joint states from Gazebo...")
    if not panda.wait_for_state(timeout=5.0):
        print("No joint state arrived. Check that bash run_sim.sh is running.")
        return 1

    # A joint-space move back to A could hit the ball, so ask for a restart.
    q, _ = panda.read()
    if np.max(np.abs(np.array(q) - START_POSE)) > START_TOLERANCE:
        print("The arm is not at point A. Restart the simulator and try again.")
        return 1

    # Set the camera and draw the desired line before the arm starts moving.
    # The drawing runs in its own process, so it can never slow this loop.
    markers = PathMarkers(TRAIL_COLOR, view=args.view, draw=not args.no_markers)
    markers.start(POINT_A, POINT_B)
    if args.wait:
        input("Ready. Start recording, then press Enter here to move the arm.")

    # q_target is the pose sent to Gazebo. It starts where the arm already is.
    q_target = START_POSE.copy()

    # Sending the same pose for 1 s lets gz-transport connect before the arm moves.
    connect_until = time.monotonic() + 1.0
    while time.monotonic() < connect_until:
        panda.send(q_target)
        time.sleep(DT)

    # Time comes from Gazebo's clock, not the computer's. If Gazebo runs slower
    # than real time (for example while a screen recorder runs), the path slows
    # down with it, so the arm never falls behind and has to catch up.
    log = []
    _, _, start = panda.read_with_time()
    previous = start
    next_pass = time.monotonic()

    while True:
        # Wait for the next pass so the loop stays at LOOP_HZ.
        next_pass += DT
        time.sleep(max(0.0, next_pass - time.monotonic()))

        # Read the measured joint angles and the Gazebo time they belong to.
        q, _, now = panda.read_with_time()
        q = np.array(q)
        dt = now - previous  # Gazebo time since the last pass [s]
        if dt <= 0.0:
            continue  # Gazebo has not moved on yet, so neither do we
        previous = now
        t = now - start
        if t > MOVE_TIME + HOLD_TIME:
            break

        # Compare where the end-effector should be with where it is.
        p_desired, v_desired = desired_motion(t)
        p = fk(q)[:3, 3]
        markers.update(p_desired, p)

        # Ask the controller for joint speeds, within the speed limit.
        qdot = basic_controller(q, p_desired, v_desired)
        qdot = np.clip(qdot, -SPEED_LIMIT, SPEED_LIMIT)

        # Move the joint targets forward by the Gazebo time step, within the joint limits.
        q_target = np.clip(q_target + qdot * dt, Q_MIN, Q_MAX)
        panda.send(q_target)

        log.append([t, *p_desired, *p, *q])

    markers.stop()
    save_log(log)

    # Columns 1 to 3 hold the desired position and columns 4 to 6 the actual one.
    data = np.array(log)
    errors = np.linalg.norm(data[:, 1:4] - data[:, 4:7], axis=1)
    print(f"Largest tracking error: {1000.0 * errors.max():.1f} mm")
    print(f"Final position error: {1000.0 * errors[-1]:.1f} mm")
    print(f"Data saved to {RESULTS_FILE}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nStopped.")
