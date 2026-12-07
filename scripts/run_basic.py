#!/usr/bin/python3
"""
run_basic.py - Moves the hand from A to B with the basic controller.

What it does
    Drives the Panda in Gazebo so the hand (end-effector) follows a straight
    line from point A to point B in 8 s, pointing straight down the whole time,
    then holds still at B for 1 s. The controller knows only the path. It has
    no idea the ball is there, so the forearm runs into it: this is the run
    that fails.

How it fits with the other files
    Uses      kinematics.py (fk, space_jacobian), gz_panda.py (read and send
              joint angles), path_markers.py (camera and path drawing only).
    Used by   run_avoid.py, which reuses the path, the settings and this loop,
              and swaps basic_controller() for designed_controller().
    Produces  results/basic_run.csv, read by plot_results.py and
              animate_results.py.

How it works
    main() checks that the arm is at A, then runs the loop below 100 times a
    second until t = MOVE_TIME + HOLD_TIME. The step numbers are the same as in
    the comments in the code and in the table on the homepage. Steps 6 and 7
    exist only in the designed controller (run_avoid.py).

    Step 1. Read the joint angles q and the Gazebo time they were measured at.
            dt is Gazebo time since the last pass, so if the computer is slow
            the path slows down with the simulation instead of running ahead.

    Step 2. Where the hand should be now (desired_motion()). A quintic time
            scaling s(t), with zero speed and acceleration at both ends, moves
            the target smoothly along the line:
                tau = t / MOVE_TIME,   s = 10 tau^3 - 15 tau^4 + 6 tau^5
                p_d = A + s (B - A),   v_d = s_dot (B - A)

    Steps 3 to 5 are basic_controller():

    Step 3. Where the hand is: T = fk(q) gives its position p and orientation R.

    Step 4. How joint speeds move the hand. The hand Jacobian J (6x7) is the
            space Jacobian with v_s converted to the hand point:
                J = [J_w ; J_v - [p] J_w]

    Step 5. Joint speeds that follow the path. The wanted hand motion is the
            path speed plus a correction that pulls the hand back if it drifts:
                w_cmd = K_ORIENTATION e_R        (e_R from orientation_error())
                v_cmd = v_d + K_POSITION (p_d - p)
            The Panda has 7 joints for 6 hand coordinates, so many qdot give
            the same hand motion. The pseudoinverse picks the smallest one:
                qdot = J+ [w_cmd ; v_cmd],   J+ = J^T (J J^T)^-1

    Step 8. Clip qdot to SPEED_LIMIT, add qdot * dt to the joint targets, clip
            them to the joint limits and send them to Gazebo. There, each
            joint's JointPositionController plugin moves the joint to its
            target (physics runs at 1 kHz).

    Step 9. Log the pass: one row of t, p_d, p and q.

    Why it hits the ball: the pseudoinverse only cares about the hand. The one
    spare degree of freedom (the elbow can swing around the shoulder-to-wrist
    line without moving the hand) is set to whatever is smallest, and nothing
    tells it the ball is in the way.

Expected result (the logged run on the project page)
    The forearm touches the ball at t = 3.1 s and stays pressed against it until
    about 7.5 s, so the hand is pushed off the line. Largest tracking error
    346.6 mm, final error 269.4 mm.

Settings
    POINT_A, POINT_B           path end points [m]. They match the dots in
                               panda_world.sdf; START_POSE puts the hand at A.
    MOVE_TIME, HOLD_TIME       time to go from A to B, and to stay at B [s].
    LOOP_HZ                    passes per second.
    K_POSITION, K_ORIENTATION  feedback gains [1/s].
    SPEED_LIMIT, Q_MIN, Q_MAX  joint speed [rad/s] and angle [rad] limits.

Run it (restart the simulator first, so the arm begins at A)
    Terminal 1:  bash run_sim.sh
    Terminal 2:  /usr/bin/python3 scripts/run_basic.py
    Options:     --view iso|front|top|side|none   camera before the run
                 --no-markers                      do not draw the paths
                 --wait      wait for Enter before moving (to start a recording)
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

    R and R_desired are 3x3 rotation matrices in the base frame. Each column of
    R is one of the hand's axes. Crossing it with its desired direction gives a
    vector along the rotation that lines the two up, so half the sum over the
    three axes is the rotation still needed:  e_R = 1/2 sum_i r_i x r_d,i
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
    # Step 3. Where the hand is now.
    T = fk(q)
    R = T[:3, :3]
    p = T[:3, 3]

    # Step 4. Hand Jacobian: rows (w, p_dot), with p_dot = v_s - [p] w.
    J_s = space_jacobian(q)
    J_w = J_s[:3, :]
    J_vs = J_s[3:, :]
    J = np.vstack([J_w, J_vs - skew(p) @ J_w])

    # Step 5. Wanted hand motion: the path speed plus a drift correction.
    w_command = K_ORIENTATION * orientation_error(R, HAND_DOWN)
    v_command = v_desired + K_POSITION * (p_desired - p)
    twist = np.concatenate([w_command, v_command])

    # The smallest joint speeds that give it: the pseudoinverse (Lecture 16).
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

    # t and dt come from Gazebo's clock, not the computer's (Step 1 in the header).
    log = []
    _, _, start = panda.read_with_time()
    previous = start
    next_pass = time.monotonic()

    while True:
        # Wait for the next pass so the loop stays at LOOP_HZ.
        next_pass += DT
        time.sleep(max(0.0, next_pass - time.monotonic()))

        # Step 1. Joint angles and the Gazebo time they were measured at.
        q, _, now = panda.read_with_time()
        q = np.array(q)
        dt = now - previous  # Gazebo time since the last pass [s]
        if dt <= 0.0:
            continue  # Gazebo has not moved on yet, so neither do we
        previous = now
        t = now - start
        if t > MOVE_TIME + HOLD_TIME:
            break

        # Step 2. Where the hand should be now. p (where it is) is for the log
        # and the drawing.
        p_desired, v_desired = desired_motion(t)
        p = fk(q)[:3, 3]
        markers.update(p_desired, p)

        # Steps 3 to 5. Joint speeds from the controller.
        qdot = basic_controller(q, p_desired, v_desired)

        # Step 8. Limit the speeds, move the targets forward within the joint
        # limits, and send them to Gazebo.
        qdot = np.clip(qdot, -SPEED_LIMIT, SPEED_LIMIT)
        q_target = np.clip(q_target + qdot * dt, Q_MIN, Q_MAX)
        panda.send(q_target)

        # Step 9. Log the pass.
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
