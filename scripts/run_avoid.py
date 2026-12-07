#!/usr/bin/python3
"""
run_avoid.py - Moves the hand from A to B with the designed controller.

What it does
    The same task as run_basic.py: the hand follows the straight line from A
    to B in 8 s, pointing down, then holds at B for 1 s. This controller also
    keeps the arm away from the ball, by swinging the elbow with the arm's
    spare degree of freedom. This is the run that succeeds.

How it fits with the other files
    Uses      run_basic.py (the path, the settings and orientation_error()),
              kinematics.py, avoidance.py (gap to the ball and the push),
              gz_panda.py, path_markers.py.
    Produces  results/avoid_run.csv: the same columns as basic_run.csv plus the
              capsule gap, read by plot_results.py and animate_results.py.
    Checked   test_avoid.py runs designed_controller() on the whole move in
              Python and checks that the push never moves the hand.

How it works
    main() is the same loop as in run_basic.py, with the same step numbers as
    the homepage table. Only the controller changes: designed_controller()
    replaces basic_controller() and adds steps 6 and 7.

        qdot = J+ [w_cmd ; v_cmd]  +  (I - J+ J) qdot_avoid

    The first term is Part 1 below, the second is Parts 2 and 3. The same
    labels are on the comments in designed_controller().

    Part 1, steps 3 to 5. Track the path: exactly the basic controller (see
        run_basic.py). J and J+ are kept for Part 3.

    Part 2, step 6. Push away from the ball (avoidance.py): find the point c
        of the arm closest to the ball, the gap d and the direction n, then
            qdot_avoid = K_AVOID * max(0, D_SAFE - d) / D_SAFE * J_c^T n
        The push is 0 when the arm is more than D_SAFE = 0.30 m away.

    Part 3, step 7. Keep the push from moving the hand. N = I - J+ J projects
        any joint speed onto the null space of J:
            J N = J - J J^T (J J^T)^-1 J = 0
        so J qdot is the same as in Part 1 and the hand follows the same line.
        With 7 joints and 6 hand coordinates the null space has one direction:
        the elbow swinging around the shoulder-to-wrist line. The push can only
        use that motion, so the elbow turns away from the ball while the hand
        stays on the path.

Expected result (the logged run on the project page)
    The hand stays on the line: largest tracking error 2.2 mm, final 0.0 mm.
    The arm never touches the ball. Its closest approach is 67.6 mm, at the
    start pose (87.0 mm in the capsule model, which is thinner than the real
    meshes), and the gap opens to about 117 mm by t = 1.9 s.

Settings
    D_SAFE and K_AVOID are in avoidance.py. Everything else (path, timing,
    gains, limits) is imported from run_basic.py, so both runs match.

Run it (restart the simulator first, so the arm begins at A)
    Terminal 1:  bash run_sim.sh
    Terminal 2:  /usr/bin/python3 scripts/run_avoid.py
    Options:     the same as run_basic.py (--view, --no-markers, --wait).
"""

import csv
import sys
import time
from pathlib import Path

import numpy as np

from avoidance import arm_clearance, avoidance_velocity, point_jacobian
from kinematics import fk, skew, space_jacobian
from path_markers import DESIGNED_TRAIL_COLOR, PathMarkers, parse_run_args
from run_basic import (
    DT,
    HAND_DOWN,
    HOLD_TIME,
    K_ORIENTATION,
    K_POSITION,
    MOVE_TIME,
    POINT_A,
    POINT_B,
    Q_MAX,
    Q_MIN,
    SPEED_LIMIT,
    START_POSE,
    START_TOLERANCE,
    desired_motion,
    orientation_error,
)

RESULTS_FILE = Path(__file__).resolve().parent.parent / "results" / "avoid_run.csv"

# Command-line help text, and the color of the actual path drawn in Gazebo.
DESCRIPTION = "Move the Panda from A to B with the designed (null-space) controller."
TRAIL_COLOR = DESIGNED_TRAIL_COLOR


def designed_controller(q, p_desired, v_desired):
    """Return seven joint speeds [rad/s] that track the path and avoid the ball.

    Same inputs as basic_controller() in run_basic.py: q [rad], p_desired [m]
    and v_desired [m/s].
    """
    # Part 1, steps 3 to 5: track the path, exactly as basic_controller().
    T = fk(q)
    R = T[:3, :3]
    p = T[:3, 3]

    J_s = space_jacobian(q)
    J_w = J_s[:3, :]
    J_vs = J_s[3:, :]
    J = np.vstack([J_w, J_vs - skew(p) @ J_w])

    w_command = K_ORIENTATION * orientation_error(R, HAND_DOWN)
    v_command = v_desired + K_POSITION * (p_desired - p)
    twist = np.concatenate([w_command, v_command])

    J_pinv = J.T @ np.linalg.inv(J @ J.T)
    qdot_track = J_pinv @ twist

    # Part 2, step 6: the push away from the ball.
    clearance, c, n, k = arm_clearance(q)
    J_c = point_jacobian(J_s, c, k)
    qdot_avoid = avoidance_velocity(clearance, J_c, n)

    # Part 3, step 7: keep only the part of the push that does not move the hand
    # (J N = 0), so the hand still follows the path while the elbow moves away.
    N = np.eye(7) - J_pinv @ J
    return qdot_track + N @ qdot_avoid


def save_log(rows):
    """Write one line per loop pass to RESULTS_FILE.

    Same columns as run_basic.py, plus the capsule clearance [m].
    """
    RESULTS_FILE.parent.mkdir(exist_ok=True)
    with RESULTS_FILE.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["t", "x_des", "y_des", "z_des", "x", "y", "z"]
            + [f"q{i}" for i in range(1, 8)]
            + ["clearance"]
        )
        writer.writerows(rows)


def main(argv=None):
    """Connect to Gazebo, run the move from A to B, save the log and print the results."""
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

    # t and dt come from Gazebo's clock, not the computer's (see run_basic.py).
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
        clearance = arm_clearance(q)[0]  # for the log
        markers.update(p_desired, p)

        # Steps 3 to 7. Joint speeds from the designed controller.
        qdot = designed_controller(q, p_desired, v_desired)

        # Step 8. Limit the speeds, move the targets forward within the joint
        # limits, and send them to Gazebo.
        qdot = np.clip(qdot, -SPEED_LIMIT, SPEED_LIMIT)
        q_target = np.clip(q_target + qdot * dt, Q_MIN, Q_MAX)
        panda.send(q_target)

        # Step 9. Log the pass.
        log.append([t, *p_desired, *p, *q, clearance])

    markers.stop()
    save_log(log)

    # Columns 1 to 3 hold the desired position, 4 to 6 the actual one, and the
    # last column the arm-to-ball clearance from the capsule model.
    data = np.array(log)
    errors = np.linalg.norm(data[:, 1:4] - data[:, 4:7], axis=1)
    print(f"Largest tracking error: {1000.0 * errors.max():.1f} mm")
    print(f"Final position error: {1000.0 * errors[-1]:.1f} mm")
    print(f"Closest approach to the ball (capsule model): {1000.0 * data[:, -1].min():.1f} mm")
    print(f"Data saved to {RESULTS_FILE}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nStopped.")
