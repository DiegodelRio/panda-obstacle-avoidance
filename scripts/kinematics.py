"""
kinematics.py - Forward kinematics and Jacobian of the Panda.

Role in the project: the math core. On every pass of the control loop, the
controllers call fk() to find where the end-effector is and space_jacobian()
to relate joint speeds to end-effector motion.
    Used by: run_basic.py, run_avoid.py, avoidance.py, arm_meshes.py and the tests.
    Uses:    NumPy only. There is no Gazebo code here, so test_kinematics.py can
             check it without the simulator.

Uses the product of exponentials (PoE) with screw axes in the base frame:

    T(q) = e^[S1]q1 * e^[S2]q2 * ... * e^[S7]q7 * M
"""

import numpy as np

# Screw axes with the arm at zero pose, one row per joint, in the base frame.
# Each row is (wx, wy, wz, vx, vy, vz): w is the joint's rotation axis and
# v = -w x p, where p is any point on that axis.
SCREW_AXES = np.array([
    [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],  # Joint 1
    [0.0, 1.0, 0.0, -0.333, 0.0, 0.0],  # Joint 2
    [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],  # Joint 3
    [0.0, -1.0, 0.0, 0.649, 0.0, -0.0825],  # Joint 4
    [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],  # Joint 5
    [0.0, -1.0, 0.0, 1.033, 0.0, 0.0],  # Joint 6
    [0.0, 0.0, -1.0, 0.0, 0.088, 0.0],  # Joint 7
])

# End-effector pose at zero pose: panda_hand_tcp in the base frame.
# The hand points down (its z axis is base -z) and is turned 45 degrees about
# the vertical, so its x and y axes are diagonal in the base frame.
c = np.cos(np.pi / 4)  # √2/2

M = np.array([
    [c, c, 0.0, 0.088],
    [c, -c, 0.0, 0.0],
    [0.0, 0.0, -1.0, 0.8226],
    [0.0, 0.0, 0.0, 1.0],
])


def skew(w):
    """Return the 3x3 skew-symmetric matrix [w] of a 3-vector w, so [w] x = w × x."""
    return np.array([
        [0.0, -w[2], w[1]],
        [w[2], 0.0, -w[0]],
        [-w[1], w[0], 0.0],
    ])


def exp_screw(S, theta):
    """Return the 4x4 matrix e^[S]theta: the motion of turning one joint by theta.

    S:     screw axis (wx, wy, wz, vx, vy, vz) of a revolute joint, with |w| = 1.
    theta: joint angle [rad].
    """
    w = S[:3]
    v = S[3:]
    W = skew(w)

    # Rotation part: Rodrigues' formula.
    R = np.eye(3) + np.sin(theta) * W + (1 - np.cos(theta)) * (W @ W)

    # Translation part: p = G(theta) v. It accounts for the joint axis not
    # passing through the base origin, so points turn about the real axis.
    G = np.eye(3) * theta + (1 - np.cos(theta)) * W + (theta - np.sin(theta)) * (W @ W)
    p = G @ v

    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def fk(q):
    """Return the end-effector pose T(q) for seven joint angles q [rad].

    T is 4x4: T[:3, :3] is the hand's orientation R and T[:3, 3] its position p
    [m], both in the base frame.
    """
    # Apply the joints in order from the base (joint 1) to the hand (joint 7),
    # then the hand's zero-pose M.
    T = np.eye(4)
    for i in range(7):
        T = T @ exp_screw(SCREW_AXES[i], q[i])
    return T @ M


def adjoint(T):
    """Return the 6x6 adjoint Ad_T, which moves a screw axis or twist by the motion T.

    With rows ordered (w, v): Ad_T = [[R, 0], [[p] R, R]].
    """
    R = T[:3, :3]
    p = T[:3, 3]
    A = np.zeros((6, 6))
    A[:3, :3] = R
    A[3:, 3:] = R
    A[3:, :3] = skew(p) @ R
    return A


def space_jacobian(q):
    """Return the 6x7 space Jacobian J_s at joint angles q [rad].

    The spatial twist is J_s @ qdot. Row order is (w, v), matching SCREW_AXES.
    Column i is screw axis i moved to the current pose by joints 1 to i-1.
    """
    J = np.zeros((6, 7))
    T = np.eye(4)  # motion of joints 1 to i-1; for joint 1 nothing has moved yet
    for i in range(7):
        # Fill column i before adding joint i to T, because a joint's own angle
        # does not move its axis. Only the joints before it do.
        J[:, i] = adjoint(T) @ SCREW_AXES[i]
        T = T @ exp_screw(SCREW_AXES[i], q[i])
    return J
