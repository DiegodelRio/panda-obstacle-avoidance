"""
kinematics.py - Forward kinematics and space Jacobian of the Franka Panda.

What it does
    Given the seven joint angles q, it answers two questions:
      fk(q)              where is the hand (end-effector) and how is it turned?
      space_jacobian(q)  how does the hand move for given joint speeds qdot?
    Everything else in the project is built on these two functions.

How it fits with the other files
    Used by  run_basic.py and run_avoid.py (every pass of the control loop),
             avoidance.py (the same math for points on the arm), and through
             avoidance.py also arm_meshes.py.
    Uses     NumPy only. No Gazebo code, so it can be tested on any computer.
    Checked  test_kinematics.py compares fk() with two known poses and the
             Jacobian with one estimated numerically.

How it works (product of exponentials, everything in the base frame)
    1. Zero pose. With every joint at 0, the arm stands straight up and the hand
       (panda_hand_tcp) is at M: position (0.088, 0, 0.8226) m, pointing down.
    2. Screw axes. Each joint i is a rotation axis w_i through a point p_i. Its
       screw axis is S_i = (w_i, v_i) with v_i = -w_i x p_i (table SCREW_AXES).
    3. One joint. Turning joint i by q_i moves everything after it by the 4x4
       matrix e^[S_i]q_i (exp_screw):
           R = I + sin(q)[w] + (1 - cos(q))[w]^2               (Rodrigues)
           p = (I q + (1 - cos(q))[w] + (q - sin(q))[w]^2) v
    4. Forward kinematics. Apply the joints from the base out to the hand:
           T(q) = e^[S1]q1 e^[S2]q2 ... e^[S7]q7 M
    5. Space Jacobian. Column i is screw axis i carried to where joints 1 to i-1
       have moved it:
           J_s[:, i] = Ad(e^[S1]q1 ... e^[S(i-1)]q(i-1)) S_i
       J_s qdot is the twist (w, v_s). v_s is the speed of the point at the base
       origin, so the controllers convert it to the hand's own speed with
       p_dot = v_s - [p] w.

Inputs and outputs
    q is seven joint angles [rad]. fk() returns a 4x4 matrix: T[:3, :3] is the
    hand's orientation and T[:3, 3] its position [m]. space_jacobian() returns a
    6x7 matrix with rows (wx, wy, wz, vx, vy, vz).
"""

import numpy as np

# Screw axes at zero pose, one row per joint: (wx, wy, wz, vx, vy, vz) [m].
SCREW_AXES = np.array([
    [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],  # Joint 1
    [0.0, 1.0, 0.0, -0.333, 0.0, 0.0],  # Joint 2
    [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],  # Joint 3
    [0.0, -1.0, 0.0, 0.649, 0.0, -0.0825],  # Joint 4
    [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],  # Joint 5
    [0.0, -1.0, 0.0, 1.033, 0.0, 0.0],  # Joint 6
    [0.0, 0.0, -1.0, 0.0, 0.088, 0.0],  # Joint 7
])

# Hand pose at zero pose. The hand points down (its z is base -z) and is turned
# 45 degrees about the vertical, so its x and y axes are diagonal.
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

    R = np.eye(3) + np.sin(theta) * W + (1 - np.cos(theta)) * (W @ W)

    # G accounts for the axis not passing through the base origin.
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
