"""
avoidance.py - Distance from the arm to the ball, and the push that moves the
arm away from it.

Role in the project: the extra input of the designed controller. On every pass,
run_avoid.py calls arm_clearance() to find the part of the arm closest to the
ball, point_jacobian() to relate joint speeds to that point's motion, and
avoidance_velocity() to get joint speeds that move it away.
    Used by: run_avoid.py, plus arm_meshes.py and plot_results.py (which reuse
             link_transforms() and arm_clearance()) and test_avoid.py.
    Uses:    kinematics.py and NumPy only, so test_avoid.py can check it
             without the simulator.

The arm is modeled as 5 capsules. A capsule is a line segment with a radius,
so its surface is every point within that radius of the segment. Each capsule's
end points are fixed to one link, so they move with the product of
exponentials up to that link, the same math as fk().

This file uses only NumPy and kinematics.py, so test_avoid.py can check it
without the simulator running.
"""

import numpy as np

from kinematics import SCREW_AXES, exp_screw, skew

# The obstacle. These match the red ball in panda_world.sdf.
BALL_CENTER = np.array([0.26, 0.12, 0.66])  # m
BALL_RADIUS = 0.08  # m

# The push starts when the arm is closer than D_SAFE to the ball surface.
D_SAFE = 0.30  # m
# Strength of the push [rad/s per m].
K_AVOID = 20.0

# The arm as 5 capsules:
#   (name, start point at zero pose [m], end point at zero pose [m],
#    number of joints that move it, radius [m])
# Both end points of a capsule move with the same joints, because each end point
# lies on the axis of any joint between its own link and the capsule's link.
CAPSULES = [
    ("upper arm", np.array([0.0, 0.0, 0.333]), np.array([0.0825, 0.0, 0.649]), 3, 0.075),
    ("elbow", np.array([0.0825, 0.0, 0.649]), np.array([0.0, 0.0, 0.774]), 4, 0.075),
    ("forearm", np.array([0.0, 0.0, 0.774]), np.array([0.0, 0.0, 1.033]), 5, 0.07),
    ("wrist", np.array([0.0, 0.0, 1.033]), np.array([0.088, 0.0, 1.033]), 6, 0.07),
    ("hand", np.array([0.088, 0.0, 1.033]), np.array([0.088, 0.0, 0.88]), 7, 0.07),
]


def link_transforms(q):
    """Return the 8 partial products of exponentials at q.

    transforms[k] = e^[S1]q1 * ... * e^[Sk]qk, the motion of everything moved by
    joints 1 to k. transforms[0] is the identity, because nothing has moved yet.
    """
    transforms = [np.eye(4)]
    for i in range(7):
        transforms.append(transforms[-1] @ exp_screw(SCREW_AXES[i], q[i]))
    return transforms


def point_now(p_zero, T):
    """Return where a point fixed to a link is now, as a 3-vector [m].

    p_zero is the point's position at zero pose [m], and T is that link's 4x4
    partial product from link_transforms().
    """
    p_h = np.append(p_zero, 1.0)  # homogeneous coordinates (x, y, z, 1)
    return (T @ p_h)[:3]


def closest_point_on_segment(a, b, o):
    """Return the point on the segment from a to b that is closest to point o.

    a, b, o and the result are 3-vectors in the same frame.
    """
    d = b - a
    # Projection of o onto the line through a and b, as a fraction of a -> b.
    t = np.dot(o - a, d) / np.dot(d, d)
    # Past either end, the closest point is that end, so keep t in [0, 1].
    t = np.clip(t, 0.0, 1.0)
    return a + t * d


def arm_clearance(q):
    """Return (clearance, c, n, k) for the capsule closest to the ball.

    q:         seven joint angles [rad].

    clearance: gap between the arm surface and the ball surface [m]. Negative
               means they overlap.
    c:         the closest point on that capsule's segment, in the base frame.
    n:         unit vector from the ball center toward c.
    k:         number of joints that move that capsule.
    """
    transforms = link_transforms(q)
    best = None

    for _name, start_zero, end_zero, k, radius in CAPSULES:
        # Move the capsule's end points to where they are now.
        a = point_now(start_zero, transforms[k])
        b = point_now(end_zero, transforms[k])

        # Closest point on the segment, and the gap between the two surfaces.
        c = closest_point_on_segment(a, b, BALL_CENTER)
        center_gap = np.linalg.norm(c - BALL_CENTER)
        clearance = center_gap - radius - BALL_RADIUS

        # Keep the capsule that is closest to the ball.
        if best is None or clearance < best[0]:
            n = (c - BALL_CENTER) / center_gap
            best = (clearance, c, n, k)

    return best


def point_jacobian(J_s, c, k):
    """Return the 3x7 Jacobian of point c, fixed to a link moved by joints 1 to k.

    J_s is the 6x7 space Jacobian at the current q, and c is in the base frame
    [m]. The result J_c gives c's velocity: c_dot = J_c @ qdot [m/s].
    Same idea as the hand Jacobian in run_basic.py: c_dot = v_s - [c] w.
    """
    J_c = np.zeros((3, 7))
    J_w = J_s[:3, :k]
    J_v = J_s[3:, :k]
    # Joints after k do not move this link, so their columns stay 0.
    J_c[:, :k] = J_v - skew(c) @ J_w
    return J_c


def avoidance_velocity(clearance, J_c, n):
    """Return the 7 joint speeds [rad/s] that push point c away from the ball.

    clearance, J_c and n come from arm_clearance() and point_jacobian().

        qdot_avoid = K_AVOID * max(0, D_SAFE - clearance) / D_SAFE * J_c^T n

    J_c^T n is the joint direction that moves c fastest along n, away from the
    ball. The push is 0 beyond D_SAFE and grows linearly as the arm gets closer.
    """
    push = K_AVOID * max(0.0, D_SAFE - clearance) / D_SAFE
    return push * (J_c.T @ n)
