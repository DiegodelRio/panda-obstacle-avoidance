"""
avoidance.py - How close the arm is to the ball, and which joint speeds push
it away.

What it does
    On every pass of the designed controller it finds the point c of the arm
    that is closest to the ball, the gap d between the two surfaces, and a set
    of joint speeds qdot_avoid that moves c straight away from the ball. It
    does not decide whether the hand may move: run_avoid.py passes qdot_avoid
    through the null space so the hand stays on its path.

How it fits with the other files
    Used by  run_avoid.py (every pass), arm_meshes.py (link_transforms()),
             plot_results.py and animate_results.py (the ball, and the capsule
             gap in the printed summary).
    Uses     kinematics.py and NumPy only, so it can be tested without Gazebo.
    Checked  test_avoid.py: each function against a hand calculation or a
             numerical derivative, then the whole move simulated in Python.

How it works
    The arm is modeled as 5 capsules (upper arm, elbow, forearm, wrist, hand).
    A capsule is a line segment with a radius: its surface is every point at
    that radius from the segment. On each call:
    1. Partial products. T_k = e^[S1]q1 ... e^[Sk]qk is the motion of every
       link moved by joints 1 to k (link_transforms(), same math as fk()).
    2. Capsules now. Each capsule's end points a and b, known at zero pose,
       move with the T_k of their link (point_now()).
    3. Closest point. On the segment from a to b, the point closest to the
       ball's center o is
           c = a + t (b - a),  t = (o - a).(b - a) / |b - a|^2  kept in [0, 1]
    4. Gap and direction. d = |c - o| - capsule radius - ball radius, and the
       unit vector n = (c - o) / |c - o| points from the ball toward c.
       The capsule with the smallest d is the one that counts (arm_clearance()).
    5. Point Jacobian. c is fixed to a link moved by joints 1 to k, so
           c_dot = J_c qdot,  J_c = J_v - [c] J_w   (first k columns, rest 0)
       the same conversion run_basic.py uses for the hand (point_jacobian()).
    6. Push. J_c^T n is the joint direction that moves c fastest along n. It
       is scaled by a factor that grows from 0 at d = D_SAFE to K_AVOID at d = 0:
           qdot_avoid = K_AVOID * max(0, D_SAFE - d) / D_SAFE * J_c^T n

    Why capsules and not the real meshes: the distance to a segment has a
    closed form and changes smoothly as the arm moves, so the push does not
    jump from pass to pass. The meshes (arm_meshes.py) are used only to measure
    the results. Near the ball they are about 20 mm wider than the capsules,
    which the 300 mm D_SAFE easily covers.

Settings
    BALL_CENTER, BALL_RADIUS  must match the ball in worlds/panda_world.sdf.
                              To move the ball, change it in both places.
    D_SAFE                    distance at which the push starts [m].
    K_AVOID                   strength of the push (the factor at d = 0).
"""

import numpy as np

from kinematics import SCREW_AXES, exp_screw, skew

# The obstacle. These match the red ball in panda_world.sdf.
BALL_CENTER = np.array([0.26, 0.12, 0.66])  # m
BALL_RADIUS = 0.08  # m

# The push starts when the arm is closer than D_SAFE to the ball surface.
D_SAFE = 0.30  # m
# Strength of the push: the factor that multiplies J_c^T n at contact.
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
    t = np.dot(o - a, d) / np.dot(d, d)
    # Past either end, the closest point is that end.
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
        a = point_now(start_zero, transforms[k])
        b = point_now(end_zero, transforms[k])

        c = closest_point_on_segment(a, b, BALL_CENTER)
        center_gap = np.linalg.norm(c - BALL_CENTER)
        clearance = center_gap - radius - BALL_RADIUS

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
