"""
arm_meshes.py - The Panda's collision meshes placed at any joint angles q, and
the real gap between the arm and the ball.

What it does
    Gazebo detects contact with the triangle meshes in
    models/panda/meshes/collision (about 2300 triangles for the whole arm).
    This file puts those same triangles where they are at a logged q and
    measures the smallest distance to the ball. So "touching" here means the
    same thing as a contact in Gazebo.

How it fits with the other files
    Used by  plot_results.py (clearance figure) and animate_results.py (the
             arm drawing and the CLEAR / COLLISION label). Only after the runs:
             the controllers use the capsule model in avoidance.py instead.
    Uses     avoidance.py (link_transforms(), the ball), NumPy and the
             standard library.

How it works
    1. Load each link's STL file once, when this file is imported (load_stl()).
    2. Find each link's frame at zero pose, M_link, by walking the joint chain
       in model.sdf: each joint's <pose> places its child link in its parent's
       frame (zero_pose_frames(), pose_matrix()).
    3. At joint angles q, a link moved by joints 1 to k is at
           T_link(q) = e^[S1]q1 ... e^[Sk]qk M_link
       the same product of exponentials as fk(). Every triangle corner moves
       by that transform (arm_triangles()).
    4. For every triangle, find its point closest to the ball's center. It can
       be a corner, a point on an edge, or a point inside, and the signs of a
       few dot products tell which (Ericson, Real-Time Collision Detection,
       5.1.5). All triangles are done at once with NumPy
       (closest_points_on_triangles()).
    5. Gap = smallest of those distances - ball radius (mesh_clearance()).
       Negative means the mesh reaches into the ball.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from avoidance import BALL_CENTER, BALL_RADIUS, link_transforms

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "panda"

# For each link: its collision mesh, and how many joints move it.
LINK_MESHES = [
    ("panda_link0", "link0.stl", 0),
    ("panda_link1", "link1.stl", 1),
    ("panda_link2", "link2.stl", 2),
    ("panda_link3", "link3.stl", 3),
    ("panda_link4", "link4.stl", 4),
    ("panda_link5", "link5.stl", 5),
    ("panda_link6", "link6.stl", 6),
    ("panda_link7", "link7.stl", 7),
    ("panda_hand", "hand.stl", 7),
]


def load_stl(path):
    """Return the triangles of a binary STL file as an (n, 3, 3) array [m]."""
    data = Path(path).read_bytes()
    count = int.from_bytes(data[80:84], "little")
    # Each triangle record: normal (3 floats), 3 corners (9 floats), 2 spare bytes.
    record = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("spare", "<u2")])
    triangles = np.frombuffer(data, dtype=record, count=count, offset=84)["corners"]
    return triangles.astype(float)


def pose_matrix(text):
    """Return the 4x4 transform of an SDF pose "x y z roll pitch yaw"."""
    x, y, z, roll, pitch, yaw = (float(v) for v in text.split())
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    # SDF uses fixed-axis roll, pitch, yaw: R = Rz(yaw) Ry(pitch) Rx(roll).
    R = (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
         @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
         @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [x, y, z]
    return T


def zero_pose_frames():
    """Return {link name: 4x4 frame at zero pose} by walking the joints in model.sdf.

    In this model every link's frame sits on the joint that drives it, so a
    link's frame is its parent's frame times the joint's pose.
    """
    model = ET.parse(MODEL_DIR / "model.sdf").getroot().find("model")
    frames = {"panda_link0": np.eye(4)}
    for joint in model.findall("joint"):
        pose = joint.find("pose")
        if pose is None:
            continue  # the fixed joint to the world
        frames[joint.findtext("child")] = frames[joint.findtext("parent")] @ pose_matrix(pose.text)
    return frames


def _load_meshes():
    """Each link's mesh written in its zero-pose frame, ready to be moved."""
    frames = zero_pose_frames()
    meshes = []
    for link, filename, k in LINK_MESHES:
        triangles = load_stl(MODEL_DIR / "meshes" / "collision" / filename)
        meshes.append((k, frames[link], triangles))
    return meshes


# Loaded once, when this file is first imported.
MESHES = _load_meshes()


def arm_triangles(q):
    """Return every triangle of the arm at joint angles q, as an (n, 3, 3) array [m]."""
    transforms = link_transforms(q)
    placed = []
    for k, M_link, triangles in MESHES:
        # Same product of exponentials as fk(): joints 1 to k, then the link's
        # zero-pose frame.
        T = transforms[k] @ M_link
        # Move every corner: R p + t. The corners are stored as rows, so they
        # are multiplied by R transposed.
        placed.append(triangles @ T[:3, :3].T + T[:3, 3])
    return np.concatenate(placed)


def closest_points_on_triangles(p, triangles):
    """Return the closest point to p on each triangle, as an (n, 3) array.

    The point can be a corner, a point on an edge, or a point inside the
    triangle. This checks the regions in that order (Ericson, Real-Time
    Collision Detection, section 5.1.5), for all triangles at once.
    """
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    ab, ac = b - a, c - a
    ap, bp, cp = p - a, p - b, p - c
    dot = lambda u, v: np.einsum("ij,ij->i", u, v)  # row-by-row dot product
    # Where p projects along the two edges from each corner. Their signs tell
    # which corner, edge or inside region holds the closest point.
    d1, d2 = dot(ab, ap), dot(ac, ap)
    d3, d4 = dot(ab, bp), dot(ac, bp)
    d5, d6 = dot(ab, cp), dot(ac, cp)
    # Proportional to the barycentric weights of p's projection onto the
    # triangle's plane. A negative one means p is outside the opposite edge.
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2

    # Every candidate is computed for every triangle. A division by zero only
    # happens in a region that does not apply to that triangle, so its result
    # is never picked.
    with np.errstate(divide="ignore", invalid="ignore"):
        on_ab = a + (d1 / (d1 - d3))[:, None] * ab
        on_ac = a + (d2 / (d2 - d6))[:, None] * ac
        on_bc = b + ((d4 - d3) / ((d4 - d3) + (d5 - d6)))[:, None] * (c - b)
        total = va + vb + vc
        inside = a + (vb / total)[:, None] * ab + (vc / total)[:, None] * ac

    regions = [
        (d1 <= 0) & (d2 <= 0),                            # corner a
        (d3 >= 0) & (d4 <= d3),                           # corner b
        (vc <= 0) & (d1 >= 0) & (d3 <= 0),                # edge ab
        (d6 >= 0) & (d5 <= d6),                           # corner c
        (vb <= 0) & (d2 >= 0) & (d6 <= 0),                # edge ac
        (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0),      # edge bc
    ]
    choices = [a, b, on_ab, c, on_ac, on_bc]
    out = inside.copy()
    # Fill in reverse, so the first region that matches wins.
    for region, point in reversed(list(zip(regions, choices))):
        out[region] = point[region]
    return out


def mesh_clearance(q):
    """Return the gap [m] between the arm's collision meshes and the ball surface.

    Negative means the meshes reach inside the ball, so the two are in contact.
    """
    triangles = arm_triangles(q)
    closest = closest_points_on_triangles(BALL_CENTER, triangles)
    return np.min(np.linalg.norm(closest - BALL_CENTER, axis=1)) - BALL_RADIUS
