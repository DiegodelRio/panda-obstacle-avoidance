"""
path_markers.py - Draws the desired and actual hand paths inside Gazebo, and
sets the Gazebo camera to a preset view for recording videos.

What it does
    Display only. It draws, as small spheres so they show up in a video:
        dark gray dots   the desired straight line from A to B
        yellow ball      where the hand should be right now, p_d(t)
        colored trail    where the hand actually went, p(t) from fk(q)
                         (orange for the basic run, blue for the designed run)
    Nothing the controllers compute depends on it. --no-markers turns the
    drawing off, and --view none leaves the camera alone.

How it fits with the other files
    Used by  run_basic.py and run_avoid.py: parse_run_args() reads their
             command-line options, and a PathMarkers object receives
             p_d and p on every pass.
    Uses     gz-transport13 and gz.msgs10 (no ROS).

How it works
    1. start() launches a separate drawing process and waits (at most
       READY_WAIT seconds) while it sets the camera and draws the desired line.
    2. On every pass, update() drops (p_d, p) into a queue and returns at once.
    3. The drawing process collects the queue every UPDATE_PERIOD seconds,
       moves the yellow target and adds a trail sphere whenever the hand has
       moved MIN_TRAIL_STEP or more.
    4. stop() sends None, which tells the drawing process to finish.
    The markers and the camera are requests to two services of the Gazebo
    window: /marker_array (Marker_V message) and /gui/move_to/pose (GUICamera).

    Why a separate process: gz-transport's Python request() keeps Python's
    global lock (the GIL) while it waits for the answer. In the controller's
    program that is a deadlock: gz-transport receives joint states and service
    answers on the same background thread, and that thread needs the GIL to run
    the joint-state callback in gz_panda.py. So the answer is never read, the
    request times out, and the control loop is frozen the whole time. Here,
    every request runs in its own process with its own Node and no
    subscriptions, and the controller only drops positions into a queue, which
    never waits. If Gazebo does not answer, the drawing stops and the
    controller runs exactly as it would without it.

Settings
    VIEWS        camera presets (camera position, point it looks at) [m].
    *_SIZE       sphere diameters [m];  *_COLOR  (red, green, blue, alpha).
"""

import argparse
import math
import multiprocessing
import queue
import time

import numpy as np

# Gazebo services. Both belong to the Gazebo window, so it must be open.
MARKER_SERVICE = "/marker_array"
CAMERA_SERVICE = "/gui/move_to/pose"

# The first request also has to find the service, so it gets more time [ms].
FIRST_TIMEOUT_MS = 3000
TIMEOUT_MS = 1000

# How long the controller waits for the camera and the desired line before the
# arm starts moving [s]. It never waits after that.
READY_WAIT = 8.0

# How often the drawing process sends new markers [s], and how far the hand must
# move before a new trail sphere is added [m].
UPDATE_PERIOD = 0.05
MIN_TRAIL_STEP = 0.003

# All markers from this file share one namespace, so they can be cleared together.
NAMESPACE = "paths"

# Marker sizes (sphere diameters) [m] and spacing of the desired-line dots [m].
# The desired dots are wider than the trail, so when the hand follows the path
# the colored trail shows inside the gray dots instead of hiding them.
DESIRED_DOT_SIZE = 0.013
DESIRED_DOT_SPACING = 0.015
TARGET_SIZE = 0.022
TRAIL_SIZE = 0.008

# Colors as (red, green, blue, alpha), each from 0 to 1.
DESIRED_COLOR = (0.15, 0.15, 0.15, 1.0)
TARGET_COLOR = (1.0, 0.8, 0.0, 1.0)
BASIC_TRAIL_COLOR = (0.957, 0.447, 0.188, 1.0)  # orange, the same as in the plots
DESIGNED_TRAIL_COLOR = (0.145, 0.490, 0.878, 1.0)  # blue, the same as in the plots

# Marker ids. Each marker needs its own id inside the namespace.
TARGET_ID = 1
FIRST_DESIRED_ID = 100
FIRST_TRAIL_ID = 1000

# Camera presets: (camera position, point it looks at), both in meters.
VIEWS = {
    "iso": ((1.65, -1.45, 1.05), (0.32, 0.0, 0.42)),
    "front": ((2.30, 0.0, 0.55), (0.30, 0.0, 0.45)),
    "top": ((0.301, 0.0, 2.60), (0.30, 0.0, 0.0)),
    # Set by hand in Gazebo and read with: gz topic -e -t /gui/camera/pose -n 1
    "side": ((1.316, 0.533, 1.230), (0.474, 0.078, 0.264)),
}


def parse_run_args(argv, description):
    """Read the command-line options shared by run_basic.py and run_avoid.py."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--view",
        choices=list(VIEWS) + ["none"],
        default="iso",
        help="camera view to set before the run (default: iso, none = leave it)",
    )
    parser.add_argument(
        "--no-markers",
        action="store_true",
        help="do not draw the desired and actual paths in Gazebo",
    )
    parser.add_argument(
        "--wait",
        action="store_true",
        help="after setting the camera and drawing the path, wait for Enter "
             "before moving the arm (handy for recording)",
    )
    return parser.parse_args(argv)


def camera_orientation(eye, target):
    """Return the quaternion (w, x, y, z) of a camera at eye looking at target.

    A Gazebo camera looks along its own x axis with z up. Turning it by yaw about
    z and then by pitch about y gives q = q_z(yaw) * q_y(pitch). Positive pitch
    tilts the view down.
    """
    dx, dy, dz = (t - e for t, e in zip(target, eye))
    yaw = math.atan2(dy, dx)
    pitch = math.atan2(-dz, math.hypot(dx, dy))
    cz, sz = math.cos(yaw / 2), math.sin(yaw / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    return (cz * cp, -sz * sp, cz * sp, sz * cp)


class PathMarkers:
    """The controller's handle on the drawing process. None of its calls wait,
    except start(), which runs once before the arm moves."""

    def __init__(self, trail_color, view="iso", draw=True):
        self.view = None if view in (None, "none") else view
        self.draw = draw
        self.trail_color = trail_color
        self._process = None
        self._queue = None

    def start(self, point_a, point_b):
        """Start the drawing process, and wait until the camera is set and the
        desired line is drawn (or until it gives up)."""
        if not self.draw and self.view is None:
            return
        # "spawn" starts a clean Python, so the drawing process shares nothing
        # with the controller's gz-transport connection.
        context = multiprocessing.get_context("spawn")
        self._queue = context.Queue(maxsize=2000)
        ready = context.Event()
        self._process = context.Process(
            target=_drawing_process,
            args=(self._queue, ready, self.trail_color, self.view, self.draw,
                  [float(v) for v in point_a], [float(v) for v in point_b]),
            daemon=True,
        )
        self._process.start()
        if not ready.wait(timeout=READY_WAIT):
            print("Path markers: still starting. The run begins anyway.")

    def update(self, p_desired, p):
        """Hand the newest desired and actual hand positions to the drawing
        process. Returns at once; drops the point if the queue is full."""
        if self._queue is None or not self.draw:
            return
        try:
            self._queue.put_nowait((tuple(map(float, p_desired)), tuple(map(float, p))))
        except queue.Full:
            pass

    def stop(self):
        """Tell the drawing process to send its last markers and finish."""
        if self._process is None:
            return
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._process.join(timeout=3.0)
        if self._process.is_alive():
            self._process.terminate()
            self._process.join()
        # The drawing process is gone. Don't wait for points nobody will read,
        # and close the queue now rather than leaving it to Python's exit.
        self._queue.cancel_join_thread()
        self._queue.close()
        self._process = None
        self._queue = None


# ---------------- Everything below runs in the drawing process ----------------

def _drawing_process(work_queue, ready, trail_color, view, draw, point_a, point_b):
    """Entry point of the drawing process. Whatever happens inside, the
    controller is told to go ahead (ready), and Ctrl+C ends it quietly."""
    try:
        _draw(work_queue, ready, trail_color, view, draw, point_a, point_b)
    except KeyboardInterrupt:
        pass
    finally:
        ready.set()


def _draw(work_queue, ready, trail_color, view, draw, point_a, point_b):
    """Set the camera, draw the desired line, then draw the target and trail
    from the positions the controller sends, until it sends None."""
    try:
        from gz.msgs10.boolean_pb2 import Boolean
        from gz.msgs10.gui_camera_pb2 import GUICamera
        from gz.msgs10.marker_pb2 import Marker
        from gz.msgs10.marker_v_pb2 import Marker_V
        from gz.transport13 import Node
    except ImportError as error:
        print(f"Path markers are off ({error}). The controller still runs.")
        ready.set()
        return

    node = Node()

    def request(service, message, request_type, timeout_ms):
        """Send one request and return True if Gazebo answered it."""
        ok, _ = node.request(service, message, request_type, Boolean, timeout_ms)
        return bool(ok)

    # 1. Camera.
    if view is not None:
        eye, target = VIEWS[view]
        w, x, y, z = camera_orientation(eye, target)
        camera = GUICamera()
        camera.pose.position.x, camera.pose.position.y, camera.pose.position.z = eye
        camera.pose.orientation.w = w
        camera.pose.orientation.x = x
        camera.pose.orientation.y = y
        camera.pose.orientation.z = z
        if not request(CAMERA_SERVICE, camera, GUICamera, FIRST_TIMEOUT_MS):
            print("Camera view not set: the Gazebo window did not answer. Set the view by hand.")

    if not draw:
        ready.set()
        return

    def sphere(marker_id, position, size, rgba):
        """One sphere marker of diameter size [m] at position."""
        marker = Marker()
        marker.ns = NAMESPACE
        marker.id = marker_id
        marker.action = Marker.ADD_MODIFY
        marker.type = Marker.SPHERE
        marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = (
            float(v) for v in position
        )
        marker.pose.orientation.w = 1.0  # no rotation; an all-zero quaternion is invalid
        marker.scale.x = marker.scale.y = marker.scale.z = size
        for color in (marker.material.ambient, marker.material.diffuse, marker.material.emissive):
            color.r, color.g, color.b, color.a = rgba
        return marker

    def send(markers, timeout_ms=TIMEOUT_MS):
        """Send a list of markers in one request."""
        message = Marker_V()
        for marker in markers:
            message.marker.append(marker)
        return request(MARKER_SERVICE, message, Marker_V, timeout_ms)

    # 2. Clear markers from an earlier run, then draw the desired line as dots.
    clear = Marker()
    clear.ns = NAMESPACE
    clear.action = Marker.DELETE_ALL
    a = np.array(point_a)
    b = np.array(point_b)
    count = int(np.linalg.norm(b - a) / DESIRED_DOT_SPACING) + 1
    dots = [sphere(FIRST_DESIRED_ID + i, a + (b - a) * i / count, DESIRED_DOT_SIZE, DESIRED_COLOR)
            for i in range(count + 1)]
    if not send([clear] + dots, FIRST_TIMEOUT_MS):
        print("Path markers: the Gazebo window did not answer, so no paths are drawn. "
              "The controller is not affected.")
        ready.set()
        _drain(work_queue)
        return
    ready.set()

    # 3. Follow the controller: move the target, extend the trail.
    next_trail_id = FIRST_TRAIL_ID
    last_trail_point = None
    latest_target = None
    finished = False
    while not finished:
        new_markers = []
        deadline = time.monotonic() + UPDATE_PERIOD
        while time.monotonic() < deadline:
            try:
                item = work_queue.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                break
            if item is None:
                finished = True
                break
            p_desired, p = np.array(item[0]), np.array(item[1])
            latest_target = p_desired
            if last_trail_point is None or np.linalg.norm(p - last_trail_point) > MIN_TRAIL_STEP:
                new_markers.append(sphere(next_trail_id, p, TRAIL_SIZE, trail_color))
                next_trail_id += 1
                last_trail_point = p
        if latest_target is not None:
            new_markers.append(sphere(TARGET_ID, latest_target, TARGET_SIZE, TARGET_COLOR))
        if new_markers and not send(new_markers):
            print("Path markers: the Gazebo window stopped answering. The controller is not affected.")
            _drain(work_queue)
            return


def _drain(work_queue):
    """Keep emptying the queue until the controller says it's done, so nothing
    is left waiting when the program ends."""
    while True:
        try:
            if work_queue.get(timeout=1.0) is None:
                return
        except queue.Empty:
            continue
