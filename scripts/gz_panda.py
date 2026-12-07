"""
gz_panda.py - The connection between Python and the Panda in Gazebo.

What it does
    Moves numbers in and out of the simulator, and nothing else: it reads the
    seven joint angles from Gazebo and sends seven joint targets back. It has
    no kinematics or control, so the controllers stay in plain NumPy and can
    be tested without Gazebo.

How it fits with the other files
    Used by  run_basic.py, run_avoid.py and check_motion.py. Nothing else talks
             to Gazebo's joints.
    Uses     gz-transport13 and gz.msgs10, Gazebo's own messaging library and
             its Python bindings. ROS is not involved.

How it works
    Reading (Gazebo to Python)
        The JointStatePublisher plugin in model.sdf publishes every joint's
        angle and speed on STATE_TOPIC, stamped with Gazebo's simulation time.
        gz-transport calls _on_state() on its own background thread for each
        message. _on_state() sorts the joints by name and stores them with the
        time stamp. read() and read_with_time() return a copy of the newest
        values. A lock keeps the two threads from seeing a half-written state.

    Writing (Python to Gazebo)
        send() publishes one number per joint on /panda/jointN/cmd_pos. Each
        joint's JointPositionController plugin in model.sdf moves that joint
        toward the number, at most 1.5 rad/s.

    Why the time stamp matters: the controllers use Gazebo's time, not the
    computer's, to compute dt. If the simulation runs slower than real time
    (for example during a screen recording), the path slows down with it.

Run scripts that import this file with /usr/bin/python3, because the gz Python
packages are installed for the system Python, not for conda or a venv.
"""

import threading
import time

from gz.msgs10.double_pb2 import Double
from gz.msgs10.model_pb2 import Model
from gz.transport13 import Node

# The seven arm joints, in the order used by every list in this project.
JOINT_NAMES = [f"panda_joint{i}" for i in range(1, 8)]

# Gazebo publishes all joint states here. The name is built from the world and
# model names in panda_world.sdf.
STATE_TOPIC = "/world/panda_world/model/panda/joint_state"

# Each joint has its own command topic, as set in model.sdf.
COMMAND_TOPICS = [f"/panda/joint{i}/cmd_pos" for i in range(1, 8)]


class GzPanda:
    """Reads joint states from Gazebo and sends joint position targets to it."""

    def __init__(self):
        # The Node owns every gz-transport connection, so it must stay alive
        # for as long as this object does.
        self._node = Node()

        # Written by gz-transport's thread (_on_state), read by the main program.
        self._lock = threading.Lock()
        self._q = None
        self._qd = None
        self._sim_time = None
        self._last_update = None

        # One publisher for each joint's command topic.
        self._publishers = [
            self._node.advertise(topic, Double) for topic in COMMAND_TOPICS
        ]

        # Run _on_state each time Gazebo publishes a joint state message.
        if not self._node.subscribe(Model, STATE_TOPIC, self._on_state):
            raise RuntimeError(f"Could not subscribe to {STATE_TOPIC}")

    def _on_state(self, msg):
        """Store the latest joint angles and speeds from Gazebo.

        msg is a gz.msgs.Model with one entry per joint, stamped with Gazebo's
        simulation time.
        """
        # Gazebo does not promise an order, so index the joints by name.
        positions = {}
        velocities = {}
        for joint in msg.joint:
            # Keep only the last part of a scoped name such as panda::panda_joint1.
            name = joint.name.split("::")[-1]
            positions[name] = joint.axis1.position
            velocities[name] = joint.axis1.velocity

        # Ignore a message that does not contain all seven arm joints.
        if not all(name in positions for name in JOINT_NAMES):
            return

        # Gazebo stamps each message with the simulation time of the measurement.
        sim_time = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nsec

        with self._lock:
            self._q = [positions[name] for name in JOINT_NAMES]
            self._qd = [velocities[name] for name in JOINT_NAMES]
            self._sim_time = sim_time
            self._last_update = time.monotonic()

    def wait_for_state(self, timeout=5.0):
        """Return True once a joint state arrives, or False after timeout seconds."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                if self._q is not None:
                    return True
            time.sleep(0.01)
        return False

    def read(self):
        """Return copies of the latest joint angles [rad] and speeds [rad/s]."""
        q, qd, _ = self.read_with_time()
        return q, qd

    def read_with_time(self):
        """Like read(), plus the simulation time [s] when Gazebo measured them.

        Simulation time can run slower than the computer's clock when the
        computer is busy, so controllers should use it to measure time.
        """
        with self._lock:
            if self._q is None:
                raise RuntimeError("No joint state received yet")
            return list(self._q), list(self._qd), self._sim_time

    def send(self, q_target):
        """Send seven joint position targets [rad] to Gazebo."""
        if len(q_target) != len(self._publishers):
            raise ValueError(f"Expected 7 joint targets, got {len(q_target)}")

        for publisher, value in zip(self._publishers, q_target):
            msg = Double()
            msg.data = float(value)
            publisher.publish(msg)
