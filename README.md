# Panda Obstacle Avoidance

A Franka Emika Panda moves its end-effector in a straight line from point A to point B while a fixed ball sits in the way of its arm. Two controllers are compared:

- **Basic controller:** Jacobian pseudoinverse. It tracks the path but drives the forearm into the ball.
- **Designed controller:** the same pseudoinverse plus a null-space term that swings the elbow around the ball while the end-effector keeps tracking the path.

All kinematics and controllers are written from scratch with NumPy: product-of-exponentials forward kinematics, the space Jacobian, the pseudoinverse and the null-space projector. The arm is simulated in Gazebo Harmonic and controlled from Python through Gazebo's own messaging library, gz-transport. ROS is not used.

**Project page with videos and plots: https://diegodelrio.github.io/panda-obstacle-avoidance/**

MECH 5390/6390 Special Topics: Modern Robotics, Fall 2026, The University of Texas at El Paso.

## For the instructor

**Without running anything**

1. The [project page](https://diegodelrio.github.io/panda-obstacle-avoidance/) shows both runs recorded in Gazebo, a side-by-side replay with the arm-to-ball clearance and CLEAR or COLLISION, a second-by-second timeline of each run, the code architecture, the math, and the results.
2. Every script starts with a header that explains what it does, how it fits with the other files, how it works step by step with the equations, and what result to expect. Start with `scripts/run_avoid.py` (the designed controller) and `scripts/avoidance.py` (the distance to the ball and the push away from it).
3. Results: the basic controller's forearm hits the ball at 3.1 s and the hand ends 269 mm from B. The designed controller tracks the line to within 2.2 mm and never comes closer than 67.6 mm to the ball. See [Results](#results).

**To run it**, after [Install](#install): the two checks below take a few seconds and need no Gazebo. Each simulation run takes 10 to 20 seconds once Gazebo is open.

```bash
/usr/bin/python3 scripts/test_kinematics.py
/usr/bin/python3 scripts/test_avoid.py
```

Then [Run the simulation](#run-the-simulation): Gazebo in one terminal, a controller in another, restarting Gazebo between the two controllers.

## Code architecture

Gazebo simulates the arm and the ball. A separate Python program runs the control loop: it reads the joint angles, computes joint speeds with NumPy, and sends joint targets back. After the runs, other Python scripts turn the logged data into the figures and the replay on the project page. The math (`kinematics.py`, `avoidance.py`) never imports Gazebo, so the tests check it without the simulator.

```
Gazebo Harmonic        run_sim.sh, worlds/panda_world.sdf, models/panda/model.sdf
   |  joint angles q, sim time                      ^  joint targets q_target
   v                                                |
gz_panda.py            GzPanda.read_with_time()     GzPanda.send()
   |                                                ^
   v                                                |
run_basic.py / run_avoid.py      control loop, about 100 passes per simulated second
   |-- kinematics.py      fk(), space_jacobian()
   |-- avoidance.py       arm_clearance(), point_jacobian(), avoidance_velocity()   designed only
   |-- path_markers.py    camera and path drawing, in its own process               display only
   v
results/basic_run.csv, results/avoid_run.csv        one row per pass
   v
plot_results.py, animate_results.py, arm_meshes.py  ->  docs/media/ (figures, replay)
```

One pass of the control loop, in `main()` of `run_basic.py` and `run_avoid.py`:

1. `panda.read_with_time()`: the joint angles `q`, Gazebo's time `t`, and `dt` since the last pass.
2. `desired_motion(t)`: where the end-effector should be (`p_d`) and how fast it should move (`v_d`).
3. `fk(q)`: where the end-effector is (`R`, `p`).
4. `space_jacobian(q)`, then its linear rows shifted to the end-effector: `J` (6 × 7).
5. `J_pinv @ twist`: joint speeds that follow the path and keep the hand pointing down. The basic controller stops here.
6. Designed only: `arm_clearance(q)`, `point_jacobian()` and `avoidance_velocity()` give the push away from the ball.
7. Designed only: `N = I - J_pinv @ J` keeps the part of the push that does not move the end-effector, and `qdot = qdot_track + N @ qdot_avoid`.
8. Clip the speeds, `q_target += qdot * dt`, clip to the joint limits, and `panda.send(q_target)`. Gazebo's joint controllers drive each joint to its target.
9. Log one row: `t`, `p_d`, `p`, `q`.

Each script starts with a header that explains it in the same order: what it does, how it fits with the other files, how it works step by step with the equations, what result to expect, and how to run it. The comments in `run_basic.py` and `run_avoid.py` use the step numbers above, and each function's docstring gives its inputs and outputs with units. The project page shows the same structure as a diagram, with the designed controller's code.

## Requirements

- Ubuntu 22.04 or 24.04
- Gazebo Harmonic, with its Python bindings
- Python 3 with NumPy, and matplotlib and ffmpeg for the plots and the replay video
- git

The project runs on a CPU and does not need a dedicated GPU.

## Install

### 1. Gazebo Harmonic and its Python bindings

```bash
sudo apt-get update
sudo apt-get install curl lsb-release gnupg
sudo curl https://packages.osrfoundation.org/gazebo.gpg --output /usr/share/keyrings/pkgs-osrf-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/pkgs-osrf-archive-keyring.gpg] https://packages.osrfoundation.org/gazebo/ubuntu-stable $(lsb_release -cs) main" | sudo tee /etc/apt/sources.list.d/gazebo-stable.list > /dev/null
sudo apt-get update
sudo apt-get install gz-harmonic python3-gz-transport13
```

If ROS 2 is installed on the same computer, run `apt-get install -s gz-harmonic` first and check that it does not remove any `ros-*` packages.

### 2. NumPy, matplotlib, ffmpeg and git

```bash
sudo apt-get install python3-numpy python3-matplotlib ffmpeg git
```

| Package | Used for |
| --- | --- |
| `python3-numpy` | All the kinematics and both controllers |
| `python3-matplotlib` | The figures (`plot_results.py`) and the replay video (`animate_results.py`) |
| `ffmpeg` | Encoding the replay video to MP4 (`animate_results.py`) |
| `git` | Getting the code |

They are installed with `apt`, not `pip`, because the scripts run with the system Python (`/usr/bin/python3`), the same one the Gazebo bindings are installed for. The controllers need only NumPy; matplotlib and ffmpeg are needed only for the plots and the video.

### 3. Check the install

```bash
gz sim shapes.sdf
```

A window with six simple shapes should open.

If `gz sim` only prints a list of commands (`help`, `sdf`), ROS 2 is sourced in that terminal, and its setup points `gz` at ROS's own copy of the Gazebo tools. `run_sim.sh` handles this by itself. To check the install by hand, run:

```bash
GZ_CONFIG_PATH=/usr/share/gz /usr/bin/gz sim shapes.sdf
```

Close the window, then run:

```bash
/usr/bin/python3 -c "from gz.transport13 import Node; import numpy, matplotlib; print('ok')"
ffmpeg -version | head -1
```

The first line should print `ok` and the second the ffmpeg version.

### 4. Get the code

```bash
git clone https://github.com/DiegodelRio/panda-obstacle-avoidance.git
cd panda-obstacle-avoidance
```

## Check the math without Gazebo

These tests use only NumPy, so they run without the simulator:

```bash
/usr/bin/python3 scripts/test_kinematics.py
/usr/bin/python3 scripts/test_avoid.py
```

Each test should end with `All ... checks passed.` The last avoidance check simulates the whole A-to-B move in Python.

## Run the simulation

Use two terminals, both in the project folder. Run one controller at a time, and start Gazebo fresh for each one, because both runs begin with the arm at point A.

### Basic controller

**Terminal 1:** start Gazebo.

```bash
bash run_sim.sh
```

The arm rises from straight up and stops with its end-effector at the green dot (point A). The red ball is the obstacle, and the magenta dot is point B.

**Terminal 2:** run the basic controller.

```bash
/usr/bin/python3 scripts/run_basic.py
```

The forearm runs into the ball about 3 s into the move. When the results print, close Gazebo with Ctrl+C in Terminal 1.

### Designed controller

**Terminal 1:** start Gazebo again, so the arm is back at point A.

```bash
bash run_sim.sh
```

**Terminal 2:** run the designed controller.

```bash
/usr/bin/python3 scripts/run_avoid.py
```

The elbow swings away from the ball while the end-effector follows the line to B.

If a run prints `The arm is not at point A`, Gazebo was not restarted after the previous run.

### What you see

Each run moves the camera to a preset view and draws the paths in Gazebo:

- gray dots: the desired straight line from A to B
- yellow ball: where the end-effector should be at that moment
- orange (basic) or blue (designed) trail: where the end-effector actually went

At the end, each run prints its largest tracking error and saves its data to the `results` folder.

### Options

Both scripts take these options:

| Option | Effect |
| --- | --- |
| `--view iso`, `front`, `top`, `side` or `none` | Camera view set before the run (default `iso`; `none` leaves the camera alone) |
| `--no-markers` | Don't draw the paths in Gazebo |
| `--wait` | Set the camera and draw the desired line, then wait for Enter before moving. Use this to start a screen recording first. |

### Troubleshooting

| What you see | Why | What to do |
| --- | --- | --- |
| `gz sim` prints only a list of commands (`help`, `sdf`) | ROS 2 is sourced in that terminal, and it points `gz` at ROS's own copy of the Gazebo tools | Use `bash run_sim.sh`, which handles this. By hand: `GZ_CONFIG_PATH=/usr/share/gz /usr/bin/gz sim ...` |
| `ModuleNotFoundError: No module named 'gz'` | The script was started with a conda or virtual-environment Python | Start every script with `/usr/bin/python3`, the Python the Gazebo packages are installed for |
| `No joint state arrived. Check that bash run_sim.sh is running.` | Gazebo is not running yet, or it is still loading | Start `bash run_sim.sh` in another terminal, wait for the window, and run the controller again |
| `The arm is not at point A. Restart the simulator and try again.` | An earlier run already moved the arm | Close Gazebo (Ctrl+C in its terminal), run `bash run_sim.sh` again, then the controller |
| `Camera view not set` or `Path markers: the Gazebo window did not answer` | The Gazebo window was slow to open | Harmless: the controller runs normally. Set the view by hand, or add `--view none --no-markers` |
| The Gazebo window stays black or closes with an OpenGL error (common in virtual machines) | No 3D graphics driver | Run `export LIBGL_ALWAYS_SOFTWARE=1` in both terminals before starting. Gazebo is slower, but the results are the same because the controller uses Gazebo's clock |
| `ModuleNotFoundError: No module named 'matplotlib'`, or an error about `ffmpeg` | Install step 2 was skipped | `sudo apt-get install python3-matplotlib ffmpeg` |
| `Could not get lock /var/lib/dpkg/lock-frontend` during install | Ubuntu is installing its automatic updates | Wait until they finish, then run the command again |

To check only the connection between Python and Gazebo, run this with Gazebo open. It swings joint 1 and prints PASS or FAIL:

```bash
/usr/bin/python3 scripts/check_motion.py
```

## Plots and replay video

After both controllers have run, draw the figures from `results/basic_run.csv` and `results/avoid_run.csv`:

```bash
/usr/bin/python3 scripts/plot_results.py
/usr/bin/python3 scripts/animate_results.py
```

`plot_results.py` saves five figures and prints the numbers for the results table. `animate_results.py` replays both runs side by side as a 3D animation, with the time, the gap between the arm and the ball, and CLEAR or COLLISION. Both save to `docs/media/`, where the project page uses them.

These two need matplotlib, and `animate_results.py` also needs ffmpeg (Install, step 2). `ModuleNotFoundError: No module named 'matplotlib'` or an error that mentions `ffmpeg` means that step was skipped.

## Results

| Controller | Largest tracking error | Final position error | Closest approach to the ball |
| --- | --- | --- | --- |
| Basic | 346.6 mm | 269.4 mm | Touches it at 3.1 s |
| Designed | 2.2 mm | 0.0 mm | 67.6 mm |

The closest approach is measured between the ball and the arm's collision meshes, the shapes Gazebo uses for contact. The capsule model the controller uses gives 87.0 mm for the designed run: near the ball, the forearm is about 20 mm wider than its capsule. The videos and plots are on the [project page](https://diegodelrio.github.io/panda-obstacle-avoidance/).

## How it works

### Forward kinematics (`scripts/kinematics.py`)

Product of exponentials, with the screw axes and the end-effector pose `M` found at zero pose:

$$T(q) = e^{[S_1]q_1} e^{[S_2]q_2} \cdots e^{[S_7]q_7} M$$

The space Jacobian's column *i* is screw axis *i* moved by joints 1 to *i* − 1:

$$J_{s,i} = \mathrm{Ad}_{e^{[S_1]q_1} \cdots e^{[S_{i-1}]q_{i-1}}} \, S_i$$

The controllers use the Jacobian of the end-effector point `p`, whose linear rows are shifted from the base origin to the end-effector:

$$J = \begin{bmatrix} J_\omega \\ J_v - [p] J_\omega \end{bmatrix}$$

### Basic controller (`scripts/run_basic.py`)

The desired path is a straight line with a quintic time scaling, so the hand starts and stops at rest:

$$p_d(t) = A + s(t)(B - A), \qquad s(\tau) = 10\tau^3 - 15\tau^4 + 6\tau^5, \quad \tau = t / T$$

The joint speeds come from the pseudoinverse, with feedback on the position and orientation errors:

$$\dot q = J^{+} \begin{bmatrix} \omega_{cmd} \\ v_{cmd} \end{bmatrix}, \qquad v_{cmd} = \dot p_d + K (p_d - p), \qquad J^{+} = J^T (J J^T)^{-1}$$

### Designed controller (`scripts/avoidance.py`, `scripts/run_avoid.py`)

The arm has 7 joints and the task uses 6, so one joint motion is left over. The null-space term uses it to move the elbow without moving the hand:

$$\dot q = J^{+} \begin{bmatrix} \omega_{cmd} \\ v_{cmd} \end{bmatrix} + (I - J^{+} J)\, \dot q_{avoid}$$

$$\dot q_{avoid} = k \, \frac{\max(0,\ d_{safe} - d)}{d_{safe}} \, J_c^T n$$

Here `d` is the gap between the arm and the ball, `c` is the point of the closest capsule's center line that is nearest the ball, `n` points from the ball toward `c`, and `J_c` is the Jacobian of `c`. The arm is modeled as 5 capsules to find `d`.

### Checking the gap with the real shapes (`scripts/arm_meshes.py`)

The capsules are a simplified model, so the results are measured with the arm's collision meshes instead. Each mesh is fixed to one link, whose frame at zero pose `M_link` comes from the joint chain in `model.sdf`. At joint angles `q` the mesh moves with the same product of exponentials as the end-effector, `e^[S1]q1 ⋯ e^[Sk]qk · M_link`. The gap is the distance from the ball's center to the closest point on any mesh triangle, minus the ball's radius.

### How Gazebo moves the joints

The controllers send joint position targets, not torques. In `model.sdf`, each joint has a JointPositionController plugin that listens on `/panda/jointN/cmd_pos` and drives its joint toward the target at up to 1.5 rad/s. A JointStatePublisher plugin publishes every joint's angle and speed, stamped with the simulation time. Gazebo's physics runs at 1 kHz, ten times faster than the control loop. The ball is a static model with a collision shape, so the arm cannot push it, and Gazebo's contact solver stops the arm when its collision meshes reach the ball.

### Timing

The control loop runs about 100 times a second. Each pass reads the joint angles and Gazebo's simulation time, computes the joint speeds, and moves the joint targets forward by the joint speeds times the simulated time since the last pass. Because time comes from Gazebo's clock, the path slows down with the simulation if the computer is busy, so the arm never has to catch up.

### Drawing in Gazebo (`scripts/path_markers.py`)

The camera and the path markers are set through Gazebo's GUI services. Those requests run in a separate Python process: gz-transport's Python `request()` holds Python's global lock while it waits, which would freeze the control loop.

## Project layout

```
run_sim.sh                 Starts Gazebo with the Panda world
worlds/panda_world.sdf     Ground, light, Panda, the ball, and points A and B
models/panda/              Panda model: SDF, meshes, licence and notice
scripts/
  gz_panda.py              Reads joint angles and sim time from Gazebo, sends joint targets
  kinematics.py            Forward kinematics and space Jacobian
  test_kinematics.py       Checks kinematics.py without Gazebo
  run_basic.py             Trajectory and basic controller
  avoidance.py             Arm-to-ball distance and the avoidance push
  run_avoid.py             Designed controller
  test_avoid.py            Checks avoidance.py and run_avoid.py without Gazebo
  path_markers.py          Camera views and path drawing in Gazebo
  plot_results.py          Figures from the logged runs
  arm_meshes.py            Collision meshes at any joint angles, and their gap to the ball
  animate_results.py       Side-by-side 3D replay of both runs, with clearance and status
  check_motion.py          Connection check between Python and Gazebo
results/                   Logged runs (CSV), one row per control pass
docs/                      Project page (GitHub Pages), videos and figures
```

## Credits

The Panda geometry, meshes and inertia values come from `franka_description`, using the copy in [example-robot-data](https://github.com/Gepetto/example-robot-data), under the Apache 2.0 licence. The changes made for this project are listed in `models/panda/NOTICE.md`.
