#!/usr/bin/env bash
# Starts the Panda simulation in Gazebo Harmonic.
# Usage: bash run_sim.sh

# Stop if any command fails.
set -e

# Run from this script's folder so the relative paths below always work.
cd "$(dirname "$0")"

# Tell Gazebo where to look for model://panda.
export GZ_SIM_RESOURCE_PATH="$PWD/models:${GZ_SIM_RESOURCE_PATH:-}"

# Use the Gazebo Harmonic installed with apt. In a terminal where ROS 2 is
# sourced, GZ_CONFIG_PATH points gz at ROS's own copy of the Gazebo tools,
# which may not include the simulator. /usr/share/gz is the system's list of
# gz commands (and the default when ROS is not sourced), so look there first.
export GZ_CONFIG_PATH="/usr/share/gz${GZ_CONFIG_PATH:+:$GZ_CONFIG_PATH}"
GZ=/usr/bin/gz
if [ ! -x "$GZ" ]; then
    GZ=gz
fi

# -r starts the physics immediately. Without it the world opens paused.
# -v 3 prints errors, warnings and general messages to this terminal.
exec "$GZ" sim -r -v 3 worlds/panda_world.sdf
