"""Must be imported before any other isaacsim/omni module -- most of them
don't load correctly until SimulationApp has been constructed.

Also enables the ros2.bridge extension and ticks once, so anything that
imports omni.graph.core / omni.timeline / omni.replicator.core (e.g.
plugins/ros2.py) can safely do so at module level after this has run.
"""

import sys

# .bashrc's system ROS setup.bash puts the python3.12 rclpy on sys.path and clobbers
# Isaac Sim's python3.11 internal rclpy fallback. Drop it so that fallback loads clean.
sys.path = [p for p in sys.path if not p.startswith("/opt/ros/")]

from isaacsim import SimulationApp

# SimulationApp has to be built before argparse ever runs, so peek at argv directly.
# The calling script still declares --headless so it shows up in --help and doesn't
# trip "unrecognized argument".
HEADLESS = "--headless" in sys.argv

config = {
    "headless": HEADLESS,
    "width": 1280,
    "height": 720,
}

simulation_app = SimulationApp(config)

from isaacsim.core.utils.extensions import enable_extension

enable_extension("isaacsim.ros2.bridge")
simulation_app.update()  # tick once so the omnigraph can load
