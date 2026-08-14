"""Must be imported before any other isaacsim/omni module -- most of them
don't load correctly until SimulationApp has been constructed.

Also enables the ros2.bridge extension and ticks once, so anything that
imports omni.graph.core / omni.timeline / omni.replicator.core (e.g.
plugins/ros2.py) can safely do so at module level after this has run.
"""

from isaacsim import SimulationApp

config = {
    "headless": False,
    "width": 1280,
    "height": 720,
}

simulation_app = SimulationApp(config)

from isaacsim.core.utils.extensions import enable_extension

enable_extension("isaacsim.ros2.bridge")
simulation_app.update()  # tick once so the omnigraph can load
