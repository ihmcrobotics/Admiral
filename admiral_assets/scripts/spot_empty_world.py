"""
spot_empty_world.py

Spot robot alone in an empty world, centered at the origin, bridged to ROS2.
"""

from core.boot import simulation_app  # must be imported first -- see core/boot.py

import numpy as np
import omni.timeline

from core.spot import PHYSICS_DT, Spot
from core.world import create_world


def main():
    world, stage = create_world(PHYSICS_DT)

    spot = Spot(position=np.array([0.0, 0.0, 0.7]))

    world.reset()
    spot.initialize(world)

    print("[INFO] Spot simulation is ready. Starting clock..")
    omni.timeline.get_timeline_interface().play()

    while simulation_app.is_running():
        if not spot.use_locomotion_policy:
            spot.step_floating(PHYSICS_DT)

        try:
            world.step(render=True)
        except RuntimeError:
            pass


if __name__ == "__main__":
    main()
    simulation_app.close()
