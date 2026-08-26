"""
spot_empty_world.py

Spot robot alone in an empty world, centered at the origin, bridged to ROS2.
"""

from core.boot import simulation_app  # must be imported first -- see core/boot.py

import argparse

import numpy as np
import omni.timeline

from core.spot import PHYSICS_DT, Spot
from core.world import create_world


def parse_args():
    parser = argparse.ArgumentParser(description="Spot in an empty world.")
    parser.add_argument(
        "--floating", action="store_true", default=False,
        help="If set, disable the locomotion policy (robot becomes a floating, non-locomoting articulation).",
    )
    parser.add_argument(
        "--policy", type=str, default="ihmc", choices=["ihmc", "default", "arm"],
        help="Which locomotion policy to load: ihmc (ship_deck), default, or arm (mschweig). "
             "Ignored when --floating is set.",
    )
    parser.add_argument(
        "--model", type=str, default="legs", choices=["legs", "arm"],
        help="Which Spot USD model to load: legs (armless) or arm (mschweig spot_arm.usd). "
             "Defaults to whichever model --policy was trained against; only needed to "
             "override, e.g. running the arm model with --floating regardless of --policy.",
    )
    parser.add_argument(
        "--headless", action="store_true", default=False,
        help="Run with no Isaac Sim GUI window. Read by core/boot.py at import time. "
             "Rendering still runs so the ROS2 camera topics keep publishing.",
    )
    args = parser.parse_args()
    if args.model == "arm" and args.policy == "arm":
        parser.error("arm policy not yet implemented")
    return args


def main():
    args = parse_args()

    world, stage = create_world(PHYSICS_DT)

    spot = Spot(
        position=np.array([0.0, 0.0, 0.7]),
        use_locomotion_policy=not args.floating,
        policy=args.policy,
        model=args.model,
    )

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
