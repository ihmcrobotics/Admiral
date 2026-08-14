"""Generic Isaac Sim world setup -- no Spot-specific knowledge."""

from isaacsim.core.api import World


def create_world(physics_dt, rendering_dt=1.0 / 60.0):
    world = World(physics_dt=physics_dt, rendering_dt=rendering_dt)
    world.scene.add_default_ground_plane()
    return world, world.scene.stage
