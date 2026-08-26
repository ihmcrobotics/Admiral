"""
spot_wrench_world.py

Spot robot with or with the arm in Isaac Sim, bridged to ROS2. The world has a table with a wrench on it.
"""

from core.boot import simulation_app  # must be imported first -- see core/boot.py

import argparse
import math

import numpy as np
from pxr import UsdPhysics
import omni.timeline

from isaacsim.core.prims import SingleRigidPrim, SingleXFormPrim

from core.spot import PHYSICS_DT, Spot
from core.world import create_world
from plugins.grasp import GraspController

TABLE_PATH = "/workspace/isaaclab/admiral_assets/objects/table_prim.usd"
TABLE_SCALE = 0.65
WRENCH_PATH = "/workspace/isaaclab/admiral_assets/objects/wrench.usd"

# measured from the bbox of table_prim.usd's /TableRoot (z: 0 -> 1.0252), so the
# table surface tracks TABLE_SCALE instead of being a hardcoded guess.
TABLE_HEIGHT_UNSCALED = 1.0252
TABLE_TOP_Z = TABLE_HEIGHT_UNSCALED * TABLE_SCALE

# lying on its side the wrench's vertical half-extent is its local y half-extent
# (~0.0104 from the wrench.usd bbox); the extra 5mm keeps it from spawning
# interpenetrating the table, which PhysX resolves by launching it.
WRENCH_HALF_THICKNESS = 0.0104
WRENCH_SPAWN_POS = np.array([-0.05, -0.05, TABLE_TOP_Z + WRENCH_HALF_THICKNESS + 0.005])

# below this the wrench is off the table (table top 0.666, floor 0) -- respawn it
WRENCH_FALL_Z = 0.4
WRENCH_RESPAWN_COOLDOWN_FRAMES = 60


def parse_args():
    parser = argparse.ArgumentParser(description="Spot with a table and wrench in the world.")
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

    # set up the world using physics_dt (sim.dt: 0.002) from the spot_ship_deck/spot_env training configs
    world, stage = create_world(PHYSICS_DT)

    spot = Spot(position=np.array([-1.2, 0.0, 0.7]),
                use_locomotion_policy=not args.floating,
                policy=args.policy,
                model=args.model
           )

    world.reset()
    spot.initialize(world)

    """ WORLD OBJECTS

    a table + a basic wrench (built from the AT mesh). wrench is oriented on its side for better grasping
    """
    table_usd_prim = stage.DefinePrim("/World/Table", "Xform")
    table_usd_prim.GetReferences().AddReference(TABLE_PATH, "/TableRoot")

    table_prim = SingleXFormPrim(
        prim_path="/World/Table",
        scale=np.full(3, TABLE_SCALE)
    )

    # the asset ships /TableRoot/table as a *dynamic* rigid body, so Spot bumping it
    # (or the wrench landing on it) shoves the table around. Pin it -- still collides,
    # just immovable.
    table_body_prim = stage.GetPrimAtPath("/World/Table/table")
    if table_body_prim.IsValid() and table_body_prim.HasAPI(UsdPhysics.RigidBodyAPI):
        UsdPhysics.RigidBodyAPI(table_body_prim).CreateKinematicEnabledAttr(True, True)
    else:
        print("[WARN] /World/Table/table has no RigidBodyAPI -- table left as-is.")

    wrench_usd_prim = stage.DefinePrim("/World/Wrench", "Xform")
    wrench_usd_prim.GetReferences().AddReference(WRENCH_PATH, "/WrenchRoot")

    # turn wrench on its side and perpendicular to the robot
    roll = math.radians(90)
    yaw = math.radians(180)
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    w_val, x_val, y_val, z_val = cr * cy, sr * cy, sr * sy, cr * sy
    wrench_orientation = np.array([w_val, x_val, -y_val, -z_val])

    wrench_prim = SingleXFormPrim(
        prim_path="/World/Wrench",
        position=WRENCH_SPAWN_POS,
        orientation=wrench_orientation,
    )

    # get the wrench prim so the grasp plugin can have something to attach to
    # without the wrench fighting back
    wrench_mesh_prim = stage.GetPrimAtPath("/World/Wrench/wrench/wrench_mesh")
    if not wrench_mesh_prim.IsValid() or not wrench_mesh_prim.HasAPI(UsdPhysics.RigidBodyAPI):
        print(f"[WARN] /World/Wrench/wrench/wrench_mesh is not a valid RigidBodyAPI "
            f"prim (valid={wrench_mesh_prim.IsValid()}) -- kinematic grasp-follow "
            f"will not actually stop gravity from acting on the wrench. Check the "
            f"real path/name in the Stage outliner.")
    wrench_rigid_body = UsdPhysics.RigidBodyAPI(wrench_mesh_prim)
    wrench_kinematic_attr = wrench_rigid_body.CreateKinematicEnabledAttr(False, True)

    # PhysX reads and writes the simulated pose on the prim that carries RigidBodyAPI
    # (wrench_mesh), not the /World/Wrench parent -- the parent keeps its authored pose
    # no matter where the wrench actually ends up. So do pose reads/writes and velocity
    # zeroing through the body itself.
    wrench_body = SingleRigidPrim(prim_path="/World/Wrench/wrench/wrench_mesh")

    grasp = None
    if spot.has_arm:
        """ SET UP GRASPING PLUGIN

        Spot's gripper was having trouble gripping, or maintaining a grip if it could so instead
        this plugin will attach the object (wrench) to arm0_f1x once it closes past GRASP_CLOSE_THRESHOLD
        and the wrench is within GRASP_PROXIMITY_M of the fingertip.

        The object (wrench) will follow the fingertip's pose every frame until the gripper reopens past
        GRASP_RELEASE_THRESHOLD. Gravity takes back over from wherever it was released.
        """
        fingertip_prim = SingleXFormPrim(prim_path=f"{spot.prim_path}/arm0_link_fngr")
        f1x_idx = spot.dof_names.index("arm0_f1x")

        grasp = GraspController(
            fingertip_prim=fingertip_prim,
            get_gripper_position=lambda: float(spot.articulation.get_joint_positions()[f1x_idx]),
            obj_prim=wrench_prim,
            obj_kinematic_attr=wrench_kinematic_attr,
        )

    def respawn_wrench():
        """Put the wrench back on the table, at rest.

        Goes kinematic for the teleport so PhysX doesn't fight the pose write, then
        back to dynamic with velocities cleared -- otherwise it keeps whatever
        velocity it had when it rolled off and immediately leaves again.
        """
        if grasp:
            grasp.reset()

        wrench_kinematic_attr.Set(True)
        wrench_body.set_world_pose(position=WRENCH_SPAWN_POS, orientation=wrench_orientation)
        wrench_kinematic_attr.Set(False)

        try:
            wrench_body.set_linear_velocity(np.zeros(3))
            wrench_body.set_angular_velocity(np.zeros(3))
        except Exception as exc:  # physics view not ready yet on the first frames
            print(f"[WARN] could not zero wrench velocity: {exc}")

        print(f"[WRENCH] respawned at {WRENCH_SPAWN_POS}")

    # explicitly force omniverse timeline to start ticking forward
    print("[INFO] Spot simulation is ready. Starting clock..")
    omni.timeline.get_timeline_interface().play()

    respawn_cooldown = 0

    while simulation_app.is_running():

        if not spot.use_locomotion_policy:
            spot.step_floating(PHYSICS_DT)

        if grasp:
            grasp.update()

        # catch the wrench rolling off the table. skipped while it's held, since the
        # arm legitimately carries it below the table top.
        if respawn_cooldown > 0:
            respawn_cooldown -= 1
        elif not (grasp and grasp.grasped):
            wrench_pos, _ = wrench_body.get_world_pose()
            if wrench_pos[2] < WRENCH_FALL_Z:
                respawn_wrench()
                respawn_cooldown = WRENCH_RESPAWN_COOLDOWN_FRAMES

        try:
            world.step(render=True)
        except RuntimeError:
            pass


if __name__ == "__main__":
    main()
    simulation_app.close()
