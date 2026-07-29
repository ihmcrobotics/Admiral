"""
simple_sim.py - Spot with arm in Isaac Sim, bridged to ROS2
"""

import os

import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np
import math

from pxr import Usd, UsdPhysics

# Camera rig: gripper-mounted "hand" camera + the 5 real body-mounted fisheye
# cameras. position/orientation are relative to each camera's parent prim
# (set below, per-camera). orientation is (w,x,y,z).
#
# hand: position/orientation confirmed working live in Isaac Sim (rotation
# found empirically via "look through camera", RPY 90/-90/0 -> quaternion
# below) -- baked in here so a fresh run reproduces it instead of relying on
# re-doing the manual GUI rotation each time.
#
# Body cameras: real mounting offsets from spot_description's own
# spot.sensors.gazebo.xacro add_cameras macro (xyz/rpy converted to wxyz),
# parented to "/World/Spot/base" (confirmed as the correct root prim name --
# "body" was an earlier, incorrect guess).
#
# Rendering is Isaac's default pinhole (undistorted) projection -- these
# cameras are NOT configured for simulated fisheye distortion, so CameraInfo
# below correctly reports zero distortion to match what's actually rendered,
# not the real hardware's actual fisheye lens coefficients.
CAMERAS = {
    "hand": {
        # Parented to arm0_link_wr1 (wrist), not arm0_link_fngr (finger) --
        # the finger link rotates with arm0_f1x (gripper open/close), which
        # made the camera move every time the gripper actuated. wr1 is fixed
        # relative to the rest of the arm regardless of gripper state.
        #
        # Offset below = wr1->fngr transform (live-queried in Isaac Sim at
        # the gripper's starting angle: translation (0.11745, 0, 0.01482),
        # ~identity rotation) composed with the camera's original
        # fngr-relative offset (0.0325, 0, 0), identity orientation) --
        # preserves the exact same visual position/pose the camera had when
        # it was still parented to the finger.
        "parent": "arm0_link_wr1",
        "prim_name": "Camera_EndEffector",
        "position": (0.1365, 0.0, 0.01482), # tuned manually in isaac
        # Identity here is CORRECT for rendering (confirmed: this is what
        # produced a visually correct image looking out from the wrist).
        # It does NOT mean the camera has zero rotation relative to
        # arm0_link_wr1 in any URDF/robotics sense though -- Isaac's Camera
        # class always renders along its own local -Z (USD/graphics
        # convention), so "identity" here just means "no extra rotation on
        # top of that inherent axis". Live-querying Camera_EndEffector's and
        # arm0_link_wr1's world orientation with identity passed here found
        # they differ by exactly (0.5, 0.5, -0.5, -0.5) (a 120 deg
        # axis-permutation rotation) -- this is expected and must be encoded
        # into spot_arm_macro.urdf's arm_camera_link_j rpy (not corrected
        # here), so TF's claimed camera orientation matches where the camera
        # actually renders. See that file for the corresponding fix.
        "orientation": (1.0, 0.0, 0.0, 0.0),
        "topic": "/spot/camera/hand",
        # Must match a TF frame craftsman's own robot_state_publisher
        # actually publishes -- prim_name is only an Isaac-side USD prim
        # name, not a real ROS frame. arm_camera_optical_frame comes from
        # spot_arm_macro.urdf (the fixed joint off arm_link_fngr).
        "frame_id": "arm_camera_optical_frame",
        "focal_length_mm": 2.8, # tuned to not feel zoomed in. note in the "close" position, a corner of the gripper is visible. NOTICING THAT FOCAL LENGTH COMES UP AS 280
    },
    # Body cameras: default focal_length=50mm at the Camera class's default
    # ~20.955mm aperture is only ~24 deg horizontal FOV -- way too zoomed in.
    # focal_length_mm below is set for a ~102.35 deg horizontal FOV, matching
    # the real body camera spec in spot.sensors.gazebo.xacro (same aperture).
    "frontleft": {
        "parent": "base", "prim_name": "Camera_frontleft",
        # Position matches the real mounting spec (frontleft is +Y = physically
        # left) -- but orientation is swapped with frontright's original value.
        # frontleft/frontright's rpy differ only in yaw sign (pure mirror
        # pair), and empirically the two cameras' images came out swapped, the
        # same way the hand camera needed the opposite of what straightforward
        # RPY math predicted -- base's frame apparently has an effective
        # yaw-sign flip relative to the ROS/URDF convention the quaternion was
        # computed from.
        "position": (0.415, 0.037, -0.01), "orientation": (0.946833, -0.048157, 0.169321, 0.269293),
        "topic": "/spot/camera/frontleft",
        # spot.sensors.gazebo.xacro's add_cameras macro names this link
        # "camera_frontleft" directly -- no separate optical frame for body cams.
        "frame_id": "camera_frontleft",
        "focal_length_mm": 8.432,
    },
    "frontright": {
        "parent": "base", "prim_name": "Camera_frontright",
        # See frontleft's comment -- orientation swapped with frontleft's original.
        "position": (0.415, -0.037, -0.01), "orientation": (0.946833, 0.048157, 0.169321, -0.269293),
        "topic": "/spot/camera/frontright",
        "frame_id": "camera_frontright",
        "focal_length_mm": 8.432,
    },
    "left": {
        "parent": "base", "prim_name": "Camera_left",
        # Pointed outward (away from centerline) and tilted down 35 deg,
        # relative to Spot. yaw=-90deg (not the naively-expected +90deg) to
        # match the yaw-sign correction established by the frontleft/
        # frontright swap -- Isaac's base frame has an effective yaw-sign
        # flip vs. straightforward ROS RPY math.
        "position": (-0.125, 0.12, 0.035), "orientation": (0.67438, 0.212631, 0.212631, -0.67438),
        "topic": "/spot/camera/left",
        "frame_id": "camera_left",
        "focal_length_mm": 8.432,
    },
    "right": {
        "parent": "base", "prim_name": "Camera_right",
        # Mirror of left -- outward, tilted down 35 deg, yaw sign flipped.
        "position": (-0.125, -0.12, 0.035), "orientation": (0.67438, -0.212631, 0.212631, 0.67438),
        "topic": "/spot/camera/right",
        "frame_id": "camera_right",
        "focal_length_mm": 8.432,
    },
    "back": {
        "parent": "base", "prim_name": "Camera_back",
        "position": (-0.425, 0.0, 0.01), "orientation": (0.0, 0.149438, 0.0, -0.988771),
        "topic": "/spot/camera/back",
        "frame_id": "camera_back",
        "focal_length_mm": 8.432,
    },
}

from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.api import World
from isaacsim.core.utils.extensions import enable_extension
from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid
from isaacsim.sensors.camera import Camera # NOTE: deprecated in 6.0. will need to move to isaacsim.sensors.experimental.rtx. See: https://docs.isaacsim.omniverse.nvidia.com/latest/sensors/isaacsim_sensors_camera.html
from isaacsim.core.prims import SingleXFormPrim, SingleArticulation
from isaacsim.core.utils.types import ArticulationAction

# Enable ROS 2
enable_extension("isaacsim.ros2.bridge")

simulation_app.update() # tick once so the omnigraph can load

import omni.graph.core as og
import omni.timeline
import omni.replicator.core as rep

def setup_ros2_joint_control(robot_prim_path: str):
    """Programmatically builds the ROS 2 Action Graph for Joint States and Commands"""
    print("[INFO] Building ROS 2 OmniGraph...")

    keys = og.Controller.Keys

    create_nodes = [
        ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
        ("ReadSimTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
        ("PublishJointState", "isaacsim.ros2.bridge.ROS2PublishJointState"),
        ("SubscribeJointState", "isaacsim.ros2.bridge.ROS2SubscribeJointState"),
        ("ArticulationController", "isaacsim.core.nodes.IsaacArticulationController"),
        ("PublishClock", "isaacsim.ros2.bridge.ROS2PublishClock"),
        # cmd_vel subscription — read outputs each Python step, no rclpy.init() needed
        ("SubscribeTwist", "isaacsim.ros2.bridge.ROS2SubscribeTwist"),
    ]
    connect = [
        ("OnPlaybackTick.outputs:tick", "PublishJointState.inputs:execIn"),
        ("OnPlaybackTick.outputs:tick", "SubscribeJointState.inputs:execIn"),
        ("OnPlaybackTick.outputs:tick", "PublishClock.inputs:execIn"),
        ("OnPlaybackTick.outputs:tick", "SubscribeTwist.inputs:execIn"),
        ("SubscribeJointState.outputs:execOut", "ArticulationController.inputs:execIn"),

        # pipe simulation clock to the joint state publisher timestamp
        ("ReadSimTime.outputs:simulationTime", "PublishJointState.inputs:timeStamp"),
        ("SubscribeJointState.outputs:jointNames", "ArticulationController.inputs:jointNames"),
        ("SubscribeJointState.outputs:positionCommand", "ArticulationController.inputs:positionCommand"),
        ("SubscribeJointState.outputs:velocityCommand", "ArticulationController.inputs:velocityCommand"),
        ("SubscribeJointState.outputs:effortCommand", "ArticulationController.inputs:effortCommand"),
    ]
    set_values = [
        ("PublishJointState.inputs:targetPrim", [robot_prim_path]),
        # /spot/joint_states avoids a feedback loop with the subscriber below,
        # and gives the craftsman bridge a dedicated topic to remap from.
        ("PublishJointState.inputs:topicName", "/spot/joint_states"),
        ("ArticulationController.inputs:targetPrim", [robot_prim_path]),
        # /spot/joint_commands is where the craftsman bridge sends remapped arm goals.
        ("SubscribeJointState.inputs:topicName", "/spot/joint_commands"),
        ("SubscribeTwist.inputs:topicName", "/cmd_vel"),
    ]

    # One CreateRenderProduct + ROS2CameraHelper(rgb) per camera for the image.
    # camera_info is NOT a valid ROS2CameraHelper type (confirmed against the
    # actual dropdown in Isaac Sim: rgb/depth/depth_pcd/instance_segmentation/
    # semantic_segmentation/bbox_2d_tight/bbox_2d_loose/bbox_3d only) -- it's
    # published separately via a Replicator writer, see publish_camera_info().
    for cam_name, cam_cfg in CAMERAS.items():
        suffix = cam_name.capitalize()
        render_node = f"CreateRenderProduct_{suffix}"
        image_node = f"ROS2CameraHelper_{suffix}"
        depth_node = f"ROS2DepthHelper_{suffix}" if "hand" in cam_name else None
        camera_prim = f"/World/Spot/{cam_cfg['parent']}/{cam_cfg['prim_name']}"

        create_nodes.append((render_node, "isaacsim.core.nodes.IsaacCreateRenderProduct"))
        create_nodes.append((image_node, "isaacsim.ros2.bridge.ROS2CameraHelper"))

        connect.append(("OnPlaybackTick.outputs:tick", f"{render_node}.inputs:execIn"))
        connect.append((f"{render_node}.outputs:execOut", f"{image_node}.inputs:execIn"))
        connect.append((f"{render_node}.outputs:renderProductPath", f"{image_node}.inputs:renderProductPath"))

        set_values.append((f"{render_node}.inputs:cameraPrim", camera_prim))
        set_values.append((f"{image_node}.inputs:topicName", f"{cam_cfg['topic']}/image"))
        set_values.append((f"{image_node}.inputs:type", "rgb"))
        # Must match cam_cfg["frame_id"] used by publish_camera_info() below --
        # otherwise this defaults to Isaac's placeholder "sim_camera" frame,
        # which craftsman's robot_state_publisher never publishes a transform
        # for, and RViz's tf2 message filter queues (then drops) every message
        # waiting for a transform that will never arrive.
        set_values.append((f"{image_node}.inputs:frameId", cam_cfg["frame_id"]))
        # Isaac's OmniGraph nodes stamp with simulation time by default, but
        # TF comes from craftsman_isaac_bridge's spot_bridge_node, which
        # deliberately re-stamps joint_states with wall-clock time (workaround
        # for Isaac's sim clock getting stuck at 0). Without this, image/PC2
        # messages carry a small sim-time stamp that looks "ancient" next to
        # the wall-clock-stamped TF buffer, and tf2's message filter drops them.
        set_values.append((f"{image_node}.inputs:useSystemTime", True))

        # Depth image for the hand camera -- NOT a raw point cloud (Isaac's
        # own depth_pcd/depth_pcl output is unorganized, height=1, which
        # admiral_operations::ObjectRegistration rejects: it needs an
        # organized cloud). Instead publish depth here and combine it with
        # the rgb image + camera_info above via depth_image_proc's
        # PointCloudXyzrgbNode (Jazzy-side launch file), which produces a
        # proper organized XYZRGB cloud on /spot/camera/hand/points --
        # mirroring the real Orbbec driver's depth_registration+colored_cloud
        # pipeline documented in admiral_application_tools/README.md.
        if depth_node:
            create_nodes.append((depth_node, "isaacsim.ros2.bridge.ROS2CameraHelper"))
            connect.append((f"{render_node}.outputs:execOut", f"{depth_node}.inputs:execIn"))
            connect.append((f"{render_node}.outputs:renderProductPath", f"{depth_node}.inputs:renderProductPath"))
            set_values.append((f"{depth_node}.inputs:topicName", f"{cam_cfg['topic']}/depth"))
            set_values.append((f"{depth_node}.inputs:type", "depth"))
            set_values.append((f"{depth_node}.inputs:frameId", cam_cfg["frame_id"]))
            set_values.append((f"{depth_node}.inputs:useSystemTime", True))

    try:
        og.Controller.edit(
            {"graph_path": "/ROS2_ActionGraph", "evaluator_name": "execution"},
            {
                keys.CREATE_NODES: create_nodes,
                keys.CONNECT: connect,
                keys.SET_VALUES: set_values,
            },
        )
    except Exception as e:
        print(f"[ERROR] Failed to build ROS 2 Action Graph: {e}")


def publish_camera_info(render_product_path: str, topic_name: str, frame_id: str):
    """Publish CameraInfo via a Replicator writer attached to `render_product_path`.

    ROS2CameraHelper has no "camera_info" type -- confirmed against the actual
    dropdown in Isaac Sim (rgb/depth/depth_pcd/instance_segmentation/
    semantic_segmentation/bbox_2d_tight/bbox_2d_loose/bbox_3d only). This is
    the documented separate mechanism for it.

    Takes a render_product_path directly (read from each camera's own
    CreateRenderProduct OmniGraph node -- see main()) rather than creating a
    second, redundant render product via the Camera class's own
    _render_product_path: both would describe the same camera prim, so
    rendering twice per camera bought nothing.

    topic_name should be the "_raw" topic craftsman_isaac_bridge's generic
    camera_info_restamper node consumes -- this writer's "inputs:timeStamp"
    does not actually control the published header.stamp (confirmed: driving
    it with wall-clock time every frame had no effect, header still showed
    small sim-elapsed-seconds values), so the restamper node fixes it
    downstream instead of fighting this writer's internals.
    """
    from isaacsim.ros2.bridge import read_camera_info

    writer = rep.writers.get("ROS2PublishCameraInfo")
    camera_info, _ = read_camera_info(render_product_path=render_product_path)
    writer.initialize(
        frameId=frame_id,
        nodeNamespace="",
        queueSize=1,
        topicName=topic_name,
        width=camera_info.width,
        height=camera_info.height,
        projectionType=camera_info.distortion_model,
        k=camera_info.k.reshape([1, 9]),
        r=camera_info.r.reshape([1, 9]),
        p=camera_info.p.reshape([1, 12]),
        physicalDistortionModel=camera_info.distortion_model,
        physicalDistortionCoefficients=camera_info.d,
    )
    writer.attach([render_product_path])


def read_cmd_vel():
    """Read the latest /cmd_vel from the SubscribeTwist OmniGraph node.

    Returns (linear_x, linear_y, angular_z).  The node is driven by
    OnPlaybackTick so no separate rclpy spin is needed — Isaac Sim's bridge
    handles all ROS2 I/O internally.
    """
    try:
        lin = og.Controller.attribute("/ROS2_ActionGraph/SubscribeTwist.outputs:linearVelocity").get()
        ang = og.Controller.attribute("/ROS2_ActionGraph/SubscribeTwist.outputs:angularVelocity").get()
        return float(lin[0]), float(lin[1]), float(ang[2])
    except Exception:
        return 0.0, 0.0, 0.0


# ---- Rigid transform helpers for the kinematic grasp-follow trick below ----
# (w,x,y,z) quaternions throughout, matching every other orientation in this
# file. Needed because a real friction-based grasp isn't reliable with Spot's
# simple rigid two-finger gripper -- see the wrench-grasping conversation.

def _quat_conj(q):
    w, x, y, z = q
    return np.array([w, -x, -y, -z])


def _quat_mul(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def _quat_rotate_vec(q, v):
    qv = np.array([0.0, v[0], v[1], v[2]])
    return _quat_mul(_quat_mul(q, qv), _quat_conj(q))[1:]


def world_to_relative(parent_pos, parent_ori, child_pos, child_ori):
    """Pose of child expressed in parent's local frame."""
    parent_ori_inv = _quat_conj(parent_ori)  # unit quaternion -> conjugate is the inverse
    rel_pos = _quat_rotate_vec(parent_ori_inv, child_pos - parent_pos)
    rel_ori = _quat_mul(parent_ori_inv, child_ori)
    return rel_pos, rel_ori


def relative_to_world(parent_pos, parent_ori, rel_pos, rel_ori):
    """Child's world pose given parent's current world pose + a stored relative pose."""
    child_pos = parent_pos + _quat_rotate_vec(parent_ori, rel_pos)
    child_ori = _quat_mul(parent_ori, rel_ori)
    return child_pos, child_ori


def main():
    # 1. Create the World
    world = World()

    # 2. Add the Grid and Floor
    # This automaticalgenerate a collision floor and a basic grid pattern.
    world.scene.add_default_ground_plane()

    stage = world.scene.stage

    CLOUD_ROOT = "http://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1"
    SPOT_URL = f"{CLOUD_ROOT}/Isaac/Robots/BostonDynamics/spot/spot_with_arm.usd"
    add_reference_to_stage(usd_path=SPOT_URL, prim_path="/World/Spot")

    #yaw_angle = math.radians(90)
    yaw_angle = math.radians(0)
    w_val = math.cos(yaw_angle/2)
    z_val = math.sin(yaw_angle/2)
    spot_orientation = np.array([w_val, 0.0, 0.0, z_val])

    # Spawn directly at the final "in front of the table" position rather
    # than spawning elsewhere and teleporting the base later -- the table is
    # spawned after the arm-ramp settles (see below), so there's no need to
    # move the robot itself at all. -1.0 is a starting guess for standoff
    # distance from the table (at x=0.0 below); adjust once visible.
    spot_prim = SingleXFormPrim(prim_path="/World/Spot", position=np.array([-0.75, 0.0, 0.7]), orientation=spot_orientation)

    # All 6 cameras (hand + 5 body), built from the CAMERAS dict above.
    for cam_name, cam_cfg in CAMERAS.items():
        cam = Camera(
            prim_path=f"/World/Spot/{cam_cfg['parent']}/{cam_cfg['prim_name']}",
            # translation (not position!) is local-to-parent -- position is
            # world-frame and was placing these several xform levels away
            # from where the CAMERAS dict values actually intended.
            translation=np.array(cam_cfg["position"]),
            orientation=np.array(cam_cfg["orientation"]),
            resolution=(640, 480),
        )
        # USD's default near clip (~1m) culls anything closer than that --
        # fine for the room-scale body cameras, but the hand camera sits
        # centimeters from whatever it's looking at.
        cam.set_clipping_range(0.01, 10000.0)
        # Default focal_length (50mm) is way too zoomed in (~24 deg FOV) --
        # only cameras with a documented real FOV get corrected here (see
        # CAMERAS dict); this must happen before publish_camera_info() reads
        # intrinsics off the render product, or CameraInfo would report the
        # old (wrong) K/P matrices.
        if "focal_length_mm" in cam_cfg:
            cam.set_focal_length(cam_cfg["focal_length_mm"])

    # build omni graph while still paused
    setup_ros2_joint_control("/World/Spot")

    # force update the engine
    simulation_app.update()

    # reset the world to initialize physics
    # starts the clock for ros2 publishing
    world.reset()

    # Start the arm in the "chicken" pose instead of all zeros -- values
    # match spot.srdf's own "chicken" group_state (craftsman's arm_sh0 etc.),
    # translated to Isaac's BD asset joint names (arm0_sh0 etc., see
    # ISAAC_TO_CRAFTSMAN in craftsman_isaac_bridge/spot_bridge_node.py).
    # Articulation handles are only valid after world.reset() initializes
    # physics, so this can't happen any earlier.
    ARM_CHICKEN_POSE = {
        "arm0_sh0": 0.0,
        "arm0_sh1": -2.9,
        "arm0_el0": 2.0,
        "arm0_el1": 0.0,
        "arm0_wr0": 1.57,
        "arm0_wr1": 0.0,
    }
    spot_articulation = SingleArticulation(prim_path="/World/Spot")
    spot_articulation.initialize()
    dof_names = list(spot_articulation.dof_names)
    start_positions = spot_articulation.get_joint_positions()
    target_positions = start_positions.copy()
    for joint_name, value in ARM_CHICKEN_POSE.items():
        if joint_name in dof_names:
            target_positions[dof_names.index(joint_name)] = value
        else:
            print(f"[WARN] '{joint_name}' not found in articulation DOFs: {dof_names}")

    # "chicken" swings the shoulder ~166 deg (-2.9 rad) -- a huge, sudden mass
    # redistribution for a floating-base quadruped with no active balance
    # controller (the legs just run whatever default PhysX drive gains the
    # asset shipped with). Teleporting straight to the target in one physics
    # step shocks the ground contact solver with a discontinuous CoM jump,
    # which is what was flipping the robot over even with position/target/
    # velocity all matching. Ramping it in over ~1.5s instead lets the solver
    # track the CoM shift incrementally rather than absorb it as a single hit.
    RAMP_STEPS = 90
    for step in range(1, RAMP_STEPS + 1):
        alpha = step / RAMP_STEPS
        interp_positions = start_positions + (target_positions - start_positions) * alpha
        spot_articulation.apply_action(ArticulationAction(joint_positions=interp_positions))
        world.step(render=True)
    spot_articulation.set_joint_velocities(np.zeros_like(target_positions))

    # Not calling cam.initialize() -- that would spin up a second, redundant
    # render product per camera (see publish_camera_info's docstring). The
    # prim itself already exists from the Camera(...) construction above,
    # which is all CreateRenderProduct needs. Reuse that same OmniGraph
    # node's render product for CameraInfo too, once the graph has ticked at
    # least once (the simulation_app.update() above) so its output is populated.
    # Published on "_raw" -- craftsman_isaac_bridge's camera_info_restamper
    # node republishes on the real topic name with a corrected wall-clock
    # header (see publish_camera_info's docstring).
    #
    # This MUST run before the table/wrench spawn block below -- that block's
    # stage.DefinePrim()/AddReference() calls apparently invalidate OmniGraph's
    # node lookup cache, and querying CreateRenderProduct_* here afterward
    # fails with "was not an OmniGraph node" (confirmed empirically after
    # moving table/wrench spawning to after the arm ramp).
    for cam_name, cam_cfg in CAMERAS.items():
        render_product_path = og.Controller.attribute(
            f"/ROS2_ActionGraph/CreateRenderProduct_{cam_name.capitalize()}.outputs:renderProductPath"
        ).get()
        publish_camera_info(
            render_product_path,
            f"{cam_cfg['topic']}/camera_info_raw",
            frame_id=cam_cfg["frame_id"],
        )

    # Spawn the table/wrench only after the arm ramp settles -- these are
    # static scene dressing with no dependency on robot init order, and
    # keeping them out of the scene during the ramp avoids the (unlikely but
    # unnecessary) risk of the arm sweeping through them mid-transition.
    # WRENCH_PATH = "/workspace/isaaclab/docs/wrench_w_phys.usd"
    WRENCH_PATH = "/workspace/isaaclab/docs/craftsman_wrench.usd" # created from AT mesh
    TABLE_PATH = "/workspace/isaaclab/docs/table_w_phys.usd"

    table_usd_prim = stage.DefinePrim("/World/Table", "Xform")
    table_usd_prim.GetReferences().AddReference(TABLE_PATH, "/TableRoot")

    TABLE_SCALE = 0.65
    table_prim = SingleXFormPrim(
        prim_path="/World/Table",
        position=np.array([0.0, 0.0, 0.51]),
        scale=np.full(3, TABLE_SCALE)
    )

    # ADD WRENCH TO SIM ENVIRONEMNT
    wrench_usd_prim = stage.DefinePrim("/World/Wrench", "Xform")
    wrench_usd_prim.GetReferences().AddReference(WRENCH_PATH, "/WrenchRoot")

    # 1. Force the C++ engine to unpack the referenced children right now
    simulation_app.update()

    # Turn wrench on its side (90 deg roll, confirmed working) plus an
    # additional 90 deg yaw so the long axis points perpendicular to the
    # robot instead of straight at it (open jaws were facing the robot
    # before this). Sign here is a guess for "socket right, jaws left" --
    # flip yaw's sign (negate both y_val and z_val below) if it comes out
    # backwards.
    roll = math.radians(90)
    yaw = math.radians(180) # was 90
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    w_val, x_val, y_val, z_val = cr * cy, sr * cy, sr * sy, cr * sy
    wrench_orientation = np.array([w_val, x_val, -y_val, -z_val])

    # 4. Hook the Python API to the parent wrapper
    wrench_prim = SingleXFormPrim(
        prim_path="/World/Wrench",
        position=np.array([-0.05, -0.05, 0.9]),
        orientation=wrench_orientation,
    )

    # Gripper fingertip pose reference for the kinematic grasp-follow trick
    # below -- only used to read the fingertip's world pose each frame, not
    # to drive it (the articulation already owns that).
    fingertip_prim = SingleXFormPrim(prim_path="/World/Spot/arm0_link_fngr")

    # Toggled on/off around the grasp (see grasp-follow loop below).
    # Zeroing velocity each frame (tried first) stops the drift from
    # *accelerating*, but doesn't stop gravity from acting *within* that same
    # physics step before the next correction -- so it still fell a small,
    # roughly-constant amount every single frame ("moves toward the table a
    # little bit each frame, doesn't speed up"). Making the body kinematic
    # while grasped is the actual fix: it tells PhysX this rigid body is
    # externally driven, so no forces (gravity, contacts) act on it at all --
    # its pose only ever changes via our own set_world_pose() calls. Toggled
    # back to dynamic on release so it falls naturally once let go.
    #
    # Must target the actual simulated rigid body prim, not the top-level
    # Xform wrapper -- confirmed via the Property panel that RigidBodyAPI is
    # really applied (and respected by PhysX) on the nested mesh prim, not
    # /World/Wrench itself, which is why toggling it there had zero effect.
    wrench_mesh_prim = stage.GetPrimAtPath("/World/Wrench/wrench/wrench_mesh")
    if not wrench_mesh_prim.IsValid() or not wrench_mesh_prim.HasAPI(UsdPhysics.RigidBodyAPI):
        print(f"[WARN] /World/Wrench/wrench/wrench_mesh is not a valid RigidBodyAPI "
              f"prim (valid={wrench_mesh_prim.IsValid()}) -- kinematic grasp-follow "
              f"will not actually stop gravity from acting on the wrench. Check the "
              f"real path/name in the Stage outliner.")
    wrench_rigid_body = UsdPhysics.RigidBodyAPI(wrench_mesh_prim)
    wrench_kinematic_attr = wrench_rigid_body.CreateKinematicEnabledAttr(False, True)

    # Kinematic "attach on grasp" -- a real friction-based grasp isn't
    # reliable with Spot's simple rigid two-finger gripper (closing on the
    # wrench doesn't create any actual physical attachment; the wrench just
    # sat there when the arm lifted away). Instead: once arm0_f1x closes past
    # GRASP_CLOSE_THRESHOLD *and* the wrench is within GRASP_PROXIMITY_M of
    # the fingertip, snap the wrench to follow the fingertip's pose exactly
    # (position + orientation, so it rotates naturally with the wrist) every
    # frame until the gripper reopens past GRASP_RELEASE_THRESHOLD, at which
    # point physics takes back over from wherever it was released.
    GRASP_CLOSE_THRESHOLD = -0.2    # arm_f1x: "close"=-0.05, "mid_open"=-0.707, "open"=-1.50 (spot.srdf)
    GRASP_RELEASE_THRESHOLD = -0.5  # hysteresis so it doesn't flicker right at the boundary
    GRASP_PROXIMITY_M = 0.15
    # Require the release condition to hold for several consecutive frames
    # before actually releasing. Without this, a single transient dip below
    # GRASP_RELEASE_THRESHOLD (e.g. gripper joint noise from the arm-motion
    # bounce during a lift) drops the grasp for an instant, physics slips the
    # wrench a little under gravity, and it gets re-captured at the new,
    # slightly-slipped offset -- repeated over a motion, that looks exactly
    # like the wrench slowly sliding out, even though the kinematic follow
    # itself has zero drift while continuously engaged.
    GRASP_RELEASE_DEBOUNCE_FRAMES = 10
    f1x_idx = dof_names.index("arm0_f1x")
    grasped = False
    grasp_rel_pos = None
    grasp_rel_ori = None
    release_counter = 0

    # explicitly force omniverse timeline to start ticking forward
    omni.timeline.get_timeline_interface().play()
    #omni.timeline.get_timeline_interface().pause()

    print("[INFO] Clean simulation is ready! Connect via WebRTC.")

    # Physics timestep used to integrate cmd_vel into base position.
    dt = 1.0 / 60.0

    while simulation_app.is_running():
        # Kinematic base motion from /cmd_vel (read directly from OmniGraph node).
        lx, ly, az = read_cmd_vel()
        if abs(lx) > 1e-3 or abs(ly) > 1e-3 or abs(az) > 1e-3:
            pos, ori = spot_prim.get_world_pose()
            # Extract current yaw from quaternion (w, x, y, z).
            w, x, y, z = float(ori[0]), float(ori[1]), float(ori[2]), float(ori[3])
            yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

            # Integrate translational velocity in the robot's local frame.
            yaw += az * dt
            pos[0] += (lx * math.cos(yaw) - ly * math.sin(yaw)) * dt
            pos[1] += (lx * math.sin(yaw) + ly * math.cos(yaw)) * dt

            half = yaw / 2.0
            new_ori = np.array([math.cos(half), 0.0, 0.0, math.sin(half)])
            spot_prim.set_world_pose(position=pos, orientation=new_ori)

        # Kinematic grasp-follow (see setup above for why this isn't real
        # friction-based grasping).
        f1x_pos = float(spot_articulation.get_joint_positions()[f1x_idx])
        fingertip_pos, fingertip_ori = fingertip_prim.get_world_pose()

        if not grasped and f1x_pos > GRASP_CLOSE_THRESHOLD:
            wrench_pos, wrench_ori = wrench_prim.get_world_pose()
            dist = np.linalg.norm(wrench_pos - fingertip_pos)
            # TEMPORARY DIAGNOSTIC: confirm whether the proximity check is
            # actually passing when the gripper closes on the wrench, or
            # whether grasped is silently never engaging at all (in which
            # case the "sliding out, accelerating, falling" symptom is just
            # raw unassisted PhysX contact physics, not our kinematic follow
            # misbehaving).
            # print(f"[GRASP CHECK] f1x_pos={f1x_pos:.4f} dist={dist:.4f} "
            #       f"(threshold={GRASP_PROXIMITY_M})")
            if dist < GRASP_PROXIMITY_M:
                grasp_rel_pos, grasp_rel_ori = world_to_relative(
                    fingertip_pos, fingertip_ori, wrench_pos, wrench_ori
                )
                grasped = True
                release_counter = 0
                wrench_kinematic_attr.Set(True)
                print(f"[GRASP] engaged, rel_pos={grasp_rel_pos}")
        elif grasped:
            if f1x_pos < GRASP_RELEASE_THRESHOLD:
                release_counter += 1
                if release_counter >= GRASP_RELEASE_DEBOUNCE_FRAMES:
                    grasped = False
                    release_counter = 0
                    wrench_kinematic_attr.Set(False)
                    print("[GRASP] released")
            else:
                release_counter = 0

        if grasped:
            new_wrench_pos, new_wrench_ori = relative_to_world(
                fingertip_pos, fingertip_ori, grasp_rel_pos, grasp_rel_ori
            )
            wrench_prim.set_world_pose(position=new_wrench_pos, orientation=new_wrench_ori)

        try:
            world.step(render=True)
        except RuntimeError:
            pass


if __name__ == "__main__":
    main()
    simulation_app.close()
