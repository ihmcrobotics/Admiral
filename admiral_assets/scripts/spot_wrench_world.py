"""
spot_wrench_world.py

Spot robot with or with the arm in Isaac Sim, bridged to ROS2. The world has a table with a wrench on it.
"""

import os

""" CREATE SIM-

Order actually matters here. Create the sim app before other imports.
"""
from isaacsim import SimulationApp

config = {
    "headless": False,
    "width": 1280,
    "height": 720
}

simulation_app = SimulationApp(config)

""" now other imports """
import numpy as np
import math
from pxr import Usd, UsdPhysics

# arm "hand" camera + the 5 real body fisheye cameras. pose is relative to each camera's parent prim
#
# rendering uses Isaac's default pinhole (undistorted) projection. these cameras are NOT simulated
# fisheye distortion, so CameraInfo reports zero distortion to match what's actually rendered,
# not the real hardware's actual fisheye lens coefficients.
CAMERAS = {
    "hand": {
        # parent is arm0_link_wr1 (wrist), not arm0_link_fngr (finger) so the camera doesn't move with grasp/release
        "parent": "arm0_link_wr1",
        "prim_name": "Camera_EndEffector",
        "position": (0.1365, 0.0, 0.01482), # tuned manually in isaac
        "orientation": (1.0, 0.0, 0.0, 0.0),
        "topic": "/spot/camera/hand",
        "frame_id": "arm_camera_optical_frame",
        "focal_length_mm": 2.8,
    },
    # tried to replicate the info found in the sensor xacro used for gazebo. some tuning still TODO
    "frontleft": {
        "parent": "base", "prim_name": "Camera_frontleft",
        "position": (0.415, 0.037, -0.01),
        "orientation": (0.946833, -0.048157, 0.169321, 0.269293),
        "topic": "/spot/camera/frontleft",
        "frame_id": "camera_frontleft",
        "focal_length_mm": 8.432,
    },
    "frontright": {
        "parent": "base", "prim_name": "Camera_frontright",
        "position": (0.415, -0.037, -0.01),
        "orientation": (0.946833, 0.048157, 0.169321, -0.269293),
        "topic": "/spot/camera/frontright",
        "frame_id": "camera_frontright",
        "focal_length_mm": 8.432,
    },
    "left": {
        "parent": "base", "prim_name": "Camera_left",
        "position": (-0.125, 0.12, 0.035),
        "orientation": (0.67438, 0.212631, 0.212631, -0.67438),
        "topic": "/spot/camera/left",
        "frame_id": "camera_left",
        "focal_length_mm": 8.432,
    },
    "right": {
        "parent": "base", "prim_name": "Camera_right",
        "position": (-0.125, -0.12, 0.035),
        "orientation": (0.67438, -0.212631, 0.212631, 0.67438),
        "topic": "/spot/camera/right",
        "frame_id": "camera_right",
        "focal_length_mm": 8.432,
    },
    "back": {
        "parent": "base", "prim_name": "Camera_back",
        "position": (-0.425, 0.0, 0.01),
        "orientation": (0.0, 0.149438, 0.0, -0.988771),
        "topic": "/spot/camera/back",
        "frame_id": "camera_back",
        "focal_length_mm": 8.432,
    },
}

from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.api import World
from isaacsim.core.utils.extensions import enable_extension
from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid
from isaacsim.sensors.camera import Camera  # NOTE: deprecated in 6.0. will need to move to isaacsim.sensors.experimental.rtx.
                                            # See: https://docs.isaacsim.omniverse.nvidia.com/latest/sensors/isaacsim_sensors_camera.html
from isaacsim.core.prims import SingleXFormPrim, SingleArticulation
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.robot.policy.examples.robots import SpotFlatTerrainPolicy
from isaacsim.robot.policy.examples.controllers import PolicyController
from isaacsim.storage.native import get_assets_root_path

# Enable ROS 2
enable_extension("isaacsim.ros2.bridge")

simulation_app.update() # tick once so the omnigraph can load

import omni.graph.core as og
import omni.timeline
import omni.replicator.core as rep

def init_ros2(robot_prim_path: str):
    """ set up ros2 for robot state, commands and sensors """
    print("[INFO] Initializing ros2 extension...")

    create_nodes = [
        ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
        ("ReadSimTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
        ("PublishJointState", "isaacsim.ros2.bridge.ROS2PublishJointState"),
        ("SubscribeJointState", "isaacsim.ros2.bridge.ROS2SubscribeJointState"),
        ("ArticulationController", "isaacsim.core.nodes.IsaacArticulationController"),
        ("PublishClock", "isaacsim.ros2.bridge.ROS2PublishClock"),
        ("SubscribeTwist", "isaacsim.ros2.bridge.ROS2SubscribeTwist"),
        ("PublishBaseTF", "isaacsim.ros2.bridge.ROS2PublishRawTransformTree"),
    ]
    connect = [
        ("OnPlaybackTick.outputs:tick", "PublishJointState.inputs:execIn"),
        ("OnPlaybackTick.outputs:tick", "SubscribeJointState.inputs:execIn"),
        ("OnPlaybackTick.outputs:tick", "PublishClock.inputs:execIn"),
        ("OnPlaybackTick.outputs:tick", "SubscribeTwist.inputs:execIn"),
        ("OnPlaybackTick.outputs:tick", "PublishBaseTF.inputs:execIn"),
        ("SubscribeJointState.outputs:execOut", "ArticulationController.inputs:execIn"),
        ("ReadSimTime.outputs:simulationTime", "PublishJointState.inputs:timeStamp"),
        ("ReadSimTime.outputs:simulationTime", "PublishBaseTF.inputs:timeStamp"),
        ("SubscribeJointState.outputs:jointNames", "ArticulationController.inputs:jointNames"),
        ("SubscribeJointState.outputs:positionCommand", "ArticulationController.inputs:positionCommand"),
        ("SubscribeJointState.outputs:velocityCommand", "ArticulationController.inputs:velocityCommand"),
        ("SubscribeJointState.outputs:effortCommand", "ArticulationController.inputs:effortCommand"),
    ]
    set_values = [
        ("PublishJointState.inputs:targetPrim", [robot_prim_path]),
        ("PublishJointState.inputs:topicName", "/spot/joint_states"),
        ("ArticulationController.inputs:targetPrim", [robot_prim_path]),
        ("SubscribeJointState.inputs:topicName", "/spot/joint_commands"),
        ("SubscribeTwist.inputs:topicName", "/cmd_vel"),
        ("PublishBaseTF.inputs:parentFrameId", "world"),
        ("PublishBaseTF.inputs:childFrameId", "body"),
        ("PublishBaseTF.inputs:topicName", "/spot/tf"),
    ]

    # set up cameras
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
        set_values.append((f"{image_node}.inputs:frameId", cam_cfg["frame_id"]))
        set_values.append((f"{image_node}.inputs:useSystemTime", True))

        # Depth image for the hand camera
        if depth_node:
            create_nodes.append((depth_node, "isaacsim.ros2.bridge.ROS2CameraHelper"))
            connect.append((f"{render_node}.outputs:execOut", f"{depth_node}.inputs:execIn"))
            connect.append((f"{render_node}.outputs:renderProductPath", f"{depth_node}.inputs:renderProductPath"))
            set_values.append((f"{depth_node}.inputs:topicName", f"{cam_cfg['topic']}/depth"))
            set_values.append((f"{depth_node}.inputs:type", "depth"))
            set_values.append((f"{depth_node}.inputs:frameId", cam_cfg["frame_id"]))
            set_values.append((f"{depth_node}.inputs:useSystemTime", True))

    try:
        keys = og.Controller.Keys
        og.Controller.edit(
            {"graph_path": "/ROS2_ActionGraph", "evaluator_name": "execution"},
            {
                keys.CREATE_NODES: create_nodes,
                keys.CONNECT: connect,
                keys.SET_VALUES: set_values,
            },
        )
    except Exception as e:
        print(f"[ERROR] Failed to build ros2 extension: {e}")


def publish_camera_info(render_product_path: str, topic_name: str, frame_id: str):
    """Publish ros2 CameraInfo

    Create a replicator writer from a camera's render_product_path and read that camera info
    to populate a ros2 CameraInfo message. This stamp is handled by the craftsman_isaac_bridge.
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


# TODO move to some helper util module
# Rigid transform helpers for the kinematic grasp-follow trick below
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


LEG_JOINT_NAMES = [
    "fl_hx", "fr_hx", "hl_hx", "hr_hx",
    "fl_hy", "fr_hy", "hl_hy", "hr_hy",
    "fl_kn", "fr_kn", "hl_kn", "hr_kn",
]


# dict of joint names and init pos. keys should be in joint order according to policy
# USE FOR IHMC AND DEFAULT SPOT
DEFAULT_JOINTS = {
        "arm0_sh1": -3.13,
        "arm0_el0": 3.13,
        "arm0_sh0": 0.0,
        "arm0_el1": 0.0,
        "fl_hx": 0.1,
        "fr_hx": -0.1,
        "hl_hx": 0.1,
        "hr_hx": -0.1,
        "arm0_wr0": 0.0,
        "fl_hy": 0.9,
        "fr_hy": 0.9,
        "hl_hy": 1.1,
        "hr_hy": 1.1,
        "arm0_wr1": 0.0,
        "fl_kn": -1.5,
        "fr_kn": -1.5,
        "hl_kn": -1.5,
        "hr_kn": -1.5,
        "arm0_f1x": 0.0
    }

# TODO
# if SPOT_URL is the github model then use this dict instead:
# DEFAULT_JOINTS = {
#     "arm0_sh1": -3.13,
#     "arm0_sh0": 0.0,
#     "arm0_el0": 3.13,
#     "fl_hx": 0.1,
#     "fr_hx": -0.1,
#     "hl_hx": 0.1,
#     "hr_hx": -0.1,
#     "arm0_el1": 0.0,
#     "fl_hy": 0.9,
#     "fr_hy": 0.9,
#     "hl_hy": 1.1,
#     "hr_hy": 1.1,
#     "arm0_wr0": 0.0,
#     "fl_kn": -1.5,
#     "fr_kn": -1.5,
#     "hl_kn": -1.5,
#     "hr_kn": -1.5,
#     "arm0_wr1": 0.0,
#     "arm0_f1x": 0.0
# }


class SpotArmPolicy(SpotFlatTerrainPolicy):
    """Build a robot policy upon SpotFlatTerrainPolicy.

    SpotFlatTerrainPolicy expects 12 and only 12 joints. That breaks immediately on spot with arm.
    This class overrides SpotFlatTerrainPolicy to use 19 joints or observations of whatever size
    needed.

    NOT calling super(SpotFlatTerrainPolicy).__init__() but instead call
    PolicyController.__init__ (the grandparent) directly. Provide the USD, pose, etc. but otherwise
    load whichever policy given.
    """

    def __init__(
        self,
        prim_path,
        root_path=None,
        name="spot",
        usd_path=None,
        position=None,
        orientation=None,
        joints=LEG_JOINT_NAMES,
        policy_file_path=None,
        policy_env_path=None,
    ):
        assets_root_path = get_assets_root_path()
        if usd_path is None:
            usd_path = assets_root_path + "/Isaac/Robots/BostonDynamics/spot/spot.usd"
        if policy_file_path is None:
            policy_file_path = assets_root_path + "/Isaac/Samples/Policies/Spot_Policies/spot_policy.pt"
        if policy_env_path is None:
            policy_env_path = assets_root_path + "/Isaac/Samples/Policies/Spot_Policies/spot_env.yaml"

        OBS_BASE = 12 # base_lin_vel + base_ang_vel + projected_gravity + velocity_commands
        jnt_sz = len(joints) # should be 12 if legs only, 19 with arm
        joint_terms_width = 3 * jnt_sz  # joint_pos + joint_vel + actions

        PolicyController.__init__(self, name, prim_path, root_path, usd_path, position, orientation)
        self.load_policy(policy_file_path, policy_env_path)
        self._action_scale = 0.2
        self._previous_action = np.zeros(jnt_sz)
        self._policy_counter = 0

        # get the size info from policy directly. needs to be loaded first.
        first_param_name, first_param = next(iter(self.policy.named_parameters()))

        # debug, TODO can remove later
        # print (f"first param name param {first_param_name}, {first_param}")
        # print (f"policy.named_params {self.policy.named_parameters()}, and type {type(self.policy.named_parameters())}")

        # 0 means no height_scan term at all
        # ship deck policy is ~425
        total_obs_width = first_param.shape[1]  # in_features of the first Linear layer
        height_scan_width = total_obs_width - OBS_BASE - joint_terms_width
        assert height_scan_width >= 0, \
            f"total_obs_width={total_obs_width} doesn't match expected"
        self.height_scan_width = height_scan_width

        # building out the command based on 12- or 19-joint robot
        self.joints = joints

        # create and keep track of the indices to use in the observation based on the number of joints
        self.obs_idx = list()
        for _, r in enumerate(range(OBS_BASE, OBS_BASE+4*jnt_sz, jnt_sz)): # 4 steps to give ending idx
            self.obs_idx.append(r)
        self.obs_idx.append(self.obs_idx[-1] + self.height_scan_width) # last index will be end of heigh scan length
        print(f"Using command slices: {self.obs_idx}")

        # check joint order
        live_dof_names = list(self.robot.dof_names)
        assert list(self.joints) == live_dof_names, (
            f"self.joints order doesn't match the live articulation's dof_names.\n"
            f"expected: {self.joints}\nactual:   {live_dof_names}"
        )

    def initialize(self, *args, **kwargs):
        kwargs["set_gains"] = False
        kwargs["set_limits"] = False
        super().initialize(*args, **kwargs)

        self.default_pos = np.array([DEFAULT_JOINTS[name] for name in self.joints])
        self._joint_indices = [self.robot.get_dof_index(name) for name in self.joints]

        # spot_env.yaml actuators: spot_hip (.*_h[xy]) stiffness=60.0,
        #   damping=1.5, effort_limit=45.0; spot_knee (.*_kn) same
        #   stiffness/damping, effort_limit=115.0. Both use velocity_limit 100.0.
        # FIXME: should see if the arm policy includes gains, etc
        leg_idx = [self.robot.get_dof_index(name) for name in LEG_JOINT_NAMES]
        self.robot._articulation_view.set_gains(
            kps=np.full(len(leg_idx), 60.0),
            kds=np.full(len(leg_idx), 1.5),
            joint_indices=leg_idx,
        )
        N_HIP = 8
        n_knee = len(leg_idx) - N_HIP
        self.robot._articulation_view.set_max_efforts(
            np.array([45.0] * N_HIP + [115.0] * n_knee),
            joint_indices=leg_idx,
        )
        self.robot._articulation_view.set_max_joint_velocities(
            np.full(len(leg_idx), 100.0),
            joint_indices=leg_idx,
        )

    def _compute_observation(self, command):
        lin_vel_I = self.robot.get_linear_velocity()
        ang_vel_I = self.robot.get_angular_velocity()
        pos_IB, q_IB = self.robot.get_world_pose()

        q_inv = _quat_conj(q_IB)
        lin_vel_b = _quat_rotate_vec(q_inv, lin_vel_I)
        ang_vel_b = _quat_rotate_vec(q_inv, ang_vel_I)
        gravity_b = _quat_rotate_vec(q_inv, np.array([0.0, 0.0, -1.0]))

        obs = np.zeros(self.obs_idx[-1])
        obs[:3] = lin_vel_b
        obs[3:6] = ang_vel_b
        obs[6:9] = gravity_b
        obs[9:12] = command
        current_joint_pos = np.asarray(self.robot.get_joint_positions(joint_indices=self._joint_indices))
        current_joint_vel = np.asarray(self.robot.get_joint_velocities(joint_indices=self._joint_indices))
        obs[self.obs_idx[0]:self.obs_idx[1]] = current_joint_pos - self.default_pos
        obs[self.obs_idx[1]:self.obs_idx[2]] = current_joint_vel
        obs[self.obs_idx[2]:self.obs_idx[3]] = self._previous_action
        if self.height_scan_width:
            # FIXME need the proper heigh scanner in here
            obs[self.obs_idx[3]:self.obs_idx[4]] = np.zeros(self.height_scan_width)
        return obs

    def forward(self, dt, command):
        if self._policy_counter % self._decimation == 0:
            obs = self._compute_observation(command)
            self.action = self._compute_action(obs)
            self._previous_action = self.action.copy()

        action = ArticulationAction(
            joint_positions=self.default_pos + (self.action * self._action_scale),
            joint_indices=self._joint_indices,
        )
        self.robot.apply_action(action)

        self._policy_counter += 1

# TODO code clean up ^^^


""" ROBOT CONSTS """
USE_LOCOMOTION_POLICY = True
CLOUD_ROOT = "http://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1"

# ROBOT SELECTION - uncomment which one to run with
# default model. run with default trained policy or IHMC's ship deck policy
SPOT_URL = f"{CLOUD_ROOT}/Isaac/Robots/BostonDynamics/spot/spot.usd"
# experimenting with isaac-included armed robot
# SPOT_URL = f"{CLOUD_ROOT}/Isaac/Robots/BostonDynamics/spot/spot_with_arm.usd"
# or the model that came with the mschweig policy from github but materials are outdated
# SPOT_URL = f"/workspace/isaaclab/admiral_assets/robots/spot/spot_arm.usd"

HAS_ARM = "_arm.usd" in SPOT_URL

""" NUMERIC CONSTS """
PHYSICS_DT = 1.0 / 500.0
SPOT_X = -0.95

def main():

    # set up the world using physics_dt (sim.dt: 0.002) from the spot_ship_deck/spot_env training configs
    world = World(physics_dt=PHYSICS_DT, rendering_dt=1.0 / 60.0)
    world.scene.add_default_ground_plane()
    stage = world.scene.stage

    # add robot to world. current pose will put it in front of a table, if added to world
    add_reference_to_stage(usd_path=SPOT_URL, prim_path="/World/Spot")

    yaw_angle = math.radians(0)
    w_val = math.cos(yaw_angle/2)
    z_val = math.sin(yaw_angle/2)
    spot_orientation = np.array([w_val, 0.0, 0.0, z_val])

    spot_prim = SingleXFormPrim(prim_path="/World/Spot",
                                position=np.array([SPOT_X, 0.0, 0.7]),
                                orientation=spot_orientation
                )

    # add 6 cameras (hand + 5 body), built from the CAMERAS dict above.
    for cam_name, cam_cfg in CAMERAS.items():
        cam = Camera(
            prim_path=f"/World/Spot/{cam_cfg['parent']}/{cam_cfg['prim_name']}",
            translation=np.array(cam_cfg["position"]),
            orientation=np.array(cam_cfg["orientation"]),
            resolution=(640, 480),
        )
        cam.set_clipping_range(0.01, 10000.0) # change from the USD default clip of 1m
        if "focal_length_mm" in cam_cfg: # default focal_length (50mm) is way too zoomed in (~24 deg FOV)
            cam.set_focal_length(cam_cfg["focal_length_mm"])

    # build omni graph while still paused
    init_ros2("/World/Spot")

    # force update the engine
    # need to prevent a NoneType when looking up robot prim
    simulation_app.update()

    # reset the world to initialize physics and start clock for ros2 publishing
    world.reset()

    """ CHOOSE POLICY BASED ON ROBOT URL """
    if USE_LOCOMOTION_POLICY:

        # default policies
        if "default" in SPOT_URL:
            policy_file_path = "/workspace/isaaclab/admiral_assets/policies/spot/default/spot_policy.pt"
            policy_env_path = "/workspace/isaaclab/admiral_assets/policies/spot/default/spot_env.yaml"
        else:
            policy_file_path = "/workspace/isaaclab/admiral_assets/policies/spot/ship_deck/policy.pt"
            policy_env_path = "/workspace/isaaclab/admiral_assets/policies/spot/ship_deck/env.yaml"

        if HAS_ARM:
            policy_file_path = "/workspace/isaaclab/admiral_assets/policies/spot_with_arm/mschweig/spot_arm_policy.pt"
            policy_env_path = "/workspace/isaaclab/admiral_assets/policies/spot_with_arm/mschweig/env.yaml"

        spot_policy = SpotArmPolicy(
            prim_path="/World/Spot",
            name="Spot",
            usd_path=SPOT_URL,
            position=np.array([SPOT_X, 0.0, 0.7]),
            orientation=spot_orientation,
            joints=list(DEFAULT_JOINTS.keys()) if HAS_ARM else LEG_JOINT_NAMES,
            policy_file_path=policy_file_path,
            policy_env_path=policy_env_path,
        )

        # start policy and get the articulation object for setting joints, etc
        spot_policy.initialize()
        spot_articulation = spot_policy.robot

        def policy_forward_step(step_size):
            base_command = np.array(read_cmd_vel(), dtype=np.float32)
            spot_policy.forward(step_size, base_command)

        # setup the policy callback
        print("[INFO] Enabling policy callback.")
        world.add_physics_callback("spot_policy_controller", callback_fn=policy_forward_step)

    else:
        # basic articulation, no RL policy involved. floating-robot navigation.
        spot_articulation = SingleArticulation(prim_path="/World/Spot")
        spot_articulation.initialize()

    """ SEND TF BACK TO ROS2 """
    def publish_base_tf_step(step_size):
        pos, ori = spot_articulation.get_world_pose()
        og.Controller.attribute("/ROS2_ActionGraph/PublishBaseTF.inputs:translation").set(pos)
        og.Controller.attribute("/ROS2_ActionGraph/PublishBaseTF.inputs:rotation").set(
            [ori[1], ori[2], ori[3], ori[0]]
        )

    world.add_physics_callback("publish_base_tf", callback_fn=publish_base_tf_step)

    """ INIT THE ROBOT POSE """
    dof_names = list(spot_articulation.dof_names)
    print(f"Robot has joints: {dof_names}")
    start_positions = spot_articulation.get_joint_positions()

    target_positions = start_positions.copy()
    if USE_LOCOMOTION_POLICY:
        for joint_name, value in zip(spot_policy.joints, spot_policy.default_pos):
            if joint_name in dof_names:
                target_positions[dof_names.index(joint_name)] = value
            else:
                print(f"[WARN] policy joint '{joint_name}' not found in articulation DOFs: {dof_names}")

    # use set_joint_positions to set init joint positions. no ramping, no physics controller.
    spot_articulation.set_joint_positions(target_positions)
    spot_articulation.set_joint_velocities(np.zeros_like(target_positions))
    spot_articulation.set_linear_velocity(np.zeros(3))
    spot_articulation.set_angular_velocity(np.zeros(3))

    """ SET UP CAMERAS """
    for cam_name, cam_cfg in CAMERAS.items():
        render_product_path = og.Controller.attribute(
            f"/ROS2_ActionGraph/CreateRenderProduct_{cam_name.capitalize()}.outputs:renderProductPath"
        ).get()
        publish_camera_info(
            render_product_path,
            f"{cam_cfg['topic']}/camera_info_raw",
            frame_id=cam_cfg["frame_id"],
        )

    """ WORLD OBJECTS

    a table + a basic wrench (built from the AT mesh). wrench is oriented on its side for better grasping
    """
    TABLE_PATH = "/workspace/isaaclab/admiral_assets/objects/table_prim.usd"
    table_usd_prim = stage.DefinePrim("/World/Table", "Xform")
    table_usd_prim.GetReferences().AddReference(TABLE_PATH, "/TableRoot")

    TABLE_SCALE = 0.65
    table_prim = SingleXFormPrim(
        prim_path="/World/Table",
        scale=np.full(3, TABLE_SCALE)
    )

    WRENCH_PATH = "/workspace/isaaclab/admiral_assets/objects/wrench.usd"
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
        position=np.array([-0.05, -0.05, 0.9]),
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

    if HAS_ARM:
        """ SET UP GRASPING PLUGIN

        Spot's gripper was having trouble gripping, or maintaining a grip if it could so instead
        this plugin will attach the object (wrench) to arm0_f1x once it closes past GRASP_CLOSE_THRESHOLD
        and the wrench is within GRASP_PROXIMITY_M of the fingertip.

        The object (wrench) will follow the fingertip's pose every frame until the gripper reopens past
        GRASP_RELEASE_THRESHOLD. Gravity takes back over from wherever it was released.
        """

        fingertip_prim = SingleXFormPrim(prim_path="/World/Spot/arm0_link_fngr")

        GRASP_CLOSE_THRESHOLD = -0.2    # arm_f1x: "close"=-0.05, "mid_open"=-0.707, "open"=-1.50 (spot.srdf)
        GRASP_RELEASE_THRESHOLD = -0.5  # hysteresis so it doesn't flicker right at the boundary
        GRASP_PROXIMITY_M = 0.15
        GRASP_RELEASE_DEBOUNCE_FRAMES = 10 # used so the wrench doesn't reattach as it falls from the gripper

        f1x_idx = dof_names.index("arm0_f1x")
        grasped = False
        grasp_rel_pos = None
        grasp_rel_ori = None
        release_counter = 0

    # COMMENTED OUT AND MOVED ABOVE! NEEDS TESTING!!
    # if USE_LOCOMOTION_POLICY:
    #     def policy_forward_step(step_size):
    #         base_command = np.array(read_cmd_vel(), dtype=np.float32)
    #         spot_policy.forward(step_size, base_command)

    #     # setup the policy callback
    #     print("[INFO] Enabling policy callback.")
    #     world.add_physics_callback("spot_policy_controller", callback_fn=policy_forward_step)

    # COMMENTED OUT AND MOVED ABOVE! NEEDS TESTING!!
    # """ SEND TF BACK TO ROS2 """
    # def publish_base_tf_step(step_size):
    #     pos, ori = spot_articulation.get_world_pose()
    #     og.Controller.attribute("/ROS2_ActionGraph/PublishBaseTF.inputs:translation").set(pos)
    #     og.Controller.attribute("/ROS2_ActionGraph/PublishBaseTF.inputs:rotation").set(
    #         [ori[1], ori[2], ori[3], ori[0]]
    #     )
    # world.add_physics_callback("publish_base_tf", callback_fn=publish_base_tf_step)

    # explicitly force omniverse timeline to start ticking forward
    print("[INFO] Spot simulation is ready. Starting clock..")
    omni.timeline.get_timeline_interface().play()


    while simulation_app.is_running():

        if not USE_LOCOMOTION_POLICY:
            """ FAKE BASE CMD when no policy active i.e. floating robot syndrome """
            lx, ly, az = read_cmd_vel()
            if abs(lx) > 1e-3 or abs(ly) > 1e-3 or abs(az) > 1e-3:
                pos, ori = spot_prim.get_world_pose()
                # Extract current yaw from quaternion (w, x, y, z).
                w, x, y, z = float(ori[0]), float(ori[1]), float(ori[2]), float(ori[3])
                yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

                # Integrate translational velocity in the robot's local frame.
                yaw += az * PHYSICS_DT
                pos[0] += (lx * math.cos(yaw) - ly * math.sin(yaw)) * PHYSICS_DT
                pos[1] += (lx * math.sin(yaw) + ly * math.cos(yaw)) * PHYSICS_DT

                half = yaw / 2.0
                new_ori = np.array([math.cos(half), 0.0, 0.0, math.sin(half)])
                spot_prim.set_world_pose(position=pos, orientation=new_ori)

        if HAS_ARM:
            # update the kinematic grasp plugin
            f1x_pos = float(spot_articulation.get_joint_positions()[f1x_idx])
            fingertip_pos, fingertip_ori = fingertip_prim.get_world_pose()

            if not grasped and f1x_pos > GRASP_CLOSE_THRESHOLD:
                wrench_pos, wrench_ori = wrench_prim.get_world_pose()
                dist = np.linalg.norm(wrench_pos - fingertip_pos)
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

            # update wrench pose with the finger's pose
            if grasped:
                delta_pos, delta_ori = relative_to_world(
                    fingertip_pos, fingertip_ori, grasp_rel_pos, grasp_rel_ori
                )
                wrench_prim.set_world_pose(position=delta_pos, orientation=delta_ori)

        try:
            world.step(render=True)
        except RuntimeError:
            pass


if __name__ == "__main__":
    main()
    simulation_app.close()
