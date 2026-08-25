import math

import numpy as np

from isaacsim.core.prims import SingleArticulation, SingleXFormPrim
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.robot.policy.examples.controllers import PolicyController
from isaacsim.robot.policy.examples.robots import SpotFlatTerrainPolicy
from isaacsim.storage.native import get_assets_root_path
import omni.graph.core as og

from core.boot import simulation_app
from plugins import cameras, ros2
from spot_utils import transforms

LEG_JOINT_NAMES = [
    "fl_hx", "fr_hx", "hl_hx", "hr_hx",
    "fl_hy", "fr_hy", "hl_hy", "hr_hy",
    "fl_kn", "fr_kn", "hl_kn", "hr_kn",
]

# order matches ARM_EFFORT_LIMITS below
ARM_JOINT_NAMES = [
    "arm0_sh0", "arm0_sh1", "arm0_el0", "arm0_el1", "arm0_wr0", "arm0_wr1", "arm0_f1x",
]

# admiral_assets/policies/spot_with_arm/mschweig/env.yaml actuators block, effort_limit
# per joint (stiffness/damping are 60.0/1.5 for every arm actuator, same as legs).
ARM_EFFORT_LIMITS = [90.3, 181.8, 90.9, 30.3, 30.3, 30.3, 15.32]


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

        if ARM_JOINT_NAMES[0] in self.joints:
            arm_idx = [self.robot.get_dof_index(name) for name in ARM_JOINT_NAMES]
            self.robot._articulation_view.set_gains(
                kps=np.full(len(arm_idx), 60.0),
                kds=np.full(len(arm_idx), 1.5),
                joint_indices=arm_idx,
            )
            self.robot._articulation_view.set_max_efforts(
                np.array(ARM_EFFORT_LIMITS),
                joint_indices=arm_idx,
            )
            self.robot._articulation_view.set_max_joint_velocities(
                np.full(len(arm_idx), 100.0),
                joint_indices=arm_idx,
            )

    def _compute_observation(self, command):
        lin_vel_I = self.robot.get_linear_velocity()
        ang_vel_I = self.robot.get_angular_velocity()
        pos_IB, q_IB = self.robot.get_world_pose()

        q_inv = transforms.quat_conj(q_IB)
        lin_vel_b = transforms.quat_rotate_vec(q_inv, lin_vel_I)
        ang_vel_b = transforms.quat_rotate_vec(q_inv, ang_vel_I)
        gravity_b = transforms.quat_rotate_vec(q_inv, np.array([0.0, 0.0, -1.0]))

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


""" ROBOT CONSTS """
USE_LOCOMOTION_POLICY = True
DEFAULT_POLICY_NAME = "ihmc"

# policy name -> (policy_file_path, policy_env_path)
POLICY_PATHS = {
    "ihmc": (
        "/workspace/isaaclab/admiral_assets/policies/spot/ship_deck/policy.pt",
        "/workspace/isaaclab/admiral_assets/policies/spot/ship_deck/env.yaml",
    ),
    "default": (
        "/workspace/isaaclab/admiral_assets/policies/spot/default/spot_policy.pt",
        "/workspace/isaaclab/admiral_assets/policies/spot/default/spot_env.yaml",
    ),
    "arm": (
        "/workspace/isaaclab/admiral_assets/policies/spot_with_arm/mschweig/spot_arm_policy.pt",
        "/workspace/isaaclab/admiral_assets/policies/spot_with_arm/mschweig/env.yaml",
    ),
}

CLOUD_ROOT = "http://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1"

# armless model
SPOT_URL = f"{CLOUD_ROOT}/Isaac/Robots/BostonDynamics/spot/spot.usd"
# generic isaac-included armed model, used for "arm" outside of the mschweig policy
SPOT_WITH_ARM_URL = f"{CLOUD_ROOT}/Isaac/Robots/BostonDynamics/spot/spot_with_arm.usd"
# mschweig's armed model (materials outdated), matched to its policy's joint layout
SPOT_ARM_URL = "/workspace/isaaclab/admiral_assets/robots/spot/spot_arm.usd"

# policy name -> the model it was trained against (joint layout must match)
POLICY_MODEL = {
    "ihmc": "legs",
    "default": "legs",
    "arm": "arm",
}


def _model_usd_path(model, policy, use_locomotion_policy):
    if model == "legs":
        return SPOT_URL
    # the mschweig model is only a valid pose when its own policy is actively driving it
    if policy == "arm" and use_locomotion_policy:
        return SPOT_ARM_URL
    return SPOT_WITH_ARM_URL


""" NUMERIC CONSTS """
PHYSICS_DT = 1.0 / 500.0
MAX_SETTLE_STEPS = 2500  # ~5s at PHYSICS_DT, cap for floating mode's post-spawn settle
SETTLE_VELOCITY_THRESHOLD = 0.01  # m/s and rad/s, "at rest" for the settle above
SPOT_X = -0.95


class Spot:
    """Spot in the stage: robot prim, cameras, ROS2 wiring, locomotion policy.

    Two-phase like SpotArmPolicy/PolicyController: stage setup happens in
    __init__, policy/joint/callback setup happens in initialize() -- which
    must be called after world.reset() (the articulation isn't queryable
    before that).
    """

    def __init__(
        self,
        prim_path="/World/Spot",
        position=None,
        yaw=0.0,
        usd_path=None,
        model=None,
        use_locomotion_policy=USE_LOCOMOTION_POLICY,
        policy=DEFAULT_POLICY_NAME,
    ):
        # model defaults to whatever the chosen policy expects, but can be picked independently.
        if model is None:
            model = POLICY_MODEL[policy]
        if usd_path is None:
            usd_path = _model_usd_path(model, policy, use_locomotion_policy)

        if use_locomotion_policy and model != POLICY_MODEL[policy]:
            raise ValueError(
                f"policy '{policy}' was trained against the '{POLICY_MODEL[policy]}' model, "
                f"not '{model}'. Pick a matching policy/model pair, or pass "
                f"use_locomotion_policy=False (--floating) to run them mismatched."
            )

        self.prim_path = prim_path
        self.usd_path = usd_path
        self.use_locomotion_policy = use_locomotion_policy
        self.policy_name = policy
        self.has_arm = "_arm.usd" in usd_path

        # current pose will put it in front of a table, if added to world
        self.position = np.array([SPOT_X, 0.0, 0.7]) if position is None else position
        self.orientation = transforms.quat_from_yaw(yaw)

        add_reference_to_stage(usd_path=usd_path, prim_path=prim_path)
        self.prim = SingleXFormPrim(prim_path=prim_path, position=self.position, orientation=self.orientation)

        cameras.create_cameras(prim_path)

        # build omni graph while still paused
        ros2.init_ros2(prim_path, cameras.CAMERAS)

        # force update the engine
        # need to prevent a NoneType when looking up robot prim
        simulation_app.update()

    def initialize(self, world):
        """ CHOOSE POLICY BASED ON POLICY NAME """
        if self.use_locomotion_policy:
            policy_file_path, policy_env_path = POLICY_PATHS[self.policy_name]

            self.policy = SpotArmPolicy(
                prim_path=self.prim_path,
                name="Spot",
                usd_path=self.usd_path,
                position=self.position,
                orientation=self.orientation,
                joints=list(DEFAULT_JOINTS.keys()) if self.has_arm else LEG_JOINT_NAMES,
                policy_file_path=policy_file_path,
                policy_env_path=policy_env_path,
            )

            # start policy and get the articulation object for setting joints, etc
            self.policy.initialize()
            self.articulation = self.policy.robot

            def policy_forward_step(step_size):
                base_command = np.array(ros2.read_cmd_vel(), dtype=np.float32)
                self.policy.forward(step_size, base_command)

            # setup the policy callback
            print("[INFO] Enabling policy callback.")
            world.add_physics_callback("spot_policy_controller", callback_fn=policy_forward_step)

        else:
            # basic articulation, no RL policy involved. floating-robot navigation.
            self.articulation = SingleArticulation(prim_path=self.prim_path)
            self.articulation.initialize()

        # on the arm models, the articulation's root link is arm0_link_sh1 (the
        # shoulder), not the body -- get_world_pose()/set_world_pose() only ever see
        # that root, so anything meant to track or hold "the robot's pose" (TF, the
        # floating-mode pin below) needs to look up the actual body link explicitly.
        view = self.articulation._articulation_view
        body_link_name = "base" if "base" in view.body_names else "body"
        body_idx = view.get_link_index(body_link_name)

        def get_body_pose():
            x, y, z, qx, qy, qz, qw = view._physics_view.get_link_transforms()[0, body_idx]
            return np.array([x, y, z]), np.array([qw, qx, qy, qz])

        """ SEND TF BACK TO ROS2 """
        def publish_base_tf_step(step_size):
            pos, ori = get_body_pose()
            og.Controller.attribute("/ROS2_ActionGraph/PublishBaseTF.inputs:translation").set(pos)
            og.Controller.attribute("/ROS2_ActionGraph/PublishBaseTF.inputs:rotation").set(
                [ori[1], ori[2], ori[3], ori[0]]
            )

        world.add_physics_callback("publish_base_tf", callback_fn=publish_base_tf_step)

        """ INIT THE ROBOT POSE """
        self.dof_names = list(self.articulation.dof_names)
        print(f"Robot has joints: {self.dof_names}")
        start_positions = self.articulation.get_joint_positions()

        target_positions = start_positions.copy()
        if self.use_locomotion_policy:
            for joint_name, value in zip(self.policy.joints, self.policy.default_pos):
                if joint_name in self.dof_names:
                    target_positions[self.dof_names.index(joint_name)] = value
                else:
                    print(f"[WARN] policy joint '{joint_name}' not found in articulation DOFs: {self.dof_names}")

        # use set_joint_positions to set init joint positions. no ramping, no physics controller.
        self.articulation.set_joint_positions(target_positions)
        self.articulation.set_joint_velocities(np.zeros_like(target_positions))
        self.articulation.set_linear_velocity(np.zeros(3))
        self.articulation.set_angular_velocity(np.zeros(3))

        if not self.use_locomotion_policy:
            # let it settle under gravity, then lock the settled BODY pose (via
            # get_body_pose() above) against future disturbance -- pinning the
            # articulation's root directly (an earlier version of this fix) instead
            # anchors the shoulder in place on arm models and lets the body swing
            # around *it*, which looked like the robot flipping when the arm moved.
            for _ in range(MAX_SETTLE_STEPS):
                world.step(render=False)
                lin_speed = np.linalg.norm(self.articulation.get_linear_velocity())
                ang_speed = np.linalg.norm(self.articulation.get_angular_velocity())
                if lin_speed < SETTLE_VELOCITY_THRESHOLD and ang_speed < SETTLE_VELOCITY_THRESHOLD:
                    break
            body_desired_pos, body_desired_ori = get_body_pose()

            def pin_body_step(step_size):
                body_pos, body_ori = get_body_pose()
                root_pos, root_ori = self.articulation.get_world_pose()
                root_rel_pos, root_rel_ori = transforms.world_to_relative(body_pos, body_ori, root_pos, root_ori)
                new_root_pos, new_root_ori = transforms.relative_to_world(
                    body_desired_pos, body_desired_ori, root_rel_pos, root_rel_ori
                )
                self.articulation.set_world_pose(position=new_root_pos, orientation=new_root_ori)
                self.articulation.set_linear_velocity(np.zeros(3))
                self.articulation.set_angular_velocity(np.zeros(3))

            world.add_physics_callback("spot_floating_pin", callback_fn=pin_body_step)

        """ SET UP CAMERAS """
        for cam_name, cam_cfg in cameras.CAMERAS.items():
            render_product_path = og.Controller.attribute(
                f"/ROS2_ActionGraph/CreateRenderProduct_{cam_name.capitalize()}.outputs:renderProductPath"
            ).get()
            ros2.publish_camera_info(
                render_product_path,
                f"{cam_cfg['topic']}/camera_info_raw",
                frame_id=cam_cfg["frame_id"],
            )

    def step_floating(self, dt):
        """ FAKE BASE CMD when no policy active i.e. floating robot syndrome """
        lx, ly, az = ros2.read_cmd_vel()
        if abs(lx) > 1e-3 or abs(ly) > 1e-3 or abs(az) > 1e-3:
            pos, ori = self.prim.get_world_pose()
            # Extract current yaw from quaternion (w, x, y, z).
            w, x, y, z = float(ori[0]), float(ori[1]), float(ori[2]), float(ori[3])
            yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

            # Integrate translational velocity in the robot's local frame.
            yaw += az * dt
            pos[0] += (lx * math.cos(yaw) - ly * math.sin(yaw)) * dt
            pos[1] += (lx * math.sin(yaw) + ly * math.cos(yaw)) * dt

            new_ori = transforms.quat_from_yaw(yaw)
            self.prim.set_world_pose(position=pos, orientation=new_ori)
