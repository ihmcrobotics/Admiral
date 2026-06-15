# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import trimesh

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.assets import RigidObjectCfg
from isaaclab.envs import ViewerCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg, SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.terrains.sub_terrain_cfg import SubTerrainBaseCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import isaaclab_tasks.manager_based.locomotion.velocity.config.spot.mdp as spot_mdp
import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg

##
# Pre-defined configs
##
from isaaclab_assets.robots.spot import SPOT_CFG  # isort: skip


COBBLESTONE_ROAD_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=21,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.2),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.2, noise_range=(0.02, 0.05), noise_step=0.02, border_width=0.25
        ),
    },
)

PILLAR_WIDTH_RANGE = (0.8, 1.0)
PILLAR_HEIGHT = 3.0
TRIP_HAZARD_HEIGHT_RANGE = (0.04, 0.12)


def pillars_terrain(difficulty: float, cfg: "MeshPillarsTerrainCfg") -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Generate a flat terrain tile with pillars outlining a plus-shaped hallway."""
    meshes_list = []
    terrain_height = 1.0
    terrain_center = (0.5 * cfg.size[0], 0.5 * cfg.size[1])

    ground_dim = (cfg.size[0], cfg.size[1], terrain_height)
    ground_pos = (terrain_center[0], terrain_center[1], -0.5 * terrain_height)
    ground = trimesh.creation.box(ground_dim, trimesh.transformations.translation_matrix(ground_pos))
    meshes_list.append(ground)

    pillar_width = cfg.pillar_width_range[0] + difficulty * (
        cfg.pillar_width_range[1] - cfg.pillar_width_range[0]
    )
    pillar_size = (pillar_width, pillar_width, cfg.pillar_height)
    gap = cfg.gap_range[0] + difficulty * (cfg.gap_range[1] - cfg.gap_range[0])
    first_pillar_center = 0.5 * (gap + pillar_width)

    def pillar_offsets(tile_size: float) -> np.ndarray:
        """Place overlapping pillars from the corridor edge through the shared tile boundary."""
        outer_center = 0.5 * tile_size - 0.5 * pillar_width
        positive_offsets = np.arange(first_pillar_center, outer_center, cfg.pillar_spacing)
        if len(positive_offsets) > 0 and outer_center - positive_offsets[-1] < 0.5 * cfg.pillar_spacing:
            positive_offsets[-1] = outer_center
        else:
            positive_offsets = np.append(positive_offsets, outer_center)
        return np.concatenate((-positive_offsets[::-1], positive_offsets))

    x_offsets = pillar_offsets(cfg.size[0])
    y_offsets = pillar_offsets(cfg.size[1])
    for x_offset in x_offsets:
        for y_offset in y_offsets:
            # Dense, overlapping pillars fill each corner while their inner faces define the corridor width.
            pillar_pos = (
                terrain_center[0] + x_offset,
                terrain_center[1] + y_offset,
                0.5 * pillar_size[2],
            )
            meshes_list.append(
                trimesh.creation.box(pillar_size, trimesh.transformations.translation_matrix(pillar_pos))
            )

    if cfg.trip_hazard:
        for block_index, block_x in enumerate(cfg.trip_hazard_x_positions):
            height_range = cfg.trip_hazard_height_ranges[block_index % len(cfg.trip_hazard_height_ranges)]
            block_height = height_range[0] + difficulty * (height_range[1] - height_range[0])
            block_size = (cfg.trip_hazard_bridge_thickness, gap, block_height)
            block_pos = (terrain_center[0] + block_x, terrain_center[1], 0.5 * block_height)
            meshes_list.append(trimesh.creation.box(block_size, trimesh.transformations.translation_matrix(block_pos)))
        for block_index, block_y in enumerate(cfg.trip_hazard_y_positions):
            height_range = cfg.trip_hazard_height_ranges[block_index % len(cfg.trip_hazard_height_ranges)]
            block_height = height_range[0] + difficulty * (height_range[1] - height_range[0])
            block_size = (gap, cfg.trip_hazard_bridge_thickness, block_height)
            block_pos = (terrain_center[0], terrain_center[1] + block_y, 0.5 * block_height)
            meshes_list.append(trimesh.creation.box(block_size, trimesh.transformations.translation_matrix(block_pos)))

    origin = np.array([terrain_center[0], terrain_center[1], 0.0])
    return meshes_list, origin


@configclass
class MeshPillarsTerrainCfg(SubTerrainBaseCfg):
    """Configuration for pillars outlining a narrowing plus-shaped hallway."""

    function = pillars_terrain

    pillar_width_range: tuple[float, float] = PILLAR_WIDTH_RANGE
    pillar_height: float = PILLAR_HEIGHT
    pillar_spacing: float = 0.65
    gap_range: tuple[float, float] = (2.4, 0.9)
    trip_hazard: bool = False
    trip_hazard_bridge_thickness: float = 0.22
    trip_hazard_x_positions: tuple[float, ...] = (-1.0, 1.25)
    trip_hazard_y_positions: tuple[float, ...] = (-1.0, 1.25)
    trip_hazard_height_ranges: tuple[tuple[float, float], ...] = (
        TRIP_HAZARD_HEIGHT_RANGE,
        TRIP_HAZARD_HEIGHT_RANGE,
    )


@configclass
class MeshPillarsTripTerrainCfg(MeshPillarsTerrainCfg):
    """Configuration for a plus-shaped pillar hallway with low thresholds on both branches."""

    trip_hazard: bool = True


SPOT_PILLARS_TERRAINS_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=8,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 1.0),
    curriculum=True,
    use_cache=False,
    sub_terrains={
        "pillars": MeshPillarsTerrainCfg(proportion=0.5),
        "pillars_trip": MeshPillarsTripTerrainCfg(proportion=0.5),
    },
)

SPOT_SHIP_DECK_TERRAINS_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 1.0),
    curriculum=True,
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.1),
        "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.1,
            step_height_range=(0.03, 0.14),
            step_width=0.35,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.1,
            step_height_range=(0.03, 0.14),
            step_width=0.35,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        "boxes": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.15, grid_width=0.45, grid_height_range=(0.025, 0.12), platform_width=2.0
        ),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.15, noise_range=(0.02, 0.07), noise_step=0.02, border_width=0.25
        ),
        "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.1, slope_range=(0.0, 0.3), platform_width=2.0, border_width=0.25
        ),
        "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.1, slope_range=(0.0, 0.3), platform_width=2.0, border_width=0.25
        ),
        "pillars": MeshPillarsTerrainCfg(proportion=0.1),
        "pillars_trip": MeshPillarsTripTerrainCfg(proportion=0.1),
        "ship_deck": terrain_gen.MeshEmptyTerrainCfg(proportion=0.1, floor_height=-10.0),
    },
)

SHIP_DECK_PROPORTION = SPOT_SHIP_DECK_TERRAINS_CFG.sub_terrains["ship_deck"].proportion


@configclass
class SpotActionsCfg:
    """Action specifications for the MDP."""

    joint_pos = mdp.JointPositionActionCfg(asset_name="robot", joint_names=[".*"], scale=0.2, use_default_offset=True)


@configclass
class SpotCommandsCfg:
    """Command specifications for the MDP."""

    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.1,
        rel_heading_envs=0.0,
        heading_command=False,
        debug_vis=True,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-2.0, 3.0), lin_vel_y=(-1.5, 1.5), ang_vel_z=(-2.0, 2.0)
        ),
    )


@configclass
class SpotObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        # `` observation terms (order preserved)
        base_lin_vel = ObsTerm(
            func=mdp.base_lin_vel, params={"asset_cfg": SceneEntityCfg("robot")}, noise=Unoise(n_min=-0.1, n_max=0.1)
        )
        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel, params={"asset_cfg": SceneEntityCfg("robot")}, noise=Unoise(n_min=-0.1, n_max=0.1)
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            params={"asset_cfg": SceneEntityCfg("robot")},
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot")}, noise=Unoise(n_min=-0.05, n_max=0.05)
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel, params={"asset_cfg": SceneEntityCfg("robot")}, noise=Unoise(n_min=-0.5, n_max=0.5)
        )
        actions = ObsTerm(func=mdp.last_action)
        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            noise=Unoise(n_min=-0.1, n_max=0.1),
            clip=(-1.0, 1.0),
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    # observation groups
    policy: PolicyCfg = PolicyCfg()


@configclass
class SpotEventCfg:
    """Configuration for randomization."""

    # startup
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.0),
            "dynamic_friction_range": (0.3, 0.8),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )

    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="body"),
            "mass_distribution_params": (-2.5, 2.5),
            "operation": "add",
        },
    )

    # reset
    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="body"),
            "force_range": (0.0, 0.0),
            "torque_range": (-0.0, 0.0),
        },
    )

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (-1.5, 1.5),
                "y": (-1.0, 1.0),
                "z": (-0.5, 0.5),
                "roll": (-0.7, 0.7),
                "pitch": (-0.7, 0.7),
                "yaw": (-1.0, 1.0),
            },
        },
    )

    reset_robot_joints = EventTerm(
        func=spot_mdp.reset_joints_around_default,
        mode="reset",
        params={
            "position_range": (-0.2, 0.2),
            "velocity_range": (-2.5, 2.5),
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    # interval
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(10.0, 15.0),
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)},
        },
    )


@configclass
class SpotShipDeckEventCfg(SpotEventCfg):
    """Configuration for Spot randomization with moving ship deck cells."""

    reset_ship_deck = EventTerm(
        func=mdp.animate_ship_deck,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("ship_deck"),
            "ship_terrain_type_ids": (),
            "inactive_z": -100.0,
            "roll_amplitude": 0.12,
            "pitch_amplitude": 0.10,
            "yaw_amplitude": 0.08,
            "roll_frequency": 0.35,
            "pitch_frequency": 0.27,
            "yaw_frequency": 0.18,
            "phase_offset": 0.23,
        },
    )

    animate_ship_deck = EventTerm(
        func=mdp.animate_ship_deck,
        mode="interval",
        interval_range_s=(0.0, 0.0),
        params={
            "asset_cfg": SceneEntityCfg("ship_deck"),
            "ship_terrain_type_ids": (),
            "inactive_z": -100.0,
            "roll_amplitude": 0.12,
            "pitch_amplitude": 0.10,
            "yaw_amplitude": 0.08,
            "roll_frequency": 0.35,
            "pitch_frequency": 0.27,
            "yaw_frequency": 0.18,
            "phase_offset": 0.23,
        },
    )


@configclass
class SpotRewardsCfg:
    # -- task
    air_time = RewardTermCfg(
        func=spot_mdp.air_time_reward,
        weight=5.0,
        params={
            "mode_time": 0.3,
            "velocity_threshold": 0.5,
            "asset_cfg": SceneEntityCfg("robot"),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
        },
    )
    base_angular_velocity = RewardTermCfg(
        func=spot_mdp.base_angular_velocity_reward,
        weight=5.0,
        params={"std": 2.0, "asset_cfg": SceneEntityCfg("robot")},
    )
    base_linear_velocity = RewardTermCfg(
        func=spot_mdp.base_linear_velocity_reward,
        weight=5.0,
        params={"std": 1.0, "ramp_rate": 0.5, "ramp_at_vel": 1.0, "asset_cfg": SceneEntityCfg("robot")},
    )
    foot_clearance = RewardTermCfg(
        func=spot_mdp.foot_clearance_reward,
        weight=0.5,
        params={
            "std": 0.05,
            "tanh_mult": 2.0,
            "target_height": 0.1,
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
        },
    )
    gait = RewardTermCfg(
        func=spot_mdp.GaitReward,
        weight=10.0,
        params={
            "std": 0.1,
            "max_err": 0.2,
            "velocity_threshold": 0.5,
            "synced_feet_pair_names": (("fl_foot", "hr_foot"), ("fr_foot", "hl_foot")),
            "asset_cfg": SceneEntityCfg("robot"),
            "sensor_cfg": SceneEntityCfg("contact_forces"),
        },
    )

    # -- penalties
    action_smoothness = RewardTermCfg(func=spot_mdp.action_smoothness_penalty, weight=-1.0)
    air_time_variance = RewardTermCfg(
        func=spot_mdp.air_time_variance_penalty,
        weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot")},
    )
    base_motion = RewardTermCfg(
        func=spot_mdp.base_motion_penalty, weight=-2.0, params={"asset_cfg": SceneEntityCfg("robot")}
    )
    base_orientation = RewardTermCfg(
        func=spot_mdp.base_orientation_penalty, weight=-3.0, params={"asset_cfg": SceneEntityCfg("robot")}
    )
    foot_slip = RewardTermCfg(
        func=spot_mdp.foot_slip_penalty,
        weight=-0.5,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "threshold": 1.0,
        },
    )
    joint_acc = RewardTermCfg(
        func=spot_mdp.joint_acceleration_penalty,
        weight=-1.0e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_h[xy]")},
    )
    joint_pos = RewardTermCfg(
        func=spot_mdp.joint_position_penalty,
        weight=-0.7,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stand_still_scale": 5.0,
            "velocity_threshold": 0.5,
        },
    )
    joint_torques = RewardTermCfg(
        func=spot_mdp.joint_torques_penalty,
        weight=-5.0e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*")},
    )
    joint_vel = RewardTermCfg(
        func=spot_mdp.joint_velocity_penalty,
        weight=-1.0e-2,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_h[xy]")},
    )


@configclass
class SpotObstacleAwareRewardsCfg(SpotRewardsCfg):
    """Reward terms for tasks with obstacles that should not be contacted."""

    air_time = RewardTermCfg(
        func=spot_mdp.air_time_reward,
        weight=2.0,
        params={
            "mode_time": 0.25,
            "velocity_threshold": 0.5,
            "asset_cfg": SceneEntityCfg("robot"),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
        },
    )
    base_motion = RewardTermCfg(
        func=spot_mdp.base_motion_penalty, weight=-4.0, params={"asset_cfg": SceneEntityCfg("robot")}
    )
    foot_clearance = RewardTermCfg(
        func=spot_mdp.foot_clearance_reward,
        weight=0.2,
        params={
            "std": 0.05,
            "tanh_mult": 2.0,
            "target_height": 0.08,
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
        },
    )
    gait = RewardTermCfg(
        func=spot_mdp.GaitReward,
        weight=4.0,
        params={
            "std": 0.1,
            "max_err": 0.2,
            "velocity_threshold": 0.5,
            "synced_feet_pair_names": (("fl_foot", "hr_foot"), ("fr_foot", "hl_foot")),
            "asset_cfg": SceneEntityCfg("robot"),
            "sensor_cfg": SceneEntityCfg("contact_forces"),
        },
    )
    obstacle_contacts = RewardTermCfg(
        func=mdp.undesired_contacts,
        weight=-5.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=["body", ".*leg"]), "threshold": 1.0},
    )
    commanded_obstacle_avoidance = RewardTermCfg(
        func=spot_mdp.commanded_obstacle_avoidance_penalty,
        weight=-3.0,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "sensor_cfg": SceneEntityCfg("height_scanner"),
            "command_name": "base_velocity",
            "obstacle_height_threshold": -0.25,
            "distance_threshold": 1.4,
            "direction_cosine_threshold": 0.65,
            "height_scan_offset": 0.5,
            "min_command_speed": 0.2,
        },
    )


@configclass
class SpotPillarsRewardsCfg(SpotObstacleAwareRewardsCfg):
    """Reward terms tuned for the pillar hallway task."""

    centerline = RewardTermCfg(
        func=spot_mdp.base_lateral_position_penalty,
        weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot"), "deadband": 0.12},
    )


@configclass
class SpotTerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    body_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=["body", ".*leg"]), "threshold": 1.0},
    )
    terrain_out_of_bounds = DoneTerm(
        func=mdp.terrain_out_of_bounds,
        params={"asset_cfg": SceneEntityCfg("robot"), "distance_buffer": 3.0},
        time_out=True,
    )


@configclass
class SpotFlatEnvCfg(LocomotionVelocityRoughEnvCfg):
    """Configuration for the Spot robot in a flat environment."""

    # Basic settings
    observations: SpotObservationsCfg = SpotObservationsCfg()
    actions: SpotActionsCfg = SpotActionsCfg()
    commands: SpotCommandsCfg = SpotCommandsCfg()

    # MDP setting
    rewards: SpotRewardsCfg = SpotRewardsCfg()
    terminations: SpotTerminationsCfg = SpotTerminationsCfg()
    events: SpotEventCfg = SpotEventCfg()

    # Viewer
    viewer = ViewerCfg(eye=(10.5, 10.5, 0.3), origin_type="world", env_index=0, asset_name="robot")

    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # general settings
        self.decimation = 10  # 50 Hz
        self.episode_length_s = 20.0
        # simulation settings
        self.sim.dt = 0.002  # 500 Hz
        self.sim.render_interval = self.decimation
        self.sim.physics_material.static_friction = 1.0
        self.sim.physics_material.dynamic_friction = 1.0
        self.sim.physics_material.friction_combine_mode = "multiply"
        self.sim.physics_material.restitution_combine_mode = "multiply"
        # update sensor update periods
        # we tick all the sensors based on the smallest update period (physics update period)
        self.scene.contact_forces.update_period = self.sim.dt

        # switch robot to Spot-d
        self.scene.robot = SPOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

        # terrain
        self.scene.terrain = TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="generator",
            terrain_generator=COBBLESTONE_ROAD_CFG,
            max_init_terrain_level=COBBLESTONE_ROAD_CFG.num_rows - 1,
            collision_group=-1,
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.0,
                dynamic_friction=1.0,
            ),
            visual_material=sim_utils.MdlFileCfg(
                mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
                project_uvw=True,
                texture_scale=(0.25, 0.25),
            ),
            debug_vis=True,
        )

        # enable height scan observations from Spot's base body
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/body"
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt


@configclass
class SpotShipDeckEnvCfg(SpotFlatEnvCfg):
    """Configuration for Spot on mixed rough terrain and moving ship decks."""

    rewards: SpotObstacleAwareRewardsCfg = SpotObstacleAwareRewardsCfg()
    events: SpotShipDeckEventCfg = SpotShipDeckEventCfg()

    def __post_init__(self):
        super().__post_init__()

        # The replicated mixed terrain can exceed PhysX's default 64 MiB collision stack.
        self.sim.physx.gpu_collision_stack_size = 2**27
        self.scene.ship_deck = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/ShipDeck",
            spawn=sim_utils.CuboidCfg(
                size=(6.0, 6.0, 0.08),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.08, 0.12, 0.16),
                    roughness=0.65,
                    metallic=0.0,
                ),
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    friction_combine_mode="multiply",
                    restitution_combine_mode="multiply",
                    static_friction=1.0,
                    dynamic_friction=0.8,
                ),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    kinematic_enabled=True,
                    disable_gravity=True,
                ),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -0.04)),
        )
        self.scene.terrain.terrain_generator = SPOT_SHIP_DECK_TERRAINS_CFG.copy()
        self.scene.terrain.max_init_terrain_level = self.scene.terrain.terrain_generator.num_rows - 1
        self.scene.height_scanner.offset.pos = (0.6, 0.0, 20.0)
        self.scene.height_scanner.pattern_cfg = patterns.GridPatternCfg(resolution=0.1, size=[2.4, 1.6])
        for group_name in ("policy", "teacher"):
            observation_group = getattr(self.observations, group_name, None)
            height_scan = getattr(observation_group, "height_scan", None)
            if height_scan is not None:
                height_scan.func = spot_mdp.ship_deck_height_scan
                height_scan.params = {
                    "sensor_cfg": SceneEntityCfg("height_scanner"),
                    "ship_deck_cfg": SceneEntityCfg("ship_deck"),
                    "deck_size": (6.0, 6.0, 0.08),
                }
        self._configure_ship_deck_type_ids()

    def _configure_ship_deck_type_ids(self):
        num_cols = self.scene.terrain.terrain_generator.num_cols
        ship_start = max(0, min(num_cols - 1, int(round(num_cols * (1.0 - SHIP_DECK_PROPORTION)))))
        ship_terrain_type_ids = tuple(range(ship_start, num_cols))
        self.events.reset_ship_deck.params["ship_terrain_type_ids"] = ship_terrain_type_ids
        self.events.animate_ship_deck.params["ship_terrain_type_ids"] = ship_terrain_type_ids


@configclass
class SpotPillarsEnvCfg(SpotFlatEnvCfg):
    """Configuration for Spot traversing pillar hallway terrain tiles."""

    rewards: SpotPillarsRewardsCfg = SpotPillarsRewardsCfg()

    def __post_init__(self):
        super().__post_init__()

        self.scene.terrain.terrain_generator = SPOT_PILLARS_TERRAINS_CFG.copy()
        self.scene.terrain.max_init_terrain_level = self.scene.terrain.terrain_generator.num_rows - 1
        self.scene.height_scanner.offset.pos = (1.0, 0.0, 20.0)
        self.scene.height_scanner.pattern_cfg = patterns.GridPatternCfg(resolution=0.1, size=[3.2, 1.8])
        self.commands.base_velocity.ranges.lin_vel_x = (0.4, 1.2)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.1, 0.1)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.25, 0.25)
        self.events.reset_base.params["pose_range"] = {"x": (-2.6, -2.1), "y": (-0.2, 0.2), "yaw": (-0.2, 0.2)}


class SpotPillarsEnvCfg_PLAY(SpotPillarsEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.scene.terrain.max_init_terrain_level = None

        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 10
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = True

        self.observations.policy.enable_corruption = False
        self.events.push_robot = None


class SpotShipDeckEnvCfg_PLAY(SpotShipDeckEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.scene.terrain.max_init_terrain_level = None

        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 10
            self.scene.terrain.terrain_generator.num_cols = max(
                12, len(self.scene.terrain.terrain_generator.sub_terrains)
            )
            self.scene.terrain.terrain_generator.curriculum = True
            self._configure_ship_deck_type_ids()

        self.observations.policy.enable_corruption = False
        self.events.push_robot = None


class SpotFlatEnvCfg_PLAY(SpotFlatEnvCfg):
    def __post_init__(self) -> None:
        # post init of parent
        super().__post_init__()

        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        # spawn the robot randomly in the grid (instead of their terrain levels)
        self.scene.terrain.max_init_terrain_level = None

        # reduce the number of terrains to save memory
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 10
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = False

        # disable randomization for play
        self.observations.policy.enable_corruption = False
        # remove random pushing event
