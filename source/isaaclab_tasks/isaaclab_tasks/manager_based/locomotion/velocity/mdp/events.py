# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Event terms for velocity locomotion environments."""

from __future__ import annotations

import math

import torch

from isaaclab.assets import RigidObject
from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_from_euler_xyz


def animate_ship_deck(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    ship_terrain_type_ids: tuple[int, ...],
    inactive_z: float,
    roll_amplitude: float,
    pitch_amplitude: float,
    yaw_amplitude: float,
    roll_frequency: float,
    pitch_frequency: float,
    yaw_frequency: float,
    phase_offset: float = 0.0,
):
    """Animate a kinematic ship deck by rocking it in roll, pitch, and yaw."""
    asset: RigidObject = env.scene[asset_cfg.name]

    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)

    root_pose = asset.data.default_root_state[env_ids, :7].clone()
    root_pose[:, :3] += env.scene.env_origins[env_ids]
    time = env.common_step_counter * env.step_dt
    phase = env_ids.to(dtype=torch.float32) * phase_offset
    active = torch.zeros(len(env_ids), dtype=torch.bool, device=env.device)
    if hasattr(env.scene.terrain, "terrain_types") and len(ship_terrain_type_ids) > 0:
        terrain_types = env.scene.terrain.terrain_types[env_ids]
        for terrain_type_id in ship_terrain_type_ids:
            active |= terrain_types == terrain_type_id
    if hasattr(env.scene.terrain, "terrain_levels"):
        difficulty = (env.scene.terrain.terrain_levels[env_ids].to(dtype=torch.float32) + 1.0) / float(
            env.scene.terrain.max_terrain_level
        )
    else:
        difficulty = torch.ones(len(env_ids), device=env.device)

    roll = roll_amplitude * difficulty * torch.sin(2.0 * math.pi * roll_frequency * time + phase)
    pitch = (
        pitch_amplitude
        * difficulty
        * torch.sin(2.0 * math.pi * pitch_frequency * time + phase + 0.5 * math.pi)
    )
    yaw = yaw_amplitude * difficulty * torch.sin(2.0 * math.pi * yaw_frequency * time + phase + 0.25 * math.pi)
    root_pose[:, 3:7] = quat_from_euler_xyz(roll, pitch, yaw)
    root_pose[~active, 2] = inactive_z

    root_velocity = torch.zeros((len(env_ids), 6), device=env.device)
    root_velocity[:, 3] = (
        roll_amplitude
        * difficulty
        * 2.0
        * math.pi
        * roll_frequency
        * torch.cos(2.0 * math.pi * roll_frequency * time + phase)
    )
    root_velocity[:, 4] = (
        pitch_amplitude
        * difficulty
        * 2.0
        * math.pi
        * pitch_frequency
        * torch.cos(2.0 * math.pi * pitch_frequency * time + phase + 0.5 * math.pi)
    )
    root_velocity[:, 5] = (
        yaw_amplitude
        * difficulty
        * 2.0
        * math.pi
        * yaw_frequency
        * torch.cos(2.0 * math.pi * yaw_frequency * time + phase + 0.25 * math.pi)
    )
    root_velocity[~active] = 0.0

    asset.write_root_pose_to_sim(root_pose, env_ids=env_ids)
    asset.write_root_velocity_to_sim(root_velocity, env_ids=env_ids)
