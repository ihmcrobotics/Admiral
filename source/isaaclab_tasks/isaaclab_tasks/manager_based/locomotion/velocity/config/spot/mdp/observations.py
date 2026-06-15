# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Observation terms for the Spot locomotion task."""

from __future__ import annotations

import torch

from isaaclab.assets import RigidObject
from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCaster
from isaaclab.utils.math import quat_apply, quat_apply_inverse


def ship_deck_height_scan(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg,
    ship_deck_cfg: SceneEntityCfg = SceneEntityCfg("ship_deck"),
    deck_size: tuple[float, float, float] = (6.0, 6.0, 0.08),
    offset: float = 0.5,
) -> torch.Tensor:
    """Height scan that includes Spot's moving ship deck.

    The standard ray-caster only casts against the static terrain mesh. Ship-deck cells use a separate
    kinematic rigid object, so this term overlays the deck's top plane onto the static terrain hits.
    """
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    ship_deck: RigidObject = env.scene[ship_deck_cfg.name]

    ray_hits_w = sensor.data.ray_hits_w.clone()
    deck_pose_w = ship_deck.data.root_link_pose_w
    deck_pos_w = deck_pose_w[:, :3]
    deck_quat_w = deck_pose_w[:, 3:7]

    num_envs, num_rays, _ = ray_hits_w.shape
    deck_half_size = torch.tensor(deck_size, device=ray_hits_w.device, dtype=ray_hits_w.dtype) * 0.5

    deck_normal_w = quat_apply(
        deck_quat_w,
        torch.tensor((0.0, 0.0, 1.0), device=ray_hits_w.device, dtype=ray_hits_w.dtype).repeat(num_envs, 1),
    )
    deck_top_center_w = deck_pos_w + deck_normal_w * deck_half_size[2]

    sample_xy_w = ray_hits_w[..., :2]
    deck_normal_z = deck_normal_w[:, 2].clamp(min=1.0e-6).unsqueeze(-1)
    deck_hit_z = deck_top_center_w[:, 2].unsqueeze(-1) - (
        deck_normal_w[:, 0].unsqueeze(-1) * (sample_xy_w[..., 0] - deck_top_center_w[:, 0].unsqueeze(-1))
        + deck_normal_w[:, 1].unsqueeze(-1) * (sample_xy_w[..., 1] - deck_top_center_w[:, 1].unsqueeze(-1))
    ) / deck_normal_z

    deck_hits_w = ray_hits_w.clone()
    deck_hits_w[..., 2] = deck_hit_z

    deck_hits_l = quat_apply_inverse(
        deck_quat_w.unsqueeze(1).expand(-1, num_rays, -1).reshape(-1, 4),
        (deck_hits_w - deck_pos_w.unsqueeze(1)).reshape(-1, 3),
    ).reshape(num_envs, num_rays, 3)
    on_deck = (deck_hits_l[..., 0].abs() <= deck_half_size[0]) & (deck_hits_l[..., 1].abs() <= deck_half_size[1])
    above_terrain = deck_hit_z > ray_hits_w[..., 2]
    use_deck = on_deck & above_terrain

    ray_hits_w[..., 2] = torch.where(use_deck, deck_hit_z, ray_hits_w[..., 2])
    sensor._data.ray_hits_w[..., 2] = ray_hits_w[..., 2]
    return sensor.data.pos_w[:, 2].unsqueeze(1) - ray_hits_w[..., 2] - offset
