# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from .flat_env_cfg import SpotObservationsCfg, SpotShipDeckEnvCfg


@configclass
class SpotShipDeckDistillationObservationsCfg(SpotObservationsCfg):
    """Clean teacher observations and sensor-noised student observations."""

    @configclass
    class StudentCfg(SpotObservationsCfg.PolicyCfg):
        def __post_init__(self):
            super().__post_init__()
            self.enable_corruption = True

    @configclass
    class TeacherCfg(SpotObservationsCfg.PolicyCfg):
        def __post_init__(self):
            super().__post_init__()
            self.enable_corruption = False

    policy: StudentCfg = StudentCfg()
    student: StudentCfg = StudentCfg()
    teacher: TeacherCfg = TeacherCfg()


@configclass
class SpotShipDeckDistillationEnvCfg(SpotShipDeckEnvCfg):
    observations: SpotShipDeckDistillationObservationsCfg = SpotShipDeckDistillationObservationsCfg()


@configclass
class SpotShipDeckDistillationEnvCfg_PLAY(SpotShipDeckDistillationEnvCfg):
    def __post_init__(self):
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
        self.observations.student.enable_corruption = False
        self.observations.teacher.enable_corruption = False
        self.events.push_robot = None
