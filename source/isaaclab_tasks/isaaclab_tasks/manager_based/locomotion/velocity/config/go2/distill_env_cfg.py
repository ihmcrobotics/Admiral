# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import ObservationsCfg

from .rough_env_cfg import UnitreeGo2RoughEnvCfg


@configclass
class UnitreeGo2DistillationObservationsCfg(ObservationsCfg):
    """Observation groups for teacher-student distillation.

    The teacher keeps the rough-terrain policy observations, including the height scan. The student receives the
    proprioceptive policy stack without terrain heights or other privileged terms.
    """

    @configclass
    class StudentCfg(ObservationsCfg.PolicyCfg):
        height_scan = None

        def __post_init__(self):
            super().__post_init__()
            self.enable_corruption = True

    @configclass
    class TeacherCfg(ObservationsCfg.PolicyCfg):
        def __post_init__(self):
            super().__post_init__()
            self.enable_corruption = False

    # Keep ``policy`` student-only so PPO fine-tuning can reuse this environment with deployable observations.
    policy: StudentCfg = StudentCfg()
    student: StudentCfg = StudentCfg()
    teacher: TeacherCfg = TeacherCfg()


@configclass
class UnitreeGo2RoughDistillationEnvCfg(UnitreeGo2RoughEnvCfg):
    observations: UnitreeGo2DistillationObservationsCfg = UnitreeGo2DistillationObservationsCfg()


@configclass
class UnitreeGo2RoughDistillationEnvCfg_PLAY(UnitreeGo2RoughDistillationEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.scene.terrain.max_init_terrain_level = None

        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 5
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = False

        self.observations.policy.enable_corruption = False
        self.observations.student.enable_corruption = False
        self.observations.teacher.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None
