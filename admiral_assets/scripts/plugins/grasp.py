"""Kinematic grasp-follow for objects Spot's simple rigid two-finger gripper
can't hold reliably via friction alone -- see the wrench-grasping conversation.

Attaches obj_prim to the fingertip once the gripper closes past
close_threshold and the object is within proximity_m of the fingertip. The
object's world pose then follows the fingertip every frame until the gripper
reopens past release_threshold (debounced so it doesn't reattach mid-fall).
Gravity takes back over from wherever it was released.
"""

import numpy as np

from spot_utils import transforms


class GraspController:
    def __init__(
        self,
        fingertip_prim,
        get_gripper_position,
        obj_prim,
        obj_kinematic_attr,
        close_threshold=-0.2,      # arm_f1x: "close"=-0.05, "mid_open"=-0.707, "open"=-1.50 (spot.srdf)
        release_threshold=-0.5,    # hysteresis so it doesn't flicker right at the boundary
        proximity_m=0.15,
        release_debounce_frames=10,  # so the object doesn't reattach as it falls from the gripper
    ):
        self.fingertip_prim = fingertip_prim
        self.get_gripper_position = get_gripper_position
        self.obj_prim = obj_prim
        self.obj_kinematic_attr = obj_kinematic_attr
        self.close_threshold = close_threshold
        self.release_threshold = release_threshold
        self.proximity_m = proximity_m
        self.release_debounce_frames = release_debounce_frames

        self.grasped = False
        self._rel_pos = None
        self._rel_ori = None
        self._release_counter = 0

    def reset(self):
        """Force-release without waiting out the debounce. For when the object is
        teleported out from under the gripper (e.g. respawned) and the stored
        relative transform is no longer meaningful."""
        if self.grasped:
            self.obj_kinematic_attr.Set(False)
            print("[GRASP] force-released (reset)")
        self.grasped = False
        self._rel_pos = None
        self._rel_ori = None
        self._release_counter = 0

    def update(self):
        gripper_pos = self.get_gripper_position()
        fingertip_pos, fingertip_ori = self.fingertip_prim.get_world_pose()

        if not self.grasped and gripper_pos > self.close_threshold:
            obj_pos, obj_ori = self.obj_prim.get_world_pose()
            if np.linalg.norm(obj_pos - fingertip_pos) < self.proximity_m:
                self._rel_pos, self._rel_ori = transforms.world_to_relative(
                    fingertip_pos, fingertip_ori, obj_pos, obj_ori
                )
                self.grasped = True
                self._release_counter = 0
                self.obj_kinematic_attr.Set(True)
                print(f"[GRASP] engaged, rel_pos={self._rel_pos}")
        elif self.grasped:
            if gripper_pos < self.release_threshold:
                self._release_counter += 1
                if self._release_counter >= self.release_debounce_frames:
                    self.grasped = False
                    self._release_counter = 0
                    self.obj_kinematic_attr.Set(False)
                    print("[GRASP] released")
            else:
                self._release_counter = 0

        if self.grasped:
            pos, ori = transforms.relative_to_world(fingertip_pos, fingertip_ori, self._rel_pos, self._rel_ori)
            self.obj_prim.set_world_pose(position=pos, orientation=ori)
