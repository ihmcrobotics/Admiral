"""Spot's camera rig: config data + Isaac Camera prim creation.

Camera rig: gripper-mounted "hand" camera + the 5 real body-mounted fisheye
cameras. position/orientation are relative to each camera's parent prim
(set below, per-camera). orientation is (w,x,y,z).

hand: position/orientation confirmed working live in Isaac Sim (rotation
found empirically via "look through camera", RPY 90/-90/0 -> quaternion
below) -- baked in here so a fresh run reproduces it instead of relying on
re-doing the manual GUI rotation each time.

Body cameras: real mounting offsets from spot_description's own
spot.sensors.gazebo.xacro add_cameras macro (xyz/rpy converted to wxyz),
parented to "/World/Spot/base" (confirmed as the correct root prim name --
"body" was an earlier, incorrect guess).

Rendering is Isaac's default pinhole (undistorted) projection -- these
cameras are NOT configured for simulated fisheye distortion, so CameraInfo
below correctly reports zero distortion to match what's actually rendered,
not the real hardware's actual fisheye lens coefficients.
"""

import numpy as np

from isaacsim.sensors.camera import Camera  # NOTE: deprecated in 6.0. will need to move to isaacsim.sensors.experimental.rtx. See: https://docs.isaacsim.omniverse.nvidia.com/latest/sensors/isaacsim_sensors_camera.html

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


def create_cameras(robot_prim_path, cameras=CAMERAS):
    for cam_name, cam_cfg in cameras.items():
        cam = Camera(
            prim_path=f"{robot_prim_path}/{cam_cfg['parent']}/{cam_cfg['prim_name']}",
            translation=np.array(cam_cfg["position"]),
            orientation=np.array(cam_cfg["orientation"]),
            resolution=(640, 480),
        )
        cam.set_clipping_range(0.01, 10000.0) # change from the USD default clip of 1m
        if "focal_length_mm" in cam_cfg: # default focal_length (50mm) is way too zoomed in (~24 deg FOV)
            cam.set_focal_length(cam_cfg["focal_length_mm"])
