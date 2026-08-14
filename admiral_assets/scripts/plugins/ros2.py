"""ROS2 bridge wiring: the OmniGraph action graph, CameraInfo publishing, /cmd_vel readback.

Depends on boot.py having already run (enables the ros2.bridge extension and
ticks once) -- the omni imports below fail otherwise.
"""

import omni.graph.core as og
import omni.replicator.core as rep


def init_ros2(robot_prim_path, cameras):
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
    for cam_name, cam_cfg in cameras.items():
        suffix = cam_name.capitalize()
        render_node = f"CreateRenderProduct_{suffix}"
        image_node = f"ROS2CameraHelper_{suffix}"
        depth_node = f"ROS2DepthHelper_{suffix}" if "hand" in cam_name else None
        camera_prim = f"{robot_prim_path}/{cam_cfg['parent']}/{cam_cfg['prim_name']}"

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


def publish_camera_info(render_product_path, topic_name, frame_id):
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
