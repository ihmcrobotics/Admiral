"""Quaternion helpers, (w,x,y,z) convention throughout."""

import math

import numpy as np


def quat_conj(q):
    w, x, y, z = q
    return np.array([w, -x, -y, -z])


def quat_mul(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def quat_rotate_vec(q, v):
    qv = np.array([0.0, v[0], v[1], v[2]])
    return quat_mul(quat_mul(q, qv), quat_conj(q))[1:]


def quat_from_yaw(yaw):
    """(w,x,y,z) quaternion for a rotation of `yaw` radians about Z."""
    half = yaw / 2.0
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)])


def world_to_relative(parent_pos, parent_ori, child_pos, child_ori):
    """Pose of child expressed in parent's local frame."""
    parent_ori_inv = quat_conj(parent_ori)  # unit quaternion -> conjugate is the inverse
    rel_pos = quat_rotate_vec(parent_ori_inv, child_pos - parent_pos)
    rel_ori = quat_mul(parent_ori_inv, child_ori)
    return rel_pos, rel_ori


def relative_to_world(parent_pos, parent_ori, rel_pos, rel_ori):
    """Child's world pose given parent's current world pose + a stored relative pose."""
    child_pos = parent_pos + quat_rotate_vec(parent_ori, rel_pos)
    child_ori = quat_mul(parent_ori, rel_ori)
    return child_pos, child_ori
