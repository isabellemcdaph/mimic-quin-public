"""Torso and head angles for the two 3-servo tilting platforms."""
import numpy as np
import pytest

from arm_mimic.kinematics import head_angles, torso_angles, torso_frame
from arm_mimic.servos import JointMap

A = pytest.approx
UP = np.array([0, 1.0, 0])
L_SH, R_SH = np.array([0.2, 0.5, 0]), np.array([-0.2, 0.5, 0])
L_HIP, R_HIP = np.array([0.1, 0, 0]), np.array([-0.1, 0, 0])


def rot(axis, deg):
    a = np.radians(deg)
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def test_torso_upright_lean_and_twist():
    t = torso_angles(L_SH, R_SH, L_HIP, R_HIP)
    assert t["torso_pitch"] == A(0) and t["torso_roll"] == A(0) and t["torso_twist"] == A(0)
    fwd = rot([1, 0, 0], 20)  # spine tips forward (+z) about the left axis
    t = torso_angles(fwd @ L_SH, fwd @ R_SH, L_HIP, R_HIP)
    assert t["torso_pitch"] == A(20) and t["torso_roll"] == A(0, abs=1e-9)
    left = rot([0, 0, 1], -15)  # spine tips toward +x (person's left)
    t = torso_angles(left @ L_SH, left @ R_SH, L_HIP, R_HIP)
    assert t["torso_roll"] == A(15)
    tw = rot(UP, 30)
    t = torso_angles(tw @ L_SH, tw @ R_SH, L_HIP, R_HIP)
    assert t["torso_twist"] == A(30)  # shoulders turned toward the left


def test_torso_mediapipe_axes():
    # y down: shoulders above hips means smaller y
    t = torso_angles([0.2, -0.5, -0.1], [-0.2, -0.5, -0.1], [0.1, 0, 0], [-0.1, 0, 0], world_up=(0, -1, 0))
    assert t["torso_pitch"] != 0 and t["torso_roll"] == A(0)


def _head(R_head, offset=0.0):
    ears_mid = np.array([0, 0.75, 0])
    le = ears_mid + R_head @ np.array([0.08, 0, 0])
    re = ears_mid + R_head @ np.array([-0.08, 0, 0])
    nose = ears_mid + R_head @ np.array([0, 0, 0.1])
    R = torso_frame(L_SH, R_SH, L_HIP, R_HIP)
    return head_angles(nose, le, re, R, nod_offset=offset)


def test_head_straight_nod_tilt_turn():
    h = _head(np.eye(3))
    assert h["head_pitch"] == A(0) and h["head_roll"] == A(0) and h["head_yaw"] == A(0)
    assert _head(np.eye(3), offset=15)["head_pitch"] == A(-15)
    assert _head(rot([1, 0, 0], 25))["head_pitch"] == A(25)    # chin down
    assert _head(rot([0, 1, 0], 30))["head_yaw"] == A(30)      # nose toward +x = looking left
    assert _head(rot([0, 0, 1], -20))["head_roll"] == A(20)    # left ear drops


def test_platform_mix_levels_and_tilts():
    s1 = JointMap("s1", 6, (0, 1), (0, 90), 45, mix={"head_pitch": -1.0})
    s2 = JointMap("s2", 7, (0, 1), (0, 90), 45, mix={"head_pitch": 0.5, "head_roll": -0.87})
    s3 = JointMap("s3", 8, (0, 1), (0, 90), 45, mix={"head_pitch": 0.5, "head_roll": 0.87})
    level = {"head_pitch": 0, "head_roll": 0}
    assert [s.to_servo(level) for s in (s1, s2, s3)] == [45, 45, 45]
    nod = {"head_pitch": 20, "head_roll": 0}
    assert [s.to_servo(nod) for s in (s1, s2, s3)] == [25, 55, 55]  # front down, back up
    tilt = {"head_pitch": 0, "head_roll": 20}
    assert s1.to_servo(tilt) == 45 and s2.to_servo(tilt) < 45 < s3.to_servo(tilt)


def test_mediapipe_whole_body():
    from arm_mimic.pose_mediapipe import L_EAR, NOSE, R_EAR, angles_from_landmarks
    from tests.test_leg import _landmarks
    w, vis = _landmarks()
    # MediaPipe axes: x = person's left (facing camera), y = down, z = away from camera
    w[L_EAR], w[R_EAR], w[NOSE] = [0.08, -0.7, 0], [-0.08, -0.7, 0], [0, -0.7, -0.1]
    a = angles_from_landmarks(w, vis, "right", limbs=("arm", "leg", "torso", "head"))
    assert a["torso_pitch"] == A(0) and a["torso_roll"] == A(0) and a["torso_twist"] == A(0)
    assert a["head_pitch"] == A(-15) and a["head_roll"] == A(0) and a["head_yaw"] == A(0)
    vis[NOSE] = 0.1
    with pytest.raises(ValueError, match="head"):
        angles_from_landmarks(w, vis, "right", limbs=("head",))
