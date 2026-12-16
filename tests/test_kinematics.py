import numpy as np
import pytest

from arm_mimic.humor_pose import angles_from_smpl
from arm_mimic.kinematics import arm_angles, torso_frame
from arm_mimic.servos import DryRunOutput, JointMap, move_to

# Torso-aligned world: x = person's left, y = up, z = forward
L_SH, R_SH = np.array([0.2, 0, 0]), np.array([-0.2, 0, 0])
L_HIP, R_HIP = np.array([0.1, -0.5, 0]), np.array([-0.1, -0.5, 0])
R = torso_frame(L_SH, R_SH, L_HIP, R_HIP)
LEFT, UP, FWD = np.eye(3)
DOWN, BACK, RIGHT = -UP, -FWD, -LEFT


def right_arm(upper, fore, hand=None, knuckles=None):
    """Build a right arm from directions. knuckles = pinky->index direction."""
    el = R_SH + 0.3 * np.asarray(upper, float)
    wr = el + 0.25 * np.asarray(fore, float)
    ix = pk = None
    if hand is not None:
        mid = wr + 0.08 * np.asarray(hand, float)
        ix, pk = mid + 0.02 * np.asarray(knuckles), mid - 0.02 * np.asarray(knuckles)
    return arm_angles(R_SH, el, wr, R, "right", index=ix, pinky=pk)


A = pytest.approx


def test_hanging_relaxed():
    a = right_arm(DOWN, DOWN, DOWN, FWD)  # thumb forward
    assert a["shoulder_flexion"] == A(0) and a["shoulder_abduction"] == A(0)
    assert a["elbow"] == A(0) and a["upper_arm_rotation"] == A(0)
    assert a["forearm_rotation"] == A(0) and a["wrist"] == A(0)
    assert a["shoulder_pitch"] == A(0) and a["shoulder_yaw"] is None


def test_reach_forward():
    a = right_arm(FWD, FWD)
    assert a["shoulder_flexion"] == A(90) and a["shoulder_abduction"] == A(0)
    assert a["shoulder_yaw"] == A(90) and a["shoulder_pitch"] == A(90)


def test_out_to_side_and_overhead():
    a = right_arm(RIGHT, RIGHT)
    assert a["shoulder_abduction"] == A(90) and a["shoulder_yaw"] == A(0)
    a = right_arm(UP, UP)
    assert a["shoulder_flexion"] == A(180) and a["shoulder_pitch"] == A(180)


def test_flexion_past_overhead_does_not_wrap():
    a = right_arm((UP + BACK) / np.sqrt(2), UP)
    assert a["shoulder_flexion"] == A(225)
    a = right_arm((DOWN + BACK) / np.sqrt(2), DOWN)
    assert a["shoulder_flexion"] == A(-45)


def test_arm_out_to_side_holds_flexion():
    # arm straight out sideways, tipped 2 deg forward: raw flexion would be ~90
    tip = np.radians(2)
    u = RIGHT * np.cos(tip) + FWD * np.sin(tip)
    a = right_arm(u, u)
    assert a["shoulder_abduction"] == A(88, abs=0.5)
    assert abs(a["shoulder_flexion"]) < 1  # held near 0, not flung to 90
    el = R_SH + 0.3 * u
    b = arm_angles(R_SH, el, el + 0.25 * u, R, "right", prev_flexion=40)
    assert b["shoulder_flexion"] == A(40, abs=1)
    # comfortably away from the side: flexion is measured normally
    c = right_arm((FWD + DOWN) / np.sqrt(2), (FWD + DOWN) / np.sqrt(2))
    assert c["shoulder_flexion"] == A(45)


def test_elbow_bent_forward_thumb_up():
    a = right_arm(DOWN, FWD, FWD, UP)
    assert a["elbow"] == A(90) and a["upper_arm_rotation"] == A(0)
    assert a["forearm_rotation"] == A(0) and a["wrist"] == A(0)


def test_upper_arm_twist_inward_is_positive():
    # elbow at side, forearm across the belly (toward the left)
    a = right_arm(DOWN, LEFT)
    assert a["elbow"] == A(90) and a["upper_arm_rotation"] == A(90)
    a = right_arm(DOWN, RIGHT)  # forearm swung outward
    assert a["upper_arm_rotation"] == A(-90)


def test_forearm_pronation_and_wrist():
    # forearm forward, palm down: thumb/index side points toward the body (left)
    a = right_arm(DOWN, FWD, FWD, LEFT)
    assert a["forearm_rotation"] == A(90)
    # palm down, hand bent down (toward the palm)
    a = right_arm(DOWN, FWD, (FWD + DOWN) / np.sqrt(2), LEFT)
    assert a["wrist"] == A(45)
    # thumb up, hand bent toward the palm (palm faces the body = left)
    a = right_arm(DOWN, FWD, (FWD + LEFT) / np.sqrt(2), UP)
    assert a["wrist"] == A(45) and a["forearm_rotation"] == A(0)


def test_left_arm_mirrors_right():
    el = L_SH + 0.3 * DOWN
    wr = el + 0.25 * RIGHT  # forearm across the belly
    a = arm_angles(L_SH, el, wr, R, "left")
    assert a["upper_arm_rotation"] == A(90)
    el = L_SH + 0.3 * LEFT
    a = arm_angles(L_SH, el, el + 0.25 * LEFT, R, "left")
    assert a["shoulder_abduction"] == A(90)


def test_mediapipe_camera_axes():
    """MediaPipe world axes: x = image right, y = down, z = away from camera.
    Person faces the camera, right arm reaching toward the camera, forearm up."""
    l_sh, r_sh = np.array([0.2, -0.5, 0]), np.array([-0.2, -0.5, 0])
    l_hip, r_hip = np.array([0.1, 0, 0]), np.array([-0.1, 0, 0])
    el = r_sh + [0, 0, -0.3]
    wr = el + [0, -0.25, 0]
    for Rm in (torso_frame(l_sh, r_sh, l_hip, r_hip), torso_frame(l_sh, r_sh, fallback_up=(0, -1, 0))):
        a = arm_angles(r_sh, el, wr, Rm, "right")
        assert a["shoulder_flexion"] == A(90) and a["elbow"] == A(90)
        assert a["shoulder_yaw"] == A(90)


def test_humor_tpose_and_body_rotation_invariance():
    pose = np.zeros(63)
    a = angles_from_smpl(np.zeros(3), pose, "right")
    assert a["shoulder_abduction"] == A(90) and a["elbow"] == A(0)
    pose[(17 - 1) * 3:(17 - 1) * 3 + 3] = [0, 0, np.pi / 2]  # right arm down
    assert angles_from_smpl(np.zeros(3), pose, "right")["shoulder_abduction"] == A(0, abs=1e-6)
    pose[(19 - 1) * 3:(19 - 1) * 3 + 3] = [0, np.pi / 2, 0]  # bend right elbow forward
    a1 = angles_from_smpl(np.zeros(3), pose, "right")
    assert a1["elbow"] == A(90) and a1["upper_arm_rotation"] == A(0, abs=1e-6)
    a2 = angles_from_smpl([0.3, 1.2, -0.4], pose, "right")
    for k in a1:
        assert (a1[k] is None and a2[k] is None) or a1[k] == A(a2[k], abs=1e-6)


def test_servo_map_clamp_and_reverse():
    j = JointMap("elbow", 2, human=(0, 150), servo=(0, 150), angle="elbow")
    e = lambda v: {"elbow": v}
    assert j.to_servo(e(75)) == 75 and j.to_servo(e(200)) == 150 and j.to_servo(e(-10)) == 0
    assert j.to_servo({}) is None
    r = JointMap("w", 3, human=(-80, 80), servo=(170, 10), angle="wrist")
    assert r.to_servo({"wrist": -80}) == 170 and r.to_servo({"wrist": 80}) == 10


def test_gear_ratio_and_differential():
    g = JointMap("lift", 1, (0, 1), servo=(0, 180), neutral=20, mix={"shoulder_abduction": 2.0})
    assert g.to_servo({"shoulder_abduction": 30}) == 80
    assert g.to_servo({"shoulder_abduction": 100}) == 180  # clamped
    # differential: same direction = flex, opposite = abduct
    a = JointMap("A", 0, (0, 1), servo=(0, 180), neutral=90, mix={"shoulder_flexion": 1.5, "shoulder_abduction": 1.5})
    b = JointMap("B", 1, (0, 1), servo=(0, 180), neutral=90, mix={"shoulder_flexion": 1.5, "shoulder_abduction": -1.5})
    h = {"shoulder_flexion": 20, "shoulder_abduction": 10}
    assert a.to_servo(h) == 135 and b.to_servo(h) == 105
    assert a.to_servo({"shoulder_flexion": 20}) is None  # partial data: hold


def test_move_to_reaches_target_with_whole_degrees():
    joints = [JointMap("a", 0, (0, 180), (0, 180)), JointMap("b", 1, (0, 180), (20, 160))]
    sent = []

    class Rec(DryRunOutput):
        def write(self, cmd):
            sent.append(cmd)
    final = move_to(Rec(joints), joints, {"a": 90, "b": 90}, {"a": 100, "b": 200}, speed_dps=1000, rate_hz=1000)
    assert final == {"a": 100, "b": 160}
    last = {}
    for c in sent:
        last.update(c)
        assert all(isinstance(v, int) for v in c.values())
    assert last == {0: 100, 1: 160}
