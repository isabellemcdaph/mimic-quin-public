"""Leg tracking, the motor layout and one-motor-at-a-time motion."""
import os

import numpy as np
import pytest

from arm_mimic.humor_pose import angles_from_smpl
from arm_mimic.kinematics import LEG_ANGLES, leg_angles, pelvis_frame
from arm_mimic.pose_mediapipe import (L_ANKLE, L_HEEL, L_HIP, L_KNEE, L_SH, L_TOE, R_ANKLE, R_HEEL, R_HIP,
                                      R_KNEE, R_SH, R_TOE, angles_from_landmarks)
from arm_mimic.robot import Robot
from arm_mimic.servos import DryRunOutput, JointMap, board_of, load_config, move_to

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(HERE, "..", "config.yaml")

# Torso-aligned world: x = person's left, y = up, z = forward
L_HP, R_HP = np.array([0.1, 0, 0]), np.array([-0.1, 0, 0])
L_SHO, R_SHO = np.array([0.2, 0.5, 0]), np.array([-0.2, 0.5, 0])
R = pelvis_frame(L_HP, R_HP, L_SHO, R_SHO)
LEFT, UP, FWD = np.eye(3)
DOWN, BACK, RIGHT = -UP, -FWD, -LEFT
A = pytest.approx
n = lambda v: np.asarray(v, float) / np.linalg.norm(v)


def right_leg(thigh, shin, foot=None, side="right"):
    """Build a leg from directions. foot = heel -> toe direction."""
    hip = R_HP if side == "right" else L_HP
    kn = hip + 0.4 * np.asarray(thigh, float)
    an = kn + 0.4 * np.asarray(shin, float)
    heel = toe = None
    if foot is not None:
        heel = an + 0.05 * DOWN
        toe = heel + 0.2 * np.asarray(foot, float)
    return leg_angles(hip, kn, an, R, side, heel=heel, toe=toe)


def test_standing_straight_is_all_zero():
    a = right_leg(DOWN, DOWN, FWD)
    for k in LEG_ANGLES:
        assert a[k] == A(0, abs=1e-6), k


def test_sitting():
    a = right_leg(FWD, DOWN, FWD)  # thigh forward, shin down, foot flat
    assert a["hip_flexion"] == A(90) and a["hip_abduction"] == A(0)
    assert a["knee"] == A(90) and a["thigh_rotation"] == A(0)
    assert a["ankle"] == A(0) and a["foot_rotation"] == A(0)


def test_leg_behind_and_out_to_side():
    a = right_leg(n(DOWN + BACK * np.tan(np.radians(30))), n(DOWN + BACK * np.tan(np.radians(30))))
    assert a["hip_flexion"] == A(-30) and a["knee"] == A(0)
    a = right_leg(RIGHT, RIGHT)
    assert a["hip_abduction"] == A(90)


def test_knee_bend_and_thigh_twist():
    a = right_leg(DOWN, BACK, DOWN)  # kneel-style bend: shin straight back, foot pointing down
    assert a["knee"] == A(90) and a["thigh_rotation"] == A(0)
    assert a["ankle"] == A(0) and a["foot_rotation"] == A(0)
    # toes turned in -> with a bent knee the foot swings out (to the right for the right leg)
    a = right_leg(DOWN, RIGHT)
    assert a["thigh_rotation"] == A(90)
    a = right_leg(DOWN, LEFT)
    assert a["thigh_rotation"] == A(-90)


def test_ankle_and_foot_twist():
    a = right_leg(DOWN, DOWN, n(FWD + DOWN))  # toes pointed 45 down
    assert a["ankle"] == A(45) and a["foot_rotation"] == A(0)
    a = right_leg(DOWN, DOWN, n(FWD + UP))  # toes pulled up
    assert a["ankle"] == A(-45)
    a = right_leg(DOWN, DOWN, n(FWD + LEFT))  # right foot's toes turned in (toward the left)
    assert a["foot_rotation"] == A(45)
    assert right_leg(DOWN, DOWN)["ankle"] is None  # no foot points


def test_left_leg_mirrors_right():
    a = right_leg(DOWN, DOWN, n(FWD + RIGHT), side="left")  # left foot's toes in = toward the right
    assert a["foot_rotation"] == A(45)
    a = right_leg(LEFT, LEFT, side="left")
    assert a["hip_abduction"] == A(90)


def _landmarks():
    """Person standing facing the camera in MediaPipe world axes
    (x = image right = person's left, y = down, z = away from camera)."""
    w = np.zeros((33, 3))
    vis = np.ones(33)
    w[L_SH], w[R_SH] = [0.2, -0.5, 0], [-0.2, -0.5, 0]
    w[13], w[14] = [0.2, -0.2, 0], [-0.2, -0.2, 0]   # elbows
    w[15], w[16] = [0.2, 0.05, 0], [-0.2, 0.05, 0]   # wrists
    w[L_HIP], w[R_HIP] = [0.1, 0, 0], [-0.1, 0, 0]
    # right leg: thigh forward (toward the camera = -z), shin down, foot flat forward
    w[R_KNEE] = w[R_HIP] + [0, 0, -0.4]
    w[R_ANKLE] = w[R_KNEE] + [0, 0.4, 0]
    w[R_HEEL] = w[R_ANKLE] + [0, 0.05, 0.03]
    w[R_TOE] = w[R_HEEL] + [0, 0, -0.2]
    w[L_KNEE], w[L_ANKLE] = w[L_HIP] + [0, 0.4, 0], w[L_HIP] + [0, 0.8, 0]
    w[L_HEEL], w[L_TOE] = w[L_ANKLE] + [0, 0.05, 0.03], w[L_ANKLE] + [0, 0.05, -0.17]
    return w, vis


def test_mediapipe_leg_and_limbs():
    w, vis = _landmarks()
    a = angles_from_landmarks(w, vis, "right", limbs=("arm", "leg"))
    assert a["hip_flexion"] == A(90) and a["knee"] == A(90)
    assert a["ankle"] == A(0, abs=1e-6) and a["foot_rotation"] == A(0, abs=1e-6)
    assert a["shoulder_flexion"] == A(0) and a["elbow"] == A(0)
    b = angles_from_landmarks(w, vis, "left", limbs=("leg",))
    assert b["hip_flexion"] == A(0) and b["knee"] == A(0) and b["elbow"] is None
    vis[R_ANKLE] = 0.1
    with pytest.raises(ValueError, match="right leg"):
        angles_from_landmarks(w, vis, "right", limbs=("arm", "leg"))
    assert angles_from_landmarks(w, vis, "right", limbs=("arm",))["knee"] is None  # arm only: leg not needed


def test_humor_leg():
    pose = np.zeros(63)
    a = angles_from_smpl(np.zeros(3), pose, "left")
    for k in LEG_ANGLES:
        assert a[k] == A(0, abs=1e-6), k
    pose[(5 - 1) * 3:(5 - 1) * 3 + 3] = [np.pi / 2, 0, 0]  # bend right knee (shin swings back)
    a1 = angles_from_smpl(np.zeros(3), pose, "right")
    assert a1["knee"] == A(90) and a1["thigh_rotation"] == A(0, abs=1e-6) and a1["ankle"] == A(0, abs=1e-6)
    a2 = angles_from_smpl([0.3, 1.2, -0.4], pose, "right")  # whole body turned: same angles
    for k in LEG_ANGLES:
        assert a1[k] == A(a2[k], abs=1e-6)


# ------------------------------------------------------------------ hardware side
def test_config_has_arm_leg_and_head_on_one_board():
    cfg, joints = load_config(CONFIG)
    names = [j.name for j in joints]
    assert names[:6] == ["shoulder_rotate", "shoulder_lift", "arm_rotate", "elbow_bend",
                         "lower_arm_rotate", "wrist_bend"]
    assert names[6:12] == ["hip_rotate", "hip_lift", "leg_rotate", "knee_bend", "lower_leg_rotate", "ankle_bend"]
    assert [j.channel for j in joints[12:]] == [6, 7, 8]  # head platform
    assert len(joints) == 15 and not cfg.get("reserved")
    assert [board_of(j.channel) for j in joints[6:12]] == [(0, k) for k in (12, 14, 10, 11, 9, 13)]  # as the robot is wired
    assert [board_of(j.channel) for j in joints[:6]] == [(0, k) for k in range(6)]
    assert [(b["sda"], b["scl"], b["address"]) for b in cfg["boards"]] == [("GP4", "GP5", 0x40)]


def _write(tmp_path, text):
    p = tmp_path / "c.yaml"
    p.write_text(text)
    return str(p)


def test_config_rejects_reserved_duplicate_and_missing_board(tmp_path):
    base = "boards: [{sda: GP4}, {sda: GP6}]\nreserved: {head: [6]}\njoints:\n"
    with pytest.raises(ValueError, match="reserved for the head"):
        load_config(_write(tmp_path, base + "  a: {channel: 6, angle: knee, human: [0, 1]}\n"))
    with pytest.raises(ValueError, match="already used"):
        load_config(_write(tmp_path, base + "  a: {channel: 1, angle: knee, human: [0, 1]}\n"
                                            "  b: {channel: 1, angle: elbow, human: [0, 1]}\n"))
    with pytest.raises(ValueError, match="0-15"):
        load_config(_write(tmp_path, "boards: [{sda: GP4}]\njoints:\n  a: {channel: 16, angle: knee, human: [0, 1]}\n"))


def test_one_motor_at_a_time_in_listed_order():
    joints = [JointMap("b", 16, (0, 180), (0, 180)), JointMap("a", 0, (0, 180), (0, 180)),
              JointMap("c", 1, (0, 180), (0, 180))]
    sent, prog = [], []

    class Rec(DryRunOutput):
        def write(self, cmd):
            sent.append(cmd)
    start = {"a": 90, "b": 90, "c": 90}
    final = move_to(Rec(joints), joints, start, {"a": 100, "b": 70}, speed_dps=1000, rate_hz=1000,
                    progress=prog.append, one_at_a_time=True)
    assert final["a"] == A(100) and final["b"] == A(70) and final["c"] == 90
    assert all(len(c) == 1 for c in sent)  # never two motors in one step
    order = []
    for c in sent:
        ch = next(iter(c))
        if not order or order[-1] != ch:
            order.append(ch)
    assert order == [16, 0]  # listed order (b before a), c held so never sent
    assert sent[-1] == {0: 100} and {16: 70} in sent
    assert prog == sorted(prog) and prog[-1] == 1.0


def test_robot_dry_run_moves_arm_then_leg(tmp_path):
    r = Robot(CONFIG, dry_run=True, state_path=str(tmp_path / "s.json"))
    assert r.limbs == ("arm", "leg", "head") and r.one_at_a_time
    t = r.targets({"shoulder_flexion": 90, "elbow": 45, "hip_flexion": 90, "knee": 90})
    measured = {"shoulder_rotate", "elbow_bend", "hip_rotate", "knee_bend"}
    assert set(t) == {j.name for j in r.joints}  # missing readings (and follow: false) go to neutral
    assert all(t[j.name] == j.neutral for j in r.joints if j.name not in measured)
    assert all(t[n] != r.home_targets()[n] for n in measured)
    r.speed = 1e6
    r.move(t)
    lines = [text for _, d, text in r.log.tail(300) if d == "->"]
    motors = [int(x.replace("pulse ", "").split()[0]) for x in lines]
    assert list(dict.fromkeys(motors)) == [j.channel for j in r.joints if j.name in t]  # listed order: arm, then leg
    h1 = r._by_ch_joint[6]
    full = {"head_pitch": 10, "head_roll": 0, "head_yaw": 0}
    assert r.targets(full)["head_servo_1"] == A(h1.to_servo(full)) != A(h1.neutral)
    assert r.targets({"head_pitch": None, "head_roll": None, "head_yaw": None})["head_servo_1"] == h1.neutral
    assert r.state["knee_bend"] == A(60) and r.state["hip_rotate"] == A(225)


def test_leg_servo_pulses_and_270_degree_hip(tmp_path):
    _, joints = load_config(CONFIG)
    j = {x.name: x for x in joints}
    hip = j["hip_rotate"]
    assert hip.travel == 270 and hip.us(0) == 500 and hip.us(270) == 2500 and hip.us(135) == 1500
    assert hip.clamp(300) == 270 and hip.to_servo({"hip_flexion": 90}) == 225  # direct drive: 135 + 90
    sh = j["shoulder_rotate"]
    assert sh.to_servo({"shoulder_flexion": 0}) == 135 == sh.neutral and sh.to_servo({"shoulder_flexion": 180}) == 270
    assert sh.to_servo({"shoulder_flexion": -90}) == 45 and sh.mix is None and hip.mix is None
    assert hip.command(135) == "pulse 12 1500"
    assert j["shoulder_rotate"].travel == 270 and j["hip_lift"].travel == 180
    assert j["shoulder_rotate"].command(135) == "pulse 0 1500" and j["wrist_bend"].us(180) == 2400
    assert j["head_servo_1"].command(45) == "pulse 6 1000"
    head = j["head_servo_1"]  # only check the wiring
    assert head.channel == 6 and head.command(90) == "pulse 6 1500" and head.neck == "front"
    level = {"head_pitch": 0, "head_roll": 0, "head_yaw": 0}
    assert head.to_servo(level) == A(head.neutral)
    r = Robot(CONFIG, dry_run=True, state_path=str(tmp_path / "s.json"))
    r.speed = 1e6
    r.move({"hip_rotate": 180, "elbow_bend": 120})  # servo 180 of 270
    sent = [t for _, d, t in r.log.tail(50) if d == "->"]
    assert sent[-1].startswith("pulse 12 1833") and any(t.startswith("pulse 3 1833") for t in sent)
