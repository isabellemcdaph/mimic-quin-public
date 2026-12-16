"""Turn 3D arm and leg keypoints into joint angles (degrees).

Points are first put in a torso frame (person's left, up, forward), then the
right arm is mirrored so both arms use the same definitions:
x = outward from the body, y = up, z = forward.

Angles for a humanoid arm (shoulder flex -> shoulder abduct -> upper-arm
twist -> elbow -> forearm twist -> wrist):

  shoulder_flexion    swing forward: 0 = hanging down, 90 = straight forward,
                      180 = overhead, up to 270 = continuing over toward the
                      back; down to -90 = swung behind you.
  shoulder_abduction  raise out to the side: 0 = alongside the body,
                      90 = straight out sideways.
  upper_arm_rotation  twist of the upper arm. 0 = elbow bends forward when the
                      arm hangs down; + = hand swings in toward the belly.
  elbow               0 = straight, 90 = right angle.
  forearm_rotation    0 = thumb up with elbow bent; + = palm turns down.
  wrist               0 = hand in line with forearm; + = bends toward the palm.

Also given, for arms built as "turntable + lift" instead:
  shoulder_yaw        0 = arm out to the side, 90 = forward
  shoulder_pitch      0 = down, 90 = horizontal, 180 = overhead

Near "arm straight out to the side" (gimbal lock for the flex -> abduct
shoulder), flexion leans on ``prev_flexion`` (or 0) instead of noise.

The leg uses the same six-motor layout as the arm, in the same order
(hip like shoulder, knee like elbow, ankle like wrist). Leg points go in a
pelvis frame from :func:`pelvis_frame`; the right leg is mirrored the same way:

  hip_flexion     swing the leg forward: 0 = standing straight, 90 = thigh
                  straight forward (sitting), - = leg swung behind you.
  hip_abduction   lift the leg out to the side: 90 = straight out sideways.
  thigh_rotation  twist of the thigh. 0 = knee bends straight back;
                  + = toes turn in (so with a bent knee the foot swings out).
  knee            0 = straight, 90 = right angle.
  foot_rotation   twist of the foot about the shin: + = toes turn in.
  ankle           0 = foot at a right angle to the shin; + = toes point down.

A value is None when the pose doesn't determine it (for example, twist of a
perfectly straight arm, or yaw of an arm hanging straight down). Callers
should hold the servo where it is.
"""
from __future__ import annotations

import numpy as np

ANGLES = ("shoulder_flexion", "shoulder_abduction", "upper_arm_rotation", "elbow",
          "forearm_rotation", "wrist", "shoulder_yaw", "shoulder_pitch")
LEG_ANGLES = ("hip_flexion", "hip_abduction", "thigh_rotation", "knee", "foot_rotation", "ankle")
TORSO_ANGLES = ("torso_pitch", "torso_roll", "torso_twist")
HEAD_ANGLES = ("head_pitch", "head_roll", "head_yaw")
PARTS = ("arm", "leg", "torso", "head")


def limb_of(angle):
    """Which body part an angle belongs to: 'arm', 'leg', 'torso' or 'head'."""
    if angle in LEG_ANGLES:
        return "leg"
    if angle in TORSO_ANGLES:
        return "torso"
    if angle in HEAD_ANGLES:
        return "head"
    return "arm"


def _unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.zeros(3)


def _perp(v, axis):
    """Unit component of v perpendicular to unit vector axis (or zeros)."""
    return _unit(v - np.dot(v, axis) * axis)


def _signed(a, b, axis):
    """Signed angle from a to b around axis, degrees."""
    return float(np.degrees(np.arctan2(np.dot(np.cross(a, b), axis), np.dot(a, b))))


def _rx(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rz(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def torso_frame(l_sh, r_sh, l_hip=None, r_hip=None, fallback_up=(0, 1, 0)):
    """3x3 matrix whose rows are the torso axes (left, up, forward).

    Multiply a world vector by it to get torso coordinates. If the hips aren't
    available (common at a desk), ``fallback_up`` is used as "up".
    """
    l_sh, r_sh = np.asarray(l_sh, float), np.asarray(r_sh, float)
    x = _unit(l_sh - r_sh)
    if l_hip is not None and r_hip is not None:
        up = (l_sh + r_sh) / 2 - (np.asarray(l_hip, float) + np.asarray(r_hip, float)) / 2
    else:
        up = np.asarray(fallback_up, float)
    up = _unit(up - np.dot(up, x) * x)
    z = _unit(np.cross(x, up))
    y = np.cross(z, x)
    return np.stack([x, y, z])


def pelvis_frame(l_hip, r_hip, l_sh=None, r_sh=None, fallback_up=(0, 1, 0)):
    """Like :func:`torso_frame`, but "left" runs across the hips, which is
    what the legs swing relative to. "Up" is hips -> shoulders when given."""
    l_hip, r_hip = np.asarray(l_hip, float), np.asarray(r_hip, float)
    x = _unit(l_hip - r_hip)
    if l_sh is not None and r_sh is not None:
        up = (np.asarray(l_sh, float) + np.asarray(r_sh, float)) / 2 - (l_hip + r_hip) / 2
    else:
        up = np.asarray(fallback_up, float)
    up = _unit(up - np.dot(up, x) * x)
    z = _unit(np.cross(x, up))
    return np.stack([x, np.cross(z, x), z])


def _swing(u, prev_flexion=None):
    """Flexion and abduction (radians) of a limb pointing along unit ``u``
    (body frame, x outward), and the joint's orientation with no twist.
    u = Rx(-flex) Rz(abd) (0,-1,0) = (sin a, -cos a cos f, cos a sin f)"""
    abd = np.arcsin(np.clip(u[0], -1, 1))
    flex = np.arctan2(u[2], -u[1])
    if flex < -np.pi / 2:
        flex += 2 * np.pi  # past overhead toward the back counts as >180, not a jump to -180
    # Gimbal lock: with the limb straight out to the side, it lies along
    # motor 0's axis, so swinging forward/back barely moves it and the
    # measured flexion is mostly noise (it can flip by 180). Near there, trust
    # the previous value (or 0) more and more.
    trust = np.clip((np.cos(abd) - np.sin(np.radians(8))) / (np.sin(np.radians(35)) - np.sin(np.radians(8))), 0, 1)
    if trust < 1:
        ref = np.radians(prev_flexion) if prev_flexion is not None else 0.0
        flex = ref + trust * (flex - ref)
    return flex, abd, _rx(-flex) @ _rz(abd)


def _to_body(R, side):
    M = R.copy()
    if side == "right":
        M[0] *= -1  # mirror so x points outward for this side too
    return lambda p: M @ np.asarray(p, float)


def arm_angles(shoulder, elbow, wrist, R, side="right", index=None, pinky=None,
               min_bend=12.0, min_lift=20.0, prev_flexion=None):
    """All joint angles for one arm. ``R`` comes from :func:`torso_frame`.
    ``index``/``pinky`` are the knuckle points; without them the forearm
    rotation and wrist are None."""
    to_body = _to_body(R, side)
    sh, el, wr = to_body(shoulder), to_body(elbow), to_body(wrist)
    u = _unit(el - sh)   # upper arm
    f = _unit(wr - el)   # forearm
    out = dict.fromkeys(ANGLES)

    # Turntable + lift style
    pitch = np.degrees(np.arccos(np.clip(-u[1], -1, 1)))
    out["shoulder_pitch"] = float(pitch)
    if pitch >= min_lift:
        out["shoulder_yaw"] = float(np.degrees(np.arctan2(u[2], u[0])))

    flex, abd, R_sh = _swing(u, prev_flexion)
    out["shoulder_abduction"] = float(np.degrees(abd))
    out["shoulder_flexion"] = float(np.degrees(flex))

    elbow_deg = float(np.degrees(np.arccos(np.clip(np.dot(u, f), -1, 1))))
    out["elbow"] = elbow_deg
    bent = elbow_deg >= min_bend
    if bent:
        ref = R_sh @ np.array([0.0, 0, 1])  # where the forearm points with no twist
        out["upper_arm_rotation"] = _signed(ref, _perp(f, u), u)
    else:
        out["upper_arm_rotation"] = 0.0  # can't tell; put all the twist in the forearm

    if index is not None and pinky is not None:
        ix, pk = to_body(index), to_body(pinky)
        knuckles = _unit(ix - pk)          # pinky -> index, across the hand
        hand = _unit((ix + pk) / 2 - wr)   # wrist -> middle of knuckles
        if bent:
            fref = _perp(-u, f)  # thumb-up reference: "up" along the bent upper arm
        else:
            fref = R_sh @ np.array([0.0, 0, 1])  # hanging arm: thumb forward
            fref = _perp(fref, f)
        k_perp = _perp(knuckles, f)
        if np.linalg.norm(k_perp) > 0 and np.linalg.norm(fref) > 0:
            out["forearm_rotation"] = _signed(fref, k_perp, f)
            palm_axis = -k_perp  # rotating f about this moves it toward the palm
            out["wrist"] = _signed(f, _perp(hand, k_perp), palm_axis)
    return out


def leg_angles(hip, knee, ankle, R, side="right", heel=None, toe=None,
               min_bend=12.0, prev_flexion=None):
    """All joint angles for one leg, in the arm's motor order. ``R`` comes
    from :func:`pelvis_frame`. ``heel``/``toe`` are the foot points (MediaPipe
    heel and foot index); without them foot_rotation and ankle are None."""
    to_body = _to_body(R, side)
    hp, kn, an = to_body(hip), to_body(knee), to_body(ankle)
    u = _unit(kn - hp)   # thigh
    s = _unit(an - kn)   # shin
    out = dict.fromkeys(LEG_ANGLES)

    flex, abd, R_hip = _swing(u, prev_flexion)
    out["hip_flexion"] = float(np.degrees(flex))
    out["hip_abduction"] = float(np.degrees(abd))

    knee_deg = float(np.degrees(np.arccos(np.clip(np.dot(u, s), -1, 1))))
    out["knee"] = knee_deg
    bent = knee_deg >= min_bend
    if bent:
        ref = R_hip @ np.array([0.0, 0, -1])  # the knee bends backward, not forward like the elbow
        out["thigh_rotation"] = _signed(ref, _perp(s, u), u)
    else:
        out["thigh_rotation"] = 0.0  # can't tell; put all the twist in the foot

    if heel is not None and toe is not None:
        foot = _unit(to_body(toe) - to_body(heel))
        if bent:
            fref = _perp(u, s)  # untwisted foot points the way the thigh does
        else:
            fref = _perp(R_hip @ np.array([0.0, 0, 1]), s)  # straight leg: toes forward
        f_perp = _perp(foot, s)
        if np.linalg.norm(f_perp) > 0 and np.linalg.norm(fref) > 0:
            out["foot_rotation"] = _signed(fref, f_perp, s)
        out["ankle"] = 90.0 - float(np.degrees(np.arccos(np.clip(np.dot(s, foot), -1, 1))))
    return out


# ---------------------------------------------------------------- torso and head
# These drive the torso pivot (lean, twist) and the head platform. They are
# measured in the person's own left/right (not mirrored by ``side``), and are
# 0 when standing straight and looking straight ahead:
#
#   torso_pitch   lean forward: + = forward, - = back
#   torso_roll    lean sideways: + = toward the person's left
#   torso_twist   shoulders turned relative to the hips: + = toward the person's left
#   head_pitch    nod: + = chin down, - = looking up
#   head_roll     tilt: + = left ear toward the left shoulder
#   head_yaw      turn: + = looking to the person's left
#
# Head angles are relative to the shoulders (so leaning the whole body doesn't
# turn the head), torso angles relative to the world's "up" and the hips.

def torso_angles(l_sh, r_sh, l_hip, r_hip, world_up=(0, 1, 0)):
    """Lean and twist of the torso. ``world_up`` is "up" in the points'
    coordinates (MediaPipe: (0, -1, 0)); the camera should be roughly level."""
    l_sh, r_sh, l_hip, r_hip = (np.asarray(p, float) for p in (l_sh, r_sh, l_hip, r_hip))
    up = _unit(world_up)
    x = _perp(l_hip - r_hip, up)          # hips' left, kept level
    z = _unit(np.cross(x, up))            # forward
    spine = _unit((l_sh + r_sh) / 2 - (l_hip + r_hip) / 2)
    out = dict.fromkeys(TORSO_ANGLES)
    out["torso_pitch"] = float(np.degrees(np.arctan2(np.dot(spine, z), np.dot(spine, up))))
    out["torso_roll"] = float(np.degrees(np.arctan2(np.dot(spine, x), np.dot(spine, up))))
    sx = _perp(l_sh - r_sh, up)
    if np.linalg.norm(sx) > 0 and np.linalg.norm(x) > 0:
        out["torso_twist"] = _signed(x, sx, up)
    return out


def head_angles(nose, l_ear, r_ear, R, nod_offset=15.0):
    """Nod, tilt and turn of the head relative to the torso. ``R`` comes from
    :func:`torso_frame`. The nose sits a little below the ears even when
    looking straight ahead; ``nod_offset`` (degrees) takes that out."""
    to_body = lambda p: R @ np.asarray(p, float)
    nose, le, re = to_body(nose), to_body(l_ear), to_body(r_ear)
    hx = _unit(le - re)                   # head's left
    fwd = _perp(nose - (le + re) / 2, hx)  # head's forward (ear-midpoint -> nose)
    out = dict.fromkeys(HEAD_ANGLES)
    if np.linalg.norm(hx) == 0 or np.linalg.norm(fwd) == 0:
        return out
    X, Y, Z = np.eye(3)  # torso left, up, forward
    out["head_yaw"] = float(np.degrees(np.arctan2(np.dot(fwd, X), np.dot(fwd, Z))))
    out["head_pitch"] = float(np.degrees(np.arctan2(-np.dot(fwd, Y), np.hypot(np.dot(fwd, X), np.dot(fwd, Z))))) - nod_offset
    out["head_roll"] = float(np.degrees(np.arctan2(-np.dot(hx, Y), np.hypot(np.dot(hx, X), np.dot(hx, Z)))))
    return out
