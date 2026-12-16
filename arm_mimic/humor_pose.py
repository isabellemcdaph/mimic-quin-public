"""Read one frame of a HuMoR result (SMPL parameters) as joint angles.

HuMoR (Rempe et al., github.com/davrempe/humor) writes ``stage3_results.npz``
with ``root_orient`` (T,3) and ``pose_body`` (T,63) axis-angle rotations.
We only need rotations, not the SMPL mesh, so no body model download is
needed for this step: forward kinematics on SMPL's rest-pose arm directions
(T-pose, x = body left, y = up, z = forward) is enough to get arm and leg
directions.
"""
from __future__ import annotations

import numpy as np

from .kinematics import arm_angles, leg_angles

# SMPL joint ids
SPINE1, SPINE2, SPINE3 = 3, 6, 9
ARM = {"left": (13, 16, 18, 20), "right": (14, 17, 19, 21)}  # collar, shoulder, elbow, wrist
LEG = {"left": (1, 4, 7), "right": (2, 5, 8)}  # hip, knee, ankle


def rodrigues(aa):
    aa = np.asarray(aa, float)
    th = np.linalg.norm(aa)
    if th < 1e-9:
        return np.eye(3)
    k = aa / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def angles_from_smpl(root_orient, pose_body, side="right"):
    pose = np.asarray(pose_body, float).reshape(-1, 3)  # joint j -> row j-1
    rot = lambda j: rodrigues(pose[j - 1])
    chest = rodrigues(root_orient) @ rot(SPINE1) @ rot(SPINE2) @ rot(SPINE3)
    collar, shoulder, elbow, wrist = ARM[side]
    g_sh = chest @ rot(collar) @ rot(shoulder)
    g_el = g_sh @ rot(elbow)
    g_wr = g_el @ rot(wrist)
    rest = np.array([1.0 if side == "left" else -1.0, 0, 0])
    p_sh = np.zeros(3)
    p_el = p_sh + g_sh @ rest * 0.26
    p_wr = p_el + g_el @ rest * 0.25
    # T-pose: palm down, index knuckle in front of the pinky knuckle
    p_knuckles = p_wr + g_wr @ rest * 0.08
    across = g_wr @ np.array([0, 0, 0.02])
    R = chest.T  # world -> torso (chest columns are left/up/forward)
    out = arm_angles(p_sh, p_el, p_wr, R, side, index=p_knuckles + across, pinky=p_knuckles - across)

    # Leg: rest pose points straight down, foot (heel -> toe) points forward
    pelvis = rodrigues(root_orient)
    hip, knee, ankle = LEG[side]
    g_hip = pelvis @ rot(hip)
    g_kn = g_hip @ rot(knee)
    g_an = g_kn @ rot(ankle)
    down = np.array([0, -1.0, 0])
    p_hip = np.zeros(3)
    p_kn = p_hip + g_hip @ down * 0.40
    p_an = p_kn + g_kn @ down * 0.40
    heel = p_an + g_an @ np.array([0, -0.05, -0.05])
    toe = heel + g_an @ np.array([0, 0, 0.20])
    out.update(leg_angles(p_hip, p_kn, p_an, pelvis.T, side, heel=heel, toe=toe))
    return out


def load_humor_frame(npz_path, frame=0, side="right"):
    d = np.load(npz_path)
    missing = {"root_orient", "pose_body"} - set(d.files)
    if missing:
        raise KeyError(f"{npz_path} has no {sorted(missing)}; keys are {d.files}. "
                       "Point this at HuMoR's stage3_results.npz.")
    n = d["pose_body"].shape[0]
    if not -n <= frame < n:
        raise IndexError(f"frame {frame} out of range (sequence has {n} frames)")
    return angles_from_smpl(d["root_orient"][frame], d["pose_body"][frame], side)
