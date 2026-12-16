"""Single-image 3D pose with MediaPipe Pose Landmarker."""
from __future__ import annotations

import os
import urllib.request

import numpy as np

from .kinematics import (ANGLES, HEAD_ANGLES, LEG_ANGLES, TORSO_ANGLES, arm_angles, head_angles, leg_angles,
                         limb_of, pelvis_frame, torso_angles, torso_frame)

MODEL_URLS = {
    v: f"https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_{v}/float16/latest/pose_landmarker_{v}.task"
    for v in ("lite", "full", "heavy")
}
# MediaPipe landmark indices (anatomical left/right of the person)
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 11, 12, 13, 14, 15, 16
L_PINKY, R_PINKY, L_INDEX, R_INDEX = 17, 18, 19, 20
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 25, 26, 27, 28
L_HEEL, R_HEEL, L_TOE, R_TOE = 29, 30, 31, 32  # MediaPipe calls the toe point "foot index"
NOSE, L_EAR, R_EAR = 0, 7, 8
HEAD_IDS = (NOSE, L_EAR, R_EAR)
TORSO_IDS = (L_SH, R_SH, L_HIP, R_HIP)


def arm_ids(side):
    """Shoulder, elbow, wrist landmark ids for ``side``."""
    return (L_SH, L_EL, L_WR) if side == "left" else (R_SH, R_EL, R_WR)


def leg_ids(side):
    """Hip, knee, ankle landmark ids for ``side``."""
    return (L_HIP, L_KNEE, L_ANKLE) if side == "left" else (R_HIP, R_KNEE, R_ANKLE)


def foot_ids(side):
    """Heel and toe landmark ids for ``side``."""
    return (L_HEEL, L_TOE) if side == "left" else (R_HEEL, R_TOE)


def tracked_ids(side, limbs=("arm",)):
    """Landmarks that must be in view to copy ``limbs`` on ``side``."""
    ids = ()
    if "arm" in limbs:
        ids += arm_ids(side)
    if "leg" in limbs:
        ids += leg_ids(side)
    if "torso" in limbs:
        ids += tuple(i for i in TORSO_IDS if i not in ids)
    if "head" in limbs:
        ids += HEAD_IDS
    return ids


def ensure_model(variant="heavy", cache_dir="~/.cache/arm_mimic"):
    cache_dir = os.path.expanduser(cache_dir)
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"pose_landmarker_{variant}.task")
    if not os.path.exists(path):
        print(f"Downloading MediaPipe {variant} pose model...")
        urllib.request.urlretrieve(MODEL_URLS[variant], path)
    return path


class PoseEstimator:
    def __init__(self, variant="heavy", model_path=None, video=False):
        import mediapipe as mp
        vision = mp.tasks.vision
        opts = vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=model_path or ensure_model(variant)),
            running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.5,
        )
        self._mp = mp
        self._lm = vision.PoseLandmarker.create_from_options(opts)

        self._video = video
        self._last_ts = -1

    def detect(self, bgr, timestamp_ms=None):
        """Returns (world_xyz[33,3], visibility[33], image_xy[33,2] in pixels) or None.
        In video mode pass increasing ``timestamp_ms``."""
        import cv2
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        if self._video:
            ts = max(int(timestamp_ms), self._last_ts + 1)
            self._last_ts = ts
            res = self._lm.detect_for_video(img, ts)
        else:
            res = self._lm.detect(img)
        if not res.pose_world_landmarks:
            return None
        world = np.array([[p.x, p.y, p.z] for p in res.pose_world_landmarks[0]])
        vis = np.array([p.visibility if p.visibility is not None else 1.0 for p in res.pose_landmarks[0]])
        h, w = bgr.shape[:2]
        img_xy = np.array([[p.x * w, p.y * h] for p in res.pose_landmarks[0]])
        return world, vis, img_xy

    def close(self):
        self._lm.close()


FACE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                  "face_landmarker/float16/latest/face_landmarker.task")


def ensure_face_model(cache_dir="~/.cache/arm_mimic"):
    cache_dir = os.path.expanduser(cache_dir)
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, "face_landmarker.task")
    if not os.path.exists(path):
        print("Downloading MediaPipe face model...")
        urllib.request.urlretrieve(FACE_MODEL_URL, path)
    return path


class FaceHeadPose:
    """Head nod / tilt / turn from MediaPipe Face Landmarker's face transform.
    The body model's nose and ears barely move when you nod or tilt, so its
    head angles hardly changed; the face model tracks the head itself."""

    def __init__(self, video=False, model_path=None):
        import mediapipe as mp
        v = mp.tasks.vision
        opts = v.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=model_path or ensure_face_model()),
            running_mode=v.RunningMode.VIDEO if video else v.RunningMode.IMAGE,
            num_faces=1, output_facial_transformation_matrixes=True)
        self._mp, self._video, self._last_ts = mp, video, -1
        self._fl = v.FaceLandmarker.create_from_options(opts)

    def angles(self, bgr, timestamp_ms=None):
        """{'head_pitch', 'head_roll', 'head_yaw'} in degrees, or None if no face.
        Same signs as kinematics.py: pitch + = chin down, roll + = left ear
        toward the left shoulder, yaw + = looking to the person's left.
        ``bgr`` is the frame as captured (not mirrored)."""
        import math
        import cv2
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        if self._video:
            ts = max(int(timestamp_ms), self._last_ts + 1)
            self._last_ts = ts
            res = self._fl.detect_for_video(img, ts)
        else:
            res = self._fl.detect(img)
        if not res.facial_transformation_matrixes:
            return None
        R = np.asarray(res.facial_transformation_matrixes[0])[:3, :3]
        fwd, up = R @ (0.0, 0.0, 1.0), R @ (0.0, 1.0, 0.0)   # camera: x right, y up, z toward the camera
        return {"head_yaw": math.degrees(math.atan2(fwd[0], fwd[2])),
                "head_pitch": math.degrees(math.atan2(-fwd[1], math.hypot(fwd[0], fwd[2]))),
                "head_roll": math.degrees(math.atan2(up[0], up[1]))}

    def close(self):
        self._fl.close()


def angles_from_landmarks(world, vis, side="right", min_vis=0.5, prev_flexion=None,
                          limbs=("arm",), prev_hip_flexion=None):
    """Joint angles for the ``side`` arm and/or leg, and the torso and head,
    from MediaPipe world landmarks.

    ``limbs`` says which parts must be measured ("arm", "leg", "torso",
    "head"); a ValueError says which one isn't clearly visible. Angles of a
    part not asked for are None.

    MediaPipe world coords: x = image right, y = down, z = away from camera,
    so "up" is -y when the hips (or shoulders, for the leg) aren't visible.
    """
    seen = lambda *ids: all(vis[i] >= min_vis for i in ids)
    out = dict.fromkeys(ANGLES + LEG_ANGLES + TORSO_ANGLES + HEAD_ANGLES)
    if "arm" in limbs:
        sh, el, wr = arm_ids(side)
        for i in (L_SH, R_SH, sh, el, wr):
            if vis[i] < min_vis:
                raise ValueError(f"The {side} arm isn't clearly visible (landmark {i} visibility {vis[i]:.2f}).")
        hips_ok = seen(L_HIP, R_HIP)
        R = torso_frame(world[L_SH], world[R_SH],
                        world[L_HIP] if hips_ok else None, world[R_HIP] if hips_ok else None,
                        fallback_up=(0, -1, 0))
        pinky, index = (L_PINKY, L_INDEX) if side == "left" else (R_PINKY, R_INDEX)
        hand_ok = seen(pinky, index)
        out.update(arm_angles(world[sh], world[el], world[wr], R, side,
                              index=world[index] if hand_ok else None,
                              pinky=world[pinky] if hand_ok else None, prev_flexion=prev_flexion))
    if "leg" in limbs:
        hp, kn, an = leg_ids(side)
        for i in (L_HIP, R_HIP, hp, kn, an):
            if vis[i] < min_vis:
                raise ValueError(f"The {side} leg isn't clearly visible (landmark {i} visibility {vis[i]:.2f}).")
        sh_ok = seen(L_SH, R_SH)
        R = pelvis_frame(world[L_HIP], world[R_HIP],
                         world[L_SH] if sh_ok else None, world[R_SH] if sh_ok else None,
                         fallback_up=(0, -1, 0))
        heel, toe = foot_ids(side)
        foot_ok = seen(heel, toe)
        out.update(leg_angles(world[hp], world[kn], world[an], R, side,
                              heel=world[heel] if foot_ok else None,
                              toe=world[toe] if foot_ok else None, prev_flexion=prev_hip_flexion))
    if "torso" in limbs:
        for i in TORSO_IDS:
            if vis[i] < min_vis:
                raise ValueError(f"The torso isn't clearly visible (landmark {i} visibility {vis[i]:.2f}).")
        out.update(torso_angles(world[L_SH], world[R_SH], world[L_HIP], world[R_HIP], world_up=(0, -1, 0)))
    if "head" in limbs:
        for i in HEAD_IDS:
            if vis[i] < min_vis:
                raise ValueError(f"The head isn't clearly visible (landmark {i} visibility {vis[i]:.2f}).")
        # Measured against the camera (level, facing you), not the shoulders or
        # hips: close to the camera those are cut off at the frame's edge and
        # MediaPipe guesses them, which tipped the nod and tilt by 15-25 deg.
        # World x = image right = the person's left when facing the camera.
        R = torso_frame((1.0, 0.0, 0.0), (0.0, 0.0, 0.0), fallback_up=(0, -1, 0))
        out.update(head_angles(world[NOSE], world[L_EAR], world[R_EAR], R))
    return out


def median_angles(samples):
    """Per-angle median over several frames' angle dicts (ignoring None)."""
    out = {}
    for k in samples[0]:
        vals = [d[k] for d in samples if d.get(k) is not None]
        out[k] = float(np.median(vals)) if vals else None
    return out


def draw(bgr, img_xy, side="right", angles=None, limbs=("arm", "leg", "torso", "head")):
    import cv2
    out = bgr.copy()
    chains = []
    if "arm" in limbs:
        chains.append(arm_ids(side))
    if "leg" in limbs:
        chains.append(leg_ids(side) + (foot_ids(side)[1],))
    if "torso" in limbs:
        chains.append((L_SH, R_SH, R_HIP, L_HIP, L_SH))
    if "head" in limbs:
        chains.append((L_EAR, NOSE, R_EAR))
    for chain in chains:
        pts = [tuple(int(v) for v in img_xy[i]) for i in chain]
        cols = [(0, 200, 255), (0, 255, 120), (255, 160, 0), (200, 120, 255)]
        for k in range(len(pts) - 1):
            cv2.line(out, pts[k], pts[k + 1], cols[k], 4)
        for p in pts:
            cv2.circle(out, p, 7, (255, 255, 255), -1)
    if angles:
        y = 30
        for k, v in angles.items():
            if k in ("shoulder_yaw", "shoulder_pitch"):
                continue
            if limb_of(k) not in limbs:
                continue
            txt = f"{k}: {'--' if v is None else f'{v:.0f} deg'}"
            cv2.putText(out, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(out, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            y += 28
    return out
