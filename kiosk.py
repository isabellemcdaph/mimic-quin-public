#!/usr/bin/env python3
"""Camera screen that prompts people to strike a pose, then has the robot's arm and leg copy it.
Easiest start: double-click "Start Mannequin.command". It finds the Pico by itself.

  python kiosk.py                    # auto-finds the Pico; motors off if it isn't there
  python kiosk.py --dry-run          # never send anything to the motors
  python kiosk.py --auto             # hands-free: holding still starts the countdown

Keys:  SPACE pose   P dance moves (moves.yaml)   M motor test   B board test   D diagnose   L serial log   C reconnect
       0 save your straight pose as zero   H relax the robot   F fullscreen   Esc back   Q quit

With kid_friendly: true in config.yaml the screen has a big GO button, simple
words and no motor numbers, and only SPACE (or clicking GO), P (or DANCE!) and H do anything.
G switches to the grown-up screen with all the keys above, and back.

Relax (release) eases every motor to its rest angle and then switches the
motors off so nothing keeps straining. It happens on H, by itself when nobody
has been in view for a while (release_after_s in config.yaml), and on quit.
If this program crashes or the USB cable comes out, the Pico lets go by
itself (watchdog_ms in config.yaml).
"""
import argparse
import collections
import json
import os
import threading
import time

import cv2
import numpy as np
import yaml

from arm_mimic.kinematics import limb_of
from arm_mimic.pose_mediapipe import (L_EAR, L_HIP, L_SH, NOSE, R_EAR, R_HIP, R_SH, FaceHeadPose, PoseEstimator,
                                      angles_from_landmarks,
                                      arm_ids, foot_ids, leg_ids, median_angles, tracked_ids)
from arm_mimic.robot import Robot

WIN = "Strike a pose"
FONT = cv2.FONT_HERSHEY_DUPLEX
WHITE, BLACK = (255, 255, 255), (0, 0, 0)
ACCENT = (60, 200, 255)    # warm yellow-orange (BGR)
GOOD = (120, 220, 90)
WARN = (60, 140, 255)


# ------------------------------------------------------------------ drawing
def text(img, s, center_x, y, scale, color=WHITE, thick=2):
    (w, h), _ = cv2.getTextSize(s, FONT, scale, thick)
    x = int(center_x - w / 2) if center_x is not None else 20
    off = max(2, int(scale * 2))  # drop shadow (same thickness, so glyphs line up in every OpenCV version)
    cv2.putText(img, s, (x + off, y + off), FONT, scale, BLACK, thick + 1, cv2.LINE_AA)
    cv2.putText(img, s, (x, y), FONT, scale, color, thick, cv2.LINE_AA)
    return w, h


def shade(img, x0, y0, x1, y1, alpha=0.55):
    x0, y0 = max(x0, 0), max(y0, 0)
    roi = img[y0:y1, x0:x1]
    roi[:] = (roi * (1 - alpha)).astype(np.uint8)


def banner(img, title, sub=None, color=WHITE):
    h, w = img.shape[:2]
    s = w / 1280
    shade(img, 0, 0, w, int((150 if sub else 95) * s))
    text(img, title, w / 2, int(65 * s), 1.6 * s, color, max(2, int(3 * s)))
    if sub:
        text(img, sub, w / 2, int(125 * s), 0.9 * s, WHITE, max(1, int(2 * s)))


def footer(img, s_txt):
    h, w = img.shape[:2]
    s = w / 1280
    shade(img, 0, h - int(50 * s), w, h)
    text(img, s_txt, w / 2, h - int(17 * s), 0.7 * s, (200, 200, 200), 1)


def draw_body(img, xy, side, color, thick, limbs=("arm", "leg", "torso", "head")):
    """The tracked arm (with its hand) and leg (with its foot), plus the
    shoulder and hip lines across the body in grey, the torso outline and
    the head (ear - nose - ear)."""
    sh, el, wr = arm_ids(side)
    hp, kn, an = leg_ids(side)
    heel, toe = foot_ids(side)
    pk, ix, th = (17, 19, 21) if side == "left" else (18, 20, 22)
    other_sh, other_hp = (R_SH, R_HIP) if side == "left" else (L_SH, L_HIP)
    P = lambda i: tuple(int(v) for v in xy[i])
    small = max(2, thick // 2)
    grey = (170, 170, 170)
    segs, big, dots, greys = [], [], [], []
    if "arm" in limbs:
        segs += [(other_sh, sh, grey, small),  # across the shoulders
                 (sh, el, color, thick), (el, wr, color, thick),
                 (wr, ix, color, small), (wr, pk, color, small), (ix, pk, color, small), (wr, th, color, small)]
        big += [sh, el, wr]
        dots += [ix, pk, th]
        greys.append(other_sh)
    if "leg" in limbs:
        segs += [(other_hp, hp, grey, small),  # across the hips
                 (hp, kn, color, thick), (kn, an, color, thick),
                 (an, heel, color, small), (heel, toe, color, small), (an, toe, color, small)]
        big += [hp, kn, an]
        dots += [heel, toe]
        greys.append(other_hp)
    if "torso" in limbs:
        segs = [(L_SH, R_SH, color, small), (R_SH, R_HIP, color, small), (R_HIP, L_HIP, color, small),
                (L_HIP, L_SH, color, small)] + segs
        greys = [i for i in greys if i not in (other_sh, other_hp)]
        dots += [i for i in (other_sh, other_hp) if i not in dots]
    elif "arm" in limbs and "leg" in limbs:
        segs.insert(0, (sh, hp, grey, small))  # side of the body
    if "head" in limbs:
        segs += [(L_EAR, NOSE, color, small), (NOSE, R_EAR, color, small)]
        dots += [L_EAR, NOSE, R_EAR]
    for a, b, _, t in segs:
        cv2.line(img, P(a), P(b), BLACK, t + 6, cv2.LINE_AA)
    for a, b, c, t in segs:
        cv2.line(img, P(a), P(b), c, t, cv2.LINE_AA)
    for i in big:
        cv2.circle(img, P(i), thick, WHITE, -1, cv2.LINE_AA)
    for i in dots:
        cv2.circle(img, P(i), max(3, thick // 2), WHITE, -1, cv2.LINE_AA)
    for i in greys:
        cv2.circle(img, P(i), max(3, thick // 2), grey, -1, cv2.LINE_AA)


def joint_label(j, side):
    """The motor's name on screen. Arm and leg motors get the side they're on
    (L / R), because only one side of the robot is built (side in config.yaml)."""
    name = j.label or (f"head {j.neck}" if j.neck else j.name.replace("_", " "))
    one_sided = any(limb_of(a) in ("arm", "leg") for a in j.inputs)
    return f"{side[0].upper()} {name}" if one_sided else name


def live_panel(img, robot, human, zero=None, side="left"):
    """Live readout for each motor: the angle(s) it follows, after the
    straight-pose zero (key 0), and the servo angle a photo now would send it,
    so it matches the motor bars after a pose."""
    h, w = img.shape[:2]
    s = w / 1280
    n = max(len(robot.joints), 1)
    zero = zero or {}
    human = {k: (v - zero.get(k, 0.0) if v is not None else None) for k, v in human.items()}
    x0, y0, row = int(25 * s), int(170 * s), int(min(34, 440 / n) * s)
    shade(img, 0, y0 - int(32 * s), x0 + int(470 * s), y0 + row * n - int(8 * s))
    short = lambda a: a.split("_")[-1]  # head_pitch -> pitch
    for k, j in enumerate(robot.joints):
        vals = [human.get(a) for a in j.inputs]
        if any(v is None for v in vals):
            val = f"--  -> {j.neutral:.0f} (neutral)"
        else:
            ins = "  ".join(f"{short(a)} {v:+.0f}" for a, v in zip(j.inputs, vals)) if len(vals) > 1 \
                else f"{vals[0]:+.0f} deg"
            tgt = j.to_servo(human)
            val = ins + ("" if tgt is None else f"  -> {tgt:.0f}")
        y = y0 + k * row
        cv2.putText(img, joint_label(j, side), (x0, y), FONT, 0.6 * s, WHITE, 1, cv2.LINE_AA)
        cv2.putText(img, val, (x0 + int(175 * s), y), FONT, 0.6 * s, ACCENT, 1, cv2.LINE_AA)


def status_pill(img, robot, kid=False):
    h, w = img.shape[:2]
    s = w / 1280
    color = GOOD if robot.connected else WARN
    msg = robot.status + ("" if robot.connected or robot.dry_run else "   (grown-ups: press G)" if kid else "   (C to retry, D to diagnose)")
    (tw, th), _ = cv2.getTextSize(msg, FONT, 0.6 * s, 1)
    x, y = int(20 * s), h - int(70 * s)
    shade(img, x - int(10 * s), y - th - int(12 * s), x + tw + int(40 * s), y + int(12 * s), 0.7)
    cv2.circle(img, (x + int(8 * s), y - th // 2), int(7 * s), color, -1, cv2.LINE_AA)
    cv2.putText(img, msg, (x + int(24 * s), y), FONT, 0.6 * s, color, 1, cv2.LINE_AA)


def log_panel(img, log, n=18):
    h, w = img.shape[:2]
    s = w / 1280
    x0, y0, row = w - int(470 * s), int(170 * s), int(24 * s)
    shade(img, x0 - int(15 * s), y0 - int(40 * s), w, y0 + row * n, 0.75)
    cv2.putText(img, "Serial log   -> sent to Pico   <- Pico reply", (x0, y0 - int(15 * s)),
                FONT, 0.5 * s, WHITE, 1, cv2.LINE_AA)
    lines = log.tail(n)
    if not lines:
        cv2.putText(img, "(nothing sent yet)", (x0, y0 + row), cv2.FONT_HERSHEY_PLAIN, 1.2 * s,
                    (170, 170, 170), 1, cv2.LINE_AA)
    now = time.time()  # "12s ago": a log that isn't moving shows its age
    for k, (t, d, text) in enumerate(lines):
        col = {"->": ACCENT, "<-": GOOD}.get(d, WARN)
        cv2.putText(img, f"{now - t:5.0f}s ago {d} {text}"[:48], (x0, y0 + row * (k + 1)),
                    cv2.FONT_HERSHEY_PLAIN, 1.2 * s, col, 1, cv2.LINE_AA)


def ring(img, center, radius, frac, color):
    cv2.circle(img, center, radius, (80, 80, 80), 6, cv2.LINE_AA)
    cv2.ellipse(img, center, (radius, radius), -90, 0, 360 * frac, color, 6, cv2.LINE_AA)


def joint_panel(img, robot, target, progress, side="left"):
    h, w = img.shape[:2]
    s = w / 1280
    n = max(len(robot.joints), 1)
    x0, y0 = int(25 * s), int(170 * s)
    row = int(min(46, 440 / n) * s)
    shade(img, 0, y0 - int(35 * s), x0 + int(345 * s), y0 + row * n)
    for k, j in enumerate(robot.joints):
        y = y0 + k * row
        cv2.putText(img, joint_label(j, side), (x0, y), FONT, 0.6 * s, WHITE, 1, cv2.LINE_AA)
        bx, by, bw, bh = x0, y + int(8 * s), int(330 * s), int(10 * s)
        cv2.rectangle(img, (bx, by), (bx + bw, by + bh), (70, 70, 70), -1)
        lo, hi = sorted(j.servo)
        cur = robot.now.get(j.name, j.neutral)  # angle last sent, updated while moving
        tgt = target.get(j.name)
        fx = bx + int(bw * (cur - lo) / max(hi - lo, 1))
        cv2.rectangle(img, (bx, by), (fx, by + bh), ACCENT, -1)
        # the servo angle itself (the bar runs from the low to the high limit,
        # so a servo at its middle, e.g. 90 of 30-150, fills half the bar)
        cv2.putText(img, f"{cur:.0f}", (x0 + int(200 * s), y), FONT, 0.5 * s, ACCENT, 1, cv2.LINE_AA)
        if tgt is None:
            cv2.putText(img, "hold", (x0 + int(270 * s), y), FONT, 0.5 * s, (170, 170, 170), 1, cv2.LINE_AA)


def progress_bar(img, frac):
    h, w = img.shape[:2]
    s = w / 1280
    y = h - int(80 * s)
    cv2.rectangle(img, (int(w * 0.2), y), (int(w * 0.8), y + int(14 * s)), (70, 70, 70), -1)
    cv2.rectangle(img, (int(w * 0.2), y), (int(w * (0.2 + 0.6 * frac)), y + int(14 * s)), GOOD, -1)


def pill(img, label, cx, cy, bw, bh, color=(70, 180, 50), scale=2.0):
    """A rounded button centred on (cx, cy), in pixels at 1280 wide. Returns its box."""
    h, w = img.shape[:2]
    s = w / 1280
    bw, bh = int(bw * s), int(bh * s)
    x0, y0 = int(cx * s) - bw // 2, int(cy * s) - bh // 2
    r = bh // 2
    for grow, col in ((int(7 * s), WHITE), (0, color)):
        cv2.line(img, (x0 + r, y0 + r), (x0 + bw - r, y0 + r), col, bh + 2 * grow, cv2.LINE_AA)
    (_, th), _ = cv2.getTextSize(label, FONT, scale * s, max(2, int(5 * s)))
    text(img, label, x0 + bw / 2, y0 + bh // 2 + th // 2, scale * s, WHITE, max(2, int(scale * 2.5 * s)))
    return x0, y0, x0 + bw, y0 + bh


def go_button(img, label="GO!"):
    """Big green button, bottom middle. Returns its box (x0, y0, x1, y1)."""
    return pill(img, label, 640, img.shape[0] * 1280 / img.shape[1] - 85, 300, 110)


MOVE_COLORS = [(40, 120, 255), (230, 150, 40), (60, 60, 230), (170, 70, 200), (50, 170, 90)]


def load_moves(path):
    """{name: {key, name, speed, steps: [(pose text, wait s)]}} from moves.yaml."""
    try:
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
    except OSError:
        return {}
    out = {}
    for name, m in raw.items():
        steps = []
        for st in m.get("steps", []):
            line, _, wait = str(st).partition(" wait ")
            steps.append((line, float(wait.split()[0]) if wait.strip() else 0.0))
        out[name] = {"key": str(m.get("key", name[0]))[:1].lower(), "name": m.get("name", name),
                     "speed": float(m.get("speed", 90)), "steps": steps}
    return out


def stars(img, t):
    """A ring of bobbing, spinning stars for the well-done screen."""
    h, w = img.shape[:2]
    s = w / 1280
    cols = [(60, 200, 255), (120, 220, 90), (230, 140, 255), (255, 200, 80), (90, 120, 255)]
    for k in range(14):
        x = int((70 + 70 * (k % 2)) * s) if k < 7 else w - int((70 + 70 * (k % 2)) * s)
        y = int((210 + 70 * (k % 7) + 14 * np.sin(3 * t + k)) * s)
        a = t * 1.5 + k + np.arange(10) * np.pi / 5
        rad = np.where(np.arange(10) % 2 == 0, 30, 13) * s
        pts = np.stack([x + rad * np.sin(a), y - rad * np.cos(a)], 1).astype(np.int32)
        cv2.fillPoly(img, [pts], cols[k % len(cols)], cv2.LINE_AA)


# ------------------------------------------------------------------ app
class Kiosk:
    def __init__(self, a):
        self.a = a
        print("Looking for the Pico...")
        self.robot = Robot(a.config, port=a.port, dry_run=a.dry_run, speed=a.speed,
                           verbose=a.show_serial, strict=False)
        print(self.robot.status)
        # The motors start out limp with the limbs hanging at rest, so start the
        # first move from neutral, not from the angles saved last time (which may
        # be stale, and the first pulse would jerk the limb there).
        self.robot.state = self.robot.home_targets()
        self.robot.now = dict(self.robot.state)
        self.side = a.side or self.robot.side
        self.show_log = a.show_serial
        self.kid_friendly = bool(self.robot.cfg.get("kid_friendly", False))
        self.kid = self.kid_friendly  # G flips this to the grown-up screen and back
        self.button = None  # the GO button's box while it's on screen
        self.buttons = []  # other clickable boxes this frame: (box, key)
        self.moves_path = os.path.join(os.path.dirname(os.path.abspath(a.config)), "moves.yaml")
        self.moves, self.dancing = {}, None
        self.sel = 0  # motor test: selected motor index
        self.diag = None
        self.smooth = {}  # smoothed live angles (also gives flexion continuity)
        self.burst = []   # frames grabbed at the end of the countdown
        self.limbs = self.robot.limbs or ("arm",)
        limbs_only = [l for l in self.limbs if l in ("arm", "leg")]
        self.what = " and ".join(limbs_only) or "body"  # "arm", "leg", "arm and leg"
        self.whole_body = "head" in self.limbs or "leg" in self.limbs
        self.main_limbs = tuple(limbs_only) or self.limbs  # at least one of these must be in view
        self.seen = ()  # the parts in view right now; only these are copied
        self.photo_limbs = self.limbs  # the parts the last photo copied
        self.live = PoseEstimator(a.live_model, video=True)
        self.still = PoseEstimator(a.model)
        # head angles come from the face model (the body model's nose/ears barely move)
        self.face_live = FaceHeadPose(video=True) if "head" in self.limbs else None
        self.face_still = FaceHeadPose() if "head" in self.limbs else None
        self.cap = cv2.VideoCapture(a.camera)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        if not self.cap.isOpened():
            raise SystemExit(f"Couldn't open camera {a.camera}.")
        self.state, self.t_state = "ready", time.time()
        self.track = collections.deque()
        self.photo = self.photo_xy = self.human = self.target = None
        self.progress = 0.0
        self.worker = None
        self.stop = threading.Event()
        self.fullscreen = a.fullscreen
        self.t0 = time.time()
        self.t_seen = time.time()  # last time someone was in view (or the robot was busy)
        self.release_after = float(self.robot.cfg.get("release_after_s", 20) or 0)
        # "straight" baseline for the torso and head angles (key 0): what the
        # camera reads while you stand straight and look ahead, taken off every pose
        self.zero_path = os.path.join(os.path.dirname(os.path.abspath(a.config)), ".pose_zero.json")
        try:
            with open(self.zero_path) as f:
                self.zero = {k: float(v) for k, v in json.load(f).items()}
        except (OSError, ValueError):
            self.zero = {}

    def go(self, state):
        if state == "countdown":
            self.burst = []
        self.state, self.t_state = state, time.time()

    def elapsed(self):
        return time.time() - self.t_state

    # -------------------------------------------------------- background work
    def _visible(self, vis, xy, w, h, min_vis=0.5):
        """The body parts that are clearly in the picture. Whatever is missing
        stays at neutral, so a photo of just your arm still works."""
        def ok(limb):
            ids = set(tracked_ids(self.side, (limb,)))
            ids |= {"arm": {L_SH, R_SH}, "leg": {L_HIP, R_HIP}}.get(limb, set())
            return all(vis[i] >= min_vis and 0 <= xy[i][0] < w and 0 <= xy[i][1] < h for i in ids)
        seen = tuple(l for l in self.limbs if ok(l))
        return seen if any(l in self.main_limbs for l in seen) else ()

    def _analyze(self, frames):
        """Run the accurate model on each of the last few frames of the
        countdown and take the median angle, so one bad frame can't spoil it."""
        samples, xy, (h, w) = [], None, frames[-1].shape[:2]
        dets = [(f, d) for f, d in ((f, self.still.detect(f)) for f in frames) if d is not None]
        views = [self._visible(d[1], d[2], w, h) for _, d in dets]
        # a part counts when most of the frames show it
        limbs = tuple(l for l in self.limbs if 2 * sum(l in v for v in views) > len(views))
        prev, prev_hip = self.smooth.get("shoulder_flexion"), self.smooth.get("hip_flexion")
        for f, det in dets:
            if not any(l in self.main_limbs for l in limbs):
                break
            try:
                a = angles_from_landmarks(det[0], det[1], self.side, prev_flexion=prev,
                                          limbs=limbs, prev_hip_flexion=prev_hip)
            except ValueError:
                continue
            if self.face_still is not None:
                fa = self.face_still.angles(f)
                if fa is None and self.main_limbs == ("head",):
                    continue  # neck test: no face found in this frame
                # from far away the face can be too small to read: the head stays at neutral
                a.update(fa or dict.fromkeys(("head_pitch", "head_roll", "head_yaw")))
            samples.append(a)
            xy = det[2]
        if not samples:
            self.fail_msg = ("I couldn't see your face." if self.what == "body"
                             else f"I couldn't see your {self.side} {self.what.replace(' and ', ' or ')}.")
            print("photo: no arm or leg clearly in view" if dets else "photo: nobody found")
            return self.go("retry")
        self.human = median_angles(samples)
        self.human_raw = dict(self.human)  # before the zero, for key 0
        for k, z in self.zero.items():
            if self.human.get(k) is not None:
                self.human[k] -= z
        xy = xy.copy()
        xy[:, 0] = w - 1 - xy[:, 0]  # mirrored like the preview
        self.photo_xy = xy
        self.photo_limbs = limbs
        print("copying:", ", ".join(limbs))
        self.target = self.robot.targets(self.human)
        self.progress = 0.0
        self.go("moving")
        # what the camera measured and what each motor is told, so you can see
        # whether a small move comes from the camera or from the motors
        print("pose:", ", ".join(f"{k} {v:+.0f}" for k, v in sorted(self.human.items())
                                 if v is not None and any(k in j.inputs for j in self.robot.joints)))
        print("  motors:", ", ".join(f"{n} {v:.0f}" for n, v in self.target.items()))
        # paste this line back with:  python kiosk.py --pose "POSE ..."
        print(self.robot.pose_string(self.target), flush=True)
        try:
            if self.robot.cfg.get("neutral_between_poses"):
                # back to the rest pose first, so every pose starts from the same
                # place (also right after start-up), with a short stop there
                self.robot.move(self.robot.home_targets(), progress=lambda p: self._set_progress(p / 2),
                                stop=self.stop)
                if self.stop.is_set():
                    return
                print("  (back at center)")
                time.sleep(0.5)
                self.robot.move(self.target, progress=lambda p: self._set_progress(0.5 + p / 2), stop=self.stop)
            else:
                self.robot.move(self.target, progress=self._set_progress, stop=self.stop)
        except Exception:  # noqa: BLE001
            self.fail_msg = "Lost the connection to the Pico."
            return self.go("retry")
        if not self.stop.is_set():
            self.go("done")

    ZERO_ANGLES = ("head_pitch", "head_roll", "head_yaw", "torso_pitch", "torso_roll", "torso_twist")

    def _set_zero(self):
        """Key 0: stand straight, look straight at the camera, press 0. The torso
        and head angles the camera reads right now become the new zero."""
        # Prefer the last photo: it's measured exactly the way every pose is
        # (same model, several frames), so its offset is the one to take out.
        raw = getattr(self, "human_raw", None) if self.state == "done" else None
        src = raw or self.smooth
        got = {k: src[k] for k in self.ZERO_ANGLES if src.get(k) is not None}
        if not got:
            print("zero: nobody in view, nothing saved")
            self.note = ("Can't see you: nothing saved", time.time())
            return
        self.zero = got
        with open(self.zero_path, "w") as f:
            json.dump(got, f, indent=1)
        print("zero saved:", ", ".join(f"{k} {v:+.0f}" for k, v in got.items()))
        self.note = ("Straight pose saved as zero" + (" (from the last photo)" if raw else ""), time.time())
        if raw and not self.busy():  # that photo is now "straight": go there
            self.target = self.robot.home_targets()
            self.run_bg(self.robot.move, self.target)
        self.robot.log.add("--", "straight pose saved as zero")

    def _set_progress(self, p):
        self.progress = p

    def start_pose(self, text):
        """Move to a pose line printed after an earlier photo."""
        self.target = self.robot.parse_pose(text)
        self.photo = np.zeros((720, 1280, 3), np.uint8)
        self.photo_xy, self.photo_limbs = np.zeros((33, 2)), ()
        self.progress = 0.0
        self.go("moving")
        self.run_bg(self._play_pose)

    def _play_pose(self):
        print("playing", self.robot.pose_string(self.target))
        try:
            self.robot.move(self.target, progress=self._set_progress, stop=self.stop)
        except Exception:  # noqa: BLE001
            self.fail_msg = "Lost the connection to the Pico."
            return self.go("retry")
        if not self.stop.is_set():
            self.go("done")

    def open_moves(self):
        try:
            self.moves = load_moves(self.moves_path)
            for m in self.moves.values():  # check every line now, not halfway through a dance
                m["targets"] = [(self.robot.parse_pose(line), wait) for line, wait in m["steps"]]
            self.moves_note = "" if self.moves else f"No moves in {os.path.basename(self.moves_path)} yet."
        except (ValueError, yaml.YAMLError) as e:
            self.moves, self.moves_note = {}, f"moves.yaml has a mistake: {e}"
            print(self.moves_note)
        self.go("moves")

    def _dance(self, m):
        """Play a move: neutral, each step in turn (all motors together), neutral."""
        r = self.robot
        keep = r.speed, r.one_at_a_time, r.neck_speed
        r.speed, r.one_at_a_time, r.neck_speed = m["speed"], False, m["speed"]  # the move's speed, neck too
        print("dancing", m["name"])
        try:
            steps = [(r.home_targets(), 0.0)] + m["targets"] + [(r.home_targets(), 0.0)]
            for k, (target, wait) in enumerate(steps):
                if self.stop.is_set():
                    break
                self.target = {**r.state, **target}
                r.move(target, stop=self.stop)
                self.progress = (k + 1) / len(steps)
                t_end = time.time() + wait
                while time.time() < t_end and not self.stop.is_set():
                    time.sleep(0.02)
        except Exception:  # noqa: BLE001
            self.moves_note = "Lost the connection to the Pico."
        finally:
            r.speed, r.one_at_a_time, r.neck_speed = keep
            self.dancing = None
            self.t_seen = time.time()

    def play_move(self, ch):
        m = next((m for m in self.moves.values() if m["key"] == ch), None)
        if m is None or self.busy():
            return
        self.dancing, self.progress, self.moves_note = m["name"], 0.0, ""
        self.run_bg(self._dance, m)

    def _moves_screen(self, view):
        h, w = view.shape[:2]
        s = w / 1280
        if self.dancing:
            view[:] = (view * 0.35).astype(np.uint8)
            banner(view, f"{self.dancing}!", None, GOOD)
            stars(view, time.time() - self.t0)
            progress_bar(view, self.progress)
            return
        self._screen(view, "Dance moves!" if self.kid else "Moves",
                     "Pick one!" if self.kid else "Press a letter (or click)    edit moves.yaml to change them    Esc back")
        items = list(self.moves.values())
        cols = 2 if len(items) > 4 else 1
        rows = -(-len(items) // cols) if items else 1
        gap = min(120, 430 / rows)
        for i, m in enumerate(items):
            cx = 640 if cols == 1 else (400 if i % 2 == 0 else 880)
            cy = 215 + gap * (i // cols) + gap / 2
            box = pill(view, f"{m['key'].upper()}  {m['name']}", cx, cy, 520 if cols == 1 else 440,
                       min(95, gap - 18), MOVE_COLORS[i % len(MOVE_COLORS)], 1.4)
            self.buttons.append((box, ord(m["key"])))
        if getattr(self, "moves_note", ""):
            text(view, self.moves_note, w / 2, h - int(95 * s), 0.7 * s, WARN, 2)
        self.buttons.append((pill(view, "BACK", 1150, 670, 170, 70, (110, 110, 110), 1.0), 27))

    def _home(self):
        """Relax: ease to the rest pose, then motors off (Robot.release)."""
        self.target = self.robot.home_targets()
        self.progress = 0.0
        try:
            self.robot.release(stop=self.stop, progress=self._set_progress)
        except Exception:  # noqa: BLE001
            pass
        self.t_seen = time.time()
        self.go("ready")

    def _jog(self, name, angle):
        try:
            self.robot.move({name: angle})
        except Exception:  # noqa: BLE001
            pass

    def _reconnect(self):
        self.robot.status = "Connecting..."
        self.robot.connect()

    # -------------------------------------------------------- diagnose
    # -------------------------------------------------------- board test
    WIGGLE_US = (1200, 1800, 1500)

    def _wiggle_pulses(self, motor):
        """1200 / 1800 / 1500 us like the PCA9685 test sketch, but kept inside
        the joint's servo limits when the channel drives a configured joint
        (using that servo's own pulse range)."""
        j = next((j for j in self.robot.joints if j.channel == motor), None)
        if j is None:
            return self.WIGGLE_US
        lo, hi = sorted(j.servo)
        lo_us, hi_us = sorted((j.us(lo), j.us(hi)))
        return tuple(min(max(us, lo_us), hi_us) for us in self.WIGGLE_US)

    def channel_label(self, motor):
        j = next((j for j in self.robot.joints if j.channel == motor), None)
        if j is not None:
            return joint_label(j, self.side)
        for part, chans in (self.robot.cfg.get("reserved") or {}).items():
            if motor in (chans or []):
                return f"reserved: {part}"
        return "unused"

    def _board_test(self):
        """Check the board answers, then wiggle every channel one at a time and
        turn it off again (so only one servo is ever powered)."""
        from arm_mimic.servos import CHANNELS_PER_BOARD
        t = self.bt = {"found": {}, "cur": None, "done": set(), "msg": "Checking that the board answers...",
                       "finished": False}
        n_boards = len(self.robot.cfg.get("boards") or [0])
        cur = None
        try:
            if not self.robot.connected:
                t["found"] = {b: None for b in range(n_boards)}
                t["msg"] = "Motors off: showing the sweep without moving anything"
            else:
                boards = self.robot.out.boards() if hasattr(self.robot.out, "boards") else None
                if boards is None:
                    t["msg"] = "The Pico firmware is out of date. Upload firmware/motorcircuit, then press SPACE."
                    return
                t["found"] = {b: ok for b, ok in enumerate(boards.values())}
                found = [b + 1 for b, ok in t["found"].items() if ok and b < n_boards]
                t["msg"] = (f"Found board {' and '.join(map(str, found))}. Wiggling each channel in turn."
                            if found else "No board answers. Check SDA, SCL, VCC (3V3) and GND.")
            self.robot.position_known = False  # servos are left limp
            for b in range(n_boards):
                if t["found"].get(b) is False:
                    continue
                for ch in range(CHANNELS_PER_BOARD):
                    m = b * CHANNELS_PER_BOARD + ch
                    cur = t["cur"] = (b, ch)
                    for us in self._wiggle_pulses(m):
                        if self.state != "boardtest" or self.stop.is_set():
                            return
                        self.robot.raw(f"pulse {m} {us}")
                        time.sleep(0.6)
                    self.robot.raw(f"off {m}")
                    cur = None
                    t["done"].add((b, ch))
            t["msg"] = "Done. SPACE to run again. Press H afterwards to put the robot back in its neutral pose."
        except Exception as e:  # noqa: BLE001  (unplugged, etc.)
            t["msg"] = f"Lost the Pico ({e}). Press C to reconnect."
        finally:
            if cur is not None:
                try:
                    self.robot.raw(f"off {cur[0] * CHANNELS_PER_BOARD + cur[1]}")
                except Exception:  # noqa: BLE001
                    pass
            t["cur"] = None
            t["finished"] = True

    def _diagnose(self):
        from arm_mimic.servos import PicoSerialOutput, find_pico_ports
        d = self.diag = {"lines": [], "ask": None, "answer": None, "event": threading.Event(), "done": False}
        add = lambda ok, text: d["lines"].append((ok, text))

        def finish(*advice):
            for t in advice:
                add(None, t)
            d["done"] = True

        try:
            import serial  # noqa: F401
        except ImportError:
            add(False, "pyserial isn't installed")
            return finish("Run the launcher again; it installs everything.")
        pico, every = find_pico_ports()
        add(None, "Serial ports on this Mac: " + (", ".join(every) if every else "none"))
        if not pico and not self.robot.port_arg:
            add(False, "No Pico on USB")
            return finish("Check the USB cable. Some cables only charge and carry no data.",
                          "Unplug and replug the Pico, then press SPACE to run this again.")
        add(True, "Pico found on USB: " + (self.robot.port_arg or pico[0]))
        if not self.robot.connected:
            add(None, "Connecting...")
            self.robot.connect()
        if not self.robot.connected:
            add(False, self.robot.status)
            return finish("Close Arduino IDE's Serial Monitor (only one program can use the port),",
                          "then press SPACE to run this again.")
        add(True, "Port opened")
        if not isinstance(self.robot.out, PicoSerialOutput):
            return finish("Not using the Pico serial connection; nothing more to check.")
        ok, replies = self.robot.out.ping()
        if not ok:
            add(False, "The Pico isn't answering like motorcircuit.ino does"
                       + (f' (it said: "{replies[0]}")' if replies else " (no reply)"))
            return finish("Re-upload firmware/motorcircuit/motorcircuit.ino from the Arduino IDE,",
                          "close Serial Monitor, then press SPACE to run this again.")
        add(True, f'motorcircuit.ino is answering ("{replies[0]}")')
        top = max(j.channel for j in self.robot.joints)
        boards = self.robot.out.boards()
        if boards is not None:
            for name, ok in list(boards.items())[:top // 16 + 1]:  # only the boards a motor is on
                add(ok, f"PCA9685 {name} " + ("answers on I2C" if ok else "NOT found on I2C"))
                if not ok:
                    add(None, "Its motors won't move. Check SDA -> GP4, SCL -> GP5, VCC -> 3V3, GND -> GND.")
        add(None, "So the Mac -> Pico link works. Now each motor gets a small wiggle.")

        results = {}
        for j in self.robot.joints:
            if self.state != "diag":
                return
            cur = int(round(self.robot.state.get(j.name, j.neutral)))
            lo, hi = sorted(j.servo)
            a1, a2 = max(lo, cur - 15), min(hi, cur + 15)
            add(None, f"Wiggling motor {j.channel} ({joint_label(j, self.side)}): {a1} <-> {a2}")
            for ang in (a1, a2, a1, a2, cur):
                self.robot.write({j.channel: ang})
                time.sleep(0.35)
            d["answer"] = None
            d["event"].clear()
            d["ask"] = f"Did motor {j.channel} ({joint_label(j, self.side)}) move?"
            d["event"].wait()
            d["ask"] = None
            if d["answer"] is None:
                return
            results[j.channel] = d["answer"]
            add(d["answer"], f"motor {j.channel} {'moved' if d['answer'] else 'did NOT move'}")

        moved = [c for c, v in results.items() if v]
        still = [c for c, v in results.items() if not v]
        if not moved:
            add(False, "No motor moved, but the Pico is getting the commands. Check, in order:")
            finish("1. Servo power: 5-6 V into the PCA9685's green V+/GND screw terminal.",
                   "   The board's LED only means logic power. Measure V+ with a multimeter.",
                   "2. Common ground: Pico GND, PCA9685 GND and regulator GND joined.",
                   "3. I2C: SDA -> GP4, SCL -> GP5, VCC -> 3V3. Test: firmware/i2c_scan.",
                   "4. Servo plugs: brown/black wire on the GND row. Motor number = channel number.")
        elif still:
            add(None, f"Moved: {moved}.  Didn't move: {still}.")
            finish("Swap a working servo onto a dead channel. If it works there, the servo or",
                   "its plug is the problem.")
        else:
            add(True, "All motors move. The hardware is fine.")
            finish("Press Esc and strike a pose!")

    def busy(self):
        return self.worker is not None and self.worker.is_alive()

    def run_bg(self, fn, *args):
        self.worker = threading.Thread(target=fn, args=args, daemon=True)
        self.worker.start()

    # -------------------------------------------------------- per-frame logic
    def arm_status(self, det, w, h):
        """'none' | 'partial' | 'ok' and how still the arm is (0..1 of the hold time)."""
        if det is None:
            self.track.clear()
            return "none", 0.0
        _, vis, xy = det
        seen = self._visible(vis, xy, w, h)
        if seen != self.seen:
            self.track.clear()  # other points to follow: start timing again
        self.seen = seen
        if not seen:
            self.track.clear()
            return "partial", 0.0
        # Stillness: tracked points stay within 6% of the frame width of their
        # smoothed position. A few frames of tracker jitter are forgiven.
        now = time.time()
        pts = np.array([xy[i] for i in tracked_ids(self.side, seen)]) / w
        if not self.track:
            self.track.extend([now, pts, 0])  # still since, smoothed position, misses
            return "ok", 0.0
        if np.abs(pts - self.track[1]).max() > 0.06:
            self.track[2] += 1
            if self.track[2] >= 4:
                self.track.clear()
                self.track.extend([now, pts, 0])
                return "ok", 0.0
        else:
            self.track[2] = 0
            self.track[1] = 0.8 * self.track[1] + 0.2 * pts
        return "ok", min((now - self.track[0]) / self.a.hold, 1.0)

    def frame(self, raw):
        view = self._frame(raw)
        if self.state not in ("diag", "boardtest") and not (self.kid and self.robot.connected):
            status_pill(view, self.robot, self.kid)
        note = getattr(self, "note", None)
        if note and time.time() - note[1] < 3:
            h, w = view.shape[:2]
            s = w / 1280
            (tw, _), _ = cv2.getTextSize(note[0], FONT, 0.9 * s, 2)
            x, y = (w - tw) // 2, h - int(130 * s)
            shade(view, x - int(20 * s), y - int(40 * s), x + tw + int(20 * s), y + int(16 * s), 0.7)
            cv2.putText(view, note[0], (x, y), FONT, 0.9 * s, GOOD, 2, cv2.LINE_AA)
        if self.show_log and not self.kid:
            log_panel(view, self.robot.log, 12 if self.state in ("diag", "motors", "boardtest") else 18)
        return view

    def _screen(self, view, title, sub):
        view[:] = (view * 0.35).astype(np.uint8)
        banner(view, title, sub, ACCENT)

    def _frame(self, raw):
        h, w = raw.shape[:2]
        view = cv2.flip(raw, 1)
        st = self.state
        s = w / 1280
        self.button = None
        self.buttons = []

        if st == "moves":
            self._moves_screen(view)
            return view

        if st == "motors":
            self._screen(view, "Motor test", "W/S or up/down pick    type an angle + Enter    A/D: 5 deg    Z/X: 1 deg    N neutral    Esc back")
            joints = sorted(self.robot.joints, key=lambda j: j.channel)
            row = int(min(62, 350 / max(len(joints), 1)) * s)
            fs = min(0.9, max(0.45, row / s / 40))
            for k, j in enumerate(joints):
                y = int(185 * s) + k * row
                sel = k == self.sel
                col = ACCENT if sel else WHITE
                if sel:
                    shade(view, int(60 * s), y - int(row * 0.62), w - int(60 * s), y + int(row * 0.32), 0.6)
                b, c = divmod(j.channel, 16)
                cv2.putText(view, f"{j.channel:2d}  B{b + 1} ch{c:<2d}  {joint_label(j, self.side)}", (int(80 * s), y),
                            FONT, fs * s, col, 2 if sel else 1, cv2.LINE_AA)
                lo, hi = sorted(j.servo)
                cur = self.robot.state.get(j.name, j.neutral)
                bx, bw = int(540 * s), int(250 * s) if self.show_log else int(560 * s)
                cv2.rectangle(view, (bx, y - int(14 * s)), (bx + bw, y), (70, 70, 70), -1)
                tr = j.travel
                fx = bx + int(bw * cur / tr)
                cv2.rectangle(view, (bx + int(bw * lo / tr), y - int(14 * s)), (bx + int(bw * hi / tr), y),
                              (110, 110, 110), -1)
                cv2.rectangle(view, (fx - 3, y - int(22 * s)), (fx + 3, y + int(8 * s)), col, -1)
                cv2.putText(view, f"{cur:4.0f} deg", (int(420 * s), y), FONT, fs * 0.9 * s, col, 1, cv2.LINE_AA)
            # typed angle + what the Pico said about the last command
            j = joints[self.sel] if joints else None
            if j is not None:
                lo, hi = sorted(j.servo)
                b, c = divmod(j.channel, 16)
                entry = getattr(self, "entry", "")
                prompt = (f"Motor {j.channel} ({joint_label(j, self.side)}, board {b + 1} ch {c}, limits {lo:.0f}-{hi:.0f}):"
                          f"  angle {entry}_   Enter to send")
                shade(view, 0, h - int(190 * s), w, h - int(122 * s), 0.6)
                text(view, prompt, w / 2, h - int(162 * s), 0.65 * s, ACCENT, 1)
                note = getattr(self, "entry_note", "")
                reply = next((t for _, d, t in reversed(self.robot.log.tail(20)) if d in ("<-", "!!")), "")
                line = "   ".join(x for x in (note, f"Pico: {reply}" if reply and self.robot.connected else "") if x)
                if line:
                    text(view, line, w / 2, h - int(132 * s), 0.6 * s,
                         WARN if "not found" in line.lower() or "invalid" in line.lower() else WHITE, 1)
            if not self.robot.connected:
                text(view, "Motors off: nothing is reaching the robot. Press C to connect or D to diagnose.",
                     w / 2, h - int(95 * s), 0.7 * s, WARN, 1)
            return view

        if st == "boardtest":
            t = getattr(self, "bt", None) or {"found": {}, "cur": None, "done": set(), "msg": "", "finished": False}
            self._screen(view, "Board test",
                         "SPACE run again    Esc back" if t["finished"] else
                         "Each channel: 1200 -> 1800 -> 1500 us, then off.  Esc stops")
            n_boards = len(self.robot.cfg.get("boards") or [0])
            pins = ["GP4/GP5", "GP6/GP7"]
            col_w = (w - int(120 * s)) // max(n_boards, 1)
            row = int(24 * s)
            for b in range(n_boards):
                x = int(60 * s) + b * col_w
                ok = t["found"].get(b)
                state = {True: ("found", GOOD), False: ("NOT FOUND", WARN), None: ("not checked", WHITE)}[ok]
                cv2.putText(view, f"Board {b + 1} ({pins[b] if b < 2 else ''}): {state[0]}", (x, int(195 * s)),
                            FONT, 0.65 * s, state[1], 1, cv2.LINE_AA)
                for ch in range(16):
                    y = int(228 * s) + ch * row
                    m = b * 16 + ch
                    if t["cur"] == (b, ch):
                        shade(view, x - int(8 * s), y - int(18 * s), x + col_w - int(30 * s), y + int(6 * s), 0.7)
                        col, mark = ACCENT, ">>"
                    elif (b, ch) in t["done"]:
                        col, mark = GOOD, "ok"
                    else:
                        col, mark = ((120, 120, 120) if ok is False else WHITE), ""
                    cv2.putText(view, f"{mark:2s} ch {ch:2d}  motor {m:2d}  {self.channel_label(m)}", (x, y),
                                FONT, 0.5 * s, col, 1, cv2.LINE_AA)
            text(view, t["msg"], w / 2, h - int(40 * s), 0.6 * s, ACCENT if t["finished"] else WHITE, 1)
            return view

        if st == "diag":
            d = self.diag or {"lines": [], "ask": None, "done": False}
            self._screen(view, "Diagnose", "Esc back    SPACE run again" if d["done"] else "Checking each link: Mac -> Pico -> PCA9685 -> motors")
            y = int(200 * s)
            for ok, line in d["lines"][-(10 if d.get("ask") else 15):]:
                mark, col = {True: ("OK  ", GOOD), False: ("FAIL", WARN)}.get(ok, ("    ", WHITE))
                cv2.putText(view, mark, (int(70 * s), y), FONT, 0.65 * s, col, 1, cv2.LINE_AA)
                cv2.putText(view, line, (int(150 * s), y), FONT, 0.65 * s, col if ok is not None else WHITE, 1,
                            cv2.LINE_AA)
                y += int(31 * s)
            if d.get("ask"):
                shade(view, 0, h - int(150 * s), w, h - int(40 * s), 0.7)
                text(view, d["ask"], w / 2, h - int(100 * s), 1.1 * s, ACCENT, 2)
                text(view, "press Y for yes, N for no", w / 2, h - int(60 * s), 0.7 * s, WHITE, 1)
            return view

        if st in ("ready", "countdown"):
            det = self.live.detect(raw, (time.time() - self.t0) * 1000)
            status, held = self.arm_status(det, w, h)
            if det is not None:
                xy = det[2].copy()
                xy[:, 0] = w - 1 - xy[:, 0]
                draw_body(view, xy, self.side, GOOD if status == "ok" else WARN, max(4, w // 160), self.seen or self.limbs)
                if status == "ok" and not self.a.no_readout:
                    try:
                        live = angles_from_landmarks(det[0], det[1], self.side,
                                                     prev_flexion=self.smooth.get("shoulder_flexion"),
                                                     limbs=self.seen,
                                                     prev_hip_flexion=self.smooth.get("hip_flexion"))
                        if self.face_live is not None:
                            fa = self.face_live.angles(raw, (time.time() - self.t0) * 1000)
                            live.update(fa or dict.fromkeys(fa or ("head_pitch", "head_roll", "head_yaw")))
                        for k, v in live.items():
                            old_v = self.smooth.get(k)
                            self.smooth[k] = v if (v is None or old_v is None) else old_v + 0.35 * (v - old_v)
                        if not self.kid:
                            live_panel(view, self.robot, self.smooth, self.zero, self.side)
                    except ValueError:
                        pass

        if st == "ready":
            if status != "none" or self.busy():
                self.t_seen = time.time()
            elif (self.release_after and self.robot.connected and not self.robot.released
                  and time.time() - self.t_seen > self.release_after):
                self.go("homing")  # nobody around: let go of the motors
                self.run_bg(self._home)
                return view
            if self.kid:
                self._kid_ready(view, status, held)
            elif status == "none":
                banner(view, "Step into the frame!", "The robot will copy your pose" if self.what == "body"
                       else f"The robot will copy your {self.side.upper()} side")
            elif status == "partial":
                if self.what == "body":
                    banner(view, "Show me your face", "Look at the camera", WARN)
                elif self.what == "arm and leg":
                    banner(view, f"Show me your {self.side} arm or leg",
                           "Arm: both shoulders, elbow and hand.  Leg: hips down to your foot", WARN)
                elif "leg" in self.limbs:
                    banner(view, f"Show me your whole {self.side} side",
                           "Step back until you're in view from your shoulder down to your foot", WARN)
                else:
                    banner(view, f"Show me your whole {self.side} arm",
                           "Step back a little so your shoulder, elbow and hand are in view", WARN)
            else:
                how = "Hold still to start" if self.a.auto else "Press SPACE when you're ready"
                if self.what == "body":  # no arm or leg motors (the neck test): no side to name
                    title = "Strike a pose!"
                elif self.whole_body and ("head" in self.limbs or "torso" in self.limbs):
                    title = f"Strike a pose! (the robot copies your {self.side.upper()} side)"
                else:
                    title = f"Strike a pose with your {self.side.upper()} {self.what}!"
                banner(view, title, how, ACCENT)
                if self.a.auto:
                    sc = w / 1280
                    ring(view, (w // 2, h - int(130 * sc)), int(40 * sc), held, ACCENT)
                    if held >= 1.0:
                        self.go("countdown")
            if not self.kid:
                footer(view, ("G kid screen   " if self.kid_friendly else "") + "SPACE pose   P moves   0 zero   M motors   B board test   D diagnose   L log   C reconnect   H relax   F fullscreen   Q quit")

        elif st == "countdown":
            left = self.a.countdown - self.elapsed()
            if left < 0.6 and len(self.burst) < 8:
                self.burst.append(raw.copy())
            if left <= 0:
                self.photo = cv2.flip(raw, 1)
                self.go("flash")
                frames, self.burst = self.burst or [raw.copy()], []
                self.run_bg(self._analyze, frames)
            else:
                banner(view, "Freeze like a statue!" if self.kid else "Hold it...", None, ACCENT)
                n = str(int(np.ceil(left)))
                sc = 9 * w / 1280
                (tw, th), _ = cv2.getTextSize(n, FONT, sc, 18)
                cv2.putText(view, n, ((w - tw) // 2 + 8, (h + th) // 2 + 8), FONT, sc, BLACK, 18, cv2.LINE_AA)
                cv2.putText(view, n, ((w - tw) // 2, (h + th) // 2), FONT, sc, WHITE, 18, cv2.LINE_AA)

        elif st == "flash":
            view = self.photo.copy()
            a = max(0.0, 1 - self.elapsed() / 0.4)
            view = cv2.addWeighted(view, 1 - a, np.full_like(view, 255), a, 0)
            if a <= 0:
                banner(view, "Got it! Let me think..." if self.kid else "Got it! Reading your pose...", None, ACCENT)

        elif st == "retry":
            view = self.photo.copy() if self.photo is not None else view
            msg = getattr(self, "fail_msg", "Hmm, let's try that again.")
            if self.kid and "Pico" in msg:
                banner(view, "Oops! I need a grown-up's help.", None, WARN)
            elif self.kid:
                banner(view, "Oops! " + msg, "Let's try again!", WARN)
            else:
                banner(view, msg, "Let's try again!", WARN)
            if self.elapsed() > 2.5:
                self.go("ready")

        elif st in ("moving", "done", "homing"):
            if st == "homing":
                banner(view, "I'm having a little rest..." if self.kid else "Relaxing the robot...", None)
            else:
                view = self.photo.copy()
                draw_body(view, self.photo_xy, self.side, ACCENT, max(6, w // 110), self.photo_limbs)
                if st == "moving":
                    banner(view, "Watch me copy you!" if self.kid else "Watch the robot copy you!", None, ACCENT)
                else:
                    banner(view, "Ta-da! Great pose!" if self.kid else "Ta-da! Nice pose!",
                           "Who's next?" if self.kid else "SPACE for the next pose", GOOD)
                    if self.kid:
                        stars(view, time.time() - self.t0)
                        self.button = go_button(view, "AGAIN!")
                    if self.elapsed() > self.a.show_for:
                        self.go("ready")
            if not self.kid:
                joint_panel(view, self.robot, self.target or {}, None if st == "done" else self.progress, self.side)
            if st != "done":
                progress_bar(view, self.progress)

        return view

    def _kid_ready(self, view, status, held):
        """The kids' start screen: one thing to do at a time, and a big button."""
        h, w = view.shape[:2]
        s = w / 1280
        if status == "none":
            banner(view, "Hi! Come and play!", "Stand where I can see you")
        elif status == "partial":
            banner(view, "Take a step back!", "Show me your face" if self.what == "body" else
                   f"Show me your {self.side.upper()} {self.what.replace(' and ', ' or ')}", WARN)
        else:
            now = " and ".join(l for l in self.seen if l in ("arm", "leg"))  # what it can copy right now
            banner(view, "Strike a pose!" if self.what == "body" else f"Move your {self.side.upper()} {now}!",
                   "Make a pose, then hold still" if self.what == "body" else "I copy the side that's glowing", GOOD)
            if self.a.auto:
                ring(view, (w // 2, h - int(130 * s)), int(60 * s), held, ACCENT)
                if held >= 1.0:
                    self.go("countdown")
            else:
                self.button = go_button(view)
        self.buttons.append((pill(view, "DANCE!", 1110, 560, 230, 80, MOVE_COLORS[2], 1.3), ord("p")))
        cv2.putText(view, "Grown-ups: G", (w - int(150 * s), h - int(15 * s)), FONT, 0.5 * s, (200, 200, 200), 1, cv2.LINE_AA)

    def mouse(self, event, x, y, *_):
        """Clicking (or tapping) the big button is the same as SPACE."""
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for b, k in ([(self.button, ord(" "))] if self.button else []) + self.buttons:
            if b[0] <= x <= b[2] and b[1] <= y <= b[3]:
                self.key(k)
                return

    def key(self, k):
        ch = chr(k).lower() if 0 <= k < 128 else ""
        if ch == "g" and self.kid_friendly and self.state not in ("diag", "motors", "boardtest"):
            self.kid = not self.kid
            return True
        if self.state == "moves":  # the Moves screen: letters play moves, Esc goes back, H stops
            if k == 27 and not self.dancing:
                self.go("ready")
            elif ch == "h":
                if self.busy():
                    self.stop.set()
                    self.worker.join(2)
                    self.stop.clear()
                self.go("homing")
                self.run_bg(self._home)
            elif ch == "q" and not self.kid:
                return False
            elif ch == "f":
                self.fullscreen = not self.fullscreen
                cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL)
            elif ch:
                self.play_move(ch)
            return True
        if self.kid and ch not in (" ", "\r", "h", "p"):
            return True  # little hands on the keyboard: nothing else does anything
        LEFT, RIGHT = {63234, 65361, 2424832, 81}, {63235, 65363, 2555904, 83}
        UP, DOWN = {63232, 65362, 2490368}, {63233, 65364, 2621440}
        st = self.state
        if ch == "q":
            return False
        if ch == "l":
            self.show_log = not self.show_log
            return True
        if ch == "f":
            self.fullscreen = not self.fullscreen
            cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL)
            return True
        if k == 27:  # Esc: back out of a sub-screen
            if st == "diag" and self.diag is not None:
                self.diag["answer"] = None
                self.diag["event"].set()
            if st in ("diag", "motors", "boardtest"):
                self.go("ready")
            return True

        if st == "diag":
            d = self.diag
            if d and d.get("ask") and ch in ("y", "n"):
                d["answer"] = ch == "y"
                d["event"].set()
            elif d and d["done"] and ch == " " and not self.busy():
                self.run_bg(self._diagnose)
            return True

        if st == "boardtest":
            t = getattr(self, "bt", None)
            if ch == " " and t and t["finished"] and not self.busy():
                self.run_bg(self._board_test)
            return True

        if st == "motors":
            joints = sorted(self.robot.joints, key=lambda j: j.channel)
            if ch == "w" or k in UP:
                self.sel = (self.sel - 1) % len(joints)
                self.entry, self.entry_note = "", ""
                return True
            if ch == "s" or k in DOWN:
                self.sel = (self.sel + 1) % len(joints)
                self.entry, self.entry_note = "", ""
                return True
            j = joints[self.sel]
            entry = getattr(self, "entry", "")
            if ch.isdigit() and len(entry) < 3:
                self.entry = entry + ch
                return True
            if k in (8, 127):  # backspace
                self.entry = entry[:-1]
                return True
            if k in (13, 10) and entry:  # Enter: send the typed angle
                self.entry = ""
                want = int(entry)
                new = j.clamp(want)
                self.entry_note = (f"Sent {new:.0f} to motor {j.channel}" if new == want else
                                   f"{want} is outside {joint_label(j, self.side)}'s limits: sent {new:.0f} instead")
                if self.busy():
                    self.entry_note = "Still moving the last motor: press Enter again in a moment"
                    self.entry = entry
                else:
                    self.run_bg(self._jog, j.name, new)
                return True
            cur = self.robot.state.get(j.name, j.neutral)
            step = {"a": -5, "d": 5, "z": -1, "x": 1}.get(ch, -5 if k in LEFT else 5 if k in RIGHT else 0)
            if ch == "n":
                new = j.neutral
            elif step:
                new = j.clamp(cur + step)
            else:
                return True
            if not self.busy():
                self.run_bg(self._jog, j.name, new)
            return True

        if self.busy():
            return True
        if ch in (" ", "\r") and st in ("ready", "done", "retry"):
            self.track.clear()
            self.go("countdown")
        elif ch == "h":
            self.go("homing")
            self.run_bg(self._home)
        elif ch == "b":
            self.go("boardtest")
            self.run_bg(self._board_test)
        elif ch == "0" and st in ("ready", "done", "retry", "countdown"):
            self._set_zero()
        elif ch == "m":
            self.go("motors")
        elif ch == "p" and st in ("ready", "done", "retry"):
            self.open_moves()
        elif ch == "d":
            self.go("diag")
            self.run_bg(self._diagnose)
        elif ch == "c" and not self.robot.dry_run:
            self.run_bg(self._reconnect)
        return True

    def run(self):
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(WIN, self.mouse)
        if self.a.pose:  # --pose: go to a saved pose first, then carry on as usual
            self.start_pose(self.a.pose)
        if self.fullscreen:
            cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        try:
            while True:
                ok, raw = self.cap.read()
                if not ok:
                    raise SystemExit("Camera stopped sending frames.")
                cv2.imshow(WIN, self.frame(raw))
                k = cv2.waitKeyEx(1)
                if k != -1 and not self.key(k if k > 255 else k & 0xFF):
                    break
                if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                    break  # the window's close button
        finally:
            self.stop.set()
            if self.diag is not None:
                self.diag["event"].set()
            if self.worker:
                self.worker.join(timeout=5)
            if self.robot.connected:
                # every way out (Q, the window's close button, Ctrl-C, closing
                # the Terminal): back to center, then let go
                print("Moving the robot back to center and relaxing it before quitting (Ctrl-C to skip)...")
                try:
                    self.robot.release()
                except (Exception, KeyboardInterrupt):  # noqa: BLE001  (the Pico's watchdog lets go anyway)
                    pass
            self.cap.release()
            cv2.destroyAllWindows()
            self.live.close()
            self.still.close()
            self.robot.close()


def _exit_on_signal(signum, frame):
    raise KeyboardInterrupt  # so the clean-up (back to center, then relax) still runs


def main():
    import signal
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _exit_on_signal)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help="Pico serial port (found automatically if left out)")
    ap.add_argument("--dry-run", action="store_true", help="never send anything to the motors")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--side", choices=["left", "right"], help="which side of you to copy (overrides config)")
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--auto", action="store_true", help="start the countdown when the person holds still")
    ap.add_argument("--hold", type=float, default=1.5, help="seconds of stillness for --auto")
    ap.add_argument("--countdown", type=float, default=3.0)
    ap.add_argument("--show-for", type=float, default=15.0, help="seconds to show the result before resetting")
    ap.add_argument("--speed", type=float, help="deg/s, overrides config")
    ap.add_argument("--show-serial", action="store_true",
                    help="also print the serial log in the Terminal (L shows it on screen)")
    ap.add_argument("--pose", help='go to a pose printed after a photo first, e.g. "POSE 0=135 1=45 3=120"')
    ap.add_argument("--no-readout", action="store_true", help="hide the live angle numbers")
    ap.add_argument("--model", default="heavy", choices=["lite", "full", "heavy"], help="model for the photo")
    ap.add_argument("--live-model", default="full", choices=["lite", "full", "heavy"],
                    help="model for the live preview (lite if the preview is laggy)")
    Kiosk(ap.parse_args()).run()


if __name__ == "__main__":
    main()
