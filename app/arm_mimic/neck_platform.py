"""The 3-rod neck: head nod/tilt -> servo angles.

Three MG90S sit 120 deg apart. Each horn sticks straight out from the centre
and a rod goes from its tip up to the head plate. Horn up = that corner up.
The plate can nod, tilt and go up/down. It can't turn.

Measured from the CAD (mm):
  HORN 16       servo shaft to the rod's screw
  ROD 56.89     screw to screw
  SHAFT_R 34    servo shaft to the centre
  PLATE_R 40    plate screw to the centre
  SIDE 12       how far each rod sits to the side of the centre line
  HEIGHT 56     plate screws above the servo shafts when level (horns flat)

The math assumes a BALL joint at the top of each rod. With plain screws at both
ends, as drawn, the hinges all block each other and the plate can barely tilt.
"""
import math

import numpy as np

HORN, SHAFT_R, PLATE_R, SIDE, HEIGHT = 16.0, 34.0, 40.0, 12.0, 56.0
ROD = math.hypot(PLATE_R - SHAFT_R - HORN, HEIGHT)
AZIMUTH = {"front": 0.0, "left": 120.0, "right": 240.0}   # seen from above, the robot's own left/right

GAIN = 1.0        # plate angle = head angle from the camera x this
MAX_TILT = 15.0   # total tilt, nod and tilt together. 20 nearly straightens horn + rod; 25 can't be reached
PRESETS = {}      # this neck has no presets (the geared one did)

# x = front, y = the robot's left, z = up
_OUT = {m: np.array([math.cos(math.radians(a)), math.sin(math.radians(a)), 0.0]) for m, a in AZIMUTH.items()}
_SIDE = {m: np.array([-u[1], u[0], 0.0]) for m, u in _OUT.items()}
_PIN = {m: PLATE_R * _OUT[m] + SIDE * _SIDE[m] for m in AZIMUTH}


def configure(gain=None, yaw_gain=None, max_tilt=None, max_yaw=None):
    """Settings from config.yaml. The yaw ones are ignored: this neck can't turn."""
    global GAIN, MAX_TILT
    if gain is not None: GAIN = float(gain)
    if max_tilt is not None: MAX_TILT = float(max_tilt)


def plate_pose(pitch, roll, yaw=0.0):
    """Camera head angles -> plate angles, kept inside MAX_TILT."""
    p, r = pitch * GAIN, roll * GAIN
    k = min(1.0, MAX_TILT / max(math.hypot(p, r), 1e-9))
    return p * k, r * k, 0.0


def _tilt(pitch, roll):
    t = math.radians(math.hypot(pitch, roll))
    if t < 1e-9:
        return np.eye(3)
    x, y = np.array([-roll, pitch]) / math.hypot(pitch, roll)
    K = np.array([[0, 0, y], [0, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


def plate_pins(pitch, roll, up=0.0):
    """Where the three plate screws end up. Each rod swings in its own flat
    plane, so the plate shifts and twists a hair to keep every rod in it."""
    R = _tilt(pitch, roll)

    def place(v):
        c, s = math.cos(v[0]), math.sin(v[0])
        T = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ R
        return {m: T @ _PIN[m] + (v[1], v[2], HEIGHT + up) for m in AZIMUTH}

    def miss(v):
        pins = place(v)
        return np.array([_SIDE[m] @ pins[m] - SIDE for m in AZIMUTH])

    v = np.zeros(3)                                        # twist (rad), shift x, shift y
    for _ in range(20):
        e = miss(v)
        if abs(e).max() < 1e-9:
            break
        J = np.array([(miss(v + d) - e) / 1e-6 for d in np.eye(3) * 1e-6]).T
        v = v - np.linalg.solve(J, e)
    return place(v)


def servo_offsets(pitch=0.0, roll=0.0, yaw=0.0, up=0.0):
    """{'front': deg, 'left': deg, 'right': deg}: how far each horn swings UP
    from flat. pitch + = chin down, roll + = tilt to the robot's left, up = mm.
    yaw is ignored. Raises ValueError if the rods can't reach."""
    out = {}
    for m, pin in plate_pins(pitch, roll, up).items():
        a, b = _OUT[m] @ pin - SHAFT_R, pin[2]
        d = math.hypot(a, b)
        c = (HORN ** 2 + d ** 2 - ROD ** 2) / (2 * HORN * d)
        if abs(c) > 1:
            raise ValueError(f"pose pitch={pitch} roll={roll} up={up} is out of reach")
        out[m] = math.degrees(math.atan2(b, a) - math.acos(c))
    return out


if __name__ == "__main__":
    for name, pose in {"level": (0, 0), "chin down 15": (15, 0), "chin up 15": (-15, 0),
                       "tilt left 15": (0, 15), "tilt right 15": (0, -15)}.items():
        print(f"{name:14}", {m: round(v, 1) for m, v in servo_offsets(*pose).items()})
