"""Inverse kinematics for the geared 3-servo neck (a coaxial spherical parallel
mechanism).

Geometry measured from the CAD model (all joint axes meet at one point,
the centre of rotation, ~36 mm above the gear stack, at the plate):
  ALPHA1 = 60 deg   bar1/bar2/bar3: angle between the vertical input axis
                    (pointing down) and the bar's outer pin
  ALPHA2 = 85 deg   bar4 (all three): angle between its two pins
  BETA   = 90 deg   the plate's three pins lie flat, pointing out from the centre
Plate pins (seen from above, robot frame x = robot's left, z = front). They are
NOT evenly spaced: the plate's holes are 110.78 / 125.50 / 123.72 deg apart.
  back (-90 deg)             <- bar3 <- top gear      <- FRONT motor
  left-front (+20.78 deg)    <- bar1 <- bottom gear   <- robot's LEFT motor
  right-front (+146.28 deg)  <- bar2 <- middle gear   <- robot's RIGHT motor
Drive gears are 1:1 with the stack gears.

Angles (same as kinematics.py): pitch + = chin down, roll + = left ear toward
the left shoulder, yaw + = looking left. Returns how far each servo turns from
its level position, in degrees.
"""
import math

ALPHA1 = math.radians(60.0)
ALPHA2 = math.radians(85.0)
BETA = math.radians(90.0)
# plate pin direction (azimuth atan2(z, x), deg) for each motor
PIN_AZIMUTH = {"front": -90.0, "left": 20.78, "right": 146.28}
GEAR_RATIO = 1.0


def _rot(pitch, roll, yaw):
    """Rotation matrix (rows) for the head pose. Frame: x left, y up, z front."""
    p, r, y = (math.radians(a) for a in (pitch, roll, yaw))
    cp, sp, cr, sr, cy, sy = math.cos(p), math.sin(p), math.cos(-r), math.sin(-r), math.cos(y), math.sin(y)
    Rx = [[1, 0, 0], [0, cp, -sp], [0, sp, cp]]          # chin down: front goes down
    Rz = [[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]]          # top tips toward +x (left) for roll > 0
    Ry = [[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]          # front turns toward +x (left)
    mul = lambda A, B: [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    return mul(Ry, mul(Rx, Rz))


def _input_angle(v):
    """Azimuth (deg) of the bar's outer pin that reaches plate pin v, or None."""
    vx, vy, vz = v
    A, B = math.sin(ALPHA1) * vx, math.sin(ALPHA1) * vz
    C = -math.cos(ALPHA1) * vy - math.cos(ALPHA2)
    R0 = math.hypot(A, B)
    if R0 < 1e-9 or abs(C / R0) > 1:
        return None
    g = math.atan2(B, A)
    return math.degrees(g - math.acos(-C / R0))   # branch the model is built in (bar trails pin by ~84 deg)


def pin_vector(azimuth_deg, R=None):
    a = math.radians(azimuth_deg)
    v0 = (math.sin(BETA) * math.cos(a), math.cos(BETA), math.sin(BETA) * math.sin(a))
    if R is None:
        return v0
    return tuple(sum(R[i][k] * v0[k] for k in range(3)) for i in range(3))


def _wrap(d):
    return (d + 180.0) % 360.0 - 180.0


_HOME = {m: _input_angle(pin_vector(az)) for m, az in PIN_AZIMUTH.items()}


# Set from config.yaml (neck_gain, neck_max_tilt, neck_max_yaw) by load_config.
GAIN = 2.5        # head angle from the camera x this = plate angle (pitch and roll)
YAW_GAIN = 1.0
# Safe range, checked in CAD (tilt in any direction, 15 deg steps,
# at every turn): up to 30 deg of total tilt with +-40 deg of turn no neck part
# hits another. It only clears the chest top and back wall if the neck sits at
# least 16 mm higher than in the original CAD layout (20 mm leaves ~4 mm).
MAX_TILT = 30.0   # total plate tilt, pitch and roll together (deg)
MAX_YAW = 40.0


# Preset mode (neck_mode: presets): {name: {"match": {...}, "servos": {...}}}
PRESETS = {}


def load_presets(path):
    import yaml
    global PRESETS
    with open(path) as f:
        PRESETS = yaml.safe_load(f) or {}
    return PRESETS


def nearest_preset(pitch, roll, yaw=0.0):
    """Name of the preset whose match angles are closest to the head angles."""
    def dist(p):
        m = p.get("match", {})
        return (pitch - m.get("pitch", 0)) ** 2 + (roll - m.get("roll", 0)) ** 2 + (yaw - m.get("yaw", 0)) ** 2
    return min((n for n in PRESETS if PRESETS[n].get("match")), key=lambda n: dist(PRESETS[n]))


def configure(gain=None, yaw_gain=None, max_tilt=None, max_yaw=None):
    global GAIN, YAW_GAIN, MAX_TILT, MAX_YAW
    if gain is not None: GAIN = float(gain)
    if yaw_gain is not None: YAW_GAIN = float(yaw_gain)
    if max_tilt is not None: MAX_TILT = float(max_tilt)
    if max_yaw is not None: MAX_YAW = float(max_yaw)


def plate_pose(pitch, roll, yaw):
    """Camera head angles -> plate angles: gain, then keep inside the safe
    range. A nod + tilt that is too big together keeps its direction."""
    p, r = pitch * GAIN, roll * GAIN
    k = min(1.0, MAX_TILT / max(math.hypot(p, r), 1e-9))
    return p * k, r * k, max(-MAX_YAW, min(MAX_YAW, yaw * YAW_GAIN))


def servo_offsets(pitch=0.0, roll=0.0, yaw=0.0):
    """{'front': deg, 'left': deg, 'right': deg} each servo turns from level.
    Sign: + = the stack gear turns the way that increases azimuth (x toward z);
    the servo turns the other way through the 1:1 mesh. Use the config's sign
    per motor to match the real direction. Raises ValueError if unreachable."""
    R = _rot(pitch, roll, yaw)
    out = {}
    for m, az in PIN_AZIMUTH.items():
        phi = _input_angle(pin_vector(az, R))
        if phi is None:
            raise ValueError(f"pose pitch={pitch} roll={roll} yaw={yaw} is out of reach")
        out[m] = _wrap(phi - _HOME[m]) * GEAR_RATIO
    return out


if __name__ == "__main__":
    print("home input azimuths:", {k: round(v, 1) for k, v in _HOME.items()})
    for pose in [(0, 0, 0), (0, 0, 20), (20, 0, 0), (-20, 0, 0), (0, 20, 0), (0, -20, 0), (30, 0, 0), (0, 30, 0), (15, 15, 20)]:
        try:
            o = servo_offsets(*pose)
            print(pose, {k: round(v, 1) for k, v in o.items()})
        except ValueError as e:
            print(pose, e)


# ---- cross-check against the published, tested code (spm_ik_fernandez.py)
_M = ((1, 0, 0), (0, 0, -1), (0, 1, 0))   # our frame (x left, y up, z front) -> theirs (X left, Y back, Z up)


def servo_offsets_published(pitch=0.0, roll=0.0, yaw=0.0):
    """The same answer as servo_offsets(), computed by the ported MATLAB code."""
    import numpy as np
    from .spm_ik_fernandez import inverse_kinematics
    M = np.array(_M, float)
    order = list(PIN_AZIMUTH)
    eta2 = [90.0 - PIN_AZIMUTH[m] for m in order]          # their platform-pin angles
    run = lambda R: inverse_kinematics(math.degrees(ALPHA1), [0, 0, 0], math.degrees(ALPHA2),
                                       math.degrees(BETA), eta2, M @ np.array(R) @ M.T, root=+1)
    home, now = run(_rot(0, 0, 0)), run(_rot(pitch, roll, yaw))
    return {m: _wrap(a - b) * GEAR_RATIO for m, a, b in zip(order, now, home)}
