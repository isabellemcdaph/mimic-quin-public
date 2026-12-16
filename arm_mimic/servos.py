"""Map human joint angles to servo angles and drive them slowly."""
from __future__ import annotations

import collections
import importlib
import threading
import time
from dataclasses import dataclass

import yaml


NECK_TYPE = "gears"  # set from config.yaml by load_config: rods = the 3-rod platform, gears = the geared neck


def neck_math():
    from . import neck_ik, neck_platform
    return neck_platform if NECK_TYPE == "rods" else neck_ik


@dataclass
class JointMap:
    name: str
    channel: int
    human: tuple  # (deg, deg) human angle range (range style)
    servo: tuple  # servo angles those map to; also the hard limits
    neutral: float = 90.0
    angle: str = ""  # which human angle drives it (defaults to name)
    mix: dict = None  # gear style: {human angle: servo deg per joint deg}
    travel: float = 180.0  # the servo's full travel in degrees (270 for a 270-degree servo)
    pulse: tuple = None  # (us at 0 deg, us at ``travel``); None = firmware's own 0-180 -> 500-2500 us
    model: str = ""  # servo model, for reference
    label: str = ""  # name shown on screen, if not the joint name
    follow: bool = True  # False: stays at neutral in every pose (camera reading too noisy)
    neck: str = ""  # neck style: which neck motor this is (front / left / right), driven by neck_platform.py (or neck_ik.py for the geared neck)
    sign: float = 1.0  # neck style: -1 if this motor turns the wrong way

    def to_servo(self, human):
        """Servo angle for a dict of human angles, or None to hold.

        Range style: ``angle`` mapped linearly from ``human`` onto ``servo``
        (swap the ``servo`` numbers to reverse).
        Gear style (``mix``): neutral + sum(ratio * angle). One entry is a plain
        gear ratio; two motors that each list the same two angles (with + and -
        ratios) form a differential. Negative ratio = reversed. Clamped to
        ``servo`` either way."""
        if self.neck:
            neck_ik = neck_math()
            pitch, roll = human.get("head_pitch"), human.get("head_roll")
            if pitch is None or roll is None:
                return None
            if neck_ik.PRESETS:  # preset mode: the closest tuned pose, exact servo angles
                name = neck_ik.nearest_preset(pitch, roll, human.get("head_yaw") or 0.0)
                return self.clamp(float(neck_ik.PRESETS[name]["servos"][self.neck]))
            try:
                off = neck_ik.servo_offsets(*neck_ik.plate_pose(pitch, roll, human.get("head_yaw") or 0.0))[self.neck]
            except ValueError:
                return None  # out of reach: hold where it is
            return self.clamp(self.neutral + self.sign * off)
        if self.mix:
            vals = [human.get(a) for a in self.mix]
            if any(v is None for v in vals):
                return None
            return self.clamp(self.neutral + sum(r * v for r, v in zip(self.mix.values(), vals)))
        human_deg = human.get(self.angle)
        if human_deg is None:
            return None
        h0, h1 = self.human
        s0, s1 = self.servo
        t = min(max((human_deg - h0) / (h1 - h0), 0.0), 1.0)
        return s0 + t * (s1 - s0)

    @property
    def inputs(self):
        """Names of the human angles this motor follows."""
        if self.neck:
            return ["head_pitch", "head_roll", "head_yaw"]
        return list(self.mix) if self.mix else [self.angle]

    def clamp(self, deg):
        lo, hi = sorted(self.servo)
        return min(max(deg, lo, 0), hi, self.travel)

    def us(self, deg):
        """Pulse width (microseconds) for a servo angle."""
        p0, p1 = self.pulse or (500, 2500)
        travel = self.travel if self.pulse else 180.0
        return int(round(p0 + (p1 - p0) * deg / travel))

    def command(self, deg):
        """The line motorcircuit.ino needs for this angle: an exact pulse width
        when ``pulse`` is set, otherwise the plain "motor angle" line."""
        if self.pulse:
            return f"pulse {self.channel} {self.us(deg)}"
        return f"{self.channel} {int(round(deg))}"


CHANNELS_PER_BOARD = 16


def board_of(motor):
    """(board index, channel on that board) for a motor number."""
    return divmod(int(motor), CHANNELS_PER_BOARD)


def load_config(path):
    """Returns (config dict, [JointMap]) in the order the joints are listed,
    which is also the order they move in when only one motor moves at a time."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    n_boards = len(cfg.get("boards") or [0x40])
    n_motors = n_boards * CHANNELS_PER_BOARD
    reserved = {}
    for part, chans in (cfg.get("reserved") or {}).items():
        for c in chans or []:
            reserved[int(c)] = part
    global NECK_TYPE
    NECK_TYPE = cfg.get("neck_type", "gears")
    if "neck_gain" in cfg or "neck_max_tilt" in cfg:
        neck_math().configure(cfg.get("neck_gain"), cfg.get("neck_yaw_gain"), cfg.get("neck_max_tilt"), cfg.get("neck_max_yaw"))
    if NECK_TYPE == "gears" and cfg.get("neck_mode") == "presets":
        import os
        from . import neck_ik
        neck_ik.load_presets(os.path.join(os.path.dirname(os.path.abspath(path)), cfg.get("neck_presets", "neck_presets.yaml")))
    joints, used = [], {}
    for name, j in (cfg.get("joints") or {}).items():
        if j.get("channel") is None or j.get("enabled", True) is False:
            continue
        ch = int(j["channel"])
        if not 0 <= ch < n_motors:
            raise ValueError(f"{name}: motor {ch} doesn't exist; with {n_boards} board(s) motors are 0-{n_motors - 1}")
        if ch in reserved:
            raise ValueError(f"{name}: motor {ch} is reserved for the {reserved[ch]}")
        if ch in used:
            raise ValueError(f"{name}: motor {ch} is already used by {used[ch]}")
        used[ch] = name
        mix = j.get("mix")
        travel = float(j.get("travel", 180))
        pulse = tuple(j["pulse"]) if j.get("pulse") else None
        if pulse and not all(500 <= p <= 2500 for p in pulse):
            raise ValueError(f"{name}: pulse must be within 500-2500 us")
        if pulse is None and travel != 180:
            raise ValueError(f"{name}: a {travel:.0f}-degree servo needs pulse: [us at 0, us at {travel:.0f}]")
        neck = str(j.get("neck", ""))
        if neck and neck not in ("front", "left", "right"):
            raise ValueError(f"{name}: neck must be front, left or right")
        if mix is None and "human" not in j and not neck:
            raise ValueError(f"{name}: needs either human: [a, b] or mix: {{angle: ratio}}")
        joints.append(JointMap(name=name, channel=ch,
                               human=tuple(j.get("human", (0, 1))),
                               servo=tuple(j.get("servo", (0, 180))), neutral=float(j.get("neutral", 90)),
                               angle=j.get("angle") or (next(iter(mix)) if mix else ("head_pitch" if neck else name)),
                               mix={str(k): float(v) for k, v in mix.items()} if mix else None,
                               travel=travel, pulse=pulse, model=str(j.get("model", "")), label=str(j.get("label", "")), follow=bool(j.get("follow", True)),
                               neck=neck, sign=float(j.get("sign", 1))))
    return cfg, joints


# ---------------------------------------------------------------- outputs
class SerialLog:
    """Last few hundred lines sent (->) and received (<-), for the on-screen log."""
    def __init__(self, verbose=False):
        self.lines = collections.deque(maxlen=300)
        self.verbose = verbose
        self.lock = threading.Lock()

    def add(self, direction, text):
        with self.lock:
            self.lines.append((time.time(), direction, text))
        if self.verbose:
            print(f"  {direction} {text}")

    def tail(self, n):
        with self.lock:
            return list(self.lines)[-n:]


class DryRunOutput:
    """Logs the commands instead of moving hardware."""
    def __init__(self, joints, verbose=False, log=None):
        self.names = {j.channel: j.name for j in joints}
        self.log = log or SerialLog(verbose)
        self.sent = 0

    def write(self, ch_angles):
        self.sent += len(ch_angles)
        for c, a in sorted(ch_angles.items()):
            self.log.add("->", f"{c} {a}   (not sent: motors off)")

    def release(self, channels):
        self.log.add("->", "release   (not sent: motors off)")

    def write_lines(self, lines):
        self.sent += len(lines)
        for line in lines:
            self.log.add("->", f"{line}   (not sent: motors off)")

    def close(self):
        pass


def find_pico_ports():
    """Serial ports that look like a Pico (Raspberry Pi USB id, or a usbmodem/ACM port)."""
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    pico = [p.device for p in ports if p.vid == 0x2E8A]
    pico += [p.device for p in ports if p.device not in pico and ("usbmodem" in p.device or "ttyACM" in p.device)]
    return pico, [p.device for p in ports]


class PicoSerialOutput:
    """Talks to motorcircuit.ino on the Pico W, unchanged: one
    ``"<motor> <angle>\\n"`` line per servo, integer degrees 0-180, 115200 baud."""
    def __init__(self, port, baud=115200, verbose=False, log=None):
        import serial  # pyserial
        self.port = port
        self.log = log or SerialLog(verbose)
        self.lock = threading.Lock()
        self.ser = serial.Serial(port, baud, timeout=0.05)
        time.sleep(2.0)  # let the board finish booting if opening the port reset it
        self._drain()

    def _drain(self, wait=0.0):
        got, end = [], time.time() + wait
        while True:
            if wait <= 0 and not self.ser.in_waiting:
                return got  # don't sit out the read timeout after every move step
            line = self.ser.readline()
            if line:
                text = line.decode(errors="replace").strip()
                if text:
                    got.append(text)
                    self.log.add("<-", text)
            elif time.time() >= end:
                return got

    def write(self, ch_angles):
        with self.lock:
            for c, a in sorted(ch_angles.items()):
                self.ser.write(f"{c} {a}\n".encode())
                self.log.add("->", f"{c} {a}")
            self.ser.flush()
            self._drain()

    def write_lines(self, lines):
        """Send ready-made firmware lines ("3 90", "pulse 17 1500")."""
        with self.lock:
            for line in lines:
                self.ser.write((line + "\n").encode())
                self.log.add("->", line)
            self.ser.flush()
            self._drain()

    def send_raw(self, line, wait=1.0):
        """Send one line and return what the Pico answers within ``wait`` s."""
        with self.lock:
            self._drain()
            self.ser.write((line + "\n").encode())
            self.ser.flush()
            self.log.add("->", line)
            return self._drain(wait)

    def ping(self):
        """True if motorcircuit.ino answers. Sends motor 99, which the sketch
        rejects with "Invalid motor!" without moving anything."""
        replies = self.send_raw("99 90", wait=1.0)
        return any("Invalid motor" in r or "moved to" in r for r in replies), replies

    def boards(self):
        """{board name: found?} as the firmware reports it, or None for firmware
        that doesn't support the "boards" command."""
        found = {}
        for r in self.send_raw("boards", wait=1.0):
            if r.startswith("Board ") and ":" in r:
                name, _, rest = r.partition(":")
                found[name.strip()] = "OK" in rest
        return found or None

    def start_watchdog(self, timeout_ms=1500, every_s=0.3):
        """Ask the Pico to go limp by itself if this program stops talking for
        ``timeout_ms`` (crash, quit, unplugged), and keep it fed from a
        background thread. Returns False with older firmware that has no
        watchdog (nothing changes then)."""
        if not any(r.startswith("Watchdog") for r in self.send_raw(f"watchdog {int(timeout_ms)}", wait=0.5)):
            return False
        self._hb_stop = threading.Event()

        def beat():
            while not self._hb_stop.wait(every_s):
                try:
                    with self.lock:
                        self.ser.write(b"hb\n")
                        self.ser.flush()
                except Exception:  # noqa: BLE001  (unplugged: the Pico lets go by itself)
                    return
        threading.Thread(target=beat, daemon=True).start()
        return True

    def release(self, channels):
        """Stop the pulse on every motor so they all go limp. Uses the
        firmware's "release"; older firmware gets one "off" per channel."""
        if any("Released" in r for r in self.send_raw("release", wait=0.5)):
            return
        self.write_lines([f"off {c}" for c in sorted(channels)])

    def close(self):
        if getattr(self, "_hb_stop", None):
            self._hb_stop.set()
        try:
            with self.lock:
                self.ser.write(b"watchdog 0\n")  # a closed port is not a lost link
                self._drain()
                self.ser.close()
        except Exception:  # noqa: BLE001
            pass


class CallableOutput:
    """Hands angles to your own Python code: ``"my_motors:set_angles"`` means
    ``my_motors.set_angles({channel: degrees, ...})`` gets called."""
    def __init__(self, spec):
        mod, fn = spec.split(":")
        self.fn = getattr(importlib.import_module(mod), fn)

    def write(self, ch_angles):
        self.fn(dict(ch_angles))

    def close(self):
        pass


# ---------------------------------------------------------------- motion
def _ease(output, by_name, start, target, names, speed_dps, rate_hz, progress, stop):
    """Glide ``names`` from ``start`` to ``target`` together (smoothstep), the
    furthest one at ``speed_dps``. Sends a change only when it's big enough to
    matter: a whole degree, or for motors with ``pulse`` set, 2 microseconds
    (about 0.2 deg), so slow moves are smooth instead of 1-degree stair steps.
    Ticks are timed against the clock so a slow serial reply can't stretch
    the move unevenly. Returns (angles, stopped)."""
    dist = max((abs(target[n] - start[n]) for n in names), default=0)
    steps = max(int(dist / max(speed_dps, 1e-3) * rate_hz), 1)
    last = {}
    cur = dict(start)
    t0 = time.monotonic()
    for i in range(1, steps + 1):
        t = i / steps
        t = t * t * (3 - 2 * t)  # smoothstep: gentle start and stop
        cmd = {}
        for n in names:
            cur[n] = start[n] + (target[n] - start[n]) * t
            j = by_name[n]
            key = j.us(cur[n]) // 2 if j.pulse else int(round(cur[n]))
            if last.get(n) != key or i == steps:
                if last.get(n) != key:
                    cmd[j.channel] = round(cur[n], 2) if j.pulse else key
                last[n] = key
        if cmd:
            output.write(cmd)
        if progress:
            progress(i / steps)
        if stop is not None and stop.is_set():
            return cur, True
        if i < steps:
            time.sleep(max(0.0, t0 + i / rate_hz - time.monotonic()))
    return cur, False


def move_to(output, joints, start, target, speed_dps=30.0, rate_hz=20.0, progress=None, stop=None,
            one_at_a_time=False):
    """Glide from ``start`` to ``target`` (dicts name -> servo deg). Only
    whole-degree changes are sent, so the serial link isn't flooded. Joints
    missing from ``target`` stay put. Returns the final angles.

    ``one_at_a_time``: move one motor, finish it, then the next, in the order
    of ``joints`` (the order in config.yaml). Every motor in ``target`` is
    sent at least once. Otherwise all joints move together and arrive at the
    same time, the one with furthest to go at ``speed_dps``."""
    by_name = {j.name: j for j in joints}
    goal = {n: by_name[n].clamp(target.get(n, start[n])) for n in start}
    if not one_at_a_time:
        return _ease(output, by_name, start, goal, list(start), speed_dps, rate_hz, progress, stop)[0]
    order = [j.name for j in joints if j.name in start and j.name in target]
    total = sum(abs(goal[n] - start[n]) for n in order)
    cur, done = dict(start), 0.0
    for k, n in enumerate(order):
        d = abs(goal[n] - cur[n])
        if progress:
            # share of the whole move: by distance, or by motor count if nothing moves far
            sub = (lambda p, d=d, k=k: progress((done + p * d) / total if total > 0 else (k + p) / len(order)))
        else:
            sub = None
        cur, stopped = _ease(output, by_name, cur, {**cur, n: goal[n]}, [n], speed_dps, rate_hz, sub, stop)
        if stopped:
            return cur
        done += d
    if progress:
        progress(1.0)
    return cur
