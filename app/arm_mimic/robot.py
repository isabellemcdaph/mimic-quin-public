"""The robot (arm and leg): config, last known position, and the output it talks to."""
from __future__ import annotations

import json
import os

from .kinematics import PARTS, limb_of
from .servos import (CallableOutput, DryRunOutput, PicoSerialOutput, SerialLog, find_pico_ports,
                     load_config, move_to)


class Robot:
    """``strict``: exit if the Pico can't be reached (command line). Otherwise
    fall back to motors-off and report why in ``status`` (pose screen)."""

    def __init__(self, config_path, port=None, dry_run=False, output_spec=None, speed=None,
                 state_path=None, verbose=False, strict=True):
        self.cfg, self.joints = load_config(config_path)
        self.side = self.cfg.get("side", "right")
        self.speed = speed or self.cfg.get("speed_dps", 30)
        self.one_at_a_time = bool(self.cfg.get("one_motor_at_a_time", True))
        # the geared neck: its three servos always glide together, slowly, so the gears don't skip
        self.neck_speed = float(self.cfg.get("neck_speed_dps", 5))
        self.neck_names = {j.name for j in self.joints if getattr(j, "neck", "")}
        # which body parts the configured motors follow ("arm", "leg", "torso", "head")
        self.limbs = tuple(l for l in PARTS
                           if any(limb_of(a) == l for j in self.joints for a in j.inputs))
        self.dry_run = dry_run
        self.log = SerialLog(verbose)
        self.port_arg = port or self.cfg.get("serial_port")
        self.state_path = state_path or os.path.join(os.path.dirname(os.path.abspath(config_path)), ".arm_state.json")
        self.state = {j.name: j.neutral for j in self.joints}
        self._by_channel = {j.channel: j.name for j in self.joints}
        self._by_ch_joint = {j.channel: j for j in self.joints}
        self.position_known = False
        self.released = False
        try:
            with open(self.state_path) as f:
                saved = json.load(f)
            self.state.update({k: v for k, v in saved.items() if k in self.state})
            self.position_known = all(k in saved for k in self.state)  # new motors: unknown
        except (OSError, ValueError):
            pass
        self.now = dict(self.state)  # angles as last sent (live during a move)
        self.out = DryRunOutput(self.joints, log=self.log)
        self.connected = False
        self.status = "Motors off (dry run)" if dry_run else "Not connected"
        if dry_run:
            return
        if output_spec:
            self.out = CallableOutput(output_spec)
            self.connected, self.status = True, f"Using {output_spec}"
            return
        if not self.connect() and strict:
            raise SystemExit(self.status)

    def connect(self):
        """(Re)connect to the Pico. Returns True on success; ``status`` says what happened."""
        if isinstance(self.out, PicoSerialOutput):
            self.out.close()
        self.out = DryRunOutput(self.joints, log=self.log)
        self.connected = False
        try:
            import serial  # noqa: F401
        except ImportError:
            self.status = "pyserial not installed"
            return False
        port = self.port_arg
        if not port:
            pico, _ = find_pico_ports()
            if not pico:
                self.status = "Pico not found: check the USB cable"
                return False
            port = pico[0]
        try:
            self.out = PicoSerialOutput(port, self.cfg.get("baud", 115200), log=self.log)
        except Exception as e:  # noqa: BLE001
            busy = "busy" in str(e).lower() or "denied" in str(e).lower() or "resource" in str(e).lower()
            self.status = (f"{port} is in use: close Arduino Serial Monitor" if busy
                           else f"Couldn't open {port}")
            self.log.add("!!", str(e))
            return False
        self.connected = True
        self.status = self.connected_status = f"Pico connected ({port})"
        wd = self.cfg.get("watchdog_ms", 1500)
        if wd and not self.out.start_watchdog(wd):
            self.log.add("!!", "this firmware has no watchdog: upload the current firmware/motorcircuit")
        # A Pico that just booted has no pulse on any motor, and one that lost
        # the last program let go by itself: either way it starts out relaxed.
        self.released = True
        return True

    def targets(self, human):
        """Servo targets for measured human angles. A joint whose reading is
        missing (out of view, not clear enough) goes to its neutral, and so
        does one with follow: false."""
        t = {}
        for j in self.joints:
            s = j.to_servo(human) if j.follow else None
            t[j.name] = j.neutral if s is None else s
        return t

    def raw(self, line, wait=0.05):
        """Send one firmware command (e.g. "pulse 3 1500", "off 3") and return
        the Pico's replies. With the motors off it's only logged."""
        if isinstance(self.out, PicoSerialOutput):
            return self.out.send_raw(line, wait=wait)
        self.log.add("->", f"{line}   (not sent: motors off)")
        return []

    def pose_string(self, target):
        """One line, motor channel = servo angle, that parse_pose reads back:
        POSE 0=135 1=45 2=90 ..."""
        by_name = {j.name: j for j in self.joints}
        items = sorted((by_name[n].channel, a) for n, a in target.items() if n in by_name)
        return "POSE " + " ".join(f"{c}={a:.0f}" for c, a in items)

    def parse_pose(self, text):
        """{joint name: servo angle} from a pose_string line (the POSE word is
        optional). Angles are kept inside each motor's limits."""
        out = {}
        for part in text.split("#")[0].replace(",", " ").split():
            if part.upper() == "POSE":
                continue
            ch, sep, ang = part.partition("=")
            if not sep or not ch.strip().isdigit():
                raise ValueError(f"can't read {part!r}: use motor=angle, e.g. 3=120")
            j = self._by_ch_joint.get(int(ch))
            if j is None:
                raise ValueError(f"no motor {ch} in the config")
            out[j.name] = j.clamp(float(ang))
        return out

    def home_targets(self):
        return {j.name: j.neutral for j in self.joints}

    def write(self, ch_angles):
        """Send to the motors and remember each angle for the on-screen bars."""
        if hasattr(self.out, "write_lines"):
            self.out.write_lines([self._by_ch_joint[c].command(a) if c in self._by_ch_joint else f"{c} {a}"
                                  for c, a in sorted(ch_angles.items())])
        else:
            self.out.write(ch_angles)  # your own function gets plain angles
        for c, a in ch_angles.items():
            if c in self._by_channel:
                self.now[self._by_channel[c]] = a

    def move(self, target, progress=None, stop=None):
        self.now = dict(self.state)
        self.released = False
        if self.connected and str(self.status).startswith("Relaxed"):
            self.status = self.connected_status
        try:
            self.state = self._move_parts(target, progress, stop)
        except Exception as e:  # noqa: BLE001  (unplugged mid-move, etc.)
            self.log.add("!!", f"lost the Pico: {e}")
            self.connected, self.status = False, "Lost the Pico: press C to reconnect"
            self.out = DryRunOutput(self.joints, log=self.log)
            raise
        self.now = dict(self.state)
        if self.connected:
            with open(self.state_path, "w") as f:
                json.dump(self.state, f)
            if all(n in target for n in self.state):
                self.position_known = True
        return self.state

    def _move_parts(self, target, progress, stop):
        """Everything but the neck as usual, then the neck's three servos
        together at neck_speed_dps (never faster than the normal speed)."""
        neck = {n: a for n, a in target.items() if n in self.neck_names}
        if not neck or all(abs(a - self.state[n]) < 0.5 for n, a in neck.items()):
            return move_to(self, self.joints, self.state, target, self.speed, progress=progress, stop=stop,
                           one_at_a_time=self.one_at_a_time)
        rest = {n: a for n, a in target.items() if n not in self.neck_names}
        half = (lambda f: (lambda p: progress(f(p)))) if progress else (lambda f: None)
        state = self.state
        if rest:
            state = move_to(self, self.joints, state, rest, self.speed, progress=half(lambda p: p / 2), stop=stop,
                            one_at_a_time=self.one_at_a_time)
            if stop is not None and stop.is_set():
                return state
        return move_to(self, self.joints, state, neck, min(self.speed, self.neck_speed), rate_hz=40,
                       progress=half((lambda p: 0.5 + p / 2) if rest else (lambda p: p)), stop=stop,
                       one_at_a_time=False)

    def release(self, stop=None, progress=None):
        """The release state: ease every joint to its neutral (rest) angle, then
        stop the PWM so all the motors go limp and nothing keeps straining.
        The next move drives the motors again from the rest pose."""
        home = self.home_targets()
        # the arm relaxes from the bottom up (wrist first, shoulder last), then the rest
        arm = [j.name for j in reversed(self.joints) if j.angle and limb_of(j.angle) == "arm"]
        for k, n in enumerate(arm):
            self.move({n: home[n]}, progress=progress and (lambda p, k=k: progress((k + p) / (len(arm) + 1))),
                      stop=stop)
            if stop is not None and stop.is_set():
                return False
        self.move(home, progress=progress and (lambda p: progress((len(arm) + p) / (len(arm) + 1))), stop=stop)
        if stop is not None and stop.is_set():
            return False
        if hasattr(self.out, "release"):
            self.out.release([j.channel for j in self.joints])
        self.released = True
        if self.connected:
            self.status = "Relaxed: motors off until the next pose"
        return True

    def close(self):
        self.out.close()
