#!/usr/bin/env python3
"""Check which way each arm and leg motor turns, and fix the ones that go
backwards. No camera. Close the pose screen and Arduino's Serial Monitor first.

Each motor moves 20 degrees from neutral and you say whether it went the way
it should. A motor that went the wrong way is flipped in config.yaml (around
its neutral, so neutral stays where it is). Then it goes back to neutral.

  python motor_check.py            # all arm and leg motors
  python motor_check.py knee_bend  # just one (or a few), by name or channel
"""
import argparse
import re
import sys

from arm_mimic.robot import Robot

STEP = 20.0
# what a + move of each body angle looks like on the robot
SHOULD = {
    "shoulder_flexion": "swing the arm FORWARD",
    "shoulder_abduction": "lift the arm OUT to the side",
    "upper_arm_rotation": "twist the upper arm so the hand turns IN toward the belly",
    "elbow": "BEND the elbow (hand comes forward)",
    "forearm_rotation": "twist the forearm so the palm turns to face BACKWARD",
    "wrist": "bend the hand toward the PALM side",
    "hip_flexion": "swing the leg FORWARD",
    "hip_abduction": "lift the leg OUT to the side",
    "thigh_rotation": "twist the thigh so the toes turn IN",
    "knee": "BEND the knee (foot goes BACK)",
    "foot_rotation": "twist the foot so the toes turn IN",
    "ankle": "point the toes DOWN",
}


def flipped(j):
    """(human, servo) ranges for the same joint turning the other way around
    its neutral, kept inside the servo's travel."""
    (h0, h1), (s0, s1), n = j.human, j.servo, j.neutral
    slope = (s1 - s0) / (h1 - h0)
    hn = h0 + (n - s0) / slope  # human angle at neutral
    out_h, out_s = [], []
    for h in (h0, h1):
        s = n - slope * (h - hn)
        if not 0 <= s <= j.travel:  # past the servo's end: shorten the range
            s = min(max(s, 0.0), j.travel)
            h = hn - (s - n) / slope
        out_h.append(round(h, 1))
        out_s.append(round(s, 1))
    return out_h, out_s


def num(x):
    return str(int(x)) if float(x).is_integer() else str(x)


def save_flip(path, j):
    h, s = flipped(j)
    text = open(path).read()
    pat = re.compile(rf"(^\s*{j.name}:.*?human: )\[[^\]]*\](, *servo: )\[[^\]]*\]", re.M)
    new, n = pat.subn(lambda m: f"{m[1]}[{num(h[0])}, {num(h[1])}]{m[2]}[{num(s[0])}, {num(s[1])}]", text)
    if n != 1:
        raise SystemExit(f"couldn't find {j.name}'s line in {path}")
    open(path, "w").write(new)
    return h, s


def ask(q, keys):
    while True:
        try:
            a = input(q).strip().lower()[:1]
        except EOFError:
            return "q"
        if a in keys:
            return a


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("only", nargs="*", help="motor names or channels (default: every arm and leg motor)")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--port")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    robot = Robot(a.config, port=a.port, dry_run=a.dry_run, strict=not a.dry_run)
    robot.speed = min(robot.speed, 30)
    joints = [j for j in robot.joints if j.angle in SHOULD and not j.mix and not j.neck]
    if a.only:
        joints = [j for j in joints if j.name in a.only or str(j.channel) in a.only or j.label in a.only]
    print(robot.status)
    print("Keep hands clear. Everything goes to neutral first.\n")
    robot.state = robot.home_targets()  # limp limbs hang at rest
    robot.move(robot.home_targets())
    flips = []
    try:
        for j in joints:
            name = j.label or j.name.replace("_", " ")
            tgt = j.to_servo({j.angle: STEP})
            print(f"\nMotor {j.channel} ({name}): {j.neutral:.0f} -> {tgt:.0f}")
            print(f"  It should {SHOULD[j.angle]}.")
            while True:
                robot.move({j.name: tgt})
                ans = ask("  Did it?  y = yes   n = the other way   r = again   s = didn't move / skip   q = quit: ",
                          "ynrsq")
                robot.move({j.name: j.neutral})
                if ans != "r":
                    break
            if ans == "q":
                break
            if ans == "n":
                h, s = save_flip(a.config, j)
                flips.append(name)
                print(f"  Flipped in {a.config}: human {h}, servo {s}")
            elif ans == "s":
                print("  Skipped. If it didn't move, check its plug and channel in the motor test (M).")
    finally:
        print("\nRelaxing the motors...")
        try:
            robot.release()
        except Exception:  # noqa: BLE001
            pass
        robot.close()
    print("\nFlipped: " + (", ".join(flips) if flips else "none") + ". Restart the pose screen to use them.")


if __name__ == "__main__":
    sys.exit(main())
