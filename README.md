# Mimic-quin

Strike a pose in front of a webcam and a servo-driven robot copies it.

A camera screen invites someone to pose, counts down 3-2-1 and takes a photo.
Google's MediaPipe finds the person's body and face in the photo and works
out the angles of their arm, leg and head. Those angles go over USB to a
Raspberry Pi Pico W. The Pico drives up to 16 hobby servos through a PCA9685
board, and the robot glides into the same pose.

There is also a kid-friendly mode with one big GO button, a screen of
pre-programmed dance moves (it comes with the Macarena), and
built-in tools for testing every motor.

```
webcam photo ─ MediaPipe ─▶ 3D body + face points
             ─ kinematics ─▶ joint angles (shoulder, elbow, hip, knee, head tilt...)
             ─ config.yaml ─▶ servo angles, kept inside each motor's limits
             ─ USB serial ──▶ Pico W ─▶ PCA9685 ─▶ servos
```

## Contents

- [What you need](#what-you-need)
- [Set up the Pico](#set-up-the-pico)
- [Run the program](#run-the-program)
- [Using the interface](#using-the-interface)
  - [The kid screen](#the-kid-screen)
  - [The grown-up screen](#the-grown-up-screen)
  - [Dance moves](#dance-moves)
  - [Motor test](#motor-test)
  - [Board test and diagnose](#board-test-and-diagnose)
  - [Saving and replaying a pose](#saving-and-replaying-a-pose)
- [Fitting it to your robot](#fitting-it-to-your-robot)
- [Command-line options](#command-line-options)
- [Troubleshooting](#troubleshooting)
- [How it works](#how-it-works)

## What you need

**Hardware**

| Part | Notes |
| --- | --- |
| Raspberry Pi Pico W (or Pico) | Runs `firmware/motorcircuit/motorcircuit.ino`. |
| PCA9685 16-channel servo board | At its factory address, 0x40. |
| Up to 15 hobby servos | The included config is for one arm (6), one leg (6) and a 3-servo tilting head. |
| 5-6 V power supply for the servos | Sized for your servos. Several amps for big ones like the MG996R or DS3218. |
| A webcam | A laptop's built-in camera is fine. |

**Wiring**

| PCA9685 | Pico W |
| --- | --- |
| SDA | GP4 |
| SCL | GP5 |
| VCC | 3V3 |
| GND | GND |

The servo power supply goes to the PCA9685's green screw terminal (V+ and GND).
The supply's GND must also be joined to the Pico's GND. The Pico's USB cable
goes to the computer.

The included `config.yaml` expects the motors on these channels:

| Channel | Motor | Channel | Motor |
| --- | --- | --- | --- |
| 0 | shoulder rotate (swing forward/back) | 8 | head, left corner |
| 1 | shoulder lift (out to the side) | 9 | foot rotate |
| 2 | arm rotate | 10 | thigh rotate |
| 3 | elbow | 11 | knee |
| 4 | lower arm rotate | 12 | pelvic turn (swing forward/back) |
| 5 | wrist | 13 | ankle |
| 6 | head, front corner | 14 | leg raise (out to the side) |
| 7 | head, right corner | 15 | free |

You don't need all of them. A motor that isn't plugged in just doesn't move,
and you can delete its line from `config.yaml`.

**Software**

- Python 3.9 to 3.12
- [Arduino IDE](https://www.arduino.cc/en/software) or `arduino-cli`, to put the firmware on the Pico

## Set up the Pico

1. In the Arduino IDE, add the Raspberry Pi Pico boards. Open
   *Settings > Additional boards manager URLs* and add
   `https://github.com/earlephilhower/arduino-pico/releases/download/global/package_rp2040_index.json`.
   Then install **Raspberry Pi Pico/RP2040** in the Boards Manager.
2. Install the **Adafruit PWM Servo Driver Library** in the Library Manager.
3. Open `firmware/motorcircuit/motorcircuit.ino`, pick **Raspberry Pi Pico W** as
   the board, and upload it.
4. Optional check: open the Serial Monitor at 115200 baud and type `boards`.
   It should say `Board 1 (GP4/GP5, motors 0-15): OK`. If it doesn't, upload
   `firmware/i2c_scan/i2c_scan.ino`, which lists every I2C address it finds.

**Close the Serial Monitor before you start the program.** Only one program
can use the Pico's USB port at a time.

## Run the program

**On a Mac:** double-click **Start Mannequin.command**. The first time, it
makes a Python environment and installs everything, which takes a few minutes.
After that it starts straight away. If macOS asks for camera access, allow it
and double-click again. If macOS won't open the file, right-click it and
choose *Open*.

**On Windows or Linux** (or on a Mac from Terminal):

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt      # Windows: .venv\Scripts\pip
.venv/bin/python kiosk.py                      # Windows: .venv\Scripts\python kiosk.py
```

The program finds the Pico by itself. If no Pico is plugged in, it still runs
with the motors off, so you can try the camera side on any computer. To make
sure nothing moves, add `--dry-run`.

The first run downloads the MediaPipe body and face models (about 40 MB) into
`~/.cache/arm_mimic`.

## Using the interface

The screen shows the live camera picture, mirrored like a mirror. The
robot copies **one side** of your body, set by `side:` in `config.yaml`
(`left` in the included config). That side's arm and leg are highlighted on
screen.

Whatever the camera can't see clearly is left at **neutral**, the robot's
rest position. So a photo of just your arm still works: the arm copies you
and everything else stays put.

### The kid screen

With `kid_friendly: true` in `config.yaml` (the default), the screen is made
for children:

1. **"Hi! Come and play!"** appears until someone steps into view.
2. **"Take a step back!"** means the camera can't see enough of them yet.
3. When they're in view, a big green **GO!** button appears. Click or tap it,
   or press SPACE.
4. **"Freeze like a statue!"** counts down 3-2-1 and takes the photo.
5. The robot moves into the pose and the screen says **"Ta-da! Great pose!"**
   with stars. **AGAIN!** goes round once more.

The red **DANCE!** button opens the [dance moves](#dance-moves).

On the kid screen, only SPACE, Enter, P and H do anything, so small hands on the
keyboard can't change settings. **Press G** to switch to the grown-up
screen, and G again to switch back.

### The grown-up screen

The grown-up screen shows the body tracking, a live readout of every angle the
camera measures and the motor angle each one turns into, plus a status pill
showing whether the Pico is connected.

| Key | What it does |
| --- | --- |
| SPACE or Enter | Count down and take a pose photo |
| P | Dance moves screen |
| M | Motor test: move any motor by hand |
| B | Board test: pulse every channel in turn |
| D | Diagnose: step-by-step check of the Pico, board and power |
| H | Relax: ease every motor back to neutral, then switch them off |
| 0 | Save how you're standing now as "straight" (fixes a camera that reads you as leaning) |
| L | Show or hide the serial log (every command sent to the Pico) |
| C | Reconnect to the Pico |
| F | Fullscreen on or off |
| G | Back to the kid screen |
| Esc | Leave a sub-screen |
| Q | Quit (the robot relaxes first) |

On the readout, a missing reading shows as `--  -> 90 (neutral)`, so you can
see which joints the camera lost.

**Relaxing.** On H, on quit, and after 20 seconds with nobody in view, the
robot eases back to neutral and switches its motors off so nothing strains.
The arm unwinds from the wrist up to the shoulder. If the program crashes or
the USB cable comes out, the Pico lets go of the motors by itself within 1.5
seconds.

### Dance moves

Press **P**, or tap **DANCE!** on the kid screen. Each move has its own button
and letter. It comes with one move: **M** for the Macarena.

**H** stops a move and relaxes the robot. **Esc** or **BACK** goes back.

Moves live in `moves.yaml`, and you can add your own:

```yaml
cheer:
  key: c              # the letter to press
  name: Cheer         # the button's label
  speed: 90           # degrees per second
  steps:
    - POSE 0=250 1=60 3=90 wait 0.5   # arm up, hold half a second
    - POSE 3=150
    - POSE 3=90 wait 0.3
```

Each step is a line of `motor=angle` pairs. A step only needs the motors that
change, and the rest stay where they are. `wait 0.5` holds the step for half
a second. Every move starts and ends at neutral, and all its motors move
together. The screen re-reads `moves.yaml` every time you open it, so edit,
save and press P again without restarting. If a line has a mistake, the
Moves screen says which one.

The easiest way to make a step is the [motor test](#motor-test): put the
robot in the position by hand, read the angles off the screen and type them
in.

### Motor test

Press **G**, then **M**. Every motor is listed with its channel, name, current
angle and limits.

| Key | What it does |
| --- | --- |
| W / S or up / down | Pick a motor |
| Type a number, then Enter | Send that angle |
| A / D or left / right | Move 5 degrees |
| Z / X | Move 1 degree |
| N | Back to neutral |
| Esc | Back |

An angle outside the motor's limits is kept inside them, and the screen
tells you so.

### Board test and diagnose

- **B, board test:** sends a pulse to each channel in turn. Use it to find
  which plug is on which channel.
- **D, diagnose:** checks the USB connection, the Pico's firmware, the PCA9685
  and the servo power one step at a time. It asks yes/no questions along the
  way ("did motor 3 move?").

### Saving and replaying a pose

After every photo, the terminal prints the pose as one line:

```
POSE 0=135 1=60 2=90 3=90 4=90 5=90 6=122 7=69 8=24 9=90 10=90 11=150 12=135 13=96 14=45
```

To put the robot back in that pose, start the program with it:

```bash
.venv/bin/python kiosk.py --pose "POSE 0=135 1=60 3=120 11=100"
```

The same line works as a step in `moves.yaml`.

## Fitting it to your robot

Everything about the motors is in `config.yaml`, and each setting is explained
in comments there. The main ones:

| Setting | What it does |
| --- | --- |
| `side` | Which side of the person to copy: `left` or `right`. |
| `kid_friendly` | `true` for the kid screen, `false` to start on the grown-up screen. |
| `speed_dps` | How fast motors glide, in degrees per second. |
| `one_motor_at_a_time` | `true` moves one motor at a time, which draws less current. `false` moves them all together. |
| `neutral_between_poses` | `true` returns to neutral between poses. |
| `release_after_s` | Relax after this many seconds with nobody in view (0 = never). |

Each motor has one line under `joints:`:

```yaml
elbow_bend: {channel: 3, travel: 180, pulse: [500, 2500], angle: elbow, human: [0, 90], servo: [90, 180], neutral: 90}
```

- `channel` is its plug on the PCA9685, 0-15.
- `travel` and `pulse` describe the servo: 180 or 270 degrees, and its pulse range in microseconds.
- `angle` is the body angle it copies.
- `human: [a, b]` and `servo: [x, y]` map that angle onto the servo. Body angle
  `a` becomes servo angle `x`, `b` becomes `y`, and everything in between is
  scaled. The servo never goes outside `[x, y]`.
- `neutral` is the servo angle for the rest position.
- `label` is optional: the name shown on screen.

**To set up a new robot:**

1. Use the [motor test](#motor-test) to find each motor's **neutral**, with the limb
   hanging straight and relaxed, and its safe **limits**. Write them into
   `config.yaml`.
2. **Check directions.** Double-click **Motor Check.command**, or run
   `python motor_check.py`. It moves each motor 20 degrees, tells you which way it
   should have gone, and asks whether it did. Every motor you answer `n` for
   is flipped in `config.yaml` for you. Its neutral stays where it is.
3. If a joint copies you but always by too much or too little, adjust its
   `human:` range. For example, `human: [40, 130]` on the elbow ignores the
   first 40 degrees of bend.

## Command-line options

```bash
.venv/bin/python kiosk.py [options]
```

| Option | What it does |
| --- | --- |
| `--dry-run` | Never send anything to the motors. |
| `--port PORT` | The Pico's serial port, if it isn't found by itself. |
| `--camera N` | Use camera number N (default 0). |
| `--side left/right` | Override `side:` from the config. |
| `--fullscreen` | Start fullscreen. |
| `--auto` | Hands-free: holding still for `--hold` seconds starts the countdown. |
| `--countdown S` | Countdown length in seconds (default 3). |
| `--speed DPS` | Override `speed_dps`. |
| `--pose "POSE ..."` | Go to a saved pose first. |
| `--config FILE` | Use another config file. |
| `--model lite/full/heavy` | MediaPipe model for the photo (default heavy: slowest, most accurate). |
| `--show-serial` | Print every command sent to the Pico. |

## Troubleshooting

**The board is found but nothing moves.** The servos have no power. The board's
LED only means its logic side is powered. Check that the servo supply is on,
that its wires are tight in the screw terminal (red to V+), and that it reads
5-6 V there. A powered servo is stiff and hard to turn by hand.

**"Pico not found" or the motors are off.** Close Arduino's Serial Monitor, check
the USB cable (some cables are charge-only), then press C or restart.

**A motor goes the wrong way.** Run Motor Check, or swap the two numbers in that
motor's `servo:` and adjust `human:` to match.

**It says it can't see you.** Step back until the camera can see the whole arm
or leg it should copy, shoulder or hip included. Bright, even light helps.

**The robot leans or nods when you're standing straight.** Stand straight, look
at the camera and press 0 on the grown-up screen.

**A motor buzzes or strains at the end of its range.** Narrow its `servo:` limits.

## How it works

| File | What's in it |
| --- | --- |
| `kiosk.py` | The camera screen: states, drawing, keys and buttons, dance moves |
| `arm_mimic/pose_mediapipe.py` | Runs MediaPipe Pose and the face landmarker |
| `arm_mimic/kinematics.py` | Turns 3D body points into joint angles |
| `arm_mimic/servos.py` | Reads `config.yaml`, maps angles to servos, talks to the Pico |
| `arm_mimic/robot.py` | Smooth moves, relaxing, pose lines, remembering the last position |
| `arm_mimic/neck_platform.py` | The math for the 3-servo tilting head |
| `arm_mimic/neck_ik.py`, `spm_ik_fernandez.py` | Math for an alternative geared neck (`neck_type: gears`) |
| `motor_check.py` | The direction checker |
| `moves.yaml` | Dance moves |
| `firmware/motorcircuit` | The Pico firmware |
| `firmware/i2c_scan` | An I2C scanner for checking the wiring |
| `tests/` | `pytest` tests; no camera or robot needed |

To run the tests:

```bash
.venv/bin/pip install pytest
.venv/bin/python -m pytest tests
```

## Credits

- Body and face tracking: [MediaPipe](https://developers.google.com/mediapipe) by Google (Apache 2.0).
- `arm_mimic/spm_ik_fernandez.py` is a Python port of
  [3-RRR_SPM](https://github.com/mateofernandezmier19/3-RRR_SPM) by Mateo
  Fernandez Mier (MIT License).

## License

MIT. See [LICENSE](LICENSE).
