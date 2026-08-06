# Dexkit-Surgical-Assistance

A voice- and keyboard-commanded robotic assistant for hand surgery. A UFACTORY xArm 7 holds a
surgical retractor and moves it between named setpoints (or jogs it incrementally) in response to
spoken commands. Speech is transcribed locally with Whisper and matched against a keyword grammar —
no cloud API, no LLM in the loop. A DexKit DexHand mounted on the arm grips and releases the tool.

Project run by undergraduates in the Carnegie Mellon Foam Robotics Lab, advised by Dr. Nancy Pollard.

## Demo

![Demo](docs/demo.gif)

*The xArm 7 grips a retractor with the DexHand and positions it at a mock incision. Sped up 1.5×.*

---

## Hardware

| Component | Interface |
| --- | --- |
| UFACTORY xArm 7 | Ethernet, xArm SDK over TCP |
| DexKit DexHand (6 Dynamixel motors) | USB serial, Protocol 2.0 @ 2 Mbaud |
| Intel RealSense D435i | USB, used by the vision pipeline only |

## Tech Stack

| Layer | Implementation |
| --- | --- |
| Robot control | `xarm-python-sdk` (this repo is a fork of it — see [Upstream SDK](#upstream-sdk)) |
| Speech-to-text | `faster-whisper` `tiny.en`, INT8 on CPU, greedy decode + VAD filter |
| Audio capture | `SpeechRecognition` + `pyaudio`, with an RMS loudness gate before inference |
| Command parsing | Regex/keyword matching over the transcript (`parse_command`) |
| Main GUI | Tkinter (`surgical_test/voice-movement.py`) |
| Hand control | `dynamixel_sdk` over `pyserial`; poses stored in YAML as degrees, converted to ticks at runtime |
| Standalone hand GUI | PyQt5 (`dexKit_control/NIBIB1.py`) |
| Vision | OpenCV ArUco (`opencv-contrib-python`) + `pyrealsense2`; eye-to-hand calibration via `cv2.calibrateHandEye` |

### How the main app is structured

Three threads, connected by a command queue:

- **Tk main thread** — GUI, button state, logging.
- **Listener thread** — captures mic audio, gates on RMS loudness, transcribes with Whisper,
  parses to a command, enqueues it.
- **Executor thread** — pops commands and drives the arm, so a blocking move never freezes the UI.

Preset moves are gated by a **state machine**. `STATE_TRANSITIONS` is a sparse directed graph
(`home ↔ extend ↔ engage ↔ retract`) where each edge carries its own joint speed — approach moves
run at 10 °/s, free-space moves at 60 °/s. Illegal transitions are refused rather than executed.
If the tracked state is unknown, the arm may still enter a preset when it is already within that
preset's Cartesian radius *and* per-joint tolerance.

Safety controls: spacebar soft-stop, an E-STOP button, Force Home, and Stop All — all of which
interrupt an in-flight move and clear the queue.

## Repo Layout

```
surgical_test/
  voice-movement.py        # main app: voice + keyboard xArm control, DexHand, demo loop
  gripper_poses.yaml       # DexHand open/close poses (degrees) and serial config
  cv/
    cv_aruco_test.py       # ArUco detection + incision spot generation (no robot needed)
    cv_calibration.py      # eye-to-hand calibration → T_cam_to_base.npy
    cv_calibration_points.py # alternative point-correspondence calibration
    cv_move_to_spot.py     # move the arm to a detected incision spot
    make_aruco_markers.py  # generate printable marker PNGs
    T_cam_to_base.npy      # saved camera → robot base transform
  grab/
    grab_retractor.py      # ArUco-guided approach to the retractor handle

dexKit_control/
  NIBIB1.py                # standalone PyQt5 DexHand pose GUI
  NIBIB.yaml               # pose definitions for that GUI

xarm/, example/, doc/      # vendored upstream xArm SDK (unmodified)
```

## Branches

```
main        # working demo code
vision      # RealSense depth/RGB localization experiments
deepgram    # Deepgram API for lower-latency speech-to-text
sim         # MuJoCo simulator
```

---

## Setup

### 1. Clone

```bash
git clone https://github.com/maxtlee/Dexkit-Surgical-Assistance.git
cd Dexkit-Surgical-Assistance
```

### 2. Install

Python 3.11 recommended.

**Linux / macOS**

```bash
sudo apt install portaudio19-dev python3-tk   # Linux only
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows**

Tkinter ships with the standard Python installer — make sure "tcl/tk and IDLE" is checked.

```bash
python -m venv .venv
.venv\Scripts\activate.bat      # PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Vision pipeline (macOS)**

`pyrealsense2` has no macOS pip wheel, so use a separate conda environment:

```bash
conda create -n surgical-cv python=3.13 -y
conda activate surgical-cv
conda install -c conda-forge pyrealsense2 -y
pip install opencv-contrib-python numpy
```

On Linux, `pip install pyrealsense2` works directly.

### 3. Connect the xArm

Plug in over Ethernet and power on. Set your wired adapter to a **static IPv4** address on the
robot's subnet:

| Field | Value |
| --- | --- |
| IP | 192.168.1.50 |
| Netmask | 255.255.255.0 |

The robot's default IP is **192.168.1.195** — verify with `ping 192.168.1.195`. The GUI pre-fills
its IP field from `example/wrapper/robot.conf` (gitignored, create it yourself):

```ini
[xArm]
ip = 192.168.1.195
```

### 4. Connect the DexHand

Set the serial port in `surgical_test/gripper_poses.yaml` under `config.port`
(`/dev/ttyACM0` on Linux, `/dev/cu.usbmodem*` on macOS, `COMx` on Windows). The standalone
`dexKit_control/NIBIB1.py` GUI has its own port hardcoded at `NIBIB1.py:206`.

---

## Running

### Main app

```bash
source .venv/bin/activate
python3 surgical_test/voice-movement.py
```

Click **Connect** (or **Demo Mode** to run with the arm simulated and the gripper live), pick the
mounted tool from the dropdown to apply its TCP offset, then start voice or keyboard control.

**Voice commands**

| Command | Action |
| --- | --- |
| `forward` / `backward` | ±X |
| `left` / `right` | ±Y |
| `up` / `down` | ±Z |
| `roll left/right` | ±Roll |
| `pitch up/down` | ±Pitch |
| `yaw left/right` | ±Yaw |
| `go home` / `extend` / `engage` / `retract` | Move to that preset |
| `open` / `close` | Open / close the DexHand |
| `stop` | Emergency stop |

Every jog accepts a magnitude qualifier:

| Qualifier | Translation | Rotation |
| --- | --- | --- |
| `a little` / `slightly` | 5 mm | 2° |
| *(none)* | 20 mm | 10° |
| `more` / `further` | 40 mm | 20° |
| `a lot` / `much` | 80 mm | 45° |

**Keyboard control** (after clicking *Start Keyboard Control*)

| Key | Action |
| --- | --- |
| `1` `2` `3` `4` | Home / Extend / Engage / Retract |
| `6` `7` | Open / close gripper |
| `0` | Start demo loop |
| `Space` | Soft stop |

The demo loop cycles home → extend → engage → retract, pauses, reverses, and repeats until stopped.

### Vision pipeline

```bash
conda activate surgical-cv

python3 surgical_test/cv/make_aruco_markers.py   # once; print at 4–6 cm per side
python3 surgical_test/cv/cv_aruco_test.py        # live detection (--webcam to skip RealSense)
python3 surgical_test/cv/cv_calibration.py       # eye-to-hand calibration → T_cam_to_base.npy
python3 surgical_test/cv/cv_move_to_spot.py      # keys 1–4 move the arm to spots S1–S4
```

`cv_aruco_test.py` places markers ID 0 and ID 1 at the ends of a mock incision, connects them, and
generates four evenly spaced target spots (S1–S4) along the line. Press `q` or `ESC` to quit.

### Standalone DexHand GUI

```bash
python3 dexKit_control/NIBIB1.py
```

---

## Development Notes

- **Hardware in the loop.** There is no test suite and no linting config — changes are validated by
  running against the physical arm. Use **Demo Mode** to exercise the GUI, parser, and state machine
  with the arm disconnected.
- **Tune setpoints in code.** Joint presets live in `JOINT_POSITIONS` and per-tool TCP offsets in
  `TOOL_OFFSETS`, both near the top of `voice-movement.py`. Only the "thin pointy one" offset is
  calibrated; the others are placeholders.
- **Keep the vendored SDK clean.** `xarm/`, `example/`, and `doc/` are upstream code. Project work
  belongs in `surgical_test/` and `dexKit_control/`.

## Safety

- Stay clear of the arm while it is enabled.
- Assess the workspace for collisions before running a preset move or the demo loop.
- Support the arm before unlocking joints.

## Upstream SDK

Forked from [xArm-Developer/xArm-Python-SDK](https://github.com/xArm-Developer/xArm-Python-SDK).
Upstream documentation:

- [API Document](doc/api/xarm_api.md)
- [API Code Document](doc/api/xarm_api_code.md)
- [UFACTORY ModbusTCP Manual](doc/UF_ModbusTCP_Manual.md)
