#!/usr/bin/env python3
"""
Voice-Controlled xArm — 6-DOF Cartesian
========================================
Speak simple directional commands to move the end-effector.

Step sizes:
  "a little" / "slightly" / "small"  →   5 mm
  (no qualifier)                      →  20 mm
  "more" / "further" / "a bit more"  →  40 mm
  "a lot" / "much" / "way"           →  80 mm

Translation step sizes:
  "a little" / "slightly" / "small"  →   5 mm
  (no qualifier)                      →  20 mm
  "more" / "further"                  →  40 mm
  "a lot" / "much" / "way"           →  80 mm

Rotation step sizes:
  "a little" / "slightly" / "small"  →   2°
  (no qualifier)                      →  10°
  "more" / "further"                  →  20°
  "a lot" / "much" / "way"           →  45°

Wake word (required):
  Start every utterance with "robot" or "hey robot", then the command.
  Example: "robot go home", "hey robot stop", "robot forward a little"

Voice commands (after wake word):
  "robot forward [qualifier]"        → +X
  "robot backward [qualifier]"       → -X
  "robot left [qualifier]"           → +Y
  "robot right [qualifier]"          → -Y
  "robot up [qualifier]"             → +Z
  "robot down [qualifier]"           → -Z
  "robot roll left/right [qualifier]"  → ±Roll
  "robot pitch up/down [qualifier]"    → ±Pitch
  "robot yaw left/right [qualifier]"   → ±Yaw
  "robot go home"                    → return to home position
  "robot engage"                     → move to engage position
  "robot extend"                     → move to extend position
  "robot retract"                    → move to retract position
  "robot stop"                       → emergency stop
  "robot open"                       → open DexHand gripper
  "robot close"                      → close DexHand gripper

Dependencies:
  pip install SpeechRecognition pyaudio faster-whisper rapidfuzz dynamixel-sdk
"""

import io
import os
import re
import sys
import time
import platform
import queue
import threading
import tkinter as tk
from tkinter import scrolledtext, font as tkfont, ttk
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))
sys.path.insert(0, os.path.dirname(__file__))

import arm_presets
from gui.theme import C, btn as _btn, section as _section
from gui.preset_panel import PresetQuickPanel, PresetEditorPanel
from gui.settings_panel import SettingsPanel

try:
    import speech_recognition as sr
except ImportError:
    print("ERROR: SpeechRecognition not installed. Run: pip install SpeechRecognition pyaudio")
    sys.exit(1)

from xarm.wrapper import XArmAPI

try:
    from dynamixel_sdk import PortHandler, PacketHandler
    _DYNAMIXEL_AVAILABLE = True
except ImportError:
    _DYNAMIXEL_AVAILABLE = False

try:
    from serial.tools import list_ports
except ImportError:
    list_ports = None

import yaml


# ---------------------------------------------------------------------------
# Gripper (DexHand via Dynamixel)
# ---------------------------------------------------------------------------

_POSES_FILE = os.path.join(os.path.dirname(__file__), "gripper_poses.yaml")

# Motor name → Dynamixel ID (matches NIBIB1.py Config.MOTOR_NAMES order)
_MOTOR_IDS = {
    "PinkyFlexion":   0,
    "RingFlexion":    1,
    "MiddleFlexion":  2,
    "IndexFlexion":   3,
    "ThumbAdduction": 4,
    "ThumbFlexion":   5,
}

_TICKS_PER_REV = 4096   # matches NIBIB1.py Config.TICKS_PER_REV

_ADDR_TORQUE_ENABLE    = 64
_ADDR_PROFILE_VELOCITY = 112
_ADDR_GOAL_POSITION    = 116
_ADDR_PRESENT_POSITION = 132


def _degrees_to_ticks(degrees):
    """Identical to NIBIB1.py Utility.degrees_to_ticks()."""
    return int(degrees * _TICKS_PER_REV / 360)


def _ticks_to_degrees(ticks):
    """Identical to NIBIB1.py Utility.ticks_to_degrees()."""
    return float(ticks * 360 / _TICKS_PER_REV)


def _load_gripper_config(path=_POSES_FILE):
    """Load gripper_poses.yaml and return (config_dict, poses_dict)."""
    with open(path, "r") as f:
        data = yaml.safe_load(f)
    return data.get("config", {}), data.get("poses", {})


def _pose_to_tick_list(pose_data):
    """Convert a pose's motor_degrees mapping to an ordered tick list [ID0..ID5].

    Matches NIBIB1.py HandDemoWindow.run_sequence():
      ticks = [Utility.degrees_to_ticks(val) for val in pose_values]
    """
    motor_degrees = pose_data.get("motor_degrees", {})
    return [
        _degrees_to_ticks(float(motor_degrees.get(name, 0.0)))
        for name, _ in sorted(_MOTOR_IDS.items(), key=lambda kv: kv[1])
    ]


class GripperController:
    """Controls the DexHand via Dynamixel.

    Mirrors NIBIB1.py DynamixelController: degrees in YAML → ticks at runtime,
    home offsets recorded at init, per-motor profile velocity.
    """

    def __init__(self, poses_file=_POSES_FILE):
        if not _DYNAMIXEL_AVAILABLE:
            raise RuntimeError("dynamixel_sdk not installed — run: pip install dynamixel-sdk")

        cfg, poses = _load_gripper_config(poses_file)

        port      = self._resolve_port(str(cfg.get("port", "/dev/ttyACM0")))
        baud      = int(cfg.get("baud_rate", 2_000_000))
        protocol  = float(cfg.get("protocol_version", 2.0))
        prof_vel  = int(cfg.get("profile_velocity", 100))

        self._open_ticks  = _pose_to_tick_list(poses.get("open",  {}))
        self._close_ticks = _pose_to_tick_list(poses.get("close", {}))

        self._ph = PortHandler(port)
        self.port = port
        if not self._ph.openPort():
            raise RuntimeError(f"Failed to open gripper port {port}")
        if not self._ph.setBaudRate(baud):
            raise RuntimeError("Failed to set gripper baud rate")
        self._pkt = PacketHandler(protocol)

        # Enable torque and set profile velocity per motor individually,
        # matching NIBIB1.py DynamixelController.__init__()
        for dxl_id in _MOTOR_IDS.values():
            self._pkt.write1ByteTxRx(self._ph, dxl_id, _ADDR_TORQUE_ENABLE, 1)
            self._pkt.write4ByteTxRx(self._ph, dxl_id, _ADDR_PROFILE_VELOCITY, prof_vel)

        # Record present position of each motor as home offset,
        # matching NIBIB1.py HandPoseControllerWindow.__init__():
        #   self.home_offsets = self.ctrl.get_all_positions()
        self.home_offsets = self.get_all_positions()

    @staticmethod
    def _resolve_port(configured_port):
        """Resolve configured gripper serial port, with macOS-friendly fallback."""
        env_port = os.environ.get("DEXHAND_PORT")
        if env_port:
            return env_port
        if os.path.exists(configured_port):
            return configured_port
        if platform.system().lower() != "darwin" or list_ports is None:
            return configured_port

        # Prefer USB-like serial devices and ignore bluetooth/debug pseudo ports.
        candidates = []
        for p in list_ports.comports():
            dev = (p.device or "").strip()
            desc = ((p.description or "") + " " + (p.hwid or "")).lower()
            if not dev.startswith("/dev/cu."):
                continue
            if "bluetooth" in desc or "debug" in desc:
                continue
            if any(k in desc for k in ("usb", "acm", "serial", "uart", "cp210", "ch34", "ftdi")):
                candidates.append(dev)
        return candidates[0] if candidates else configured_port

    # -- Position readback (mirrors DynamixelController.get_position) -------

    def get_position(self, dxl_id):
        """Read present position in ticks, handling two's-complement rollover."""
        present, _, _ = self._pkt.read4ByteTxRx(
            self._ph, dxl_id, _ADDR_PRESENT_POSITION
        )
        return present - 0x100000000 if present & 0x80000000 else present

    def get_all_positions(self):
        return [self.get_position(dxl_id) for _, dxl_id in
                sorted(_MOTOR_IDS.items(), key=lambda kv: kv[1])]

    # -- Position commands (mirrors DynamixelController.set_position) --------

    def _set_positions(self, tick_list):
        """Send absolute tick positions to each motor individually,
        matching NIBIB1.py DynamixelController.set_all_positions()."""
        for _, dxl_id in sorted(_MOTOR_IDS.items(), key=lambda kv: kv[1]):
            ticks = tick_list[dxl_id]
            self._pkt.write4ByteTxRx(
                self._ph, dxl_id, _ADDR_GOAL_POSITION, ticks & 0xFFFFFFFF
            )

    def open(self):
        self._set_positions(self._open_ticks)

    def close(self):
        self._set_positions(self._close_ticks)

    def disconnect(self):
        """Disable torque and close port, matching DynamixelController.close()."""
        for dxl_id in _MOTOR_IDS.values():
            self._pkt.write1ByteTxRx(self._ph, dxl_id, _ADDR_TORQUE_ENABLE, 0)
        self._ph.closePort()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SPEED = 50  # mm/s

# Joint-angle positions [j1..j7] (degrees) — loaded from arm_presets.yaml.
JOINT_POSITIONS = {}
_EDITOR_CONFIG = {}
_DEMO_CONFIG = {}

# TCP offsets per tool: [x_mm, y_mm, z_mm, roll_deg, pitch_deg, yaw_deg]
# Measured from the 7th-joint flange centre to the tool tip.
# All values are placeholders — calibrate for each physical tool.
TOOL_OFFSETS = {
    'None (flange)':  [  0,   0,   0,   0,  0,  0],
    'big curvy one':       [  180, -150,  0,   0,  0,  0],
    'thin pointy one':       [  180, -150,  0,   0,  0,  0], # only tuned for thin pointy one
    'army navy one':       [  180, -150,  0,   0,  0,  0],
}

# Reject only near-silence (0–1 RMS). Quiet laptop mics often peak ~0.01–0.02 at normal volume.
SILENCE_RMS_THRESHOLD = 0.003

# Auto-gain: boost captured audio toward this RMS before Whisper (capped to limit noise).
STT_TARGET_RMS = 0.12
STT_MAX_GAIN = 30.0

# SpeechRecognition listen() tuning (seconds unless noted).
LISTEN_TIMEOUT_S = 5.0          # max wait for speech to start
LISTEN_PHRASE_LIMIT_S = 2.5     # max length of one utterance (wake + short command)
ENERGY_THRESHOLD_SCALE = 0.55   # multiply post-calibration threshold (lower = more sensitive)

# Whisper segment confidence — tune in demo mode using STT logprob in Live Status.
MIN_AVG_LOGPROB = -1.0          # reject utterance if mean segment avg_logprob is below this
MAX_NO_SPEECH_PROB = 0.6        # reject if mean no_speech_prob exceeds this

# Fuzzy canonical-command matching (rapidfuzz token_set_ratio, 0–100).
FUZZY_MIN_SCORE = 80

# Ignore duplicate enqueues of the same command within this window (seconds).
CMD_DEBOUNCE_S = 1.5

# Step sizes for each magnitude qualifier (mm)
STEP = {
    'little':  5,
    'normal': 20,
    'more':   40,
    'lot':    80,
}

# Words that trigger each magnitude level
LITTLE_WORDS  = {'little', 'slightly', 'small', 'tiny', 'bit'}
MORE_WORDS    = {'more', 'further', 'farther', 'extra'}
LOT_WORDS     = {'lot', 'much', 'way', 'far', 'big', 'large', 'huge'}

# Maps direction keyword → unit vector (dx, dy, dz) and display label
DIRECTION_MAP = {
    'forward':  ( 1,  0,  0, 'Forward  +X'),
    'backward': (-1,  0,  0, 'Backward −X'),
    'back':     (-1,  0,  0, 'Backward −X'),
    'left':     ( 0,  1,  0, 'Left     +Y'),
    'right':    ( 0, -1,  0, 'Right    −Y'),
    'up':       ( 0,  0,  1, 'Up       +Z'),
    'down':     ( 0,  0, -1, 'Down     −Z'),
}

# Step sizes for rotation commands (degrees)
ROT_STEP = {
    'little':  2,
    'normal': 10,
    'more':   20,
    'lot':    45,
}

# Maps rotation axis keyword → (axis_index, positive_words, negative_words,
#                                positive_label, negative_label)
# Checked before DIRECTION_MAP so "yaw left" / "roll right" don't fall through
# to the translational "left" / "right" handlers.
ROTATION_MAP = {
    'roll':  (0, {'left',  'counterclockwise', 'ccw'},
                 {'right', 'clockwise',        'cw'},
                 'Roll Left   +Roll', 'Roll Right  −Roll'),
    'pitch': (1, {'up',    'forward'},
                 {'down',  'backward',         'back'},
                 'Pitch Up    +Pitch', 'Pitch Down  −Pitch'),
    'yaw':   (2, {'left',  'counterclockwise', 'ccw'},
                 {'right', 'clockwise',        'cw'},
                 'Yaw Left    +Yaw',  'Yaw Right   −Yaw'),
}

_MAG_PHRASES = ('', 'a little', 'more', 'a lot')


def _build_canonical_commands():
    """Fixed command phrases for fuzzy matching after wake-word strip."""
    cmds = ['go home', 'engage', 'extend', 'retract', 'stop', 'open', 'close']
    for keyword in DIRECTION_MAP:
        for mag in _MAG_PHRASES:
            cmds.append(f'{keyword} {mag}'.strip())
    for axis_word, (_, pos_words, neg_words, _, _) in ROTATION_MAP.items():
        for mag in _MAG_PHRASES:
            for direction in pos_words | neg_words:
                cmds.append(f'{axis_word} {direction} {mag}'.strip())
    return cmds


CANONICAL_COMMANDS = _build_canonical_commands()


# ---------------------------------------------------------------------------
# Preset-position state machine
# ---------------------------------------------------------------------------

STATE_TRANSITIONS = {}


def reload_preset_config():
    """Reload arm_presets.yaml into module-level preset dicts."""
    global _EDITOR_CONFIG, _DEMO_CONFIG
    cfg = arm_presets.load()
    arm_presets.apply_to_globals(
        cfg, JOINT_POSITIONS, STATE_TRANSITIONS, POSITION_RADII, JOINT_TOLERANCE)
    _EDITOR_CONFIG = cfg['editor']
    _DEMO_CONFIG = cfg['demo']
    return cfg


def _allowed_sources(target):
    """Return the set of source-state names that may enter `target`."""
    return {src for src, _ in STATE_TRANSITIONS.get(target, set())}


def _transition_speed(target, source):
    """Joint-speed (°/s) for source→target, or None if the edge is absent."""
    source_key = 'unknown' if source is None else source
    for src, speed in STATE_TRANSITIONS.get(target, set()):
        if src == source_key:
            return speed
    return None


def _override_speed(target):
    """Fallback speed for a proximity-override entry into `target`."""
    speeds = [s for _, s in STATE_TRANSITIONS.get(target, set())]
    return min(speeds) if speeds else 20

# Cartesian radius (mm) within which override is permitted per target preset.
POSITION_RADII = {
    'home':    500.0,
    'extend':   50.0,
    'engage':   50.0,
    'retract':  50.0,
}

# Per-joint tolerance (degrees) required for override in addition to radius.
JOINT_TOLERANCE = {
    'home':    60.0,
    'extend':  45.0,
    'engage':  45.0,
    'retract': 45.0,
}
_DEFAULT_JOINT_TOLERANCE = 45.0

reload_preset_config()


def _can_override_transition(arm, target):
    """True if the arm's current pose is close enough to `target` to override the state-machine check."""
    if arm is None or target not in JOINT_POSITIONS:
        return False
    target_joints = JOINT_POSITIONS[target]
    tol = JOINT_TOLERANCE.get(target, _DEFAULT_JOINT_TOLERANCE)

    code, current_joints = arm.get_servo_angle()
    if code != 0 or current_joints is None:
        return False
    for c, t in zip(current_joints, target_joints):
        if abs(c - t) > tol:
            return False

    code, current_pose = arm.get_position()
    if code != 0 or current_pose is None:
        return False
    code, target_pose = arm.get_forward_kinematics(
        target_joints, input_is_radian=False, return_is_radian=False)
    if code != 0 or target_pose is None:
        return False

    dx = current_pose[0] - target_pose[0]
    dy = current_pose[1] - target_pose[1]
    dz = current_pose[2] - target_pose[2]
    return (dx * dx + dy * dy + dz * dz) ** 0.5 <= POSITION_RADII.get(target, 0.0)


def _read_ip_from_conf():
    """Read the robot IP from example/wrapper/robot.conf, returning '' on failure."""
    conf_path = os.path.join(os.path.dirname(__file__), '../example/wrapper/robot.conf')
    try:
        from configparser import ConfigParser
        parser = ConfigParser()
        parser.read(conf_path)
        return parser.get('xArm', 'ip')
    except Exception:
        return ''


def _detect_magnitude(words):
    """Return the step size (mm) based on qualifier words in the utterance."""
    if words & LOT_WORDS:
        return STEP['lot']
    if words & MORE_WORDS:
        return STEP['more']
    if words & LITTLE_WORDS:
        return STEP['little']
    return STEP['normal']


def _detect_rot_magnitude(words):
    """Return the rotation step size (degrees) based on qualifier words."""
    if words & LOT_WORDS:
        return ROT_STEP['lot']
    if words & MORE_WORDS:
        return ROT_STEP['more']
    if words & LITTLE_WORDS:
        return ROT_STEP['little']
    return ROT_STEP['normal']


COMMAND_ALIASES = [
    (r'\btoes?\s+in\b',        'roll left'),
    (r'\btoes?\s+out\b',       'roll right'),
    (r'\borigin\b',            'go home'),
    (r'(?<!go\s)\bhome\b',     'go home'),
    (r'\bforeword\b',          'forward'),
    (r'\bfor\s+word\b',        'forward'),
    (r'\bbackwards\b',         'backward'),
    (r'\bengaged\b',           'engage'),
    (r'\bclothes\b',           'close'),
]

WAKE_WORD_REQUIRED = True
WAKE_PREFIXES = ('hey robot', 'hey robit', 'robot', 'robit')


def _normalize_utterance(text):
    """Lowercase, strip punctuation, collapse whitespace."""
    cleaned = re.sub(r'[^\w\s]', '', text.lower())
    return re.sub(r'\s+', ' ', cleaned).strip()


def _extract_wake_command(text):
    cleaned = _normalize_utterance(text)
    if not WAKE_WORD_REQUIRED:
        return (cleaned or None, cleaned)
    for prefix in WAKE_PREFIXES:
        if not cleaned.startswith(prefix):
            continue
        remainder = cleaned[len(prefix):].strip()
        return (remainder or None, cleaned)
    return (None, cleaned)


def _apply_aliases(cleaned):
    """Apply COMMAND_ALIASES substitutions to an already-cleaned utterance."""
    for pattern, replacement in COMMAND_ALIASES:
        cleaned = re.sub(pattern, replacement, cleaned)
    return cleaned


def _whisper_passes_confidence(seg_list):
    if not seg_list:
        return False, 0.0, 1.0
    mean_logprob = sum(s.avg_logprob for s in seg_list) / len(seg_list)
    mean_no_speech = sum(s.no_speech_prob for s in seg_list) / len(seg_list)
    ok = mean_logprob >= MIN_AVG_LOGPROB and mean_no_speech <= MAX_NO_SPEECH_PROB
    return ok, mean_logprob, mean_no_speech


def fuzzy_match_command(text):
    if not text:
        return None
    cleaned = _apply_aliases(_normalize_utterance(text))
    try:
        from rapidfuzz import fuzz, process
    except ImportError:
        return cleaned
    result = process.extractOne(cleaned, CANONICAL_COMMANDS, scorer=fuzz.token_set_ratio)
    if result is None:
        return None
    match, score, _ = result
    if score < FUZZY_MIN_SCORE:
        return None
    return match


def parse_command(text):
    cleaned = _apply_aliases(re.sub(r'[^\w\s]', '', text.lower()))
    words = set(cleaned.split())

    if cleaned == 'stop':
        return ('stop', 'Emergency Stop')
    if cleaned == 'go home':
        return ('home', 'Go Home')
    if cleaned == 'engage':
        return ('engage', 'Go to Engage')
    if cleaned == 'extend':
        return ('extend', 'Go to Extend')
    if cleaned == 'retract':
        return ('retract', 'Go to Retract')
    if cleaned == 'open':
        return ('gripper_open', 'Open Gripper')
    if cleaned == 'close':
        return ('gripper_close', 'Close Gripper')

    for axis_word, (axis_idx, pos_words, neg_words, pos_label, neg_label) in ROTATION_MAP.items():
        if axis_word in words:
            step = _detect_rot_magnitude(words)
            sign = -1 if words & neg_words else +1
            drot = [0, 0, 0]
            drot[axis_idx] = sign * step
            rot_label = neg_label if sign < 0 else pos_label
            mag_names = {ROT_STEP['little']: 'a little', ROT_STEP['normal']: '',
                         ROT_STEP['more']: 'more', ROT_STEP['lot']: 'a lot'}
            qualifier = mag_names.get(step, '')
            label = f"{rot_label}  {qualifier}({step}°)".strip()
            return ('rotate', drot[0], drot[1], drot[2], label)

    for keyword, (ux, uy, uz, base_label) in DIRECTION_MAP.items():
        if keyword in words:
            step = _detect_magnitude(words)
            dx, dy, dz = ux * step, uy * step, uz * step
            mag_names = {STEP['little']: 'a little', STEP['normal']: '',
                         STEP['more']: 'more', STEP['lot']: 'a lot'}
            qualifier = mag_names.get(step, '')
            label = f"{base_label}  {qualifier}({step} mm)".strip()
            return ('move', dx, dy, dz, label)

    return None


def _cmd_label(cmd):
    return cmd[-1] if cmd else '—'


def _audio_rms(audio_array):
    if audio_array.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(audio_array ** 2)))


def _boost_audio_for_stt(audio_array, target_rms=STT_TARGET_RMS, max_gain=STT_MAX_GAIN):
    rms = _audio_rms(audio_array)
    if rms < 1e-6:
        return audio_array, 1.0, rms
    gain = min(target_rms / rms, max_gain)
    boosted = np.clip(audio_array * gain, -1.0, 1.0)
    return boosted, gain, rms


# ---------------------------------------------------------------------------
# Background threads
# ---------------------------------------------------------------------------

def listen_loop(cmd_queue, stop_event, on_mic_state, on_heard, on_pipeline=None):
    def _pipe(stage, detail=''):
        if on_pipeline is not None:
            on_pipeline(stage, detail)
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        on_mic_state("ERROR: run  pip install faster-whisper")
        return

    on_mic_state("Loading Whisper model…")
    whisper_model = WhisperModel("tiny.en", device="cpu", compute_type="int8")

    r = sr.Recognizer()
    r.pause_threshold = 0.5
    r.phrase_threshold = 0.1
    r.non_speaking_duration = 0.3

    mic_kw = {}
    mic_env = os.environ.get("VOICE_MIC_DEVICE_INDEX")
    if mic_env is not None:
        try:
            mic_kw["device_index"] = int(mic_env)
        except ValueError:
            on_mic_state(f"Invalid VOICE_MIC_DEVICE_INDEX: {mic_env!r}")
            return

    try:
        mic = sr.Microphone(**mic_kw)
    except Exception as e:
        on_mic_state(f"Mic error: {e}")
        return

    _PROMPT = ("robot go home, robot stop, robot engage, robot extend, robot retract, "
               "robot open, robot close, robot move forward a little, robot move left, "
               "robot roll left, robot pitch up, robot yaw right, hey robot go home")

    last_enqueued = {'cmd': None, 't': 0.0}

    def _should_enqueue(cmd):
        if cmd is None:
            return False
        now = time.time()
        if cmd == last_enqueued['cmd'] and (now - last_enqueued['t']) < CMD_DEBOUNCE_S:
            return False
        last_enqueued['cmd'] = cmd
        last_enqueued['t'] = now
        return True

    with mic as source:
        on_mic_state("Calibrating microphone… (stay quiet 1 s)")
        r.adjust_for_ambient_noise(source, duration=1)
        r.energy_threshold = max(100, int(r.energy_threshold * ENERGY_THRESHOLD_SCALE))
        r.dynamic_energy_threshold = False
        on_mic_state("● Listening…")

        while not stop_event.is_set():
            _pipe('waiting', 'Speak now — waiting for a phrase')
            try:
                audio = r.listen(
                    source,
                    timeout=LISTEN_TIMEOUT_S,
                    phrase_time_limit=LISTEN_PHRASE_LIMIT_S,
                )
            except sr.WaitTimeoutError:
                on_mic_state(f"● Listening… (no speech in {LISTEN_TIMEOUT_S:.0f} s)")
                _pipe('timeout', f'No phrase captured in {LISTEN_TIMEOUT_S:.0f} s — speak closer to the mic')
                continue
            except Exception as e:
                on_mic_state(f"Listen error: {e}")
                _pipe('audio_reject', f'Mic capture error: {e}')
                continue

            try:
                wav_bytes = audio.get_wav_data(convert_rate=16000, convert_width=2)
                audio_array = np.frombuffer(wav_bytes[44:], dtype=np.int16).astype(np.float32) / 32768.0
                duration_s = len(audio.frame_data) / float(audio.sample_rate)
                rms = _audio_rms(audio_array)
            except Exception as e:
                on_mic_state("● Listening…")
                _pipe('audio_reject', f'Audio decode error: {e}')
                continue

            if rms < SILENCE_RMS_THRESHOLD:
                on_mic_state(f"● Listening… (silence, RMS {rms:.3f})")
                _pipe('audio_reject', f'Near-silence — RMS {rms:.3f} < {SILENCE_RMS_THRESHOLD}')
                continue

            audio_for_stt, gain, _ = _boost_audio_for_stt(audio_array)
            rms_out = _audio_rms(audio_for_stt)
            _pipe('audio', f'Heard {duration_s:.1f}s  RMS={rms:.3f}  gain×{gain:.1f} → {rms_out:.3f}')

            on_mic_state("● Transcribing…")
            _pipe('stt_start', 'Running Whisper…')

            try:
                segments_iter, _ = whisper_model.transcribe(
                    audio_for_stt,
                    language="en",
                    initial_prompt=_PROMPT,
                    beam_size=1,
                    vad_filter=False,
                    condition_on_previous_text=False,
                )
                seg_list = list(segments_iter)
                conf_ok, mean_logprob, mean_no_speech = _whisper_passes_confidence(seg_list)
                text = " ".join(s.text for s in seg_list).lower().strip()
            except Exception as e:
                on_mic_state("● Listening…")
                _pipe('stt_error', str(e))
                on_heard(f"(error: {e})", None)
                continue

            if not text:
                on_mic_state("● Listening…")
                _pipe('stt', '')
                _pipe('parse', 'Skipped — Whisper returned no text')
                on_heard("(unclear)", None)
                continue

            stt_detail = f'"{text}"  logprob={mean_logprob:.2f}  no_speech={mean_no_speech:.2f}'
            _pipe('stt', stt_detail)

            if not conf_ok:
                on_mic_state("● Listening…")
                _pipe('parse', f'Low confidence — logprob={mean_logprob:.2f} (min {MIN_AVG_LOGPROB}) or no_speech={mean_no_speech:.2f} (max {MAX_NO_SPEECH_PROB})')
                on_heard(text, None)
                continue

            command_text, _ = _extract_wake_command(text)
            if command_text is None:
                if WAKE_WORD_REQUIRED:
                    _pipe('parse', 'Ignored — start with "robot" (e.g. robot go home)')
                on_heard(text, None, no_wake=True)
                on_mic_state("● Listening…")
                continue

            canonical = fuzzy_match_command(command_text)
            if canonical is None:
                _pipe('parse', f'No fuzzy match for "{command_text}" (min score {FUZZY_MIN_SCORE})')
                on_heard(text, None)
                on_mic_state("● Listening…")
                continue

            cmd = parse_command(canonical)
            if cmd is not None:
                fuzzy_note = f' (canonical: "{canonical}")' if canonical != command_text else ''
                _pipe('parse', f'OK → {_cmd_label(cmd)}{fuzzy_note}')
            else:
                _pipe('parse', f'No matching command for "{canonical}"')

            on_heard(text, cmd)

            if cmd is not None:
                if _should_enqueue(cmd):
                    cmd_queue.put(cmd)
                else:
                    _pipe('parse', f'Debounced duplicate — {_cmd_label(cmd)} within {CMD_DEBOUNCE_S:.1f}s')

            on_mic_state("● Listening…")

    on_mic_state("Stopped")


def execute_loop(arm, gripper, cmd_queue, stop_event,
                 on_active, on_done, on_log,
                 get_state, set_state, on_illegal, estop_event):
    while not stop_event.is_set():
        try:
            cmd = cmd_queue.get(timeout=0.5)
        except queue.Empty:
            continue

        label = _cmd_label(cmd)
        kind = cmd[0]
        on_active(label)

        try:
            if kind in ('gripper_open', 'gripper_close'):
                if gripper is None:
                    on_log(f"[DEMO] Would execute: {label}")
                    import time; time.sleep(0.4)
                else:
                    on_log(f"Executing: {label}")
                    if kind == 'gripper_open':
                        gripper.open()
                    else:
                        gripper.close()

            elif kind == 'stop':
                if arm is None:
                    on_log(f"[DEMO] Would execute: {label}")
                else:
                    on_log(f"Executing: {label}")
                    arm.emergency_stop()
                set_state(None)

            elif kind == 'force_home':
                speed = 20
                if arm is None:
                    on_log(f"[DEMO] Would execute: {label} @ {speed}°/s")
                    import time; time.sleep(0.4)
                else:
                    on_log(f"FORCE: {label} @ {speed}°/s (bypassing state machine)")
                    arm.set_servo_angle(
                        angle=JOINT_POSITIONS['home'],
                        speed=speed, wait=True,
                    )
                if estop_event.is_set():
                    on_log("Force Home interrupted by stop — state cleared.")
                    set_state(None)
                    estop_event.clear()
                else:
                    set_state('home')

            elif kind in ('home', 'extend', 'engage', 'retract'):
                target = kind
                current = get_state()
                speed = _transition_speed(target, current)
                legal = speed is not None
                override = False if legal else _can_override_transition(arm, target)

                if not legal and not override:
                    on_log(f"ILLEGAL transition blocked: {current or 'unknown'} → {target}")
                    on_illegal(target, current)
                else:
                    if override:
                        speed = _override_speed(target)
                        on_log(f"Override allowed for '{target}' (within radius + joint tolerance). Using fallback speed {speed}°/s.")
                    if arm is None:
                        on_log(f"[DEMO] Would execute: {label} @ {speed}°/s")
                        import time; time.sleep(0.4)
                    else:
                        on_log(f"Executing: {label} @ {speed}°/s")
                        arm.set_servo_angle(
                            angle=JOINT_POSITIONS[target],
                            speed=speed, wait=True,
                        )
                    if estop_event.is_set():
                        on_log(f"Move to '{target}' interrupted by stop — state cleared.")
                        set_state(None)
                        estop_event.clear()
                    else:
                        set_state(target)

            elif kind == 'move':
                _, dx, dy, dz, _ = cmd
                if arm is None:
                    on_log(f"[DEMO] Would execute: {label}")
                    import time; time.sleep(0.4)
                else:
                    on_log(f"Executing: {label}")
                    arm.set_position(
                        x=dx, y=dy, z=dz, roll=0, pitch=0, yaw=0, relative=True, speed=SPEED, wait=True,
                    )
                set_state(None)

            elif kind == 'rotate':
                _, droll, dpitch, dyaw, _ = cmd
                if arm is None:
                    on_log(f"[DEMO] Would execute: {label}")
                    import time; time.sleep(0.4)
                else:
                    on_log(f"Executing: {label}")
                    arm.set_position(
                        x=0, y=0, z=0, roll=droll, pitch=dpitch, yaw=dyaw, relative=True, speed=SPEED, wait=True,
                    )
                set_state(None)

        except Exception as e:
            on_log(f"Execution error on '{label}': {e}")
        finally:
            on_done()


# ---------------------------------------------------------------------------
# Main Application Window
# ---------------------------------------------------------------------------

class MainWindow:
    def __init__(self, root):
        self.root = root
        self.root.title("xArm Voice Control Console")
        self.root.geometry("1100x780")
        self.root.configure(bg=C['bg'])

        self.arm = None
        self._session_active = False

        self.cmd_queue = queue.Queue()
        self.listen_stop_event = threading.Event()
        self.exec_stop_event = threading.Event()
        self.estop_event = threading.Event()
        self.demo_stop_event = threading.Event()

        self.voice_thread = None
        self.exec_thread = None
        self.demo_thread = None

        self.ip_var = tk.StringVar(value=_read_ip_from_conf() or "192.168.1.226")
        self.tool_var = tk.StringVar(value='thin pointy one')

        self.current_state = None
        self._state_lock = threading.Lock()
        self._connecting = False

        try:
            self.gripper = GripperController()
        except Exception as e:
            self.gripper = None
            self._gripper_init_error = str(e)
        else:
            self._gripper_init_error = None

        self._build_ui()
        
        # Keyboard Bindings
        self.root.bind_all('<space>', self._on_space_stop)
        self.root.bind_all('<Up>', self._on_arrow_keypress)
        self.root.bind_all('<Down>', self._on_arrow_keypress)
        self.root.bind_all('<Left>', self._on_arrow_keypress)
        self.root.bind_all('<Right>', self._on_arrow_keypress)

    def _on_arrow_keypress(self, event):
        """
        Handles arrow keypresses to execute a 5 mm relative move.
        Up/Down arrows map to +/- Z, Left/Right arrows map to +/- Y.
        """
        if not self._session_active:
            return

        # Suppress movements if the user is actively typing inside an editable text box
        focused = self.root.focus_get()
        if isinstance(focused, (tk.Entry, tk.Text)):
            try:
                if str(focused.cget('state')) == 'normal':
                    return
            except tk.TclError:
                pass

        # Map keys to 5mm direction vectors: (dx, dy, dz, label)
        key_mapping = {
            'Up':    (0,  0,  5, 'KB Up (+5 mm)'),
            'Down':  (0,  0, -5, 'KB Down (−5 mm)'),
            'Left':  (0,  5,  0, 'KB Left (+5 mm)'),
            'Right': (0, -5,  0, 'KB Right (−5 mm)'),
        }

        if event.keysym in key_mapping:
            dx, dy, dz, label = key_mapping[event.keysym]
            cmd = ('move', dx, dy, dz, label)
            
            self.cmd_queue.put(cmd)
            self._enqueue_display(cmd)
            self._log(f'Keyboard shortcut: {label}')

    def _on_space_stop(self, event):
        focused = self.root.focus_get()
        if isinstance(focused, (tk.Entry, tk.Text)):
            try:
                if str(focused.cget('state')) == 'normal':
                    return
            except tk.TclError:
                pass
        if self._session_active:
            self._on_soft_stop()

    def _on_soft_stop(self):
        self.estop_event.set()
        self.demo_stop_event.set()
        if self.arm:
            self.arm.set_state(4)
            self.arm.set_state(0)
            self._log("Soft stop — motion halted, robot ready for new commands.")
        else:
            self._log("[DEMO] Soft stop simulated.")
        self._set_state(None)
        self._set_active('—')
        self.queue_listbox.delete(0, 'end')
        self._drain_cmd_queue()

    def _drain_cmd_queue(self):
        while not self.cmd_queue.empty():
            try:
                self.cmd_queue.get_nowait()
            except queue.Empty:
                break
            else:
                self.cmd_queue.task_done()

    # --- UI construction ---------------------------------------------------
    def _build_ui(self):
        W = self.root
        menubar = tk.Menu(W)
        cmd_menu = tk.Menu(menubar, tearoff=0)
        cmd_menu.add_command(label='Wake word required: "robot ..." or "hey robot ..."', state='disabled')
        cmd_menu.add_separator()
        cmd_menu.add_command(label='Qualifiers (translation): a little = 5mm | normal = 20mm | more = 40mm | a lot = 80mm', state='disabled')
        cmd_menu.add_command(label='Qualifiers (rotation): a little = 2° | normal = 10° | more = 20° | a lot = 45°', state='disabled')
        cmd_menu.add_separator()
        cmd_menu.add_command(label='"robot forward [qualifier]" → +X', state='disabled')
        cmd_menu.add_command(label='"robot backward [qualifier]" → -X', state='disabled')
        cmd_menu.add_command(label='"robot left [qualifier]" → +Y', state='disabled')
        cmd_menu.add_command(label='"robot right [qualifier]" → -Y', state='disabled')
        cmd_menu.add_command(label='"robot up [qualifier]" → +Z', state='disabled')
        cmd_menu.add_command(label='"robot down [qualifier]" → -Z', state='disabled')
        cmd_menu.add_separator()
        cmd_menu.add_command(label='"robot roll left/right [qualifier]" → ±Roll', state='disabled')
        cmd_menu.add_command(label='"robot pitch up/down [qualifier]" → ±Pitch', state='disabled')
        cmd_menu.add_command(label='"robot yaw left/right [qualifier]" → ±Yaw', state='disabled')
        cmd_menu.add_separator()
        cmd_menu.add_command(label='"robot go home" → return to home position', state='disabled')
        cmd_menu.add_command(label='"robot engage" → move to engage position', state='disabled')
        cmd_menu.add_command(label='"robot extend" → move to extend position', state='disabled')
        cmd_menu.add_command(label='"robot retract" → move to retract position', state='disabled')
        cmd_menu.add_command(label='"robot stop" → emergency stop', state='disabled')
        cmd_menu.add_separator()
        cmd_menu.add_command(label='"robot open" → open DexHand gripper', state='disabled')
        cmd_menu.add_command(label='"robot close" → close DexHand gripper', state='disabled')
        menubar.add_cascade(label='Commands', menu=cmd_menu)
        W.config(menu=menubar)

        hdr = tk.Frame(W, bg='#C41230', pady=16)
        hdr.pack(fill='x')
        tk.Label(hdr, text="xArm Voice Control", bg='#C41230', fg='#ffffff', font=('Helvetica', 22, 'bold')).pack(side='left', padx=20)
        self.status_badge = tk.Label(hdr, text=" OFFLINE ", bg='#8f0d22', fg='#ffffff', font=('Helvetica', 10, 'bold'), padx=8, pady=4)
        self.status_badge.pack(side='right', padx=20, pady=6)

        main = tk.Frame(W, bg=C['bg'])
        main.pack(fill='both', expand=True, padx=16, pady=8)
        style = ttk.Style()
        style.theme_use('default')
        style.configure('TNotebook', background=C['bg'], borderwidth=0)
        style.configure('TNotebook.Tab', background=C['grey'], foreground=C['text'], padding=[12, 6])
        style.map('TNotebook.Tab', background=[('selected', C['accent_dk'])])
        notebook = ttk.Notebook(main)
        notebook.pack(fill='both', expand=True)

        tab_control = tk.Frame(notebook, bg=C['bg'])
        tab_activity = tk.Frame(notebook, bg=C['bg'])
        tab_presets = tk.Frame(notebook, bg=C['bg'])
        tab_settings = tk.Frame(notebook, bg=C['bg'])
        notebook.add(tab_control, text="Control Interface")
        notebook.add(tab_activity, text="Activity Log")
        notebook.add(tab_presets, text="Preset Editor")
        notebook.add(tab_settings, text="System Configurations")

        control_body = tk.Frame(tab_control, bg=C['bg'])
        control_body.pack(fill='both', expand=True)
        P = dict(padx=12, pady=(4, 0))

        # ── Connection Panel ────────────────────────────────────────────────
        c_out, c_in = _section(control_body, "Robot Connection")
        c_out.pack(fill='x', pady=(8, 0), **P)
        crow = tk.Frame(c_in, bg=C['surface'])
        crow.pack(fill='x', padx=12, pady=10)
        tk.Label(crow, text="Robot IP", bg=C['surface'], fg=C['subtext'], font=('Helvetica', 11)).grid(row=0, column=0, sticky='w', padx=(0, 8))
        self.ip_entry = tk.Entry(crow, textvariable=self.ip_var, bg=C['bg'], fg=C['text'], insertbackground=C['text'], font=('Helvetica', 11), width=15, relief='flat', bd=4)
        self.ip_entry.grid(row=0, column=1, padx=(0, 12))
        self.btn_connect = _btn(crow, "Connect", self._on_connect, C['green'], C['green_dk'])
        self.btn_connect.grid(row=0, column=2, padx=4)
        self.btn_demo = _btn(crow, "Demo Mode", self._on_demo, C['orange'], C['orange_dk'])
        self.btn_demo.grid(row=0, column=3, padx=4)
        self.btn_disconnect = _btn(crow, "Disconnect", self._on_disconnect, C['grey'], C['grey_dk'], state='disabled')
        self.btn_disconnect.grid(row=0, column=4, padx=4)

        # ── Tool TCP Offset ──────────────────────────────────────────────────
        t_out, t_in = _section(control_body, "Tool TCP Offset")
        t_out.pack(fill='x', pady=(4, 0), **P)
        trow = tk.Frame(t_in, bg=C['surface'])
        trow.pack(fill='x', padx=12, pady=10)
        tk.Label(trow, text="Active tool", bg=C['surface'], fg=C['subtext'], font=('Helvetica', 11)).grid(row=0, column=0, sticky='w', padx=(0, 8))
        tool_menu = tk.OptionMenu(trow, self.tool_var, *TOOL_OFFSETS.keys(), command=self._on_tool_changed)
        tool_menu.config(bg=C['border'], fg=C['text'], activebackground=C['surface'], activeforeground=C['text'], font=('Helvetica', 11), relief='flat', highlightthickness=0, bd=0)
        tool_menu['menu'].config(bg=C['surface'], fg=C['text'], activebackground='#C41230', activeforeground=C['text'], font=('Helvetica', 11))
        tool_menu.grid(row=0, column=1, padx=(0, 12))
        self.tcp_offset_label = tk.Label(trow, text=self._offset_str(self.tool_var.get()), bg=C['surface'], fg=C['subtext'], font=('Courier', 11), anchor='w')
        self.tcp_offset_label.grid(row=0, column=2, sticky='w', padx=(0, 12))
        _btn(trow, "Apply Now", lambda: self._apply_tcp_offset(log=True), C['green'], C['green_dk'], width=10).grid(row=0, column=3, padx=4)

        # ── Presets ─────────────────────────────────────────────────────────
        p_out, p_in = _section(control_body, "Presets")
        p_out.pack(fill='x', pady=(4, 0), **P)
        tuner_kwargs = dict(
            joint_ranges=arm_presets.JOINT_SLIDER_RANGES, get_presets=lambda: JOINT_POSITIONS, get_arm=lambda: self.arm,
            is_session_active=lambda: self._session_active, on_log=self._log, on_save=self._on_save_preset, on_reload=self._reload_presets,
            get_test_speed=lambda: _EDITOR_CONFIG.get('test_speed', 20), get_allowed_sources=_allowed_sources, get_state=self._get_state,
        )
        self.preset_panel = PresetQuickPanel(p_in, self._on_preset_button, self._on_gripper_button, tuner_kwargs)
        self.preset_panel.pack(fill='x', padx=12, pady=10)

        # ── Live Status ─────────────────────────────────────────────────────
        s_out, s_in = _section(control_body, "Live Status")
        s_out.pack(fill='both', expand=True, pady=(4, 8), **P)
        grid = tk.Frame(s_in, bg=C['surface'])
        grid.pack(fill='both', expand=True, padx=12, pady=10)
        grid.columnconfigure(1, weight=1)

        def _stat_row(r, label_txt, val_txt="—"):
            lbl = tk.Label(grid, text=label_txt, bg=C['surface'], fg=C['text'], font=('Helvetica', 11, 'bold'), anchor='w', width=10)
            lbl.grid(row=r, column=0, sticky='nw', pady=4)

        _stat_row(0, "Mic Status")
        self.mic_var = tk.StringVar(value="Offline")
        self.mic_label = tk.Label(grid, textvariable=self.mic_var, bg=C['surface'], fg=C['subtext'], font=('Helvetica', 11, 'bold'), anchor='w')
        self.mic_label.grid(row=0, column=1, sticky='w', padx=8)

        _stat_row(1, "Audio")
        self.audio_var = tk.StringVar(value="—")
        self.audio_label = tk.Label(grid, textvariable=self.audio_var, bg=C['surface'], fg=C['subtext'], font=('Courier', 11), anchor='w')
        self.audio_label.grid(row=1, column=1, sticky='w', padx=8)

        _stat_row(2, "STT")
        self.stt_var = tk.StringVar(value="—")
        self.stt_label = tk.Label(grid, textvariable=self.stt_var, bg=C['surface'], fg=C['subtext'], font=('Courier', 11), anchor='w', wraplength=520, justify='left')
        self.stt_label.grid(row=2, column=1, sticky='w', padx=8)

        _stat_row(3, "Parse")
        self.parse_var = tk.StringVar(value="—")
        self.parse_label = tk.Label(grid, textvariable=self.parse_var, bg=C['surface'], fg=C['subtext'], font=('Courier', 11), anchor='w', wraplength=520, justify='left')
        self.parse_label.grid(row=3, column=1, sticky='w', padx=8)

        _stat_row(4, "Heard")
        self.heard_var = tk.StringVar(value="—")
        self.heard_label = tk.Label(grid, textvariable=self.heard_var, bg=C['surface'], fg=C['text'], font=('Helvetica', 12), anchor='w')
        self.heard_label.grid(row=4, column=1, sticky='w', padx=8)

        _stat_row(5, "Active")
        self.active_var = tk.StringVar(value="—")
        self.active_label = tk.Label(grid, textvariable=self.active_var, bg=C['grey'], fg=C['text'], font=('Helvetica', 14, 'bold'), anchor='w', padx=12, pady=6, width=28)
        self.active_label.grid(row=5, column=1, sticky='w', padx=8, pady=(4, 0))

        # ── Activity tab: queue + log ───────────────────────────────────────
        bot_out, bot_in = _section(tab_activity, "Activity")
        bot_out.pack(fill='both', expand=True, pady=(4, 8), **P)
        bot_in.columnconfigure(0, weight=1)
        bot_in.columnconfigure(1, weight=3)
        bot_in.rowconfigure(0, weight=1)

        q_wrap = tk.Frame(bot_in, bg=C['surface'])
        q_wrap.grid(row=0, column=0, sticky='nsew', padx=(12, 4), pady=12)
        tk.Label(q_wrap, text="Queue", bg=C['surface'], fg=C['subtext'], font=('Helvetica', 10, 'bold')).pack(anchor='w', pady=(0, 4))
        self.queue_listbox = tk.Listbox(q_wrap, bg=C['bg'], fg=C['text'], selectbackground=C['border'], highlightthickness=0, font=('Courier', 11), relief='flat', bd=4)
        self.queue_listbox.pack(fill='both', expand=True)

        log_wrap = tk.Frame(bot_in, bg=C['surface'])
        log_wrap.grid(row=0, column=1, sticky='nsew', padx=(4, 12), pady=12)
        tk.Label(log_wrap, text="History Log", bg=C['surface'], fg=C['subtext'], font=('Helvetica', 10, 'bold')).pack(anchor='w', pady=(0, 4))
        self.status_log = scrolledtext.ScrolledText(log_wrap, bg=C['bg'], fg=C['text'], insertbackground=C['text'], highlightthickness=0, font=('Courier', 10), relief='flat', bd=4, state='disabled')
        self.status_log.pack(fill='both', expand=True)

        # ── Preset Editor Tab ────────────────────────────────────────────────
        self.editor_panel = PresetEditorPanel(tab_presets, tuner_kwargs)
        self.editor_panel.pack(fill='both', expand=True, padx=16, pady=12)

        # ── Settings Tab ─────────────────────────────────────────────────────
        self.settings_panel = SettingsPanel(
            tab_settings, on_start_voice=self._on_start, on_stop_voice=self._on_stop,
            on_start_demo=self._on_start_demo_loop, on_stop_demo=self._on_stop_demo_loop,
            on_force_home=self._on_force_home, on_estop=self._on_estop,
            demo_config_getter=lambda: _DEMO_CONFIG,
        )
        self.settings_panel.pack(fill='both', expand=True, padx=16, pady=12)
        self.btn_start = self.settings_panel.btn_start_voice
        self.btn_start_kb = self.settings_panel.btn_stop_voice
        self.btn_start_demo = self.settings_panel.btn_start_demo
        self.btn_stop_demo = self.settings_panel.btn_stop_demo
        self.btn_stop_all = self.settings_panel.btn_stop_all
        self.btn_force_home = self.settings_panel.btn_force_home
        self.btn_estop = self.settings_panel.btn_estop

        # ── Built-in Commands Quick Reference ──────────────────────────────
        ref_out, ref_in = _section(control_body, "Voice Commands Quick Reference")
        ref_out.pack(fill='x', side='bottom', pady=(4, 8), **P)
        commands = [
            ('robot forward [qualifier]', 'move end-effector along +X axis (qualifiers: a little = 5mm | normal = 20mm | more = 40mm | a lot = 80mm)'),
            ('robot roll left [qualifier]', 'rotate end-effector around X axis (qualifiers: a little = 2° | normal = 10° | more = 20° | a lot = 45°)'),
            ('robot go home', 'safely return to the home pose via automated sequence'),
            ('robot stop', 'emergency stop'),
            ('robot open', 'open DexHand gripper'),
            ('robot close', 'close DexHand gripper'),
        ]
        ref_grid = tk.Frame(ref_in, bg=C['surface'])
        ref_grid.pack(fill='x', padx=12, pady=10)
        ref_grid.columnconfigure(0, minsize=220)
        ref_grid.columnconfigure(1, weight=1)
        for i, (cmd_txt, desc) in enumerate(commands):
            tk.Label(ref_grid, text=f'"{cmd_txt}"', bg=C['surface'], fg='#C41230', font=('Courier', 12, 'bold'), anchor='w').grid(row=i, column=0, sticky='w', pady=2)
            tk.Label(ref_grid, text=f' -> {desc}', bg=C['surface'], fg=C['subtext'], font=('Helvetica', 12), anchor='w').grid(row=i, column=1, sticky='w', pady=2)

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.root.after(
            100, lambda: (
                self._log(f"Gripper connected on {self.gripper.port}.") if self.gripper is not None else self._log(f"Gripper not connected: {self._gripper_init_error}")
            ),
        )

    # --- Thread-safe GUI updates -------------------------------------------
    def _set_mic_state(self, text):
        self.root.after(0, lambda: self.mic_var.set(text))

    def _reset_voice_diagnostics(self):
        self.audio_var.set('—')
        self.stt_var.set('—')
        self.parse_var.set('—')
        self.heard_var.set('—')
        for lbl in (self.audio_label, self.stt_label, self.parse_label, self.heard_label):
            lbl.config(fg=C['subtext'])

    def _on_pipeline(self, stage, detail):
        _OK = '#4ade80'
        _FAIL = '#f87171'
        _BUSY = '#fbbf24'

        def _update():
            if stage == 'waiting':
                self.audio_var.set('Waiting for speech…')
                self.audio_label.config(fg=C['subtext'])
            elif stage == 'timeout':
                self.audio_var.set(detail)
                self.audio_label.config(fg=_BUSY)
            elif stage == 'audio':
                self.audio_var.set(detail)
                self.audio_label.config(fg=_OK)
            elif stage == 'audio_reject':
                self.audio_var.set(detail)
                self.audio_label.config(fg=_FAIL)
                self.stt_var.set('—')
                self.parse_var.set('—')
            elif stage == 'stt_start':
                self.stt_var.set(detail)
                self.stt_label.config(fg=_BUSY)
            elif stage == 'stt':
                self.stt_var.set(detail)
                self.stt_label.config(fg=_OK)
            elif stage == 'stt_error':
                self.stt_var.set(f"Whisper Error: {detail}")
                self.stt_label.config(fg=_FAIL)
                self.parse_var.set('—')
            elif stage == 'parse':
                self.parse_var.set(detail)
                if detail.startswith('OK'):
                    self.parse_label.config(fg=_OK)
                else:
                    self.parse_label.config(fg=_FAIL)
        self.root.after(0, _update)

    def _set_heard(self, raw_text, cmd, no_wake=False):
        def _update():
            self.heard_var.set(f'"{raw_text}"')
            if cmd is not None:
                self.heard_label.config(fg='#4ade80')
            elif no_wake:
                self.heard_label.config(fg=C['subtext'])
            else:
                self.heard_label.config(fg='#f87171')
        self.root.after(0, _update)

    def _set_active(self, label):
        def _update():
            self.active_var.set(label)
            if label == '—':
                self.active_label.config(bg=C['grey'])
            elif 'Stop' in label:
                self.active_label.config(bg=C['red_dk'])
            else:
                self.active_label.config(bg=C['accent_dk'])
        self.root.after(0, _update)

    def _on_cmd_done(self):
        def _update():
            self.active_var.set('—')
            self.active_label.config(bg=C['grey'])
            if self.queue_listbox.size() > 0:
                self.queue_listbox.delete(0)
        self.root.after(0, _update)

    def _enqueue_display(self, cmd):
        def _update():
            self.queue_listbox.insert('end', _cmd_label(cmd))
        self.root.after(0, _update)

    def _log(self, msg):
        def _append():
            self.status_log.config(state='normal')
            self.status_log.insert('end', msg + '\n')
            self.status_log.see('end')
            self.status_log.config(state='disabled')
        self.root.after(0, _append)

    # --- on_heard callback (called from listen thread) ---------------------
    def _on_heard(self, raw_text, cmd, no_wake=False):
        self._set_heard(raw_text, cmd, no_wake=no_wake)
        if cmd is not None:
            self._log(f'Queued: {_cmd_label(cmd)} ("{raw_text}")')
            self._enqueue_display(cmd)
        elif no_wake:
            self._log(f'Ignored (no wake word): "{raw_text}"')
        else:
            self._log(f'Unrecognised: "{raw_text}"')

    # --- Button callbacks --------------------------------------------------
    def _on_preset_button(self, kind, label):
        if not self._session_active:
            self._log('Presets — connect or start Demo Mode first.')
            return
        self.preset_panel.clear_blocked()
        cmd = (kind, label)
        self.cmd_queue.put(cmd)
        self._enqueue_display(cmd)
        self._log(f'Preset button: {label}')

    def _on_gripper_button(self, kind, label):
        if not self._session_active:
            return
        cmd = (kind, label)
        self.cmd_queue.put(cmd)
        self._enqueue_display(cmd)
        self._log(f'Gripper button: {label}')

    def _on_save_preset(self, name, joints):
        arm_presets.save_preset(
            arm_presets.presets_path(), name, joints, transitions=STATE_TRANSITIONS,
            position_radii=POSITION_RADII, joint_tolerance=JOINT_TOLERANCE, demo=_DEMO_CONFIG, editor=_EDITOR_CONFIG,
        )
        self.preset_panel.on_presets_reloaded()

    def _reload_presets(self):
        reload_preset_config()
        self.preset_panel.on_presets_reloaded()
        self.editor_panel.on_presets_reloaded()

    def _offset_str(self, tool):
        o = TOOL_OFFSETS.get(tool, [0]*6)
        return f"X:{o[0]:+4} Y:{o[1]:+4} Z:{o[2]:+4} R:{o[3]:+4} P:{o[4]:+4} Y:{o[5]:+4}"

    def _apply_tcp_offset(self, log=False):
        tool = self.tool_var.get()
        offset = TOOL_OFFSETS[tool]
        if self.arm is not None:
            code = self.arm.set_tcp_offset(offset, is_radian=False, wait=True)
            if self._session_active:
                self.arm.set_state(state=0)
            if log:
                self._log(f"TCP offset applied — '{tool}': {offset} (code={code})")
        elif log:
            self._log(f"[DEMO] TCP offset for '{tool}': {offset}")

    def _on_tool_changed(self, tool):
        self.tcp_offset_label.config(text=self._offset_str(tool))
        if self._session_active:
            self._apply_tcp_offset(log=True)

    def _on_demo(self):
        self.arm = None
        self._session_active = True
        self._apply_tcp_offset()
        if self.gripper is not None:
            self._log("Gripper-only mode — gripper is live, arm commands will be simulated.")
            self.status_badge.config(text=" GRIPPER ONLY ", bg='#8f0d22')
        else:
            self._log("Demo mode — commands will be simulated, no robot connected.")
            self.status_badge.config(text=" DEMO ", bg='#5a5a5a')
        self.btn_connect.config(state='disabled')
        self.btn_demo.config(state='disabled')
        self.btn_disconnect.config(state='normal', bg=C['grey'])
        self.btn_start.config(state='normal', bg=C['blue'])
        self.btn_start_kb.config(state='normal', bg=C['blue'])
        self.btn_start_demo.config(state='normal', bg=C['blue'])
        self.btn_force_home.config(state='normal', bg=C['orange'])
        self.btn_estop.config(state='normal', bg=C['red'])
        self._ensure_executor()
        self.root.focus_set()

    def _on_connect(self):
        ip = self.ip_var.get().strip()
        if not ip:
            self._log("ERROR: Enter a robot IP address.")
            return
        if self._connecting:
            return
        self._connecting = True
        self.btn_connect.config(state='disabled')
        self.status_badge.config(text=' CONNECTING… ', bg='#5a5a5a')
        self._log(f"Connecting to {ip}…")

        def worker():
            try:
                arm = XArmAPI(ip, is_radian=False)
                time.sleep(0.5)
                if not arm.connected:
                    raise RuntimeError("xArm connection handshake failed")
                arm.motion_enable(enable=True)
                arm.set_mode(0)
                arm.set_state(state=0)
                arm.register_error_warn_changed_callback(self._on_arm_error)

                def success():
                    self.arm = arm
                    self._session_active = True
                    self._apply_tcp_offset()
                    self.status_badge.config(text=" ONLINE ", bg='#4ade80', fg='#1e1e1e')
                    self._log(f"Successfully connected to xArm at {ip}")
                    self.btn_demo.config(state='disabled')
                    self.btn_disconnect.config(state='normal', bg=C['grey'])
                    self.btn_start.config(state='normal', bg=C['blue'])
                    self.btn_start_kb.config(state='normal', bg=C['blue'])
                    self.btn_start_demo.config(state='normal', bg=C['blue'])
                    self.btn_force_home.config(state='normal', bg=C['orange'])
                    self.btn_estop.config(state='normal', bg=C['red'])
                    self._ensure_executor()
                    self.root.focus_set()

                self.root.after(0, success)
            except Exception as e:

                def failure():
                    self._log(f"Connection failed: {e}")
                    self.status_badge.config(text=" OFFLINE ", bg='#8f0d22', fg='#ffffff')
                    self.btn_connect.config(state='normal')
                self.root.after(0, failure)
            finally:
                self._connecting = False

        threading.Thread(target=worker, daemon=True).start()

    def _on_disconnect(self):
        self._on_stop_demo_loop()
        self._on_stop()
        self.exec_stop_event.set()
        if self.exec_thread:
            self.exec_thread.join(timeout=1.0)
            self.exec_thread = None

        if self.arm:
            try:
                self.arm.disconnect()
            except Exception:
                pass
            self.arm = None

        self._session_active = False
        self._set_state(None)
        self._set_active('—')
        self._clear_queue()
        self._reset_voice_diagnostics()
        self.mic_var.set("Offline")

        self.status_badge.config(text=" OFFLINE ", bg='#8f0d22', fg='#ffffff')
        self.btn_connect.config(state='normal')
        self.btn_demo.config(state='normal', bg=C['orange'])
        self.btn_disconnect.config(state='disabled', bg=C['grey_dk'])
        self.btn_start.config(state='disabled', bg=C['blue_dk'])
        self.btn_start_kb.config(state='disabled', bg=C['blue_dk'])
        self.btn_start_demo.config(state='disabled', bg=C['blue_dk'])
        self.btn_stop_demo.config(state='disabled', bg=C['grey_dk'])
        self.btn_stop_all.config(state='disabled', bg=C['grey_dk'])
        self.btn_force_home.config(state='disabled', bg=C['orange_dk'])
        self.btn_estop.config(state='disabled', bg=C['red_dk'])

    def _ensure_executor(self):
        if self.exec_thread and self.exec_thread.is_alive():
            return
        self.exec_stop_event.clear()
        self.exec_thread = threading.Thread(
            target=execute_loop,
            args=(self.arm, self.gripper, self.cmd_queue, self.exec_stop_event, self._set_active, self._on_cmd_done, self._log, self._get_state, self._set_state, self._on_illegal_transition, self.estop_event),
            daemon=True,
        )
        self.exec_thread.start()

    def _clear_queue(self):
        self.queue_listbox.delete(0, 'end')
        while not self.cmd_queue.empty():
            try:
                self.cmd_queue.get_nowait()
            except queue.Empty:
                break

    def _on_start(self):
        if self.voice_thread and self.voice_thread.is_alive():
            return
        self._clear_queue()
        self._ensure_executor()
        self.listen_stop_event.clear()
        self._reset_voice_diagnostics()
        self.voice_thread = threading.Thread(
            target=listen_loop,
            args=(self.cmd_queue, self.listen_stop_event, self._set_mic_state, self._on_heard, self._on_pipeline),
            daemon=True,
        )
        self.voice_thread.start()
        self.btn_start.config(state='disabled')
        self.btn_start_kb.config(state='normal', bg=C['grey'])

    def _on_stop(self):
        self.listen_stop_event.set()
        if self.voice_thread:
            self.voice_thread.join(timeout=1.0)
            self.voice_thread = None
        self.btn_start.config(state='normal', bg=C['blue'])
        self.btn_start_kb.config(state='disabled')
        self.mic_var.set("Offline")
        self._reset_voice_diagnostics()

    # --- Automated Demo Loop (Sequence Automation) --------------------------
    @property
    def DEMO_ORDER(self):
        return tuple(_DEMO_CONFIG.get('order', ['home', 'extend', 'engage', 'retract']))

    DEMO_LABELS = {
        'home': 'Demo → Home',
        'extend': 'Demo → Extend',
        'engage': 'Demo → Engage',
        'retract': 'Demo → Retract',
    }

    @property
    def DEMO_PAUSE_AT_RETRACT(self):
        return _DEMO_CONFIG.get('pause_at_retract_s', 6.7)

    @property
    def DEMO_PAUSE_AT_HOME(self):
        return _DEMO_CONFIG.get('pause_at_home_s', 16.7)

    def _pick_demo_start_state(self):
        current = self._get_state()
        if current in self.DEMO_ORDER:
            return current
        if self.arm is None:
            return None
        for state in self.DEMO_ORDER:
            if _can_override_transition(self.arm, state):
                return state
        return None

    def _on_start_demo_loop(self):
        if self.demo_thread and self.demo_thread.is_alive():
            return
        if not self._session_active:
            return
        start = self._pick_demo_start_state()
        if start is None:
            self._log("Demo loop cannot start: no tracked state and the arm is not within any preset's override radius + joint tolerance. Move to a known preset (e.g. Force Home) first.")
            return

        if self._get_state() != start:
            self._set_state(start)
            self._log(f"Demo loop: adopting '{start}' as current state via proximity check.")

        self._ensure_executor()
        self.demo_stop_event.clear()
        self._clear_queue()

        self.btn_start_demo.config(state='disabled')
        self.btn_stop_demo.config(state='normal', bg=C['grey'])
        self.btn_stop_all.config(state='normal', bg=C['red'])

        def demo_worker():
            self._log("Demo loop: automated cycle started.")
            order = self.DEMO_ORDER
            try:
                idx = order.index(self._get_state())
            except ValueError:
                idx = 0

            while not self.demo_stop_event.is_set():
                idx = (idx + 1) % len(order)
                target = order[idx]

                if not self._run_demo_leg(target):
                    break

                if target == 'retract':
                    p = self.DEMO_PAUSE_AT_RETRACT
                    self._set_demo_status(f"Demo: pausing at Retract ({p:.1f} s)")
                    if self.demo_stop_event.wait(p):
                        break
                elif target == 'home':
                    p = self.DEMO_PAUSE_AT_HOME
                    self._set_demo_status(f"Demo: pausing at Home ({p:.1f} s)")
                    if self.demo_stop_event.wait(p):
                        break

            self._set_demo_status("Demo: idle")
            self._log("Demo loop: automated cycle stopped.")
            self.root.after(0, self._demo_button_reset)

        self.demo_thread = threading.Thread(target=demo_worker, daemon=True)
        self.demo_thread.start()

    def _run_demo_leg(self, target):
        if self.demo_stop_event.is_set():
            return False
        order = list(self.DEMO_ORDER)
        try:
            leg = order.index(target) + 1
            total = len(order)
        except ValueError:
            leg, total = 0, len(order)
        self._set_demo_status(f"Demo: running (leg {leg}/{total} — {target.capitalize()})")
        cmd = (target, self.DEMO_LABELS[target])
        self.cmd_queue.put(cmd)
        self._enqueue_display(cmd)
        self.cmd_queue.join()
        if self.demo_stop_event.is_set():
            return False
        if self._get_state() != target:
            self._log(f"Demo loop: expected '{target}' but tracked state is '{self._get_state() or 'unknown'}' — aborting.")
            return False
        return True

    def _demo_button_reset(self):
        if self._session_active:
            self.btn_start_demo.config(state='normal', bg=C['blue'])
        self.btn_stop_demo.config(state='disabled')
        self.btn_stop_all.config(state='disabled')

    def _on_stop_demo_loop(self):
        self.demo_stop_event.set()
        self._drain_cmd_queue()

    def _on_force_home(self):
        if not self._session_active:
            return
        self.preset_panel.clear_blocked()
        cmd = ('force_home', 'Force Home')
        self.cmd_queue.put(cmd)
        self._enqueue_display(cmd)
        self._log("Force Home button pressed — enqueued.")

    def _on_estop(self):
        if not self._session_active:
            return
        self._on_stop_demo_loop()
        self.estop_event.set()
        if self.arm:
            self.arm.emergency_stop()
            self._log("EMERGENCY STOP — hardware stop issued!")
        else:
            self._log("[DEMO] Emergency stop simulated.")
        self._set_state(None)
        self._set_active('EMERGENCY STOP')
        self._clear_queue()

    def _on_stop_all(self):
        self._on_stop_demo_loop()
        self._on_soft_stop()

    def _set_demo_status(self, text):
        if hasattr(self, 'settings_panel'):
            self.root.after(0, lambda: self.settings_panel.set_demo_status(text))

    # --- State Accessors (Thread Safe) --------------------------------------
    def _get_state(self):
        with self._state_lock:
            return self.current_state

    def _set_state(self, state):
        with self._state_lock:
            self.current_state = state
        self.root.after(0, lambda: self.preset_panel.on_state_changed(state))

    def _on_illegal_transition(self, target, current):
        allowed = list(_allowed_sources(target)) or ['(none)']
        radius = POSITION_RADII.get(target, 0.0)
        tol = JOINT_TOLERANCE.get(target, _DEFAULT_JOINT_TOLERANCE)
        msg = f"Blocked: {current or 'unknown'} → {target}. Allowed from: {', '.join(allowed)}."
        detail = (
            f"Illegal transition: '{current or 'unknown'}' → '{target}'. Allowed sources: {', '.join(allowed)}. "
            f"Override requires TCP within {radius:.0f} mm AND every joint within {tol:.0f}° of the target."
        )
        def _update():
            self._log(detail)
            if hasattr(self, 'preset_panel'):
                self.preset_panel.set_blocked(msg)
        self.root.after(0, _update)

    def _on_arm_error(self, item):
        self._log(f"Arm error/warn — code={item.get('error_code')} warn={item.get('warn_code')}")

    def _on_close(self):
        self._on_disconnect()
        if self.gripper:
            self.gripper.disconnect()
            self.gripper = None
        self.root.destroy()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    root = tk.Tk()
    app = MainWindow(root)
    root.mainloop()