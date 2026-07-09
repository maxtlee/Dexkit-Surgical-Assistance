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
#
# Sparse directed graph of allowed transitions into each preset position.
# Edges are (source_state, joint_speed_deg_per_s): each entry under a target
# key lists the legal source states from which we may enter that target and
# the joint-space speed (°/s, passed to set_servo_angle) used for that move.
# Every edge can carry a distinct speed; tune per-motion safety as needed.
#
# A transition is legal when the current state matches one of the target's
# source states. Override by proximity is permitted when Cartesian TCP
# distance to the target is within POSITION_RADII[target] mm AND every joint
# is within JOINT_TOLERANCE° of the target joint angles. Manual Cartesian
# moves/rotations clear the state.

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
    """Fallback speed for a proximity-override entry into `target`.

    Uses the slowest incoming edge speed — overrides happen from unknown
    source states, so we default to the safest legal approach."""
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
    """True if the arm's current pose is close enough to `target` to override
    the state-machine check.

    Returns False on any read error or if the arm is too far in joint space or
    Cartesian space. Uses forward kinematics on the target joint angles so we
    don't need to pre-compute Cartesian target poses.
    """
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


# Phrase aliases: (regex pattern, canonical replacement). Applied in order on
# the cleaned utterance before command parsing, so any alias on the left is
# interpreted as if the user had spoken the phrase on the right. Add new
# aliases here — they require no other code changes.
#
# Ordering rules:
#   • Put multi-word aliases before single-word ones that could be substrings.
#   • Use \b word boundaries so "origin" doesn't match inside "origins".
#   • Use negative lookbehinds when an alias is a substring of an existing
#     canonical phrase (e.g. "home" alone → "go home", but not inside
#     "go home" which is already the canonical form).
COMMAND_ALIASES = [
    (r'\btoes?\s+in\b',        'roll left'),
    (r'\btoes?\s+out\b',       'roll right'),
    (r'\borigin\b',            'go home'),
    (r'(?<!go\s)\bhome\b',     'go home'),
    # Common Whisper mis-hearings
    (r'\bforeword\b',          'forward'),
    (r'\bfor\s+word\b',        'forward'),
    (r'\bbackwards\b',         'backward'),
    (r'\bengaged\b',           'engage'),
    (r'\bclothes\b',           'close'),
]

# Wake word — prefix-only gate (longest match first).
WAKE_WORD_REQUIRED = True
WAKE_PREFIXES = ('hey robot', 'hey robit', 'robot', 'robit')


def _normalize_utterance(text):
    """Lowercase, strip punctuation, collapse whitespace."""
    cleaned = re.sub(r'[^\w\s]', '', text.lower())
    return re.sub(r'\s+', ' ', cleaned).strip()


def _extract_wake_command(text):
    """Return (command_text, normalized_full) after stripping a wake prefix.

    command_text is None when the wake word is missing, only the wake word was
    spoken, or WAKE_WORD_REQUIRED is True and no prefix matched.
    """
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
    """Return (ok, mean_logprob, mean_no_speech) for a list of Whisper segments."""
    if not seg_list:
        return False, 0.0, 1.0
    mean_logprob = sum(s.avg_logprob for s in seg_list) / len(seg_list)
    mean_no_speech = sum(s.no_speech_prob for s in seg_list) / len(seg_list)
    ok = mean_logprob >= MIN_AVG_LOGPROB and mean_no_speech <= MAX_NO_SPEECH_PROB
    return ok, mean_logprob, mean_no_speech


def fuzzy_match_command(text):
    """Map a post-wake transcript to the best canonical command phrase, or None."""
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
    """
    Parses natural-language commands with optional magnitude qualifiers.

    Returns one of:
      ('move',   dx, dy, dz, label)          — translation, mm
      ('rotate', droll, dpitch, dyaw, label) — rotation, degrees
      ('home', label)
      ('stop', label)
      ('gripper_open', label)
      ('gripper_close', label)
      None
    """
    cleaned = _apply_aliases(re.sub(r'[^\w\s]', '', text.lower()))
    words = set(cleaned.split())

    # Exact-phrase presets — avoids conversational false triggers.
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

    # Rotation commands — checked before DIRECTION_MAP so that compound phrases
    # like "yaw left" or "roll right" don't resolve as translational moves.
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
    """Human-readable label for a parsed command tuple."""
    return cmd[-1] if cmd else '—'


def _audio_rms(audio_array):
    if audio_array.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(audio_array ** 2)))


def _boost_audio_for_stt(audio_array, target_rms=STT_TARGET_RMS, max_gain=STT_MAX_GAIN):
    """Scale quiet mic clips up for Whisper; cap gain so room noise doesn't dominate."""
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
    """
    Captures mic audio, recognises speech, and enqueues parsed commands.

    Uses faster-whisper (CTranslate2 + INT8) which is 4–8× faster than
    openai-whisper on CPU. Key optimisations:
      - INT8 quantised tiny.en model (English-only, no language detection step)
      - beam_size=1 (greedy decode — single pass, no beam search overhead)
      - Segment confidence gate (avg_logprob, no_speech_prob)
      - rapidfuzz canonical-command matching after wake-word strip
      - Command debounce (CMD_DEBOUNCE_S) to suppress duplicate enqueues
      - near-silence RMS gate; auto-gain boosts quiet laptop mics before Whisper
      - post-calibration energy threshold scaled down; dynamic threshold disabled

    Install: pip install faster-whisper rapidfuzz

    Calls on_mic_state(str) to update the mic indicator.
    Calls on_heard(raw_text, cmd_or_None) for every recognition result.
    Calls on_pipeline(stage, detail) at each pipeline step for diagnostics:
      waiting, timeout, audio, audio_reject, stt_start, stt, stt_error, parse
    """

    def _pipe(stage, detail=''):
        if on_pipeline is not None:
            on_pipeline(stage, detail)
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        on_mic_state("ERROR: run  pip install faster-whisper")
        return

    on_mic_state("Loading Whisper model…")
    # int8 quantisation cuts memory and inference time ~2× on CPU
    whisper_model = WhisperModel("tiny.en", device="cpu", compute_type="int8")

    r = sr.Recognizer()
    r.pause_threshold = 0.5       # shorter pause — tighter clip for wake + command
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
        r.dynamic_energy_threshold = False  # don't drift upward and force louder speech over time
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
                _pipe('timeout',
                      f'No phrase captured in {LISTEN_TIMEOUT_S:.0f} s — speak closer to the mic')
                continue
            except Exception as e:
                on_mic_state(f"Listen error: {e}")
                _pipe('audio_reject', f'Mic capture error: {e}')
                continue

            try:
                # Decode WAV bytes → float32 numpy array at 16 kHz mono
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
                _pipe('audio_reject',
                      f'Near-silence — RMS {rms:.3f} < {SILENCE_RMS_THRESHOLD}')
                continue

            audio_for_stt, gain, _ = _boost_audio_for_stt(audio_array)
            rms_out = _audio_rms(audio_for_stt)
            _pipe('audio',
                  f'Heard {duration_s:.1f}s  RMS={rms:.3f}  gain×{gain:.1f} → {rms_out:.3f}')

            on_mic_state("● Transcribing…")
            _pipe('stt_start', 'Running Whisper…')

            try:
                # beam_size=1 → greedy decoding (single decode pass, no beam search)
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

            stt_detail = (f'"{text}"  logprob={mean_logprob:.2f}  '
                          f'no_speech={mean_no_speech:.2f}')
            _pipe('stt', stt_detail)

            if not conf_ok:
                on_mic_state("● Listening…")
                _pipe('parse',
                      f'Low confidence — logprob={mean_logprob:.2f} '
                      f'(min {MIN_AVG_LOGPROB}) or no_speech={mean_no_speech:.2f} '
                      f'(max {MAX_NO_SPEECH_PROB})')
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
                _pipe('parse',
                      f'No fuzzy match for "{command_text}" (min score {FUZZY_MIN_SCORE})')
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
                    _pipe('parse',
                          f'Debounced duplicate — {_cmd_label(cmd)} '
                          f'within {CMD_DEBOUNCE_S:.1f}s')

            on_mic_state("● Listening…")

    on_mic_state("Stopped")


def execute_loop(arm, gripper, cmd_queue, stop_event,
                 on_active, on_done, on_log,
                 get_state, set_state, on_illegal, estop_event):
    """
    Drains cmd_queue and executes each command on the arm or gripper.

    Preset-position moves ('home', 'extend', 'engage', 'retract') are gated
    by the STATE_TRANSITIONS graph. If the transition is illegal, the arm
    pose is checked against the target radius + joint tolerance; if that also
    fails, on_illegal(target, current) is invoked and the move is skipped.

    Manual Cartesian 'move' / 'rotate' commands clear the tracked state so
    subsequent preset moves require either a re-entry via a legal source or
    a proximity override.

    If arm is None (demo mode), arm commands are logged but not sent. The
    state machine is still enforced; override is not available in demo since
    the arm can't be queried.
    Gripper commands are always executed if gripper is not None.
    Calls on_active(label) when a command starts, on_done() when it finishes.
    """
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
                # Bypass the state machine entirely — used by the "Force Home"
                # GUI button. Slow speed since the starting pose is unknown.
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
                    on_log(f"ILLEGAL transition blocked: "
                           f"{current or 'unknown'} → {target}")
                    on_illegal(target, current)
                else:
                    if override:
                        speed = _override_speed(target)
                        on_log(f"Override allowed for '{target}' "
                               f"(within radius + joint tolerance). "
                               f"Using fallback speed {speed}°/s.")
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
                        x=dx, y=dy, z=dz,
                        roll=0, pitch=0, yaw=0,
                        relative=True,
                        speed=SPEED,
                        wait=True,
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
                        x=0, y=0, z=0,
                        roll=droll, pitch=dpitch, yaw=dyaw,
                        relative=True,
                        speed=SPEED,
                        wait=True,
                    )
                set_state(None)

        except Exception as e:
            on_log(f"Error during '{label}': {e}")

        cmd_queue.task_done()
        on_done()

    on_active('—')


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------

class VoiceControlApp:
    """
    Tkinter GUI that connects to an xArm, listens for voice commands via
    Whisper, and executes Cartesian movements in real time.

    The app runs two daemon threads while listening is active:
      - listen_loop  — records audio and enqueues parsed commands
      - execute_loop — drains the queue and sends commands to the arm

    All GUI updates from those threads are posted via root.after() to stay
    on the main thread.
    """

    def __init__(self, root):
        """Initialise state and build the UI."""
        self.root = root
        self.root.title("xArm Voice Control")
        self.root.resizable(True, True)
        self.root.configure(bg=C['bg'])
        self.root.minsize(700, 700)

        self.arm = None
        self.gripper = None
        self._session_active = False  # True when connected or in demo mode
        self.listen_stop_event = threading.Event()
        self.exec_stop_event = threading.Event()
        self.estop_event = threading.Event()
        self.demo_stop_event = threading.Event()
        self.voice_thread = None
        self.exec_thread = None
        self.demo_thread = None
        self.keyboard_active = False
        self.cmd_queue = queue.Queue()
        self.tool_var = tk.StringVar(value=next(iter(TOOL_OFFSETS)))
        # Tracked preset-position state for the STATE_TRANSITIONS graph.
        # None means "unknown" — any preset move requires a proximity override.
        self.current_state = None
        self._state_lock = threading.Lock()
        self._connecting = False

        # Attempt to connect to the DexHand gripper at startup
        try:
            self.gripper = GripperController()
        except Exception as e:
            self.gripper = None
            # Will log after UI is built; store message for later
            self._gripper_init_error = str(e)
        else:
            self._gripper_init_error = None

        self._build_ui()
        self.root.bind_all('<space>', self._on_space_stop)

    def _on_space_stop(self, event):
        """Spacebar triggers a soft stop, except while an *editable* text
        widget actually has focus (so typing spaces into the IP field isn't
        hijacked). A focused-but-disabled Text (e.g. the log) does not count."""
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
        """Non-emergency stop: drop into state 4 to halt the current motion,
        then restore state 0 so the robot is immediately ready for new
        commands. Clears the tracked state (interrupted mid-transition) and
        flushes the pending queue. Also signals any running demo loop.

        Sets estop_event *before* issuing the stop so when the blocked move
        call on the executor thread returns, it sees the flag and clears the
        tracked state instead of claiming the target it never reached. (Same
        race as the E-stop path.)
        """
        self.estop_event.set()
        self.demo_stop_event.set()
        if self.arm:
            self.arm.set_state(4)   # stop current motion
            self.arm.set_state(0)   # re-enable motion state for next command
            self._log("Soft stop — motion halted, robot ready for new commands.")
        else:
            self._log("[DEMO] Soft stop simulated.")
        self._set_state(None)
        self._set_active('—')
        self.queue_listbox.delete(0, 'end')
        self._drain_cmd_queue()

    def _drain_cmd_queue(self):
        """Drain pending commands, calling task_done for each so that
        cmd_queue.join() (used by the demo loop) doesn't hang."""
        while not self.cmd_queue.empty():
            try:
                self.cmd_queue.get_nowait()
            except queue.Empty:
                break
            else:
                self.cmd_queue.task_done()

    # --- UI construction ---------------------------------------------------

    def _build_ui(self):
        """Construct all widgets: menubar, header, connection panel, voice controls,
        live status, and activity log/queue."""
        W = self.root
        P = {'padx': 16}

        # ── Menubar ─────────────────────────────────────────────────────────
        menubar = tk.Menu(W, bg=C['surface'], fg=C['text'],
                          activebackground='#C41230', activeforeground=C['text'],
                          relief='flat', bd=0)
        cmd_menu = tk.Menu(menubar, tearoff=0,
                           bg=C['surface'], fg=C['text'],
                           activebackground='#C41230', activeforeground=C['text'],
                           relief='flat', bd=0, font=('Courier', 12))
        cmd_menu.add_command(label='Say "robot" first — e.g. "robot go home" or "hey robot stop"', state='disabled')
        cmd_menu.add_separator()
        cmd_menu.add_command(label='Translation qualifiers:  (none) = 20 mm  |  a little = 5 mm  |  more = 40 mm  |  a lot = 80 mm', state='disabled')
        cmd_menu.add_command(label='Rotation qualifiers:    (none) = 10°    |  a little = 2°    |  more = 20°    |  a lot = 45°',    state='disabled')
        cmd_menu.add_separator()
        cmd_menu.add_command(label='"robot forward [qualifier]"          →  +X', state='disabled')
        cmd_menu.add_command(label='"robot backward [qualifier]"         →  -X', state='disabled')
        cmd_menu.add_command(label='"robot left [qualifier]"             →  +Y', state='disabled')
        cmd_menu.add_command(label='"robot right [qualifier]"            →  -Y', state='disabled')
        cmd_menu.add_command(label='"robot up [qualifier]"               →  +Z', state='disabled')
        cmd_menu.add_command(label='"robot down [qualifier]"             →  -Z', state='disabled')
        cmd_menu.add_separator()
        cmd_menu.add_command(label='"robot roll left/right [qualifier]"  →  ±Roll', state='disabled')
        cmd_menu.add_command(label='"robot pitch up/down [qualifier]"    →  ±Pitch', state='disabled')
        cmd_menu.add_command(label='"robot yaw left/right [qualifier]"   →  ±Yaw',  state='disabled')
        cmd_menu.add_separator()
        cmd_menu.add_command(label='"robot go home"               →  return to home position', state='disabled')
        cmd_menu.add_command(label='"robot engage"                →  move to engage position', state='disabled')
        cmd_menu.add_command(label='"robot extend"                →  move to extend position', state='disabled')
        cmd_menu.add_command(label='"robot retract"               →  move to retract position', state='disabled')
        cmd_menu.add_command(label='"robot stop"                  →  emergency stop',          state='disabled')
        cmd_menu.add_separator()
        cmd_menu.add_command(label='"robot open"                  →  open DexHand gripper',   state='disabled')
        cmd_menu.add_command(label='"robot close"                 →  close DexHand gripper',  state='disabled')
        menubar.add_cascade(label='Commands', menu=cmd_menu)
        W.config(menu=menubar)

        # ── Header ──────────────────────────────────────────────────────────
        hdr = tk.Frame(W, bg='#C41230', pady=16)
        hdr.pack(fill='x')
        tk.Label(hdr, text="xArm  Voice Control", bg='#C41230', fg='#ffffff',
                 font=('Helvetica', 22, 'bold')).pack(side='left', padx=20)
        self.status_badge = tk.Label(hdr, text="  OFFLINE  ", bg='#8f0d22', fg='#ffffff',
                                     font=('Helvetica', 10, 'bold'), padx=8, pady=4)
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
        tab_editor = tk.Frame(notebook, bg=C['bg'])
        tab_activity = tk.Frame(notebook, bg=C['bg'])
        tab_settings = tk.Frame(notebook, bg=C['bg'])
        tab_help = tk.Frame(notebook, bg=C['bg'])
        notebook.add(tab_control, text='Control')
        notebook.add(tab_editor, text='Preset Editor')
        notebook.add(tab_activity, text='Activity')
        notebook.add(tab_settings, text='Settings')
        notebook.add(tab_help, text='Help')

        # The Control tab can be taller than the window, so make it scrollable.
        ctrl_canvas = tk.Canvas(tab_control, bg=C['bg'], highlightthickness=0)
        ctrl_scroll = ttk.Scrollbar(tab_control, orient='vertical',
                                    command=ctrl_canvas.yview)
        ctrl_canvas.configure(yscrollcommand=ctrl_scroll.set)
        ctrl_scroll.pack(side='right', fill='y')
        ctrl_canvas.pack(side='left', fill='both', expand=True)

        control_body = tk.Frame(ctrl_canvas, bg=C['bg'])
        _ctrl_win = ctrl_canvas.create_window((0, 0), window=control_body, anchor='nw')

        control_body.bind(
            '<Configure>',
            lambda e: ctrl_canvas.configure(scrollregion=ctrl_canvas.bbox('all')))
        ctrl_canvas.bind(
            '<Configure>',
            lambda e: ctrl_canvas.itemconfigure(_ctrl_win, width=e.width))

        def _ctrl_mousewheel(event):
            ctrl_canvas.yview_scroll(int(-1 * (event.delta / 120)), 'units')

        control_body.bind(
            '<Enter>', lambda e: ctrl_canvas.bind_all('<MouseWheel>', _ctrl_mousewheel))
        control_body.bind(
            '<Leave>', lambda e: ctrl_canvas.unbind_all('<MouseWheel>'))

        # ── Connection ──────────────────────────────────────────────────────
        s_out, s_in = _section(control_body, "Connection")
        s_out.pack(fill='x', pady=0, **P)

        row = tk.Frame(s_in, bg=C['surface'])
        row.pack(fill='x', padx=12, pady=12)

        tk.Label(row, text="Robot IP", bg=C['surface'], fg=C['subtext'],
                 font=('Helvetica', 11)).grid(row=0, column=0, sticky='w', padx=(0, 8))

        self.ip_var = tk.StringVar(value=_read_ip_from_conf())
        ip_entry = tk.Entry(row, textvariable=self.ip_var, width=18,
                            bg=C['border'], fg=C['text'], insertbackground=C['text'],
                            relief='flat', font=('Helvetica', 12), bd=0)
        ip_entry.grid(row=0, column=1, ipady=6, padx=(0, 12))

        self.btn_connect = _btn(row, "Connect", self._on_connect, C['green'], C['green_dk'])
        self.btn_connect.grid(row=0, column=2, padx=4)

        self.btn_demo = _btn(row, "Demo Mode", self._on_demo, C['orange'], C['orange_dk'])
        self.btn_demo.grid(row=0, column=3, padx=4)

        self.btn_disconnect = _btn(row, "Disconnect", self._on_disconnect,
                                   C['grey'], C['grey_dk'], state='disabled')
        self.btn_disconnect.grid(row=0, column=4, padx=4)

        # ── Tool TCP Offset ──────────────────────────────────────────────────
        t_out, t_in = _section(control_body, "Tool TCP Offset")
        t_out.pack(fill='x', pady=(4, 0), **P)

        trow = tk.Frame(t_in, bg=C['surface'])
        trow.pack(fill='x', padx=12, pady=10)

        tk.Label(trow, text="Active tool", bg=C['surface'], fg=C['subtext'],
                 font=('Helvetica', 11)).grid(row=0, column=0, sticky='w', padx=(0, 8))

        tool_menu = tk.OptionMenu(trow, self.tool_var, *TOOL_OFFSETS.keys(),
                                  command=self._on_tool_changed)
        tool_menu.config(bg=C['border'], fg=C['text'],
                         activebackground=C['surface'], activeforeground=C['text'],
                         font=('Helvetica', 11), relief='flat',
                         highlightthickness=0, bd=0)
        tool_menu['menu'].config(bg=C['surface'], fg=C['text'],
                                 activebackground='#C41230', activeforeground=C['text'],
                                 font=('Helvetica', 11))
        tool_menu.grid(row=0, column=1, padx=(0, 12))

        self.tcp_offset_label = tk.Label(
            trow, text=self._offset_str(self.tool_var.get()),
            bg=C['surface'], fg=C['subtext'], font=('Courier', 11), anchor='w')
        self.tcp_offset_label.grid(row=0, column=2, sticky='w', padx=(0, 12))

        _btn(trow, "Apply Now", lambda: self._apply_tcp_offset(log=True),
             C['green'], C['green_dk'], width=10).grid(row=0, column=3, padx=4)

        # ── Presets ─────────────────────────────────────────────────────────
        p_out, p_in = _section(control_body, "Presets")
        p_out.pack(fill='x', pady=(4, 0), **P)

        tuner_kwargs = dict(
            joint_ranges=arm_presets.JOINT_SLIDER_RANGES,
            get_presets=lambda: JOINT_POSITIONS,
            get_arm=lambda: self.arm,
            is_session_active=lambda: self._session_active,
            on_log=self._log,
            on_save=self._on_save_preset,
            on_reload=self._reload_presets,
            get_test_speed=lambda: _EDITOR_CONFIG.get('test_move_speed', 10),
        )
        self.preset_panel = PresetQuickPanel(
            p_in,
            on_preset=self._on_preset_button,
            on_gripper=self._on_gripper_button,
            gripper_available=self.gripper is not None,
            tuner_kwargs=tuner_kwargs,
        )
        self.preset_panel.pack(fill='x')

        # ── Input controls ──────────────────────────────────────────────────
        s_out, s_in = _section(control_body, "Input Controls")
        s_out.pack(fill='x', pady=(4, 0), **P)

        vrow = tk.Frame(s_in, bg=C['surface'])
        vrow.pack(fill='x', padx=12, pady=12)

        self.btn_start = _btn(vrow, "Start Listening", self._on_start,
                              C['blue'], C['blue_dk'], state='disabled', width=18)
        self.btn_start.pack(side='left', padx=(0, 8))

        self.btn_start_kb = _btn(vrow, "Start Keyboard Control", self._on_start_keyboard,
                                 C['blue'], C['blue_dk'], state='disabled', width=22)
        self.btn_start_kb.pack(side='left', padx=(0, 8))

        self.btn_start_demo = _btn(vrow, "Start Demo Loop", self._on_start_demo_loop,
                                   C['blue'], C['blue_dk'], state='disabled', width=18)
        self.btn_start_demo.pack(side='left', padx=(0, 8))

        self.btn_stop_demo = _btn(vrow, "Stop Demo", self._on_stop_demo,
                                  C['grey'], C['grey_dk'], state='disabled', width=12)
        self.btn_stop_demo.pack(side='left', padx=(0, 8))

        self.btn_stop_all = _btn(vrow, "Stop All", self._on_stop_all,
                                 C['grey'], C['grey_dk'], state='disabled', width=14)
        self.btn_stop_all.pack(side='left', padx=(0, 16))

        self.btn_force_home = _btn(vrow, "Force Home", self._on_force_home,
                                   C['orange'], C['orange_dk'], state='disabled', width=14)
        self.btn_force_home.pack(side='left', padx=(0, 16))

        self.btn_estop = _btn(vrow, "EMERGENCY STOP", self._on_estop,
                              C['red'], C['red_dk'], state='disabled', width=18, big=True)
        self.btn_estop.pack(side='right')

        self.demo_status_var = tk.StringVar(value='Demo: idle')
        tk.Label(vrow, textvariable=self.demo_status_var, bg=C['surface'], fg=C['subtext'],
                 font=('Helvetica', 10)).pack(side='right', padx=(0, 12))

        # ── Live Status ─────────────────────────────────────────────────────
        s_out, s_in = _section(control_body, "Live Status")
        s_out.pack(fill='x', pady=(4, 0), **P)

        grid = tk.Frame(s_in, bg=C['surface'])
        grid.pack(fill='x', padx=12, pady=12)
        grid.columnconfigure(1, weight=1)

        def _stat_row(r, label):
            tk.Label(grid, text=label, bg=C['surface'], fg=C['subtext'],
                     font=('Helvetica', 11, 'bold'), width=7, anchor='w').grid(
                row=r, column=0, sticky='w', pady=3)

        _stat_row(0, "Mic")
        self.mic_var = tk.StringVar(value="—")
        tk.Label(grid, textvariable=self.mic_var, bg=C['surface'], fg=C['subtext'],
                 font=('Helvetica', 12), anchor='w').grid(row=0, column=1, sticky='w', padx=8)

        _stat_row(1, "Audio")
        self.audio_var = tk.StringVar(value="—")
        self.audio_label = tk.Label(grid, textvariable=self.audio_var,
                                    bg=C['surface'], fg=C['subtext'],
                                    font=('Courier', 11), anchor='w', wraplength=520, justify='left')
        self.audio_label.grid(row=1, column=1, sticky='w', padx=8)

        _stat_row(2, "STT")
        self.stt_var = tk.StringVar(value="—")
        self.stt_label = tk.Label(grid, textvariable=self.stt_var,
                                  bg=C['surface'], fg=C['subtext'],
                                  font=('Courier', 11), anchor='w', wraplength=520, justify='left')
        self.stt_label.grid(row=2, column=1, sticky='w', padx=8)

        _stat_row(3, "Parse")
        self.parse_var = tk.StringVar(value="—")
        self.parse_label = tk.Label(grid, textvariable=self.parse_var,
                                    bg=C['surface'], fg=C['subtext'],
                                    font=('Courier', 11), anchor='w', wraplength=520, justify='left')
        self.parse_label.grid(row=3, column=1, sticky='w', padx=8)

        _stat_row(4, "Heard")
        self.heard_var = tk.StringVar(value="—")
        self.heard_label = tk.Label(grid, textvariable=self.heard_var,
                                    bg=C['surface'], fg=C['text'],
                                    font=('Helvetica', 12), anchor='w')
        self.heard_label.grid(row=4, column=1, sticky='w', padx=8)

        _stat_row(5, "Active")
        self.active_var = tk.StringVar(value="—")
        self.active_label = tk.Label(grid, textvariable=self.active_var,
                                     bg=C['grey'], fg=C['text'],
                                     font=('Helvetica', 14, 'bold'),
                                     anchor='w', padx=12, pady=6, width=28)
        self.active_label.grid(row=5, column=1, sticky='w', padx=8, pady=(4, 0))

        # ── Activity tab: queue + log ───────────────────────────────────────
        bot_out, bot_in = _section(tab_activity, "Activity")
        bot_out.pack(fill='both', expand=True, pady=(4, 8), **P)

        bot_in.columnconfigure(0, weight=1)
        bot_in.columnconfigure(1, weight=3)
        bot_in.rowconfigure(0, weight=1)

        # Queue
        q_wrap = tk.Frame(bot_in, bg=C['surface'])
        q_wrap.grid(row=0, column=0, sticky='nsew', padx=(12, 4), pady=12)
        tk.Label(q_wrap, text="Queue", bg=C['surface'], fg=C['subtext'],
                 font=('Helvetica', 10, 'bold')).pack(anchor='w', pady=(0, 4))

        self.queue_listbox = tk.Listbox(
            q_wrap, bg=C['bg'], fg=C['text'], selectbackground=C['blue'],
            font=('Courier', 12), relief='flat', bd=0,
            highlightthickness=0, activestyle='none',
        )
        self.queue_listbox.pack(fill='both', expand=True)

        # Log
        log_wrap = tk.Frame(bot_in, bg=C['surface'])
        log_wrap.grid(row=0, column=1, sticky='nsew', padx=(4, 12), pady=12)
        tk.Label(log_wrap, text="History", bg=C['surface'], fg=C['subtext'],
                 font=('Helvetica', 10, 'bold')).pack(anchor='w', pady=(0, 4))

        self.status_log = scrolledtext.ScrolledText(
            log_wrap, bg=C['bg'], fg=C['text'], insertbackground=C['text'],
            font=('Courier', 12), relief='flat', bd=0,
            highlightthickness=0, state='disabled', wrap='word',
        )
        self.status_log.pack(fill='both', expand=True)

        # ── Preset Editor tab ─────────────────────────────────────────────────
        self.preset_editor = PresetEditorPanel(tab_editor, **tuner_kwargs)
        self.preset_editor.pack(fill='both', expand=True)

        # ── Settings tab ──────────────────────────────────────────────────────
        SettingsPanel(
            tab_settings,
            get_values=self._get_voice_settings,
            on_save=self._apply_voice_settings,
        ).pack(fill='both', expand=True)

        # ── Help tab ──────────────────────────────────────────────────────────
        ref_out, ref_in = _section(tab_help, "Voice Commands")
        ref_out.pack(fill='both', expand=True, pady=(4, 16), **P)

        tk.Label(ref_in, text='Start with "robot" or "hey robot", then the command.',
                 bg=C['surface'], fg=C['subtext'],
                 font=('Helvetica', 11)).pack(anchor='w', padx=12, pady=(10, 0))

        commands = [
            ('robot forward [qualifier]',         '±X  (5 / 20 / 40 / 80 mm)'),
            ('robot backward [qualifier]',        '±X  (5 / 20 / 40 / 80 mm)'),
            ('robot left [qualifier]',            '±Y  (5 / 20 / 40 / 80 mm)'),
            ('robot right [qualifier]',           '±Y  (5 / 20 / 40 / 80 mm)'),
            ('robot up [qualifier]',              '±Z  (5 / 20 / 40 / 80 mm)'),
            ('robot down [qualifier]',            '±Z  (5 / 20 / 40 / 80 mm)'),
            ('robot roll left/right [qualifier]', '±Roll  (2 / 10 / 20 / 45°)'),
            ('robot pitch up/down [qualifier]',   '±Pitch  (2 / 10 / 20 / 45°)'),
            ('robot yaw left/right [qualifier]',  '±Yaw   (2 / 10 / 20 / 45°)'),
            ('robot go home',                     'move to home position'),
            ('robot engage',                      'move to engage position'),
            ('robot extend',                      'move to extend position'),
            ('robot retract',                     'move to retract position'),
            ('robot stop',                        'emergency stop'),
            ('robot open',                        'open DexHand gripper'),
            ('robot close',                       'close DexHand gripper'),
        ]
        ref_grid = tk.Frame(ref_in, bg=C['surface'])
        ref_grid.pack(fill='x', padx=12, pady=10)
        ref_grid.columnconfigure(0, minsize=220)
        ref_grid.columnconfigure(1, weight=1)
        for i, (cmd_txt, desc) in enumerate(commands):
            tk.Label(ref_grid, text=f'"{cmd_txt}"', bg=C['surface'], fg='#C41230',
                     font=('Courier', 12, 'bold'), anchor='w').grid(
                         row=i, column=0, sticky='w', pady=2)
            tk.Label(ref_grid, text=f'  ->  {desc}', bg=C['surface'], fg=C['subtext'],
                     font=('Helvetica', 12), anchor='w').grid(
                         row=i, column=1, sticky='w', pady=2)

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        # Report gripper connection status once UI is ready
        self.root.after(
            100,
            lambda: (
                self._log(f"Gripper connected on {self.gripper.port}.")
                if self.gripper is not None
                else self._log(f"Gripper not connected: {self._gripper_init_error}")
            ),
        )

    # --- Thread-safe GUI updates -------------------------------------------

    def _set_mic_state(self, text):
        """Thread-safe update of the mic status label."""
        self.root.after(0, lambda: self.mic_var.set(text))

    def _reset_voice_diagnostics(self):
        """Clear pipeline diagnostic rows when voice control starts or stops."""
        self.audio_var.set('—')
        self.stt_var.set('—')
        self.parse_var.set('—')
        self.heard_var.set('—')
        for lbl in (self.audio_label, self.stt_label, self.parse_label, self.heard_label):
            lbl.config(fg=C['subtext'])

    def _on_pipeline(self, stage, detail):
        """Thread-safe voice pipeline diagnostics for Audio / STT / Parse rows
        and the Activity history log."""
        _OK = '#4ade80'
        _FAIL = '#f87171'
        _BUSY = '#fbbf24'

        def _update():
            if stage == 'waiting':
                self.audio_var.set('Waiting for speech…')
                self.audio_label.config(fg=C['subtext'])
            elif stage == 'timeout':
                self.audio_var.set(f'✗ No speech detected ({LISTEN_TIMEOUT_S:.0f} s timeout)')
                self.audio_label.config(fg=_FAIL)
            elif stage == 'audio':
                self.audio_var.set(f'✓ {detail}')
                self.audio_label.config(fg=_OK)
                self._log(f'[Audio] {detail}')
            elif stage == 'audio_reject':
                self.audio_var.set(f'✗ {detail}')
                self.audio_label.config(fg=_FAIL)
                self._log(f'[Audio] {detail}')
            elif stage == 'stt_start':
                self.stt_var.set('Transcribing…')
                self.stt_label.config(fg=_BUSY)
            elif stage == 'stt':
                if detail:
                    self.stt_var.set(f'✓ {detail}')
                    self.stt_label.config(fg=_OK)
                    self._log(f'[STT] {detail}')
                else:
                    self.stt_var.set('✗ Whisper returned no text')
                    self.stt_label.config(fg=_FAIL)
                    self._log('[STT] Empty transcript')
            elif stage == 'stt_error':
                self.stt_var.set(f'✗ Error: {detail}')
                self.stt_label.config(fg=_FAIL)
                self._log(f'[STT] Error: {detail}')
            elif stage == 'parse':
                if detail.startswith('OK'):
                    self.parse_var.set(f'✓ {detail}')
                    self.parse_label.config(fg=_OK)
                else:
                    self.parse_var.set(f'✗ {detail}')
                    self.parse_label.config(fg=_FAIL)
                self._log(f'[Parse] {detail}')

        self.root.after(0, _update)

    def _set_heard(self, raw_text, cmd, no_wake=False):
        """Thread-safe update of the 'Heard' label. Shows green on a recognised
        command and red on an unrecognised one."""
        def _update():
            if cmd is None:
                if no_wake:
                    self.heard_var.set(f'"{raw_text}"   ✗ no wake word')
                else:
                    self.heard_var.set(f'"{raw_text}"   ✗ unrecognised')
                self.heard_label.config(fg='#f87171')
            else:
                self.heard_var.set(f'"{raw_text}"   → {_cmd_label(cmd)}')
                self.heard_label.config(fg=C['success'])
        self.root.after(0, _update)

    def _set_active(self, label):
        """Thread-safe update of the 'Active' command badge with colour coding:
        grey for idle, dark-red for stop, blue-dark for home, green-dark for moves."""
        def _update():
            self.active_var.set(label)
            if label == '—':
                self.active_label.config(bg=C['grey'])
            elif 'Stop' in label or 'stop' in label:
                self.active_label.config(bg=C['red_dk'])
            elif 'Home' in label or 'home' in label:
                self.active_label.config(bg=C['blue_dk'])
            else:
                self.active_label.config(bg=C['green_dk'])
        self.root.after(0, _update)

    def _on_cmd_done(self):
        """Called by executor thread when a command finishes."""
        def _update():
            self.active_var.set('—')
            self.active_label.config(bg=C['grey'])
            if self.queue_listbox.size() > 0:
                self.queue_listbox.delete(0)
        self.root.after(0, _update)

    def _enqueue_display(self, cmd):
        """Add a command label to the listbox (called from listen_loop via on_heard)."""
        def _update():
            self.queue_listbox.insert('end', _cmd_label(cmd))
        self.root.after(0, _update)

    def _log(self, msg):
        """Thread-safe append of a message to the scrolling history log."""
        def _append():
            self.status_log.config(state='normal')
            self.status_log.insert('end', msg + '\n')
            self.status_log.see('end')
            self.status_log.config(state='disabled')
        self.root.after(0, _append)

    # --- on_heard callback (called from listen thread) ---------------------

    def _on_heard(self, raw_text, cmd, no_wake=False):
        """Callback from listen_loop. Updates the heard label, logs the result,
        and adds the command to the queue display if recognised."""
        self._set_heard(raw_text, cmd, no_wake=no_wake)
        if cmd is not None:
            self._log(f'Queued: {_cmd_label(cmd)}  ("{raw_text}")')
            self._enqueue_display(cmd)
        elif no_wake:
            self._log(f'Ignored (no wake word): "{raw_text}"')
        else:
            self._log(f'Unrecognised: "{raw_text}"')

    # --- Button callbacks --------------------------------------------------

    def _on_preset_button(self, kind, label):
        """Enqueue a preset move from the Presets panel."""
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
            arm_presets.presets_path(), name, joints,
            transitions=STATE_TRANSITIONS,
            position_radii=POSITION_RADII,
            joint_tolerance=JOINT_TOLERANCE,
            demo=_DEMO_CONFIG,
            editor=_EDITOR_CONFIG,
        )
        JOINT_POSITIONS[name] = list(joints)
        self.preset_panel.joint_tuner.refresh_preset_list(select=name)
        self.preset_editor.refresh_preset_list(select=name)

    def _reload_presets(self):
        reload_preset_config()
        select = self.preset_panel.joint_tuner.preset_var.get()
        self.preset_panel.joint_tuner.refresh_preset_list(select=select)
        self.preset_editor.refresh_preset_list(select=select)

    def _get_voice_settings(self):
        return {
            'fuzzy_min_score': FUZZY_MIN_SCORE,
            'min_avg_logprob': MIN_AVG_LOGPROB,
            'max_no_speech_prob': MAX_NO_SPEECH_PROB,
            'cmd_debounce_s': CMD_DEBOUNCE_S,
            'wake_word_required': WAKE_WORD_REQUIRED,
        }

    def _apply_voice_settings(self, payload, error_msg):
        global FUZZY_MIN_SCORE, MIN_AVG_LOGPROB, MAX_NO_SPEECH_PROB
        global CMD_DEBOUNCE_S, WAKE_WORD_REQUIRED
        if error_msg:
            self._log(f'Settings error: {error_msg}')
            return
        FUZZY_MIN_SCORE = payload['fuzzy_min_score']
        MIN_AVG_LOGPROB = payload['min_avg_logprob']
        MAX_NO_SPEECH_PROB = payload['max_no_speech_prob']
        CMD_DEBOUNCE_S = payload['cmd_debounce_s']
        WAKE_WORD_REQUIRED = payload['wake_word_required']
        self._log('Voice settings applied.')

    def _on_stop_demo(self):
        """Stop only the demo loop — voice/keyboard keep running."""
        if self.demo_thread and self.demo_thread.is_alive():
            self.demo_stop_event.set()
            self._log('Demo loop stop requested.')
        self._set_demo_status('Demo: stopping…')

    def _set_demo_status(self, text):
        self.root.after(0, lambda: self.demo_status_var.set(text))

    def _offset_str(self, tool):
        """Format a tool's TCP offset as a compact human-readable string."""
        o = TOOL_OFFSETS[tool]
        return (f"x={o[0]:+.0f}  y={o[1]:+.0f}  z={o[2]:+.0f}  "
                f"roll={o[3]:+.0f}°  pitch={o[4]:+.0f}°  yaw={o[5]:+.0f}°")

    def _apply_tcp_offset(self, log=True):
        """Send the selected tool's TCP offset to the robot controller.

        set_tcp_offset resets the controller state, so we re-issue set_state(0)
        afterwards when a session is already active (mid-session tool switches).
        During initial connect the caller issues set_state(0) after us, so we
        skip it there (self._session_active is still False at that point).
        """
        tool = self.tool_var.get()
        offset = TOOL_OFFSETS[tool]
        if self.arm is not None:
            code = self.arm.set_tcp_offset(offset, is_radian=False, wait=True)
            if self._session_active:
                self.arm.set_state(state=0)  # restore sport state after config reset
            if log:
                self._log(f"TCP offset applied — '{tool}': {offset}  (code={code})")
        elif log:
            self._log(f"[DEMO] TCP offset for '{tool}': {offset}")

    def _on_tool_changed(self, tool):
        """Called when the tool dropdown selection changes."""
        self.tcp_offset_label.config(text=self._offset_str(tool))
        if self._session_active:
            self._apply_tcp_offset(log=True)

    def _on_demo(self):
        """Start with arm offline — gripper (if connected) is still live."""
        self.arm = None
        self._session_active = True
        self._apply_tcp_offset()
        if self.gripper is not None:
            self._log("Gripper-only mode — gripper is live, arm commands will be simulated.")
            self.status_badge.config(text="  GRIPPER ONLY  ", bg='#8f0d22')
        else:
            self._log("Demo mode — commands will be simulated, no robot connected.")
            self.status_badge.config(text="  DEMO  ", bg='#5a5a5a')
        self.btn_connect.config(state='disabled')
        self.btn_demo.config(state='disabled')
        self.btn_disconnect.config(state='normal', bg=C['grey'])
        self.btn_start.config(state='normal', bg=C['blue'])
        self.btn_start_kb.config(state='normal', bg=C['blue'])
        self.btn_start_demo.config(state='normal', bg=C['blue'])
        self.btn_force_home.config(state='normal', bg=C['orange'])
        self.btn_estop.config(state='normal', bg=C['red'])
        self._ensure_executor()
        # Release IP Entry focus so the spacebar soft-stop binding isn't
        # swallowed by the Entry's edit mode.
        self.root.focus_set()

    def _on_connect(self):
        """Connect to the robot in a background thread."""
        ip = self.ip_var.get().strip()
        if not ip:
            self._log("ERROR: Enter a robot IP address.")
            return
        if self._connecting:
            return
        self._connecting = True
        self.btn_connect.config(state='disabled')
        self.status_badge.config(text='  CONNECTING…  ', bg='#5a5a5a')
        self._log(f"Connecting to {ip}…")

        def worker():
            err = None
            arm = None
            try:
                arm = XArmAPI(ip, do_not_open=True)
                arm.register_error_warn_changed_callback(self._on_arm_error)
                arm.connect()
                arm.motion_enable(enable=True)
                arm.set_mode(0)
            except Exception as e:
                err = str(e)
                arm = None
            self.root.after(0, lambda: self._on_connect_done(ip, arm, err))

        threading.Thread(target=worker, daemon=True).start()

    def _on_connect_done(self, ip, arm, err):
        self._connecting = False
        if err or arm is None:
            self._log(f"Connection failed: {err}")
            self.arm = None
            self.btn_connect.config(state='normal', bg=C['green'])
            self.status_badge.config(text='  OFFLINE  ', bg='#2e2e2e')
            if self.gripper is not None:
                self._log("Arm unavailable — falling back to gripper-only mode.")
                self._on_demo()
            return

        self.arm = arm
        try:
            self._apply_tcp_offset()
            self.arm.set_state(state=0)
            self._log("Connected. Motion enabled.")
            self._session_active = True
        except Exception as e:
            self._log(f"Connection setup failed: {e}")
            try:
                self.arm.disconnect()
            except Exception:
                pass
            self.arm = None
            self.btn_connect.config(state='normal', bg=C['green'])
            self.status_badge.config(text='  OFFLINE  ', bg='#2e2e2e')
            return

        self.btn_connect.config(state='disabled')
        self.btn_disconnect.config(state='normal', bg=C['grey'])
        self.btn_start.config(state='normal', bg=C['blue'])
        self.btn_start_kb.config(state='normal', bg=C['blue'])
        self.btn_start_demo.config(state='normal', bg=C['blue'])
        self.btn_force_home.config(state='normal', bg=C['orange'])
        self.btn_estop.config(state='normal', bg=C['red'])
        self._ensure_executor()
        self.root.focus_set()
        if self.gripper is not None:
            self.status_badge.config(text="  LIVE  ", bg='#8f0d22')
        else:
            self.status_badge.config(text="  ARM ONLY  ", bg='#8f0d22')

    def _on_disconnect(self):
        """Stop listening, disconnect the arm, and reset all buttons to their
        disconnected state."""
        self._session_active = False
        self._connecting = False
        self._on_stop_all()
        self.exec_stop_event.set()
        if self.arm:
            self.arm.disconnect()
            self.arm = None
        self._set_state(None)
        self._log("Disconnected.")
        self.status_badge.config(text="  OFFLINE  ", bg='#2e2e2e')
        self.btn_connect.config(state='normal', bg=C['green'])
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
        """Start the executor thread if it isn't already running."""
        if self.exec_thread and self.exec_thread.is_alive():
            return
        self.exec_stop_event.clear()
        self.exec_thread = threading.Thread(
            target=execute_loop,
            args=(self.arm, self.gripper, self.cmd_queue, self.exec_stop_event,
                  self._set_active, self._on_cmd_done, self._log,
                  self._get_state, self._set_state, self._on_illegal_transition,
                  self.estop_event),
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
        """Launch the voice listener daemon thread. Executor is started on
        session activation and stays up independently."""
        if self.voice_thread and self.voice_thread.is_alive():
            return
        self._clear_queue()
        self._ensure_executor()
        self.listen_stop_event.clear()
        self._reset_voice_diagnostics()

        self.voice_thread = threading.Thread(
            target=listen_loop,
            args=(self.cmd_queue, self.listen_stop_event,
                  self._set_mic_state, self._on_heard, self._on_pipeline),
            daemon=True,
        )
        self.voice_thread.start()

        self.btn_start.config(state='disabled')
        self.btn_stop_all.config(state='normal')
        self._log("Voice listener started — watch Audio / STT / Parse in Live Status.")

    def _on_start_keyboard(self):
        """Bind number keys 0-4 to preset moves / demo. Keys fire only while
        this control is active — Stop All clears the bindings."""
        if self.keyboard_active:
            return
        self._ensure_executor()
        self.keyboard_active = True
        self.root.bind_all('<Key-1>', lambda e: self._keyboard_cmd('home',    'Go Home'))
        self.root.bind_all('<Key-2>', lambda e: self._keyboard_cmd('extend',  'Go to Extend'))
        self.root.bind_all('<Key-3>', lambda e: self._keyboard_cmd('engage',  'Go to Engage'))
        self.root.bind_all('<Key-4>', lambda e: self._keyboard_cmd('retract', 'Go to Retract'))
        self.root.bind_all('<Key-6>', lambda e: self._keyboard_cmd('gripper_open',  'Open Gripper'))
        self.root.bind_all('<Key-7>', lambda e: self._keyboard_cmd('gripper_close', 'Close Gripper'))
        self.root.bind_all('<Key-0>', lambda e: self._on_start_demo_loop())

        self.btn_start_kb.config(state='disabled')
        self.btn_stop_all.config(state='normal')
        self._log("Keyboard control started — 1=Home  2=Extend  3=Engage  "
                  "4=Retract  6=Open  7=Close  0=Demo Loop.")

    def _keyboard_cmd(self, kind, label):
        """Enqueue a preset-move command from a keyboard press."""
        cmd = (kind, label)
        self.cmd_queue.put(cmd)
        self._enqueue_display(cmd)
        self._log(f"Keyboard: {label}")

    def _on_stop_all(self):
        """Stop the voice listener, keyboard bindings, and demo loop."""
        self.listen_stop_event.set()
        if self.keyboard_active:
            for k in ('<Key-0>', '<Key-1>', '<Key-2>', '<Key-3>', '<Key-4>',
                      '<Key-6>', '<Key-7>'):
                self.root.unbind_all(k)
            self.keyboard_active = False
            self._log("Keyboard control stopped.")
        if self.demo_thread and self.demo_thread.is_alive():
            self.demo_stop_event.set()
            self._log("Demo loop stop requested.")
        self._log("Voice listener stopped.")
        self._set_mic_state("Stopped")
        self._reset_voice_diagnostics()
        enabled = 'normal' if self._session_active else 'disabled'
        self.btn_start.config(state=enabled)
        self.btn_start_kb.config(state=enabled)
        self.btn_start_demo.config(state=enabled)
        self.btn_stop_all.config(state='disabled')

    # --- Demo loop ---------------------------------------------------------
    #
    # Cycle 1→2→3→4 (home→extend→engage→retract), pause 6.7 s, then
    # 4→3→2→1 and pause 16.7 s, repeating. The loop enqueues preset commands
    # onto cmd_queue and waits for each to complete via queue.join(), so the
    # normal executor path (state-machine gating, UI updates, estop handling)
    # is reused for free. Stopped by the spacebar soft-stop, Stop All, the
    # E-stop button, or disconnect — all of which set demo_stop_event.

    DEMO_ORDER = tuple(_DEMO_CONFIG.get('order', ['home', 'extend', 'engage', 'retract']))
    DEMO_LABELS = {
        'home':    'Demo → Home',
        'extend':  'Demo → Extend',
        'engage':  'Demo → Engage',
        'retract': 'Demo → Retract',
    }

    @property
    def DEMO_PAUSE_AT_RETRACT(self):
        return _DEMO_CONFIG.get('pause_at_retract_s', 6.7)

    @property
    def DEMO_PAUSE_AT_HOME(self):
        return _DEMO_CONFIG.get('pause_at_home_s', 16.7)

    def _pick_demo_start_state(self):
        """Return a starting preset name for the demo loop.

        Prefers the currently tracked state. If unknown, probes each preset
        in order and picks the first one whose override criteria (Cartesian
        radius + per-joint tolerance) the arm is currently within. Returns
        None if no preset is acceptable.
        """
        current = self._get_state()
        if current in self.DEMO_ORDER:
            return current
        if self.arm is None:
            return None  # can't probe without a live arm
        for state in self.DEMO_ORDER:
            if _can_override_transition(self.arm, state):
                return state
        return None

    def _on_start_demo_loop(self):
        """Start the demo cycle from the nearest acceptable state."""
        if self.demo_thread and self.demo_thread.is_alive():
            return
        if not self._session_active:
            return

        start = self._pick_demo_start_state()
        if start is None:
            self._log("Demo loop cannot start: no tracked state and the arm "
                      "is not within any preset's override radius + joint "
                      "tolerance. Move to a known preset (e.g. Force Home) "
                      "first.")
            return

        # If we found the start via proximity override, adopt it as the
        # tracked state so the executor's transition checks succeed.
        if self._get_state() != start:
            self._set_state(start)
            self._log(f"Demo loop: adopting '{start}' as current state "
                      f"(within override radius).")

        self.demo_stop_event.clear()
        self.demo_thread = threading.Thread(
            target=self._run_demo_loop,
            args=(start,),
            daemon=True,
        )
        self.demo_thread.start()
        self.btn_start_demo.config(state='disabled')
        self.btn_stop_demo.config(state='normal', bg=C['grey'])
        self.btn_stop_all.config(state='normal')
        self._set_demo_status(f"Demo: running from '{start}'")
        self._log(f"Demo loop started at '{start}'.")

    def _run_demo_loop(self, start_state):
        """Run the 1→4→1 cycle with the two pauses. See class-level notes."""
        try:
            idx = self.DEMO_ORDER.index(start_state)
            first = True

            while not self.demo_stop_event.is_set():
                # Forward leg toward retract.
                start_i = idx if first else 0
                for i in range(start_i + 1, len(self.DEMO_ORDER)):
                    if not self._demo_step(self.DEMO_ORDER[i]):
                        return
                # Pause at retract.
                if self.demo_stop_event.wait(self.DEMO_PAUSE_AT_RETRACT):
                    return
                # Reverse leg toward home.
                for i in range(len(self.DEMO_ORDER) - 2, -1, -1):
                    if not self._demo_step(self.DEMO_ORDER[i]):
                        return
                # Pause at home.
                if self.demo_stop_event.wait(self.DEMO_PAUSE_AT_HOME):
                    return
                first = False
        finally:
            self._log("Demo loop ended.")
            self.root.after(0, self._demo_button_reset)

    def _demo_step(self, target):
        """Push one preset move and wait for the executor to finish it.

        Returns False if the demo was stopped, or the executor failed to
        reach `target` (illegal transition, estop-interrupted, etc.).
        """
        if self.demo_stop_event.is_set():
            return False
        order = list(self.DEMO_ORDER)
        try:
            leg = order.index(target) + 1
            total = len(order)
        except ValueError:
            leg, total = 0, len(order)
        self._set_demo_status(
            f"Demo: running (leg {leg}/{total} — {target.capitalize()})")
        cmd = (target, self.DEMO_LABELS[target])
        self.cmd_queue.put(cmd)
        self._enqueue_display(cmd)
        self.cmd_queue.join()   # drains on stop via _drain_cmd_queue
        if self.demo_stop_event.is_set():
            return False
        if self._get_state() != target:
            self._log(f"Demo loop: expected '{target}' but tracked state is "
                      f"'{self._get_state() or 'unknown'}' — aborting.")
            return False
        return True

    def _demo_button_reset(self):
        """Restore demo button states after the thread exits."""
        if self._session_active:
            self.btn_start_demo.config(state='normal', bg=C['blue'])
        self.btn_stop_demo.config(state='disabled', bg=C['grey_dk'])
        self._set_demo_status('Demo: idle')

    def _on_force_home(self):
        """Enqueue a state-machine-bypassing move to the home preset."""
        cmd = ('force_home', 'FORCE Home')
        self.cmd_queue.put(cmd)
        self._enqueue_display(cmd)
        self._log("Force Home requested — bypassing state machine. "
                  "Ensure the arm is in a known-safe configuration.")

    def _on_estop(self):
        """Send an immediate emergency stop to the arm (or simulate in demo mode),
        then clear the pending command queue and display.

        Sets estop_event *before* triggering the stop so that when the blocked
        move call on the executor thread returns, it sees the flag and clears
        the tracked state instead of claiming the target it never reached.
        """
        self.estop_event.set()
        self.demo_stop_event.set()
        if self.arm:
            self.arm.emergency_stop()
            self._log("EMERGENCY STOP sent.")
        else:
            self._log("[DEMO] EMERGENCY STOP simulated.")
        self._set_state(None)
        self._set_active('—')
        self.queue_listbox.delete(0, 'end')
        self._drain_cmd_queue()

    # --- State-machine helpers --------------------------------------------

    def _get_state(self):
        with self._state_lock:
            return self.current_state

    def _set_state(self, value):
        with self._state_lock:
            self.current_state = value
        def _update():
            self._log(f"State → {value if value is not None else 'unknown'}")
            if hasattr(self, 'preset_panel'):
                self.preset_panel.set_state(value)
                if value is not None:
                    self.preset_panel.clear_blocked()
        self.root.after(0, _update)

    def _on_illegal_transition(self, target, current):
        """Called from the executor thread when a preset transition is blocked."""
        allowed = sorted(_allowed_sources(target)) or ['(none)']
        radius = POSITION_RADII.get(target, 0.0)
        tol = JOINT_TOLERANCE.get(target, _DEFAULT_JOINT_TOLERANCE)
        msg = (
            f"Blocked: {current or 'unknown'} → {target}. "
            f"Allowed from: {', '.join(allowed)}."
        )
        detail = (
            f"Illegal transition: '{current or 'unknown'}' → '{target}'. "
            f"Allowed sources: {', '.join(allowed)}. "
            f"Override requires TCP within {radius:.0f} mm AND every joint "
            f"within {tol:.0f}° of the target."
        )
        def _update():
            self._log(detail)
            if hasattr(self, 'preset_panel'):
                self.preset_panel.set_blocked(msg)
        self.root.after(0, _update)

    def _on_arm_error(self, item):
        """Registered xArm error/warn callback — logs the error and warn codes."""
        self._log(f"Arm error/warn — code={item.get('error_code')} warn={item.get('warn_code')}")

    def _on_close(self):
        """Window close handler — disconnect cleanly before destroying the window."""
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
    app = VoiceControlApp(root)
    root.mainloop()
