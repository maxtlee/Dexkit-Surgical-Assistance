"""Load and save arm preset configuration from arm_presets.yaml."""

import os
import copy

import yaml

_PRESETS_FILE = os.path.join(os.path.dirname(__file__), 'arm_presets.yaml')

_DEFAULT_JOINT_POSITIONS = {
    'home':    [25, -71, 318, 45, -47, 99, -6],
    'extend':  [118, -99, 267, 70, -195, 92, 3.5],
    'engage':  [116, -115, 267, 71, -195, 92, 3.5],
    'retract': [109, -114, 270, 73, -156, 90, 16],
}

_DEFAULT_STATE_TRANSITIONS = {
    'home':    {('extend', 60), ('unknown', 20), ('engage', 20), ('retract', 20)},
    'extend':  {('engage', 10), ('home', 60)},
    'engage':  {('extend', 10), ('retract', 10)},
    'retract': {('engage', 10)},
}

_DEFAULT_POSITION_RADII = {
    'home': 500.0, 'extend': 50.0, 'engage': 50.0, 'retract': 50.0,
}

_DEFAULT_JOINT_TOLERANCE = {
    'home': 60.0, 'extend': 45.0, 'engage': 45.0, 'retract': 45.0,
}

_DEFAULT_DEMO = {
    'order': ['home', 'extend', 'engage', 'retract'],
    'pause_at_retract_s': 6.7,
    'pause_at_home_s': 16.7,
}

_DEFAULT_EDITOR = {'test_move_speed': 10}

# Per-joint slider ranges (degrees) for the Preset Editor UI.
JOINT_SLIDER_RANGES = [
    (-180, 180),
    (-120, 120),
    (0, 360),
    (-180, 180),
    (-200, 50),
    (-100, 120),
    (-90, 90),
]


def presets_path():
    return _PRESETS_FILE


def _transitions_from_yaml(raw):
    """Convert YAML transition lists to {(src, speed), ...} per target."""
    result = {}
    for target, edges in (raw or {}).items():
        edge_set = set()
        for edge in edges:
            src = str(edge.get('from', '')).strip()
            speed = int(edge.get('speed', 20))
            if src:
                edge_set.add((src, speed))
        if edge_set:
            result[target] = edge_set
    return result


def _transitions_to_yaml(transitions):
    """Convert internal transition sets back to YAML-friendly lists."""
    result = {}
    for target, edges in transitions.items():
        result[target] = [
            {'from': src, 'speed': speed}
            for src, speed in sorted(edges, key=lambda e: e[0])
        ]
    return result


def load(path=None):
    """Load preset config. Missing file → built-in defaults."""
    path = path or _PRESETS_FILE
    if not os.path.isfile(path):
        return {
            'joint_positions': copy.deepcopy(_DEFAULT_JOINT_POSITIONS),
            'state_transitions': copy.deepcopy(_DEFAULT_STATE_TRANSITIONS),
            'position_radii': copy.deepcopy(_DEFAULT_POSITION_RADII),
            'joint_tolerance': copy.deepcopy(_DEFAULT_JOINT_TOLERANCE),
            'demo': copy.deepcopy(_DEFAULT_DEMO),
            'editor': copy.deepcopy(_DEFAULT_EDITOR),
        }

    with open(path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f) or {}

    joint_positions = {}
    for name, preset in (data.get('presets') or {}).items():
        joints = preset.get('joints')
        if joints and len(joints) == 7:
            joint_positions[name] = [float(j) for j in joints]

    if not joint_positions:
        joint_positions = copy.deepcopy(_DEFAULT_JOINT_POSITIONS)

    state_transitions = _transitions_from_yaml(data.get('transitions'))
    if not state_transitions:
        state_transitions = copy.deepcopy(_DEFAULT_STATE_TRANSITIONS)

    override = data.get('override') or {}
    position_radii = dict(_DEFAULT_POSITION_RADII)
    position_radii.update(override.get('position_radii_mm') or {})
    joint_tolerance = dict(_DEFAULT_JOINT_TOLERANCE)
    joint_tolerance.update(override.get('joint_tolerance_deg') or {})

    demo = copy.deepcopy(_DEFAULT_DEMO)
    demo_raw = data.get('demo') or {}
    if demo_raw.get('order'):
        demo['order'] = list(demo_raw['order'])
    if 'pause_at_retract_s' in demo_raw:
        demo['pause_at_retract_s'] = float(demo_raw['pause_at_retract_s'])
    if 'pause_at_home_s' in demo_raw:
        demo['pause_at_home_s'] = float(demo_raw['pause_at_home_s'])

    editor = copy.deepcopy(_DEFAULT_EDITOR)
    editor.update(data.get('editor') or {})

    return {
        'joint_positions': joint_positions,
        'state_transitions': state_transitions,
        'position_radii': position_radii,
        'joint_tolerance': joint_tolerance,
        'demo': demo,
        'editor': editor,
    }


def apply_to_globals(config, joint_positions, state_transitions,
                     position_radii, joint_tolerance):
    """Update mutable module-level dicts in place (for hot reload)."""
    joint_positions.clear()
    joint_positions.update(config['joint_positions'])
    state_transitions.clear()
    state_transitions.update(config['state_transitions'])
    position_radii.clear()
    position_radii.update(config['position_radii'])
    joint_tolerance.clear()
    joint_tolerance.update(config['joint_tolerance'])


def save_preset(path, preset_name, joints, transitions=None,
                position_radii=None, joint_tolerance=None, demo=None, editor=None):
    """Write one preset's joints (and optional full config) back to YAML."""
    path = path or _PRESETS_FILE
    if os.path.isfile(path):
        with open(path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f) or {}
    else:
        data = {}

    presets = data.setdefault('presets', {})
    presets[preset_name] = {'joints': [float(j) for j in joints]}

    if transitions is not None:
        data['transitions'] = _transitions_to_yaml(transitions)
    if position_radii is not None or joint_tolerance is not None:
        override = data.setdefault('override', {})
        if position_radii is not None:
            override['position_radii_mm'] = dict(position_radii)
        if joint_tolerance is not None:
            override['joint_tolerance_deg'] = dict(joint_tolerance)
    if demo is not None:
        data['demo'] = {
            'order': list(demo['order']),
            'pause_at_retract_s': demo['pause_at_retract_s'],
            'pause_at_home_s': demo['pause_at_home_s'],
        }
    if editor is not None:
        data['editor'] = dict(editor)

    with open(path, 'w', encoding='utf-8') as f:
        yaml.safe_dump(data, f, default_flow_style=False, sort_keys=False)
