"""Preset quick buttons and slider-based preset editor."""

import tkinter as tk
from tkinter import ttk

from gui.theme import C, btn, section

PRESET_LABELS = {
    'home':    'Go Home',
    'extend':  'Go to Extend',
    'engage':  'Go to Engage',
    'retract': 'Go to Retract',
}


class PresetJointTuner(tk.Frame):
    """J1–J7 sliders with ±1°/±5° nudge, Teach, Test Move, Save."""

    def __init__(self, parent, joint_ranges, get_presets, get_arm, is_session_active,
                 on_log, on_save, on_reload, get_test_speed, compact=False):
        super().__init__(parent, bg=C['surface'])
        self._joint_ranges = joint_ranges
        self._get_presets = get_presets
        self._get_arm = get_arm
        self._is_session_active = is_session_active
        self._on_log = on_log
        self._on_save = on_save
        self._on_reload = on_reload
        self._get_test_speed = get_test_speed
        self._updating = False
        self._sliders = []
        self._spin_vars = []

        ctrl = tk.Frame(self, bg=C['surface'])
        ctrl.pack(fill='x', padx=12, pady=(8, 4))

        tk.Label(ctrl, text='Tune preset', bg=C['surface'], fg=C['subtext'],
                 font=('Helvetica', 11, 'bold')).grid(row=0, column=0, sticky='w', padx=(0, 8))
        self.preset_var = tk.StringVar()
        self.preset_menu = ttk.Combobox(
            ctrl, textvariable=self.preset_var, state='readonly', width=12,
        )
        self.preset_menu.grid(row=0, column=1, sticky='w', padx=(0, 12))
        self.preset_menu.bind('<<ComboboxSelected>>', self._on_preset_selected)

        tk.Label(ctrl, text='Test °/s', bg=C['surface'], fg=C['subtext'],
                 font=('Helvetica', 10)).grid(row=0, column=2, sticky='w', padx=(0, 4))
        self.speed_var = tk.StringVar(value='10')
        tk.Entry(ctrl, textvariable=self.speed_var, width=5,
                 bg=C['border'], fg=C['text'], insertbackground=C['text'],
                 relief='flat', font=('Helvetica', 11)).grid(row=0, column=3, sticky='w')

        tk.Label(
            self,
            text='Use sliders or ±1° / ±5° to fine-tune (e.g. engage +5° on J2). Test Move, then Save.',
            bg=C['surface'], fg=C['subtext'], font=('Helvetica', 9),
            wraplength=620 if not compact else 480, justify='left',
        ).pack(anchor='w', padx=12, pady=(0, 6))

        joints_frame = tk.Frame(self, bg=C['surface'])
        joints_frame.pack(fill='x', padx=12, pady=4)

        scale_len = 280 if compact else 340
        for i in range(7):
            lo, hi = joint_ranges[i]
            row = tk.Frame(joints_frame, bg=C['surface'])
            row.pack(fill='x', pady=2)
            tk.Label(row, text=f'J{i + 1}', bg=C['surface'], fg=C['subtext'],
                     font=('Courier', 10, 'bold'), width=3, anchor='w').pack(side='left')

            nudge = tk.Frame(row, bg=C['surface'])
            nudge.pack(side='left', padx=(0, 4))
            for delta, label in ((-5, '−5'), (-1, '−1'), (1, '+1'), (5, '+5')):
                tk.Button(
                    nudge, text=label, width=2,
                    command=lambda d=delta, idx=i: self._nudge_joint(idx, d),
                    bg=C['grey'], fg=C['text'], activebackground=C['border'],
                    relief='flat', font=('Helvetica', 8, 'bold'), padx=1, pady=0,
                    cursor='hand2',
                ).pack(side='left', padx=1)

            var = tk.DoubleVar(value=0.0)
            scale = tk.Scale(
                row, from_=lo, to=hi, resolution=0.5, orient='horizontal',
                variable=var, bg=C['surface'], fg=C['text'],
                highlightthickness=0, troughcolor=C['border'],
                activebackground=C['accent'], length=scale_len,
                command=lambda v, idx=i: self._on_slider(idx),
            )
            scale.pack(side='left', fill='x', expand=True, padx=4)
            spin_var = tk.StringVar(value='0.0')
            spin = tk.Spinbox(
                row, from_=lo, to=hi, increment=0.5, textvariable=spin_var,
                width=7, bg=C['border'], fg=C['text'],
                buttonbackground=C['grey'], relief='flat',
                font=('Courier', 10),
                command=lambda idx=i: self._on_spin(idx),
            )
            spin.bind('<Return>', lambda e, idx=i: self._on_spin(idx))
            spin.bind('<FocusOut>', lambda e, idx=i: self._on_spin(idx))
            spin.pack(side='left')
            self._sliders.append((scale, var))
            self._spin_vars.append(spin_var)

        brow = tk.Frame(self, bg=C['surface'])
        brow.pack(fill='x', padx=12, pady=(8, 12))
        btn(brow, 'Teach Current', self._teach_current,
            C['accent'], C['accent_dk'], width=12).pack(side='left', padx=(0, 4))
        btn(brow, 'Test Move', self._test_move,
            C['orange'], C['orange_dk'], width=10).pack(side='left', padx=4)
        btn(brow, 'Save Preset', self._save,
            C['accent'], C['accent_dk'], width=10).pack(side='left', padx=4)
        btn(brow, 'Revert', self._revert,
            C['grey'], C['grey_dk'], width=8).pack(side='left', padx=4)

        self.refresh_preset_list()

    def select_preset(self, name):
        """Switch tuner to a preset (e.g. when user clicks Extend button)."""
        if name in self._get_presets():
            self.preset_var.set(name)
            self._load_preset_into_sliders(name)

    def refresh_preset_list(self, select=None):
        names = sorted(self._get_presets().keys())
        self.preset_menu['values'] = names
        if select and select in names:
            self.preset_var.set(select)
        elif names and not self.preset_var.get():
            self.preset_var.set(names[0])
        if self.preset_var.get():
            self._load_preset_into_sliders(self.preset_var.get())

    def _on_preset_selected(self, _event=None):
        self._load_preset_into_sliders(self.preset_var.get())

    def _load_preset_into_sliders(self, name):
        presets = self._get_presets()
        joints = presets.get(name)
        if not joints:
            return
        self._updating = True
        try:
            for i, val in enumerate(joints):
                self._sliders[i][1].set(float(val))
                self._spin_vars[i].set(f'{float(val):.1f}')
        finally:
            self._updating = False
        try:
            self.speed_var.set(str(int(self._get_test_speed())))
        except (TypeError, ValueError):
            pass

    def _set_joint_value(self, idx, val):
        lo, hi = self._joint_ranges[idx]
        val = max(lo, min(hi, val))
        self._updating = True
        try:
            self._sliders[idx][1].set(val)
            self._spin_vars[idx].set(f'{val:.1f}')
        finally:
            self._updating = False

    def _nudge_joint(self, idx, delta):
        val = self._sliders[idx][1].get() + delta
        self._set_joint_value(idx, val)

    def _on_slider(self, idx):
        if self._updating:
            return
        val = self._sliders[idx][1].get()
        self._spin_vars[idx].set(f'{val:.1f}')

    def _on_spin(self, idx):
        if self._updating:
            return
        try:
            val = float(self._spin_vars[idx].get())
        except ValueError:
            return
        self._set_joint_value(idx, val)

    def _get_joint_values(self):
        return [float(self._sliders[i][1].get()) for i in range(7)]

    def _teach_current(self):
        arm = self._get_arm()
        if arm is None:
            self._on_log('[DEMO] Teach Current — no live arm (connect first).')
            return
        code, angles = arm.get_servo_angle()
        if code != 0 or angles is None:
            self._on_log(f'Teach Current failed (code={code}).')
            return
        self._updating = True
        try:
            for i, val in enumerate(angles[:7]):
                self._sliders[i][1].set(float(val))
                self._spin_vars[i].set(f'{float(val):.1f}')
        finally:
            self._updating = False
        self._on_log('Teach Current — loaded live joint angles into sliders.')

    def _test_move(self):
        if not self._is_session_active():
            self._on_log('Test Move — start a session first (Connect or Demo Mode).')
            return
        arm = self._get_arm()
        if arm is None:
            self._on_log('[DEMO] Test Move — would move to slider pose.')
            return
        try:
            speed = max(1, min(60, int(float(self.speed_var.get()))))
        except ValueError:
            speed = 10
        joints = self._get_joint_values()
        self._on_log(f'Test Move @ {speed}°/s → {joints}')
        code = arm.set_servo_angle(angle=joints, speed=speed, wait=True)
        if code != 0:
            self._on_log(f'Test Move failed (code={code}).')

    def _save(self):
        name = self.preset_var.get()
        if not name:
            self._on_log('Save Preset — select a preset name first.')
            return
        joints = self._get_joint_values()
        self._on_save(name, joints)
        self._on_log(f'Saved preset "{name}" to arm_presets.yaml.')

    def _revert(self):
        name = self.preset_var.get()
        if not name:
            return
        self._on_reload()
        self._load_preset_into_sliders(name)
        self._on_log(f'Reverted "{name}" from arm_presets.yaml.')


class PresetQuickPanel(tk.Frame):
    """Home / Extend / Engage / Retract buttons with inline joint tuner."""

    def __init__(self, parent, on_preset, on_gripper=None, gripper_available=False,
                 tuner_kwargs=None):
        super().__init__(parent, bg=C['surface'])
        self._on_preset = on_preset
        self._on_gripper = on_gripper
        self.joint_tuner = None

        top = tk.Frame(self, bg=C['surface'])
        top.pack(fill='x', padx=12, pady=(12, 4))

        self.state_var = tk.StringVar(value='unknown')
        tk.Label(top, text='State:', bg=C['surface'], fg=C['subtext'],
                 font=('Helvetica', 11, 'bold')).pack(side='left')
        self.state_badge = tk.Label(
            top, textvariable=self.state_var, bg=C['grey'], fg=C['text'],
            font=('Helvetica', 11, 'bold'), padx=10, pady=4,
        )
        self.state_badge.pack(side='left', padx=(8, 16))

        self.blocked_var = tk.StringVar(value='')
        self.blocked_label = tk.Label(
            top, textvariable=self.blocked_var, bg=C['surface'], fg=C['fail'],
            font=('Helvetica', 10), wraplength=420, justify='left',
        )
        self.blocked_label.pack(side='left', fill='x', expand=True)

        brow = tk.Frame(self, bg=C['surface'])
        brow.pack(fill='x', padx=12, pady=(4, 4))

        for name in ('home', 'extend', 'engage', 'retract'):
            btn(brow, name.capitalize(),
                lambda n=name: self._preset_clicked(n),
                C['accent'], C['accent_dk'], width=10).pack(side='left', padx=(0, 6))

        if gripper_available and on_gripper:
            btn(brow, 'Open',
                lambda: on_gripper('gripper_open', 'Open Gripper'),
                C['orange'], C['orange_dk'], width=8).pack(side='left', padx=(12, 4))
            btn(brow, 'Close',
                lambda: on_gripper('gripper_close', 'Close Gripper'),
                C['orange'], C['orange_dk'], width=8).pack(side='left', padx=4)

        if tuner_kwargs:
            sep = tk.Frame(self, bg=C['border'], height=1)
            sep.pack(fill='x', padx=12, pady=(8, 0))
            self.joint_tuner = PresetJointTuner(self, compact=True, **tuner_kwargs)
            self.joint_tuner.pack(fill='x')

    def _preset_clicked(self, name):
        if self.joint_tuner:
            self.joint_tuner.select_preset(name)
        self._on_preset(name, PRESET_LABELS[name])

    def set_state(self, state):
        label = state if state is not None else 'unknown'
        self.state_var.set(label)
        self.state_badge.config(bg=C['accent_dk'] if state else C['grey'])

    def set_blocked(self, message):
        self.blocked_var.set(message or '')

    def clear_blocked(self):
        self.blocked_var.set('')


class PresetEditorPanel(tk.Frame):
    """Full-page preset editor (Preset Editor tab)."""

    def __init__(self, parent, joint_ranges, get_presets, get_arm, is_session_active,
                 on_log, on_save, on_reload, get_test_speed):
        super().__init__(parent, bg=C['bg'])
        outer, inner = section(self, 'Preset Editor')
        outer.pack(fill='both', expand=True, padx=16, pady=8)
        self.tuner = PresetJointTuner(
            inner, joint_ranges=joint_ranges, get_presets=get_presets,
            get_arm=get_arm, is_session_active=is_session_active,
            on_log=on_log, on_save=on_save, on_reload=on_reload,
            get_test_speed=get_test_speed, compact=False,
        )
        self.tuner.pack(fill='both', expand=True)

    @property
    def preset_var(self):
        return self.tuner.preset_var

    def refresh_preset_list(self, select=None):
        self.tuner.refresh_preset_list(select=select)
