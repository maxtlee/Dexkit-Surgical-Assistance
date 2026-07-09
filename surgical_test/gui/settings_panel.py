"""Voice recognition threshold settings panel."""

import tkinter as tk

from gui.theme import C, btn, section


class SettingsPanel(tk.Frame):
    """Editable voice/STT thresholds (applied on Save)."""

    def __init__(self, parent, get_values, on_save):
        super().__init__(parent, bg=C['bg'])
        self._get_values = get_values
        self._on_save = on_save

        outer, inner = section(self, 'Voice Settings')
        outer.pack(fill='x', padx=16, pady=8)

        grid = tk.Frame(inner, bg=C['surface'])
        grid.pack(fill='x', padx=12, pady=12)
        grid.columnconfigure(1, weight=1)

        self._fields = {}
        specs = [
            ('fuzzy_min_score', 'Fuzzy match min score (0–100)', '80'),
            ('min_avg_logprob', 'Min avg logprob (e.g. -1.0)', '-1.0'),
            ('max_no_speech_prob', 'Max no-speech prob (0–1)', '0.6'),
            ('cmd_debounce_s', 'Command debounce (seconds)', '1.5'),
            ('wake_word_required', 'Wake word required (1=yes, 0=no)', '1'),
        ]
        for row, (key, label, default) in enumerate(specs):
            tk.Label(grid, text=label, bg=C['surface'], fg=C['subtext'],
                     font=('Helvetica', 11), anchor='w').grid(
                row=row, column=0, sticky='w', pady=4, padx=(0, 12))
            var = tk.StringVar(value=default)
            tk.Entry(grid, textvariable=var, width=12,
                     bg=C['border'], fg=C['text'], insertbackground=C['text'],
                     relief='flat', font=('Helvetica', 11)).grid(
                row=row, column=1, sticky='w', pady=4)
            self._fields[key] = var

        btn_row = tk.Frame(inner, bg=C['surface'])
        btn_row.pack(fill='x', padx=12, pady=(0, 12))
        btn(btn_row, 'Load Current', self._load_current,
            C['grey'], C['grey_dk'], width=14).pack(side='left', padx=(0, 8))
        btn(btn_row, 'Apply Settings', self._apply,
            C['accent'], C['accent_dk'], width=14).pack(side='left')

        tk.Label(
            inner,
            text='Changes apply immediately. Restart listening if already active.',
            bg=C['surface'], fg=C['subtext'], font=('Helvetica', 10),
            wraplength=560, justify='left',
        ).pack(anchor='w', padx=12, pady=(0, 12))

        self._load_current()

    def _load_current(self):
        vals = self._get_values()
        for key, var in self._fields.items():
            if key in vals:
                var.set(str(vals[key]))

    def _apply(self):
        try:
            payload = {
                'fuzzy_min_score': int(self._fields['fuzzy_min_score'].get()),
                'min_avg_logprob': float(self._fields['min_avg_logprob'].get()),
                'max_no_speech_prob': float(self._fields['max_no_speech_prob'].get()),
                'cmd_debounce_s': float(self._fields['cmd_debounce_s'].get()),
                'wake_word_required': bool(int(self._fields['wake_word_required'].get())),
            }
        except ValueError as e:
            self._on_save(None, f'Invalid setting value: {e}')
            return
        self._on_save(payload, None)
