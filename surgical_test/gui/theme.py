"""Shared Tkinter theme helpers for the voice-control GUI."""

import tkinter as tk

C = {
    'bg':        '#0d0d0d',
    'surface':   '#1a1a1a',
    'border':    '#2e2e2e',
    'text':      '#ffffff',
    'subtext':   '#a0a0a0',
    'accent':    '#C41230',   # CMU red — primary actions
    'accent_dk': '#8f0d22',
    'green':     '#C41230',   # legacy alias (CMU red buttons)
    'green_dk':  '#8f0d22',
    'success':   '#4ade80',   # green — recognised commands / OK status
    'blue':      '#C41230',
    'blue_dk':   '#8f0d22',
    'orange':    '#5a5a5a',
    'orange_dk': '#3a3a3a',
    'red':       '#C41230',
    'red_dk':    '#8f0d22',
    'grey':      '#2e2e2e',
    'grey_dk':   '#1a1a1a',
    'warn':      '#fbbf24',
    'fail':      '#f87171',
}


def btn(parent, text, cmd, color, color_dk, state='normal', width=14, big=False):
    """Flat-style button with hover effect."""
    fsize = 13 if big else 11
    b = tk.Button(
        parent, text=text, command=cmd,
        bg=color, fg='#111111', activebackground=color_dk, activeforeground='#111111',
        font=('Helvetica', fsize, 'bold'), width=width,
        relief='flat', bd=0, padx=12, pady=8,
        cursor='hand2', state=state,
    )
    b.bind('<Enter>', lambda e: b.config(bg=color_dk) if b['state'] != 'disabled' else None)
    b.bind('<Leave>', lambda e: b.config(bg=color) if b['state'] != 'disabled' else None)
    return b


def section(parent, title):
    """Dark card-style frame with a title label."""
    outer = tk.Frame(parent, bg=C['bg'])
    tk.Label(outer, text=title.upper(), bg=C['bg'], fg=C['subtext'],
             font=('Helvetica', 9, 'bold')).pack(anchor='w', padx=2, pady=(8, 2))
    inner = tk.Frame(outer, bg=C['surface'], bd=0,
                     highlightbackground=C['border'], highlightthickness=1)
    inner.pack(fill='x', padx=0, pady=0)
    return outer, inner
