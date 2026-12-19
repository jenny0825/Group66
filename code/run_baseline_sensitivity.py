"""One-at-a-time sensitivity analysis of the fitted baseline ODE.

Run from the project directory with: python code/run_baseline_sensitivity.py
The low/high values are illustrative perturbations, not confidence bounds.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
PARAMS = json.loads((ROOT / 'data' / 'model_parameters.json').read_text())['baseline_ode']

weeks = np.linspace(1, 10, 181)
t = weeks - 1

def baseline(params):
    return 100 * (params['A_eq'] + (params['A0'] - params['A_eq']) * np.exp(-params['k'] * t))


scenarios = [
    ('k', r'Decay rate $k$ (week$^{-1}$)', [0.10, 0.35]),
    ('A0', r'Initial probability $A_0$', [0.70, 0.90]),
    ('A_eq', r'Equilibrium probability $A_{\mathrm{eq}}$', [0.20, 0.40]),
]

plt.rcParams.update({'font.size': 13, 'axes.titlesize': 14, 'axes.labelsize': 14})
fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.7), sharex=True, sharey=True, layout='constrained')
for ax, (key, title, bounds) in zip(axes, scenarios):
    for value, color, label in [(bounds[0], '#d97706', 'Low'), (bounds[1], '#198754', 'High')]:
        trial = dict(PARAMS, **{key: value})
        ax.plot(weeks, baseline(trial), color=color, linestyle='--', linewidth=2, label=f'{label}: {value:.2f}')
    ax.plot(weeks, baseline(PARAMS), color='#1565a6', linewidth=2.8,
            label=f'Fitted: {PARAMS[key]:.4f}')
    ax.set_title(title)
    ax.set_xlabel('Teaching week')
    ax.set_xticks([1, 4, 7, 10])
    ax.set_ylim(20, 95)
    ax.set_xlim(1, 10)
    ax.set_yticks([20, 40, 60, 80])
    ax.grid(alpha=0.20)
    ax.legend(loc='upper right', fontsize=11, framealpha=0.95)
axes[0].set_ylabel('Baseline check-in rate (%)')
fig.savefig(OUT / 'baseline_parameter_sensitivity.png', dpi=240, facecolor='white')
plt.close(fig)
