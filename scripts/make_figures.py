#!/usr/bin/env python3
"""Plot training curves and test-metric comparison (run on C550 or any env with matplotlib)."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read_history(p):
    ep, loss = [], []
    with open(p, newline='') as f:
        for row in csv.DictReader(f):
            ep.append(int(row['epoch'])); loss.append(float(row['train_loss']))
    return np.array(ep), np.array(loss)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', default='/data/aero_work/runs')
    ap.add_argument('--out', default='/data/aero_work/figs')
    args = ap.parse_args()
    run_dir = Path(args.run_dir); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    g_m = json.loads((run_dir / 'geopt8l_e200/metrics.json').read_text())
    s_m = json.loads((run_dir / 'scratch8l_e200/metrics.json').read_text())
    g_ep, g_loss = read_history(run_dir / 'geopt8l_e200/history.csv')
    s_ep, s_loss = read_history(run_dir / 'scratch8l_e200/history.csv')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    ax.plot(g_ep, g_loss, label='GeoPT-8L fine-tune', color='#1f77b4')
    ax.plot(s_ep, s_loss, label='Transolver-8L from scratch', color='#d62728')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Training relative L2 loss')
    ax.set_title('Training curves (11 runs, 16k points/step)')
    ax.grid(alpha=0.3); ax.legend()

    ax = axes[1]
    metrics = ['Pressure L2', 'WSS L2', 'Cd MARE']
    gv = [g_m['test']['agg']['pressure_l2'], g_m['test']['agg']['wss_l2'], g_m['test']['agg']['cd_mare']]
    sv = [s_m['test']['agg']['pressure_l2'], s_m['test']['agg']['wss_l2'], s_m['test']['agg']['cd_mare']]
    x = np.arange(len(metrics)); w = 0.36
    b1 = ax.bar(x - w / 2, gv, w, label='GeoPT-8L fine-tune', color='#1f77b4')
    b2 = ax.bar(x + w / 2, sv, w, label='From scratch', color='#d62728')
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.02,
                    f'{b.get_height():.3f}', ha='center', va='bottom', fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(metrics); ax.set_ylabel('Error (lower is better)')
    ax.set_title('Held-out test set (4 runs, 70k points)')
    ax.grid(axis='y', alpha=0.3); ax.legend()
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'training_metrics.{ext}', dpi=160)
    print('wrote', out / 'training_metrics.png')

    # Cd predicted vs reference scatter
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    for m, label, color in [(g_m, 'GeoPT-8L fine-tune', '#1f77b4'), (s_m, 'From scratch', '#d62728')]:
        xs = [r['cd_ref_csv'] for r in m['test']['per_run']]
        ys = [r['cd_pred'] for r in m['test']['per_run']]
        ax.scatter(xs, ys, label=label, color=color, s=36)
    lims = [0.24, 0.35]
    ax.plot(lims, lims, 'k--', lw=1)
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel('Reference CFD Cd'); ax.set_ylabel('Predicted Cd (integrated)')
    ax.set_title('Held-out test runs'); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'cd_scatter.png', dpi=160)
    print('wrote', out / 'cd_scatter.png')


if __name__ == '__main__':
    main()
