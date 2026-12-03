"""EPCTL11: global original C1 versus temporal minus frontal R1 mean."""
import os
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key] = '1'
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'Ergebnisse'
SUBJECT = 'EPCTL11'


def main():
    data = dict(np.load(OUT / (SUBJECT+'_regional_curves.npz')))
    x = data['global_C1']
    y = data['positive']-data['negative']
    stages = data['stages']
    valid = np.isfinite(x) & np.isfinite(y)
    fig, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)
    colors = {'W': '#d59b25', 'N1': '#66a697', 'N2': '#2878b8',
              'N3': '#563691', 'R': '#cf547b', 'L': '#999999'}
    for stage, color in colors.items():
        mask = valid & (stages == stage)
        if mask.any():
            label = {'R': 'REM', 'L': 'Unbekannt'}.get(stage, stage)
            ax.scatter(x[mask], y[mask], s=22, alpha=.65, color=color,
                       edgecolors='none', label=label+' (n='+str(mask.sum())+')')
    ax.axhline(0, color='#777777', linewidth=.8)
    ax.axvline(0, color='#aaaaaa', linewidth=.6)
    ax.set_xlabel('C1_global: arithmetisches Mittel der 63 Elektroden')
    ax.set_ylabel('C1_temp − C1_front (R1-gewichtete Mittel)')
    ax.set_title(SUBJECT+' | Regionaler C1-Unterschied gegen globales C1\n'+
                 'Ein Punkt je vollständiger 30-Sekunden-Epoche; ursprüngliche C1-Skala', fontsize=11)
    ax.grid(alpha=.15)
    ax.legend(title='Schlafstadium', fontsize=9)
    fig.savefig(OUT / (SUBJECT+'_global_vs_regional_contrast.png'), dpi=170)
    plt.close(fig)
    np.savetxt(OUT / (SUBJECT+'_global_vs_regional_contrast.csv'),
               np.column_stack([data['epoch_index'][valid], x[valid], y[valid], stages[valid]]),
               fmt='%s', delimiter=',', header='epoch_index,C1_global,C1_temp_minus_C1_front,stage', comments='')
    print('Gespeichert:', OUT / (SUBJECT+'_global_vs_regional_contrast.png'))


if __name__ == '__main__':
    main()
