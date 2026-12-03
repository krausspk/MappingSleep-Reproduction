"""Stage means of regional C1 contrast, equally weighted across seven people."""
import os
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key] = '1'
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / 'Ergebnisse'
STAGES = ['W', 'N1', 'N2', 'N3', 'R']
SUBJECTS = ['EPCTL11', 'EPCTL14', 'EPCTL25', 'EPCTL29', 'EPCTL07', 'EPCTL18', 'EPCTL05']


def main():
    with (OUT / 'ALLE_7_global_vs_regional_contrast.csv').open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    values = np.full((len(SUBJECTS), len(STAGES)), np.nan)
    records = []
    epoch_means, counts = [], []
    for j, stage in enumerate(STAGES):
        all_values = [float(r['C1_temp_minus_C1_front']) for r in rows if r['stage'] == stage]
        epoch_means.append(float(np.mean(all_values)))
        counts.append(len(all_values))
        for i, subject in enumerate(SUBJECTS):
            selected = [float(r['C1_temp_minus_C1_front']) for r in rows
                        if r['subject'] == subject and r['stage'] == stage]
            if selected:
                values[i, j] = np.mean(selected)
                records.append({'subject': subject, 'stage': stage, 'epochs': len(selected),
                                'mean_C1_temp_minus_C1_front': values[i, j]})
    assert np.isfinite(values).all(), 'Not all subjects contribute every stage'
    means = values.mean(axis=0)
    fig, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)
    colors = ['#d59b25', '#66a697', '#2878b8', '#563691', '#cf547b']
    positions = np.arange(5)
    ax.bar(positions, means, color=colors, alpha=.65, width=.65)
    offsets = np.linspace(-.20, .20, len(SUBJECTS))
    for i, subject in enumerate(SUBJECTS):
        ax.scatter(positions+offsets[i], values[i], s=32, color='#333333',
                   edgecolors='white', linewidth=.5, zorder=3)
    for j, mean in enumerate(means):
        ax.annotate('{:.2f}'.format(mean), (j, mean), xytext=(0, 7),
                    textcoords='offset points', ha='center', fontsize=11, weight='bold')
    ax.axhline(0, color='#777777', linewidth=.8)
    ax.set_xticks(positions)
    ax.set_xticklabels(['Wach', 'N1', 'N2', 'N3', 'REM'])
    ax.set_ylabel('C1_temp − C1_front (gemeinsame R1-Gewichte)')
    ax.set_xlabel('Schlafstadium')
    ax.set_title('Regionaler C1-Unterschied nach Schlafstadium | sieben Nächte\n'+
                 'Balken: Mittel der sieben Personenmittel; Punkte: einzelne Personen', fontsize=12)
    ax.grid(axis='y', alpha=.15)
    ax.set_axisbelow(True)
    ax.set_ylim(min(-.35, float(values.min())-.15), float(values.max())+.35)
    fig.savefig(OUT / 'ALLE_7_regional_contrast_nach_Schlafstadium.png', dpi=170)
    plt.close(fig)
    with (OUT / 'ALLE_7_regional_contrast_nach_Schlafstadium_Personen.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    summary = {'definition': 'positive temporal-emphasis R1 mean minus negative frontal-emphasis R1 mean',
               'aggregation': 'mean within each person/stage, then equal mean over seven people',
               'stages': STAGES, 'person_balanced_means': means.tolist(),
               'all_epochs_pooled_means': epoch_means, 'epoch_counts': counts,
               'subject_order': SUBJECTS, 'person_stage_means': values.tolist(),
               'unknown_stage_excluded': True, 'error_bars': 'none; actual individual-person means shown'}
    (OUT / 'ALLE_7_regional_contrast_nach_Schlafstadium.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(dict(zip(STAGES, means.tolist())), indent=2))


if __name__ == '__main__':
    main()
