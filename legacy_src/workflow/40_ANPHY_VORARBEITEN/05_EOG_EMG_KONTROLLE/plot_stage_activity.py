"""Stage activity bars with the same person-balanced aggregation as C1 bars."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / 'Ergebnisse'
STAGES = ['W', 'N1', 'N2', 'N3', 'R']
SUBJECTS = ['EPCTL11', 'EPCTL14', 'EPCTL25', 'EPCTL29', 'EPCTL07', 'EPCTL18', 'EPCTL05']
COLORS = ['#d59b25', '#66a697', '#2878b8', '#563691', '#cf547b']


def main():
    source = OUT / 'epoch_features.csv'
    with source.open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    summary = {
        'aggregation': 'arithmetic mean within each person/stage, then equal mean over seven people',
        'unit': 'EDF physical scale, unspecified unit in auxiliary channel headers; not validated microvolts',
        'selection': 'available complete C1 maps; known stages; all activity levels, not quiet subset',
        'stages': STAGES, 'subject_order': SUBJECTS,
        'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'error_bars': 'none; seven actual person means shown',
        'metrics': {},
    }
    records = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
    for ax, feature, title in zip(axes, ['EOG_RMS', 'EMG_RMS'],
                                 ['EOG-Aktivität (0,3–5 Hz)', 'Kinn-EMG-Aktivität (20–100 Hz)']):
        values = np.full((7, 5), np.nan)
        counts = np.zeros((7, 5), dtype=int)
        for i, subject in enumerate(SUBJECTS):
            for j, stage in enumerate(STAGES):
                selected = np.array([float(r[feature]) for r in rows
                                     if r['subject'] == subject and r['stage'] == stage])
                assert selected.size and np.isfinite(selected).all() and (selected >= 0).all()
                values[i, j] = selected.mean()
                counts[i, j] = selected.size
                records.append({'metric': feature, 'subject': subject, 'stage': stage,
                                'epochs': selected.size, 'mean_RMS': values[i, j]})
        means = values.mean(axis=0)
        pos = np.arange(5)
        ax.bar(pos, means, color=COLORS, alpha=.65, width=.65)
        for i, offset in enumerate(np.linspace(-.2, .2, 7)):
            ax.scatter(pos + offset, values[i], s=32, color='#333333',
                       edgecolors='white', linewidth=.5, zorder=3)
        for j, mean in enumerate(means):
            ax.annotate(f'{mean:.2f}', (j, mean), xytext=(0, 7),
                        textcoords='offset points', ha='center', weight='bold')
        ax.set_xticks(pos)
        ax.set_xticklabels(['Wach', 'N1', 'N2', 'N3', 'REM'])
        ax.set_xlabel('Schlafstadium')
        ax.set_ylabel('Mittlere RMS-Aktivität (EDF-Skala)')
        ax.set_ylim(0, values.max() * 1.12)
        ax.set_title(title)
        ax.grid(axis='y', alpha=.15)
        ax.set_axisbelow(True)
        summary['metrics'][feature] = {
            'person_balanced_means': means.tolist(),
            'person_stage_means': values.tolist(), 'person_stage_epoch_counts': counts.tolist(),
            'all_epochs_pooled_means': (values * counts).sum(axis=0).__truediv__(counts.sum(axis=0)).tolist(),
        }
    fig.suptitle('Aktivität nach Schlafstadium | sieben Entwicklungsnächte\n'
                 'Balken: Mittel der sieben Personenmittel; Punkte: einzelne Personen', fontsize=12)
    fig.supxlabel('Hilfskanal-Einheit im EDF unbekannt: keine belegten Mikrovoltwerte', fontsize=10)
    fig.savefig(OUT / '05_EOG_EMG_nach_Schlafstadium.png', dpi=170)
    plt.close(fig)
    (OUT / '05_EOG_EMG_nach_Schlafstadium.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    with (OUT / '05_EOG_EMG_nach_Schlafstadium_Personen.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps({k: v['person_balanced_means'] for k, v in summary['metrics'].items()}, indent=2))


if __name__ == '__main__':
    main()
