"""Descriptive pooling of seven nights using identical R1 regional weights."""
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
from r1_temporal import regional_curves, PCA

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'Ergebnisse'
SOURCE = ROOT.parents[1] / 'ANPHY_Pilot' / 'results_quarter'
SUBJECTS = ['EPCTL11', 'EPCTL14', 'EPCTL25', 'EPCTL29', 'EPCTL07', 'EPCTL18', 'EPCTL05']
COLORS = {'W': '#d59b25', 'N1': '#66a697', 'N2': '#2878b8', 'N3': '#563691', 'R': '#cf547b', 'L': '#999999'}


def scatter(ax, x, y, stages, legend=False, alpha=.35, size=12):
    for stage, color in COLORS.items():
        mask = stages == stage
        if mask.any():
            label = {'R': 'REM', 'L': 'Unbekannt'}.get(stage, stage)
            ax.scatter(x[mask], y[mask], s=size, alpha=alpha, color=color,
                       edgecolors='none', label=label+' (n='+str(mask.sum())+')')
    ax.axhline(0, color='#777777', linewidth=.7)
    ax.axvline(0, color='#aaaaaa', linewidth=.6)
    ax.grid(alpha=.15)
    if legend:
        ax.legend(title='Schlafstadium', fontsize=9)


def main():
    model = np.load(PCA / 'Ergebnisse' / 'contrast_model.npz')
    loading = model['basis'][:, 0]
    channels = json.loads((PCA / 'Ergebnisse' / 'metrics.json').read_text())['channels']
    people, rows = {}, []
    for subject in SUBJECTS:
        metadata = json.loads((SOURCE / (subject+'_metadata.json')).read_text())
        order = [metadata['channels'].index(ch) for ch in channels]
        data = np.load(SOURCE / (subject+'_pooled_C1.npy'))[:, order]
        a, b, _, _ = regional_curves(data, loading)
        stages = np.load(SOURCE / (subject+'_stages.npy'))
        valid = np.isfinite(data).all(axis=1)
        x, y, labels = data[valid].mean(axis=1), (b-a)[valid], stages[valid]
        people[subject] = (x, y, labels)
        rows.extend({'subject': subject, 'epoch_index': int(t), 'stage': str(s),
                     'C1_global': float(g), 'C1_temp_minus_C1_front': float(d)}
                    for t, s, g, d in zip(np.flatnonzero(valid), labels, x, y))
    x, y, labels = [np.concatenate([people[s][i] for s in SUBJECTS]) for i in range(3)]
    fig, ax = plt.subplots(figsize=(10, 7), constrained_layout=True)
    scatter(ax, x, y, labels, legend=True)
    ax.set_xlabel('C1_global: arithmetisches Mittel der 63 Elektroden')
    ax.set_ylabel('C1_temp − C1_front (gemeinsame R1-Gewichte)')
    ax.set_title('Alle sieben Entwicklungsnächte | '+str(len(x))+' vollständige Epochen\n'+
                 'Identische regionale Gewichte für alle Personen; ursprüngliche C1-Skala', fontsize=12)
    limits = (ax.get_xlim(), ax.get_ylim())
    fig.savefig(OUT / 'ALLE_7_global_vs_regional_contrast.png', dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(2, 4, figsize=(15, 8), sharex=True, sharey=True, constrained_layout=True)
    for ax, subject in zip(axes.flat, SUBJECTS):
        scatter(ax, *people[subject], alpha=.55, size=10)
        ax.set_title(subject+' | n='+str(len(people[subject][0])), fontsize=11)
        ax.set_xlim(limits[0]); ax.set_ylim(limits[1])
    axes.flat[7].axis('off')
    axes.flat[7].text(0, .9, 'Identische Achsen und R1-Gewichte\nEin Punkt = 30-Sekunden-Epoche\n\n'+
                     'W: gold\nN1: grün\nN2: blau\nN3: violett\nREM: rosa\nUnbekannt: grau\n\n'+
                     'Deskriptive Entwicklungsdaten\nEpochen sind nicht unabhängig', transform=axes.flat[7].transAxes, fontsize=10, va='top')
    fig.supxlabel('C1_global')
    fig.supylabel('C1_temp − C1_front')
    fig.suptitle('Die sieben Nächte einzeln: Prüfung des gepoolten Zusammenhangs', fontsize=13)
    fig.savefig(OUT / 'ALLE_7_global_vs_regional_contrast_einzeln.png', dpi=160)
    plt.close(fig)
    with (OUT / 'ALLE_7_global_vs_regional_contrast.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    notes = ['# Gepoolter Scatterplot der sieben Entwicklungsnächte', '',
             'Identische Gewichte aus dem gemeinsamen R1-Modell der sieben Personen. Positive und negative Ladungen werden getrennt auf Gewichtssumme eins normiert. Diese rein deskriptive Pooldarstellung ist keine Auswertung unabhängig gelernter Gruppen. Die früheren Einzeldarstellungen nutzten jeweils R1 aus den anderen sechs Personen; ihre Gewichte unterscheiden sich geringfügig von denen dieser Pooldarstellung.', '',
             'x = arithmetischer C1-Mittelwert der 63 Elektroden; y = R1-gewichtetes Mittel der positiven Seite minus das der negativen Seite. Keine neue Standardisierung, Glättung oder Ausschluss unbekannter Schlafstadien. Nur vollständige Karten. Farbe kennzeichnet das Schlafstadium.', '',
             'Alle '+str(len(x))+' Punkte werden dargestellt, ohne Abschneiden von Ausreißern. Längere beziehungsweise vollständigere Nächte tragen mehr Punkte bei. Es wird keine gepoolte Regressionsgerade oder Epochen-Signifikanz berechnet. Für statistische Schlussfolgerungen müssten Personen gleich gewichtet und zeitliche Abhängigkeiten berücksichtigt werden.', '',
             'Die zusätzliche Einzelnachtansicht verwendet identische x/y-Grenzen, um zwischen- und innerhalbpersonale Unterschiede sichtbar zu machen.', '',
             'Vollständige Epochen je Person: '+', '.join(s+': '+str(len(people[s][0])) for s in SUBJECTS)+'.', '',
             'Wiederholung: Python plot_pooled_global_contrast.py. Keine weiteren EEGs oder ANPHY-Personen geöffnet.']
    (OUT / 'ALLE_7_global_vs_regional_contrast_Anmerkungen.md').write_text('\n'.join(notes)+'\n', encoding='utf-8')
    print('Gespeichert:', len(x), 'Punkte; Bereiche:', float(x.min()), float(x.max()), float(y.min()), float(y.max()))


if __name__ == '__main__':
    main()
