"""Simple shared-axis regional C1 plots, no new EEG data or analysis fitting."""
import os
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key] = '1'
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'Ergebnisse'
SUBJECT = 'EPCTL11'


def draw(a, b, stages, name, definition):
    t = (np.arange(len(a))+.5)/2
    duration = len(a)/2
    fig = plt.figure(figsize=(13, 8), constrained_layout=True)
    grid = fig.add_gridspec(3, 2, height_ratios=[.8, 2.4, 2.4])
    hyp = fig.add_subplot(grid[0, :])
    full = fig.add_subplot(grid[1, :], sharex=hyp)
    zooms = [fig.add_subplot(grid[2, i]) for i in range(2)]
    codes = {'W': 0, 'N1': 1, 'N2': 2, 'N3': 3, 'R': 4, 'L': 5}
    hyp.step(t, [codes.get(str(s), 5) for s in stages], where='mid', color='#444444', linewidth=.8)
    hyp.set_yticks(range(6)); hyp.set_yticklabels(['W', 'N1', 'N2', 'N3', 'REM', '?'], fontsize=8)
    hyp.invert_yaxis(); hyp.tick_params(labelbottom=False)
    hyp.set_ylabel('Stadium', fontsize=9)
    for ax in [full]+zooms:
        ax.plot(t, a, color='#245fa6', linewidth=1.1, label='Frontal betont')
        ax.plot(t, b, color='#d25c25', linewidth=1.1, label='Temporal betont')
        ax.axhline(0, color='#999999', linewidth=.6)
        ax.set_ylabel('C1 (ursprüngliche Skala)')
        ax.set_xlabel('Minuten ab Aufnahmebeginn')
        ax.grid(alpha=.15)
    full.set_xlim(0, duration)
    full.legend(loc='upper right', ncol=2, fontsize=10)
    full.set_title('Ganze Nacht: beide Kurven auf derselben Skala', fontsize=11)
    # Fixed quarters of the recording, not chosen for a striking effect.
    for ax, fraction, label in zip(zooms, [.25, .75], ['Früher Ausschnitt', 'Später Ausschnitt']):
        start, end = max(0, fraction*duration-30), min(duration, fraction*duration+30)
        ax.set_xlim(start, end)
        ax.set_ylim(full.get_ylim())
        ax.set_title('{}: {:.1f}–{:.1f} min'.format(label, start, end), fontsize=10)
        full.axvspan(start, end, color='#777777', alpha=.07)
    fig.suptitle(SUBJECT+' | Frontaler und temporaler C1-Verlauf\n'+definition+
                 '\n30-Sekunden-Epochen; ohne Glättung, Verschiebung oder nachträgliche Skalierung; Lücken bleiben offen', fontsize=11)
    fig.savefig(OUT / name, dpi=160)
    plt.close(fig)


def main():
    saved = dict(np.load(OUT / (SUBJECT+'_regional_curves.npz')))
    draw(saved['negative'], saved['positive'], saved['stages'], SUBJECT+'_frontal_temporal_R1.png',
         'R1-gewichtete Mittel; Gewichte aus den anderen sechs Personen, getrennt auf Summe 1 normiert')
    source = ROOT.parents[1] / 'ANPHY_Pilot' / 'results_quarter'
    metadata = json.loads((source / (SUBJECT+'_metadata.json')).read_text())
    x = np.load(source / (SUBJECT+'_pooled_C1.npy'))
    frontal = ['Fp1', 'Fp2', 'AF3', 'AF4', 'AF7', 'AF8', 'AFz',
               'F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F7', 'F8', 'Fz']
    temporal = ['FT7', 'FT8', 'FT9', 'FT10', 'T7', 'T8', 'TP7', 'TP8', 'TP9', 'TP10']
    assert all(ch in metadata['channels'] for ch in frontal+temporal)
    valid = np.isfinite(x).all(axis=1)
    a = x[:, [metadata['channels'].index(ch) for ch in frontal]].mean(axis=1)
    b = x[:, [metadata['channels'].index(ch) for ch in temporal]].mean(axis=1)
    a[~valid] = np.nan; b[~valid] = np.nan
    draw(a, b, saved['stages'], SUBJECT+'_frontal_temporal_anatomisch.png',
         'Ungewichtete anatomische Mittel: 16 frontale und 10 temporale Elektroden; gleiche vollständige Epochen')
    np.testing.assert_array_equal(np.isfinite(a), np.isfinite(saved['negative']))
    notes = ['# Frontaler und temporaler C1-Verlauf: EPCTL11', '',
             'Illustration im bestehenden Ordner 03. Der vorgemerkte frühe/späte N2-Effekt aus Ordner 04 bleibt erhalten. Keine weitere Person oder EEG-Datei geöffnet.', '',
             'EPCTL11_frontal_temporal_R1.png zeigt die zwei bereits berechneten R1-gewichteten Mittel in der unveränderten C1-Skala. Diese Seiten sind frontal/temporal betont, keine rein anatomischen Regionen.', '',
             'EPCTL11_frontal_temporal_anatomisch.png zeigt ergänzend einfache anatomische Mittel mit gleicher Gewichtung je Elektrode:', '',
             'Frontal: '+', '.join(frontal)+'.', '', 'Temporal: '+', '.join(temporal)+'.', '',
             'Beide Darstellungen verwenden dieselben vollständigen 63-Kanal-Epochen wie Vorarbeit 03. Keine neue kanalweise Standardisierung, Glättung, Zeitverschiebung, Offset- oder Verstärkungsanpassung. Fehlende Epochen bleiben Lücken. Positive C1-Werte bedeuten nicht größere physiologische Schlaftiefe; das ursprüngliche Vorzeichen bleibt erhalten.', '',
             'Zooms: 60-Minuten-Fenster um ein Viertel und drei Viertel der ursprünglichen Aufnahmezeit. Auswahl unabhängig von beobachteten Effekten; dieselbe y-Skala wie die ganze Nacht.', '',
             'Wiederholung: Python plot_regional_curves.py.']
    (OUT / (SUBJECT+'_frontal_temporal_Anmerkungen.md')).write_text('\n'.join(notes)+'\n', encoding='utf-8')
    print('Gespeichert: zwei gemeinsame Kurvendarstellungen für', SUBJECT, flush=True)


if __name__ == '__main__':
    main()
