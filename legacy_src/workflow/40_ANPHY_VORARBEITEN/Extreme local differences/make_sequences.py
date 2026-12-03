"""Display consecutive original C1 maps for the conservatively screened cases."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import json
from pathlib import Path
import numpy as np
import mne
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from search_extreme_local import ROOT, BASE, OUT, DEVELOPMENT, sha

LABELS = {'W': 'Wake', 'N1': 'N1', 'N2': 'N2', 'N3': 'N3', 'R': 'REM'}
VARIANTS = ['diff_restd', 'two_restd', 'diff_fixedstd', 'two_fixedstd']


def bundle_pdfs():
    from pypdf import PdfReader, PdfWriter
    inputs = [OUT / '00_Uebersicht_Original.pdf', OUT / '00_Uebersicht_Relative.pdf']
    for prefix in ['01_EPCTL02_W', '02_EPCTL14_N2', '03_EPCTL14_N3', '04_EPCTL27_R']:
        inputs += [OUT / (prefix + '_Original.pdf'), OUT / (prefix + '_Relative.pdf')]
    writer = PdfWriter()
    for source in inputs:
        writer.append(str(source))
    writer.add_metadata({'/Title': 'Extreme local C1 differences: exploratory map sequences'})
    destination = OUT / 'Extreme_local_differences.pdf'
    with destination.open('wb') as stream:
        writer.write(stream)
    assert len(PdfReader(str(destination)).pages) == 10


def clock(seconds):
    seconds = int(seconds)
    return '{:02d}:{:02d}:{:02d}'.format(seconds // 3600, seconds // 60 % 60, seconds % 60)


def positions_from_xyz(xyz):
    center = np.linalg.lstsq(np.column_stack([2 * xyz, np.ones(len(xyz))]),
        (xyz ** 2).sum(axis=1), rcond=None)[0][:3]
    relative = xyz - center
    theta = np.arccos(np.clip(relative[:, 2] / np.linalg.norm(relative, axis=1), -1, 1))
    pos = np.column_stack([-relative[:, 1], relative[:, 0]])
    pos *= (theta / np.maximum(np.linalg.norm(relative[:, :2], axis=1), 1e-9))[:, None]
    pos /= np.max(np.linalg.norm(pos, axis=1))
    return pos


def topomap(ax, values, pos, relative=False):
    cmap, limits = ('PRGn', (-4, 4)) if relative else ('coolwarm', (-8, 8))
    mne.viz.plot_topomap(values, pos, axes=ax, show=False, vlim=limits, cmap=cmap,
        image_interp='linear', sensors=True, contours=0, extrapolate='head',
        border='mean', sphere=(0, 0, 0, 1.05), res=128)


def save_figure(fig, name):
    fig.savefig(OUT / (name + '.png'), dpi=220)
    fig.savefig(OUT / (name + '.pdf'))
    plt.close(fig)


def sequence(case, maps, pos, number, relative=False):
    shown = maps - maps.mean(axis=1, keepdims=True) if relative else maps
    fig, axes = plt.subplots(4, 5, figsize=(11, 9))
    for i, (ax, values) in enumerate(zip(axes.flat, shown)):
        topomap(ax, values, pos, relative)
        ax.set_title(clock(case['start_seconds'] + i * 30) + '\ng={:+.2f}'.format(maps[i].mean()), fontsize=8.5, pad=2)
    fig.subplots_adjust(left=.035, right=.965, bottom=.135, top=.81, wspace=.16, hspace=.37)
    title = 'Relative C1: instantaneous global mean removed' if relative else 'Original C1 scalp maps: twenty consecutive epochs'
    fig.text(.5, .972, title, ha='center', fontsize=14, fontweight='bold')
    fig.text(.5, .942, '{} | {} | {} to {} | 10 min'.format(case['subject'], LABELS[case['stage']],
        clock(case['start_seconds']), clock(case['end_seconds_exclusive'])), ha='center', fontsize=11)
    fig.text(.5, .915, 'All 63 channels valid in every epoch; conservative spatial-neighbor screen passed', ha='center', fontsize=9)
    fig.text(.5, .888, 'Read left to right, then top to bottom. Each map: 30 s; title g: original global C1.', ha='center', fontsize=9)
    ca = fig.add_axes([.27, .082, .46, .018])
    limit = 4 if relative else 8
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(-limit, limit), cmap='PRGn' if relative else 'coolwarm'),
        cax=ca, orientation='horizontal', extend='both')
    cb.set_label('C1 - instantaneous global C1' if relative else 'Original C1', fontsize=10)
    fig.text(.5, .012, 'Shared fixed color scale; values beyond limits are saturated. Nose up, left on left. '
        'Spatial interpolation only; no temporal smoothing.', ha='center', fontsize=8)
    name = '{:02d}_{}_{}_{}'.format(number, case['subject'], case['stage'], 'Relative' if relative else 'Original')
    save_figure(fig, name)


def cleaning_control(case, maps, channels):
    subject = case['subject']
    if subject in DEVELOPMENT:
        source = BASE / '06_EOG_BEREINIGUNG' / 'Ergebnisse' / (subject + '_clean_C1.npz')
    else:
        source = BASE / '10_ARTEFAKTE_BESTAETIGUNG' / 'Ergebnisse' / subject / 'clean_C1.npz'
    first, end = case['first_epoch'], case['end_epoch_exclusive']
    with np.load(source, allow_pickle=False) as z:
        order = [z['channels'].astype(str).tolist().index(c) for c in channels]
        original = z['original'][first:end][:, order]
        variants = {variant: z[variant][first:end][:, order].copy() for variant in VARIANTS}
    np.testing.assert_allclose(original, maps, rtol=0, atol=1e-7)
    common = np.isfinite(maps).all(axis=1)
    for matrix in variants.values():
        common &= np.isfinite(matrix).all(axis=1)
    metrics = {}
    for variant, matrix in dict(original=maps, **variants).items():
        if common.any():
            values = matrix[common]
            spread = np.quantile(values, .9, axis=1) - np.quantile(values, .1, axis=1)
            pattern = (values - values.mean(axis=1, keepdims=True)).mean(axis=0)
            metrics[variant] = dict(median_spatial_P90_minus_P10=float(np.median(spread)),
                mean_relative_pattern=pattern.tolist())
    return dict(source=str(source), sha256=sha(source), common_epochs=int(common.sum()),
        metrics=metrics, purpose='Post-selection sensitivity, not ranking or artifact-free verification')


def main():
    search = json.loads((OUT / 'Suche.json').read_text(encoding='utf-8'))
    with np.load(BASE / '09_BESTAETIGUNG_STARTBEREIT' / 'Referenz.npz', allow_pickle=False) as z:
        channels, xyz = z['channels'].astype(str).tolist(), z['xyz'].copy()
    pos = positions_from_xyz(xyz)
    assert pos[channels.index('Fp1'), 1] > pos[channels.index('O1'), 1]
    assert pos[channels.index('T7'), 0] < pos[channels.index('T8'), 0]
    data, reports = {}, []
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42})
    selected = search['selected']
    for number, case in enumerate(selected, 1):
        source = BASE / '07_C1_BATCH' / 'Ergebnisse' / case['subject'] / 'C1_frozen.npz'
        with np.load(source, allow_pickle=False) as z:
            order = [z['channels'].astype(str).tolist().index(c) for c in channels]
            maps = z['C1'][case['first_epoch']:case['end_epoch_exclusive']][:, order].copy()
            flags = z['quality_flags'][case['first_epoch']:case['end_epoch_exclusive']][:, order]
            stages = z['stages'][case['first_epoch']:case['end_epoch_exclusive']]
        assert maps.shape == (20, 63) and np.isfinite(maps).all() and (flags == 0).all()
        assert np.all(stages == case['stage'])
        case['original_saturated_cells'] = int((np.abs(maps) > 8).sum())
        case['relative_saturated_cells'] = int((np.abs(maps - maps.mean(axis=1, keepdims=True)) > 4).sum())
        case['cleaning_control'] = cleaning_control(case, maps, channels)
        reports.append(case)
        data['case{:02d}_maps'.format(number)] = maps
        data['case{:02d}_times_seconds'.format(number)] = np.arange(case['first_epoch'], case['end_epoch_exclusive']) * 30
        sequence(case, maps, pos, number)
        sequence(case, maps, pos, number, relative=True)
        print('Case {}: {} {} sequences saved'.format(number, case['subject'], case['stage']), flush=True)
    # Small overview: five unaveraged snapshots spanning each selected episode.
    for relative, name in [(False, '00_Uebersicht_Original'), (True, '00_Uebersicht_Relative')]:
        fig, axes = plt.subplots(len(selected), 5, figsize=(11, 2.4 * len(selected)), squeeze=False)
        for i, case in enumerate(selected):
            maps = data['case{:02d}_maps'.format(i + 1)]
            shown = maps - maps.mean(axis=1, keepdims=True) if relative else maps
            for j, epoch in enumerate([0, 5, 10, 15, 19]):
                topomap(axes[i, j], shown[epoch], pos, relative)
                axes[i, j].set_title(clock(case['start_seconds'] + epoch * 30), fontsize=9, pad=3)
                if j == 0:
                    axes[i, j].text(-.07, .48, '{}\n{}'.format(case['subject'], LABELS[case['stage']]),
                        transform=axes[i, j].transAxes, ha='right', va='center', fontsize=10, fontweight='bold')
        fig.subplots_adjust(left=.12, right=.97, bottom=.125, top=.875, wspace=.13, hspace=.30)
        fig.text(.5, .975, 'Sustained local C1 differences: individual ten-minute episodes', ha='center', fontsize=13, fontweight='bold')
        fig.text(.5, .945, 'Global-centered relative maps' if relative else 'Original C1 maps', ha='center', fontsize=11)
        fig.text(.5, .916, 'Five individual epochs shown per episode; full twenty-epoch sequences provided separately', ha='center', fontsize=9)
        ca = fig.add_axes([.29, .075, .46, .015])
        limit = 4 if relative else 8
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(-limit, limit), cmap='PRGn' if relative else 'coolwarm'),
            cax=ca, orientation='horizontal', extend='both')
        cb.set_label('C1 - instantaneous global C1' if relative else 'Original C1')
        fig.text(.5, .012, 'All 63 original EEG quality flags zero; conservative neighbor screen. '
            'No temporal smoothing or map averaging. Not proof of artifact freedom.', ha='center', fontsize=8)
        save_figure(fig, name)
    np.savez_compressed(OUT / 'Ausgewaehlte_Karten.npz', channels=np.array(channels), xyz=xyz, plot_positions=pos, **data)
    result = dict(search=search, examples=reports,
        interpolation='MNE linear interpolation with mean border extension for display only; no added measured electrodes or spatial smoothing of values',
        original_scale=[-8, 8], relative_scale=[-4, 4], script_sha256=sha(Path(__file__)))
    (OUT / 'Beispiele_und_Kontrollen.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    lines = ['# Extreme local differences: illustrative cases', '',
        '28 Naechte durchsucht; {} vollstaendige Zehn-Minuten-Fenster, davon {} nach konservativer Nachbarschaftspruefung. '
        'Ueberlappende Fenster sind keine unabhaengigen Beobachtungen.'.format(search['candidate_windows'], search['spatially_screened_windows']), '',
        'Gezeigt werden je Stadium die staerksten anhaltenden, kohaerenten Kontraste unter den geprueften Fenstern. '
        'Dies sind bewusst Extrembeispiele, keine Schaetzung ihrer Haeufigkeit in der Kohorte. '
        'N1 hat keine passende zehnminuetige ununterbrochene Episode unter diesen Kriterien.', '',
        '| Person | Stadium | Beginn | P90-P10: unteres Quartil | Minimum ueber20Epochen | Kohaerenz | EOG-Perzentil | EMG-Perzentil |',
        '|---|---|---|---:|---:|---:|---:|---:|']
    for case in reports:
        lines.append('| {} | {} | {} | {:.2f} | {:.2f} | {:.2f} | {:.0f}% | {:.0f}% |'.format(
            case['subject'], LABELS[case['stage']], clock(case['start_seconds']), case['sustained_P90_minus_P10'],
            case['minimum_P90_minus_P10'], case['coherence'], case['EOG_within_stage_percentile'] * 100,
            case['EMG_within_stage_percentile'] * 100))
    lines += ['', '## Qualitaet und Auswahl', '',
        'Jede Originalkarte hat alle63 endlichen Werte und null Qualitaetsflags: urspruengliche EEG-Grenzen '
        '(maximale Amplitude1mV und45-55Hz-RMS10microvolt) sind erfuellt. '
        'Alle20Epochen einer Folge besitzen dasselbe professionelle Label. Hilfssignale sind endlich/unclipped.', '',
        'Zusaetzlich: vier raeumlich naechste Nachbarn je Elektrode aus den physischen Kopfkoordinaten. '
        'Der groesste kanalweise Median des absoluten Abstandes vom Nachbarmedian darf2.5C1 nicht uebersteigen; '
        'kein einzelner Abstand darf groesser als6C1 sein. Diese konservativen illustrativen Kriterien '
        'wurden fuer diese explorative Suche eingefuehrt, nicht als validierter Elektrodendetektor. '
        'Sie koennen auch echte scharf begrenzte Effekte ausschliessen. Die ausgeschlossenen Kandidaten bleiben im CSV sichtbar.', '',
        'Rangfolge: raeumlicher90%-minus10%-Quantilabstand jeEpoche; dessen zeitliches unteresQuartil '
        'multipliziert mitsqrt(Kohaerenz). Kohaerenz ist die Energie der mittleren global-zentriertenKarte '
        'geteilt durch die mittlere Energie der Einzelkarten. Damit werden breite und ueber vieleEpochen '
        'wiederkehrende Muster bevorzugt. Ein Einzelelektrodenextrem allein begruendet den Rang nicht.', '',
        'Die N2-Auswahl hat beide Hilfsaktivitaetsmediane im unteren Bereich der jeweiligen Person/Stadium-Verteilung. '
        'Dies ist nur relativ niedrig, nicht artefaktfrei. Die hoechste Auspraegung anderer Stadien kann mit '
        'hoeherer EOG-Aktivitaet einhergehen; diese Beispiele sind entsprechend einzuordnen.', '',
        'Originale und global-zentrierte Karten haben jeweils feste, zwischen allen Personen/Epochen geteilte Skalen. '
        'Nur zur Anzeige wird raeumlich linear interpoliert, mit geschaetzten Randwerten; die63 Messwerte '
        'werden nicht geglaettet. Zeitlich wird weder gemittelt noch interpoliert. Vollfolgen enthalten '
        'alle20 direkt aufeinanderfolgenden Epochen; die Uebersicht zeigt nur fuenf davon.', '',
        '## Augenregressions-Sensitivitaet auf denselben Fenstern', '',
        'Vier bereits vorhandene Korrekturvarianten wurden erst nach der Auswahl verglichen. '
        'Die Tabelle nutzt proBeispiel denselben Schnitt gemeinsam gueltiger kompletter Karten. '
        'Werte sind Mediane der raeumlichenP90-P10-Abstaende, keine Artefaktquoten.', '',
        '| Person/Stadium | GemeinsameEpochen | Original | diff_restd | two_restd | diff_fixedstd | two_fixedstd |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for case in reports:
        control = case['cleaning_control']
        vals = [control['metrics'].get(key, {}).get('median_spatial_P90_minus_P10') for key in ['original'] + VARIANTS]
        cells = ['{:.2f}'.format(v) if v is not None else 'n/a' for v in vals]
        lines.append('| {}/{} | {} | {} |'.format(case['subject'], LABELS[case['stage']], control['common_epochs'], ' | '.join(cells)))
    lines += ['', '## Grenzen', '',
        'Die Pruefungen reduzieren offensichtliche oder isolierte Kanalauffaelligkeiten, beweisen aber nicht '
        'das Fehlen aller Elektroden-, Augen- oder Muskelprobleme. Die Augenregression kann auch '
        'gemeinsame Hirnaktivitaet entfernen. Die Folgen illustrieren C1-Unterschiede auf dem Schaedel, '
        'keine direkt gemessene Schlaftiefe anatomischer Hirnregionen. Noch keine Aufnahme ins Manuskript.', '']
    (OUT / 'Bericht.md').write_text('\n'.join(lines), encoding='utf-8')
    bundle_pdfs()


if __name__ == '__main__':
    main()
