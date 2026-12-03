"""Individual C1 autocorrelations during contiguous constant-stage episodes.

No averaging across people or separate stage episodes. Uses cached C1 only.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.signal import detrend
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(os.path.abspath(__file__)).parent
BASE = ROOT.parent
OUT = ROOT / 'Ergebnisse'
SUBJECTS = ['EPCTL06', 'EPCTL09', 'EPCTL11']
STAGES = ['N2', 'N3', 'R']
LABELS = {'N2': 'N2', 'N3': 'N3', 'R': 'REM'}
STEP_SECONDS = 30
MAX_LAG_SECONDS = 300
MIN_EPISODE_EPOCHS = 20
MIN_PAIRS = 12


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, np.asarray(mask, bool), False]))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def select_episode(global_c1, stages, stage):
    candidates = runs((stages == stage) & np.isfinite(global_c1))
    if not candidates:
        return None
    first, end = min(candidates, key=lambda pair: (-(pair[1] - pair[0]), pair[0]))
    return (first, end) if end - first >= MIN_EPISODE_EPOCHS else None


def lag_correlation(values, lag, minimum=MIN_PAIRS):
    """Pearson r of x(t) and x(t+lag) on the original, uncompressed grid."""
    values = np.asarray(values, float)
    left, right = (values, values) if lag == 0 else (values[:-lag], values[lag:])
    good = np.isfinite(left) & np.isfinite(right)
    left, right = left[good], right[good]
    n = len(left)
    if n < minimum:
        return None, n
    def effectively_constant(x):
        return np.ptp(x) <= 1e-12 * max(1., float(np.max(np.abs(x))))
    if effectively_constant(left) or effectively_constant(right):
        return None, n
    left, right = left - left.mean(), right - right.mean()
    value = np.dot(left, right) / np.sqrt(np.dot(left, left) * np.dot(right, right))
    return float(np.clip(value, -1, 1)), n


def profile(values, lag_epochs):
    correlations, counts = [], []
    for lag in lag_epochs:
        value, count = lag_correlation(values, int(lag))
        correlations.append(np.nan if value is None else value)
        counts.append(count)
    return np.array(correlations), np.array(counts)


def global_values(c1, minimum=32):
    finite = np.isfinite(c1)
    counts = finite.sum(axis=1)
    result = np.divide(np.where(finite, c1, 0).sum(axis=1), counts,
        out=np.full(len(c1), np.nan), where=counts >= minimum)
    return result, counts


def clock(seconds):
    seconds = int(seconds)
    return '{:02d}:{:02d}:{:02d}'.format(seconds // 3600, seconds // 60 % 60, seconds % 60)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def finite_json(value):
    return float(value) if np.isfinite(value) else None


def main():
    OUT.mkdir(exist_ok=True)
    selected, lag_rows, cache, sources = [], [], {}, []
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
    for subject in SUBJECTS:
        path = BASE / '07_C1_BATCH' / 'Ergebnisse' / subject / 'C1_frozen.npz'
        with np.load(path, allow_pickle=False) as data:
            c1 = data['C1'].copy()
            stages = data['stages'].astype(str).copy()
            starts = data['epoch_start_seconds'].copy()
            flags = data['quality_flags'].copy()
        np.testing.assert_array_equal(np.isfinite(c1), flags == 0)
        np.testing.assert_array_equal(starts, np.arange(len(starts)) * STEP_SECONDS)
        global_c1, channel_counts = global_values(c1)
        complete_c1, _ = global_values(c1, 63)
        fig, axes = plt.subplots(3, 2, figsize=(11.5, 10))
        for row_index, stage in enumerate(STAGES):
            trace_ax, correlation_ax = axes[row_index]
            episode = select_episode(global_c1, stages, stage)
            if episode is None:
                for ax in (trace_ax, correlation_ax):
                    ax.text(.5, .5, LABELS[stage] + ': no eligible contiguous episode',
                        transform=ax.transAxes, ha='center')
                    ax.set_axis_off()
                selected.append(dict(subject=subject, stage=stage, status='no_episode_at_least_10min'))
                continue
            first, end = episode
            x = global_c1[first:end]
            strict = complete_c1[first:end]
            interior_stage = stages[first:end]
            assert np.all(interior_stage == stage) and np.isfinite(x).all()
            # Linear detrending is a sensitivity, not the primary C1 result.
            detrended = detrend(x, type='linear')
            slow_trend = x - detrended
            max_lag = min(MAX_LAG_SECONDS // STEP_SECONDS, len(x) // 3, len(x) - MIN_PAIRS)
            lag_epochs = np.arange(max_lag + 1)
            raw_acf, raw_counts = profile(x, lag_epochs)
            detrended_acf, detrended_counts = profile(detrended, lag_epochs)
            strict_acf, strict_counts = profile(strict, lag_epochs)
            record = dict(subject=subject, stage=stage, status='ok',
                first_epoch=first, end_epoch_exclusive=end, n_epochs=len(x),
                start_seconds=int(starts[first]), end_seconds_exclusive=int(starts[end - 1] + 30),
                duration_minutes=len(x) / 2, min_valid_channels=int(channel_counts[first:end].min()),
                complete63_epochs=int(np.isfinite(strict).sum()),
                global_C1_mean=float(x.mean()), global_C1_SD=float(np.std(x)),
                global_C1_min=float(x.min()), global_C1_max=float(x.max()),
                detrended_C1_SD=float(np.std(detrended)),
                maximum_lag_seconds=int(max_lag * STEP_SECONDS),
                r_at_30_seconds=finite_json(raw_acf[1]),
                detrended_r_at_30_seconds=finite_json(detrended_acf[1]),
                pairs_at_maximum_lag=int(raw_counts[-1]))
            selected.append(record)
            for j, lag in enumerate(lag_epochs):
                lag_rows.append(dict(subject=subject, stage=stage, lag_seconds=int(lag * STEP_SECONDS),
                    raw_r=finite_json(raw_acf[j]), raw_pairs=int(raw_counts[j]),
                    detrended_r=finite_json(detrended_acf[j]), detrended_pairs=int(detrended_counts[j]),
                    complete63_r=finite_json(strict_acf[j]), complete63_pairs=int(strict_counts[j])))
            prefix = subject + '_' + stage + '_'
            cache.update({prefix + 'epoch_indices': np.arange(first, end),
                prefix + 'recording_time_seconds': starts[first:end], prefix + 'global_C1': x,
                prefix + 'global_C1_complete63': strict, prefix + 'detrended_global_C1': detrended,
                prefix + 'linear_trend': slow_trend, prefix + 'valid_channels': channel_counts[first:end],
                prefix + 'lag_seconds': lag_epochs * STEP_SECONDS, prefix + 'raw_correlations': raw_acf,
                prefix + 'detrended_correlations': detrended_acf, prefix + 'complete63_correlations': strict_acf,
                prefix + 'pairs': raw_counts, prefix + 'complete63_pairs': strict_counts})
            minutes = np.arange(len(x)) / 2
            trace_ax.plot(minutes, x, color='#222222', lw=1.35, label='Original global C1')
            trace_ax.plot(minutes, slow_trend, color='#999999', ls=':', lw=1.8, label='Linear trend (sensitivity)')
            incomplete = channel_counts[first:end] < 63
            if incomplete.any():
                trace_ax.scatter(minutes[incomplete], x[incomplete], s=35, color='#ba7a24',
                    edgecolors='white', linewidths=.4, zorder=5, label='Incomplete channel coverage')
            trace_ax.set(xlabel='Time within episode (min)', ylabel='Global C1',
                title='{} | {} to {} | {:.1f} min'.format(LABELS[stage],
                    clock(record['start_seconds']), clock(record['end_seconds_exclusive']), len(x) / 2))
            trace_ax.grid(alpha=.18)
            correlation_ax.plot(lag_epochs / 2, raw_acf, '-o', color='#222222', ms=4, lw=1.5, label='Original C1')
            correlation_ax.plot(lag_epochs / 2, detrended_acf, '--s', color='#2677af', ms=3, lw=1.3, label='Linear trend removed')
            if np.isfinite(strict).sum() != len(x):
                correlation_ax.plot(lag_epochs / 2, strict_acf, ':^', color='#ba7a24', ms=3, lw=1.2, label='Only complete 63-channel endpoints')
            correlation_ax.axhline(0, color='.5', lw=.8)
            correlation_ax.set(xlim=(0, 5), ylim=(-1.03, 1.03), xlabel='Lag time (min)', ylabel='Pearson autocorrelation',
                title='{} | {} epochs | {} pairs at largest lag'.format(LABELS[stage], len(x), raw_counts[-1]))
            correlation_ax.set_xticks(np.arange(0, 5.1, 1))
            correlation_ax.grid(alpha=.18)
            correlation_ax.legend(frameon=False, fontsize=8, loc='upper right')
            if row_index == 0 or incomplete.any():
                trace_ax.legend(frameon=False, fontsize=8)
        fig.suptitle('{}: C1 fluctuations during unchanged professional sleep stages\n'
            'One longest contiguous episode per stage; no averaging of episodes or people'.format(subject), fontsize=12)
        fig.text(.5, .017, '30-second sampling. Maximum lag: 5 min or one third of episode length. '
            'Negative lobes alone do not establish an oscillation.', ha='center', fontsize=8.5)
        fig.tight_layout(rect=[0, .035, 1, .935])
        fig.savefig(OUT / (subject + '_Verlauf_und_Autokorrelation.png'), dpi=180)
        plt.close(fig)
        sources.append(dict(subject=subject, path=str(path), sha256=sha(path)))
        print(subject + ': fertig', flush=True)
    # Records have common fields for these nine available episodes.
    write_csv(OUT / 'Ausgewaehlte_Abschnitte.csv', selected)
    write_csv(OUT / 'Autokorrelationen.csv', lag_rows)
    np.savez_compressed(OUT / 'Kurven_und_Autokorrelationen.npz', **cache)
    fig, axes = plt.subplots(3, 3, figsize=(12, 9), sharex=True, sharey=True)
    for i, subject in enumerate(SUBJECTS):
        for j, stage in enumerate(STAGES):
            ax = axes[i, j]
            prefix = subject + '_' + stage + '_'
            if prefix + 'lag_seconds' not in cache:
                ax.set_axis_off()
                continue
            lag_minutes = cache[prefix + 'lag_seconds'] / 60
            ax.plot(lag_minutes, cache[prefix + 'raw_correlations'], '-o', color='#222222', ms=3, lw=1.4)
            ax.plot(lag_minutes, cache[prefix + 'detrended_correlations'], '--s', color='#2677af', ms=3, lw=1.2)
            if (cache[prefix + 'valid_channels'] < 63).any():
                ax.plot(lag_minutes, cache[prefix + 'complete63_correlations'], ':^', color='#ba7a24', ms=3, lw=1.2)
            ax.axhline(0, color='.5', lw=.8)
            ax.set(xlim=(0, 5), ylim=(-1.03, 1.03), xlabel='Lag time (min)', ylabel='Autocorrelation',
                title='{} | {} | {:.1f} min'.format(subject, LABELS[stage], len(cache[prefix + 'global_C1']) / 2))
            ax.tick_params(labelbottom=True, labelleft=True)
            ax.grid(alpha=.18)
    fig.suptitle('Individual C1 autocorrelation functions within constant sleep stages\n'
        'Each panel: one contiguous episode in one night; no averaging across people', fontsize=12)
    fig.legend(handles=[Line2D([], [], color=color, ls=style, label=label) for color, style, label in
        [('#222222', '-', 'Original global C1'), ('#2677af', '--', 'Linear trend removed'),
         ('#ba7a24', ':', 'Only complete 63-channel endpoints, where needed')]],
        loc='lower center', ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=[0, .045, 1, .93])
    fig.savefig(OUT / '04_Individuelle_Korrelationsfunktionen.png', dpi=180)
    plt.close(fig)
    result = dict(selection='EPCTL06/09 are the two Figure2 representative nights; EPCTL11 illustrates Figure1/6. '
        'Within each, longest eligible contiguous N2/N3/REM segment, earliest tie break, no selection by C1 dynamics or correlation.',
        primary_variable='Original global C1, arithmetic mean of finite electrodes, at least32 valid channels',
        constant_stage='Contiguous identical professional labels; missing global values split episodes; never concatenate separate episodes',
        stages=STAGES, minimum_episode_epochs=MIN_EPISODE_EPOCHS, minimum_pairs=MIN_PAIRS,
        maximum_lag_seconds=MAX_LAG_SECONDS, lag_limit='No more than one third of segment length',
        autocorrelation_definition='Pearson r between x[0:n-k] and x[k:n], centered and normalized within each endpoint array, lag0=1 for nonconstant data',
        detrending='Sensitivity: least-squares linear trend removed independently within selected episode; no temporal smoothing',
        complete63_sensitivity='Same episode/time grid, omit endpoint pairs with incomplete maps; retain exact lag, no compression of gaps',
        no_cohort_average=True, no_independent_epoch_p_values=True, manuscript_changed=False,
        examples=selected, source_checksums=sources, script_sha256=sha(Path(__file__)))
    (OUT / 'Ergebnisse.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    lines = ['# Vorarbeit 15: individuelle C1-Autokorrelationen', '',
        'Drei einzelne Naechte, jeweils ein zusammenhaengender Abschnitt mit konstantem N2/N3/REM-Label. '
        'Keine Mittelung ueber eine Kohorte und kein Zusammenhaengen getrennter Episoden.', '',
        '| Nacht | Stadium | Aufnahmezeit | Dauer min | Epochen | r(30 s) original | r(30 s) ohne linearen Trend |',
        '|---|---|---|---:|---:|---:|---:|']
    for record in selected:
        if record['status'] == 'ok':
            lines.append('| {} | {} | {} bis {} | {:.1f} | {} | {:+.3f} | {:+.3f} |'.format(
                record['subject'], LABELS[record['stage']], clock(record['start_seconds']),
                clock(record['end_seconds_exclusive']), record['duration_minutes'], record['n_epochs'],
                record['r_at_30_seconds'], record['detrended_r_at_30_seconds']))
    lines += ['', '## Lesen der Plots', '',
        'Die kompakte 3x3-Uebersicht zeigt neun einzelne Korrelationsfunktionen; die drei Nachtplots enthalten auch die jeweiligen Zeitverlaeufe.', '',
        'Links: originales globales C1 innerhalb der Episode; punktierte Linie zeigt nur den linearen Trend. Orange Punkte markieren Epochen mit weniger als 63 gueltigen Kanaelen. '
        'Rechts: Pearson-Korrelation des Verlaufs mit seiner zeitverschobenen Version. '
        'Schwarz original, blau nach Abzug eines linearen Trends; orange, falls noetig, gleiche Episode nur mit vollstaendigen 63-Kanal-Endpunkten.', '',
        'Bei Lag 0 korreliert ein nichtkonstanter Verlauf perfekt mit sich selbst. Positive Werte bei groesseren Lags '
        'zeigen zeitliche Aehnlichkeit; negative Werte bedeuten eher gegenlaeufige Ausschlaege bei diesem Abstand. '
        'Das ist keine frontal-temporale Kreuzkorrelation und keine Korrelation mit EOG/EMG.', '',
        'Die Lag-Grenze betraegt hoechstens 5 Minuten bzw. ein Drittel der Episodendauer. '
        'Die Zahl der uebereinandergelegten Punkte nimmt mit dem Lag ab. Keine Signifikanzgrenzen fuer '
        'vermeintlich unabhaengige Epochen und kein Fit einer Oszillationsperiode oder universellen Korrelationszeit.', '',
        'N2/N3/REM wurden fuer diesen ersten Blick gewaehlt, weil laengere konstante Episoden verfuegbar sind. '
        'W/N1 wurden nicht ausgewertet; die N1-Abschnitte sind in diesen drei Naechten kurz.', '',
        'Die Beispiele sind objektiv gewaehlte lange Episoden innerhalb der bereits verwendeten Beispielnaechte, '
        'keine statistisch als typisch nachgewiesene Stichprobe aller Naechte. Langsame Drift, Artefakte '
        'und endliche Episodendauer koennen die Korrelationskurven beeinflussen. Ein negatives Minimum '
        'allein belegt keine wiederkehrende physiologische Schwingung.', '']
    (OUT / 'Bericht.md').write_text('\n'.join(lines), encoding='utf-8')
    print('Fertig: ' + str(OUT), flush=True)


if __name__ == '__main__':
    main()
