"""Exploratory within-person, within-stage C1/EOG/EMG correlations.

Uses existing C1 and auxiliary caches only. Does not edit manuscript or data.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(os.path.abspath(__file__)).parent
BASE = ROOT.parent
OUT = ROOT / 'Ergebnisse'
DEVELOPMENT = {'EPCTL05', 'EPCTL07', 'EPCTL11', 'EPCTL14', 'EPCTL18', 'EPCTL25', 'EPCTL29'}
STAGES = ['W', 'N1', 'N2', 'N3', 'R']
LABELS = ['W', 'N1', 'N2', 'N3', 'REM']
PAIRS = [(c, aux) for c in ('C1_global', 'C1_frontal', 'C1_contrast') for aux in ('EOG', 'EMG')] + [('EOG', 'EMG')]
PAIR_LABELS = ['Global C1 / EOG', 'Global C1 / EMG', 'Frontal C1 / EOG',
    'Frontal C1 / EMG', 'Temporal - frontal / EOG', 'Temporal - frontal / EMG', 'EOG / EMG']
MIN_EPOCHS = 30
BOOTSTRAPS = 5000
SEED = 20261012


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def correlation(x, y, minimum=MIN_EPOCHS, method='pearson_raw'):
    x, y = np.asarray(x, float), np.asarray(y, float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    n = len(x)
    if n < minimum:
        return None, n, 'insufficient_epochs'
    if method == 'spearman':
        x, y = rankdata(x), rankdata(y)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None, n, 'constant_variable'
    x, y = x - x.mean(), y - y.mean()
    x, y = x / np.max(np.abs(x)), y / np.max(np.abs(y))
    value = float(np.dot(x, y) / np.sqrt(np.dot(x, x) * np.dot(y, y)))
    return float(np.clip(value, -1, 1)), n, 'ok'


def log_activity(values):
    """Transform auxiliary activity only; zero has a specified finite floor."""
    return np.log10(np.maximum(values, 1e-8))


def load_person(path, channels, loading):
    subject = path.parent.name
    with np.load(path, allow_pickle=False) as z:
        stored = z['channels'].astype(str).tolist()
        if len(stored) != len(set(stored)) or set(stored) != set(channels):
            raise ValueError('Unexpected channel inventory: ' + subject)
        c1 = z['C1'][:, [stored.index(c) for c in channels]].copy()
        stages = z['stages'].astype(str).copy()
        time_axis = z['epoch_start_seconds'].copy()
    if c1.shape != (len(stages), 63) or not np.all(np.diff(time_axis) == 30):
        raise ValueError('Invalid C1 shape or time grid: ' + subject)
    development = subject in DEVELOPMENT
    if development:
        auxpath = BASE / '05_EOG_EMG_KONTROLLE' / 'Ergebnisse' / (subject + '_auxiliary.npz')
        clipkeys = ('EOG_clipped_fraction', 'EMG_clipped_fraction')
    else:
        auxpath = BASE / '10_ARTEFAKTE_BESTAETIGUNG' / 'Ergebnisse' / subject / 'auxiliary.npz'
        clipkeys = ('EOG_clip', 'EMG_clip')
    with np.load(auxpath, allow_pickle=False) as z:
        activity = {name: {'EOG': z['EOG' + suffix].copy(), 'EMG': z['EMG' + suffix].copy()}
            for name, suffix in [('difference', '_RMS'), ('individual', '_individual_RMS')]}
        eclip, mclip = z[clipkeys[0]].copy(), z[clipkeys[1]].copy()
    arrays = [eclip, mclip] + [v for metric in activity.values() for v in metric.values()]
    if any(v.shape != stages.shape for v in arrays):
        raise ValueError('Auxiliary epoch count mismatch: ' + subject)
    complete = np.isfinite(c1).all(axis=1)
    auxiliary_valid = np.isfinite(eclip) & np.isfinite(mclip) & (eclip < .001) & (mclip < .001)
    for metric in activity.values():
        for value in metric.values():
            auxiliary_valid &= np.isfinite(value) & (value >= 0)
    eligible = complete & auxiliary_valid & np.isin(stages, STAGES)
    front = np.maximum(-loading, 0)
    temp = np.maximum(loading, 0)
    front /= front.sum()
    temp /= temp.sum()
    curves = {name: np.full(len(stages), np.nan) for name in ('C1_global', 'C1_frontal', 'C1_contrast')}
    curves['C1_global'][complete] = c1[complete].mean(axis=1)
    curves['C1_frontal'][complete] = c1[complete] @ front
    curves['C1_contrast'][complete] = c1[complete] @ temp - c1[complete] @ front
    return curves, activity, stages, time_axis, eligible, path, auxpath


def summarize(rows):
    rng = np.random.default_rng(SEED)
    summaries = []
    for metric in ('difference', 'individual'):
        for method in ('pearson_raw', 'pearson_log_activity', 'spearman'):
            for cohort in ('all', 'development', 'confirmation'):
                for stage in STAGES + ['ALL']:
                    for left, right in PAIRS:
                        selected = [r for r in rows if r['metric'] == metric and r['method'] == method
                            and r['stage'] == stage and r['left'] == left and r['right'] == right
                            and (cohort == 'all' or r['cohort'] == cohort) and r['r'] is not None]
                        values = np.array([r['r'] for r in selected], float)
                        n = len(values)
                        ci = None
                        if n >= 5:
                            samples = rng.choice(values, size=(BOOTSTRAPS, n), replace=True)
                            ci = np.percentile(np.median(samples, axis=1), [2.5, 97.5]).tolist()
                        summaries.append(dict(metric=metric, method=method, cohort=cohort, stage=stage,
                            left=left, right=right, n_persons=n,
                            median_r=float(np.median(values)) if n else None,
                            CI95_low=ci[0] if ci else None, CI95_high=ci[1] if ci else None,
                            negative=int((values < 0).sum()), positive=int((values > 0).sum()),
                            total_eligible_epochs=sum(r['n_epochs'] for r in selected)))
    return summaries


def select_summary(summary, left, right, stage, method='pearson_raw', metric='difference', cohort='all'):
    return next(s for s in summary if s['left'] == left and s['right'] == right and s['stage'] == stage
        and s['method'] == method and s['metric'] == metric and s['cohort'] == cohort)


def plots(rows, summary):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
    matrix = np.full((7, 5), np.nan)
    for i, (left, right) in enumerate(PAIRS):
        for j, stage in enumerate(STAGES):
            matrix[i, j] = select_summary(summary, left, right, stage)['median_r']
    fig, ax = plt.subplots(figsize=(9, 6))
    image = ax.imshow(matrix, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
    ax.set_xticks(range(5)); ax.set_xticklabels(LABELS)
    ax.set_yticks(range(7)); ax.set_yticklabels(PAIR_LABELS)
    for i, (left, right) in enumerate(PAIRS):
        for j, stage in enumerate(STAGES):
            s = select_summary(summary, left, right, stage)
            ax.text(j, i, '{:+.2f}\nn={}'.format(matrix[i, j], s['n_persons']), ha='center', va='center',
                color='white' if abs(matrix[i, j]) > .6 else 'black')
    ax.set_title('Within-stage Pearson correlations\nMedian of individual-night correlations; raw differential RMS activity')
    fig.colorbar(image, ax=ax, label='Median Pearson r', shrink=.85)
    fig.tight_layout()
    fig.savefig(OUT / '01_Pearson_Stadien_Uebersicht.png', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(3, 2, figsize=(11, 10), sharex=True, sharey=True)
    for ax, (left, right) in zip(axes.flat, PAIRS[:6]):
        for j, stage in enumerate(STAGES):
            selected = [r for r in rows if r['metric'] == 'difference' and r['method'] == 'pearson_raw'
                and r['stage'] == stage and r['left'] == left and r['right'] == right and r['r'] is not None]
            offsets = np.linspace(-.22, .22, len(selected))
            for offset, row in zip(offsets, selected):
                ax.scatter(j + offset, row['r'], s=22,
                    c='#cb7d20' if row['cohort'] == 'development' else '#256b9c',
                    marker='^' if row['cohort'] == 'development' else 'o', alpha=.8)
            s = select_summary(summary, left, right, stage)
            if s['median_r'] is not None:
                ax.plot([j - .18, j + .18], [s['median_r']] * 2, color='black', lw=2.5)
                if s['CI95_low'] is not None:
                    ax.plot([j, j], [s['CI95_low'], s['CI95_high']], color='black', lw=1.4)
        ax.axhline(0, color='.5', lw=.8)
        ax.set(xlim=(-.5, 4.5), ylim=(-1.03, 1.03), title=left.replace('C1_', 'C1 ') + ' / ' + right, ylabel='Pearson r')
        ax.set_xticks(range(5)); ax.set_xticklabels(LABELS); ax.tick_params(labelbottom=True)
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('Correlations within each person and sleep stage\nOrange: development; blue: confirmation; black: median and descriptive 95% person-bootstrap interval', fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, .94])
    fig.savefig(OUT / '02_Pearson_Einzelpersonen.png', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(3, 2, figsize=(11, 10), sharex=True, sharey=True)
    styles = [('pearson_raw', 'difference', 'Pearson, raw, difference', '#222222', 'o', -.15),
        ('pearson_log_activity', 'difference', 'Pearson, log activity', '#b65d23', 's', -.05),
        ('spearman', 'difference', 'Spearman, difference', '#327aae', '^', .05),
        ('pearson_raw', 'individual', 'Pearson, individual RMS', '#368348', 'D', .15)]
    for ax, (left, right) in zip(axes.flat, PAIRS[:6]):
        for method, metric, label, color, marker, offset in styles:
            values = [select_summary(summary, left, right, stage, method, metric)['median_r'] for stage in STAGES]
            ax.plot(np.arange(5) + offset, values, marker=marker, lw=1, color=color, label=label)
        ax.axhline(0, color='.5', lw=.8)
        ax.set(xlim=(-.5, 4.5), ylim=(-1.03, 1.03), title=left.replace('C1_', 'C1 ') + ' / ' + right, ylabel='Median correlation')
        ax.set_xticks(range(5)); ax.set_xticklabels(LABELS); ax.tick_params(labelbottom=True)
        ax.grid(axis='y', alpha=.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False)
    fig.suptitle('Sensitivity to extreme activity values and auxiliary-signal definition', fontsize=12)
    fig.tight_layout(rect=[0, .07, 1, .96])
    fig.savefig(OUT / '03_Sensitivitaeten.png', dpi=180)
    plt.close(fig)


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def report(summary):
    lines = ['# Explorative C1/EOG/EMG-Korrelationen nach Schlafstadium', '',
        'Keine Aenderung am Manuskript; keine neue unabhaengige Bestaetigungsanalyse.', '',
        'Pearson-r pro Person und Stadium; unten Median dieser Korrelationen. '
        'Gleiche Personengewichte, mindestens 30 gemeinsam gueltige Epochen, kein Pooling von Epochen verschiedener Personen.', '',
        'Primaer: RMS des EOG- bzw. Kinn-EMG-Differenzsignals. Kontrast = temporal minus frontal, mit unveraendertem Entwicklungs-R1.', '',
        '| Paar | W | N1 | N2 | N3 | REM |', '|---|---|---|---|---|---|---|']
    for label, (left, right) in zip(PAIR_LABELS, PAIRS):
        cells = []
        for stage in STAGES:
            s = select_summary(summary, left, right, stage)
            cells.append('{:+.3f} (n={})'.format(s['median_r'], s['n_persons']) if s['median_r'] is not None else 'nicht auswertbar')
        lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
    lines += ['', '## Entwicklungs- und Bestaetigungspersonen getrennt', '',
        'Auch die folgenden Auswertungen der 21 neuen Personen sind nachtraeglich explorativ.', '',
        '| Kontrast gegen | Stadium | Entwicklung: Median r, n | Neue Personen: Median r, n |', '|---|---|---|---|']
    for right in ('EOG', 'EMG'):
        for stage, label in zip(STAGES, LABELS):
            cells = []
            for cohort in ('development', 'confirmation'):
                s = select_summary(summary, 'C1_contrast', right, stage, cohort=cohort)
                cells.append('{:+.3f}, {}'.format(s['median_r'], s['n_persons']) if s['median_r'] is not None else 'nicht auswertbar')
            lines.append('| {} | {} | {} |'.format(right, label, ' | '.join(cells)))
    lines += ['', '## Sensitivitaeten', '',
        '| Kontrast gegen | Stadium | Pearson roh | Pearson log-Aktivitaet | Spearman | Pearson Individual-RMS |',
        '|---|---|---|---|---|---|']
    for right in ('EOG', 'EMG'):
        for stage, label in zip(STAGES, LABELS):
            cells = []
            for method, metric in [('pearson_raw', 'difference'), ('pearson_log_activity', 'difference'),
                    ('spearman', 'difference'), ('pearson_raw', 'individual')]:
                s = select_summary(summary, 'C1_contrast', right, stage, method, metric)
                cells.append('{:+.3f}'.format(s['median_r']) if s['median_r'] is not None else 'n/a')
            lines.append('| {} | {} | {} |'.format(right, label, ' | '.join(cells)))
    lines += ['', '## Interpretation und Grenzen', '',
        '- Positive Werte: hoeheres C1 bzw. groesserer temporal-minus-frontal-Kontrast geht mit hoeherer Aktivitaet einher. Negative Werte: umgekehrter Zusammenhang.',
        '- Stadiumstrennung reduziert Unterschiede zwischen Stadien, entfernt aber keine Unterschiede in globalem C1, Tageszeit oder anderen Einflussgroessen innerhalb eines Stadiums.',
        '- Kein Pearson-p-Wert ueber alle Epochen: benachbarte Epochen sind zeitlich abhaengig. Die Intervalle resampeln ganze Personen und beschreiben Streuung der Personenmediane.',
        '- Roh-Pearson kann von einzelnen sehr hohen Aktivitaetswerten gepraegt sein. Log-Pearson und Spearman pruefen die Abhaengigkeit davon, beweisen aber keine Artefaktfreiheit.',
        '- Ein EOG/EMG-Zusammenhang ist kein gemessener Artefaktanteil. Gemeinsame Physiologie und EEG-Kontamination sind moegliche Erklaerungen; auch kleine Korrelationen schliessen Artefakte nicht aus.',
        '- Die ALL-Zeilen in den CSV-Dateien sind nur ein Diagnosevergleich ohne Stadiumstrennung. Sie werden nicht als stadiumsspezifische Resultate bezeichnet.',
        '- Fehlende/konstante oder zu kurze Kombinationen bleiben dokumentiert. Die berichteten n koennen deshalb je Stadium und Kohorte abweichen.',
        '- Keine Auswahl von Personen nach Korrelationsgroesse und keine Verwendung der Entwicklungsdaten zum Neueichen des Modells.', '']
    (OUT / 'Bericht.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    OUT.mkdir(exist_ok=True)
    reference = BASE / '09_BESTAETIGUNG_STARTBEREIT' / 'Referenz.npz'
    with np.load(reference, allow_pickle=False) as z:
        channels, loading = z['channels'].astype(str).tolist(), z['loading'].copy()
    paths = sorted((BASE / '07_C1_BATCH' / 'Ergebnisse').glob('EPCTL*/C1_frozen.npz'))
    if len(paths) != 28:
        raise ValueError('Expected 28 completed nights, got {}'.format(len(paths)))
    rows, sources, caches = [], [], {}
    for index, path in enumerate(paths, 1):
        subject = path.parent.name
        curves, activity, stages, times, eligible, cpath, apath = load_person(path, channels, loading)
        for name, values in curves.items():
            caches[subject + '_' + name] = values
        caches[subject + '_stages'] = stages
        caches[subject + '_time_seconds'] = times
        caches[subject + '_eligible'] = eligible
        for metric, auxiliary in activity.items():
            for name, values in auxiliary.items():
                caches[subject + '_' + metric + '_' + name] = values
            original = dict(curves, **auxiliary)
            for method in ('pearson_raw', 'pearson_log_activity', 'spearman'):
                transformed = dict(original)
                if method == 'pearson_log_activity':
                    for name in ('EOG', 'EMG'):
                        transformed[name] = log_activity(original[name])
                for stage in STAGES + ['ALL']:
                    selected = eligible & ((stages == stage) if stage != 'ALL' else True)
                    for left, right in PAIRS:
                        value, count, reason = correlation(transformed[left][selected], transformed[right][selected], method=method)
                        rows.append(dict(subject=subject, cohort='development' if subject in DEVELOPMENT else 'confirmation',
                            stage=stage, metric=metric, method=method, left=left, right=right,
                            n_epochs=count, r=value, status=reason))
        sources.append(dict(subject=subject, C1_path=str(cpath), C1_sha256=sha(cpath),
            auxiliary_path=str(apath), auxiliary_sha256=sha(apath)))
        print('{}/28 {} fertig'.format(index, subject), flush=True)
    summary = summarize(rows)
    write_csv(OUT / 'Personen_Stadien_Korrelationen.csv', rows)
    write_csv(OUT / 'Zusammenfassung.csv', summary)
    np.savez_compressed(OUT / 'Kurven_und_Masken.npz', channels=np.array(channels), fixed_R1=loading, **caches)
    provenance = dict(analysis='Exploratory Pearson correlations within person and professionally scored sleep stage',
        n_persons=28, minimum_epochs=MIN_EPOCHS, stages=STAGES,
        eligibility='63 finite original C1 values; both auxiliary pairs unclipped (<0.001), all differential and individual activities finite and nonnegative; known stage',
        auxiliary_alignment='Existing auxiliary cache indices correspond to the original first-sample-based nonoverlapping 30s epochs; lengths and C1 time grids checked. Source extraction scripts retained.',
        primary_activity='Differential EOG RMS 0.3-5Hz; differential chin EMG RMS 20-100Hz with45-55Hz stop; stored EDF physical units unspecified',
        individual_sensitivity='sqrt((RMS1^2+RMS2^2)/2)',
        aggregation='Median of per-person correlations; equal person weight; no epoch pooling across persons',
        bootstrap=dict(draws=BOOTSTRAPS, seed=SEED, unit='person', statistic='median_r', CI='descriptive percentile 95%, only n>=5'),
        no_epoch_independence_p_values=True, manuscript_changed=False,
        log_floor=1e-8, reference_sha256=sha(reference), script_sha256=sha(Path(__file__)),
        software=dict(python=sys.version, numpy=np.__version__, matplotlib=matplotlib.__version__),
        sources=sources, summaries=summary)
    (OUT / 'Ergebnisse.json').write_text(json.dumps(provenance, indent=2, allow_nan=False), encoding='utf-8')
    plots(rows, summary)
    report(summary)
    print('Fertig: ' + str(OUT), flush=True)


if __name__ == '__main__':
    main()
