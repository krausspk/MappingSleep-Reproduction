"""Descriptive matched-epoch summaries; keeps incomplete cohorts explicit."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import run_ica as run


def describe(values):
    x = np.asarray([v for v in values if v is not None and np.isfinite(v)], float)
    if not len(x):
        return dict(n=0, median=None, ci95=None, positive=0, negative=0)
    ci = None
    if len(x) >= 5:
        rng = np.random.default_rng(20261201)
        ci = np.percentile(np.median(rng.choice(x, (10000, len(x))), axis=1), [2.5, 97.5]).tolist()
    return dict(n=len(x), median=float(np.median(x)), ci95=ci,
                positive=int(np.sum(x>0)), negative=int(np.sum(x<0)))


def subject_rows(subject, loading):
    folder = run.OUT/subject
    done = json.loads((folder/'complete.json').read_text())
    assert run.sha(folder/'clean_C1.npz') == done['sha256']
    with np.load(folder/'clean_C1.npz') as f:
        arrays = {v: f[v].copy() for v in ['original']+run.VARIANTS}
        stages = f['stages'].copy()
    common = np.isin(stages, run.STAGES)
    for arr in arrays.values():
        common &= np.isfinite(arr).all(1)
    wp = np.maximum(loading, 0); wp /= wp.sum()
    wn = np.maximum(-loading, 0); wn /= wn.sum()
    rows = []
    for variant, arr in arrays.items():
        d = arr@(wp-wn)
        row = dict(subject=subject, variant=variant, common_epochs=int(common.sum()),
                   original_complete=int((np.isfinite(arrays['original']).all(1)&np.isin(stages, run.STAGES)).sum()))
        for stage in run.STAGES:
            take = common & (stages == stage)
            row['n_'+stage] = int(take.sum())
            row['D_'+stage] = float(d[take].mean()) if take.sum() >= 30 else None
        row['W_minus_N3'] = row['D_W']-row['D_N3'] if row['D_W'] is not None and row['D_N3'] is not None else None
        rows.append(row)
    return rows


def main():
    source = json.loads((run.BASE/'08_BESTAETIGUNGSPROTOKOLL'/'Quellstand.json').read_text())
    with np.load(run.REFPATH) as f:
        loading = f['loading'].copy()
    rows = []
    complete = []
    for subject in source['development']+source['confirmation']:
        if (run.OUT/subject/'complete.json').exists():
            rows.extend(subject_rows(subject, loading))
            complete.append(subject)
    if not rows:
        return
    with (run.OUT/'Personen_Stadien.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    summary = dict(completed=complete, total_expected=28,
                   complete_cohort=len(complete)==28, groups={})
    for group, people in [('development', source['development']), ('confirmation', source['confirmation']), ('all', source['development']+source['confirmation'])]:
        summary['groups'][group] = {}
        for variant in ['original']+run.VARIANTS:
            selected = [r for r in rows if r['subject'] in people and r['variant']==variant]
            stats = {key: describe([r[key] for r in selected]) for key in ['W_minus_N3']+['D_'+s for s in run.STAGES]}
            byperson = {r['subject']: r for r in rows if r['variant']=='original'}
            stats['paired_endpoint_change'] = describe([r['W_minus_N3']-byperson[r['subject']]['W_minus_N3'] for r in selected
                    if r['W_minus_N3'] is not None and byperson[r['subject']]['W_minus_N3'] is not None])
            summary['groups'][group][variant] = stats
    summary['diagnostics'] = {s: json.loads((run.OUT/s/'diagnostics.json').read_text()) for s in complete}
    run.savej(run.OUT/'Zusammenfassung.json', summary)
    lines = ['# ICA-Artefaktkontrolle: Zwischenstand', '',
             f'Vollstaendig berechnet: {len(complete)}/28 Naechte. Keine vollstaendige Kohortenaussage, solange weniger als 28 vorliegen.', '',
             'Feste C1-Eichung und feste R1-Gewichte; identische vollstaendige Epochen in Original und allen sechs Varianten. Mindestens 30 Epochen je Stadium. Keine Artefaktfreiheits-Garantie.', '']
    for group in ['development', 'confirmation']:
        lines += ['## '+group, '', '| Variante | W-minus-N3: n | positiv | Median | 95%-Intervall |', '|---|---:|---:|---:|---|']
        for v in ['original']+run.VARIANTS:
            rec = summary['groups'][group][v]['W_minus_N3']
            lines.append(f"| {v} | {rec['n']} | {rec['positive']} | {rec['median']} | {rec['ci95']} |")
        lines.append('')
    lines += ['## Bereinigungsdiagnostik', '', 'Werte auf separaten, nicht zur Komponentenwahl verwendeten Epochen. Die drei Werte sind mediane absolute EOG-Korrelation, EEG-Leistung 20--45 Hz und mediane absolute Korrelation von EEG-/Kinn-EMG-Bandenergie. Leistungsreduktion allein ist kein Muskelnachweis.', '']
    for s in complete:
        c = json.loads((run.OUT/s/'components.json').read_text())
        lines += [f"- {s}: {c['n_components']} ICs; Augen {c['excluded']['eog']}; Muskel {c['excluded']['muscle']}; Iterationen {c['n_iter']}."]
        for v, d in summary['diagnostics'][s].items():
            lines.append(f"  - {v}: {d['eog_abs_corr_median']:.5g}; {d['eeg_20_45_power']:.5g}; {d['chin_energy_abs_corr_median']:.5g}")
    (run.OUT/'Bericht.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    # Supplemental candidates only; never overwrite existing paper figures.
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    colors = dict(original='black', eog='#3078ab', muscle='#c27322', joint='#2b9461')
    styles = dict(development='--', confirmation='-')
    for col, norm in enumerate(['fixedstd', 'restd']):
        for group in ['development', 'confirmation']:
            if not any(r['subject'] in source[group] for r in rows):
                continue
            for mode in ['original']+run.MODES:
                v = mode if mode=='original' else mode+'_'+norm
                selected = [r for r in rows if r['subject'] in source[group] and r['variant']==v]
                means = [np.mean([r['D_'+s] for r in selected if r['D_'+s] is not None]) if any(r['D_'+s] is not None for r in selected) else np.nan for s in run.STAGES]
                axes[0, col].plot(range(5), means, styles[group], marker='o', color=colors[mode], label=mode+' / '+group)
        axes[0, col].set(xticks=range(5), xticklabels=['W', 'N1', 'N2', 'N3', 'REM'],
                         ylabel='Temporal minus frontal C1', title=norm+' (matched epochs)')
        for n, s in enumerate(complete):
            values = [next(r for r in rows if r['subject']==s and r['variant']==v)['W_minus_N3']
                      for v in ['original', 'eog_'+norm, 'muscle_'+norm, 'joint_'+norm]]
            axes[1, col].plot(range(4), [np.nan if x is None else x for x in values], 'o-',
                              alpha=.55, markersize=3, color='tab:orange' if s in source['development'] else 'tab:blue')
        axes[1, col].set(xticks=range(4), xticklabels=['Original', 'EOG', 'Muscle', 'Joint'],
                         ylabel='W minus N3 regional endpoint')
        axes[1, col].axhline(0, color='gray', lw=.8)
        if not any(r['W_minus_N3'] is not None for r in rows):
            axes[1, col].text(.5, .5, 'No eligible W/N3 endpoint yet\n(requires 30 common epochs in both stages)',
                               transform=axes[1, col].transAxes, ha='center', va='center', fontsize=10)
    axes[0, 0].legend(fontsize=6)
    fig.suptitle(f'Ocular and muscular ICA sensitivity: {len(complete)}/28 nights completed')
    for ext in ['png', 'pdf']:
        fig.savefig(run.OUT/('01_ICA_Kontrast.'+ext), dpi=160)
    plt.close(fig)
    for s in complete:
        c = json.loads((run.OUT/s/'components.json').read_text())
        ec = np.max(np.abs(np.array(c['eog_correlations'])), axis=1)
        ms = np.array(c['muscle_scores'])
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.5), constrained_layout=True)
        ax[0].bar(np.arange(len(ec)), ec); ax[0].axhline(.3, color='red', ls='--')
        ax[1].bar(np.arange(len(ms)), ms); ax[1].axhline(.5**3, color='red', ls='--')
        ax[0].set(title='Ocular component criterion', ylabel='Max absolute EOG correlation', xlabel='ICA component')
        ax[1].set(title='Muscle component criterion (MNE)', ylabel='Combined score', xlabel='ICA component')
        fig.suptitle(s+' / outcome-independent component selection')
        fig.savefig(run.OUT/s/'Component_scores.png', dpi=140)
        plt.close(fig)
        # Inspect the actual maps as well as threshold scores. These images
        # are diagnostics, not a component selection based on C1 outcomes.
        import pickle
        with (run.OUT/s/'ica.pkl').open('rb') as f:
            payload = pickle.load(f)
        ica = payload['ica']
        nc = ica.n_components_
        fig, axes = plt.subplots(int(np.ceil(nc/7)), 7,
                                 figsize=(12, 1.7*int(np.ceil(nc/7))))
        maps = ica.get_components()
        for i, ax in enumerate(np.ravel(axes)):
            if i >= nc:
                ax.set_visible(False)
                continue
            run.mne.viz.plot_topomap(maps[:, i], ica.info, axes=ax, show=False,
                                    contours=0, sensors=True)
            tags = (' EOG' if i in c['excluded']['eog'] else '')+(' MUS' if i in c['excluded']['muscle'] else '')
            ax.set_title(f'IC {i}'+tags, fontsize=8,
                         color='darkred' if tags else 'black')
        fig.suptitle(s+' / all ICA maps; EOG and MUS are automatic flags')
        fig.tight_layout(rect=(0,0,1,.97))
        fig.savefig(run.OUT/s/'Component_maps.png', dpi=130)
        plt.close(fig)


if __name__ == '__main__':
    main()
