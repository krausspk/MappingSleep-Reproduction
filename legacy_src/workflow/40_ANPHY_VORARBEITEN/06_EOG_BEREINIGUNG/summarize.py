"""Fixed-weight comparisons and direct waveform/map review after EOG regression."""
import os
for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[name] = '1'
import csv
import importlib.util
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from clean_eog import ROOT, OUT, SOURCE, PILOT, SUBJECTS, VARIANTS, sha
import sys
sys.path.insert(0, str(ROOT.parent/'05_EOG_EMG_KONTROLLE'))
from auxiliary_control import block_models, partial_rank

spec = importlib.util.spec_from_file_location('early_late', ROOT.parent/'04_FRUEHE_SPAETE_NACHT'/'early_late.py')
early = importlib.util.module_from_spec(spec)
spec.loader.exec_module(early)
spatial = early.spatial
PCA = ROOT.parent/'02_RAEUMLICHE_PCA'/'Ergebnisse'
STAGES = ['W', 'N1', 'N2', 'N3', 'R']
LABELS = {'original': 'Original', 'diff_restd': 'EOG-Differenz', 'two_restd': 'Beide EOG-Anteile',
          'diff_fixedstd': 'Differenz, alte Normierung', 'two_fixedstd': 'Beide, alte Normierung'}
COLORS = {'original': '#555555', 'diff_restd': '#2171b5', 'two_restd': '#c85b25',
          'diff_fixedstd': '#73a6c9', 'two_fixedstd': '#dcad87'}


def weights(v):
    wp, wn = np.maximum(v, 0), np.maximum(-v, 0)
    return wp/wp.sum()-wn/wn.sum()


def overview(subject, arrays, channels, valid, selected, row):
    if len(selected) != 2:
        return
    aux = np.load(OUT/(subject+'_inspection_eog.npz'))
    shown = ['Fp1', 'Fz', 'T7', 'O1']
    fig = plt.figure(figsize=(12, 13), constrained_layout=True)
    grid = fig.add_gridspec(8, 2, height_ratios=[1, 1, 1, 1, 1, 1.2, 1.2, 1.2])
    t = np.arange(7680)/256
    for col, epoch in enumerate(selected):
        ax = fig.add_subplot(grid[0, col])
        e = aux['eye'][:, col]
        ax.plot(t[::4], (e[0]-e[1])[::4], color='#555555', lw=.8)
        ax.set_ylabel('EOG-Differenz\nEDF-Skala')
        ax.set_title(('Niedriges' if col == 0 else 'Hohes')+f' EOG | Epoche {epoch} | N2\n'
                     f'C1_global={arrays["original"][epoch].mean():.2f}')
        for k, ch in enumerate(shown):
            ax = fig.add_subplot(grid[k+1, col])
            clip = np.load(OUT/(subject+'_'+ch+'_channel.npz'))['eeg_clips'][:, col]*1e6
            ax.plot(t[::4], clip[0, ::4], color=COLORS['original'], lw=.65, label='Original')
            ax.plot(t[::4], clip[1, ::4], color=COLORS['diff_restd'], lw=.65, label='EOG-Differenz')
            ax.plot(t[::4], clip[2, ::4], color=COLORS['two_restd'], lw=.65, label='Beide Anteile', alpha=.7)
            ax.set_ylabel(ch+' (µV)')
            ax.grid(alpha=.12)
            if k == 3: ax.set_xlabel('Sekunden innerhalb der Epoche')
            if k == 0 and col == 0: ax.legend(fontsize=7, ncol=3)
    import mne
    positions = {}
    aliases = {'T3': 'T7', 'T4': 'T8', 'T5': 'P7', 'T6': 'P8'}
    for line in (PILOT/'Co-registered average positions.pos').read_text().splitlines()[1:]:
        fields = line.split()
        if len(fields) == 5:
            positions[aliases.get(fields[1], fields[1])] = [float(v) for v in fields[2:]]
    xyz = np.array([positions[ch] for ch in channels])
    pos = spatial.scalp_coordinates(channels, xyz)
    variants = ['original', 'diff_restd', 'two_restd']
    limit = float(np.max(np.abs([arrays[v][selected] for v in variants])))
    for k, v in enumerate(variants):
        for col, epoch in enumerate(selected):
            ax = fig.add_subplot(grid[k+5, col])
            im, _ = mne.viz.plot_topomap(arrays[v][epoch], pos, axes=ax, show=False,
                vlim=(-limit, limit), cmap='RdBu_r', contours=0, sphere=(0, 0, 0, 1.02), extrapolate='local')
            ax.set_title(LABELS[v]+f' | Kontrast={arrays[v][epoch]@row:.2f}', fontsize=10)
    fig.colorbar(im, ax=fig.axes[-6:], shrink=.5, label='C1, gemeinsame Skala')
    fig.suptitle(subject+' | vergleichbare N2-Epochen, ursprüngliche Referenz\n'
        'Paar nach EOG, globalem C1 und Zeitnähe ausgewählt; Regression nur in Wach/N1 gelernt', fontsize=12)
    fig.savefig(OUT/(subject+'_Sichtkontrolle.png'), dpi=140)
    plt.close(fig)


def main():
    channels = sorted(json.loads((SOURCE/(SUBJECTS[0]+'_metadata.json')).read_text())['channels'])
    shared = np.load(PCA/'contrast_model.npz')['basis'][:, 0]
    shared_w = weights(shared)
    result = {'subjects': SUBJECTS, 'channels': channels, 'people': {}, 'source_sha256': {},
              'labels': LABELS, 'interpretation': 'regression sensitivity, not validated artifact-free EEG'}
    stagevalues = {v: [] for v in ['original']+VARIANTS}
    plotchanges = {v: [] for v in ['original']+VARIANTS}
    rematchchanges = {v: [] for v in ['original']+VARIANTS}
    plotting = {}
    for subject in SUBJECTS:
        path = OUT/(subject+'_clean_C1.npz')
        saved = np.load(path)
        order = [list(saved['channels']).index(ch) for ch in channels]
        arrays = {v: saved[v][:, order] for v in ['original']+VARIANTS}
        stages = saved['stages']
        common = np.logical_and.reduce([np.isfinite(x).all(axis=1) for x in arrays.values()])
        originalvalid = np.isfinite(arrays['original']).all(axis=1)
        loo = np.load(PCA/(subject+'_held_person_contrast_model.npz'))['basis'][:, 0]
        if loo@shared < 0: loo = -loo
        loo_w = weights(loo)
        pairpath = ROOT.parent/'04_FRUEHE_SPAETE_NACHT'/'Ergebnisse'/(subject+'_N2_matched_maps.npz')
        pairs = np.load(pairpath)['pairs']
        kept = common[pairs[:, 0]] & common[pairs[:, 1]]
        e, l = pairs[kept].T
        emask, lmask, _ = early.split_period(stages)
        row = {'original_complete': int(originalvalid.sum()), 'common_complete': int(common.sum()),
               'original_pairs': len(pairs), 'common_original_pairs': len(e), 'variants': {}}
        features = np.load(ROOT.parent/'05_EOG_EMG_KONTROLLE'/'Ergebnisse'/(subject+'_auxiliary.npz'))
        for v, x in arrays.items():
            y = x@loo_w
            g = x.mean(axis=1)
            changes = y[l]-y[e]
            matched = early.match_pairs(g, emask, lmask, stages, common, 'N2',
                         .2*g[common & np.isin(stages, ['N2', 'N3'])].std())
            rematchdelta = y[matched[:, 1]]-y[matched[:, 0]]
            means = [float((x@shared_w)[common & (stages == st)].mean()) for st in STAGES]
            n2 = common & (stages == 'N2')
            yy = arrays['original']@loo_w
            row['variants'][v] = {'stage_mean_contrast_shared': means,
                'fixed_pairs_median_change': float(np.median(changes)),
                'fixed_pairs_mean_change': float(changes.mean()),
                'rematched_pairs': len(matched),
                'rematched_median_change': float(np.median(rematchdelta)) if len(matched) else None,
                'N2_contrast_correlation_with_original': float(np.corrcoef(yy[n2], y[n2])[0, 1]),
                'N2_mean_contrast_loo': float(y[n2].mean()),
                'N2_mean_global_shift': float((g-arrays['original'].mean(axis=1))[n2].mean())}
            if v in ['original', 'diff_restd', 'two_restd']:
                # Same shared contrast and original auxiliary markers as in 05.
                shared_y = x@shared_w
                row['variants'][v]['N2_auxiliary_partial_rank'] = partial_rank(
                    g[n2], shared_y[n2], features['EOG_RMS'][n2], features['EMG_RMS'][n2])
                row['variants'][v]['auxiliary_block_models'] = block_models(g, shared_y, stages,
                    [features['EOG_RMS'], features['EMG_RMS']], common & np.isin(stages, STAGES))
            np.savez_compressed(OUT/(subject+'_'+v+'_N2_rematched.npz'), pairs=matched)
            stagevalues[v].append(means)
            plotchanges[v].append(float(np.median(changes)))
            rematchchanges[v].append(row['variants'][v]['rematched_median_change'])
        checks = [np.load(OUT/(subject+'_'+ch+'_channel.npz')) for ch in channels]
        row['max_C1_replay_error'] = max(float(c['C1_replay_error']) for c in checks)
        row['max_feature_replay_error'] = max(float(c['feature_replay_error']) for c in checks)
        row['min_training_epochs'] = min(int(c['training_epochs']) for c in checks)
        row['median_std_ratio_diff_two'] = np.median([c['stdratios'] for c in checks], axis=0).tolist()
        aux = np.load(OUT/(subject+'_inspection_eog.npz'))
        row['inspection_pairs'] = len(aux['all_pairs'])
        row['inspection_selected_epochs'] = saved['selected_epochs'].tolist()
        result['people'][subject] = row
        plotting[subject] = arrays
        overview(subject, arrays, channels, common, saved['selected_epochs'], shared_w)
        for source in [path, pairpath, PCA/(subject+'_held_person_contrast_model.npz')]:
            result['source_sha256'][str(source)] = sha(source)
        print(subject, 'fixed original/diff/two:', *[round(row['variants'][v]['fixed_pairs_median_change'], 4)
              for v in ['original', 'diff_restd', 'two_restd']], 'rematch:',
              *[row['variants'][v]['rematched_pairs'] for v in ['original', 'diff_restd', 'two_restd']], flush=True)
    result['stage_means'] = {v: np.mean(a, axis=0).tolist() for v, a in stagevalues.items()}
    result['median_fixed_pair_changes_across_persons'] = {v: float(np.median(a)) for v, a in plotchanges.items()}
    result['median_rematched_changes_across_persons'] = {v: float(np.median(a)) for v, a in rematchchanges.items()}
    result['relative_spatial_PCA_diagnostic'] = {}
    diagnostic_maps = {}
    for v in ['original', 'diff_restd', 'two_restd']:
        maps = []
        for subject in SUBJECTS:
            all_arrays = plotting[subject]
            common = np.logical_and.reduce([np.isfinite(x).all(axis=1) for x in all_arrays.values()])
            a = all_arrays[v][common]
            maps.append(a-a.mean(axis=1, keepdims=True))
        diagnostic = spatial.weighted_pca(maps)
        cosines = abs(diagnostic['basis'].T@shared)
        closest = int(np.argmax(cosines[:6]))
        matched_mode = diagnostic['basis'][:, closest].copy()
        if matched_mode@shared < 0: matched_mode *= -1
        diagnostic_maps[v] = matched_mode
        if v == 'two_restd': diagnostic_maps['two_leading'] = diagnostic['basis'][:, 0]
        result['relative_spatial_PCA_diagnostic'][v] = {
            'first_mode_absolute_cosine_with_original_R1': float(abs(diagnostic['basis'][:, 0]@shared)),
            'first_mode_variance_fraction': float(diagnostic['variance_fraction'][0]),
            'closest_mode_among_first_six_rank': closest+1,
            'closest_mode_absolute_cosine': float(cosines[closest]),
            'closest_mode_variance_fraction': float(diagnostic['variance_fraction'][closest]),
            'fixed_original_R1_direction_variance_fraction': float((diagnostic['eigenvalues']*cosines**2).sum()/diagnostic['eigenvalues'].sum()),
            'purpose': 'diagnostic only; fixed original R1 weights used for every contrast comparison'}
    import mne
    coordinates = json.loads((PCA/'metrics.json').read_text())
    assert coordinates['channels'] == channels
    pos = spatial.scalp_coordinates(channels, np.array(coordinates['coordinates_3d']))
    fig, axes = plt.subplots(2, 2, figsize=(9, 8), constrained_layout=True)
    keys = ['original', 'diff_restd', 'two_restd', 'two_leading']
    limit = max(float(abs(a).max()) for a in diagnostic_maps.values())
    titles = ['Ursprüngliches R1', 'Nach EOG-Differenz: ähnlichstes Muster',
              'Nach beiden EOG: ähnlichstes Muster', 'Nach beiden EOG: neues führendes Muster']
    for ax, key, title in zip(axes.flat, keys, titles):
        im, _ = mne.viz.plot_topomap(diagnostic_maps[key], pos, axes=ax, show=False,
            vlim=(-limit, limit), cmap='RdBu_r', contours=0, sphere=(0, 0, 0, 1.02), extrapolate='local')
        if key != 'two_leading':
            d = result['relative_spatial_PCA_diagnostic'][key]
            title += f'\nRang {d["closest_mode_among_first_six_rank"]}, Kosinus {d["closest_mode_absolute_cosine"]:.3f}'
        ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=.7, label='Normierte räumliche Ladungen')
    fig.suptitle('Stabilität der R1-Richtung nach EOG-Korrektur\n'
                 'Diagnostische neue PCA; für alle Kontraste bleiben ursprüngliche Gewichte fest', fontsize=12)
    fig.savefig(OUT/'03_R1_Richtung_nach_EOG.png', dpi=160)
    plt.close(fig)
    for p in [Path(__file__), ROOT/'clean_eog.py', ROOT/'Protokoll.md', PCA/'contrast_model.npz',
              PILOT/'Co-registered average positions.pos', PCA/'metrics.json',
              ROOT.parent/'05_EOG_EMG_KONTROLLE'/'auxiliary_control.py']:
        result['source_sha256'][str(p)] = sha(p)
    (OUT/'metrics.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    pos = np.arange(5)
    for j, v in enumerate(['original', 'diff_restd', 'two_restd']):
        axes[0].bar(pos+(j-1)*.24, result['stage_means'][v], width=.24, color=COLORS[v], label=LABELS[v])
    axes[0].set_xticks(pos); axes[0].set_xticklabels(['Wach', 'N1', 'N2', 'N3', 'REM'])
    axes[0].set_title('Stadienkontrast, gleiche Personenmittel')
    axes[0].set_ylabel('C1_temporal − C1_frontal, feste R1-Gewichte')
    axes[0].legend(fontsize=8)
    for ax, data, title in zip(axes[1:], [plotchanges, rematchchanges],
                             ['N2: ursprüngliche Paare', 'N2: neu auf globales C1 angeglichen']):
        for i, subject in enumerate(SUBJECTS):
            ax.plot(range(3), [data[v][i] for v in ['original', 'diff_restd', 'two_restd']],
                    marker='o', lw=.8, label=subject)
        ax.set_xticks(range(3)); ax.set_xticklabels(['Original', 'Differenz', 'Beide'])
        ax.set_title(title)
        ax.set_ylabel('Mediane Kontraständerung spät − früh')
    axes[2].legend(fontsize=7, ncol=2)
    for ax in axes:
        ax.axhline(0, color='#555555', lw=.7); ax.grid(axis='y', alpha=.15); ax.set_axisbelow(True)
    fig.suptitle('EOG-Sensitivität | C1-Modell und R1-Gewichte unverändert\n'
                 'Korrektur nur in Wach/N1 gelernt; nächtliche Kanalnormalisierung erneut berechnet', fontsize=12)
    fig.savefig(OUT/'01_EOG_Sensitivitaet.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main()
