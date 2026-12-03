"""Supplementary fixed original-pair control, EOG only, no EEG correction."""
import json
import numpy as np
from clean_eog import ROOT, OUT, SOURCE, SUBJECTS, sha
from summarize import PCA, weights


def main():
    result = {'threshold_quantiles': [.5, .75],
        'marker': 'quadratic combination of separately filtered EOG1/EOG2 RMS, from 05',
        'selection': 'within-person N2 threshold, both members of unchanged original pair below threshold',
        'interpretation': 'relative lower EOG; not validated artifact freedom; no EEG correction',
        'people': {}, 'source_sha256': {str(ROOT/'quiet_pairs.py'): sha(ROOT/'quiet_pairs.py')}}
    shared = np.load(PCA/'contrast_model.npz')['basis'][:, 0]
    for subject in SUBJECTS:
        meta_path = SOURCE/(subject+'_metadata.json')
        meta = json.loads(meta_path.read_text())
        order = [meta['channels'].index(c) for c in sorted(meta['channels'])]
        x_path = SOURCE/(subject+'_pooled_C1.npy')
        x = np.load(x_path)[:, order]
        stage_path = SOURCE/(subject+'_stages.npy')
        stages = np.load(stage_path)
        feature_path = ROOT.parent/'05_EOG_EMG_KONTROLLE'/'Ergebnisse'/(subject+'_auxiliary.npz')
        marker = np.load(feature_path)['EOG_individual_RMS']
        model_path = PCA/(subject+'_held_person_contrast_model.npz')
        loading = np.load(model_path)['basis'][:, 0]
        if loading@shared < 0: loading = -loading
        contrast = x@weights(loading)
        pair_path = ROOT.parent/'04_FRUEHE_SPAETE_NACHT'/'Ergebnisse'/(subject+'_N2_matched_maps.npz')
        pairs = np.load(pair_path)['pairs']
        good = (stages == 'N2') & np.isfinite(x).all(axis=1)
        r = {'original_pairs': len(pairs), 'thresholds': {}}
        for q in result['threshold_quantiles']:
            threshold = np.quantile(marker[good], q)
            keep = (marker[pairs[:, 0]] <= threshold) & (marker[pairs[:, 1]] <= threshold)
            retained = pairs[keep]
            delta = contrast[retained[:, 1]]-contrast[retained[:, 0]]
            r['thresholds'][str(q)] = {'pairs': int(keep.sum()),
                'median_change': float(np.median(delta)) if len(delta) else None,
                'mean_change': float(delta.mean()) if len(delta) else None}
        result['people'][subject] = r
        for p in [meta_path, x_path, stage_path, feature_path, model_path, pair_path]:
            result['source_sha256'][str(p)] = sha(p)
    (OUT/'quiet_EOG_original_pairs.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # Retrieve baseline from fixed original maps rather than depend on report nesting.
    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    total = [425, 0, 0]
    for subject in SUBJECTS:
        meta = json.loads((SOURCE/(subject+'_metadata.json')).read_text())
        x = np.load(SOURCE/(subject+'_pooled_C1.npy'))[:, [meta['channels'].index(c) for c in sorted(meta['channels'])]]
        loading = np.load(PCA/(subject+'_held_person_contrast_model.npz'))['basis'][:, 0]
        if loading@shared < 0: loading = -loading
        y = x@weights(loading)
        pairs = np.load(ROOT.parent/'04_FRUEHE_SPAETE_NACHT'/'Ergebnisse'/(subject+'_N2_matched_maps.npz'))['pairs']
        values = [float(np.median(y[pairs[:, 1]]-y[pairs[:, 0]]))]
        values += [result['people'][subject]['thresholds'][str(q)]['median_change'] for q in [.5, .75]]
        ax.plot(range(3), values, marker='o', label=subject, lw=1)
        for j, q in enumerate([.5, .75], 1):
            count = result['people'][subject]['thresholds'][str(q)]['pairs']
            total[j] += count
            if count < 15:
                ax.annotate(f'n={count}', (j, values[j]), xytext=(7, 5), textcoords='offset points', fontsize=8)
    ax.axhline(0, color='#555555', lw=.8)
    ax.set_xticks(range(3))
    ax.set_xticklabels(['Original\n425 Paare', f'EOG höchstens N2-Median\n{total[1]} Paare',
                        f'EOG höchstens N2-Quartil 75%\n{total[2]} Paare'])
    ax.set_ylabel('Mediane C1-Kontraständerung spät − früh')
    ax.set_title('N2: Auswahl nach beiden EOG-Kanälen, ohne Signalbereinigung\n'
                 'Ursprüngliche Paare mit ähnlichem globalem C1 und feste R1-Gewichte')
    ax.legend(ncol=2, fontsize=9)
    ax.grid(axis='y', alpha=.15)
    fig.savefig(OUT/'02_EOG_Auswahl_ohne_Bereinigung.png', dpi=160)
    plt.close(fig)
    print(json.dumps(result['people'], indent=2))


if __name__ == '__main__':
    main()
