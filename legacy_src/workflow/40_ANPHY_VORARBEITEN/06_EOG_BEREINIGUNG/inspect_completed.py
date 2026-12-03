"""Compact progress/diagnostics for completed nights without changing the fit."""
import json
import numpy as np
from clean_eog import OUT, ROOT, SUBJECTS, VARIANTS
from summarize import weights, PCA, early, STAGES, overview


def main():
    rows = {}
    for subject in SUBJECTS:
        path = OUT/(subject+'_clean_C1.npz')
        if not path.exists():
            continue
        z = np.load(path)
        channels = sorted(z['channels'])
        order = [list(z['channels']).index(ch) for ch in channels]
        x = {v: z[v][:, order] for v in ['original']+VARIANTS}
        good = np.logical_and.reduce([np.isfinite(a).all(axis=1) for a in x.values()])
        loading = np.load(PCA/(subject+'_held_person_contrast_model.npz'))['basis'][:, 0]
        shared = np.load(PCA/'contrast_model.npz')['basis'][:, 0]
        if loading@shared < 0:
            loading = -loading
        w = weights(loading)
        if not (OUT/(subject+'_Sichtkontrolle.png')).exists():
            overview(subject, x, channels, good, z['selected_epochs'],
                     weights(np.load(PCA/'contrast_model.npz')['basis'][:, 0]))
        pairs = np.load(ROOT.parent/'04_FRUEHE_SPAETE_NACHT'/'Ergebnisse'/(subject+'_N2_matched_maps.npz'))['pairs']
        pairs = pairs[good[pairs[:, 0]] & good[pairs[:, 1]]]
        rows[subject] = {'complete': int(good.sum()), 'pairs': len(pairs), 'changes': {}}
        emask, lmask, _ = early.split_period(z['stages'])
        rows[subject]['rematched_changes'] = {}
        for v, a in x.items():
            y = a@w
            rows[subject]['changes'][v] = round(float(np.median(y[pairs[:, 1]]-y[pairs[:, 0]])), 5)
            g = a.mean(axis=1)
            matched = early.match_pairs(g, emask, lmask, z['stages'], good, 'N2',
                        .2*g[good & np.isin(z['stages'], ['N2', 'N3'])].std())
            rows[subject]['rematched_changes'][v] = [len(matched), round(float(np.median(
                y[matched[:, 1]]-y[matched[:, 0]])), 5)]
    (OUT/'progress_completed.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
