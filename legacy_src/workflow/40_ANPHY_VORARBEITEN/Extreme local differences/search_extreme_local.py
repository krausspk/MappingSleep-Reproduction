"""Exploratory search for sustained large C1 scalp contrasts in valid maps."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist

ROOT = Path(os.path.abspath(__file__)).parent
BASE = ROOT.parent
OUT = ROOT / 'Ergebnisse'
DEVELOPMENT = {'EPCTL05', 'EPCTL07', 'EPCTL11', 'EPCTL14', 'EPCTL18', 'EPCTL25', 'EPCTL29'}
STAGES = ['W', 'N1', 'N2', 'N3', 'R']
WIDTH = 20  # Twenty consecutive epochs = ten minutes.


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def runs(mask):
    boundaries = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(boundaries[::2], boundaries[1::2])


def candidates_for_night(subject, c1, stages, eligible, eye, chin, neighbors):
    q10, q90 = np.quantile(c1[eligible], [.1, .9], axis=1) if eligible.any() else ([], [])
    spread = np.full(len(c1), np.nan)
    spread[eligible] = q90 - q10
    rows = []
    for stage in STAGES:
        valid_stage = eligible & (stages == stage)
        if not valid_stage.any():
            continue
        eye_values, chin_values = eye[valid_stage], chin[valid_stage]
        for first, end in runs(valid_stage):
            for start in range(int(first), int(end) - WIDTH + 1):
                maps = c1[start:start + WIDTH]
                relative = maps - maps.mean(axis=1, keepdims=True)
                mean_pattern = relative.mean(axis=0)
                energy = np.mean(np.sum(relative ** 2, axis=1))
                coherence = float(np.sum(mean_pattern ** 2) / energy) if energy > 0 else 0.
                values = spread[start:start + WIDTH]
                # Robust spread protects against a single isolated bad channel;
                # temporal lower quartile rewards an effect across many epochs.
                sustained = float(np.quantile(values, .25))
                original_score = sustained * np.sqrt(coherence)
                e = float(np.median(eye[start:start + WIDTH]))
                m = float(np.median(chin[start:start + WIDTH]))
                e_percentile = float(np.mean(eye_values <= e))
                m_percentile = float(np.mean(chin_values <= m))
                neighbor_difference = maps - np.median(maps[:, neighbors], axis=2)
                persistent_neighbor_difference = float(np.max(np.median(np.abs(neighbor_difference), axis=0)))
                largest_neighbor_difference = float(np.max(np.abs(neighbor_difference)))
                rows.append(dict(subject=subject, stage=stage, first_epoch=start,
                    end_epoch_exclusive=start + WIDTH, start_seconds=start * 30,
                    end_seconds_exclusive=(start + WIDTH) * 30,
                    sustained_P90_minus_P10=sustained, minimum_P90_minus_P10=float(values.min()),
                    mean_P90_minus_P10=float(values.mean()), coherence=coherence, score=original_score,
                    median_EOG_RMS=e, EOG_within_stage_percentile=e_percentile,
                    median_EMG_RMS=m, EMG_within_stage_percentile=m_percentile,
                    quiet_auxiliary=e_percentile <= .5 and m_percentile <= .5,
                    persistent_neighbor_difference=persistent_neighbor_difference,
                    largest_neighbor_difference=largest_neighbor_difference,
                    spatial_screen_pass=persistent_neighbor_difference <= 2.5 and largest_neighbor_difference <= 6,
                    global_C1_mean=float(maps.mean()), min_C1=float(maps.min()), max_C1=float(maps.max())))
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    refpath = BASE / '09_BESTAETIGUNG_STARTBEREIT' / 'Referenz.npz'
    with np.load(refpath, allow_pickle=False) as z:
        channels, xyz = z['channels'].astype(str).tolist(), z['xyz'].copy()
    neighbors = np.argsort(cdist(xyz, xyz), axis=1)[:, 1:5]
    rows, sources = [], []
    for path in sorted((BASE / '07_C1_BATCH' / 'Ergebnisse').glob('EPCTL*/C1_frozen.npz')):
        subject = path.parent.name
        with np.load(path, allow_pickle=False) as z:
            source_channels = z['channels'].astype(str).tolist()
            order = [source_channels.index(c) for c in channels]
            c1, flags = z['C1'][:, order].copy(), z['quality_flags'][:, order].copy()
            stages, times = z['stages'].astype(str).copy(), z['epoch_start_seconds'].copy()
        np.testing.assert_array_equal(times, np.arange(len(stages)) * 30)
        np.testing.assert_array_equal(np.isfinite(c1), flags == 0)
        if subject in DEVELOPMENT:
            auxpath = BASE / '05_EOG_EMG_KONTROLLE' / 'Ergebnisse' / (subject + '_auxiliary.npz')
            clip_names = ['EOG_clipped_fraction', 'EMG_clipped_fraction']
        else:
            auxpath = BASE / '10_ARTEFAKTE_BESTAETIGUNG' / 'Ergebnisse' / subject / 'auxiliary.npz'
            clip_names = ['EOG_clip', 'EMG_clip']
        with np.load(auxpath, allow_pickle=False) as z:
            eye, chin = z['EOG_RMS'].copy(), z['EMG_RMS'].copy()
            clips = [z[key].copy() for key in clip_names]
        assert eye.shape == chin.shape == stages.shape
        complete = np.isfinite(c1).all(axis=1) & (flags == 0).all(axis=1)
        auxiliary = np.isfinite(eye) & np.isfinite(chin)
        for clipped in clips:
            auxiliary &= np.isfinite(clipped) & (clipped < .001)
        eligible = complete & auxiliary & np.isin(stages, STAGES)
        candidates = candidates_for_night(subject, c1, stages, eligible, eye, chin, neighbors)
        rows.extend(candidates)
        sources.append(dict(subject=subject, C1_path=str(path), C1_sha256=sha(path),
            auxiliary_path=str(auxpath), auxiliary_sha256=sha(auxpath),
            eligible_epochs=int(eligible.sum()), windows=len(candidates)))
        print('{}: {} eligible ten-minute windows'.format(subject, len(candidates)), flush=True)
    rows.sort(key=lambda r: (-r['score'], r['subject'], r['first_epoch']))
    with (OUT / 'Alle_Kandidaten.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    selected = []
    screened = [r for r in rows if r['spatial_screen_pass']]
    for stage in STAGES:
        best = next((r for r in screened if r['stage'] == stage), None)
        if best:
            selected.append(dict(best, selection='largest sustained coherent spatial contrast within stage'))
    quiet = next((r for r in screened if r['quiet_auxiliary']), None) if not any(r['quiet_auxiliary'] for r in selected) else None
    if quiet and not any(r['subject'] == quiet['subject'] and r['first_epoch'] == quiet['first_epoch'] for r in selected):
        selected.append(dict(quiet, selection='largest score among windows with both activity medians at or below within-person/stage median'))
    result = dict(width_epochs=WIDTH, duration_minutes=WIDTH / 2, channels=channels,
        eligible='All63 channels finite and original quality flags zero in every epoch; known unchanged professional stage; valid unclipped auxiliary pairs',
        spread='Spatial P90 minus P10 per epoch', score='25th temporal percentile of spread times sqrt(coherence)',
        coherence='Squared norm of mean global-centered map divided by mean squared norm of global-centered maps',
        spatial_screen='Four nearest physical-coordinate neighbors: maximum over channels of temporal median abs(C1 - neighbor median) <=2.5 C1; no individual abs neighbor difference >6 C1. Conservative illustrative screening, not a validated bad-electrode detector.',
        no_new_model_fitting=True, manuscript_changed=False,
        selected=selected, candidate_windows=len(rows), spatially_screened_windows=len(screened), sources=sources,
        reference_sha256=sha(refpath), script_sha256=sha(Path(__file__)))
    (OUT / 'Suche.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print('Windows: {} original, {} after conservative spatial screen'.format(len(rows), len(screened)))
    for row in selected:
        print('{} {} epoch{}: spread={:.2f}, min={:.2f}, coherence={:.2f}, quiet={}'.format(
            row['subject'], row['stage'], row['first_epoch'], row['sustained_P90_minus_P10'],
            row['minimum_P90_minus_P10'], row['coherence'], row['quiet_auxiliary']))


if __name__ == '__main__':
    main()
