"""Original C1 replay and fixed-model EOG regression sensitivity, seven nights."""
import os
for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[name] = '1'
import hashlib
import json
import pickle
import sys
from pathlib import Path
import numpy as np
import mne
from scipy.signal import butter, sosfiltfilt, lfilter

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'Ergebnisse'
OUT.mkdir(parents=True, exist_ok=True)
PILOT = ROOT.parents[1] / 'ANPHY_Pilot'
SOURCE = PILOT / 'results_quarter'
sys.path.insert(0, str(PILOT))
from pilot import read_header, canonical_channel
SUBJECTS = ['EPCTL11', 'EPCTL14', 'EPCTL25', 'EPCTL29', 'EPCTL07', 'EPCTL18', 'EPCTL05']
VARIANTS = ['diff_restd', 'two_restd', 'diff_fixedstd', 'two_fixedstd']
FS = 256
SAMPLES = 30 * FS


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def process_signal(signal, name):
    raw = mne.io.RawArray(signal[None, :], mne.create_info([name], 1000, 'eeg'), verbose='ERROR')
    raw.resample(256, verbose='ERROR')
    raw.filter(.1, 60, verbose='ERROR')
    return raw.get_data()[0]


def regression(x, y):
    """Training-centered OLS; unknown EOG units disappear after scaling."""
    xm, ym = x.mean(axis=0), y.mean()
    coef = np.linalg.lstsq(x-xm, y-ym, rcond=1e-10)[0]
    return coef, xm


def score_epochs(epochs, mean, std, weight, offset):
    feature = np.sqrt(np.abs(np.fft.rfft((epochs-mean)/std, axis=1)[:, :1000]))
    return feature @ weight - offset, feature


def inspection_pairs(stages, g, valid, eye):
    n2 = valid & (stages == 'N2')
    q1, q3 = np.quantile(eye[n2], [.25, .75])
    a = np.flatnonzero(n2 & (eye <= q1))
    b = np.flatnonzero(n2 & (eye >= q3))
    caliper = .2*g[valid & np.isin(stages, ['N2', 'N3'])].std()
    candidates = [(abs(g[i]-g[j]), abs(i-j), int(i), int(j)) for i in a for j in b
                  if abs(i-j) <= 20 and abs(g[i]-g[j]) <= caliper]
    used, pairs = set(), []
    for _, _, i, j in sorted(candidates):
        if i not in used and j not in used:
            pairs.append([i, j]); used.update([i, j])
    pairs = np.array(pairs, dtype=int).reshape(-1, 2)
    if len(pairs):
        ratios = eye[pairs[:, 1]] / eye[pairs[:, 0]]
        order = np.argsort(ratios, kind='stable')
        selected = pairs[order[len(order)//2]]
    else:
        selected = np.empty(0, dtype=int)
    return pairs, selected


def prepare(subject):
    meta = json.loads((SOURCE/(subject+'_metadata.json')).read_text())
    channels, ne = meta['channels'], meta['epochs']
    stages = np.load(SOURCE/(subject+'_stages.npy'))
    original = np.load(SOURCE/(subject+'_pooled_C1.npy'))
    spectra = np.load(SOURCE/(subject+'_spectra.npy'), mmap_mode='r')
    with (SOURCE/'PCA_model.pkl').open('rb') as f:
        model = pickle.load(f)
    weight = np.load(SOURCE/'filter.npy') * model.components_[1]
    offset = float(model.mean_ @ model.components_[1])
    path = next((PILOT/subject).rglob('*.edf'))
    h = read_header(path)
    assert meta['gaps'] == 0
    offsets = np.r_[np.int64(0), np.cumsum(h['samples'], dtype=np.int64)]
    data = np.memmap(path, dtype='<i2', mode='r', offset=h['header_bytes'],
                     shape=(h['records'], int(offsets[-1])))
    mapping = {canonical_channel(n): i for i, n in enumerate(h['labels'])}
    signature = {'edf_path': str(path), 'size': path.stat().st_size,
                 'mtime_ns': path.stat().st_mtime_ns, 'script_sha256': sha(__file__),
                 'source_sha256': {str(p): sha(p) for p in [SOURCE/(subject+'_spectra.npy'),
                     SOURCE/(subject+'_pooled_C1.npy'), SOURCE/(subject+'_metadata.json'),
                     SOURCE/(subject+'_stages.npy'), SOURCE/'filter.npy', SOURCE/'PCA_model.pkl']}}
    def read(idx):
        assert h['samples'][idx]/h['duration'] == 1000
        v = np.array(data[:, offsets[idx]:offsets[idx+1]], dtype=float).ravel()
        v = (v-h['dmin'][idx])*(h['pmax'][idx]-h['pmin'][idx])/(h['dmax'][idx]-h['dmin'][idx])+h['pmin'][idx]
        if h['units'][idx] == 'uV': v *= 1e-6
        return v
    eye = np.array([process_signal(read(h['labels'].index(n)), n) for n in ['EOG1', 'EOG2']])
    lowfilter = butter(4, [.3, 5], fs=FS, btype='band', output='sos')
    eye = sosfiltfilt(lowfilter, eye, axis=1)[:, :ne*SAMPLES]
    pred = np.stack([eye[0]-eye[1], (eye[0]+eye[1])/2], axis=1)
    pred /= pred.std(axis=0)
    pe = pred.reshape(ne, SAMPLES, 2)
    eye_rms = np.sqrt((pe[:, :, 0]**2).mean(axis=1))
    complete = np.isfinite(original).all(axis=1)
    pairs, selected = inspection_pairs(stages, original.mean(axis=1), complete, eye_rms)
    np.savez_compressed(OUT/(subject+'_inspection_eog.npz'), eye=eye[:, :ne*SAMPLES].reshape(2, ne, SAMPLES)[:, selected],
                        selected_epochs=selected, all_pairs=pairs, eye_rms=eye_rms)
    training_base = np.zeros(ne, dtype=bool)
    for stage in ['W', 'N1']:
        mask = complete & (stages == stage)
        if mask.any(): training_base |= mask & (eye_rms >= np.median(eye_rms[mask]))
    print(subject, 'training W/N1:', int(training_base.sum()), 'inspection pairs:', len(pairs), flush=True)
    noise_b, noise_a = butter(6, [45/128, 55/128], btype='band')
    for ci, name in enumerate(channels):
        dest = OUT/(subject+'_'+name+'_channel.npz')
        if dest.exists():
            cached = np.load(dest)
            if str(cached['signature'].item()) == json.dumps(signature, sort_keys=True):
                continue
        idx = mapping[name.upper()]
        assert h['units'][idx] == 'uV'
        signal = process_signal(read(idx), name)
        epochs = signal[:ne*SAMPLES].reshape(ne, SAMPLES)
        valid = spectra[ci::63, 1] == 0
        mean, std = epochs[valid].mean(), epochs[valid].std()
        replay, replay_features = score_epochs(epochs, mean, std, weight, offset)
        feature_error = float(np.max(np.abs(replay_features[valid]-spectra[ci::63, 3:][valid])))
        score_error = float(np.max(np.abs(replay[valid]-original[valid, ci])))
        assert feature_error < 1e-7 and score_error < 1e-7, (subject, name, feature_error, score_error)
        low_eeg = sosfiltfilt(lowfilter, signal)[:ne*SAMPLES].reshape(ne, SAMPLES)
        train = training_base & valid
        assert train.sum() >= 15, (subject, name, 'insufficient W/N1 training')
        tx, ty = pe[train].reshape(-1, 2), low_eeg[train].ravel()
        scores = {}; good_masks = {}; stdratios = []; betas = []
        saved_clips = [epochs[selected].astype('float32')]
        removed_rms = []
        for count, prefix in [(1, 'diff'), (2, 'two')]:
            beta, center = regression(tx[:, :count], ty)
            subtraction = ((pred[:, :count]-center) @ beta).reshape(ne, SAMPLES)
            cleaned = epochs-subtraction
            clean_mean, clean_std = cleaned[valid].mean(), cleaned[valid].std()
            clean_ok = valid & (np.max(np.abs(cleaned), axis=1) <= 1e-3)
            clean_ok &= np.sqrt((lfilter(noise_b, noise_a, cleaned, axis=1)**2).mean(axis=1)) <= 1e-5
            for suffix, mm, ss in [('restd', clean_mean, clean_std), ('fixedstd', mean, std)]:
                vals, _ = score_epochs(cleaned, mm, ss, weight, offset)
                vals[~clean_ok] = np.nan
                scores[prefix+'_'+suffix] = vals
                good_masks[prefix+'_'+suffix] = clean_ok
            stdratios.append(clean_std/std)
            betas.append(np.pad(beta, (0, 2-count)))
            removed_rms.append(np.sqrt((subtraction**2).mean(axis=1)))
            saved_clips.append(cleaned[selected].astype('float32'))
        np.savez_compressed(dest, signature=json.dumps(signature, sort_keys=True),
            **scores, original_valid=valid, stdratios=stdratios, betas=betas,
            eeg_clips=np.array(saved_clips), removed_rms=np.array(removed_rms),
            feature_replay_error=feature_error, C1_replay_error=score_error,
            training_epochs=int(train.sum()))
        print(subject, ci+1, '/', 63, name, 'replay', f'{score_error:.2g}', flush=True)
    arrays = {v: np.stack([np.load(OUT/(subject+'_'+ch+'_channel.npz'))[v] for ch in channels], axis=1) for v in VARIANTS}
    np.savez_compressed(OUT/(subject+'_clean_C1.npz'), **arrays, channels=channels, stages=stages,
                        original=original, selected_epochs=selected)
    (OUT/(subject+'_signature.json')).write_text(json.dumps(signature, indent=2), encoding='utf-8')
    print('FINISHED', subject, flush=True)


if __name__ == '__main__':
    for subject in (sys.argv[1:] or SUBJECTS):
        assert subject in SUBJECTS
        prepare(subject)
