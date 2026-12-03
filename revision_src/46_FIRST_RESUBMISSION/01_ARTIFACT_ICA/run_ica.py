"""Frozen-C1 sensitivity to independently selected ocular/muscular ICs.
Original inputs are read only. All newly written files stay below this folder.
"""
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '2'
import argparse
import gc
from contextlib import nullcontext
import hashlib
import json
import pickle
import signal
import sys
import time
import warnings
import zipfile
from pathlib import Path
import numpy as np
import scipy
import mne
import sklearn
from scipy.signal import butter, sosfiltfilt, lfilter
from scipy.stats import pearsonr
from sklearn.exceptions import ConvergenceWarning

ROOT = Path(os.path.abspath(__file__)).parent
HNO = ROOT.parents[1]
BASE = HNO / '40_ANPHY_VORARBEITEN'
sys.path.insert(0, str(BASE / '07_C1_BATCH'))
import anphy_c1_batch as batch
OUT = ROOT / 'Ergebnisse'
WORK = ROOT / 'Arbeitsdaten'
INPUT = BASE / '07_C1_BATCH' / 'Ergebnisse'
REFPATH = BASE / '09_BESTAETIGUNG_STARTBEREIT' / 'Referenz.npz'
CONFIG = BASE / '07_C1_BATCH' / 'Konfiguration'
STAGES = ['W', 'N1', 'N2', 'N3', 'R']
MODES = ['eog', 'muscle', 'joint']
VARIANTS = [m+'_'+n for m in MODES for n in ['fixedstd', 'restd']]
NS = 7680
STOP = False


def sha(path):
    return batch.sha(path)


def savej(path, value):
    def convert(item):
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, np.ndarray):
            return item.tolist()
        raise TypeError(type(item).__name__)
    batch.save_json(path, json.loads(json.dumps(value, default=convert)))


def log(*args):
    print(time.strftime('%Y-%m-%d %H:%M:%S'), *args, flush=True)


def stopping():
    return STOP or (ROOT / 'STOP.txt').exists()


def control(signum, frame):
    global STOP
    if STOP:
        raise KeyboardInterrupt
    STOP = True
    log('Stopp am naechsten sicheren Kontrollpunkt angefordert.')


def split_training(stages, valid):
    train, validation = [], []
    for stage in STAGES:
        candidates = np.flatnonzero(valid & (stages == stage))
        if len(candidates):
            take = candidates[np.linspace(0, len(candidates)-1,
                                         min(12, len(candidates))).astype(int)]
            train.extend(take[::2].tolist())
            validation.extend(take[1::2].tolist())
    return np.array(sorted(train), int), np.array(sorted(validation), int)


def band_chunks(x, low, high, fs=128):
    # Input: channels x epochs x samples. Never filter across artificial joins.
    return sosfiltfilt(butter(4, [low, high], btype='band', fs=fs,
                             output='sos'), x, axis=-1)[..., fs:-fs]


def correlations(x, y):
    x = x - x.mean(axis=-1, keepdims=True)
    y = y - y.mean(axis=-1, keepdims=True)
    denom = np.linalg.norm(x, axis=-1)[:, None] * np.linalg.norm(y, axis=-1)[None, :]
    return np.divide(x @ y.T, denom, out=np.zeros((len(x), len(y))), where=denom>0)


def eye_derivations(aux):
    return np.stack([aux[0], aux[1], aux[0]-aux[1], (aux[0]+aux[1])/2])


def removal_matrix(ica, excluded):
    """Low-rank subtraction in physical units; keep all PCA residuals."""
    pw = np.asarray(ica.pre_whitener_).ravel()
    assert ica.noise_cov is None and len(pw) == len(ica.ch_names)
    a = pw[:, None] * (ica.pca_components_[:ica.n_components_].T @ ica.mixing_matrix_)
    w = (ica.unmixing_matrix_ @ ica.pca_components_[:ica.n_components_]) / pw[None, :]
    center = pw * ica.pca_mean_
    return a[:, excluded] @ w[excluded], center


def quality(epochs, original_valid):
    b, a = butter(6, [45/128, 55/128], btype='band')
    return (original_valid & (np.max(np.abs(epochs), axis=1) <= 1e-3)
            & (np.sqrt(np.mean(lfilter(b, a, epochs, axis=1)**2, axis=1)) <= 1e-5))


def c1(epochs, mean, std, weight, offset):
    if not np.isfinite(std) or std <= 0:
        return np.full(len(epochs), np.nan)
    features = np.sqrt(np.abs(np.fft.rfft((epochs-mean)/std, axis=1)[:, :1000]))
    return features @ weight - offset


def signature(subject):
    return dict(code=sha(Path(__file__)), protocol=sha(ROOT/'Protokoll.md'),
                original=sha(INPUT/subject/'C1_frozen.npz'), reference=sha(REFPATH),
                model=sha(CONFIG/'PCA_model.pkl'), spectral_filter=sha(CONFIG/'filter.npy'),
                batch=sha(Path(batch.__file__)),
                versions=dict(python=sys.version.split()[0], numpy=np.__version__,
                              scipy=scipy.__version__, mne=mne.__version__, sklearn=sklearn.__version__))


def state_for(subject):
    folder = OUT/subject
    work = WORK/subject
    folder.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    sig = signature(subject)
    path = folder/'checkpoint.json'
    if path.exists():
        state = json.loads(path.read_text(encoding='utf-8'))
        if state['signature'] != sig:
            raise RuntimeError('Code/input changed: archive old run before resuming '+subject)
    else:
        state = dict(signature=sig, prepared={}, channels={})
        savej(path, state)
    return folder, work, state


def valid_cache(path, expected):
    return expected is not None and path.exists() and sha(path) == expected


def get_edf(subject):
    # Reuse an existing development EDF; never delete or modify that original.
    existing = sorted((batch.PILOT/subject).rglob('*.edf')) if (batch.PILOT/subject).exists() else []
    if existing:
        return existing[0]
    archive = dict(batch.archive_list())[subject]
    verified = json.loads((batch.PILOT/'anphy_verified_downloads.json').read_text())
    record = dict(batch.verify_archive(archive, verified), filename=archive.name)
    batch.WORK = WORK
    batch.STOP = ROOT/'STOP.txt'
    with zipfile.ZipFile(archive) as z:
        member = next(i for i in z.infolist() if i.filename.lower().endswith('.edf'))
    return batch.extract_edf(subject, record, member)


def preprocess(subject, folder, work, state, channels, ne):
    path = get_edf(subject)
    if path is None:
        return False
    h = batch.read_header(path)
    offsets = np.r_[0, np.cumsum(h['samples'])]
    mm = np.memmap(path, dtype='<i2', mode='r', offset=h['header_bytes'],
                   shape=(h['records'], int(offsets[-1])))
    mapping = {batch.canonical(n): i for i, n in enumerate(h['labels'])}
    official = mne.io.read_raw_edf(str(path), preload=False, verbose='ERROR')
    try:
        for ci, name in enumerate(channels+['EOG1', 'EOG2', 'ChEMG1', 'ChEMG2']):
            if stopping():
                return False
            dest = work/(name+'.npy')
            if valid_cache(dest, state['prepared'].get(name)):
                continue
            idx = mapping[batch.canonical(name)]
            assert h['samples'][idx]/h['duration'] == 1000
            v = np.array(mm[:, offsets[idx]:offsets[idx+1]], dtype=float).ravel()
            v = (v-h['dmin'][idx]) * ((h['pmax'][idx]-h['pmin'][idx]) /
                (h['dmax'][idx]-h['dmin'][idx])) + h['pmin'][idx]
            assert h['units'][idx] in ('uV', '?')
            if ci < 63:
                assert h['units'][idx] == 'uV'
            if h['units'][idx] == 'uV':
                v *= 1e-6
            for start in [0, len(v)//2, len(v)-1000]:
                check = official.get_data(picks=[idx], start=start, stop=start+1000)[0]
                assert np.max(np.abs(v[start:start+1000]-check)) < 1e-10
            raw = mne.io.RawArray(v[None], mne.create_info([name], 1000, 'eeg'), verbose='ERROR')
            del v
            raw.resample(256, verbose='ERROR')
            raw.filter(.1, 60, verbose='ERROR')
            data = raw.get_data()[0, :ne*NS]
            if len(data) != ne*NS:
                raise RuntimeError('Recording shorter than original epoch axis')
            with dest.with_suffix('.partial').open('wb') as f:
                np.save(f, data)
            os.replace(dest.with_suffix('.partial'), dest)
            state['prepared'][name] = sha(dest)
            savej(folder/'checkpoint.json', state)
            del raw, data
            if ci % 5 == 0 or ci == 66:
                log(subject, 'Import/Filter', ci+1, '/67', name)
    finally:
        official.close()
        mm._mmap.close()
    return True


def load_selected(work, channels, indices):
    blocks = []
    for name in channels:
        data = np.load(work/(name+'.npy'), mmap_mode='r')
        filtered = mne.filter.filter_data(np.array(data), 256, 1, 45, verbose='ERROR')
        blocks.append(filtered.reshape(-1, NS)[indices, ::2].copy())
    return np.array(blocks)


def fit_ica(subject, folder, work, state, ref, original, stages):
    dest = folder/'ica.pkl'
    if valid_cache(dest, state.get('ica_sha')):
        with dest.open('rb') as f:
            return pickle.load(f)
    auxfile = (BASE/'05_EOG_EMG_KONTROLLE'/'Ergebnisse'/(subject+'_auxiliary.npz'))
    if not auxfile.exists():
        auxfile = BASE/'10_ARTEFAKTE_BESTAETIGUNG'/'Ergebnisse'/subject/'auxiliary.npz'
    with np.load(auxfile) as f:
        ekey = 'EOG_clip' if 'EOG_clip' in f else 'EOG_clipped_fraction'
        mkey = 'EMG_clip' if 'EMG_clip' in f else 'EMG_clipped_fraction'
        good = np.isfinite(original).all(1) & (f[ekey] < .001) & (f[mkey] < .001)
    train, validation = split_training(stages, good)
    if min(len(train), len(validation)) < 8:
        raise RuntimeError('Insufficient independent fitting/diagnostic epochs '+subject)
    all_idx = np.r_[train, validation]
    selected = load_selected(work, ref['channels'].tolist(), all_idx)
    fit = selected[:, :len(train)].reshape(63, -1)
    info = mne.create_info(ref['channels'].tolist(), 128, 'eeg')
    xyz = ref['xyz']
    # Original coordinates: anterior, left, up; centimetres.
    pos = np.column_stack([-xyz[:, 1], xyz[:, 0], xyz[:, 2]]) / 100
    info.set_montage(mne.channels.make_dig_montage(
        ch_pos=dict(zip(ref['channels'].tolist(), pos)), coord_frame='head'))
    raw = mne.io.RawArray(fit, info, verbose='ERROR')
    with raw.info._unlock():
        raw.info['highpass'] = 1.
        raw.info['lowpass'] = 45.
    ica = mne.preprocessing.ICA(n_components=.999999, method='fastica',
                              random_state=20261201, max_iter=1000,
                              fit_params=dict(tol=1e-4))
    log(subject, 'ICA fit:', len(train), 'epochs;', fit.shape[1], 'samples')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        ica.fit(raw, verbose='ERROR')
    warning_text = [str(w.message) for w in caught]
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught) and ica.n_iter_ < 1000
    if not converged:
        savej(folder/'failure.json', dict(reason='ICA did not converge', warnings=warning_text))
        raise RuntimeError('ICA did not converge '+subject)
    sources = ica.get_sources(raw).get_data().reshape(ica.n_components_, len(train), -1)
    eog = load_selected(work, ['EOG1', 'EOG2'], all_idx)
    eye = eye_derivations(eog[:, :len(train)])
    ecorr = correlations(band_chunks(sources, 1, 10).reshape(ica.n_components_, -1),
                         band_chunks(eye, 1, 10).reshape(4, -1))
    eidx = np.flatnonzero(np.max(np.abs(ecorr), axis=1) >= .30).tolist()
    # Estimate spectra within real epochs; concatenation is harmless to the
    # instantaneous ICA fit but must not create artificial PSD boundaries.
    spectral_epochs = mne.EpochsArray(selected[:, :len(train)].transpose(1, 0, 2),
                                    info, verbose='ERROR')
    midx, mscores = ica.find_bads_muscle(spectral_epochs, threshold=.5,
                                      l_freq=7, h_freq=45, verbose='ERROR')
    excluded = dict(eog=eidx, muscle=midx, joint=sorted(set(eidx+midx)))
    if len(excluded['joint']) >= ica.n_components_:
        raise RuntimeError('All ICA components flagged '+subject)
    matrices = {}
    errors = {}
    probe = fit[:, :10000].copy()
    for key, idx in excluded.items():
        r, center = removal_matrix(ica, idx)
        matrices[key] = r
        candidate = probe-r@(probe-center[:, None])
        test = mne.io.RawArray(probe.copy(), info, verbose='ERROR')
        ica.apply(test, exclude=idx, verbose='ERROR')
        errors[key] = float(np.max(np.abs(candidate-test.get_data())))
        assert errors[key] < 1e-10
    rnone, center = removal_matrix(ica, [])
    assert np.max(np.abs(rnone)) == 0
    payload = dict(ica=ica, matrices=matrices, center=center, excluded=excluded,
                   train=train, validation=validation, eog_correlations=ecorr,
                   muscle_scores=mscores, projection_errors=errors, warnings=warning_text,
                   converged=converged, selected=selected[:, len(train):],
                   eog_validation=eog[:, len(train):])
    with dest.with_suffix('.partial').open('wb') as f:
        pickle.dump(payload, f, protocol=4)
    os.replace(dest.with_suffix('.partial'), dest)
    state['ica_sha'] = sha(dest)
    savej(folder/'checkpoint.json', state)
    savej(folder/'components.json', dict(subject=subject, n_components=ica.n_components_,
          n_iter=int(ica.n_iter_), converged=converged, excluded=excluded,
          train=train.tolist(), validation=validation.tolist(),
          eog_correlations=ecorr.tolist(), muscle_scores=mscores.tolist(),
          projection_errors=errors, warnings=warning_text))
    log(subject, 'ICA fertig:', ica.n_components_, 'Komponenten, Ausschluss', excluded)
    return payload


def diagnostics(work, payload):
    x = payload['selected']
    aux = load_selected(work, ['ChEMG1', 'ChEMG2'], payload['validation'])
    eyes = band_chunks(eye_derivations(payload['eog_validation']), 1, 10).reshape(4, -1)
    def measures(data):
        low = band_chunks(data, 1, 10).reshape(63, -1)
        high = band_chunks(data, 20, 45)
        emg = band_chunks(aux, 20, 45)
        # Two-second energy blocks, separately within retained epochs.
        n = high.shape[-1]//256*256
        en = (high[..., :n].reshape(63, -1, 256)**2).mean(-1)
        em = (emg[..., :n].reshape(2, -1, 256)**2).mean(-1)
        return dict(eog_abs_corr_median=float(np.median(np.max(np.abs(correlations(low, eyes)), axis=1))),
                    eeg_20_45_power=float(np.mean(high**2)),
                    chin_energy_abs_corr_median=float(np.median(np.max(np.abs(correlations(en, em)), axis=1))))
    result = dict(original=measures(x))
    for mode in MODES:
        data = x.reshape(63, -1)
        corrected = data-payload['matrices'][mode]@(data-payload['center'][:, None])
        result[mode] = measures(corrected.reshape(x.shape))
    return result


def process(subject):
    folder, work, state = state_for(subject)
    final = folder/'complete.json'
    if final.exists():
        done = json.loads(final.read_text())
        if valid_cache(folder/'clean_C1.npz', done.get('sha256')):
            log(subject, 'bereits fertig')
            return True
        raise RuntimeError('Completed output checksum mismatch '+subject)
    with np.load(REFPATH) as f:
        ref = {k: f[k].copy() for k in f.files}
    channels = ref['channels'].tolist()
    with np.load(INPUT/subject/'C1_frozen.npz') as f:
        order = [f['channels'].tolist().index(n) for n in channels]
        original = f['C1'][:, order].copy()
        stages = f['stages'].copy()
    ne = len(stages)
    if not preprocess(subject, folder, work, state, channels, ne) or stopping():
        return False
    payload = fit_ica(subject, folder, work, state, ref, original, stages)
    if stopping():
        return False
    savej(folder/'diagnostics.json', diagnostics(work, payload))
    # Precompute removed voltage traces for each mode, memory mapped on disk.
    for mode in MODES:
        tracepath = work/(mode+'_removed.npy')
        if valid_cache(tracepath, state.get(mode+'_trace_sha')):
            continue
        r = payload['matrices'][mode]
        # A rank-factorization avoids a 63x63 multiplication across a whole night.
        u, s, vt = np.linalg.svd(r, full_matrices=False)
        rank = max(1, int(np.sum(s>1e-10)))  # zero removal uses a zero left factor
        sink = np.lib.format.open_memmap(tracepath.with_suffix('.partial'), mode='w+',
                                        dtype='float64', shape=(rank, ne*NS))
        for ci, name in enumerate(channels):
            data = np.load(work/(name+'.npy'), mmap_mode='r')
            for start in range(0, ne*NS, 256*300):
                end = min(start+256*300, ne*NS)
                if ci == 0:
                    sink[:, start:end] = 0
                sink[:, start:end] += vt[:rank, ci, None]*(data[start:end]-payload['center'][ci])
        sink.flush()
        del sink
        os.replace(tracepath.with_suffix('.partial'), tracepath)
        batch.save_npz(work/(mode+'_left.npz'), left=u[:, :rank]*s[:rank])
        state[mode+'_trace_sha'] = sha(tracepath)
        savej(folder/'checkpoint.json', state)
        log(subject, 'Projektionsspur', mode, 'Rang', rank)
        if stopping():
            return False
    with (CONFIG/'PCA_model.pkl').open('rb') as f:
        model = pickle.load(f)
    weight = np.load(CONFIG/'filter.npy')*model.components_[1]
    offset = float(model.mean_@model.components_[1])
    for ci, name in enumerate(channels):
        if stopping():
            return False
        dest = folder/(name+'.npz')
        if valid_cache(dest, state['channels'].get(name)):
            continue
        data = np.load(work/(name+'.npy'), mmap_mode='r')
        epochs = data.reshape(ne, NS)
        valid = np.isfinite(original[:, ci])
        mean, std = float(epochs[valid].mean()), float(epochs[valid].std())
        replay = c1(epochs, mean, std, weight, offset)
        error = float(np.max(np.abs(replay[valid]-original[valid, ci])))
        assert error < 1e-7, (subject, name, error)
        results = dict(replay_error=error, original_mean=mean, original_std=std)
        for mode in MODES:
            trace = np.load(work/(mode+'_removed.npy'), mmap_mode='r')
            with np.load(work/(mode+'_left.npz')) as f:
                left = f['left'][ci].copy()
            cleaned = np.array(data)
            for start in range(0, ne*NS, 256*300):
                end = min(start+256*300, ne*NS)
                cleaned[start:end] -= left @ trace[:, start:end]
            ce = cleaned.reshape(ne, NS)
            ok = quality(ce, valid)
            cm, cs = float(ce[valid].mean()), float(ce[valid].std())
            for suffix, m, s in [('fixedstd', mean, std), ('restd', cm, cs)]:
                values = c1(ce, m, s, weight, offset)
                values[~ok] = np.nan
                results[mode+'_'+suffix] = values
            results[mode+'_mean'] = cm
            results[mode+'_std'] = cs
            del ce, cleaned, trace
        batch.save_npz(dest, **results)
        state['channels'][name] = sha(dest)
        savej(folder/'checkpoint.json', state)
        if ci % 5 == 0 or ci == 62:
            log(subject, 'C1 bereinigt', ci+1, '/63', name, 'Replayfehler', error)
    arrays = {}
    for v in VARIANTS:
        values = []
        for name in channels:
            with np.load(folder/(name+'.npz')) as f:
                values.append(f[v].copy())
        arrays[v] = np.column_stack(values)
        assert not np.any(np.isfinite(arrays[v]) & ~np.isfinite(original))
    batch.save_npz(folder/'clean_C1.npz', original=original, stages=stages,
                   channels=ref['channels'], **arrays)
    savej(final, dict(subject=subject, signature=state['signature'],
                      sha256=sha(folder/'clean_C1.npz')))
    log(subject, 'VOLLSTAENDIG FERTIG')
    # Only explicitly named temporary products created in this work directory.
    del data, epochs, payload
    gc.collect()
    for name in channels+['EOG1', 'EOG2', 'ChEMG1', 'ChEMG2']:
        (work/(name+'.npy')).unlink(missing_ok=True)
    for mode in MODES:
        (work/(mode+'_removed.npy')).unlink(missing_ok=True)
        (work/(mode+'_left.npz')).unlink(missing_ok=True)
    # Extracted copies are ours; existing development EDFs live elsewhere.
    (work/'recording.edf').unlink(missing_ok=True)
    (work/'extraction.json').unlink(missing_ok=True)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--subjects', nargs='*')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    import msvcrt
    with (ROOT/'run.lock').open('a+b') as lock:
        lock.seek(0)
        if not lock.read(1):
            lock.write(b'0'); lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        signal.signal(signal.SIGINT, control)
        source = json.loads((BASE/'08_BESTAETIGUNGSPROTOKOLL'/'Quellstand.json').read_text())
        subjects = args.subjects or ['EPCTL05']+[s for s in source['development']+source['confirmation'] if s != 'EPCTL05']
        allowed = set(source['development']+source['confirmation'])
        if any(s not in allowed for s in subjects):
            raise RuntimeError('Unknown subject requested')
        # Limits are set before NumPy import; the installed threadpoolctl has
        # an incompatible OpenBLAS version query on this portable installation.
        with nullcontext():
            for subject in subjects:
                if stopping():
                    break
                log('Beginne', subject)
                try:
                    if not process(subject):
                        break
                except Exception as exc:
                    log('FEHLER', subject, repr(exc))
                    savej(OUT/subject/'failure.json', dict(reason=repr(exc)))
                    raise
                import summarize_ica
                summarize_ica.main()
        log('Lauf beendet; fertig berechnete Personen bleiben erhalten.')


if __name__ == '__main__':
    logpath = ROOT/'run.log'
    with logpath.open('a', encoding='utf-8', buffering=1) as logfile:
        sys.stdout = batch.Tee(sys.stdout, logfile)
        sys.stderr = batch.Tee(sys.stderr, logfile)
        try:
            main()
        except KeyboardInterrupt:
            log('Unterbrochen. Fertige Checkpoints bleiben erhalten.')
            sys.exit(130)
        except Exception:
            import traceback
            traceback.print_exc()
            sys.exit(1)
        finally:
            sys.stdout = sys.__stdout__
            sys.stderr = sys.__stderr__
