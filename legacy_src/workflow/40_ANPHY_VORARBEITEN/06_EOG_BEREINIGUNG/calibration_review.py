"""Check transfer to unused low-EOG wake epochs and show a wake calibration example."""
import json
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt
from clean_eog import OUT, PILOT, SOURCE, SUBJECTS, FS, SAMPLES, read_header, canonical_channel, process_signal, sha


def main():
    results = {}
    for subject in (sys.argv[1:] or SUBJECTS):
        assert subject in SUBJECTS
        signature = {'script_sha256': sha(__file__),
                     'channel_sha256': {c: sha(OUT/(subject+'_'+c+'_channel.npz')) for c in ['Fp1', 'T7']},
                     'EEG_run_signature_sha256': sha(OUT/(subject+'_signature.json'))}
        cache = OUT/(subject+'_calibration_transfer.json')
        if cache.exists():
            cached = json.loads(cache.read_text(encoding='utf-8'))
            if cached['signature'] == signature:
                results[subject] = cached['result']
                print(subject, 'calibration cache', flush=True)
                continue
        stages = np.load(SOURCE/(subject+'_stages.npy'))
        original = np.load(SOURCE/(subject+'_pooled_C1.npy'))
        ne = len(stages)
        path = next((PILOT/subject).rglob('*.edf'))
        h = read_header(path)
        offsets = np.r_[np.int64(0), np.cumsum(h['samples'], dtype=np.int64)]
        data = np.memmap(path, dtype='<i2', mode='r', offset=h['header_bytes'],
                        shape=(h['records'], int(offsets[-1])))
        mapping = {canonical_channel(n): i for i, n in enumerate(h['labels'])}
        def read(idx):
            v = np.array(data[:, offsets[idx]:offsets[idx+1]], dtype=float).ravel()
            v -= h['dmin'][idx]
            v *= (h['pmax'][idx]-h['pmin'][idx])/(h['dmax'][idx]-h['dmin'][idx])
            v += h['pmin'][idx]
            if h['units'][idx] == 'uV': v *= 1e-6
            return v
        filt = butter(4, [.3, 5], fs=FS, btype='band', output='sos')
        eye = np.array([sosfiltfilt(filt, process_signal(read(h['labels'].index(n)), n))[:ne*SAMPLES]
                        for n in ['EOG1', 'EOG2']])
        pred = np.stack([eye[0]-eye[1], (eye[0]+eye[1])/2], axis=1)
        pred /= pred.std(axis=0)
        pe = pred.reshape(ne, SAMPLES, 2)
        rms = np.sqrt((pe[:, :, 0]**2).mean(axis=1))
        wake = np.isfinite(original).all(axis=1) & (stages == 'W')
        held = wake & (rms < np.median(rms[wake]))
        candidates = np.flatnonzero(wake)
        selected = int(candidates[np.argmin(abs(rms[candidates]-np.quantile(rms[wake], .75)))])
        r = {'held_low_EOG_wake_epochs': int(held.sum()), 'displayed_wake_epoch': selected, 'channels': {}}
        fig, axes = plt.subplots(3, 1, figsize=(11, 7), constrained_layout=True)
        t = np.arange(SAMPLES)/FS
        axes[0].plot(t[::4], (eye[0]-eye[1]).reshape(ne, SAMPLES)[selected, ::4], color='#555555', lw=.8)
        axes[0].set_ylabel('EOG-Differenz\nEDF-Skala')
        for ax, ch in zip(axes[1:], ['Fp1', 'T7']):
            signal = process_signal(read(mapping[ch.upper()]), ch)[:ne*SAMPLES]
            low = sosfiltfilt(filt, signal).reshape(ne, SAMPLES)
            channel = np.load(OUT/(subject+'_'+ch+'_channel.npz'))
            betas = channel['betas']
            variants = [signal.reshape(ne, SAMPLES)]
            correlations = [float(np.corrcoef(low[held].ravel(), pe[held, :, 0].ravel())[0, 1])]
            rmsratios = []
            for beta in betas:
                correction = (pred@beta).reshape(ne, SAMPLES)
                variants.append(signal.reshape(ne, SAMPLES)-correction)
                correlations.append(float(np.corrcoef((low-correction)[held].ravel(), pe[held, :, 0].ravel())[0, 1]))
                rmsratios.append(float((low-correction)[held].std()/low[held].std()))
            for clip, color, label in zip(variants, ['#555555', '#2171b5', '#c85b25'],
                                         ['Original', 'EOG-Differenz', 'Beide Anteile']):
                v = clip[selected]-clip[selected].mean()
                ax.plot(t[::4], v[::4]*1e6, lw=.8, color=color, label=label)
            ax.set_ylabel(ch+' (µV)')
            ax.grid(alpha=.15)
            r['channels'][ch] = {'held_wake_EEG_EOG_correlation_original_diff_two': correlations,
                                 'held_wake_lowfrequency_SD_ratio_diff_two': rmsratios}
        axes[1].legend(fontsize=9, ncol=3)
        axes[-1].set_xlabel('Sekunden innerhalb der Wach-Epoche')
        fig.suptitle(subject+' | Wach-Beispiel zur Prüfung der EOG-Korrektur\n'
            'Epoche nahe dem oberen EOG-Quartil; EEG je Kurve mittelwertzentriert; kein Artefakt-Goldstandard', fontsize=11)
        fig.savefig(OUT/(subject+'_Wachkontrolle.png'), dpi=150)
        plt.close(fig)
        results[subject] = r
        cache.write_text(json.dumps({'signature': signature, 'result': r}, indent=2), encoding='utf-8')
        print(subject, r, flush=True)
        del signal, low, variants, pred, pe, eye, data
    (OUT/'calibration_transfer.json').write_text(json.dumps(results, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
