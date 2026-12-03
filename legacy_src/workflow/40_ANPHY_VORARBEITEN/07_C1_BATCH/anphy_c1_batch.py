"""Resumable, channelwise ANPHY preprocessing; frozen seven-person C1 model.
No cohort fitting, spatial analyses, plots or stage-dependent hypothesis tests.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '2'
import argparse
import csv
import hashlib
import io
import json
import pickle
import platform
import re
import shutil
import signal
import sys
import time
import zipfile
from pathlib import Path
import numpy as np
import scipy
import mne
import sklearn
from scipy.signal import butter, lfilter

ROOT = Path(os.path.abspath(__file__)).parent
PILOT = ROOT.parent.parent / 'ANPHY_Pilot'
CONFIG = ROOT / 'Konfiguration'
RESULT = ROOT / 'Ergebnisse'
WORK = ROOT / 'Arbeitsdaten'
STOP = ROOT / 'STOP.txt'
STOP_REQUESTED = False


class Tee:
    def __init__(self, console, log):
        self.console, self.log = console, log

    def write(self, text):
        self.console.write(text)
        self.log.write(text)
        self.log.flush()

    def flush(self):
        self.console.flush()
        self.log.flush()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    temp = path.with_name(path.name + '.partial')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(temp, path)


def save_npz(path, **values):
    temp = path.with_name(path.name + '.partial')
    with temp.open('wb') as handle:
        np.savez(handle, **values)
    os.replace(temp, path)


def interrupted():
    return STOP_REQUESTED or STOP.exists()


def ctrl_c(signum, frame):
    global STOP_REQUESTED
    if STOP_REQUESTED:
        raise KeyboardInterrupt
    STOP_REQUESTED = True
    print('\nStopp angefordert: aktuellen Kanal noch speichern. Zweites Strg+C beendet sofort.', flush=True)


def canonical(label):
    name = label.upper()
    if name.endswith('-REF'):
        name = name[:-4]
    # Nominal electrode labels in EPCTL05/06; suffix does not establish reference.
    if name in ('F4-', 'C1-'):
        name = name[:-1]
    return {'T3': 'T7', 'T4': 'T8', 'T5': 'P7', 'T6': 'P8'}.get(name, name)


def read_header(path):
    with path.open('rb') as handle:
        header = handle.read(256)
        ns = int(header[252:256])
        block = handle.read(ns * 256)
    cols, offset = [], 0
    for width in [16, 80, 8, 8, 8, 8, 8, 80, 8, 32]:
        cols.append([block[offset+i*width:offset+(i+1)*width].decode('ascii').strip() for i in range(ns)])
        offset += ns * width
    return dict(header_bytes=int(header[184:192]), records=int(header[236:244]),
                duration=float(header[244:252]), labels=cols[0], units=cols[2],
                pmin=np.array(cols[3], float), pmax=np.array(cols[4], float),
                dmin=np.array(cols[5], float), dmax=np.array(cols[6], float),
                samples=np.array(cols[8], int))


def process_epochs(epochs):
    """Original artifact criteria, nightwise normalization and sqrt(abs(FFT))."""
    b, a = butter(6, [45/128, 55/128], btype='band')
    amp = np.max(np.abs(epochs), axis=1) > 1e-3
    noise = np.sqrt(np.mean(lfilter(b, a, epochs, axis=1)**2, axis=1)) > 1e-5
    flags = amp.astype(int)*2 + noise.astype(int)*4
    valid = flags == 0
    mean = std = float('nan')
    if valid.any():
        good = epochs[valid]
        mean, std = float(good.mean()), float(good.std())
        if std > 0:
            epochs = (epochs-mean)/std
        else:
            flags[:] = 8
    feature = np.sqrt(np.abs(np.fft.rfft(epochs, axis=1)[:, :1000]))
    return feature, flags, mean, std


def transform(feature, flags, filt, model):
    values = model.transform(feature*filt)[:, 1]
    values[flags != 0] = np.nan
    return values


def archive_list():
    found = {}
    for path in PILOT.glob('EPCTL*.zip'):
        match = re.fullmatch(r'(EPCTL\d\d)(?:-2025)?\.zip', path.name)
        if match:
            subject = match[1]
            if subject in found:
                raise RuntimeError('Doppeltes Archiv: ' + subject)
            found[subject] = path
    return sorted(found.items())


def verify_archive(archive, manifest):
    record = manifest.get(archive.name)
    if not record:
        raise RuntimeError('Archiv fehlt im Download-Pruefmanifest: '+archive.name)
    stat = archive.stat()
    if stat.st_size != record['bytes']:
        raise RuntimeError('Archivgroesse stimmt nicht: '+archive.name)
    if stat.st_mtime_ns != record['mtime_ns']:
        print('Archiv geaendert: SHA256 wird erneut geprueft.', flush=True)
        if sha(archive) != record['sha256']:
            raise RuntimeError('Archiv-Pruefsumme stimmt nicht: '+archive.name)
    return record


def extract_edf(subject, archive, member):
    folder = WORK / subject
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / 'recording.edf'
    marker = folder / 'extraction.json'
    expected = dict(archive_sha256=archive['sha256'], member=member.filename,
                    crc32=member.CRC, bytes=member.file_size)
    if dest.exists() and marker.exists() and json.loads(marker.read_text()) == expected and dest.stat().st_size == member.file_size:
        return dest
    if shutil.disk_usage(ROOT).free < member.file_size + 3*1024**3:
        raise RuntimeError('Zu wenig freier Speicher zum Entpacken (EDF + 3 GB benoetigt).')
    partial = dest.with_suffix('.edf.partial')
    done, last = 0, -1
    with zipfile.ZipFile(PILOT / archive['filename']) as z, z.open(member) as source, partial.open('wb') as target:
        while True:
            if interrupted():
                print('Entpacken unterbrochen; unvollstaendige EDF wird beim Neustart ueberschrieben.', flush=True)
                return None
            block = source.read(8*1024**2)
            if not block:
                break
            target.write(block)
            done += len(block)
            percent = int(100*done/member.file_size)
            if percent >= last+5:
                print(subject, 'entpacken:', str(percent)+'%', flush=True)
                last = percent
        # Reading to EOF validates ZIP CRC, including corrupt compressed data.
    if done != member.file_size:
        raise RuntimeError('Unvollstaendige EDF')
    os.replace(partial, dest)
    save_json(marker, expected)
    return dest


def cleanup_edf(subject):
    # Only our own two named files, never original archives or extracted pilot data.
    for filename in ('recording.edf', 'extraction.json'):
        path = WORK / subject / filename
        if path.exists():
            path.unlink()


def read_stages(z, member, ne):
    stages = np.full(ne, '?', dtype='<U2')
    text = z.read(member).decode('utf-8-sig')
    for row in csv.reader(io.StringIO(text, newline=None), delimiter='\t'):
        if len(row) < 3:
            continue
        label, start, duration = row[0], float(row[1]), float(row[2])
        for epoch in range(max(0, int(np.ceil(start/30))), min(ne, int(np.floor((start+duration)/30)))):
            stages[epoch] = label
    return stages


def process_subject(subject, path, manifest, recipe, channels, filt, model):
    archive = dict(verify_archive(path, manifest), filename=path.name)
    folder = RESULT / subject
    folder.mkdir(parents=True, exist_ok=True)
    signature = dict(recipe=recipe, archive_sha256=archive['sha256'])
    state_path = folder / 'checkpoint.json'
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state['signature'] != signature:
            raise RuntimeError('Code/Modell/Eingabe geaendert: '+subject+'. Vorhandene Ergebnisse nicht ueberschreiben.')
    else:
        state = dict(signature=signature, completed={})
    # Verify finished checkpoints, so damaged files are never silently reused.
    for name, digest in list(state['completed'].items()):
        checkpoint = folder / (name+'.npz')
        if not checkpoint.exists() or sha(checkpoint) != digest:
            print('Beschaedigter/fehlender Kanal wird neu berechnet:', subject, name, flush=True)
            del state['completed'][name]
    with zipfile.ZipFile(path) as z:
        edfs = [i for i in z.infolist() if i.filename.lower().endswith('.edf')]
        texts = [i for i in z.infolist() if i.filename.lower().endswith('.txt')]
        if len(edfs) != 1 or len(texts) != 1:
            raise RuntimeError('EDF/Schlaflabel-Zuordnung nicht eindeutig: '+subject)
        edf_member, stage_member = edfs[0], texts[0]
        # Completed seven-person spectra can be reused with exact replay check.
        source = PILOT / 'results_quarter'
        source_meta = source / (subject+'_metadata.json')
        reuse = source_meta.exists() and (source/(subject+'_spectra.npy')).exists()
        data = official = spectra = None
        if reuse:
            meta = json.loads(source_meta.read_text())
            if meta['channels'] != channels:
                raise RuntimeError('Kanalreihenfolge unterscheidet sich im Pilot-Cache')
            ne = meta['epochs']
            spectra = np.load(source/(subject+'_spectra.npy'), mmap_mode='r')
            if spectra.shape != (ne*63, 1003):
                raise RuntimeError('Pilot-Spektren haben falsche Dimension')
            stages = np.load(source/(subject+'_stages.npy'))
            previous = np.load(source/(subject+'_pooled_C1.npy'))
            meta = dict(meta, origin='Existing development spectra, exact C1 replay checked')
        else:
            complete_meta = folder / 'metadata.json'
            if len(state['completed']) == len(channels) and complete_meta.exists():
                meta = json.loads(complete_meta.read_text())
                ne = meta['epochs']
                stages = read_stages(z, stage_member, ne)
            else:
                edf = extract_edf(subject, archive, edf_member)
                if edf is None:
                    return False
                header = read_header(edf)
                total = int(header['samples'].sum())
                if edf.stat().st_size != header['header_bytes']+header['records']*total*2:
                    raise RuntimeError('EDF-Laenge passt nicht zum Header')
                data = np.memmap(edf, dtype='<i2', mode='r', offset=header['header_bytes'], shape=(header['records'], total))
                offsets = np.r_[0, np.cumsum(header['samples'])]
                ai = header['labels'].index('EDF Annotations')
                annotations = np.array(data[:, offsets[ai]:offsets[ai+1]], dtype='<i2').view('u1').reshape(header['records'], -1)
                onsets = np.array([float(bytes(row).split(b'\x14')[0].split(b'\x15')[0]) for row in annotations])
                if abs(onsets[0]) > 1e-5 or np.any(np.abs(np.diff(onsets)-header['duration']) > 1e-5):
                    raise RuntimeError('Diskontinuierliche EDF: explizite Segmentbehandlung notwendig')
                mapping = {}
                for i, label in enumerate(header['labels']):
                    name = canonical(label)
                    if name in mapping and name in [c.upper() for c in channels]:
                        raise RuntimeError('Mehrdeutige Elektrode: '+name)
                    mapping[name] = i
                missing = [c for c in channels if c.upper() not in mapping]
                if missing:
                    raise RuntimeError('Erwartete Elektroden fehlen bei '+subject+': '+', '.join(missing))
                ne = int(header['records']*header['duration']//30)
                stages = read_stages(z, stage_member, ne)
                official = mne.io.read_raw_edf(str(edf), preload=False, verbose='ERROR')
                meta = dict(subject=subject, channels=channels, epochs=ne, gaps=0,
                            hours=header['records']*header['duration']/3600,
                            raw_channel_labels={c:header['labels'][mapping[c.upper()]] for c in channels},
                            origin='Original pilot preprocessing, frozen development C1 model')
        save_json(folder/'metadata.json', meta)
        for ci, name in enumerate(channels):
            if interrupted():
                return False
            if name in state['completed']:
                continue
            started = time.time()
            print(subject, 'Kanal', ci+1, '/ 63:', name, '(', round(100*len(state['completed'])/63), '% fertig)', flush=True)
            if reuse:
                feature = np.array(spectra[ci::63, 3:])
                flags = np.array(spectra[ci::63, 1], dtype=int)
                mean = std = float('nan')  # Original cache does not record these.
                import_error = 0.0
            else:
                idx = mapping[name.upper()]
                if header['samples'][idx]/header['duration'] != 1000 or header['units'][idx] != 'uV':
                    raise RuntimeError('Unerwartete EEG-Abtastrate/Einheit: '+name)
                sig = np.array(data[:, offsets[idx]:offsets[idx+1]], dtype=np.float64).reshape(-1)
                gain = (header['pmax'][idx]-header['pmin'][idx])/(header['dmax'][idx]-header['dmin'][idx])
                sig -= header['dmin'][idx]
                sig *= gain
                sig += header['pmin'][idx]
                sig *= 1e-6
                import_error = max(float(np.max(np.abs(official.get_data(picks=[idx], start=s, stop=s+10000)[0]-sig[s:s+10000]))) for s in (0, len(sig)//2, len(sig)-10000))
                if import_error >= 1e-12:
                    raise RuntimeError('EDF-Import stimmt nicht mit MNE ueberein: '+name)
                raw = mne.io.RawArray(sig[None, :], mne.create_info([name], 1000, 'eeg'), verbose='ERROR')
                del sig
                raw.resample(256, verbose='ERROR')
                raw.filter(.1, 60, verbose='ERROR')
                epochs = raw.get_data()[0, :ne*7680].reshape(ne, 7680)
                feature, flags, mean, std = process_epochs(epochs)
                del raw, epochs
            values = transform(feature, flags, filt, model)
            if reuse and not np.allclose(values, previous[:, ci], rtol=0, atol=1e-7, equal_nan=True):
                raise RuntimeError('Original-C1-Wiedergewinnung fehlgeschlagen: '+subject+' '+name)
            checkpoint = folder/(name+'.npz')
            save_npz(checkpoint, spectra=feature, flags=flags, C1=values,
                     mean_volts=mean, std_volts=std, import_error=import_error)
            state['completed'][name] = sha(checkpoint)
            save_json(state_path, state)
            print('  gespeichert:', len(state['completed']), '/ 63;', round(time.time()-started, 1), 'Sekunden', flush=True)
            del feature, flags, values
        if interrupted():
            return False
        # Consolidation is small; full spectra remain in restartable channel files.
        vals = np.empty((ne, 63))
        flags = np.empty((ne, 63), dtype=np.int16)
        for ci, name in enumerate(channels):
            with np.load(folder/(name+'.npz')) as channel:
                vals[:, ci], flags[:, ci] = channel['C1'], channel['flags']
        save_npz(folder/'C1_frozen.npz', C1=vals, quality_flags=flags,
                 epoch_start_seconds=np.arange(ne)*30, channels=np.array(channels), stages=stages,
                 development_person=np.array(reuse))
        save_json(folder/'complete.json', dict(signature=signature, channels=63, epochs=ne,
                   result_sha256=sha(folder/'C1_frozen.npz'), completed_at=time.strftime('%Y-%m-%d %H:%M:%S')))
        if official is not None:
            official.close()
        if data is not None:
            data._mmap.close()
        if spectra is not None:
            spectra._mmap.close()
    cleanup_edf(subject)
    print(subject, 'vollstaendig gespeichert.', flush=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Nur Voraussetzungen pruefen; keine neuen EEG-Daten verarbeiten')
    parser.add_argument('--subjects', nargs='+', help='Optional einzelne Personen, z.B. EPCTL11')
    args = parser.parse_args()
    for folder in (RESULT, WORK):
        folder.mkdir(parents=True, exist_ok=True)
    import msvcrt
    with (ROOT/'batch.lock').open('a+b') as lock:
        lock.seek(0)
        if not lock.read(1):
            lock.write(b'0'); lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise RuntimeError('Ein anderer Batch-Lauf ist bereits aktiv.')
        signal.signal(signal.SIGINT, ctrl_c)
        manifest = json.loads((PILOT/'anphy_verified_downloads.json').read_text())
        channels = json.loads((CONFIG/'channels.json').read_text())
        filt = np.load(CONFIG/'filter.npy')
        with (CONFIG/'PCA_model.pkl').open('rb') as handle:
            model = pickle.load(handle)
        recipe = dict(code_sha256=sha(Path(__file__)),
                      config={p.name:sha(p) for p in sorted(CONFIG.iterdir()) if p.is_file()},
                      versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, mne=mne.__version__, sklearn=sklearn.__version__))
        archives = archive_list()
        if args.subjects:
            available = {s for s, _ in archives}
            if not set(args.subjects) <= available:
                raise RuntimeError('Unbekannte/fehlende Person in --subjects')
            archives = [(s,p) for s,p in archives if s in args.subjects]
        print('ANPHY C1-Batch:', len(archives), 'Archive; 63 Kanaele pro Nacht.', flush=True)
        print('Ausgabe:', RESULT, '\nFreier Speicher:', round(shutil.disk_usage(ROOT).free/1024**3), 'GiB', flush=True)
        if args.check:
            for subject, path in archives:
                verify_archive(path, manifest)
                with zipfile.ZipFile(path) as z:
                    if sum(i.filename.lower().endswith('.edf') for i in z.infolist()) != 1 or sum(i.filename.lower().endswith('.txt') for i in z.infolist()) != 1:
                        raise RuntimeError('Unerwarteter Archivinhalt: '+subject)
            print('Voraussetzungen geprueft. Keine neuen EEG-Daten verarbeitet.', flush=True)
            return 0
        if interrupted():
            print('STOP.txt vorhanden. Zum Start bitte STOP.txt entfernen.', flush=True)
            return 0
        save_json(ROOT/'run_configuration.json', recipe)
        for number, (subject, path) in enumerate(archives, 1):
            print('\nNacht', number, '/', len(archives), subject, flush=True)
            if interrupted() or not process_subject(subject, path, manifest, recipe, channels, filt, model):
                print('Kontrolliert gestoppt. Beim Neustart bleiben fertige Kanaele erhalten.', flush=True)
                return 0
        print('\nAlle ausgewaehlten Naechte fertig. Keine Hypothesentests oder neuen Ergebnisplots erstellt.', flush=True)
        return 0


if __name__ == '__main__':
    log = (ROOT/'batch.log').open('a', encoding='utf-8', buffering=1)
    sys.stdout = Tee(sys.stdout, log)
    sys.stderr = Tee(sys.stderr, log)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print('\nSofort gestoppt. Der unvollstaendige Kanal wird beim Neustart neu berechnet.', flush=True)
        sys.exit(130)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        print('\nFEHLER:', exc, '\nFertige Kanaele bleiben erhalten.', flush=True)
        sys.exit(1)
