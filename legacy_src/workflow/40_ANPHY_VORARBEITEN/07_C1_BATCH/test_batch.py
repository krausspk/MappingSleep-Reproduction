"""Meaningful replay and atomic-output checks; uses development data only."""
import tempfile
import unittest
import pickle
import json
import contextlib
import io
from unittest.mock import patch
from pathlib import Path
import numpy as np
import anphy_c1_batch as batch


class BatchTests(unittest.TestCase):
    def test_explicit_channel_aliases(self):
        self.assertEqual(batch.canonical('C1-'), 'C1')
        self.assertEqual(batch.canonical('F4-'), 'F4')
        self.assertEqual(batch.canonical('C1'), 'C1')
        self.assertEqual(batch.canonical('T3-Ref'), 'T7')
        self.assertEqual(batch.canonical('RLEG-'), 'RLEG-')
        self.assertEqual(batch.canonical('C2-'), 'C2-')

    def test_stage_line_endings(self):
        for newline in ('\n', '\r\n', '\r'):
            for bom in ('', '\ufeff'):
                text = bom + newline.join(['W\t0\t30', 'N2\t30\t60']) + newline
                with patch.object(batch.zipfile.ZipFile, 'read', return_value=text.encode('utf-8')):
                    labels = batch.read_stages(batch.zipfile.ZipFile.__new__(batch.zipfile.ZipFile), 'labels.txt', 4)
                np.testing.assert_array_equal(labels, ['W','N2','N2','?'])

    def test_interrupt_resume_keeps_completed_channel(self):
        with tempfile.TemporaryDirectory(dir=batch.ROOT) as temp:
            result = Path(temp)
            manifest = json.loads((batch.PILOT/'anphy_verified_downloads.json').read_text())
            channels = json.loads((batch.CONFIG/'channels.json').read_text())
            filt = np.load(batch.CONFIG/'filter.npy')
            with (batch.CONFIG/'PCA_model.pkl').open('rb') as handle:
                model = pickle.load(handle)
            first = result/'EPCTL11/Fp1.npz'
            with patch.object(batch, 'RESULT', result), contextlib.redirect_stdout(io.StringIO()):
                with patch.object(batch, 'interrupted', lambda: first.exists()):
                    done = batch.process_subject('EPCTL11',batch.PILOT/'EPCTL11.zip',manifest,{'test':1},channels,filt,model)
                self.assertFalse(done)
                self.assertFalse((result/'EPCTL11/complete.json').exists())
                before = (first.stat().st_mtime_ns, batch.sha(first))
                partial = result/'EPCTL11/Fz.npz.partial'
                partial.write_bytes(b'incomplete interrupted output')
                with patch.object(batch, 'interrupted', lambda: False):
                    done = batch.process_subject('EPCTL11',batch.PILOT/'EPCTL11.zip',manifest,{'test':1},channels,filt,model)
                self.assertTrue(done)
                self.assertEqual(before,(first.stat().st_mtime_ns,batch.sha(first)))
                self.assertFalse(partial.exists())
                with np.load(result/'EPCTL11/C1_frozen.npz') as saved:
                    original = np.load(batch.PILOT/'results_quarter/EPCTL11_pooled_C1.npy')
                    np.testing.assert_allclose(saved['C1'],original,rtol=0,atol=1e-7,equal_nan=True)

    def test_atomic_output_and_corruption_detection(self):
        with tempfile.TemporaryDirectory(dir=batch.ROOT) as temp:
            path = Path(temp)/'channel.npz'
            batch.save_npz(path, C1=np.arange(3))
            first = batch.sha(path)
            self.assertFalse(path.with_name(path.name+'.partial').exists())
            batch.save_npz(path, C1=np.arange(4))
            self.assertNotEqual(first, batch.sha(path))
            np.testing.assert_array_equal(np.load(path)['C1'], np.arange(4))

    def test_original_C1_replay_and_rejection(self):
        source = batch.PILOT/'results_quarter'
        spec = np.load(source/'EPCTL11_spectra.npy', mmap_mode='r')
        original = np.load(source/'EPCTL11_pooled_C1.npy')
        filt = np.load(batch.CONFIG/'filter.npy')
        with (batch.CONFIG/'PCA_model.pkl').open('rb') as handle:
            model = pickle.load(handle)
        values = batch.transform(np.array(spec[::63,3:]), np.array(spec[::63,1], int), filt, model)
        np.testing.assert_allclose(values, original[:,0], atol=1e-7, rtol=0, equal_nan=True)
        rejected = batch.transform(np.array(spec[:2,3:]), np.array([2,4]), filt, model)
        self.assertTrue(np.isnan(rejected).all())

    def test_original_raw_channel_replay(self):
        # Independent reference: stored output from the original pilot, full Fp1 night.
        edf = next((batch.PILOT/'EPCTL11').rglob('*.edf'))
        h = batch.read_header(edf)
        offsets = np.r_[0,np.cumsum(h['samples'])]
        index = next(i for i,n in enumerate(h['labels']) if batch.canonical(n)=='FP1')
        data = np.memmap(edf,dtype='<i2',mode='r',offset=h['header_bytes'],shape=(h['records'],int(offsets[-1])))
        sig = np.array(data[:,offsets[index]:offsets[index+1]],dtype=float).reshape(-1)
        gain = (h['pmax'][index]-h['pmin'][index])/(h['dmax'][index]-h['dmin'][index])
        sig -= h['dmin'][index]; sig *= gain; sig += h['pmin'][index]; sig *= 1e-6
        raw = batch.mne.io.RawArray(sig[None,:],batch.mne.create_info(['Fp1'],1000,'eeg'),verbose='ERROR')
        del sig
        raw.resample(256,verbose='ERROR'); raw.filter(.1,60,verbose='ERROR')
        ne = int(h['records']*h['duration']//30)
        feature, flags, _, _ = batch.process_epochs(raw.get_data()[0,:ne*7680].reshape(ne,7680))
        reference = np.load(batch.PILOT/'results_quarter/EPCTL11_spectra.npy',mmap_mode='r')
        np.testing.assert_array_equal(flags,reference[::63,1])
        np.testing.assert_allclose(feature,reference[::63,3:],rtol=1e-10,atol=1e-10)
        data._mmap.close()


if __name__ == '__main__':
    unittest.main()
