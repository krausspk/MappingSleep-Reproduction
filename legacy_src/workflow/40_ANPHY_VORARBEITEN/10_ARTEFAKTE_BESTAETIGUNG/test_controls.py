import unittest
import numpy as np
import run_controls as r
import tempfile
from pathlib import Path
from unittest.mock import patch
import contextlib,io

class ControlsTests(unittest.TestCase):
    def test_complete_summary_with_development_fixture(self):
        import summarize_controls as summary
        ref=r.analysis.reference();x,stages=r.analysis.load_person('EPCTL11',ref['channels'].tolist())
        with tempfile.TemporaryDirectory(dir=r.ROOT) as temp:
            root=Path(temp);out=root/'Ergebnisse';folder=out/'EPCTL11';folder.mkdir(parents=True)
            r.save(folder/'clean_C1.npz',original=x,stages=stages,channels=ref['channels'],**{v:x for v in r.VARIANTS})
            r.batch.save_json(folder/'complete.json',dict(sha256=r.batch.sha(folder/'clean_C1.npz')))
            n=len(stages);activity=1+np.arange(n)%30
            r.save(folder/'auxiliary.npz',EOG_RMS=activity,EMG_RMS=activity[::-1],EOG_individual_RMS=activity,
                EMG_individual_RMS=activity[::-1],EOG_clip=np.zeros(n),EMG_clip=np.zeros(n))
            for ch in ref['channels']:r.save(folder/(str(ch)+'.npz'),C1_error=0.,training_epochs=20)
            (root/'Bestaetigung').mkdir()
            with np.load(r.analysis.ROOT/'Entwicklungstest/EPCTL11.npz') as f:pairs=f['pairs'].copy()
            r.save(root/'Bestaetigung/EPCTL11.npz',pairs=pairs)
            original_read=r.analysis.read_json
            def read(path):
                if Path(path)==r.analysis.PROTOCOL/'Quellstand.json':return {'confirmation':['EPCTL11']}
                return original_read(path)
            with patch.object(summary,'OUT',out),patch.object(r.analysis,'ROOT',root),patch.object(r.analysis,'read_json',read),patch.object(r.analysis,'reference',return_value=ref),contextlib.redirect_stdout(io.StringIO()):
                summary.main()
            result=original_read(out/'Sensitivitaeten.json')
            self.assertEqual(result['variants']['original'],result['variants']['two_restd'])
            self.assertEqual(len(result['PCA']['original']['cosines']),6)
            self.assertTrue((out/'complete.json').exists())

    def test_known_ocular_component_recovered(self):
        rng=np.random.default_rng(10);x=rng.normal(size=(50000,2));brain=rng.normal(size=50000)
        y=brain+x@np.array([2.,-.7])
        beta,center=r.regression(x,y)
        np.testing.assert_allclose(beta,[2.,-.7],atol=.02)
        cleaned=y-(x-center)@beta
        self.assertGreater(np.corrcoef(cleaned,brain)[0,1],.999)

    def test_predictor_units_do_not_change_removal(self):
        rng=np.random.default_rng(1);x=rng.normal(size=(2000,2));y=x@np.array([2.,-3.])+rng.normal(size=2000)
        b,c=r.regression(x,y);xx=x*np.array([1000.,.003]);bb,cc=r.regression(xx,y)
        np.testing.assert_allclose((x-c)@b,(xx-cc)@bb,atol=1e-10)

    def test_common_brain_component_can_also_be_removed(self):
        t=np.arange(5000)/256;brain=np.sin(2*np.pi*t);x=brain[:,None];b,c=r.regression(x,brain)
        self.assertLess(np.std(brain-(x-c)@b),1e-10)

    def test_original_EEG_replay(self):
        edf=next((r.batch.PILOT/'EPCTL11').rglob('*.edf'));h=r.batch.read_header(edf)
        idx=h['labels'].index('Fp1');offsets=np.r_[0,np.cumsum(h['samples'])]
        mm=np.memmap(edf,dtype='<i2',mode='r',offset=h['header_bytes'],shape=(h['records'],int(offsets[-1])))
        v=np.array(mm[:,offsets[idx]:offsets[idx+1]],float).ravel()
        v-=h['dmin'][idx];v*=(h['pmax'][idx]-h['pmin'][idx])/(h['dmax'][idx]-h['dmin'][idx]);v+=h['pmin'][idx];v*=1e-6
        eeg=r.process_signal(v,'Fp1');ne=int(h['records']*h['duration']//30);epochs=eeg[:ne*7680].reshape(ne,7680)
        with np.load(r.analysis.INPUT/'EPCTL11/Fp1.npz') as f:flags=f['flags'];expected=f['spectra'];old=f['C1']
        valid=flags==0
        import pickle
        with (r.batch.CONFIG/'PCA_model.pkl').open('rb') as f:model=pickle.load(f)
        weight=np.load(r.batch.CONFIG/'filter.npy')*model.components_[1]
        vals,feature=r.score_epochs(epochs,epochs[valid].mean(),epochs[valid].std(),weight,float(model.mean_@model.components_[1]))
        np.testing.assert_allclose(vals[valid],old[valid],atol=1e-7,rtol=0)
        np.testing.assert_allclose(feature[valid],expected[valid],atol=1e-7,rtol=0)
        mm._mmap.close()

if __name__=='__main__':unittest.main()
