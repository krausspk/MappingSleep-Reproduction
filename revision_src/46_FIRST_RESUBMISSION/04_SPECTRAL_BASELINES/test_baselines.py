import unittest
import numpy as np
import run_baselines as run
import summarize_baselines as summary

class ScientificChecks(unittest.TestCase):
    def test_power_ratio_gain_and_offset_invariance(self):
        t=np.arange(7680)/256
        epoch=(2*np.sin(2*np.pi*2*t)+np.sin(2*np.pi*20*t))[None]
        f,p=run.spectral_features(epoch);g,q=run.spectral_features(7*epoch+11)
        ratio,delta,beta=run.log_ratio(f,p)
        self.assertAlmostEqual(ratio[0],-np.log(4),5)
        np.testing.assert_allclose(run.log_ratio(g,q)[0],ratio,atol=1e-10)
        np.testing.assert_allclose(delta/beta,4,rtol=1e-5)

    def test_exponent_with_peak_and_gain(self):
        f=np.arange(.5,30.01,.25)
        power=10**(2-1.7*np.log10(f)+.7*np.exp(-(f-10)**2/(2*1.1**2)))
        a=run.fit_spectrum(f,power);b=run.fit_spectrum(f,49*power)
        self.assertEqual(a['status'],1);self.assertEqual(b['status'],1)
        self.assertAlmostEqual(a['exponent'],1.7,2)
        self.assertAlmostEqual(a['exponent'],b['exponent'],5)
        self.assertGreater(a['r_squared'],.99)

    def test_invalid_spectrum_not_imputed(self):
        f=np.arange(.5,30.01,.25);p=np.ones(len(f));p[10]=0
        self.assertEqual(run.fit_spectrum(f,p)['status'],2)
        self.assertTrue(np.isnan(run.fit_spectrum(f,p)['exponent']))
        self.assertTrue(np.isnan(run.log_ratio(f,np.zeros_like(f))[0]))

    def test_matching_masks_and_single_scale(self):
        rng=np.random.default_rng(10);n=160
        stages=np.repeat(['W','N1','N2','N3'],40)
        x=rng.normal(size=(n,63))+np.repeat([3,2,1,0],40)[:,None]
        arrays={m:x.copy() for m in run.MEASURES}
        arrays.update(status=np.ones((n,63),int),r_squared=np.ones((n,63)),error=np.zeros((n,63)))
        arrays['neg_exponent'][0,0]=np.nan;arrays['status'][0,0]=3
        arrays['r_squared'][1,0]=.8
        self.assertEqual(summary.common_mask(arrays,stages).sum(),n-1)
        self.assertEqual(summary.common_mask(arrays,stages,True).sum(),n-2)
        loading=np.r_[np.full(30,-1.),np.full(33,1.)]
        a=summary.records_for('test',arrays,stages,loading)
        self.assertEqual(len({r['common_maps'] for r in a}),1)
        arrays['neg_log_delta_beta']=7*arrays['neg_log_delta_beta']+11
        b=summary.records_for('test',arrays,stages,loading)
        self.assertAlmostEqual(a[1]['scaled_W_minus_N3'],b[1]['scaled_W_minus_N3'],12)
        self.assertAlmostEqual(b[1]['W_minus_N3'],7*a[1]['W_minus_N3'],12)
        self.assertEqual(a[1]['rho_NREM'],b[1]['rho_NREM'])

if __name__=='__main__':unittest.main(verbosity=2)
