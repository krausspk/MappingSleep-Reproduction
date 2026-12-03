import unittest
import numpy as np
from auxiliary_control import epoch_rms, block_models, partial_rank


class AuxiliaryTests(unittest.TestCase):
    def test_band_rms_physical_units_and_scale(self):
        t=np.arange(3*30*256)/256
        eye=20*np.sin(2*np.pi*t)
        muscle=5*np.sin(2*np.pi*70*t)
        e=epoch_rms(eye+muscle,3,[.3,5])
        m=epoch_rms(eye+muscle,3,[20,100],True)
        self.assertAlmostEqual(e[1],20/np.sqrt(2),delta=.2)
        self.assertAlmostEqual(m[1],5/np.sqrt(2),delta=.2)
        np.testing.assert_allclose(epoch_rms(2*(eye+muscle),3,[.3,5]),2*e)

    def test_known_auxiliary_effect_transfers_to_held_blocks(self):
        rng=np.random.default_rng(12);n=1000
        g=rng.normal(size=n); e=np.exp(rng.normal(size=n));m=np.exp(rng.normal(size=n))
        y=.2*g+.5*np.log10(e)+rng.normal(0,.05,n)
        r=block_models(g,y,np.full(n,'N2'),[e,m],np.ones(n,dtype=bool))
        self.assertGreater(r['EOG_test_error_reduction'],.9)
        self.assertLess(abs(r['EMG_test_error_reduction']),.03)

    def test_common_global_drive_is_not_an_auxiliary_effect(self):
        rng=np.random.default_rng(3);n=1000;g=rng.normal(size=n)
        e=np.exp(.7*g+rng.normal(0,.4,n));m=np.exp(rng.normal(size=n))
        y=.7*g+.2*g*g+rng.normal(0,.1,n)
        r=block_models(g,y,np.full(n,'N2'),[e,m],np.ones(n,dtype=bool))
        self.assertLess(abs(r['EOG_test_error_reduction']),.03)

    def test_partial_rank_separates_independent_auxiliary_drivers(self):
        rng=np.random.default_rng(8);n=700
        g=rng.normal(size=n);e=rng.normal(size=n);m=rng.normal(size=n)
        y=.3*g+e+rng.normal(0,.1,n)
        r=partial_rank(g,y,e,m)
        self.assertGreater(r['EOG_given_global_C1_and_EMG'],.9)
        self.assertLess(abs(r['EMG_given_global_C1_and_EOG']),.15)


if __name__=='__main__':unittest.main()
