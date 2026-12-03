import unittest
import numpy as np
import run_hann as run

class HannChecks(unittest.TestCase):
    def test_power_scaling_and_periodic_definition(self):
        self.assertAlmostEqual(np.mean(run.WINDOW**2),1.,14)
        self.assertEqual(run.WINDOW[0],0.)
        self.assertGreater(run.WINDOW[-1],0.)
    def test_ones_window_reproduces_original_projection(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(4,7680));w=rng.normal(size=1000)
        np.testing.assert_allclose(run.project(x,.1,2.,w,.3,np.ones(7680)),run.helper.c1(x,.1,2.,w,.3),atol=1e-12)
    def test_known_line_uses_fixed_power_not_coherent_gain(self):
        t=np.arange(7680)/256;x=np.sin(2*np.pi*10*t)
        k=300
        ratio=abs(np.fft.rfft(x*run.WINDOW)[k])/abs(np.fft.rfft(x)[k])
        self.assertAlmostEqual(ratio,np.sqrt(2/3),12)
if __name__=='__main__':unittest.main(verbosity=2)
