import unittest
import numpy as np
from clean_eog import regression, inspection_pairs


class CleaningTests(unittest.TestCase):
    def test_known_ocular_mixture_leaves_independent_brain_signal(self):
        t = np.arange(30*256)/256
        eye = np.sin(2*np.pi*.8*t)
        brain = 3*np.sin(2*np.pi*2*t)
        x = eye[:, None]
        coef, center = regression(x, brain+5*eye)
        cleaned = brain+5*eye-(x-center)@coef
        np.testing.assert_allclose(cleaned, brain, atol=1e-10)

    def test_arbitrary_auxiliary_units_do_not_change_subtraction(self):
        rng = np.random.default_rng(14)
        x = rng.normal(size=(2000, 2))
        y = x@np.array([.3, -.7])+rng.normal(size=2000)
        a, ca = regression(x, y)
        b, cb = regression(x*np.array([1000, .001]), y)
        np.testing.assert_allclose((x-ca)@a, (x*np.array([1000, .001])-cb)@b, atol=1e-10)

    def test_shared_brain_activity_can_also_be_removed(self):
        # This is the scientific limitation, not evidence that real EEG is clean.
        rng = np.random.default_rng(11)
        shared_brain = rng.normal(size=2000)
        x = shared_brain[:, None]
        coef, center = regression(x, shared_brain)
        residual = shared_brain-(x-center)@coef
        self.assertLess(residual.std(), 1e-10)

    def test_matching_requires_depth_proximity_time_proximity_no_reuse(self):
        n = 100
        stages = np.full(n, 'N2')
        g = np.sin(np.arange(n)/10)
        eye = np.tile(np.arange(1, 11), 10)
        pairs, selected = inspection_pairs(stages, g, np.ones(n, dtype=bool), eye)
        self.assertGreater(len(pairs), 0)
        self.assertEqual(len(np.unique(pairs)), pairs.size)
        self.assertTrue((abs(pairs[:, 0]-pairs[:, 1]) <= 20).all())
        self.assertTrue((abs(g[pairs[:, 0]]-g[pairs[:, 1]]) <= .2*g.std()).all())
        self.assertTrue(any(np.array_equal(p, selected) for p in pairs))


if __name__ == '__main__':
    unittest.main()
