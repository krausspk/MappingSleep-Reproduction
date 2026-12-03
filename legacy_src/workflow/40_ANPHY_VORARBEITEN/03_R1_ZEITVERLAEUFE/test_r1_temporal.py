import unittest
import numpy as np
from scipy.signal import lfilter
from r1_temporal import regional_curves, design, lag_analysis, simulate_null, pairwise_profile


class TemporalTests(unittest.TestCase):
    def test_original_scale_and_weighted_means(self):
        x = np.array([[1., 3., 7., 9.], [11., 13., 17., 19.]])
        a, b, wn, wp = regional_curves(x, np.array([-1., -3., 1., 1.]))
        np.testing.assert_allclose(a, [2.5, 12.5])
        np.testing.assert_allclose(b, [8., 18.])
        self.assertAlmostEqual(wn.sum(), 1)
        self.assertAlmostEqual(wp.sum(), 1)

    def test_gaps_and_stage_boundaries_never_concatenated(self):
        a = np.arange(40, dtype=float)
        b = a.copy()
        a[20] = np.nan
        t, x, y, lags = design(a, b, 3)
        self.assertFalse(np.any((t >= 17) & (t <= 23)))
        eligible = np.ones(40, dtype=bool)
        eligible[10] = False
        t, x, _, _ = design(a, b, 3, eligible)
        self.assertFalse(np.any((t >= 7) & (t <= 13)))
        np.testing.assert_allclose(x[:, 3], t)

    def test_positive_lag_means_positive_lobe_follows(self):
        rng = np.random.default_rng(3)
        a = lfilter([1], [1, -.8], rng.normal(size=900))
        b = np.r_[np.full(2, np.nan), 1.3*a[:-2]]+rng.normal(0, .03, 900)
        r = lag_analysis(a, b)
        self.assertEqual(r['in_sample_best_lag_seconds'], 60)
        self.assertEqual(pairwise_profile(a, b)['best_positive_correlation_lag_seconds'], 60)
        self.assertGreater(r['blocked_test_error_reduction'], .99)
        self.assertTrue(all(f['selected_lag_seconds'] == 60 for f in r['folds']))

    def test_amplitude_only_does_not_need_lag(self):
        rng = np.random.default_rng(42)
        a = rng.normal(size=900)
        b = 2.7+1.8*a
        r = lag_analysis(a, b)
        self.assertEqual(r['in_sample_best_lag_seconds'], 0)
        self.assertTrue(all(f['selected_lag_seconds'] == 0 for f in r['folds']))
        self.assertAlmostEqual(r['zero_lag_gain'], 1.8)

    def test_null_has_no_embedded_delay_and_retains_mask(self):
        g = np.sin(np.arange(900)/20)
        valid = np.ones(900, dtype=bool); valid[50:55] = False
        fit = {'common_ar1': .7, 'residual_covariance': [[0., 0.], [0., 0.]],
               'intercept': [2., 4.], 'gain': [1., 2.]}
        a, b = simulate_null(g, valid, fit, np.random.default_rng(1))
        np.testing.assert_array_equal(np.isfinite(a), valid)
        np.testing.assert_allclose(b[valid], 2*a[valid])
        self.assertEqual(lag_analysis(a, b)['in_sample_best_lag_seconds'], 0)


if __name__ == '__main__':
    unittest.main()
