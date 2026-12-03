"""Checks that distinguish within-stage correlations from pooling artifacts."""
import unittest
import numpy as np
from scipy.stats import pearsonr
from analyze_correlations import correlation, log_activity


class CorrelationsTests(unittest.TestCase):
    def test_agrees_with_reference_and_affine_scaling(self):
        x = np.linspace(-3, 4, 50)
        y = np.sin(x) + .4 * x
        r, n, status = correlation(x, y)
        self.assertAlmostEqual(r, pearsonr(x, y)[0], places=12)
        self.assertAlmostEqual(r, correlation(5 * x + 8, 12 * y + 100)[0], places=12)
        self.assertEqual((n, status), (50, 'ok'))

    def test_known_positive_negative_and_missing_values(self):
        x = np.arange(40., dtype=float)
        self.assertAlmostEqual(correlation(x, 2 * x)[0], 1)
        self.assertAlmostEqual(correlation(x, -2 * x)[0], -1)
        y = x.copy(); y[:12] = np.nan
        self.assertEqual(correlation(x, y), (None, 28, 'insufficient_epochs'))
        self.assertEqual(correlation(x, np.ones(40))[2], 'constant_variable')

    def test_between_person_pooling_is_not_within_person_correlation(self):
        x = np.tile([-1., 1., -1., 1.], 10)
        y = np.tile([-1., -1., 1., 1.], 10)
        self.assertAlmostEqual(correlation(x, y)[0], 0)
        self.assertAlmostEqual(correlation(x + 100, y + 100)[0], 0)
        pooled = correlation(np.r_[x, x + 100], np.r_[y, y + 100])[0]
        self.assertGreater(pooled, .99)

    def test_log_only_transforms_positive_activity_and_keeps_zero_finite(self):
        activity = 10. ** np.linspace(-2, 2, 40)
        x = np.log10(activity)
        self.assertAlmostEqual(correlation(x, log_activity(activity))[0], 1)
        self.assertTrue(np.isfinite(log_activity(np.array([0., 1., 10.]))).all())


if __name__ == '__main__':
    unittest.main()
