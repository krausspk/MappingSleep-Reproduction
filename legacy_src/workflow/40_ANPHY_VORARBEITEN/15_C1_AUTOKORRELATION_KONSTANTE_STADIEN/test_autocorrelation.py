import unittest
import numpy as np
from scipy.signal import detrend
from scipy.stats import pearsonr
from analyze_autocorrelation import runs, lag_correlation


class AutocorrelationTests(unittest.TestCase):
    def test_known_periodic_signal(self):
        x = np.sin(2 * np.pi * np.arange(120) / 8)
        self.assertAlmostEqual(lag_correlation(x, 0)[0], 1)
        self.assertAlmostEqual(lag_correlation(x, 4)[0], -1)
        self.assertAlmostEqual(lag_correlation(x, 8)[0], 1)

    def test_separate_runs_are_not_concatenated(self):
        np.testing.assert_equal(runs([True, True, False, True, False, True, True]),
            [(0, 2), (3, 4), (5, 7)])
        stage = np.array(['N2', 'N2', 'N3', 'N2', 'N2'])
        np.testing.assert_equal(runs(stage == 'N2'), [(0, 2), (3, 5)])

    def test_linear_drift_and_constant_data(self):
        x = np.arange(50., dtype=float)
        self.assertAlmostEqual(lag_correlation(x, 10)[0], 1)
        self.assertIsNone(lag_correlation(detrend(x), 1)[0])
        self.assertIsNone(lag_correlation(np.ones(40), 0)[0])

    def test_gaps_keep_original_time_lag(self):
        x = np.sin(np.arange(40) * .7)
        x[10:15] = np.nan
        left, right = x[:-3], x[3:]
        valid = np.isfinite(left) & np.isfinite(right)
        result, count = lag_correlation(x, 3)
        self.assertEqual(count, int(valid.sum()))
        self.assertAlmostEqual(result, pearsonr(left[valid], right[valid])[0], places=12)


if __name__ == '__main__':
    unittest.main()
