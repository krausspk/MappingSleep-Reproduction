import unittest
import numpy as np
from search_extreme_local import candidates_for_night


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.neighbors = np.array([[(i + j) % 63 for j in (1, 2, 3, 4)] for i in range(63)])
        self.maps = np.tile(np.linspace(-1, 1, 63), (20, 1))
        self.stages = np.array(['N2'] * 20)
        self.eligible = np.ones(20, bool)
        self.aux = np.arange(20.) + 1

    def candidates(self, maps=None, stages=None, eligible=None):
        return candidates_for_night('TEST', self.maps if maps is None else maps,
            self.stages if stages is None else stages, self.eligible if eligible is None else eligible,
            self.aux, self.aux, self.neighbors)

    def test_broad_pattern_and_global_shift_invariance(self):
        original = self.candidates()[0]
        shifted = self.candidates(self.maps + np.linspace(-4, 4, 20)[:, None])[0]
        self.assertAlmostEqual(original['coherence'], 1)
        self.assertTrue(original['spatial_screen_pass'])
        self.assertAlmostEqual(original['score'], shifted['score'])
        self.assertAlmostEqual(original['sustained_P90_minus_P10'], shifted['sustained_P90_minus_P10'])

    def test_isolated_electrode_spike_is_screened(self):
        maps = self.maps.copy(); maps[:, 20] += 20
        result = self.candidates(maps)[0]
        self.assertFalse(result['spatial_screen_pass'])

    def test_no_joining_stage_changes(self):
        stages = self.stages.copy(); stages[10] = 'N3'
        self.assertEqual(self.candidates(stages=stages), [])

    def test_no_joining_missing_map(self):
        eligible = self.eligible.copy(); eligible[10] = False
        self.assertEqual(self.candidates(eligible=eligible), [])


if __name__ == '__main__':
    unittest.main()
