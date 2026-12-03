import unittest
import numpy as np
import mne
import run_ica as r


class ScientificChecks(unittest.TestCase):
    def test_disjoint_stratified_selection(self):
        stages = np.repeat(r.STAGES, 50)
        good = np.ones(250, bool); good[::7] = False
        a, b = r.split_training(stages, good)
        self.assertEqual(len(a), 30)
        self.assertEqual(len(b), 30)
        self.assertFalse(set(a)&set(b))
        self.assertTrue(good[np.r_[a,b]].all())
        for s in r.STAGES:
            self.assertEqual(np.sum(stages[a]==s), 6)

    def test_voltage_projection_matches_mne_and_retains_residual(self):
        rng = np.random.default_rng(8)
        src = np.array([rng.laplace(size=5000), rng.uniform(-1,1,5000), rng.normal(size=5000)])
        x = np.array([[1,.4,.1],[.3,1,.2],[.1,.2,1]])@src*1e-5
        info = mne.create_info(['a','b','c'],128,'eeg')
        raw = mne.io.RawArray(x, info, verbose='ERROR')
        with raw.info._unlock():
            raw.info['highpass'] = 1
        ica = mne.preprocessing.ICA(n_components=2, random_state=5, max_iter=500)
        ica.fit(raw, verbose='ERROR')
        for excluded in [[], [0], [1]]:
            matrix, center = r.removal_matrix(ica, excluded)
            calc = x-matrix@(x-center[:,None])
            expected = ica.apply(raw.copy(), exclude=excluded, verbose='ERROR').get_data()
            np.testing.assert_allclose(calc, expected, atol=1e-12, rtol=1e-9)
            if not excluded:
                np.testing.assert_array_equal(calc, x)

    def test_cleaning_never_reinstates_invalid_epochs(self):
        data = np.zeros((3, r.NS)); data[1] = .002
        ok = r.quality(data, np.array([False, True, True]))
        np.testing.assert_array_equal(ok, [False,False,True])

    def test_spectral_score_matches_original_pca_formula(self):
        import pickle
        with (r.CONFIG/'PCA_model.pkl').open('rb') as f:
            model = pickle.load(f)
        filt = np.load(r.CONFIG/'filter.npy')
        epochs = np.random.default_rng(5).normal(size=(3,r.NS))
        features = np.sqrt(np.abs(np.fft.rfft(epochs,axis=1)[:,:1000]))
        values = r.c1(epochs,0,1,filt*model.components_[1],model.mean_@model.components_[1])
        np.testing.assert_allclose(values,model.transform(features*filt)[:,1],atol=1e-10)


if __name__ == '__main__':
    unittest.main(verbosity=2)
