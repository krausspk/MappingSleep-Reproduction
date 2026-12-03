import unittest
import numpy as np
import json
import tempfile
from pathlib import Path
import run_reference as r


class ReferenceChecks(unittest.TestCase):
    def test_car_removes_only_common_reference(self):
        rng=np.random.default_rng(42)
        x=rng.normal(size=(63,2000))
        common=7*np.sin(np.arange(2000)/31)
        np.testing.assert_allclose(r.car(x+common),r.car(x),atol=1e-14)
        np.testing.assert_allclose(r.car(x).mean(0),0,atol=1e-14)
        np.testing.assert_allclose(r.car(x)[3]-r.car(x)[8],x[3]-x[8],atol=1e-14)

    def test_balanced_variance_includes_between_stage_means(self):
        means=np.array([0.,0.,4.,4.]);var=np.array([1.,1.,9.,9.])
        stage=np.array(['N2','N2','N3','N3'])
        mu,v=r.balanced_moments(means,var,stage,np.ones(4,bool),min_epochs=2)
        self.assertEqual(mu,2.)
        self.assertEqual(v,9.)

    def test_balancing_is_invariant_to_stage_proportions(self):
        means=np.array([0.,2.,4.,8.]);var=np.array([1.,3.,5.,7.])
        stage=np.array(['N2','N2','N3','N3']);good=np.ones(4,bool)
        expected=r.balanced_moments(means,var,stage,good,min_epochs=2)
        idx=np.r_[np.tile([0,1],11),[2,3]]
        actual=r.balanced_moments(means[idx],var[idx],stage[idx],np.ones(len(idx),bool),min_epochs=2)
        np.testing.assert_allclose(actual,expected)
        with self.assertRaises(ValueError):
            r.balanced_moments(means[:2],var[:2],stage[:2],good[:2],min_epochs=2)

    def test_pooled_variance_matches_concatenated_samples(self):
        x=np.random.default_rng(8).normal(size=(9,200))+np.arange(9)[:,None]
        mu,var=r.pooled_moments(x.mean(1),x.var(1),np.ones(9,bool))
        self.assertAlmostEqual(mu,x.mean(),12)
        self.assertAlmostEqual(var,x.var(),12)

    def test_summary_uses_common_masks_and_keeps_pairing(self):
        import summarize_reference as summary
        with np.load(r.helper.REFPATH) as f:
            channels=f['channels'].tolist()
        with np.load(r.helper.INPUT/'EPCTL11/C1_frozen.npz') as f:
            indices=[f['channels'].tolist().index(c) for c in channels]
            original=f['C1'][:,indices].copy();stages=f['stages'].copy()
        good=np.isfinite(original).all(1)&np.isin(stages,r.STAGES)
        removed=int(np.flatnonzero(good)[0])
        arrays={v:original.copy() for v in r.VARIANTS}
        arrays['car_night'][removed,0]=np.nan
        old=r.OUT
        with tempfile.TemporaryDirectory(dir=str(r.ROOT)) as tmp:
            r.OUT=Path(tmp)
            try:
                folder=r.OUT/'EPCTL11';folder.mkdir()
                r.helper.batch.save_npz(folder/'C1_variants.npz',stages=stages,channels=np.array(channels),**arrays)
                r.helper.savej(folder/'complete.json',dict(sha256=r.helper.sha(folder/'C1_variants.npz')))
                for name in channels:
                    r.helper.batch.save_npz(folder/(name+'.npz'),original_mean=0.,original_std=1.)
                summary.main()
                import csv
                with (r.OUT/'Personen_Stadien.csv').open() as f:
                    rows=list(csv.DictReader(f))
                self.assertEqual(len(rows),5)
                for row in rows:
                    self.assertEqual(int(row['common_known_epochs']),int(good.sum())-1)
                self.assertEqual(len({row['W_minus_N3'] for row in rows}),1)
            finally:
                r.OUT=old


if __name__=='__main__':
    unittest.main(verbosity=2)
