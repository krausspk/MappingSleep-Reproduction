import unittest
import tempfile
import json
import shutil
import contextlib
import io
from unittest.mock import patch
from pathlib import Path
import numpy as np
import analyze as a


def synthetic():
    stages=np.repeat(np.array(['W','N2','N3','R','N2']),60)
    level={'W':3.,'N2':0.,'N3':-2.,'R':1.}
    g=np.array([level[s] for s in stages])+np.tile(.05*np.sin(np.arange(60)),5)
    d=np.array([{'W':2.,'N2':.7,'N3':.2,'R':.5}[s] for s in stages]);d[-60:]-=.3
    loading=np.r_[-np.ones(31),np.ones(32)];loading/=np.linalg.norm(loading)
    pattern=np.sign(loading);pattern-=pattern.mean();pattern/=2
    return g[:,None]+d[:,None]*pattern,stages,loading


class Tests(unittest.TestCase):
    def test_opening_marker_without_external_timezone_database(self):
        # Exercise confirmation branch only with an already known development night.
        with tempfile.TemporaryDirectory(dir=a.ROOT) as temp:
            root=Path(temp);shutil.copy2(a.ROOT/'Referenz.npz',root/'Referenz.npz')
            source={'confirmation':['EPCTL11']};hashes=a.verify_inputs(['EPCTL11'])
            with patch.object(a,'ROOT',root),patch.object(a,'stop_requested',return_value=False), \
                 patch.object(a,'figures'),patch.object(a,'report'),contextlib.redirect_stdout(io.StringIO()):
                a.run('confirmation',source,hashes)
            marker=json.loads((root/'Bestaetigung/Ergebnisoeffnung.json').read_text())
            self.assertTrue(marker['opened_at_UTC'].endswith('+00:00'))
            self.assertEqual(marker['subjects'],['EPCTL11'])

    def test_confirmation_check_never_opens_result_arrays(self):
        with patch.object(a.sys,'argv',['analyze.py','--cohort','confirmation','--check']), \
             patch.object(a,'verify_protocol',return_value={'confirmation':['EPCTL01']}), \
             patch.object(a,'verify_readiness') as readiness, \
             patch.object(a,'verify_inputs',return_value={}) as integrity, \
             patch.object(a,'load_person',side_effect=AssertionError('Result array opened')), \
             patch.object(a,'run',side_effect=AssertionError('Analysis started')), \
             contextlib.redirect_stdout(io.StringIO()):
            a.main()
            readiness.assert_called_once();integrity.assert_called_once_with(['EPCTL01'])

    def test_person_checkpoint_resume(self):
        with tempfile.TemporaryDirectory(dir=a.ROOT) as temp:
            root=Path(temp);shutil.copy2(a.ROOT/'Referenz.npz',root/'Referenz.npz')
            source={'development':['EPCTL11','EPCTL14']}
            hashes=a.verify_inputs(source['development'])
            original_loader=a.load_person
            with patch.object(a,'ROOT',root),contextlib.redirect_stdout(io.StringIO()), \
                 patch.object(a,'figures'),patch.object(a,'report'):
                first=root/'Entwicklungstest/EPCTL11.json'
                with patch.object(a,'stop_requested',lambda:first.exists()):
                    a.run('development',source,hashes)
                self.assertTrue(first.exists())
                self.assertFalse((root/'Entwicklungstest/complete.json').exists())
                before=(first.stat().st_mtime_ns,a.sha(first))
                with patch.object(a,'stop_requested',return_value=False),patch.object(a,'load_person',wraps=original_loader) as loader:
                    a.run('development',source,hashes)
                self.assertEqual(before,(first.stat().st_mtime_ns,a.sha(first)))
                self.assertEqual([c.args[0] for c in loader.call_args_list],['EPCTL14'])
                self.assertTrue((root/'Entwicklungstest/complete.json').exists())

    def test_positive_control_all_three_effects(self):
        x,s,l=synthetic();r,aux=a.analyze_person(x,s,l)
        self.assertLess(r['label_rho'],-.9)
        self.assertAlmostEqual(r['contrast_W_minus_N3'],1.8,12)
        self.assertAlmostEqual(r['N2_late_minus_early'],-.3,12)
        self.assertGreaterEqual(r['N2_pair_count'],15)
        self.assertTrue(np.all(np.abs(aux['paired_g_difference'])<=.2*r['N2_N3_global_SD']+1e-12))

    def test_null_constant_global_component_no_false_contrast(self):
        x,s,l=synthetic();x[:]=np.array([{'W':3.,'N2':0.,'N3':-2.,'R':1.}[v] for v in s])[:,None]
        r,_=a.analyze_person(x,s,l)
        self.assertAlmostEqual(r['contrast_W_minus_N3'],0,12)
        self.assertAlmostEqual(r['N2_late_minus_early'],0,12)
        self.assertIsNone(r['fixed_R1_variance_fraction'])

    def test_partial_maps_and_minimum_counts(self):
        x,s,l=synthetic();x[0,0]=np.nan
        r,_=a.analyze_person(x,s,l)
        self.assertEqual(r['stage_complete_counts']['W'],59)
        self.assertEqual(r['known_global_epochs'],300)
        x[:40,:32]=np.nan  # only 31 remaining, excluded from global too
        r,_=a.analyze_person(x,s,l)
        self.assertEqual(r['known_global_epochs'],260)
        self.assertIsNone(r['contrast_W_minus_N3'])
        x[:]=0
        r,_=a.analyze_person(x,s,l)
        self.assertIsNone(r['label_rho']);self.assertIsNone(r['N2_late_minus_early'])

    def test_sign_test_zeros_missing_and_holm(self):
        self.assertAlmostEqual(a.sign_test([-1]*8)['p_raw'],2/256)
        self.assertEqual(a.sign_test([0,0])['p_raw'],1)
        self.assertIsNone(a.sign_test([])['p_raw'])
        self.assertEqual(a.sign_test([-1,1,0])['zero'],1)
        np.testing.assert_allclose(a.holm([.04,.01,None]),[.08,.03,1])
        np.testing.assert_allclose(a.holm([.04,.04,.04]),[.12,.12,.12])
        r={k:None for k in a.ENDPOINTS}
        self.assertTrue(all(not v['confirmed'] for v in a.summarize([r]).values()))

    def test_bootstrap_reproducible_independent_streams(self):
        self.assertEqual(a.bootstrap([1,2,3,5],0),a.bootstrap([1,2,3,5],0))
        self.assertEqual(a.bootstrap([2],1),(2.,[2.,2.]))
        self.assertEqual(a.bootstrap([],1),(None,None))

    def test_matching_no_reuse_ties_and_original_implementation(self):
        import importlib.util
        # Import only function ASTs from the previous development code, no module side effects.
        import ast
        old=ast.parse((a.BASE/'04_FRUEHE_SPAETE_NACHT/early_late.py').read_text(encoding='utf-8'))
        functions=[n for n in old.body if isinstance(n,ast.FunctionDef) and n.name in ('split_period','match_pairs')]
        namespace={'np':np};exec(compile(ast.Module(body=functions,type_ignores=[]),'original_matching','exec'),namespace)
        x,s,l=synthetic();g=x.mean(axis=1);valid=np.ones(len(s),bool)
        ee,ll,bounds=a.sleep_split(s);e0,l0,b0=namespace['split_period'](s)
        np.testing.assert_array_equal(ee,e0);np.testing.assert_array_equal(ll,l0)
        for caliper in (0,.1,.4):
            p=a.match_pairs(g,ee,ll,s,valid,caliper)
            expected=namespace['match_pairs'](g,e0,l0,s,valid,'N2',caliper)
            np.testing.assert_array_equal(p,expected)
            self.assertEqual(len(np.unique(p[:,0])),len(p));self.assertEqual(len(np.unique(p[:,1])),len(p))

    def test_equal_person_pca_weight(self):
        rng=np.random.default_rng(7);one=rng.normal(size=(10,63));two=rng.normal(size=(20,63))
        m=a.weighted_pca([one,two]);repeated=a.weighted_pca([np.repeat(one,5,axis=0),two])
        np.testing.assert_allclose(m['mean'],repeated['mean'],atol=1e-12)
        np.testing.assert_allclose(m['eigenvalues'],repeated['eigenvalues'],atol=1e-12)
        np.testing.assert_allclose(m['basis'].T@m['basis'],np.eye(63),atol=1e-12)

    def test_development_loader_channel_order_and_original_replay(self):
        ref=a.reference();channels=ref['channels'].tolist()
        source=a.BASE.parent/'ANPHY_Pilot/results_quarter'
        for subject in json.loads((a.PROTOCOL/'Quellstand.json').read_text())['development']:
            x,s=a.load_person(subject,channels)
            meta=json.loads((source/(subject+'_metadata.json')).read_text())
            order=[meta['channels'].index(c) for c in channels]
            previous=np.load(source/(subject+'_pooled_C1.npy'))[:,order]
            np.testing.assert_allclose(x,previous,atol=1e-7,rtol=0,equal_nan=True)
            np.testing.assert_array_equal(s,np.load(source/(subject+'_stages.npy')))
            r,aux=a.analyze_person(x,s,ref['loading'])
            original=np.load(a.BASE/'04_FRUEHE_SPAETE_NACHT'/'Ergebnisse'/(subject+'_N2_matched_maps.npz'))['pairs']
            np.testing.assert_array_equal(aux['pairs'],original)


if __name__=='__main__':unittest.main()
