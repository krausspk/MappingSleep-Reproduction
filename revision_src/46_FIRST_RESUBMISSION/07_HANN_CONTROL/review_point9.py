"""Independent local audit of fixed-projection Hann outputs; no EEG refitting."""
import csv, json, hashlib
from pathlib import Path
import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT=Path(__file__).resolve().parent
REV=ROOT.parent
BASE=REV.parent/'40_ANPHY_VORARBEITEN'
OUT=ROOT/'Review'; OUT.mkdir(exist_ok=True)
sha=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
source=json.loads((BASE/'08_BESTAETIGUNGSPROTOKOLL/Quellstand.json').read_text(encoding='utf-8-sig'))
ref=BASE/'09_BESTAETIGUNG_STARTBEREIT/Referenz.npz'
config=BASE/'07_C1_BATCH/Konfiguration'
with np.load(ref) as f: channels=f['channels'].tolist(); loading=f['loading'].copy()
positive=np.maximum(loading,0);positive/=positive.sum()
negative=np.maximum(-loading,0);negative/=negative.sum()
rows=list(csv.DictReader((ROOT/'Ergebnisse/Personen_Endpunkte.csv').open()))
agreements=list(csv.DictReader((ROOT/'Ergebnisse/Global_agreement.csv').open()))
assert len(rows)==len({(r['subject'],r['variant']) for r in rows})==56
assert len(agreements)==len({r['subject'] for r in agreements})==28
report=json.loads((ROOT/'Ergebnisse/Zusammenfassung.json').read_text(encoding='utf-8'))
def describe(values):
    x=np.array([v for v in values if v is not None and np.isfinite(v)])
    if not len(x):return dict(n=0,median=None,ci95=None,positive=0,negative=0)
    ci=np.percentile(np.median(np.random.default_rng(20261202).choice(x,(10000,len(x))),axis=1),[2.5,97.5]).tolist() if len(x)>=5 else None
    return dict(n=len(x),median=float(np.median(x)),ci95=ci,positive=int((x>0).sum()),negative=int((x<0).sum()))
def check(actual,expected):
    for k,v in actual.items():
        if v is None:assert expected[k] is None
        else:np.testing.assert_allclose(v,expected[k],atol=1e-12,rtol=1e-12)
allmaps=0; replay=0.; eligible=[]
for person in source['development']+source['confirmation']:
    folder=ROOT/'Ergebnisse'/person
    done=json.loads((folder/'complete.json').read_text(encoding='utf-8'))
    checkpoint=json.loads((folder/'checkpoint.json').read_text(encoding='utf-8'))
    original=BASE/'07_C1_BATCH/Ergebnisse'/person/'C1_frozen.npz'
    sig=dict(code=sha(ROOT/'run_hann.py'),protocol=sha(ROOT/'Protokoll.md'),original=sha(original),reference=sha(ref),model=sha(config/'PCA_model.pkl'),filter=sha(config/'filter.npy'))
    assert done['signature']==checkpoint['signature']==sig
    assert done['sha256']==sha(folder/'Hann_C1.npz')
    with np.load(folder/'Hann_C1.npz') as f:
        a,b=f['original'].copy(),f['hann'].copy();stage=f['stages'].copy()
        assert f['channels'].tolist()==channels
    with np.load(original) as f:
        order=[f['channels'].tolist().index(c) for c in channels]
        np.testing.assert_array_equal(a,f['C1'][:,order]);np.testing.assert_array_equal(stage,f['stages'])
    np.testing.assert_array_equal(np.isfinite(a),np.isfinite(b))
    baseline=json.loads((REV/'04_SPECTRAL_BASELINES/Ergebnisse'/person/'checkpoint.json').read_text(encoding='utf-8'))
    for i,c in enumerate(channels):
        assert sha(folder/(c+'.npz'))==checkpoint['channels'][c]
        with np.load(folder/(c+'.npz')) as f:
            np.testing.assert_array_equal(b[:,i],f['C1'])
            assert str(f['source_cache_sha256'])==baseline['prepared'][c]
            replay=max(replay,float(f['replay_error']))
    common=np.isfinite(a).all(1)&np.isfinite(b).all(1)&np.isin(stage,['W','N1','N2','N3','R'])
    allmaps+=int(common.sum())
    g,h=a[common].mean(1),b[common].mean(1)
    slope,offset=np.polyfit(g,h,1)
    agree=next(r for r in agreements if r['subject']==person)
    assert int(agree['maps'])==common.sum()
    for key,value in dict(Pearson=pearsonr(g,h).statistic,Spearman=spearmanr(g,h).statistic,gain=slope,offset=offset).items():
        np.testing.assert_allclose(float(agree[key]),value,atol=1e-12)
    rank=np.array([{'W':0,'N1':1,'N2':2,'N3':3}.get(s,-1) for s in stage]); nrem=common&(rank>=0)
    assert nrem.sum()>=30 and np.unique(rank[nrem]).size>=2
    for variant,x in [('original',a),('hann',b)]:
        row=next(r for r in rows if r['subject']==person and r['variant']==variant)
        assert int(row['common_maps'])==common.sum()
        np.testing.assert_allclose(float(row['rho_NREM']),spearmanr(x[nrem].mean(1),rank[nrem]).statistic,atol=1e-12)
        contrast=x@positive-x@negative
        for s in ['W','N1','N2','N3','R']:
            take=common&(stage==s); assert int(row['n_'+s])==take.sum()
            if take.sum()>=30:np.testing.assert_allclose(float(row['D_'+s]),contrast[take].mean(),atol=1e-12)
            else:assert not row['D_'+s]
        if row['D_W'] and row['D_N3']:
            delta=float(contrast[common&(stage=='W')].mean()-contrast[common&(stage=='N3')].mean())
            np.testing.assert_allclose(float(row['W_minus_N3']),delta,atol=1e-12)
            np.testing.assert_allclose(float(row['scaled_W_minus_N3']),delta/x[common].std(),atol=1e-12)
            if variant=='original':eligible.append(person)
        else:assert not row['W_minus_N3'] and not row['scaled_W_minus_N3']
assert allmaps==20777 and replay<1e-7
paired={}
for group in ['development','confirmation']:
    selected=[r for r in rows if r['subject'] in source[group]]
    for variant in ['original','hann']:
        for key in ['rho_NREM','W_minus_N3','scaled_W_minus_N3']:
            check(describe([float(r[key]) for r in selected if r['variant']==variant and r[key]]),report['groups'][group][variant][key])
    for key in ['Pearson','Spearman','gain','offset']:
        check(describe([float(r[key]) for r in agreements if r['subject'] in source[group]]),report['groups'][group]['global_agreement'][key])
    paired[group]={}
    for key in ['rho_NREM','W_minus_N3','scaled_W_minus_N3']:
        differences=[]
        for p in source[group]:
            pair={r['variant']:r for r in selected if r['subject']==p}
            if all(pair[v][key] for v in ['original','hann']):differences.append(float(pair['hann'][key])-float(pair['original'][key]))
        paired[group][key]=describe(differences)
(OUT/'Paired_differences.json').write_text(json.dumps(paired,indent=2),encoding='utf-8')
audit=dict(nights=28,common_maps=allmaps,max_replay_error=replay,all_input_model_protocol_and_channel_hashes_checked=True,
           original_values_and_quality_masks_identical=True,preprocessing_cache_hashes_match_baseline_pipeline=True,
           all_individual_endpoints_and_bootstrap_summaries_independently_recomputed=True,regional_eligible=eligible,
           global_Pearson_range=[min(float(r['Pearson']) for r in agreements),max(float(r['Pearson']) for r in agreements)])
(OUT/'Verification.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
print(json.dumps(audit,indent=2));print('Paired differences:',json.dumps(paired,indent=2))
