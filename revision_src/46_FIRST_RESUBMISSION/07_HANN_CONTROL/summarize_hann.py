import csv
import json
import numpy as np
from scipy.stats import pearsonr,spearmanr
import run_hann as run

def describe(x):
    x=np.array([v for v in x if v is not None and np.isfinite(v)])
    if not len(x):return dict(n=0,median=None,ci95=None,positive=0,negative=0)
    rng=np.random.default_rng(20261202)
    ci=np.percentile(np.median(rng.choice(x,(10000,len(x))),axis=1),[2.5,97.5]).tolist() if len(x)>=5 else None
    return dict(n=len(x),median=float(np.median(x)),ci95=ci,positive=int((x>0).sum()),negative=int((x<0).sum()))

def main():
    source=json.loads((run.helper.BASE/'08_BESTAETIGUNGSPROTOKOLL/Quellstand.json').read_text())
    with np.load(run.helper.REFPATH) as f:loading=f['loading'].copy()
    wp=np.maximum(loading,0);wp/=wp.sum();wn=np.maximum(-loading,0);wn/=wn.sum()
    rows=[];agreement=[];replay=0.
    for p in source['development']+source['confirmation']:
        folder=run.OUT/p
        if not (folder/'complete.json').exists():continue
        done=json.loads((folder/'complete.json').read_text());assert run.helper.sha(folder/'Hann_C1.npz')==done['sha256']
        with np.load(folder/'Hann_C1.npz') as f:
            a,b=f['original'].copy(),f['hann'].copy();stage=f['stages'].copy();channels=f['channels'].tolist()
        np.testing.assert_array_equal(np.isfinite(a),np.isfinite(b))
        common=np.isfinite(a).all(1)&np.isfinite(b).all(1)&np.isin(stage,run.helper.STAGES)
        ga,gb=a[common].mean(1),b[common].mean(1)
        slope,intercept=np.polyfit(ga,gb,1)
        agreement.append(dict(subject=p,maps=int(common.sum()),Pearson=float(pearsonr(ga,gb).statistic),
            Spearman=float(spearmanr(ga,gb).statistic),gain=float(slope),offset=float(intercept)))
        for ch in channels:
            with np.load(folder/(ch+'.npz')) as f:replay=max(replay,float(f['replay_error']))
        for name,x in [('original',a),('hann',b)]:
            rank=np.array([{'W':0,'N1':1,'N2':2,'N3':3}.get(s,-1) for s in stage]);take=common&(rank>=0)
            r=dict(subject=p,variant=name,common_maps=int(common.sum()),rho_NREM=float(spearmanr(x[take].mean(1),rank[take]).statistic))
            d=x@(wp-wn);sd=float(x[common].std())
            for s in run.helper.STAGES:
                t=common&(stage==s);r['n_'+s]=int(t.sum());r['D_'+s]=float(d[t].mean()) if t.sum()>=30 else None
            r['W_minus_N3']=r['D_W']-r['D_N3'] if r['D_W'] is not None and r['D_N3'] is not None else None
            r['scaled_W_minus_N3']=r['W_minus_N3']/sd if r['W_minus_N3'] is not None else None
            rows.append(r)
    for name,data in [('Personen_Endpunkte.csv',rows),('Global_agreement.csv',agreement)]:
        if data:
            with (run.OUT/name).open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    result=dict(nights=len(agreement),max_replay_error=replay,groups={})
    for group in ['development','confirmation']:
        result['groups'][group]={name:{k:describe([r[k] for r in rows if r['subject'] in source[group] and r['variant']==name])
            for k in ['rho_NREM','W_minus_N3','scaled_W_minus_N3']} for name in ['original','hann']}
        result['groups'][group]['global_agreement']={k:describe([r[k] for r in agreement if r['subject'] in source[group]]) for k in ['Pearson','Spearman','gain','offset']}
    run.helper.savej(run.OUT/'Zusammenfassung.json',result)
    print('Hann summary',len(agreement),'/28',flush=True)
    if len(agreement)==28:
        import finalize_hann
        finalize_hann.main()
if __name__=='__main__':main()
