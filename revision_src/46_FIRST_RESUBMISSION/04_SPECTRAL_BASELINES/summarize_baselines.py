"""Paired, equal-person summaries on explicitly shared complete-map masks."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
import run_baselines as run

def describe(x):
    x=np.array([v for v in x if v is not None and np.isfinite(v)],float)
    if not len(x):return dict(n=0,median=None,ci95=None,positive=0,negative=0)
    rng=np.random.default_rng(20261202)
    ci=np.percentile(np.median(rng.choice(x,(10000,len(x))),axis=1),[2.5,97.5]).tolist() if len(x)>=5 else None
    return dict(n=len(x),median=float(np.median(x)),ci95=ci,positive=int((x>0).sum()),negative=int((x<0).sum()))

def common_mask(arrays,stages,strict=False):
    mask=np.isin(stages,run.STAGES)
    for metric in run.MEASURES:mask &= np.isfinite(arrays[metric]).all(1)
    mask &= (arrays['status']==1).all(1)
    if strict:mask &= ((arrays['r_squared']>=.90)&(arrays['error']<=.10)).all(1)
    return mask

def records_for(subject,arrays,stages,loading,strict=False):
    common=common_mask(arrays,stages,strict)
    wp=np.maximum(loading,0);wp/=wp.sum();wn=np.maximum(-loading,0);wn/=wn.sum()
    rank=np.array([{'W':0,'N1':1,'N2':2,'N3':3}.get(s,-1) for s in stages]);nr=common&(rank>=0)
    records=[]
    for metric in run.MEASURES:
        x=arrays[metric];contrast=x@(wp-wn)
        sd=float(x[common].std()) if common.any() else np.nan
        r=dict(subject=subject,selection='strict' if strict else 'primary',metric=metric,common_maps=int(common.sum()),
               rho_NREM=float(spearmanr(x[nr].mean(1),rank[nr]).statistic) if nr.sum()>=30 and np.unique(rank[nr]).size>=2 else None,
               scale_SD=sd if np.isfinite(sd) else None)
        for stage in run.STAGES:
            take=common&(stages==stage);r['n_'+stage]=int(take.sum())
            r['D_'+stage]=float(contrast[take].mean()) if take.sum()>=30 else None
        r['W_minus_N3']=r['D_W']-r['D_N3'] if r['D_W'] is not None and r['D_N3'] is not None else None
        r['scaled_W_minus_N3']=r['W_minus_N3']/sd if r['W_minus_N3'] is not None and np.isfinite(sd) and sd>0 else None
        records.append(r)
    return records

def main():
    source=json.loads((run.helper.BASE/'08_BESTAETIGUNGSPROTOKOLL/Quellstand.json').read_text())
    with np.load(run.helper.REFPATH) as f:loading=f['loading'].copy();channels=f['channels'].tolist()
    records=[];diagnostics=[];complete=[]
    for subject in sorted(source['development']+source['confirmation']):
        folder=run.OUT/subject;file=folder/'complete.json'
        if not file.exists():continue
        done=json.loads(file.read_text());assert run.helper.sha(folder/'baselines.npz')==done['sha256']
        with np.load(folder/'baselines.npz') as f:
            assert f['channels'].tolist()==channels
            arrays={k:f[k].copy() for k in run.MEASURES+['status','r_squared','error']};stages=f['stages'].copy()
        original=np.isfinite(arrays['C1']).all(1)&np.isin(stages,run.STAGES)
        for strict in [False,True]:records.extend(records_for(subject,arrays,stages,loading,strict))
        for stage in run.STAGES:
            requested=original&(stages==stage);fitted=arrays['status'][requested]==1
            r2=arrays['r_squared'][requested][fitted];error=arrays['error'][requested][fitted]
            row=dict(subject=subject,stage=stage,original_maps=int(requested.sum()),requested_channel_epochs=int(requested.sum()*63),
                     successful_fits=int(fitted.sum()),invalid_PSD=int((arrays['status'][requested]==2).sum()),
                     failed_fits=int((arrays['status'][requested]==3).sum()),
                     R2_median=float(np.median(r2)) if len(r2) else None,R2_P05=float(np.percentile(r2,5)) if len(r2) else None,
                     error_median=float(np.median(error)) if len(error) else None,error_P95=float(np.percentile(error,95)) if len(error) else None,
                     low_quality_successful=int(((arrays['status'][requested]==1)&((arrays['r_squared'][requested]<.9)|(arrays['error'][requested]>.1))).sum()),
                     primary_maps=int((common_mask(arrays,stages)&requested).sum()),strict_maps=int((common_mask(arrays,stages,True)&requested).sum()))
            diagnostics.append(row)
        complete.append(subject)
    if not complete:return
    for name,rows in [('Personen_Endpunkte.csv',records),('Fitguete_und_Retention.csv',diagnostics)]:
        with (run.OUT/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=dict(completed=complete,complete_cohort=len(complete)==28,groups={},paired_differences={})
    for selection in ['primary','strict']:
        summary['groups'][selection]={};summary['paired_differences'][selection]={}
        for group,people in source.items():
            if group not in ['development','confirmation']:continue
            selected=[r for r in records if r['selection']==selection and r['subject'] in people]
            summary['groups'][selection][group]={m:{k:describe([r[k] for r in selected if r['metric']==m]) for k in ['rho_NREM','W_minus_N3','scaled_W_minus_N3']} for m in run.MEASURES}
            paired={}
            for m in run.MEASURES[1:]:
                paired[m]={}
                for endpoint in ['rho_NREM','scaled_W_minus_N3']:
                    values=[]
                    for p in people:
                        rr={r['metric']:r for r in selected if r['subject']==p}
                        if all(k in rr and rr[k][endpoint] is not None for k in ['C1',m]):values.append(rr[m][endpoint]-rr['C1'][endpoint])
                    paired[m][endpoint]=describe(values)
            summary['paired_differences'][selection][group]=paired
    run.helper.savej(run.OUT/'Zusammenfassung.json',summary)
    print('Summarized',len(complete),'/28 nights; primary and strict selections.')

if __name__=='__main__':main()
