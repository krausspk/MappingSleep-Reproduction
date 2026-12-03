"""Matched-data descriptive reports; never replaces original paper figures."""
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import run_reference as run


def describe(values):
    x=np.array([v for v in values if v is not None and np.isfinite(v)])
    if not len(x):
        return dict(n=0,median=None,ci95=None,positive=0)
    ci=None
    if len(x)>=5:
        rng=np.random.default_rng(20261201)
        ci=np.percentile(np.median(rng.choice(x,(10000,len(x))),axis=1),[2.5,97.5]).tolist()
    return dict(n=len(x),median=float(np.median(x)),ci95=ci,positive=int((x>0).sum()))


def main():
    source=json.loads((run.helper.BASE/'08_BESTAETIGUNGSPROTOKOLL/Quellstand.json').read_text())
    with np.load(run.helper.REFPATH) as f:
        loading=f['loading'].copy();channels=f['channels'].tolist()
    wp=np.maximum(loading,0);wp/=wp.sum()
    wn=np.maximum(-loading,0);wn/=wn.sum()
    rows=[];pca={};normrows=[]
    people=[]
    for subject in source['development']+source['confirmation']:
        folder=run.OUT/subject
        if not (folder/'complete.json').exists():
            continue
        done=json.loads((folder/'complete.json').read_text())
        assert run.helper.sha(folder/'C1_variants.npz')==done['sha256']
        with np.load(folder/'C1_variants.npz') as f:
            arrays={v:f[v].copy() for v in run.VARIANTS};stages=f['stages'].copy()
        common=np.isin(stages,run.STAGES)
        for array in arrays.values():
            common&=np.isfinite(array).all(1)
        pca[subject]={}
        for variant,array in arrays.items():
            contrast=array@(wp-wn)
            record=dict(subject=subject,variant=variant,common_known_epochs=int(common.sum()),
                        original_complete=int((np.isfinite(arrays['original']).all(1)&np.isin(stages,run.STAGES)).sum()))
            for stage in run.STAGES:
                take=common&(stages==stage)
                record['n_'+stage]=int(take.sum())
                record['D_'+stage]=float(contrast[take].mean()) if take.sum()>=30 else None
            record['W_minus_N3']=record['D_W']-record['D_N3'] if record['D_W'] is not None and record['D_N3'] is not None else None
            rank=np.array([{'W':0,'N1':1,'N2':2,'N3':3}.get(s,-1) for s in stages])
            take=common&(rank>=0)
            record['rho_NREM']=float(spearmanr(array[take].mean(1),rank[take]).statistic) if take.sum()>=30 and np.unique(rank[take]).size>=2 else None
            rows.append(record)
            x=array[common].copy()
            if len(x)>=2:
                x-=x.mean(1,keepdims=True)
                x-=x.mean(0)
                cov=x.T@x/len(x)
                vals,basis=np.linalg.eigh(cov)
                vals,basis=vals[::-1],basis[:,::-1]
                frac=vals[:6]/vals.sum()
                cos=np.abs(basis[:,:6].T@loading)
                pca[subject][variant]=dict(variance_fraction=frac.tolist(),cosine_to_R1=cos.tolist())
        for name in channels:
            with np.load(folder/(name+'.npz')) as f:
                normrows.append(dict(subject=subject,channel=name,
                                     **{k:float(f[k]) for k in f.files if k.endswith(('_mean','_std'))}))
        people.append(subject)
    if not rows:
        return
    for filename,records in [('Personen_Stadien.csv',rows),('Normierungsparameter.csv',normrows)]:
        with (run.OUT/filename).open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    result=dict(completed=people,complete_cohort=len(people)==28,groups={},PCA=pca)
    for group,grouppeople in [('development',source['development']),('confirmation',source['confirmation'])]:
        result['groups'][group]={}
        for v in run.VARIANTS:
            selected=[r for r in rows if r['subject'] in grouppeople and r['variant']==v]
            result['groups'][group][v]={k:describe([r[k] for r in selected]) for k in ['W_minus_N3','rho_NREM']+['D_'+s for s in run.STAGES]}
    contrasts={}
    for a,b in [('stored_night','car_night'),('stored_night','stored_balanced'),('car_night','car_balanced')]:
        first={r['subject']:r for r in rows if r['variant']==a}
        contrasts[b+'_minus_'+a]=describe([r['W_minus_N3']-first[r['subject']]['W_minus_N3'] for r in rows
            if r['variant']==b and r['W_minus_N3'] is not None and first[r['subject']]['W_minus_N3'] is not None])
    result['paired_changes_all']=contrasts
    run.helper.savej(run.OUT/'Zusammenfassung.json',result)
    lines=['# Referenz- und Normierungskontrolle: Zwischenstand','',f'Vollstaendig berechnet: {len(people)}/28 Naechte. Kein neuer konfirmatorischer Test.','',
           'Gemeinsame vollstaendige Epochen aller fuenf Varianten; feste spektrale Eichung und feste regionale R1-Gewichte. Mindestens 30 Epochen je Stadium.','']
    for group in ['development','confirmation']:
        lines+=['## '+group,'','| Variante | W-minus-N3: n | positiv | Median | 95%-Intervall |','|---|---:|---:|---:|---|']
        for v in run.VARIANTS:
            d=result['groups'][group][v]['W_minus_N3']
            lines.append(f"| {v} | {d['n']} | {d['positive']} | {d['median']} | {d['ci95']} |")
        lines.append('')
    lines+=['## Grenzen','',
            'stored_night ist die Kontrolle fuer die geaenderte Normierungsmaske; nur der Vergleich mit car_night isoliert den Referenzwechsel bei gleicher Maske. stored_balanced verwendet dieselbe EEG-Referenz und gleiche N2/N3-Gewichte. Eine verbleibende Referenz-/Normierungsabhaengigkeit ist als Befund zu berichten. Keine Variante wird anhand von p-Werten gewaehlt.','',
            'Die globale EEG-Durchschnittsreferenz vor FFT ist nicht das spaetere Abziehen des globalen C1. C1 ist kein direktes Mass absoluter Slow-Wave-Power. Die N2/N3-Eichung benutzt Labels und ist eine diagnostische Zusatzanalyse.']
    (run.OUT/'Bericht.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    fig,axes=plt.subplots(1,3,figsize=(14,4.4),constrained_layout=True)
    for i,v in enumerate(run.VARIANTS):
        selected=[r for r in rows if r['variant']==v]
        means=[np.mean([r['D_'+s] for r in selected if r['D_'+s] is not None]) if any(r['D_'+s] is not None for r in selected) else np.nan for s in run.STAGES]
        axes[0].plot(range(5),means,'o-',label=v)
        endpoint=[r['W_minus_N3'] for r in selected if r['W_minus_N3'] is not None]
        axes[1].scatter(np.full(len(endpoint),i),endpoint,s=18)
        if endpoint:
            axes[1].plot([i-.2,i+.2],[np.median(endpoint)]*2,color='black')
        cosine=[pca[s][v]['cosine_to_R1'][0] for s in people if v in pca[s]]
        axes[2].scatter(np.full(len(cosine),i),cosine,s=18)
    for s in people:
        values=[next(r for r in rows if r['subject']==s and r['variant']==v)['W_minus_N3'] for v in run.VARIANTS]
        axes[1].plot(range(5),[np.nan if x is None else x for x in values],color='gray',alpha=.4,lw=.7)
    axes[0].set(xticks=range(5),xticklabels=['W','N1','N2','N3','REM'],ylabel='Temporal minus frontal C1',title='Stage contrast: matched epochs')
    axes[0].legend(fontsize=7)
    axes[1].set(ylabel='W minus N3 regional endpoint',title='Individual nights; paired variants')
    axes[1].axhline(0,color='gray',lw=.8)
    axes[2].set(ylabel='Absolute cosine to fixed development R1',title='Leading relative spatial PC only',ylim=(0,1))
    for ax in axes[1:]:
        ax.set_xticks(range(5));ax.set_xticklabels(run.VARIANTS,rotation=35,ha='right',fontsize=8)
    fig.suptitle(f'Reference and normalization sensitivity: {len(people)}/28 nights completed')
    for ext in ['png','pdf']:
        fig.savefig(run.OUT/('01_Reference_Normalization.'+ext),dpi=160)
    plt.close(fig)


if __name__=='__main__':
    main()
