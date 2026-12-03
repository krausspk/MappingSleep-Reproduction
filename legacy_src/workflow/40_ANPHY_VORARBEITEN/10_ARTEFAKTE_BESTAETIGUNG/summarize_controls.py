"""Report all predeclared sensitivities; no replacement of primary findings."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import run_controls as run

ROOT,OUT,analysis=run.ROOT,run.OUT,run.analysis
VARIANTS=['original']+run.VARIANTS

def number(x):return None if x is None or not np.isfinite(x) else float(x)

def clean_json(value):
    if isinstance(value,dict):return {k:clean_json(v) for k,v in value.items()}
    if isinstance(value,list):return [clean_json(v) for v in value]
    if isinstance(value,(float,np.floating)):return number(value)
    if isinstance(value,(int,np.integer)):return int(value)
    return value

def describe(values):
    v=np.array([x for x in values if x is not None],float)
    return dict(n=len(v),negative=int((v<0).sum()),positive=int((v>0).sum()),median=float(np.median(v)) if len(v) else None)

def main():
    source=analysis.read_json(analysis.PROTOCOL/'Quellstand.json')
    ref=analysis.reference();wp,wn=analysis.weights(ref['loading']);w=wp-wn
    people={};pcamaps={v:[] for v in VARIANTS};rows={v:[] for v in VARIANTS}
    for subject in source['confirmation']:
        folder=OUT/subject
        finish=analysis.read_json(folder/'complete.json')
        assert finish['sha256']==run.batch.sha(folder/'clean_C1.npz')
        with np.load(folder/'clean_C1.npz') as f:
            arrays={v:f[v].copy() for v in VARIANTS};stages=f['stages'].copy()
        with np.load(folder/'auxiliary.npz') as f:aux={k:f[k].copy() for k in f.files}
        common=np.logical_and.reduce([np.isfinite(x).all(axis=1) for x in arrays.values()])&np.isin(stages,analysis.STAGES)
        original=arrays['original'];g=original.mean(axis=1);d=original@w
        ogood=np.isfinite(original).all(axis=1)&np.isin(stages,analysis.STAGES)
        agood=(aux['EOG_clip']<.001)&(aux['EMG_clip']<.001)
        with np.load(analysis.ROOT/'Bestaetigung'/(subject+'.npz')) as f:pairs=f['pairs'].copy()
        retained=pairs[common[pairs[:,0]]&common[pairs[:,1]]]
        stats=dict(original_complete=int(ogood.sum()),common_complete=int(common.sum()),original_pairs=len(pairs),common_pairs=len(retained),variants={},quiet={},auxiliary={})
        for mode in ['difference','individual']:
            names=['EOG_RMS','EMG_RMS'] if mode=='difference' else ['EOG_individual_RMS','EMG_individual_RMS']
            valid=ogood&agood
            # Existing function reports NaN when no useful test folds; keep missing explicitly.
            if valid.sum()>=120:
                stats['auxiliary'][mode]=clean_json(run.block_models(g,d,stages,[aux[k] for k in names],valid))
            else:stats['auxiliary'][mode]=None
        n2=ogood&agood&(stages=='N2')
        if n2.sum()>=30:stats['N2_partial_rank']=clean_json(run.partial_rank(g[n2],d[n2],aux['EOG_RMS'][n2],aux['EMG_RMS'][n2]))
        for q in [.5,.75]:
            for marker in ['EOG','EMG','both']:
                selected=np.ones(len(pairs),bool)
                for prefix in (['EOG','EMG'] if marker=='both' else [marker]):
                    activity=aux[prefix+'_individual_RMS']
                    threshold=float(np.quantile(activity[n2],q)) if n2.any() else -np.inf
                    selected&=(activity[pairs[:,0]]<=threshold)&(activity[pairs[:,1]]<=threshold)
                selected&=agood[pairs[:,0]]&agood[pairs[:,1]]
                pp=pairs[selected];change=d[pp[:,1]]-d[pp[:,0]]
                stats['quiet'][marker+'_'+str(q)]=dict(pairs=len(pp),median_change=float(np.median(change)) if len(pp)>=15 else None,
                    raw_median_for_small_n=float(np.median(change)) if len(pp) else None)
        for v,x in arrays.items():
            xx=x.copy();xx[~common]=np.nan
            rec,details=analysis.analyze_person(xx,stages,ref['loading'])
            y=x@w;changes=y[retained[:,1]]-y[retained[:,0]]
            rec['fixed_pair_change']=float(np.median(changes)) if len(retained)>=15 else None
            rec['fixed_pair_count']=len(retained)
            stats['variants'][v]=rec;rows[v].append(rec)
            pcamaps[v].append(details['relative_maps'])
        checks=[np.load(folder/(n+'.npz')) for n in ref['channels']]
        stats['max_replay_error']=max(float(f['C1_error']) for f in checks)
        stats['min_training_epochs']=min(int(f['training_epochs']) for f in checks)
        for f in checks:f.close()
        people[subject]=stats
    result=dict(subjects=source['confirmation'],people=people,variants={},quiet={},auxiliary={},PCA={},
                interpretation='post-primary sensitivity; fixed R1; no validated artifact-free EEG')
    for v in VARIANTS:
        result['variants'][v]={key:describe([r[key] for r in rows[v]]) for key in ['label_rho','contrast_W_minus_N3','fixed_pair_change','N2_late_minus_early']}
        model=analysis.weighted_pca(pcamaps[v])
        if model is not None:
            np.savez(OUT/(v+'_relative_PCA.npz'),**model)
            result['PCA'][v]=dict(variance=model['variance_fraction'][:6].tolist(),cosines=np.abs(model['basis'][:,:6].T@ref['loading']).tolist())
    for q in [.5,.75]:
        for marker in ['EOG','EMG','both']:
            key=marker+'_'+str(q)
            result['quiet'][key]=describe([p['quiet'][key]['median_change'] for p in people.values()])
            result['quiet'][key]['total_pairs']=sum(p['quiet'][key]['pairs'] for p in people.values())
    for mode in ['difference','individual']:
        result['auxiliary'][mode]={key:describe([p['auxiliary'][mode][key] for p in people.values() if p['auxiliary'][mode] is not None]) for key in ['EOG_test_error_reduction','EMG_test_error_reduction','joint_test_error_reduction']}
    result=clean_json(result);run.batch.save_json(OUT/'Sensitivitaeten.json',result)
    fig,axes=plt.subplots(1,3,figsize=(14,5),constrained_layout=True)
    for i,v in enumerate(VARIANTS):
        for ax,key in zip(axes,['contrast_W_minus_N3','fixed_pair_change','N2_late_minus_early']):
            values=[r[key] for r in rows[v] if r[key] is not None]
            ax.scatter(np.full(len(values),i),values,alpha=.6,s=20)
            if values:ax.plot([i-.2,i+.2],[np.median(values)]*2,color='darkred',lw=3)
    for ax,title in zip(axes,['W minus N3, gemeinsamer Maskensatz','N2: unveraenderte Originalpaare','N2: erneut gepaart nach bereinigtem C1']):
        ax.axhline(0,color='gray',lw=1);ax.set_title(title,fontsize=10);ax.set_xticks(range(5));ax.set_xticklabels(VARIANTS,rotation=30,ha='right',fontsize=8);ax.set_ylabel('Fester R1-Kontrast (C1)')
    fig.savefig(OUT/'01_Kontrast_Sensitivitaeten.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for v in VARIANTS:
        means=[np.mean([r['stage_D_means'][s] for r in rows[v] if r['stage_D_means'][s] is not None]) if any(r['stage_D_means'][s] is not None for r in rows[v]) else np.nan for s in analysis.STAGES]
        axes[0].plot(range(5),means,'o-',label=v)
        if v in result['PCA']:axes[1].plot(range(1,7),result['PCA'][v]['cosines'],'o-',label=v)
    axes[0].set_xticks(range(5));axes[0].set_xticklabels(analysis.STAGES);axes[0].set(title='Stadienkontrast, Personen gleich gewichtet',ylabel='C1-Kontrast')
    axes[1].set(title='Alle sechs PCA-Muster gegen festes R1',xlabel='Rang',ylabel='Absoluter Kosinus',ylim=(0,1));axes[1].legend(fontsize=7)
    fig.savefig(OUT/'02_Stadien_und_PCA.png',dpi=160);plt.close(fig)
    lines=['# EOG-/EMG-Sensitivitäten: 21 Bestätigungspersonen','',
        'Alle Varianten auf gemeinsamen gültigen vollständigen Karten; ursprüngliches R1 unverändert. Zusätzliche Sensitivitäten nach Hauptauswertung, keine Artefaktfreiheits-Garantie.','',
        '| Variante | W/N3: n, positiv, Median | Originalpaare: n, negativ, Median | Neue Paarung: n, negativ, Median |','|---|---|---|---|']
    for v in VARIANTS:
        pieces=[v]
        for key,sign in [('contrast_W_minus_N3','positive'),('fixed_pair_change','negative'),('N2_late_minus_early','negative')]:
            s=result['variants'][v][key];pieces.append(str(s['n'])+', '+str(s[sign])+', '+('fehlend' if s['median'] is None else format(s['median'],'.5g')))
        lines.append('| '+' | '.join(pieces)+' |')
    lines+=['','Ruhige Originalpaare (>=15 Paare pro Person):','']
    for k,s in result['quiet'].items():lines.append('- '+k+': '+str(s))
    lines+=['','Hilfskanal-Fehlerreduktionen (nicht Artefaktanteile):','',str(result['auxiliary']),'','PCA-Ähnlichkeiten aller ersten sechs Komponenten:','',str(result['PCA'])]
    (OUT/'Bericht.md').write_text('\n'.join(lines),encoding='utf-8')
    run.batch.save_json(OUT/'complete.json',dict(subjects=source['confirmation'],result_sha256=run.batch.sha(OUT/'Sensitivitaeten.json')))
    print('Sensitivitaetsbericht fertig:',OUT/'Bericht.md',flush=True)

if __name__=='__main__':main()
