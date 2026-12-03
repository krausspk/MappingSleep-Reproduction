"""Validate complete outputs and create publication figures and audit tables.
Does not refit ICA, change masks, select parameters, or modify original figures.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
import csv
import hashlib
import json
import pickle
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import run_ica as run

FINAL=run.OUT/'Final'
FINAL.mkdir(exist_ok=True)
summary=json.loads((run.OUT/'Zusammenfassung.json').read_text())
assert summary['complete_cohort'] and len(summary['completed'])==28
source=json.loads((run.BASE/'08_BESTAETIGUNGSPROTOKOLL/Quellstand.json').read_text())
people=sorted(summary['completed'])
with np.load(run.REFPATH) as f:
    channels=f['channels'].tolist();loading=f['loading'].copy()
wp=np.maximum(loading,0);wp/=wp.sum()
wn=np.maximum(-loading,0);wn/=wn.sum()
rows=list(csv.DictReader((run.OUT/'Personen_Stadien.csv').open()))
lookup={(r['subject'],r['variant']):r for r in rows}
retention=[];component_info={};max_error=0.;max_projection=0.

for subject in people:
    folder=run.OUT/subject
    completed=json.loads((folder/'complete.json').read_text())
    assert run.sha(folder/'clean_C1.npz')==completed['sha256']
    checkpoint=json.loads((folder/'checkpoint.json').read_text())
    assert run.sha(folder/'ica.pkl')==checkpoint['ica_sha']
    comp=json.loads((folder/'components.json').read_text())
    assert comp['converged'] and not set(comp['train'])&set(comp['validation'])
    component_info[subject]=comp
    max_projection=max(max_projection,max(comp['projection_errors'].values()))
    with np.load(folder/'clean_C1.npz') as data:
        assert data['channels'].tolist()==channels
        original=data['original'].copy();stage=data['stages'].copy()
        with np.load(run.INPUT/subject/'C1_frozen.npz') as saved:
            order=[saved['channels'].tolist().index(c) for c in channels]
            np.testing.assert_array_equal(original,saved['C1'][:,order])
        known=np.isin(stage,run.STAGES)
        common=known.copy()
        for variant in ['original']+run.VARIANTS:
            values=data[variant]
            assert not np.any(np.isfinite(values)&~np.isfinite(original))
            common&=np.isfinite(values).all(1)
        record=dict(subject=subject,components=comp['n_components'],EOG=len(comp['excluded']['eog']),
                    muscle=len(comp['excluded']['muscle']),joint=len(comp['excluded']['joint']),
                    original_maps=int((known&np.isfinite(original).all(1)).sum()),common_maps=int(common.sum()))
        for s in run.STAGES:record['n_'+s]=int((common&(stage==s)).sum())
        retention.append(record)
        for variant in ['original']+run.VARIANTS:
            contrast=data[variant]@(wp-wn)
            row=lookup[subject,variant]
            assert int(row['common_epochs'])==int(common.sum())
            for s in run.STAGES:
                take=common&(stage==s)
                assert int(row['n_'+s])==int(take.sum())
                if take.sum()>=30:
                    np.testing.assert_allclose(float(row['D_'+s]),contrast[take].mean(),atol=1e-12)
    for channel in channels:
        dest=folder/(channel+'.npz')
        assert run.sha(dest)==checkpoint['channels'][channel]
        with np.load(dest) as f:max_error=max(max_error,float(f['replay_error']))

assert max_error<1e-7 and max_projection<1e-10
for filename,records in [('ICA_retention_and_components.csv',retention)]:
    with (FINAL/filename).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)

diagnostic={}
for mode in run.MODES:
    diagnostic[mode]={}
    for key in ['eog_abs_corr_median','eeg_20_45_power','chin_energy_abs_corr_median']:
        before=np.array([summary['diagnostics'][s]['original'][key] for s in people])
        after=np.array([summary['diagnostics'][s][mode][key] for s in people])
        diagnostic[mode][key]=dict(n=28,before_median=float(np.median(before)),after_median=float(np.median(after)),
            lower=int((after<before).sum()),equal=int((after==before).sum()),higher=int((after>before).sum()),
            median_ratio=float(np.median(after/before)),min_ratio=float(np.min(after/before)),max_ratio=float(np.max(after/before)))
report=dict(nights=28,maximum_original_replay_error=max_error,maximum_projection_error=max_projection,
            original_known_maps=sum(r['original_maps'] for r in retention),
            common_known_maps=sum(r['common_maps'] for r in retention),diagnostic=diagnostic,
            endpoint_tables=summary['groups'],
            note='Post-review descriptive sensitivity; all variants retained; reduction is not an artifact fraction.')
run.savej(FINAL/'Verified_results.json',report)

plt.rcParams.update({'font.size':14,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
colors={'original':'#222222','eog':'#276da8','muscle':'#bb6518','joint':'#268061'}
labels={'original':'Original','eog':'Ocular ICs removed','muscle':'Muscle ICs removed','joint':'Both removed'}
fig,axes=plt.subplots(2,2,figsize=(11,8),constrained_layout=True)
for col,norm in enumerate(['fixedstd','restd']):
    ax=axes[0,col]
    for mode in ['original']+run.MODES:
        variant=mode if mode=='original' else mode+'_'+norm
        means=[];lo=[];hi=[]
        for s in run.STAGES:
            values=np.array([float(lookup[p,variant]['D_'+s]) for p in people if lookup[p,variant]['D_'+s]])
            rng=np.random.default_rng(20261201)
            ci=np.percentile(np.mean(rng.choice(values,(10000,len(values))),axis=1),[2.5,97.5])
            means.append(values.mean());lo.append(ci[0]);hi.append(ci[1])
        ax.plot(range(5),means,'o-',color=colors[mode],label=labels[mode],lw=1.6,ms=4)
        ax.fill_between(range(5),lo,hi,color=colors[mode],alpha=.09,lw=0)
    ax.set(xticks=range(5),xticklabels=['W','N1','N2','N3','REM'],ylabel='Temporal minus frontal C1',
           title=('a  Original voltage normalization' if col==0 else 'b  Recomputed voltage normalization'))
    ax.axhline(0,color='.65',lw=.8)
    if col==0:ax.legend(fontsize=12,frameon=False)
    ax=axes[1,col]
    variant='joint_'+norm
    points=[]
    for group,color,marker,label in [('development','#d47b20','^','Development (n = 6)'),('confirmation','#2873ad','o','Confirmation (n = 19)')]:
        x=[];y=[]
        for p in source[group]:
            a,b=lookup[p,'original']['W_minus_N3'],lookup[p,variant]['W_minus_N3']
            if a and b:x.append(float(a));y.append(float(b))
        ax.scatter(x,y,c=color,marker=marker,s=31,label=label,edgecolors='white',linewidths=.4)
        points.extend(x+y)
    lower=min(-.5,min(points)-.1);upper=max(points)+.2
    ax.plot([lower,upper],[lower,upper],'--',color='.6',lw=1,label='Unchanged')
    ax.axhline(0,color='.7',lw=.7);ax.axvline(0,color='.7',lw=.7)
    ax.set(xlim=(lower,upper),ylim=(lower,upper),xlabel='W minus N3 contrast before ICA',
           ylabel='W minus N3 contrast after joint ICA',title=('c  Original normalization' if col==0 else 'd  Recomputed normalization'))
    ax.set_aspect('equal',adjustable='box')
    if col==0:ax.legend(fontsize=12,frameon=False,loc='upper left')
for ext in ['pdf','png']:fig.savefig(FINAL/('SupFig10.'+ext),dpi=180)
plt.close(fig)

fig,axes=plt.subplots(1,3,figsize=(11,3.8),constrained_layout=True)
for j,key in [(0,'eog_abs_corr_median'),(2,'chin_energy_abs_corr_median')]:
    ax=axes[j]
    for group,color,marker in [('development','#d47b20','^'),('confirmation','#2873ad','o')]:
        x=[summary['diagnostics'][p]['original'][key] for p in source[group]]
        y=[summary['diagnostics'][p]['joint'][key] for p in source[group]]
        ax.scatter(x,y,c=color,marker=marker,s=27,edgecolors='white',linewidths=.4)
    ax.plot([0,1],[0,1],'--',color='.6',lw=1)
    ax.set(xlim=(0,1),ylim=(0,1),xlabel='Before ICA',ylabel='After joint ICA')
    ax.set_aspect('equal',adjustable='box')
axes[0].set_title('a  EEG–EOG correlation',fontsize=12)
axes[2].set_title('c  EEG–chin EMG energy correlation',fontsize=12)
ax=axes[1]
for i,mode in enumerate(run.MODES):
    ratio=np.array([summary['diagnostics'][p][mode]['eeg_20_45_power']/summary['diagnostics'][p]['original']['eeg_20_45_power'] for p in people])
    jitter=np.linspace(-.16,.16,len(ratio))
    ax.scatter(i+jitter,ratio,c=colors[mode],s=18,alpha=.7)
    ax.plot([i-.22,i+.22],[np.median(ratio)]*2,color='black',lw=2)
ax.axhline(1,color='.6',ls='--',lw=1)
ax.set(yscale='log',xticks=range(3),xticklabels=['Ocular','Muscle','Joint'],ylabel='After / before EEG power (20–45 Hz)',title='b  High-frequency power ratio')
ax.set_yticks([.25,.5,1,2,5]);ax.set_yticklabels(['0.25','0.5','1','2','5'])
ax.set_title('b  High-frequency power ratio',fontsize=12)
for ext in ['pdf','png']:fig.savefig(FINAL/('SupFig11.'+ext),dpi=180)
plt.close(fig)

# Additional descriptive checks on the already selected illustrative sequences.
sequences=[]
for subject,start,stage in [('EPCTL14',544,'N3'),('EPCTL14',461,'N2'),('EPCTL27',782,'REM')]:
    with np.load(run.OUT/subject/'clean_C1.npz') as f:
        x=f['original'][start:start+20];x=x-x.mean(1,keepdims=True)
        for variant in ['joint_fixedstd','joint_restd']:
            y=f[variant][start:start+20];good=np.isfinite(y).all(1)
            y=y[good]-y[good].mean(1,keepdims=True)
            spread=lambda a:float(np.median(np.percentile(a,90,axis=1)-np.percentile(a,10,axis=1)))
            sequences.append(dict(subject=subject,stage=stage,start_epoch=start,variant=variant,complete_maps=int(good.sum()),
                original_spread=spread(x[good]),clean_spread=spread(y),
                map_correlation=float(np.corrcoef(x[good].ravel(),y.ravel())[0,1])))
run.savej(FINAL/'Illustrative_sequences.json',sequences)

# Selection-only QA: strongest ocular and muscle scores, no C1-based choice.
for batch_start in [0,14]:
    fig,axes=plt.subplots(7,4,figsize=(10,15))
    for k,subject in enumerate(people[batch_start:batch_start+14]):
        with (run.OUT/subject/'ica.pkl').open('rb') as f:payload=pickle.load(f)
        ica=payload['ica'];c=component_info[subject]
        ec=np.max(np.abs(np.array(c['eog_correlations'])),axis=1);ms=np.array(c['muscle_scores'])
        for j,(index,title) in enumerate([(int(np.argmax(ec)),'max EOG score'),(int(np.argmax(ms)),'max muscle score')]):
            ax=axes[k//2,(k%2)*2+j]
            run.mne.viz.plot_topomap(ica.get_components()[:,index],ica.info,axes=ax,show=False,contours=0)
            flag=index in c['excluded']['eog' if j==0 else 'muscle']
            ax.set_title(f'{subject[-2:]} / IC {index}\n{title} / '+('removed' if flag else 'retained'),fontsize=7)
    fig.tight_layout()
    fig.savefig(FINAL/f'QA_component_examples_{batch_start//14+1}.png',dpi=140)
    plt.close(fig)

manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in FINAL.iterdir() if p.is_file() and p.name!='SHA256.json'}
run.savej(FINAL/'SHA256.json',manifest)
print('Verified all 28 nights, common masks, 1764 channel checkpoints, stage means and PCA projection errors.')
print('Publication figures and audit outputs:',FINAL)
