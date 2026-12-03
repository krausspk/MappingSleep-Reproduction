"""Audit the full reference cohort and create supplemental figures/tables.
Read-only with respect to the frozen calculations and the original figures.
"""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import run_reference as run

FINAL=run.OUT/'Final';FINAL.mkdir(exist_ok=True)
source=json.loads((run.helper.BASE/'08_BESTAETIGUNGSPROTOKOLL/Quellstand.json').read_text())
people=sorted(source['development']+source['confirmation'])
with np.load(run.helper.REFPATH) as f:
    channels=f['channels'].tolist();loading=f['loading'].copy();xyz=f['xyz'].copy()
wp=np.maximum(loading,0);wp/=wp.sum();wn=np.maximum(-loading,0);wn/=wn.sum()
server_summary=json.loads((run.OUT/'Zusammenfassung.json').read_text())
assert server_summary['complete_cohort'] and len(server_summary['completed'])==28
csv_rows=list(csv.DictReader((run.OUT/'Personen_Stadien.csv').open()))
rows={(r['subject'],r['variant']):r for r in csv_rows}
max_replay=0.;max_car_mean_sum=0.;details=[];spatial={};bases={};groups={}
code_hashes=set();projection=loading
for subject in people:
    folder=run.OUT/subject
    done=json.loads((folder/'complete.json').read_text())
    assert run.helper.sha(folder/'C1_variants.npz')==done['sha256']
    signature=done['signature'];code_hashes.add(signature['code'])
    assert signature['original']==run.helper.sha(run.helper.INPUT/subject/'C1_frozen.npz')
    assert signature['reference']==run.helper.sha(run.helper.REFPATH)
    assert signature['model']==run.helper.sha(run.helper.CONFIG/'PCA_model.pkl')
    assert signature['spectral_filter']==run.helper.sha(run.helper.CONFIG/'filter.npy')
    assert signature['protocol']==run.helper.sha(run.ROOT/'Protokoll.md')
    assert signature['reference_runner']==run.helper.sha(run.ROOT/'run_reference.py')
    if (folder/'checkpoint.json').exists():
        state=json.loads((folder/'checkpoint.json').read_text())
        for ch,digest in state['channels'].items():assert run.helper.sha(folder/(ch+'.npz'))==digest
    with np.load(folder/'C1_variants.npz') as f:
        assert f['channels'].tolist()==channels
        stage=f['stages'].copy();arrays={v:f[v].copy() for v in run.VARIANTS}
    with np.load(run.helper.INPUT/subject/'C1_frozen.npz') as original:
        order=[original['channels'].tolist().index(c) for c in channels]
        np.testing.assert_array_equal(arrays['original'],original['C1'][:,order])
    common=np.isin(stage,run.STAGES)
    for array in arrays.values():
        assert not np.any(np.isfinite(array)&~np.isfinite(arrays['original']))
        common&=np.isfinite(array).all(1)
    orig_good=np.isfinite(arrays['original']).all(1)&np.isin(stage,run.STAGES)
    rec=dict(subject=subject,original_maps=int(orig_good.sum()),common_maps=int(common.sum()))
    for s in run.STAGES:rec['n_'+s]=int((common&(stage==s)).sum())
    bases[subject]={}
    for variant,x in arrays.items():
        contrast=x@(wp-wn);row=rows[subject,variant]
        assert int(row['common_known_epochs'])==int(common.sum())
        for s in run.STAGES:
            take=common&(stage==s)
            assert int(row['n_'+s])==take.sum()
            if take.sum()>=30:np.testing.assert_allclose(float(row['D_'+s]),contrast[take].mean(),atol=1e-12)
        rank=np.array([{'W':0,'N1':1,'N2':2,'N3':3}.get(s,-1) for s in stage])
        nr=common&(rank>=0)
        rho=float(spearmanr(x[nr].mean(1),rank[nr]).statistic)
        np.testing.assert_allclose(rho,float(row['rho_NREM']),atol=1e-12)
        relative=x[common].copy();relative-=relative.mean(1,keepdims=True);relative-=relative.mean(0)
        lam,basis=np.linalg.eigh(relative.T@relative/len(relative))
        lam,basis=lam[::-1],basis[:,::-1]
        bases[subject][variant]=basis[:,0]
        expected=server_summary['PCA'][subject][variant]
        np.testing.assert_allclose(lam[:6]/lam.sum(),expected['variance_fraction'],atol=1e-10)
        np.testing.assert_allclose(np.abs(basis[:,:6].T@loading),expected['cosine_to_R1'],atol=1e-8)
    rec['reference_PC_cosine']=float(abs(bases[subject]['stored_night']@bases[subject]['car_night']))
    rec['normalization_PC_cosine']=float(abs(bases[subject]['stored_night']@bases[subject]['stored_balanced']))
    rec['CAR_normalization_PC_cosine']=float(abs(bases[subject]['car_night']@bases[subject]['car_balanced']))
    details.append(rec)
    car_means={v:[] for v in ['car_night','car_balanced']}
    for ch in channels:
        with np.load(folder/(ch+'.npz')) as f:
            max_replay=max(max_replay,float(f['replay_error']))
            for v in run.VARIANTS[1:]:assert np.isfinite(f[v+'_std']) and f[v+'_std']>0
            for v in car_means:car_means[v].append(float(f[v+'_mean']))
    max_car_mean_sum=max(max_car_mean_sum,*[abs(sum(v)) for v in car_means.values()])
assert max_replay<1e-7 and max_car_mean_sum<1e-12

def describe(x):
    x=np.array(x,float)
    rng=np.random.default_rng(20261201)
    ci=np.percentile(np.median(rng.choice(x,(10000,len(x))),axis=1),[2.5,97.5])
    return dict(n=len(x),median=float(np.median(x)),ci95=ci.tolist(),positive=int((x>0).sum()),negative=int((x<0).sum()))

paired={}
comparisons=[('stored_night','car_night'),('stored_night','stored_balanced'),('car_night','car_balanced')]
for group in ['development','confirmation']:
    paired[group]={}
    for a,b in comparisons:
        x=[float(rows[p,b]['W_minus_N3'])-float(rows[p,a]['W_minus_N3']) for p in source[group] if rows[p,a]['W_minus_N3'] and rows[p,b]['W_minus_N3']]
        paired[group][b+'_minus_'+a]=describe(x)
for key in ['reference_PC_cosine','normalization_PC_cosine','CAR_normalization_PC_cosine']:
    x=np.array([r[key] for r in details]);spatial[key]=dict(median=float(np.median(x)),minimum=float(x.min()),maximum=float(x.max()),at_least_08=int((x>=.8).sum()))
report=dict(nights=28,original_known_maps=sum(r['original_maps'] for r in details),
            common_known_maps=sum(r['common_maps'] for r in details),max_original_replay_error=max_replay,
            max_CAR_mean_sum_volts=max_car_mean_sum,helper_code_hashes=sorted(code_hashes),
            groups=server_summary['groups'],paired_changes=paired,spatial=spatial)
run.helper.savej(FINAL/'Verified_results.json',report)
with (FINAL/'Retention_and_spatial_similarity.csv').open('w',newline='',encoding='utf-8') as f:
    writer=csv.DictWriter(f,fieldnames=list(details[0]));writer.writeheader();writer.writerows(details)

plt.rcParams.update({'font.size':13,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
color={'original':'.55','stored_night':'#286da3','car_night':'#2b8a63','stored_balanced':'#8654a1','car_balanced':'#c57925'}
labels={'original':'Original analysis','stored_night':'As supplied / night','car_night':'Average / night','stored_balanced':'As supplied / balanced','car_balanced':'Average / balanced'}
short=['Original','Supplied\nnight','Average\nnight','Supplied\nbalanced','Average\nbalanced']
fig,axes=plt.subplots(2,2,figsize=(11,8),constrained_layout=True)
for p in people:
    axes[0,0].plot(range(5),[float(rows[p,v]['rho_NREM']) for v in run.VARIANTS],color='.7',lw=.6,alpha=.4)
for i,v in enumerate(run.VARIANTS):
    y=[float(rows[p,v]['rho_NREM']) for p in people]
    axes[0,0].scatter(np.full(len(y),i),y,color=color[v],s=13,zorder=3)
axes[0,0].set(xticks=range(5),xticklabels=short,ylabel='Spearman correlation with sleep stage',title='a  Sleep-stage relationship',ylim=(-1,-.45))
axes[0,0].tick_params(axis='x',labelsize=9)
for v in run.VARIANTS:
    means=[np.mean([float(rows[p,v]['D_'+s]) for p in people if rows[p,v]['D_'+s]]) for s in run.STAGES]
    axes[0,1].plot(range(5),means,'o-',color=color[v],label=labels[v],ms=4,lw=1.5)
axes[0,1].set(xticks=range(5),xticklabels=['W','N1','N2','N3','REM'],ylabel='Temporal minus frontal C1',title='b  Regional contrast by stage')
axes[0,1].legend(fontsize=10,frameon=False)
for group,c,m in [('development','#d47b20','^'),('confirmation','#2873ad','o')]:
    x=[];y=[]
    for p in source[group]:
        a,b=rows[p,'stored_night']['W_minus_N3'],rows[p,'car_night']['W_minus_N3']
        if a and b:x.append(float(a));y.append(float(b))
    axes[1,0].scatter(x,y,c=c,marker=m,s=30,label=group.capitalize())
axes[1,0].plot([-.5,3.8],[-.5,3.8],'--',color='.6',lw=1)
axes[1,0].axhline(0,color='.7',lw=.7)
axes[1,0].set(xlim=(-.5,3.8),ylim=(-.5,3.8),xlabel='W minus N3: supplied reference',ylabel='W minus N3: average reference',title='c  Reference comparison (same calibration)')
axes[1,0].set_aspect('equal',adjustable='box');axes[1,0].legend(fontsize=10,frameon=False)
for j,key in enumerate(['reference_PC_cosine','normalization_PC_cosine','CAR_normalization_PC_cosine']):
    values=np.array([r[key] for r in details])
    axes[1,1].scatter(j+np.linspace(-.15,.15,28),values,color=['#2b8a63','#8654a1','#c57925'][j],s=18,alpha=.8)
    axes[1,1].plot([j-.2,j+.2],[np.median(values)]*2,color='black',lw=2)
axes[1,1].set(xticks=range(3),xticklabels=['Reference','Balancing','Balancing\nafter average'],ylim=(0,1.04),ylabel='Absolute cosine between leading maps',title='d  Similarity of leading spatial patterns')
axes[1,1].tick_params(axis='x',labelsize=10)
for ext in ['png','pdf']:fig.savefig(FINAL/('SupFig12.'+ext),dpi=180)
plt.close(fig)

# Evenly sampled participant IDs, selected independently of the size of effects.
gallery=people[::4]
columns=['stored_night','car_night','stored_balanced','car_balanced']
aligned={}
for p in gallery:
    base=bases[p]['stored_night'].copy()
    if base@loading<0:base=-base
    aligned[p]={}
    for v in columns:
        x=bases[p][v].copy()
        if x@base<0:x=-x
        aligned[p][v]=x
limit=max(float(np.max(np.abs(x))) for p in gallery for x in aligned[p].values())
limit=float(np.ceil(limit*10)/10)
center=np.linalg.lstsq(np.column_stack([2*xyz,np.ones(len(xyz))]),(xyz**2).sum(axis=1),rcond=None)[0][:3]
relative=xyz-center
theta=np.arccos(np.clip(relative[:,2]/np.linalg.norm(relative,axis=1),-1,1))
pos=np.column_stack([-relative[:,1],relative[:,0]])*(theta/np.maximum(np.linalg.norm(relative[:,:2],axis=1),1e-9))[:,None]
pos/=np.linalg.norm(pos,axis=1).max()
assert pos[channels.index('Fp1'),1]>pos[channels.index('O1'),1]
assert pos[channels.index('T7'),0]<pos[channels.index('T8'),0]
fig,axes=plt.subplots(len(gallery),4,figsize=(9,14),constrained_layout=True)
image=None
for i,p in enumerate(gallery):
    for j,v in enumerate(columns):
        ax=axes[i,j]
        image,_=run.helper.mne.viz.plot_topomap(aligned[p][v],pos,axes=ax,show=False,contours=0,
                                              cmap='PRGn',vlim=(-limit,limit),sensors=True,extrapolate='head',sphere=(0,0,0,1.05))
        ax.set_title(p[-2:]+(('\n'+labels[v]) if i==0 else ''),fontsize=10)
fig.colorbar(image,ax=axes.ravel().tolist(),orientation='horizontal',fraction=.02,pad=.01,label='Unit-norm spatial loading')
for ext in ['png','pdf']:fig.savefig(FINAL/('SupFig13.'+ext),dpi=180)
plt.close(fig)
run.helper.savej(FINAL/'Gallery_selection.json',dict(subjects=gallery,rule='Every fourth ID in the sorted 28-person list; no outcome-based selection.',
                         sign='Baseline aligned to fixed R1; other variants aligned to baseline within participant.',color_limit=limit))
print('Validated all 28 nights and model/protocol hashes; created Figures S12/S13 and numeric audit tables.')
