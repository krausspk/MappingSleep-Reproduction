"""Local numerical review and publication plots; imported server results stay intact."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import run_baselines as run

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'Review';OUT.mkdir(exist_ok=True)
source=json.loads((run.helper.BASE/'08_BESTAETIGUNGSPROTOKOLL/Quellstand.json').read_text())
people=sorted(source['development']+source['confirmation'])
with np.load(run.helper.REFPATH) as f:loading=f['loading'].copy();channels=f['channels'].tolist()
wp=np.maximum(loading,0);wp/=wp.sum();wn=np.maximum(-loading,0);wn/=wn.sum()
records=list(csv.DictReader((run.OUT/'Personen_Endpunkte.csv').open()))
rows={(r['subject'],r['selection'],r['metric']):r for r in records}
port=json.loads((ROOT.parent/'02_RESEARCH_SERVER/port_verification.json').read_text())
assert run.helper.sha(Path(run.helper.__file__))==port['original_code']
detail=[];failed=[];max_replay=0.;all_original=all_primary=all_strict=0
for p in people:
    folder=run.OUT/p;done=json.loads((folder/'complete.json').read_text());sig=done['signature']
    assert sig['code']==run.helper.sha(Path(run.__file__)) and sig['protocol']==run.helper.sha(ROOT/'Protokoll.md')
    assert sig['helper']==port['server_code'] and sig['batch']==run.helper.sha(Path(run.helper.batch.__file__))
    assert sig['model']==run.helper.sha(run.helper.CONFIG/'PCA_model.pkl')
    assert sig['filter']==run.helper.sha(run.helper.CONFIG/'filter.npy') and sig['reference']==run.helper.sha(run.helper.REFPATH)
    assert sig['original']==run.helper.sha(run.helper.INPUT/p/'C1_frozen.npz')
    assert done['sha256']==run.helper.sha(folder/'baselines.npz')
    with np.load(folder/'baselines.npz') as f:arrays={k:f[k].copy() for k in f.files}
    stage=arrays['stages'];assert arrays['channels'].tolist()==channels
    with np.load(run.helper.INPUT/p/'C1_frozen.npz') as f:
        order=[f['channels'].tolist().index(c) for c in channels]
        np.testing.assert_array_equal(arrays['C1'],f['C1'][:,order]);np.testing.assert_array_equal(stage,f['stages'])
    original=np.isfinite(arrays['C1']).all(1)&np.isin(stage,run.STAGES)
    assert np.all(arrays['status'][original]>0) and np.all(arrays['status'][~original]==0)
    common=original.copy()
    for metric in run.MEASURES:common &= np.isfinite(arrays[metric]).all(1)
    common &= (arrays['status']==1).all(1)
    strict=common&((arrays['r_squared']>=.9)&(arrays['error']<=.1)).all(1)
    all_original+=int(original.sum());all_primary+=int(common.sum());all_strict+=int(strict.sum())
    rank=np.array([{'W':0,'N1':1,'N2':2,'N3':3}.get(s,-1) for s in stage])
    for selection,mask in [('primary',common),('strict',strict)]:
        nr=mask&(rank>=0)
        for metric in run.MEASURES:
            row=rows[p,selection,metric];x=arrays[metric]
            assert int(row['common_maps'])==mask.sum()
            if nr.sum()>=30 and np.unique(rank[nr]).size>=2:
                rho=spearmanr(x[nr].mean(1),rank[nr]).statistic
                np.testing.assert_allclose(float(row['rho_NREM']),rho,atol=1e-12)
            else:assert row['rho_NREM']==''
            d=x@wp-x@wn
            takew=mask&(stage=='W');taken=mask&(stage=='N3')
            if min(takew.sum(),taken.sum())>=30:
                delta=float(d[takew].mean()-d[taken].mean());sd=float(x[mask].std())
                np.testing.assert_allclose(float(row['W_minus_N3']),delta,atol=1e-12)
                np.testing.assert_allclose(float(row['scaled_W_minus_N3']),delta/sd,atol=1e-12)
            else:assert row['W_minus_N3']=='' and row['scaled_W_minus_N3']==''
    state=json.loads((folder/'checkpoint.json').read_text())
    for i,c in enumerate(channels):
        assert run.helper.sha(folder/(c+'.npz'))==state['channels'][c]
        with np.load(folder/(c+'.npz')) as f:
            max_replay=max(max_replay,float(f['replay_error']))
            np.testing.assert_allclose(arrays['neg_exponent'][:,i],-f['exponent'],atol=0,equal_nan=True)
            np.testing.assert_allclose(arrays['neg_log_delta_beta'][:,i],f['neg_log_delta_beta'],atol=0,equal_nan=True)
            np.testing.assert_allclose(f['neg_log_delta_beta'][original],-np.log(f['delta_power'][original]/f['beta_power'][original]),atol=1e-12)
            for epoch in np.flatnonzero(f['status']==3):failed.append(dict(subject=p,channel=c,epoch=int(epoch),stage=str(stage[epoch])))
    ok=arrays['status']==1
    item=dict(subject=p,original_maps=int(original.sum()),primary_maps=int(common.sum()),strict_maps=int(strict.sum()),
              successful_fits=int(ok.sum()),failed_fits=int((arrays['status']==3).sum()),R2_median=float(np.median(arrays['r_squared'][ok])),
              MAE_median=float(np.median(arrays['error'][ok])))
    for s in run.STAGES:item['strict_'+s]=int((strict&(stage==s)).sum())
    detail.append(item)
assert max_replay<1e-7 and all_original==20777 and all_primary==20775 and all_strict==1690 and len(failed)==2
with (OUT/'Individual_quality_retention.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(detail[0]));w.writeheader();w.writerows(detail)
(OUT/'Verification.json').write_text(json.dumps(dict(nights=28,original_maps=all_original,primary_maps=all_primary,strict_maps=all_strict,
    max_replay_error=max_replay,failed_fits=failed,recording_endpoints_independently_recomputed=True,
    input_model_protocol_and_channel_hashes_checked=True,primary_and_strict_thresholds_unchanged=True),indent=2))

plt.rcParams.update({'font.size':12,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
colors={'C1':'#333333','neg_log_delta_beta':'#2877a7','neg_exponent':'#9259a4'}
labels={'C1':'C1','neg_log_delta_beta':'Delta/beta\n(sign reversed)','neg_exponent':'Exponent\n(sign reversed)'}
fig,axes=plt.subplots(2,2,figsize=(10,8),constrained_layout=True)
for selection,endpoint,ax,title in [('primary','rho_NREM',axes[0,0],'a  Sleep-stage relationship'),('primary','scaled_W_minus_N3',axes[0,1],'b  Regional stage contrast'),('strict','rho_NREM',axes[1,0],'c  Stage relationship after stricter screening')]:
    for p in people:
        values=[float(rows[p,selection,m][endpoint]) if rows[p,selection,m][endpoint] else np.nan for m in run.MEASURES]
        if np.isfinite(values).all():ax.plot(range(3),values,color='.75',lw=.6,zorder=1)
    ticks=[]
    for k,m in enumerate(run.MEASURES):
        values=[]
        for group,marker in [('development','^'),('confirmation','o')]:
            y=[float(rows[p,selection,m][endpoint]) for p in source[group] if rows[p,selection,m][endpoint]]
            values.extend(y)
            if y:ax.scatter(k+np.linspace(-.11,.11,len(y)),y,c=colors[m],marker=marker,s=22,alpha=.8,zorder=3)
        if values:ax.plot([k-.23,k+.23],[np.median(values)]*2,color=colors[m],lw=3,zorder=4)
        ticks.append(labels[m]+'\n(n='+str(len(values))+')')
    ax.axhline(0,color='.6',lw=.7);ax.set_xticks(range(3));ax.set_xticklabels(ticks,fontsize=10)
    ax.set_title(title,fontsize=12)
    ax.set_ylabel('Spearman correlation with NREM stage' if endpoint=='rho_NREM' else 'W minus N3 contrast / pooled SD')
    if endpoint=='rho_NREM':ax.set_ylim(-1.04,.1)
ax=axes[1,1]
diag=list(csv.DictReader((run.OUT/'Fitguete_und_Retention.csv').open()))
original=[sum(int(r['primary_maps']) for r in diag if r['stage']==s) for s in run.STAGES]
strict=[sum(int(r['strict_maps']) for r in diag if r['stage']==s) for s in run.STAGES]
xx=np.arange(5)
ax.bar(xx-.18,original,.35,color='.5',label='Primary selection')
ax.bar(xx+.18,strict,.35,color='#2b8a80',label='Stricter screening')
for x,n in zip(xx+.18,strict):ax.text(x,n*1.12,str(n),ha='center',fontsize=9)
ax.set_yscale('log');ax.set_ylim(1,20000);ax.set_xticks(xx);ax.set_xticklabels(['W','N1','N2','N3','REM'])
ax.set(ylabel='Complete maps across all 28 recordings',title='d  Stage coverage after stricter screening')
ax.legend(frameon=False,fontsize=9)
for ext in ['png','pdf']:fig.savefig(OUT/('SupFig14.'+ext),dpi=180)
plt.close(fig)

fig,axes=plt.subplots(3,3,figsize=(10,9),constrained_layout=True)
for i,ch in enumerate(['Fp1','Cz','T7']):
    with np.load(run.OUT/'EPCTL11'/(ch+'.npz')) as f:cache={k:f[k].copy() for k in f.files}
    with np.load(run.OUT/'EPCTL11/baselines.npz') as f:stages=f['stages'].copy()
    for j,s in enumerate(['W','N2','N3']):
        ax=axes[i,j];ids=np.flatnonzero(stages[cache['example_epochs']]==s);sample=ids[len(ids)//2]
        epoch=int(cache['example_epochs'][sample]);f=cache['frequencies'];p=cache['example_power'][sample];take=(f>=2)&(f<=30);f,p=f[take],p[take]
        ax.loglog(f,p,color='.4',lw=1,label='Welch PSD')
        assert cache['status'][epoch]==1
        ap=cache['offset'][epoch]-cache['exponent'][epoch]*np.log10(f);peaks=np.zeros(len(f))
        for center,height,width in cache['gaussians'][epoch,:cache['n_peaks'][epoch]]:peaks+=height*np.exp(-(f-center)**2/(2*width**2))
        ax.loglog(f,10**(ap+peaks),color='#c3792e',lw=1.5,label='Full fit');ax.loglog(f,10**ap,'--',color='#2877a7',label='Aperiodic')
        ax.set_title(f"{ch} | {s}\n"+r'$R^2$'+f"={cache['r_squared'][epoch]:.2f}; MAE={cache['error'][epoch]:.2f}",fontsize=10)
        if i==2:ax.set_xlabel('Frequency (Hz)')
        if j==0:ax.set_ylabel(r'Power density ($V^2$/Hz)')
axes[0,0].legend(fontsize=8,frameon=False)
for ext in ['png','pdf']:fig.savefig(OUT/('SupFig15.'+ext),dpi=180)
plt.close(fig)
(OUT/'Plot_changes.json').write_text(json.dumps(dict(
    numerical_values_changed=False,
    Figure14='Empty strict-regional panel replaced by stage retention counts; sample sizes in tick labels to avoid collision.',
    Figure15='Same predetermined cached examples and fits; superscripted units/R-squared labels.'),indent=2))
print('All 28 nights locally verified; publication figures and individual diagnostic table ready.')
