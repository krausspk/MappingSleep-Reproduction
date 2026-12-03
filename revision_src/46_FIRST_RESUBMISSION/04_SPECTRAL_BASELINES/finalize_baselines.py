"""Independent numerical audit and supplemental plots after all 28 nights."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import run_baselines as run
import summarize_baselines as summary

def main():
    source=json.loads((run.helper.BASE/'08_BESTAETIGUNGSPROTOKOLL/Quellstand.json').read_text())
    people=sorted(source['development']+source['confirmation'])
    assert all((run.OUT/p/'complete.json').exists() for p in people),'Cohort is incomplete'
    summary.main()
    final=run.OUT/'Final';final.mkdir(exist_ok=True)
    records=list(csv.DictReader((run.OUT/'Personen_Endpunkte.csv').open()))
    expected={(r['subject'],r['selection'],r['metric']):r for r in records}
    with np.load(run.helper.REFPATH) as f:loading=f['loading'].copy();channels=f['channels'].tolist()
    total=success=invalid=failed=original_maps=primary_maps=strict_maps=0;max_replay=0.
    signatures={}
    for p in people:
        folder=run.OUT/p;done=json.loads((folder/'complete.json').read_text())
        assert run.helper.sha(folder/'baselines.npz')==done['sha256']
        signatures[p]=done['signature']
        assert done['signature']['code']==run.helper.sha(Path(run.__file__))
        assert done['signature']['protocol']==run.helper.sha(run.ROOT/'Protokoll.md')
        assert done['signature']['original']==run.helper.sha(run.helper.INPUT/p/'C1_frozen.npz')
        assert done['signature']['reference']==run.helper.sha(run.helper.REFPATH)
        with np.load(folder/'baselines.npz') as f:arrays={k:f[k].copy() for k in f.files}
        stages=arrays['stages'];assert arrays['channels'].tolist()==channels
        with np.load(run.helper.INPUT/p/'C1_frozen.npz') as f:
            order=[f['channels'].tolist().index(c) for c in channels]
            np.testing.assert_array_equal(arrays['C1'],f['C1'][:,order])
            np.testing.assert_array_equal(stages,f['stages'])
        orig=np.isfinite(arrays['C1']).all(1)&np.isin(stages,run.STAGES)
        assert np.all(arrays['status'][~orig]==0) and np.all(arrays['status'][orig]>0)
        total+=int(orig.sum())*63;success+=int((arrays['status']==1).sum())
        invalid+=int((arrays['status']==2).sum());failed+=int((arrays['status']==3).sum())
        original_maps+=int(orig.sum());primary_maps+=int(summary.common_mask(arrays,stages).sum());strict_maps+=int(summary.common_mask(arrays,stages,True).sum())
        state=json.loads((folder/'checkpoint.json').read_text())
        for i,c in enumerate(channels):
            assert run.helper.sha(folder/(c+'.npz'))==state['channels'][c]
            with np.load(folder/(c+'.npz')) as f:
                max_replay=max(max_replay,float(f['replay_error']))
                np.testing.assert_allclose(arrays['neg_log_delta_beta'][:,i],f['neg_log_delta_beta'],atol=0,equal_nan=True)
                np.testing.assert_allclose(arrays['neg_exponent'][:,i],-f['exponent'],atol=0,equal_nan=True)
                good=f['status']==1
                np.testing.assert_allclose(f['neg_log_delta_beta'][orig],-np.log(f['delta_power'][orig]/f['beta_power'][orig]),atol=1e-12,equal_nan=True)
                assert np.isfinite(f['r_squared'][good]).all() and np.isfinite(f['error'][good]).all()
                assert np.all(f['n_peaks']<=6)
        for strict in [False,True]:
            for record in summary.records_for(p,arrays,stages,loading,strict):
                row=expected[p,record['selection'],record['metric']]
                for key in ['common_maps','rho_NREM','W_minus_N3','scaled_W_minus_N3','scale_SD']:
                    if record[key] is None:assert row[key]==''
                    else:np.testing.assert_allclose(float(row[key]),record[key],atol=1e-12)
    assert total==success+invalid+failed and max_replay<1e-7
    run.helper.savej(final/'Verification.json',dict(nights=28,requested_channel_epochs=total,successful=success,
        invalid_PSD=invalid,failed_fits=failed,original_maps=original_maps,primary_maps=primary_maps,
        strict_maps=strict_maps,max_replay_error=max_replay,signatures=signatures))

    plt.rcParams.update({'font.size':12,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    colors={'C1':'#333333','neg_log_delta_beta':'#2877a7','neg_exponent':'#9259a4'}
    labels=['C1','Delta/beta\n(sign reversed)','Exponent\n(sign reversed)']
    fig,axes=plt.subplots(2,2,figsize=(10,8),constrained_layout=True)
    for i,selection in enumerate(['primary','strict']):
        for j,endpoint in enumerate(['rho_NREM','scaled_W_minus_N3']):
            ax=axes[i,j]
            for p in people:
                rows={r['metric']:r for r in records if r['subject']==p and r['selection']==selection}
                y=[float(rows[m][endpoint]) if rows[m][endpoint] else np.nan for m in run.MEASURES]
                if np.isfinite(y).all():ax.plot(range(3),y,color='.75',lw=.6,zorder=1)
            for k,m in enumerate(run.MEASURES):
                for group,marker in [('development','^'),('confirmation','o')]:
                    values=[float(r[endpoint]) for r in records if r['selection']==selection and r['metric']==m and r['subject'] in source[group] and r[endpoint]]
                    if values:ax.scatter(k+np.linspace(-.11,.11,len(values)),values,c=colors[m],marker=marker,s=22,alpha=.75,zorder=3)
                values=[float(r[endpoint]) for r in records if r['selection']==selection and r['metric']==m and r[endpoint]]
                if values:ax.plot([k-.23,k+.23],[np.median(values)]*2,color=colors[m],lw=3,zorder=4)
                ax.text(k,.02,'n='+str(len(values)),transform=ax.get_xaxis_transform(),ha='center',fontsize=9)
            ax.axhline(0,color='.5',lw=.7);ax.set_xticks(range(3));ax.set_xticklabels(labels,fontsize=10)
            ax.set_ylabel('Spearman correlation with NREM stage' if j==0 else 'W minus N3 contrast / pooled SD')
            ax.set_title('abcd'[2*i+j]+'  '+('All numeric fits' if i==0 else 'Stricter fit-quality selection'))
            if j==0:
                vals=[float(r[endpoint]) for r in records if r['selection']==selection and r[endpoint]]
                ax.set_ylim(-1.04,max(.1,min(1.04,max(vals)+.08)) if vals else 1.04)
    for ext in ['png','pdf']:fig.savefig(final/('SupFig14.'+ext),dpi=180)
    plt.close(fig)

    fig,axes=plt.subplots(3,3,figsize=(10,9),constrained_layout=True)
    for i,ch in enumerate(['Fp1','Cz','T7']):
        with np.load(run.OUT/'EPCTL11'/(ch+'.npz')) as f:cache={k:f[k].copy() for k in f.files}
        with np.load(run.OUT/'EPCTL11/baselines.npz') as f:stages=f['stages'].copy()
        for j,stage in enumerate(['W','N2','N3']):
            ax=axes[i,j];ids=np.flatnonzero(stages[cache['example_epochs']]==stage)
            if not len(ids):ax.text(.5,.5,'No eligible example',ha='center');continue
            sample=ids[len(ids)//2];epoch=int(cache['example_epochs'][sample]);freq=cache['frequencies'];power=cache['example_power'][sample]
            take=(freq>=2)&(freq<=30);freq=freq[take];power=power[take]
            ax.loglog(freq,power,color='.4',lw=1,label='Welch PSD')
            if cache['status'][epoch]==1:
                ap=cache['offset'][epoch]-cache['exponent'][epoch]*np.log10(freq);periodic=np.zeros(len(freq))
                for center,height,width in cache['gaussians'][epoch,:cache['n_peaks'][epoch]]:
                    periodic+=height*np.exp(-(freq-center)**2/(2*width**2))
                ax.loglog(freq,10**(ap+periodic),color='#c3792e',lw=1.5,label='Full fit')
                ax.loglog(freq,10**ap,'--',color='#2877a7',label='Aperiodic')
                label=f"R2={cache['r_squared'][epoch]:.2f}; MAE={cache['error'][epoch]:.2f}"
            else:label='Fit failed'
            ax.set_title(f'{ch} | {stage}\n{label}',fontsize=10)
            if i==2:ax.set_xlabel('Frequency (Hz)')
            if j==0:ax.set_ylabel('Power density (V2/Hz)')
    axes[0,0].legend(fontsize=8,frameon=False)
    for ext in ['png','pdf']:fig.savefig(final/('SupFig15.'+ext),dpi=180)
    plt.close(fig)
    run.helper.savej(final/'Figure_selection.json',dict(subject='EPCTL11',channels=['Fp1','Cz','T7'],stages=['W','N2','N3'],
        rule='Middle originally complete scored epoch of each stage; same epoch selection in all channels, independent of fit quality.'))
    print('All 28 nights audited; Figures S14/S15 prepared.')

if __name__=='__main__':main()
