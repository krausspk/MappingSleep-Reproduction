"""Audit the full Hann cohort and prepare the supplemental window comparison."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import run_hann as run

def main():
    source=json.loads((run.helper.BASE/'08_BESTAETIGUNGSPROTOKOLL/Quellstand.json').read_text())
    people=source['development']+source['confirmation']
    assert all((run.OUT/p/'complete.json').exists() for p in people),'Incomplete Hann cohort'
    final=run.OUT/'Final';final.mkdir(exist_ok=True)
    with np.load(run.helper.REFPATH) as f:channels=f['channels'].tolist()
    error=0.;hashes={}
    for p in people:
        folder=run.OUT/p;done=json.loads((folder/'complete.json').read_text());state=json.loads((folder/'checkpoint.json').read_text())
        assert run.helper.sha(folder/'Hann_C1.npz')==done['sha256']
        assert done['signature']['code']==run.helper.sha(Path(run.__file__))
        assert done['signature']['protocol']==run.helper.sha(run.ROOT/'Protokoll.md')
        assert done['signature']['original']==run.helper.sha(run.helper.INPUT/p/'C1_frozen.npz')
        with np.load(folder/'Hann_C1.npz') as f:
            a,b=f['original'].copy(),f['hann'].copy();stage=f['stages'].copy()
            assert f['channels'].tolist()==channels
        with np.load(run.helper.INPUT/p/'C1_frozen.npz') as f:
            order=[f['channels'].tolist().index(c) for c in channels]
            np.testing.assert_array_equal(a,f['C1'][:,order]);np.testing.assert_array_equal(stage,f['stages'])
        np.testing.assert_array_equal(np.isfinite(a),np.isfinite(b))
        for i,c in enumerate(channels):
            assert run.helper.sha(folder/(c+'.npz'))==state['channels'][c]
            with np.load(folder/(c+'.npz')) as f:
                np.testing.assert_array_equal(b[:,i],f['C1']);error=max(error,float(f['replay_error']))
        hashes[p]=done['sha256']
    assert error<1e-7
    rows=list(csv.DictReader((run.OUT/'Personen_Endpunkte.csv').open()))
    agrees=list(csv.DictReader((run.OUT/'Global_agreement.csv').open()))
    assert len(rows)==56 and len(agrees)==28
    fig,axes=plt.subplots(2,2,figsize=(10,8),constrained_layout=True)
    plt.rcParams.update({'pdf.fonttype':42})
    colors={'development':'#c77d20','confirmation':'#2877a7'}
    for group,marker in [('development','^'),('confirmation','o')]:
        selected=[r for r in agrees if r['subject'] in source[group]]
        for k,key in enumerate(['Pearson','Spearman']):
            values=[float(r[key]) for r in selected]
            axes[0,0].scatter(k+np.linspace(-.1,.1,len(values)),values,c=colors[group],marker=marker,s=25,label=group.capitalize() if k==0 else None)
    axes[0,0].set(xticks=[0,1],xticklabels=['Pearson','Spearman'],ylabel='Original versus Hann correlation',title='a  Global time-course agreement')
    axes[0,0].legend(frameon=False,fontsize=9)
    for group,marker in [('development','^'),('confirmation','o')]:
        for p in source[group]:
            data={r['variant']:r for r in rows if r['subject']==p}
            values=[float(data[v]['rho_NREM']) for v in ['original','hann']]
            axes[0,1].plot([0,1],values,color='.75',lw=.6)
            axes[0,1].scatter([0,1],values,color=colors[group],marker=marker,s=25)
    axes[0,1].set(xticks=[0,1],xticklabels=['Original','Hann'],ylabel='Spearman correlation with NREM stage',title='b  Sleep-stage relationship')
    for ax,key,title in [(axes[1,0],'W_minus_N3','c  Regional stage contrast'),(axes[1,1],'scaled_W_minus_N3','d  Contrast relative to pooled SD')]:
        values=[]
        for group,marker in [('development','^'),('confirmation','o')]:
            for p in source[group]:
                data={r['variant']:r for r in rows if r['subject']==p}
                if all(data[v][key] for v in ['original','hann']):
                    x,y=float(data['original'][key]),float(data['hann'][key]);values.extend([x,y])
                    ax.scatter(x,y,c=colors[group],marker=marker,s=25)
        low=min(0,min(values))-.1;high=max(values)+.1
        ax.plot([low,high],[low,high],'--',color='.6',lw=1);ax.axhline(0,color='.8',lw=.5)
        ax.set(xlim=(low,high),ylim=(low,high),xlabel='Original',ylabel='Hann',title=title);ax.set_aspect('equal')
    for ax in axes.ravel():ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
    for ext in ['png','pdf']:fig.savefig(final/('SupFig16.'+ext),dpi=180)
    plt.close(fig)
    run.helper.savej(final/'Verification.json',dict(nights=28,max_replay_error=error,original_values_identical=True,
        quality_masks_identical=True,all_channel_checkpoint_hashes_verified=True,outputs=hashes,
        summary_code_sha256=run.helper.sha(run.ROOT/'summarize_hann.py'),finalizer_sha256=run.helper.sha(Path(__file__))))
    print('All 28 Hann nights audited; supplemental Figure S16 prepared.',flush=True)

if __name__=='__main__':main()
