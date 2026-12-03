"""Descriptive C1/stage visualization, frozen inputs and original label endpoint."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import csv,json,hashlib
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT=Path(os.path.abspath(__file__)).parent
BASE=ROOT.parent.parent/'40_ANPHY_VORARBEITEN'
INPUT=BASE/'07_C1_BATCH/Ergebnisse'
DEV={'EPCTL11','EPCTL14','EPCTL25','EPCTL29','EPCTL07','EPCTL18','EPCTL05'}
STAGES=['W','N1','N2','N3','R']
COLORS={'development':'#cb7d20','confirmation':'#256b9c'}
MARKERS={'development':'^','confirmation':'o'}

def main():
    records=[];sources=[];export={}
    for source in sorted(INPUT.glob('EPCTL*/C1_frozen.npz')):
        subject=source.parent.name
        with np.load(source,allow_pickle=False) as z:
            x=z['C1'].copy();s=z['stages'].copy()
            assert x.shape==(len(s),63)
            assert np.array_equal(np.isfinite(x),z['quality_flags']==0)
        valid=np.isfinite(x);counts=valid.sum(1)
        g=np.divide(np.where(valid,x,0).sum(1),counts,out=np.full(len(x),np.nan),where=counts>=32)
        medians=[];numbers=[]
        for stage in STAGES:
            mask=np.isfinite(g)&(s==stage);numbers.append(int(mask.sum()))
            medians.append(float(np.median(g[mask])) if mask.any() else None)
        depth=np.array([{'W':0,'N1':1,'N2':2,'N3':3}.get(str(stage),-1) for stage in s])
        mask=np.isfinite(g)&(depth>=0)
        rho=float(spearmanr(g[mask],depth[mask]).statistic) if mask.sum()>=30 and len(np.unique(depth[mask]))>=2 and np.ptp(g[mask])>0 else None
        records.append(dict(subject=subject,cohort='development' if subject in DEV else 'confirmation',stage_medians=medians,stage_epoch_counts=numbers,label_rho=rho,label_epoch_count=int(mask.sum())))
        sources.append(dict(path=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
        export[subject+'_global_C1']=g;export[subject+'_stages']=s
    assert len(records)==28 and sum(r['cohort']=='development' for r in records)==7
    # Numerical agreement with the already completed independent confirmation.
    with (BASE/'09_BESTAETIGUNG_STARTBEREIT/Bestaetigung/Personen.csv').open(newline='',encoding='utf-8-sig') as stream:
        expected={row['subject']:float(row['label_rho']) for row in csv.DictReader(stream)}
    assert len(expected)==21
    for r in records:
        if r['subject'] in expected:np.testing.assert_allclose(r['label_rho'],expected[r['subject']],rtol=0,atol=1e-12)
    medians=np.array([[np.nan if v is None else v for v in r['stage_medians']] for r in records])
    rng=np.random.default_rng(20261009);summary=[]
    for col in range(5):
        y=medians[:,col];y=y[np.isfinite(y)]
        boot=np.median(y[rng.integers(0,len(y),(10000,len(y)))],axis=1)
        summary.append(dict(stage=STAGES[col],n_persons=len(y),median=float(np.median(y)),CI95=np.quantile(boot,[.025,.975]).tolist()))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':11,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,2,figsize=(10.2,4.9),gridspec_kw={'width_ratios':[1,1.35]})
    fig.subplots_adjust(left=.075,right=.985,bottom=.24,top=.84,wspace=.26)
    ax=axes[0]
    # Fixed offsets identify subjects consistently across stages; no randomness.
    offsets=np.linspace(-.22,.22,len(records))
    for i,r in enumerate(records):
        ax.scatter(np.arange(5)+offsets[i],medians[i],c=COLORS[r['cohort']],marker=MARKERS[r['cohort']],s=25,alpha=.72,zorder=3)
    for i,s in enumerate(summary):
        ax.errorbar(i,s['median'],yerr=np.array([[s['median']-s['CI95'][0]],[s['CI95'][1]-s['median']]]),fmt='_',color='black',ms=18,lw=1.8,capsize=4,zorder=5)
    ax.axhline(0,color='.8',lw=.7)
    ax.set(xticks=np.arange(5),xticklabels=['W','N1','N2','N3','REM'],xlim=(-.5,4.5),ylabel='Median global C1 within each night',xlabel='Professionally scored sleep stage',title='C1 across sleep stages')
    ax.grid(axis='y',alpha=.17)
    ax=axes[1]
    for i,r in enumerate(records):
        ax.scatter(i,r['label_rho'],color=COLORS[r['cohort']],marker=MARKERS[r['cohort']],s=36,zorder=3)
    cohort_summary={}
    for cohort in COLORS:
        values=[r['label_rho'] for r in records if r['cohort']==cohort and r['label_rho'] is not None]
        value=float(np.median(values));cohort_summary[cohort]=dict(n=len(values),median_rho=value)
        ax.axhline(value,color=COLORS[cohort],lw=1,ls='--',alpha=.8)
    ax.set(ylim=(-1.02,.03),xlim=(-.6,27.6),ylabel='Spearman correlation with sleep-depth rank',xlabel='Person / night',title='Agreement in individual nights')
    ax.set_xticks(range(28));ax.set_xticklabels([r['subject'].replace('EPCTL','') for r in records],rotation=90,fontsize=8)
    ax.grid(axis='y',alpha=.17)
    ax.text(.5,.94,'W < N1 < N2 < N3; REM excluded',transform=ax.transAxes,ha='center',fontsize=8.5)
    for label,ax in zip(['a','b'],axes):ax.text(-.1,1.09,'('+label+')',transform=ax.transAxes,fontweight='bold',fontsize=14)
    handles=[Line2D([],[],color=COLORS[k],marker=MARKERS[k],ls='',label=label) for k,label in [('development','Development (7 nights)'),('confirmation','Confirmation (21 nights)')]]
    handles.append(Line2D([],[],color='black',marker='_',ls='',ms=14,label='Median across nights + 95% CI (a)'))
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.99),ncol=3,frameon=False,fontsize=9)
    fig.text(.5,.065,'(a) Each point: one night and stage; nights weighted equally.  (b) Dashed lines: cohort medians.',ha='center',fontsize=8.5)
    for suffix in ['pdf','svg','png']:fig.savefig(ROOT/('Figure_03_ANPHY.'+suffix),dpi=300)
    plt.close(fig)
    np.savez_compressed(ROOT/'Figure_03_data.npz',stage_medians=medians,subjects=np.array([r['subject'] for r in records]),**export)
    with (ROOT/'Personen.csv').open('w',encoding='utf-8',newline='') as stream:
        fields=['subject','cohort','label_rho','label_epoch_count']+[stage+'_median' for stage in STAGES]+[stage+'_epochs' for stage in STAGES]
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for r in records:
            row={k:r[k] for k in fields[:4]};row.update({stage+'_median':r['stage_medians'][i] for i,stage in enumerate(STAGES)});row.update({stage+'_epochs':r['stage_epoch_counts'][i] for i,stage in enumerate(STAGES)});writer.writerow(row)
    provenance=dict(records=records,stage_summary=summary,cohort_summary=cohort_summary,sources=sources,
        global_mean='Arithmetic mean of finite original C1 channels; >=32 valid channels per epoch.',
        stage_summary_method='Per-night stage median, then equally weighted median across available nights; descriptive percentile person bootstrap, 10000 draws, seed 20261009; no multiple-testing claim.',
        correlation_method='Original protocol endpoint: W=0,N1=1,N2=2,N3=3, REM/unscored excluded; >=30 eligible epochs, >=2 ranks and nonconstant global C1.',
        confirmation_crosscheck='All 21 correlations agree with existing confirmation CSV within 1e-12.',script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (ROOT/'Provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    print(json.dumps(dict(stage_summary=summary,cohort_summary=cohort_summary),indent=2))

if __name__=='__main__':main()
