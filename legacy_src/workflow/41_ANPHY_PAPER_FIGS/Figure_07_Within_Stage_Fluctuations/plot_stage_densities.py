"""Noncumulative, equally person-weighted p(C1) for five sleep stages."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import json,hashlib
import numpy as np
from scipy.stats import gaussian_kde
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(os.path.abspath(__file__)).parent

def main():
    source=ROOT/'Archiv_Fluktuationen/Figure_07_data.npz';sigma=.25
    stages=['W','N1','N2','N3','R'];labels=['W','N1','N2','N3','REM']
    colors=['#b24c27','#ce9e22','#2e81b4','#234880','#7b4692']
    records=[];datasets=[];weightsets=[]
    with np.load(source) as z:
        subjects=sorted(k.removesuffix('_global_C1') for k in z.files if k.endswith('_global_C1'))
        assert len(subjects)==28
        for stage in stages:
            samples=[];weights=[];counts={}
            for subject in subjects:
                g=z[subject+'_global_C1'];s=z[subject+'_stages'];y=g[np.isfinite(g)&(s==stage)]
                assert len(y)>=30
                samples.append(y);weights.append(np.full(len(y),1/(28*len(y))));counts[subject]=len(y)
            datasets.append(np.concatenate(samples));weightsets.append(np.concatenate(weights))
            records.append(dict(stage=stage,persons=28,epochs=sum(counts.values()),epoch_counts=counts))
    low=min(y.min() for y in datasets)-4*sigma;high=max(y.max() for y in datasets)+4*sigma
    grid=np.linspace(np.floor(low),np.ceil(high),1000);densities=[]
    for y,w in zip(datasets,weightsets):
        np.testing.assert_allclose(w.sum(),1)
        sd=float(np.sqrt(np.cov(y,aweights=w,bias=False)))
        density=gaussian_kde(y,weights=w,bw_method=sigma/sd)(grid)
        np.testing.assert_allclose(np.trapz(density,grid),1,atol=1e-5)
        densities.append(density)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,ax=plt.subplots(figsize=(8,4.8));fig.subplots_adjust(left=.11,right=.97,bottom=.19,top=.88)
    for label,color,density in zip(labels,colors,densities):
        ax.plot(grid,density,color=color,lw=2,label=label);ax.fill_between(grid,0,density,color=color,alpha=.055)
    ax.set(xlabel='Global C1',ylabel='Probability density p(C1)',title='C1 distributions by professionally scored sleep stage',xlim=(grid[0],grid[-1]),ylim=(0,None))
    ax.legend(frameon=False,title='Sleep stage',fontsize=10);ax.grid(alpha=.15)
    fig.text(.5,.035,'28 nights, equally weighted | Each curve integrates to 1 | Gaussian smoothing: sigma = 0.25 C1',ha='center',fontsize=8.5)
    for suffix in ['pdf','svg','png']:fig.savefig(ROOT/('C1_Stage_Probability_Densities.'+suffix),dpi=300)
    plt.close(fig)
    np.savez_compressed(ROOT/'C1_Stage_Probability_Densities_data.npz',C1_grid=grid,density=np.array(densities),stages=stages)
    summary=dict(weighting='Each night contributes 1/28 probability mass within each stage; epochs share this mass equally within a night.',
        global_C1='Original 30-second grid, arithmetic electrode mean, >=32 valid of63 channels.',kernel_sigma_C1=sigma,records=records,
        input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (ROOT/'C1_Stage_Probability_Densities_Provenance.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps([{k:v for k,v in r.items() if k!='epoch_counts'} for r in records],indent=2))

if __name__=='__main__':main()
