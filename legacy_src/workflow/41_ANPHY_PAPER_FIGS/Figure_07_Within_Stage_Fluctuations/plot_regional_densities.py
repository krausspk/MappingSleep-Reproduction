"""Matched-epoch global, frontal and temporal C1 densities in three panels."""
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
BASE=ROOT.parent.parent/'40_ANPHY_VORARBEITEN'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    refpath=BASE/'09_BESTAETIGUNG_STARTBEREIT/Referenz.npz'
    with np.load(refpath) as z:channels=z['channels'].tolist();loading=z['loading'].copy()
    wn=np.maximum(-loading,0);wp=np.maximum(loading,0);wn/=wn.sum();wp/=wp.sum()
    regions=['global','frontal','temporal'];stages=['W','N1','N2','N3','R'];labels=['W','N1','N2','N3','REM']
    colors=['#b24c27','#ce9e22','#2e81b4','#234880','#7b4692'];sigma=.25
    samples=[[[] for _ in stages] for _ in regions];counts=[];export={};sources=[]
    for path in sorted((BASE/'07_C1_BATCH/Ergebnisse').glob('EPCTL*/C1_frozen.npz')):
        subject=path.parent.name
        with np.load(path) as z:
            names=z['channels'].tolist();assert len(names)==63 and set(names)==set(channels)
            x=z['C1'][:,[names.index(c) for c in channels]].copy();s=z['stages'].copy()
            np.testing.assert_array_equal(np.isfinite(z['C1']),z['quality_flags']==0)
        complete=np.isfinite(x).all(1)
        values=np.column_stack([x.mean(1),x@wn,x@wp]);values[~complete]=np.nan
        record=dict(subject=subject,stage_counts={})
        for j,stage in enumerate(stages):
            selected=complete&(s==stage);n=int(selected.sum())
            record['stage_counts'][stage]=n
            if n:
                for i in range(3):samples[i][j].append(values[selected,i])
        export[subject+'_regional_C1']=values;export[subject+'_stages']=s
        counts.append(record);sources.append(dict(path=str(path),sha256=sha(path)))
    assert len(counts)==28
    minimum=min(y.min() for region in samples for stage in region for y in stage)
    maximum=max(y.max() for region in samples for stage in region for y in stage)
    grid=np.linspace(np.floor(minimum-4*sigma),np.ceil(maximum+4*sigma),1400)
    densities=np.empty((3,5,len(grid)))
    for i in range(3):
        for j in range(5):
            n_nights=len(samples[i][j])
            y=np.concatenate(samples[i][j]);w=np.concatenate([np.full(len(values),1/(n_nights*len(values))) for values in samples[i][j]])
            np.testing.assert_allclose(w.sum(),1)
            sd=float(np.sqrt(np.cov(y,aweights=w,bias=False)))
            densities[i,j]=gaussian_kde(y,weights=w,bw_method=sigma/sd)(grid)
            np.testing.assert_allclose(np.trapz(densities[i,j],grid),1,atol=1e-5)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(3,1,figsize=(8.2,10.8),sharex=True,sharey=True)
    fig.subplots_adjust(left=.105,right=.97,bottom=.095,top=.935,hspace=.28)
    ymax=float(densities.max()*1.08)
    for i,(ax,title) in enumerate(zip(axes,['Global C1','Frontal-weighted C1','Temporal-weighted C1'])):
        for j,(label,color,density) in enumerate(zip(labels,colors,densities[i])):
            ax.plot(grid,density,color=color,lw=1.8,label=label+' (n='+str(len(samples[i][j]))+')');ax.fill_between(grid,0,density,color=color,alpha=.055)
        ax.set(title=title,ylabel='Probability density p(C1)',xlim=(grid[0],grid[-1]),ylim=(0,ymax));ax.grid(alpha=.15)
        ax.text(-.075,1.04,'('+('abc'[i])+')',transform=ax.transAxes,fontweight='bold',fontsize=13)
    axes[0].legend(title='Sleep stage',loc='upper right',frameon=False,fontsize=9)
    axes[-1].set_xlabel('C1 (original common scale)')
    fig.suptitle('C1 distributions by professionally scored sleep stage',fontsize=13,y=.98)
    fig.text(.5,.038,'28 nights analyzed; REM: 27 eligible | Identical complete epochs in all panels',ha='center',fontsize=9)
    fig.text(.5,.016,'Common axes and Gaussian bandwidth: sigma = 0.25 C1 | Each density integrates to 1',ha='center',fontsize=8.5)
    for ext in ['pdf','svg','png']:fig.savefig(ROOT/('C1_Global_Frontal_Temporal_Densities.'+ext),dpi=300)
    plt.close(fig)
    np.savez_compressed(ROOT/'C1_Global_Frontal_Temporal_Densities_data.npz',C1_grid=grid,density=densities,
        regions=regions,stages=stages,channels=channels,frontal_weights=wn,temporal_weights=wp,**export)
    provenance=dict(persons=28,regions=regions,stages=stages,kernel_sigma_C1=sigma,
        quality='Same complete63-channel epochs for all three regions. All28 nights contribute to W/N1/N2/N3; REM27 nights because EPCTL23 has no complete REM maps. No minimum30 stage epochs for this descriptive density; exact counts recorded.',
        regions_method='Global arithmetic mean; frontal and temporal means weighted by negative/positive loading magnitudes of fixed development R1, separately normalized to weight sum1.',
        weighting='Each eligible night contributes1/n_nights probability mass within a stage; per-night epochs split this mass equally.',counts=counts,sources=sources,
        fixed_reference_sha256=sha(refpath),script_sha256=sha(Path(__file__)))
    (ROOT/'C1_Global_Frontal_Temporal_Densities_Provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    print(json.dumps(dict(grid_range=[grid[0],grid[-1]],stage_total_epochs={stage:sum(r['stage_counts'][stage] for r in counts) for stage in stages},minimum_stage_epochs=min(n for r in counts for n in r['stage_counts'].values())),indent=2))

if __name__=='__main__':main()
