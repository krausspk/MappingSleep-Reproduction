"""Figure7: global density, regional contrast and EOG/chin activity in all nights."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import json,csv,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT=Path(os.path.abspath(__file__)).parent;BASE=ROOT.parent.parent/'40_ANPHY_VORARBEITEN'
DEV={'EPCTL11','EPCTL14','EPCTL25','EPCTL29','EPCTL07','EPCTL18','EPCTL05'}
STAGES=['W','N1','N2','N3','R'];LABELS=['W','N1','N2','N3','REM']

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    densityfile=ROOT/'C1_Global_Frontal_Temporal_Densities_data.npz'
    with np.load(densityfile) as z:
        grid=z['C1_grid'].copy();densities=z['density'][0].copy()
        subjects=sorted(k.removesuffix('_regional_C1') for k in z.files if k.endswith('_regional_C1'))
        regional={s:z[s+'_regional_C1'].copy() for s in subjects};stages={s:z[s+'_stages'].copy() for s in subjects}
        wn=z['frontal_weights'].copy();wp=z['temporal_weights'].copy();channels=z['channels'].copy()
    assert len(subjects)==28
    values=np.full((3,28,5),np.nan);counts=np.zeros((3,28,5),int);sources=[];rows=[];dev_indices=[]
    for i,subject in enumerate(subjects):
        if subject in DEV:
            path=BASE/'05_EOG_EMG_KONTROLLE/Ergebnisse'/(subject+'_auxiliary.npz');ec='EOG_clipped_fraction';mc='EMG_clipped_fraction';dev_indices.append(i)
        else:path=BASE/'10_ARTEFAKTE_BESTAETIGUNG/Ergebnisse'/subject/'auxiliary.npz';ec='EOG_clip';mc='EMG_clip'
        with np.load(path) as z:eye=z['EOG_RMS'].copy();chin=z['EMG_RMS'].copy();eclip=z[ec].copy();mclip=z[mc].copy()
        r=regional[subject];s=stages[subject];assert eye.shape==chin.shape==s.shape
        complete=np.isfinite(r).all(1);aux_valid=np.isfinite(eye)&np.isfinite(chin)&(eclip<.001)&(mclip<.001)
        for j,stage in enumerate(STAGES):
            csel=complete&(s==stage);asel=csel&aux_valid
            for k,y,selected in [(0,r[:,2]-r[:,1],csel),(1,eye,asel),(2,chin,asel)]:
                counts[k,i,j]=int(selected.sum())
                if selected.any():values[k,i,j]=float(np.mean(y[selected]))
            rows.append(dict(subject=subject,stage=stage,contrast_epochs=int(csel.sum()),activity_epochs=int(asel.sum()),
                mean_contrast=float(values[0,i,j]) if csel.any() else None,
                mean_EOG_RMS=float(values[1,i,j]) if asel.any() else None,mean_EMG_RMS=float(values[2,i,j]) if asel.any() else None))
        sources.append(dict(path=str(path),sha256=sha(path)))
    # Recover the two seven-night reference bar charts, not only their appearance.
    oldb=BASE/'03_R1_ZEITVERLAEUFE/Ergebnisse/ALLE_7_regional_contrast_nach_Schlafstadium.json'
    oldc=BASE/'05_EOG_EMG_KONTROLLE/Ergebnisse/05_EOG_EMG_nach_Schlafstadium.json'
    b=json.loads(oldb.read_text());c=json.loads(oldc.read_text())
    np.testing.assert_allclose(np.mean(values[0,dev_indices],axis=0),b['person_balanced_means'],rtol=0,atol=1e-7)
    for k,key in [(1,'EOG_RMS'),(2,'EMG_RMS')]:np.testing.assert_allclose(np.mean(values[k,dev_indices],axis=0),c['metrics'][key]['person_balanced_means'],rtol=0,atol=1e-7)
    means=np.nanmean(values,axis=1);ns=np.isfinite(values).sum(1)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig=plt.figure(figsize=(8.6,11.6))
    axa=fig.add_axes([.10,.705,.865,.235]);axb=fig.add_axes([.10,.40,.865,.225])
    axc1=fig.add_axes([.10,.115,.39,.20]);axc2=fig.add_axes([.575,.115,.39,.20])
    densitycolors=['#b24c27','#ce9e22','#2e81b4','#234880','#7b4692']
    for stage,label,color,density in zip(STAGES,LABELS,densitycolors,densities):
        axa.plot(grid,density,color=color,lw=1.8,label=label+' (n='+str(ns[0,STAGES.index(stage)])+')');axa.fill_between(grid,0,density,color=color,alpha=.045)
    axa.set(xlabel='Global C1',ylabel='Probability density p(C1)',title='C1 distributions by professional sleep stage',xlim=(grid[0],grid[-1]),ylim=(0,float(densities.max()*1.09)))
    axa.legend(frameon=False,fontsize=8.5,loc='upper right');axa.grid(alpha=.15)
    colors=densitycolors;offsets=np.linspace(-.23,.23,28)
    def bars(ax,k,title,ylabel):
        ax.bar(range(5),means[k],color=colors,alpha=.65,width=.65,zorder=2)
        for i,subject in enumerate(subjects):
            ax.scatter(np.arange(5)+offsets[i],values[k,i],color='#cb7d20' if subject in DEV else '#256b9c',
                marker='^' if subject in DEV else 'o',s=18,edgecolors='white',linewidth=.35,zorder=4,alpha=.9)
        for j,mean in enumerate(means[k]):
            ax.annotate(format(mean,'.2f') if k==0 else format(mean,'.1f'),(j,mean),xytext=(0,6),textcoords='offset points',
                ha='center',fontsize=9,fontweight='bold',bbox=dict(facecolor='white',edgecolor='none',alpha=.8,pad=.4),zorder=5)
        ax.axhline(0,color='.5',lw=.7);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
        ax.set_xticks(range(5));ax.set_xticklabels([label+'\nn='+str(ns[k,j]) for j,label in enumerate(LABELS)],fontsize=8)
        finite=values[k][np.isfinite(values[k])];low=min(-.2,float(finite.min())-.1) if k==0 else 0
        ax.set(xlim=(-.55,4.55),ylim=(low,float(finite.max())*1.13+.1),ylabel=ylabel,title=title)
    bars(axb,0,'Regional C1 contrast by sleep stage','Mean C1 temporal - C1 frontal')
    bars(axc1,1,'EOG activity (0.3-5 Hz)','Mean RMS activity (EDF scale)')
    bars(axc2,2,'Chin-EMG activity (20-100 Hz)','Mean RMS activity (EDF scale)')
    for label,left,top in [('a',.035,.96),('b',.035,.65),('c',.035,.34)]:fig.text(left,top,'('+label+')',fontsize=14,fontweight='bold')
    handles=[Line2D([],[],marker=marker,ls='',color=color,label=label) for marker,color,label in [('^','#cb7d20','Development (7)'),('o','#256b9c','Confirmation (21)')]]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.54,.377),ncol=2,frameon=False,fontsize=9)
    fig.text(.5,.065,'Bars: equally weighted mean of available person means | Points: individual person means',ha='center',fontsize=8.5)
    fig.text(.5,.037,'Auxiliary EDF units are unspecified; activity values are not validated microvolts.',ha='center',fontsize=8.5)
    for suffix in ['pdf','svg','png']:fig.savefig(ROOT/('Figure_07_ANPHY.'+suffix),dpi=300)
    plt.close(fig)
    np.savez_compressed(ROOT/'Figure_07_data.npz',subjects=subjects,stages=STAGES,person_stage_means=values,person_stage_counts=counts,
        metric_names=['C1_temp_minus_front','EOG_RMS','EMG_RMS'],global_density=densities,C1_grid=grid,frontal_weights=wn,temporal_weights=wp,channels=channels)
    result=dict(persons=28,stages=STAGES,means=means.tolist(),eligible_persons=ns.tolist(),person_stage_means=values.tolist(),person_stage_counts=counts.tolist(),
        aggregation='Arithmetic mean per person/stage, then equal arithmetic mean over eligible persons. No new fitting or C1 normalization.',
        panel_a='Unchanged global density from previous matched-epoch plot; Gaussian sigma0.25, equal person weights, complete63-channel maps, REM27.',
        panel_b='Fixed shared development R1 positive minus negative weighted original C1 mean. All complete63-channel stage maps; no minimum30 epochs for this descriptive chart.',
        panel_c='Same EOG and chin differential RMS metrics as C.png, with complete C1 maps and valid unclipped auxiliary epochs; EOG0.3-5Hz, EMG20-100Hz with50Hz notch. Numeric EDF physical scale, auxiliary unit unspecified.',
        seven_person_reference_check='All three reference stage-mean bar charts reproduced within1e-7.',
        regional_source_sha256=sha(densityfile),reference_B_sha256=sha(oldb),reference_C_sha256=sha(oldc),sources=sources,script_sha256=sha(Path(__file__)))
    (ROOT/'Provenance.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    with (ROOT/'Personen_Stadien.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(dict(means=means.tolist(),eligible_persons=ns.tolist()),indent=2))

if __name__=='__main__':main()
