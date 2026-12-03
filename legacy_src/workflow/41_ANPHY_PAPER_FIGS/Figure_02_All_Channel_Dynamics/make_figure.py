"""Whole-night C1 and instantaneous global-mean subtraction; no new model fit."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import json, hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

ROOT=Path(os.path.abspath(__file__)).parent
INPUT=ROOT.parent.parent/'40_ANPHY_VORARBEITEN/07_C1_BATCH/Ergebnisse'
STAGES=['W','N1','N2','N3','R']
# Fixed anatomical row order, left to right within each row; no data-driven sorting.
ORDER=('Fp1 Fp2 AF7 AF3 AFz AF4 AF8 F7 F5 F3 F1 Fz F2 F4 F6 F8 '
       'FT9 FT7 FC5 FC3 FC1 FCz FC2 FC4 FC6 FT8 FT10 '
       'T7 C5 C3 C1 Cz C2 C4 C6 T8 '
       'TP9 TP7 CP5 CP3 CP1 CPz CP2 CP4 CP6 TP8 TP10 '
       'P7 P5 P3 P1 Pz P2 P4 P6 P8 PO7 PO3 POz PO4 PO8 O1 Oz O2').split()

def read(path):
    with np.load(path,allow_pickle=False) as z:
        x=z['C1'].copy();names=z['channels'].tolist();stages=z['stages'].copy()
        assert np.array_equal(np.isfinite(x),z['quality_flags']==0)
        assert np.array_equal(z['epoch_start_seconds'],np.arange(len(x))*30)
    good=np.isfinite(x);n=good.sum(1)
    g=np.divide(np.where(good,x,0).sum(1),n,out=np.full(len(x),np.nan),where=n>=32)
    residual=x-g[:,None]
    np.testing.assert_allclose(np.nanmean(residual[n>=32],axis=1),0,atol=1e-12)
    return x,names,stages,g,residual

def main():
    sources=sorted(INPUT.glob('EPCTL*/C1_frozen.npz'))
    assert len(sources)==28
    records=[];raw_values=[];relative_values=[];cache={}
    for source in sources:
        x,names,s,g,r=read(source);subject=source.parent.name
        cache[subject]=(x,names,s,g,r)
        known=np.isin(s,STAGES)
        features=[len(x)/120]+[float(np.mean(s[known]==stage)) for stage in STAGES]+[float(np.isfinite(x).mean())]
        records.append(dict(subject=subject,features=features,source=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
        raw_values.append(x[np.isfinite(x)]);relative_values.append(r[np.isfinite(r)])
    f=np.array([row['features'] for row in records]);median=np.median(f,axis=0)
    scale=np.quantile(f,.75,axis=0)-np.quantile(f,.25,axis=0)
    scale=np.where(scale>1e-12,scale,1.)
    distances=np.mean(np.abs((f-median)/scale),axis=1)
    ranking=np.argsort(distances,kind='stable');selected=[records[i]['subject'] for i in ranking[:2]]
    for row,distance in zip(records,distances):row['distance_to_cohort_median']=float(distance)
    # One common symmetric scale per column across both nights. Cohort-wide 99th
    # percentile of absolute magnitudes rounded upwards to the next half unit.
    raw=np.concatenate(raw_values);relative=np.concatenate(relative_values)
    limits=[float(np.ceil(np.quantile(np.abs(v),.99)*2)/2) for v in [raw,relative]]
    names=cache[selected[0]][1]
    channels=[name for name in ORDER if name in names]
    assert len(channels)==63 and set(channels)==set(names)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':11,
                         'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(2,2,figsize=(9.4,10.4))
    fig.subplots_adjust(left=.075,right=.98,bottom=.125,top=.895,wspace=.09,hspace=.34)
    cmaps=[plt.get_cmap(name).copy() for name in ['coolwarm','PRGn']]
    for cmap in cmaps:cmap.set_bad('black')
    saved={'channels':np.array(channels)};panels=[]
    for row,subject in enumerate(selected):
        x,names,s,g,r=cache[subject];order=[names.index(c) for c in channels]
        duration=len(x)/120
        for col,data in enumerate([x,r]):
            ax=axes[row,col];limit=limits[col]
            ax.imshow(np.ma.masked_invalid(data[:,order]),aspect='auto',interpolation='nearest',
                      origin='upper',extent=(-.5,62.5,duration,0),cmap=cmaps[col],vmin=-limit,vmax=limit,rasterized=True)
            ax.set_xlim(-.5,62.5);ax.set_ylim(duration,0)
            ax.set_xticks(np.arange(63));ax.set_xticklabels(channels,rotation=90,fontsize=5.8)
            ax.tick_params(axis='x',length=2,pad=2)
            ax.set_yticks(np.arange(0,duration+.001,1))
            if col==0:ax.set_ylabel('Time from recording start (h)')
            else:ax.tick_params(axis='y',labelleft=False)
            ax.set_xlabel('Electrode (fixed anatomical order)',labelpad=7)
            ax.set_title(subject+' | '+format(duration,'.2f')+' h',pad=8)
            ax.text(-.015,1.07,'('+('abcd'[row*2+col])+')',transform=ax.transAxes,
                    fontsize=14,fontweight='bold',ha='left')
            values=data[np.isfinite(data)]
            panels.append(dict(panel='abcd'[row*2+col],subject=subject,valid_cells=int(len(values)),
                               clipped_fraction=float(np.mean(np.abs(values)>limit))))
        saved[subject+'_C1']=x[:,order];saved[subject+'_relative_C1']=r[:,order]
        saved[subject+'_global_C1']=g;saved[subject+'_stages']=s
        saved[subject+'_epoch_start_seconds']=np.arange(len(x))*30
    fig.text(.293,.965,'Original C1',ha='center',fontsize=13,fontweight='bold')
    fig.text(.76,.965,'C1 minus instantaneous global mean',ha='center',fontsize=12,fontweight='bold')
    for col,(left,label) in enumerate([(.14,'C1'),(.625,'C1 - global C1')]):
        ca=fig.add_axes([left,.055,.29,.015]);limit=limits[col]
        cb=fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(-limit,limit),cmap=cmaps[col]),cax=ca,orientation='horizontal',extend='both')
        cb.set_label(label,labelpad=2);cb.ax.tick_params(labelsize=8)
    fig.text(.5,.009,'Black: invalid or insufficient data. Separate color scales; no temporal smoothing.',ha='center',fontsize=8)
    for suffix in ['pdf','svg','png']:fig.savefig(ROOT/('Figure_02_ANPHY.'+suffix),dpi=300)
    plt.close(fig)
    np.savez_compressed(ROOT/'Figure_02_data.npz',**saved)
    provenance=dict(selected_subjects=selected,feature_names=['recording_hours']+[s+'_fraction_among_scored' for s in STAGES]+['valid_cell_fraction'],
        selection='Two smallest mean absolute IQR-scaled distances to the 28-person cohort feature median; stable subject-name tie break. No C1 pattern or contrast used.',
        cohort_median=median.tolist(),cohort_IQR=scale.tolist(),subjects=records,
        global_mean='Arithmetic mean of finite channels in each 30-second epoch; minimum 32 of 63. Original cells remain visible even when global mean is unavailable.',
        channel_order=channels,colormaps=['coolwarm','PRGn'],color_limits=limits,color_scale_rule='99th percentile of absolute cohort values, rounded upwards to next 0.5, independently by column',
        panels=panels,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (ROOT/'Provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    print(json.dumps(dict(subjects=selected,color_limits=limits,panels=panels),indent=2))

if __name__=='__main__':main()
