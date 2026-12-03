"""ANPHY Figure 1 following the original three-panel introduction, current data."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import sys,json,pickle
from pathlib import Path
import numpy as np
import mne
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,FancyArrowPatch

ROOT=Path(os.path.abspath(__file__)).parent
HNO=ROOT.parent.parent
sys.path.insert(0,str(HNO/'ANPHY_Pilot'));from pilot import read_header
sys.path.insert(0,str(HNO/'40_ANPHY_VORARBEITEN/09_BESTAETIGUNG_STARTBEREIT'));import analyze as a
SUBJECT='EPCTL11'
EEG_CHANNEL='Fp1'

def main():
    config=HNO/'40_ANPHY_VORARBEITEN/07_C1_BATCH/Konfiguration'
    with (config/'PCA_model.pkl').open('rb') as f:model=pickle.load(f)
    filt=np.load(config/'filter.npy');frequency=np.arange(1000)/30
    metadata=json.loads((a.INPUT/SUBJECT/'metadata.json').read_text())
    channels=metadata['channels'];x,stages=a.load_person(SUBJECT,channels)
    good=np.isfinite(x);count=good.sum(axis=1)
    global_c1=np.divide(np.where(good,x,0).sum(axis=1),count,out=np.full(len(x),np.nan),where=count>0)
    global_c1[count<32]=np.nan
    complete=good.all(axis=1)
    selected=[]
    for stage in ['W','N3']:
        indices=np.flatnonzero(complete&(stages==stage))
        selected.append(int(indices[np.argmin(np.abs(global_c1[indices]-np.median(global_c1[indices])))]))
    edf=next((HNO/'ANPHY_Pilot'/SUBJECT).rglob('*.edf'));header=read_header(edf)
    ci=channels.index(EEG_CHANNEL);idx=header['labels'].index(EEG_CHANNEL)
    offsets=np.r_[0,np.cumsum(header['samples'])]
    data=np.memmap(edf,dtype='<i2',mode='r',offset=header['header_bytes'],shape=(header['records'],int(offsets[-1])))
    signal=np.array(data[:,offsets[idx]:offsets[idx+1]],dtype=float).ravel()
    signal-=header['dmin'][idx];signal*=(header['pmax'][idx]-header['pmin'][idx])/(header['dmax'][idx]-header['dmin'][idx]);signal+=header['pmin'][idx];signal*=1e-6
    raw=mne.io.RawArray(signal[None,:],mne.create_info([EEG_CHANNEL],1000,'eeg'),verbose='ERROR');del signal
    raw.resample(256,verbose='ERROR');raw.filter(.1,60,verbose='ERROR')
    clips=np.array([raw.get_data(start=e*7680,stop=(e+1)*7680)[0] for e in selected])
    with np.load(a.INPUT/SUBJECT/(EEG_CHANNEL+'.npz')) as f:spectra=f['spectra'][selected]*filt
    scores=model.transform(spectra)[:,1]
    np.testing.assert_allclose(scores,x[selected,ci],rtol=0,atol=1e-7)
    values=np.array([-6.,-3.,0.,3.,6.])
    prototypes=model.mean_[None,:]+values[:,None]*model.components_[1]
    assert np.all(prototypes>=0),'Chosen inverse features not nonnegative'
    np.testing.assert_allclose(model.mean_,np.exp(-frequency/20),rtol=0,atol=1e-12)
    np.savez(ROOT/'Figure_01_data.npz',frequency_Hz=frequency,selected_epochs=selected,EEG_clips_volts=clips,
        weighted_spectra=spectra,selected_channel_C1=scores,global_C1=global_c1,stages=stages,
        prototype_C1=values,prototype_features=prototypes)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'axes.titlesize':10,
        'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig=plt.figure(figsize=(7.2,9.8))
    for bottom,height in [(.655,.325),(.285,.345),(.025,.235)]:
        fig.add_artist(Rectangle((.065,bottom),.90,height,transform=fig.transFigure,color='#eeeeee',zorder=-10))
    fig.text(.08,.958,'(a)',fontsize=13,fontweight='bold')
    fig.text(.18,.959,'From a 30-second EEG epoch to C1',fontsize=11)
    colors=['#df8b21','#3274d9']
    eeglimit=max(abs(clips).max()*1e6,1.)*1.05
    spectral_limit=spectra[:,frequency>=.5].max()*1.08
    for col,(left,stage,color) in enumerate(zip([.15,.59],['Wake','N3'],colors)):
        ax=fig.add_axes([left,.835,.30,.095]);ax.plot(np.arange(7680)/256,clips[col]*1e6,color='black',lw=.45)
        ax.set(xlim=(0,30),ylim=(-eeglimit,eeglimit),xlabel='Time within epoch (s)',title=stage+' | '+EEG_CHANNEL)
        if col==0:ax.set_ylabel('EEG (µV)')
        else:ax.set_yticklabels([])
        fig.add_artist(FancyArrowPatch((left+.15,.808),(left+.15,.783),transform=fig.transFigure,arrowstyle='-|>',mutation_scale=16,color='black'))
        ax=fig.add_axes([left,.729,.30,.051]);ax.plot(frequency,spectra[col],color=color,lw=.7)
        ax.set(xlim=(.5,33.3),ylim=(0,spectral_limit),xlabel='Frequency (Hz)')
        if col==0:ax.set_ylabel('Weighted feature',fontsize=8)
        else:ax.set_yticklabels([])
        fig.text(left+.15,.667,'PCA → C1 = '+format(scores[col],'+.2f'),ha='center',fontsize=12,color=color)
    fig.text(.08,.609,'(b)',fontsize=13,fontweight='bold')
    fig.text(.18,.610,'Expert sleep stages and global C1 | '+SUBJECT,fontsize=11)
    time=np.arange(len(x))/120
    hyp=np.array([{'W':4,'R':3,'N1':2,'N2':1,'N3':0}.get(str(s),np.nan) for s in stages])
    axh=fig.add_axes([.15,.465,.74,.117]);axh.step(time,hyp,where='post',color='black',lw=.75)
    axh.set(yticks=[0,1,2,3,4],yticklabels=['N3','N2','N1','REM','W'],ylabel='Expert stage',xlim=(0,len(x)/120),ylim=(-.3,4.3))
    axh.tick_params(labelbottom=False)
    axg=fig.add_axes([.15,.326,.74,.117]);axg.plot(time,global_c1,color='black',lw=.7)
    axg.set(xlim=(0,len(x)/120),xlabel='Time from recording start (h)',ylabel='Global C1')
    axg.axhline(0,color='gray',lw=.5,alpha=.6)
    for epoch,color in zip(selected,colors):
        axg.scatter(time[epoch],global_c1[epoch],s=26,color=color,zorder=4)
        axh.scatter(time[epoch],hyp[epoch],s=26,color=color,zorder=4)
    fig.text(.08,.239,'(c)',fontsize=13,fontweight='bold')
    fig.text(.18,.240,'Spectral interpretation using the fixed ANPHY model',fontsize=11)
    ax=fig.add_axes([.15,.072,.74,.134])
    for low,high,label in [(.5,4,'δ'),(4,8,'θ'),(8,13,'α'),(13,30,'β'),(30,33.3,'γ')]:
        ax.axvline(low,color='#999999',lw=.5)
        ax.text((low+high)/2,1.025,label,transform=ax.get_xaxis_transform(),ha='center',fontsize=10)
    for value,feature,color in zip(values,prototypes,['#174cc1','#6d9ae6','black','#df8b21','#cb2e32']):
        ax.plot(frequency,feature,color=color,lw=1.05,label='C1 = '+format(value,'+g') if value else 'C1 = 0')
    ax.set(xlim=(.5,33.3),ylim=(0,prototypes[:,frequency>=.5].max()*1.08),xlabel='Frequency (Hz)',ylabel='Weighted spectral\nfeature (a.u.)')
    ax.legend(loc='upper right',fontsize=7,framealpha=.95)
    for suffix in ['pdf','svg','png']:
        fig.savefig(ROOT/('Figure_01_ANPHY.'+suffix),dpi=300)
    plt.close(fig)
    provenance=dict(subject=SUBJECT,electrode=EEG_CHANNEL,example_selection='Nearest to stage-specific median global C1 among original complete W/N3 maps',
        selected_epochs=selected,individual_C1=scores.tolist(),global_C1_selected=global_c1[selected].tolist(),prototype_C1=values.tolist(),
        panel_c='Model inverse with C0=0, other retained deviations zero; weighted feature = PCA mean + C1*second component',
        mean_exp_max_error=float(np.max(np.abs(model.mean_-np.exp(-frequency/20)))),
        inverse_min_feature=float(prototypes.min()),
        source_sha256={str(p):a.sha(p) for p in [Path(__file__),config/'filter.npy',config/'PCA_model.pkl',a.INPUT/SUBJECT/'C1_frozen.npz',a.INPUT/SUBJECT/(EEG_CHANNEL+'.npz')]},
        edf=dict(path=str(edf),size=edf.stat().st_size,mtime_ns=edf.stat().st_mtime_ns))
    a.write_json(ROOT/'Provenance.json',provenance)
    data._mmap.close()
    print('Figure 1 exported: PDF, SVG, PNG. Selected epochs:',selected,'C1:',scores)

if __name__=='__main__':main()
