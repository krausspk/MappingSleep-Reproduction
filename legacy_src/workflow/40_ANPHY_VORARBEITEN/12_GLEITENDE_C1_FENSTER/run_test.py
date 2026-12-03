"""One selected development transition; 30-second FFT windows every 5 seconds."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import sys,json,pickle,hashlib,ast,time
from pathlib import Path
import numpy as np
from scipy.signal import butter,lfilter
import mne
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(os.path.abspath(__file__)).parent
BASE=ROOT.parent;HNO=BASE.parent;OUT=ROOT/'Ergebnisse';OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(BASE/'09_BESTAETIGUNG_STARTBEREIT'));import analyze as a
sys.path.insert(0,str(HNO/'ANPHY_Pilot'));from pilot import read_header
SUBJECT='EPCTL11'

def main():
    config=BASE/'07_C1_BATCH/Konfiguration'
    with (config/'PCA_model.pkl').open('rb') as stream:model=pickle.load(stream)
    filt=np.load(config/'filter.npy');weight=filt*model.components_[1];offset=model.mean_@model.components_[1]
    with np.load(BASE/'09_BESTAETIGUNG_STARTBEREIT/Referenz.npz') as z:channels=z['channels'].tolist();loading=z['loading'].copy()
    x,stages=a.load_person(SUBJECT,channels);global_original=x.mean(1)
    known=np.isin(stages,a.STAGES)
    candidates=[(abs(np.median(global_original[e:e+4])-np.median(global_original[e-4:e])),e)
        for e in range(10,len(x)-12) if np.isfinite(x[e-10:e+12]).all() and known[e-10:e+12].all()]
    strength,episode=max(candidates,key=lambda pair:(pair[0],-pair[1]))
    starts=np.arange(episode*30-300,episode*30+301,5,dtype=int);anchor=starts%30==0
    original_indices=starts[anchor]//30
    edf=next((HNO/'ANPHY_Pilot'/SUBJECT).rglob('*.edf'));header=read_header(edf)
    # String avoids numpy's platform-dependent Path.resolve inside memmap.
    data=np.memmap(str(edf),dtype='<i2',mode='r',offset=header['header_bytes'],shape=(header['records'],int(header['samples'].sum())))
    offsets=np.r_[0,np.cumsum(header['samples'])];noise_b,noise_a=butter(6,[45/128,55/128],btype='band')
    mapping={label.upper().removesuffix('-REF').rstrip('-'):i for i,label in enumerate(header['labels'])}
    mapping={dict(T3='T7',T4='T8',T5='P7',T6='P8').get(label,label):idx for label,idx in mapping.items()}
    signature=hashlib.sha256((str(edf.stat().st_size)+str(edf.stat().st_mtime_ns)+str(starts.tolist())+hashlib.sha256(weight.tobytes()).hexdigest()).encode()).hexdigest()
    metrics=[];values=[];flags=[]
    for ci,name in enumerate(channels):
        dest=OUT/(name+'.npz')
        if dest.exists():
            with np.load(dest) as z:
                assert str(z['signature'])==signature
                values.append(z['C1'].copy());flags.append(z['flags'].copy());metrics.append(json.loads(str(z['metrics'])))
            print(ci+1,'/63',name,'aus Cache',flush=True);continue
        started=time.time();idx=mapping[name.upper()]
        assert header['units'][idx]=='uV' and header['samples'][idx]/header['duration']==1000
        signal=np.array(data[:,offsets[idx]:offsets[idx+1]],dtype=float).ravel()
        signal-=header['dmin'][idx];signal*=(header['pmax'][idx]-header['pmin'][idx])/(header['dmax'][idx]-header['dmin'][idx]);signal+=header['pmin'][idx];signal*=1e-6
        raw=mne.io.RawArray(signal[None,:],mne.create_info([name],1000,'eeg'),verbose='ERROR');del signal
        raw.resample(256,verbose='ERROR');raw.filter(.1,60,verbose='ERROR')
        whole=raw.get_data()[0,:len(x)*7680];epochs=whole.reshape(len(x),7680)
        original_flags=(np.max(np.abs(epochs),axis=1)>1e-3).astype(int)*2+(np.sqrt(np.mean(lfilter(noise_b,noise_a,epochs,axis=1)**2,axis=1))>1e-5).astype(int)*4
        with np.load(a.INPUT/SUBJECT/(name+'.npz')) as z:
            np.testing.assert_array_equal(original_flags,z['flags']);saved_features=z['spectra'][original_indices].copy()
        good=epochs[original_flags==0];mean=float(good.mean());std=float(good.std());del good
        windows=np.array([whole[start*256:(start+30)*256] for start in starts])
        flag=(np.max(np.abs(windows),axis=1)>1e-3).astype(int)*2+(np.sqrt(np.mean(lfilter(noise_b,noise_a,windows,axis=1)**2,axis=1))>1e-5).astype(int)*4
        features=np.sqrt(np.abs(np.fft.rfft((windows-mean)/std,axis=1)[:,:1000]))
        c1=features@weight-offset;c1[flag!=0]=np.nan
        feature_error=float(np.max(np.abs(features[anchor]-saved_features)))
        score_error=float(np.max(np.abs(c1[anchor]-x[original_indices,ci])))
        np.testing.assert_allclose(features[anchor],saved_features,rtol=0,atol=1e-7)
        np.testing.assert_allclose(c1[anchor],x[original_indices,ci],rtol=0,atol=1e-7)
        metric=dict(channel=name,mean_volts=mean,std_volts=std,feature_replay_error=feature_error,C1_replay_error=score_error)
        np.savez_compressed(dest,C1=c1,flags=flag,signature=np.array(signature),metrics=np.array(json.dumps(metric)))
        values.append(c1);flags.append(flag);metrics.append(metric)
        del raw,whole,epochs,windows,features
        print(ci+1,'/63',name,'replay',format(score_error,'.2g'),'|',round(time.time()-started,1),'s',flush=True)
    data._mmap.close()
    values=np.array(values).T;flags=np.array(flags).T
    wp,wn=a.weights(loading);complete=np.isfinite(values).all(1)
    front=values@wn;temp=values@wp;front[~complete]=np.nan;temp[~complete]=np.nan
    # Descriptive local lag profile, identical targets per lag; no short-snippet CV.
    old=BASE/'03_R1_ZEITVERLAEUFE/r1_temporal.py';tree=ast.parse(old.read_text(encoding='utf-8'))
    ns={'np':np,'MAX_LAG':6};wanted={'design','correlation'}
    exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in wanted],type_ignores=[]),str(old),'exec'),ns)
    def profile(first,second):
        t,predictors,target,lags=ns['design'](first,second,6)
        if len(t)<30:return dict(eligible_targets=len(t),insufficient=True)
        corr=ns['correlation'](predictors,target)
        return dict(eligible_targets=len(t),lags_seconds=(lags*5).tolist(),correlations=corr.tolist(),best_lag_seconds=int(lags[np.argmax(corr)]*5))
    result=profile(front,temp);difference=profile(np.r_[np.nan,np.diff(front)],np.r_[np.nan,np.diff(temp)])
    # Known shift checks the 5-second lag index/sign only, not physiological sensitivity.
    shifted=np.r_[np.nan,front[:-1]];control=profile(front,shifted);assert control['best_lag_seconds']==5
    time_axis=(starts+15-episode*30)/60
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(3,1,figsize=(10,8),gridspec_kw={'height_ratios':[.55,2,1.3]})
    fig.subplots_adjust(left=.10,right=.97,bottom=.09,top=.9,hspace=.65)
    stage_indices=np.arange(episode-10,episode+11)
    rank={'W':0,'R':1,'N1':2,'N2':3,'N3':4}
    axes[0].step((stage_indices*30-episode*30)/60,[rank[str(s)] for s in stages[stage_indices]],where='post',color='black')
    axes[0].set(yticks=range(5),yticklabels=['W','REM','N1','N2','N3'],xlim=(-5,5.5),ylabel='Stage');axes[0].invert_yaxis()
    for original,fine,color,label in [(x@wn,front,'#733b88','Frontal-weighted'),(x@wp,temp,'#267b3c','Temporal-weighted')]:
        axes[1].plot(time_axis,fine,color=color,lw=1.5,label=label+' | 5-second step')
        axes[1].scatter(time_axis[anchor],original[original_indices],facecolors='white',edgecolors=color,s=35,zorder=4,label=label+' | original 30-second grid')
    axes[1].set(xlim=(-5,5.5),ylabel='Original C1',xlabel='Time from selected transition (min)')
    axes[1].legend(fontsize=8,ncol=2);axes[1].grid(alpha=.2)
    for r,label,style in [(result,'Original curves','-'),(difference,'First differences','--')]:
        if not r.get('insufficient'):axes[2].plot(r['lags_seconds'],r['correlations'],style,label=label)
    axes[2].axvline(0,color='.6',lw=.8);axes[2].set(xlim=(-30,30),ylim=(-1.02,1.02),ylabel='Correlation',xlabel='Lag (s); positive = temporal follows frontal');axes[2].legend(fontsize=8);axes[2].grid(alpha=.2)
    fig.suptitle(SUBJECT+' | 30-second EEG windows every 5 seconds | development test',fontsize=13)
    fig.text(.5,.02,'Window centers shown. Overlapping windows are dependent; this is one selected transition.',ha='center',fontsize=9)
    for suffix in ['png','pdf','svg']:fig.savefig(OUT/('Gleitende_C1_Fenster.'+suffix),dpi=250)
    plt.close(fig)
    np.savez_compressed(OUT/'local_C1.npz',channels=channels,starts_seconds=starts,C1=values,flags=flags,front=front,temp=temp,original_epoch_indices=original_indices)
    summary=dict(subject=SUBJECT,transition_epoch=episode,transition_hours=episode*30/3600,
        selection='Largest absolute difference of consecutive 2-minute global C1 medians within fully valid scored +/-5-minute neighborhood in EPCTL11; no choice by regional lag.',selection_strength=float(strength),
        window_seconds=30,step_seconds=5,total_windows=len(starts),complete_windows=int(complete.sum()),original_grid_anchors=int(anchor.sum()),
        max_C1_replay_error=max(m['C1_replay_error'] for m in metrics),max_feature_replay_error=max(m['feature_replay_error'] for m in metrics),
        local_profile=result,first_difference_profile=difference,synthetic_shift_check=control,channel_metrics=metrics,
        EDF=dict(path=str(edf),bytes=edf.stat().st_size,mtime_ns=edf.stat().st_mtime_ns),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/'Resultate.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['channel_metrics','synthetic_shift_check']},indent=2),flush=True)

if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:print('Unterbrochen; fertige Kanalergebnisse bleiben erhalten. Neustart setzt fort.',flush=True);sys.exit(130)
