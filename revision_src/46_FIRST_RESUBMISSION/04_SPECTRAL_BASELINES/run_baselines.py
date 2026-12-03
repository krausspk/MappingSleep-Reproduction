"""Frozen-model comparison with fixed spectral baselines; resumable CPU worker."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
import argparse
import gc
import json
import pickle
import signal
import sys
import time
import warnings
from pathlib import Path
import numpy as np
import scipy
from scipy.signal import welch

ROOT=Path(__file__).resolve().parent
if (ROOT/'Dependencies').exists():sys.path.insert(0,str(ROOT/'Dependencies'))
with warnings.catch_warnings():
    warnings.simplefilter('ignore',DeprecationWarning)
    import fooof
    from fooof import FOOOF
    from fooof.core.errors import FOOOFError
assert fooof.__version__=='1.1.1'
sys.path.insert(0,str(ROOT.parent/'01_ARTIFACT_ICA'))
import run_ica as helper
from threadpoolctl import threadpool_limits
helper.ROOT=ROOT
helper.OUT=ROOT/'Ergebnisse';helper.WORK=ROOT/'Arbeitsdaten'
OUT,WORK=helper.OUT,helper.WORK
STAGES=helper.STAGES
MEASURES=['C1','neg_log_delta_beta','neg_exponent']
SETTINGS=dict(peak_width_limits=[1.,6.],max_n_peaks=6,min_peak_height=.1,
              peak_threshold=2.,aperiodic_mode='fixed',verbose=False)

def spectral_features(epochs):
    f,p=welch(epochs,fs=256,window='hann',nperseg=1024,noverlap=512,nfft=1024,
              detrend='constant',return_onesided=True,scaling='density',axis=-1,average='mean')
    take=(f>=.5)&(f<=30)
    return f[take],p[...,take]

def log_ratio(f,p):
    powers=[]
    for low,high in [(.5,4),(15,30)]:
        take=(f>=low)&(f<=high)
        powers.append(np.trapz(p[...,take],f[take],axis=-1))
    d,b=powers
    with np.errstate(divide='ignore',invalid='ignore'):
        value=-np.log(d/b)
    value=np.where(np.isfinite(value)&(d>0)&(b>0),value,np.nan)
    return value,d,b

def fit_spectrum(f,p):
    # Status: 0 not requested, 1 valid numeric fit, 2 invalid PSD, 3 failed model.
    result=dict(status=2,exponent=np.nan,offset=np.nan,r_squared=np.nan,error=np.nan,
                n_peaks=0,gaussians=np.full((6,3),np.nan))
    if not np.all(np.isfinite(p)) or np.any(p<=0):return result
    fm=FOOOF(**SETTINGS)
    try:
        fm.fit(f,p,[2,30])
    except FOOOFError:
        result['status']=3
        return result
    if (not fm.has_model or not np.isfinite(fm.aperiodic_params_).all()
        or not np.isfinite(fm.fooofed_spectrum_).all()
        or not np.isfinite(fm.r_squared_) or not np.isfinite(fm.error_)):
        result['status']=3
        return result
    result.update(status=1,exponent=float(fm.aperiodic_params_[1]),
                  offset=float(fm.aperiodic_params_[0]),r_squared=float(fm.r_squared_),
                  error=float(fm.error_),n_peaks=int(fm.n_peaks_))
    result['gaussians'][:fm.n_peaks_]=fm.gaussian_params_
    return result

def signature(subject):
    return dict(code=helper.sha(Path(__file__)),protocol=helper.sha(ROOT/'Protokoll.md'),
                helper=helper.sha(Path(helper.__file__)),batch=helper.sha(Path(helper.batch.__file__)),
                original=helper.sha(helper.INPUT/subject/'C1_frozen.npz'),reference=helper.sha(helper.REFPATH),
                model=helper.sha(helper.CONFIG/'PCA_model.pkl'),filter=helper.sha(helper.CONFIG/'filter.npy'),
                versions=dict(python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__,
                              mne=helper.mne.__version__,fooof=fooof.__version__))

def process(subject,max_channels=None):
    folder,work=OUT/subject,WORK/subject
    folder.mkdir(parents=True,exist_ok=True);work.mkdir(parents=True,exist_ok=True)
    sig=signature(subject);checkpoint=folder/'checkpoint.json'
    if checkpoint.exists():
        state=json.loads(checkpoint.read_text());assert state['signature']==sig,'Changed inputs/code: '+subject
    else:
        state=dict(signature=sig,prepared={},channels={});helper.savej(checkpoint,state)
    if (folder/'complete.json').exists():
        done=json.loads((folder/'complete.json').read_text())
        assert done['signature']==sig and helper.valid_cache(folder/'baselines.npz',done['sha256'])
        helper.log(subject,'BASELINES bereits fertig');return True
    with np.load(helper.REFPATH) as f:channels=f['channels'].tolist()
    with np.load(helper.INPUT/subject/'C1_frozen.npz') as f:
        order=[f['channels'].tolist().index(c) for c in channels]
        original=f['C1'][:,order].copy();stages=f['stages'].copy()
    ne=len(stages);requested=np.isfinite(original).all(1)&np.isin(stages,STAGES)
    if not helper.preprocess(subject,folder,work,state,channels,ne):return False
    with (helper.CONFIG/'PCA_model.pkl').open('rb') as f:model=pickle.load(f)
    weight=np.load(helper.CONFIG/'filter.npy')*model.components_[1];offset=float(model.mean_@model.components_[1])
    started=time.monotonic()
    for ci,name in enumerate(channels):
        if helper.stopping():return False
        if max_channels is not None and ci>=max_channels:return False
        dest=folder/(name+'.npz')
        if helper.valid_cache(dest,state['channels'].get(name)):continue
        epoch=np.load(work/(name+'.npy'),mmap_mode='r').reshape(ne,helper.NS)
        valid=np.isfinite(original[:,ci]);mu=float(epoch[valid].mean());sd=float(epoch[valid].std())
        replay=helper.c1(epoch,mu,sd,weight,offset)
        error=float(np.max(np.abs(replay[valid]-original[valid,ci])))
        assert error<1e-7,(subject,name,error)
        indices=np.flatnonzero(requested);freq,power=spectral_features(epoch[indices])
        nr,d,b=log_ratio(freq,power)
        arrays={k:np.full(ne,np.nan) for k in ['neg_log_delta_beta','delta_power','beta_power','exponent','offset','r_squared','error']}
        arrays.update(status=np.zeros(ne,np.uint8),n_peaks=np.zeros(ne,np.uint8),gaussians=np.full((ne,6,3),np.nan))
        arrays['neg_log_delta_beta'][indices]=nr;arrays['delta_power'][indices]=d;arrays['beta_power'][indices]=b
        for j,k in enumerate(indices):
            fitted=fit_spectrum(freq,power[j])
            for key in ['status','exponent','offset','r_squared','error','n_peaks','gaussians']:arrays[key][k]=fitted[key]
        examples=[]
        for stage in STAGES:
            stage_indices=np.flatnonzero(stages[indices]==stage)
            if len(stage_indices):examples.extend(stage_indices[np.unique([0,len(stage_indices)//2,len(stage_indices)-1])].tolist())
        arrays.update(replay_error=error,frequencies=freq,example_epochs=indices[examples],
                      example_power=power[examples] if name in ['Fp1','Cz','T7'] else np.empty((0,len(freq))))
        if name not in ['Fp1','Cz','T7']:arrays['example_epochs']=np.array([],int)
        helper.batch.save_npz(dest,**arrays)
        state['channels'][name]=helper.sha(dest);helper.savej(checkpoint,state)
        helper.log(subject,'Baselinekanal',ci+1,'/63',name,'Fits',int((arrays['status']==1).sum()),'/',len(indices),
                   'Replay',error,'Sekunden',round(time.monotonic()-started,1))
        del epoch,power;gc.collect()
    results={k:[] for k in MEASURES[1:]+['r_squared','error','status']}
    for name in channels:
        with np.load(folder/(name+'.npz')) as f:
            results['neg_log_delta_beta'].append(f['neg_log_delta_beta'].copy())
            results['neg_exponent'].append(-f['exponent'].copy())
            for key in ['r_squared','error','status']:results[key].append(f[key].copy())
    for key in results:results[key]=np.column_stack(results[key])
    helper.batch.save_npz(folder/'baselines.npz',C1=original,stages=stages,channels=np.array(channels),**results)
    helper.savej(folder/'complete.json',dict(subject=subject,signature=sig,sha256=helper.sha(folder/'baselines.npz')))
    helper.log(subject,'BASELINES FERTIG')
    return True

def cleanup(subject):
    # Only this worker's own generated cache files, never archives or original EDFs.
    with np.load(helper.REFPATH) as f:names=f['channels'].tolist()+['EOG1','EOG2','ChEMG1','ChEMG2']
    gc.collect()
    for name in [c+'.npy' for c in names]+['recording.edf','extraction.json']:
        (WORK/subject/name).unlink(missing_ok=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--subjects',nargs='+',default=['EPCTL11'])
    parser.add_argument('--max-channels',type=int);args=parser.parse_args()
    source=json.loads((helper.BASE/'08_BESTAETIGUNGSPROTOKOLL/Quellstand.json').read_text())
    assert all(p in source['development']+source['confirmation'] for p in args.subjects)
    OUT.mkdir(exist_ok=True);WORK.mkdir(exist_ok=True)
    # Separate per-person lock allows bounded parallel nights, never duplicate fits.
    signal.signal(signal.SIGINT,helper.control);signal.signal(signal.SIGTERM,helper.control)
    for subject in args.subjects:
        if helper.stopping():break
        with (OUT/(subject+'.lock')).open('a+b') as handle:
            handle.seek(0)
            if not handle.read(1):handle.write(b'0');handle.flush()
            handle.seek(0)
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with threadpool_limits(limits=1):finished=process(subject,args.max_channels)
            if finished:cleanup(subject)
            else:break

if __name__=='__main__':
    with (ROOT/'run.log').open('a',encoding='utf-8',buffering=1) as log:
        sys.stdout=helper.batch.Tee(sys.stdout,log);sys.stderr=helper.batch.Tee(sys.stderr,log)
        try:
            main()
        except Exception:
            import traceback
            traceback.print_exc()
            sys.exit(1)
        finally:
            sys.stdout=sys.__stdout__;sys.stderr=sys.__stderr__
