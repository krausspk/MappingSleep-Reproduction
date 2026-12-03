"""Read baseline preprocessing caches without changing the running baseline job."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import json
import pickle
import sys
import time
from pathlib import Path
import numpy as np
from scipy.signal.windows import hann
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'01_ARTIFACT_ICA'))
import run_ica as helper
SOURCE=ROOT.parent/'04_SPECTRAL_BASELINES'
OUT=ROOT/'Ergebnisse';OUT.mkdir(exist_ok=True)
WINDOW=hann(helper.NS,sym=False);WINDOW/=np.sqrt(np.mean(WINDOW**2))

def project(epochs,mean,sd,weight,offset,window):
    features=np.sqrt(np.abs(np.fft.rfft(((epochs-mean)/sd)*window,axis=1)[:,:1000]))
    return features@weight-offset

def process(subject):
    src=SOURCE/'Arbeitsdaten'/subject;cache=SOURCE/'Ergebnisse'/subject/'checkpoint.json'
    folder=OUT/subject;folder.mkdir(exist_ok=True)
    with np.load(helper.REFPATH) as f:channels=f['channels'].tolist()
    with np.load(helper.INPUT/subject/'C1_frozen.npz') as f:
        order=[f['channels'].tolist().index(c) for c in channels]
        original=f['C1'][:,order].copy();stages=f['stages'].copy()
    sig=dict(code=helper.sha(Path(__file__)),protocol=helper.sha(ROOT/'Protokoll.md'),
             original=helper.sha(helper.INPUT/subject/'C1_frozen.npz'),reference=helper.sha(helper.REFPATH),
             model=helper.sha(helper.CONFIG/'PCA_model.pkl'),filter=helper.sha(helper.CONFIG/'filter.npy'))
    complete=folder/'complete.json'
    if complete.exists():
        done=json.loads(complete.read_text());assert done['signature']==sig
        assert helper.sha(folder/'Hann_C1.npz')==done['sha256'];return True
    statefile=folder/'checkpoint.json'
    state=json.loads(statefile.read_text()) if statefile.exists() else dict(signature=sig,channels={})
    assert state['signature']==sig
    if not cache.exists():return False
    source=json.loads(cache.read_text())
    assert source['signature']['original']==sig['original'] and source['signature']['reference']==sig['reference']
    assert source['signature']['model']==sig['model'] and source['signature']['filter']==sig['filter']
    assert source['signature']['code']==helper.sha(SOURCE/'run_baselines.py')
    if not all(c in source['prepared'] for c in channels):return False
    with (helper.CONFIG/'PCA_model.pkl').open('rb') as f:model=pickle.load(f)
    weight=np.load(helper.CONFIG/'filter.npy')*model.components_[1];offset=float(model.mean_@model.components_[1])
    for ci,c in enumerate(channels):
        if (ROOT/'STOP.txt').exists():return False
        dest=folder/(c+'.npz')
        if helper.valid_cache(dest,state['channels'].get(c)):continue
        path=src/(c+'.npy')
        try:
            assert helper.sha(path)==source['prepared'][c]
            epoch=np.load(path,mmap_mode='r').reshape(len(stages),helper.NS)
        except FileNotFoundError:return False
        good=np.isfinite(original[:,ci]);mu=float(epoch[good].mean());sd=float(epoch[good].std())
        replay=helper.c1(epoch,mu,sd,weight,offset)
        error=float(np.max(np.abs(replay[good]-original[good,ci])));assert error<1e-7
        value=project(epoch,mu,sd,weight,offset,WINDOW);value[~good]=np.nan
        helper.batch.save_npz(dest,C1=value,replay_error=error,source_cache_sha256=np.array(source['prepared'][c]))
        state['channels'][c]=helper.sha(dest);helper.savej(statefile,state)
        if ci%10==0 or ci==62:helper.log(subject,'Hann',ci+1,'/63',c,'Replay',error)
        del epoch
    columns=[]
    for c in channels:
        with np.load(folder/(c+'.npz')) as f:columns.append(f['C1'].copy())
    helper.batch.save_npz(folder/'Hann_C1.npz',original=original,hann=np.column_stack(columns),stages=stages,channels=np.array(channels))
    helper.savej(complete,dict(signature=sig,sha256=helper.sha(folder/'Hann_C1.npz')))
    return True

def main():
    source=json.loads((helper.BASE/'08_BESTAETIGUNGSPROTOKOLL/Quellstand.json').read_text())
    people=source['development']+source['confirmation']
    with (ROOT/'worker.lock').open('a+b') as handle:
        import fcntl
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not (ROOT/'STOP.txt').exists():
            completed=[]
            for p in people:
                with threadpool_limits(limits=1):finished=process(p)
                if finished:completed.append(p)
            helper.savej(ROOT/'status.json',dict(completed=completed,expected=28,updated=time.strftime('%Y-%m-%d %H:%M:%S')))
            if len(completed)==28:
                import summarize_hann
                summarize_hann.main();return
            base_status=SOURCE/'server_status.json'
            if base_status.exists() and json.loads(base_status.read_text()).get('finished'):
                helper.log('Baseline worker ended; uncaptured caches need separate preprocessing:',[p for p in people if p not in completed])
                return
            time.sleep(30)

if __name__=='__main__':main()
