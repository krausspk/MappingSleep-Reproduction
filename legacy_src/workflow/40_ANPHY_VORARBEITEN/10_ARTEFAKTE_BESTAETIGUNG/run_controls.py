"""Transfer existing auxiliary and EOG sensitivities to the 21 confirmation nights."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import ast,json,sys,pickle,zipfile,signal,time
from pathlib import Path
import numpy as np
import mne
from scipy.signal import butter,sosfiltfilt,lfilter,resample_poly
from scipy.stats import rankdata
ROOT=Path(os.path.abspath(__file__)).parent
BASE=ROOT.parent
sys.path.insert(0,str(BASE/'07_C1_BATCH'));import anphy_c1_batch as batch
sys.path.insert(0,str(BASE/'09_BESTAETIGUNG_STARTBEREIT'));import analyze as analysis
OUT=ROOT/'Ergebnisse';OUT.mkdir(exist_ok=True)
WORK=ROOT/'Arbeitsdaten';WORK.mkdir(exist_ok=True)
VARIANTS=['diff_restd','two_restd','diff_fixedstd','two_fixedstd']
STOP=False
STAGES=analysis.STAGES
FEATURE_PARAMETERS={'fs':256}

def functions(path,names):
    tree=ast.parse(path.read_text(encoding='utf-8'))
    selected=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    if len(selected)!=len(names):raise RuntimeError('Functions missing')
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(path),'exec'),globals())

functions(BASE/'05_EOG_EMG_KONTROLLE/auxiliary_control.py',['epoch_rms','curve_basis','ridge_predict','corr','partial_rank','block_models'])
functions(BASE/'06_EOG_BEREINIGUNG/clean_eog.py',['process_signal','regression','score_epochs'])
FS=256

def stop(signum,frame):
    global STOP
    if STOP:raise KeyboardInterrupt
    STOP=True
    print('Stopp nach aktuellem Kanal angefordert.',flush=True)

def stopping():return STOP or (ROOT/'STOP.txt').exists()

def save(path,**data):batch.save_npz(path,**data)

def prepare(subject,archive,ref,signature):
    folder=OUT/subject;folder.mkdir(exist_ok=True)
    statepath=folder/'checkpoint.json'
    state=analysis.read_json(statepath) if statepath.exists() else dict(signature=signature,channels={})
    if state['signature']!=signature:raise RuntimeError('Checkpoint version mismatch: '+subject)
    final=folder/'complete.json'
    if final.exists():
        check=analysis.read_json(final)
        if check['signature']==signature and check['sha256']==batch.sha(folder/'clean_C1.npz'):
            return True
    batch.WORK=WORK;batch.STOP=ROOT/'STOP.txt'
    verified=analysis.read_json(batch.PILOT/'anphy_verified_downloads.json')
    record=dict(batch.verify_archive(archive,verified),filename=archive.name)
    with zipfile.ZipFile(archive) as z:member=next(i for i in z.infolist() if i.filename.lower().endswith('.edf'))
    edf=batch.extract_edf(subject,record,member)
    if edf is None:return False
    h=batch.read_header(edf);offsets=np.r_[0,np.cumsum(h['samples'])]
    mm=np.memmap(edf,dtype='<i2',mode='r',offset=h['header_bytes'],shape=(h['records'],int(offsets[-1])))
    mapping={batch.canonical(n):i for i,n in enumerate(h['labels'])}
    channels=ref['channels'].tolist()
    original,stages=analysis.load_person(subject,channels);ne=len(original)
    official=mne.io.read_raw_edf(str(edf),preload=False,verbose='ERROR')
    def read(name):
        i=mapping[batch.canonical(name)]
        assert h['samples'][i]/h['duration']==1000
        v=np.array(mm[:,offsets[i]:offsets[i+1]],dtype=float).ravel()
        clip=((v<=h['dmin'][i])|(v>=h['dmax'][i]))[:ne*30000].reshape(ne,30000).mean(axis=1)
        v-=h['dmin'][i];v*=(h['pmax'][i]-h['pmin'][i])/(h['dmax'][i]-h['dmin'][i]);v+=h['pmin'][i]
        assert h['units'][i] in ('uV','?')
        error=max(float(np.max(np.abs(v[s:s+1000]-official.get_data(picks=[i],start=s,stop=s+1000)[0]*(1e6 if h['units'][i]=='uV' else 1)))) for s in (0,len(v)//2,len(v)-1000))
        assert error<1e-6,(subject,name,error)
        return v,clip
    auxpath=folder/'auxiliary.npz'
    if auxpath.exists() and state.get('aux_sha256')==batch.sha(auxpath):
        with np.load(auxpath) as f:aux={k:f[k].copy() for k in f.files}
    else:
        signals={};clips={}
        for name in ['EOG1','EOG2','ChEMG1','ChEMG2']:
            v,cl=read(name);signals[name]=resample_poly(v,32,125);clips[name]=cl
        aux={}
        for prefix,names,band,notch in [('EOG',['EOG1','EOG2'],[.3,5],False),('EMG',['ChEMG1','ChEMG2'],[20,100],True)]:
            rms=[epoch_rms(signals[n],ne,band,notch) for n in names]
            aux[prefix+'_RMS']=epoch_rms(signals[names[0]]-signals[names[1]],ne,band,notch)
            aux[prefix+'_individual_RMS']=np.sqrt((rms[0]**2+rms[1]**2)/2)
            aux[prefix+'_clip']=np.maximum(clips[names[0]],clips[names[1]])
        save(auxpath,**aux);state['aux_sha256']=batch.sha(auxpath);batch.save_json(statepath,state)
    del aux
    lowfilter=butter(4,[.3,5],fs=256,btype='band',output='sos')
    eyes=[]
    for name in ['EOG1','EOG2']:
        v,_=read(name)
        if h['units'][mapping[name]]=='uV':v*=1e-6
        eyes.append(process_signal(v,name));del v
    eye=sosfiltfilt(lowfilter,np.array(eyes),axis=1)[:,:ne*7680];del eyes
    pred=np.stack([eye[0]-eye[1],(eye[0]+eye[1])/2],axis=1);del eye
    pred/=pred.std(axis=0)
    pe=pred.reshape(ne,7680,2);eyer=np.sqrt((pe[:,:,0]**2).mean(axis=1))
    complete=np.isfinite(original).all(axis=1);training=np.zeros(ne,bool)
    for stage in ['W','N1']:
        select=complete&(stages==stage)
        if select.any():training|=select&(eyer>=np.median(eyer[select]))
    with (batch.CONFIG/'PCA_model.pkl').open('rb') as f:model=pickle.load(f)
    weight=np.load(batch.CONFIG/'filter.npy')*model.components_[1];offset=float(model.mean_@model.components_[1])
    b,a=butter(6,[45/128,55/128],btype='band')
    for ci,name in enumerate(channels):
        if stopping():official.close();mm._mmap.close();return False
        dest=folder/(name+'.npz')
        if name in state['channels'] and dest.exists() and state['channels'][name]==batch.sha(dest):continue
        print(subject,ci+1,'/63',name,flush=True)
        v,_=read(name);assert h['units'][mapping[name.upper()]]=='uV';v*=1e-6
        eeg=process_signal(v,name);del v
        epochs=eeg[:ne*7680].reshape(ne,7680);valid=np.isfinite(original[:,ci])
        if not valid.any():raise RuntimeError('No valid EEG: '+subject+' '+name)
        mean,std=epochs[valid].mean(),epochs[valid].std()
        replay,features=score_epochs(epochs,mean,std,weight,offset)
        with np.load(analysis.INPUT/subject/(name+'.npz')) as cached:expected=cached['spectra']
        fe=float(np.max(np.abs(features[valid]-expected[valid])));ce=float(np.max(np.abs(replay[valid]-original[valid,ci])))
        assert fe<1e-7 and ce<1e-7,(subject,name,fe,ce)
        del expected,features,replay
        train=training&valid;scores={}
        if train.sum()<15:
            scores={v:np.full(ne,np.nan) for v in VARIANTS}
        else:
            low=sosfiltfilt(lowfilter,eeg)[:ne*7680].reshape(ne,7680)
            tx,ty=pe[train].reshape(-1,2),low[train].ravel();del low
            for count,prefix in [(1,'diff'),(2,'two')]:
                beta,center=regression(tx[:,:count],ty)
                cleaned=epochs-((pred[:,:count]-center)@beta).reshape(ne,7680)
                cm,cs=cleaned[valid].mean(),cleaned[valid].std()
                ok=valid&(np.max(np.abs(cleaned),axis=1)<=1e-3)&(np.sqrt(np.mean(lfilter(b,a,cleaned,axis=1)**2,axis=1))<=1e-5)
                for suffix,m,s in [('restd',cm,cs),('fixedstd',mean,std)]:
                    vals,_=score_epochs(cleaned,m,s,weight,offset);vals[~ok]=np.nan;scores[prefix+'_'+suffix]=vals
                del cleaned
        save(dest,**scores,training_epochs=int(train.sum()),feature_error=fe,C1_error=ce)
        state['channels'][name]=batch.sha(dest);batch.save_json(statepath,state)
        del eeg,epochs,scores
    arrays={v:np.column_stack([np.load(folder/(n+'.npz'))[v] for n in channels]) for v in VARIANTS}
    save(folder/'clean_C1.npz',**arrays,original=original,channels=np.array(channels),stages=stages)
    batch.save_json(final,dict(signature=signature,sha256=batch.sha(folder/'clean_C1.npz')))
    official.close();mm._mmap.close();batch.cleanup_edf(subject)
    return True

def main():
    import msvcrt
    with (ROOT/'run.lock').open('a+b') as lock:
        lock.seek(0)
        if not lock.read(1):lock.write(b'0');lock.flush()
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        signal.signal(signal.SIGINT,stop)
        source=analysis.verify_protocol();analysis.verify_readiness()
        hashes=analysis.verify_inputs(source['confirmation']);ref=analysis.reference()
        recipe=dict(code=batch.sha(Path(__file__)),protocol=batch.sha(ROOT/'Protokoll.md'),
            functions={str(p):batch.sha(p) for p in [BASE/'05_EOG_EMG_KONTROLLE/auxiliary_control.py',BASE/'06_EOG_BEREINIGUNG/clean_eog.py']},
            reference=batch.sha(analysis.ROOT/'Referenz.npz'))
        archives=dict(batch.archive_list())
        for subject in source['confirmation']:
            if stopping():return
            if not prepare(subject,archives[subject],ref,dict(recipe=recipe,input=hashes[subject])):return
        print('Alle 21 Bereinigungen fertig.',flush=True)
        import summarize_controls
        summarize_controls.main()

if __name__=='__main__':
    log=(ROOT/'run.log').open('a',encoding='utf-8',buffering=1)
    sys.stdout=batch.Tee(sys.stdout,log);sys.stderr=batch.Tee(sys.stderr,log)
    try:main()
    except KeyboardInterrupt:print('Gestoppt; Kanal-Checkpoints bleiben erhalten.');sys.exit(130)
