"""Independent reference/normalization sensitivity, using fixed spectral/R1 models."""
import os
for _key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[_key] = '1'
import argparse
import gc
import json
import pickle
import signal
import sys
from pathlib import Path
import numpy as np

ROOT = Path(os.path.abspath(__file__)).parent
HNO = ROOT.parents[1]
sys.path.insert(0,str(ROOT.parent/'01_ARTIFACT_ICA'))
import run_ica as helper
for _key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[_key] = '1'
# These assignments only affect this process, not the running ICA worker.
helper.ROOT = ROOT
helper.OUT = ROOT/'Ergebnisse'
helper.WORK = ROOT/'Arbeitsdaten'
OUT, WORK = helper.OUT, helper.WORK
STAGES = helper.STAGES
VARIANTS = ['original','stored_night','car_night','stored_balanced','car_balanced']
NS = helper.NS


def pooled_moments(epoch_mean, epoch_variance, selected):
    if not np.any(selected):
        raise ValueError('No calibration epochs')
    mean = float(np.mean(epoch_mean[selected]))
    # Stable form of E[var] + var[E], avoiding subtraction of large squares.
    variance = float(np.mean(epoch_variance[selected])+np.mean((epoch_mean[selected]-mean)**2))
    return mean, variance


def balanced_moments(epoch_mean, epoch_variance, stages, selected, min_epochs=30):
    means, variances = [], []
    for stage in ['N2','N3']:
        take = selected & (stages==stage)
        if take.sum()<min_epochs:
            raise ValueError('Insufficient '+stage+' calibration epochs')
        mean, var = pooled_moments(epoch_mean, epoch_variance, take)
        means.append(mean);variances.append(var)
    mean = (means[0]+means[1])/2
    variance = (variances[0]+variances[1])/2+(means[0]-means[1])**2/4
    return float(mean), float(variance)


def normalizers(epochs, stages, selected):
    means, variances = epochs.mean(axis=1), epochs.var(axis=1)
    result = {}
    for name, pair in [('night',pooled_moments(means,variances,selected)),
                       ('balanced',balanced_moments(means,variances,stages,selected))]:
        mean, variance = pair
        if not np.isfinite(variance) or variance<=0:
            raise ValueError('Zero/nonfinite calibration variance')
        result[name] = (mean,float(np.sqrt(variance)))
    return result


def car(data):
    return data-data.mean(axis=0,keepdims=True)


def state_for(subject):
    folder, work = OUT/subject, WORK/subject
    folder.mkdir(parents=True,exist_ok=True);work.mkdir(parents=True,exist_ok=True)
    signature = helper.signature(subject)
    signature['reference_runner'] = helper.sha(Path(__file__))
    path = folder/'checkpoint.json'
    if path.exists():
        state = json.loads(path.read_text(encoding='utf-8'))
        if state['signature']!=signature:
            raise RuntimeError('Code/protocol/input changed: '+subject)
    else:
        state = dict(signature=signature,prepared={},channels={})
        helper.savej(path,state)
    return folder, work, state


def process(subject):
    folder,work,state = state_for(subject)
    complete_file = folder/'complete.json'
    if complete_file.exists():
        done = json.loads(complete_file.read_text())
        if helper.valid_cache(folder/'C1_variants.npz',done['sha256']):
            helper.log(subject,'bereits fertig')
            return True
        raise RuntimeError('Final checksum mismatch '+subject)
    with np.load(helper.REFPATH) as f:
        channels = f['channels'].tolist()
    with np.load(helper.INPUT/subject/'C1_frozen.npz') as f:
        order=[f['channels'].tolist().index(c) for c in channels]
        original,stages=f['C1'][:,order].copy(),f['stages'].copy()
    ne=len(stages)
    full=np.isfinite(original).all(1)
    if min(np.sum(full&(stages=='N2')),np.sum(full&(stages=='N3')))<30:
        raise RuntimeError('Insufficient N2/N3 calibration support '+subject)
    if not helper.preprocess(subject,folder,work,state,channels,ne) or helper.stopping():
        return False
    refpath=work/'CAR_reference.npy'
    if helper.valid_cache(refpath,state.get('reference_sha')):
        reference=np.load(refpath)
    else:
        reference=np.zeros(ne*NS)
        for name in channels:
            signal_data=np.load(work/(name+'.npy'),mmap_mode='r')
            reference+=signal_data/63
            del signal_data
        with refpath.with_suffix('.partial').open('wb') as f:
            np.save(f,reference)
        os.replace(refpath.with_suffix('.partial'),refpath)
        state['reference_sha']=helper.sha(refpath)
        helper.savej(folder/'checkpoint.json',state)
    with (helper.CONFIG/'PCA_model.pkl').open('rb') as f:
        model=pickle.load(f)
    weight=np.load(helper.CONFIG/'filter.npy')*model.components_[1]
    offset=float(model.mean_@model.components_[1])
    for ci,name in enumerate(channels):
        if helper.stopping():
            return False
        dest=folder/(name+'.npz')
        if helper.valid_cache(dest,state['channels'].get(name)):
            continue
        data=np.load(work/(name+'.npy'),mmap_mode='r')
        epochs=data.reshape(ne,NS)
        valid=np.isfinite(original[:,ci])
        mean,std=float(epochs[valid].mean()),float(epochs[valid].std())
        replay=helper.c1(epochs,mean,std,weight,offset)
        error=float(np.max(np.abs(replay[valid]-original[valid,ci])))
        assert error<1e-7,(subject,name,error)
        results=dict(replay_error=error,original_mean=mean,original_std=std)
        for prefix,voltages in [('stored',epochs),('car',(np.array(data)-reference).reshape(ne,NS))]:
            norms=normalizers(voltages,stages,full)
            good=helper.quality(voltages,full if prefix=='car' else valid)
            for norm,(mu,sigma) in norms.items():
                key=prefix+'_'+norm
                values=helper.c1(voltages,mu,sigma,weight,offset)
                values[~good]=np.nan
                results[key]=values
                results[key+'_mean']=mu
                results[key+'_std']=sigma
        helper.batch.save_npz(dest,**results)
        state['channels'][name]=helper.sha(dest)
        helper.savej(folder/'checkpoint.json',state)
        if ci%5==0 or ci==62:
            helper.log(subject,'Referenz/Normierung',ci+1,'/63',name,'Replay',error)
    arrays={}
    for variant in VARIANTS[1:]:
        values=[]
        for name in channels:
            with np.load(folder/(name+'.npz')) as f:
                values.append(f[variant].copy())
        arrays[variant]=np.column_stack(values)
        assert not np.any(np.isfinite(arrays[variant])&~np.isfinite(original))
    helper.batch.save_npz(folder/'C1_variants.npz',original=original,stages=stages,
                          channels=np.array(channels),**arrays)
    helper.savej(complete_file,dict(subject=subject,signature=state['signature'],
                                   sha256=helper.sha(folder/'C1_variants.npz')))
    helper.log(subject,'REFERENZ/NORMIERUNG FERTIG')
    return True


def cleanup(subject):
    work=WORK/subject
    with np.load(helper.REFPATH) as f:
        names=f['channels'].tolist()+['EOG1','EOG2','ChEMG1','ChEMG2']
    gc.collect()
    for filename in [n+'.npy' for n in names]+['CAR_reference.npy','recording.edf','extraction.json']:
        (work/filename).unlink(missing_ok=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--subjects',nargs='+',default=['EPCTL11'])
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True);WORK.mkdir(exist_ok=True)
    source=json.loads((helper.BASE/'08_BESTAETIGUNGSPROTOKOLL/Quellstand.json').read_text())
    allowed=source['development']+source['confirmation']
    if any(s not in allowed for s in args.subjects):
        raise ValueError('Unknown subject')
    with (ROOT/'run.lock').open('a+b') as lock:
        lock.seek(0)
        if not lock.read(1):
            lock.write(b'0');lock.flush()
        lock.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        signal.signal(signal.SIGINT,helper.control)
        for subject in args.subjects:
            if helper.stopping():
                break
            helper.log('Beginne Referenz/Normierung',subject)
            if not process(subject):
                break
            cleanup(subject)
            import summarize_reference
            summarize_reference.main()


if __name__=='__main__':
    with (ROOT/'run.log').open('a',encoding='utf-8',buffering=1) as log:
        sys.stdout=helper.batch.Tee(sys.stdout,log)
        sys.stderr=helper.batch.Tee(sys.stderr,log)
        try:
            main()
        except KeyboardInterrupt:
            print('Gestoppt; fertige Checkpoints bleiben erhalten.')
            sys.exit(130)
        except Exception:
            import traceback
            traceback.print_exc()
            sys.exit(1)
        finally:
            sys.stdout=sys.__stdout__;sys.stderr=sys.__stderr__
