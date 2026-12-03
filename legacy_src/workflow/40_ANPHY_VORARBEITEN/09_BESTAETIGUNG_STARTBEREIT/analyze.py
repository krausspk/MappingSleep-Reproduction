"""Protocol v1 analysis. Default: development only. Confirmation is explicit."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import csv
import hashlib
import json
import platform
import signal
import sys
from pathlib import Path
import numpy as np
import scipy
from scipy.stats import spearmanr, binomtest, rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(os.path.abspath(__file__)).parent
BASE = ROOT.parent
PROTOCOL = BASE/'08_BESTAETIGUNGSPROTOKOLL'
INPUT = BASE/'07_C1_BATCH'/'Ergebnisse'
STAGES = ['W','N1','N2','N3','R']
ENDPOINTS = ['label_rho','contrast_W_minus_N3','N2_late_minus_early']
EXPECTED = [-1,1,-1]
STOP = False


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path,value):
    temp = path.with_name(path.name+'.partial')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    os.replace(temp,path)


def control(signum,frame):
    global STOP
    if STOP:
        raise KeyboardInterrupt
    STOP = True
    print('Stopp angefordert: aktuelle Person noch speichern.',flush=True)


def stop_requested():
    return STOP or (ROOT/'STOP.txt').exists()


def reference():
    with np.load(ROOT/'Referenz.npz',allow_pickle=False) as f:
        return {key:f[key].copy() for key in f.files}


def weights(loading):
    positive = np.maximum(loading,0)
    negative = np.maximum(-loading,0)
    if positive.sum() == 0 or negative.sum() == 0:
        raise ValueError('R1 braucht beide Vorzeichen')
    return positive/positive.sum(),negative/negative.sum()


def sleep_split(stages):
    sleep = np.flatnonzero(np.isin(stages,['N1','N2','N3','R']))
    if not len(sleep):
        return np.zeros(len(stages),bool),np.zeros(len(stages),bool),None
    a,b = int(sleep[0]),int(sleep[-1]+1)
    t = np.arange(len(stages))
    return (t>=a)&(t<a+(b-a)/3),(t>=b-(b-a)/3)&(t<b),dict(start=a,end_exclusive=b)


def match_pairs(g,early,late,stages,complete,caliper):
    ei = np.flatnonzero(early&complete&(stages=='N2'))
    li = np.flatnonzero(late&complete&(stages=='N2'))
    if not len(ei) or not len(li):
        return np.empty((0,2),int)
    distances = np.abs(g[ei,None]-g[li][None,:])
    candidates = np.argwhere(distances<=caliper)
    candidates = sorted(candidates.tolist(),key=lambda ij:(distances[ij[0],ij[1]],ei[ij[0]],li[ij[1]]))
    used_e,used_l,pairs = set(),set(),[]
    for i,j in candidates:
        if i not in used_e and j not in used_l:
            pairs.append([int(ei[i]),int(li[j])]);used_e.add(i);used_l.add(j)
    return np.array(pairs,dtype=int).reshape(-1,2)


def auc_w_n3(g,stages,eligible):
    select = eligible&np.isin(stages,['W','N3'])
    target = stages[select]=='W'
    n1,n0 = int(target.sum()),int((~target).sum())
    if min(n1,n0)<15:
        return None
    ranks = rankdata(g[select],method='average')
    return float((ranks[target].sum()-n1*(n1+1)/2)/(n1*n0))


def analyze_person(x,stages,loading):
    x = np.asarray(x,float)
    if x.ndim!=2 or x.shape!=(len(stages),63):
        raise ValueError('Falsche Kartenabmessungen')
    known = np.isin(stages,STAGES)
    valid = np.isfinite(x)
    counts = valid.sum(axis=1)
    g = np.divide(np.where(valid,x,0).sum(axis=1),counts,out=np.full(len(x),np.nan),where=counts>0)
    eligible = (counts>=32)&known
    complete = valid.all(axis=1)&known
    wp,wn = weights(loading)
    d = np.full(len(x),np.nan)
    d[complete] = x[complete]@wp-x[complete]@wn
    depth = np.array([{'W':0,'N1':1,'N2':2,'N3':3}.get(str(s),-1) for s in stages])
    nr = eligible&(depth>=0)
    rho = None
    if nr.sum()>=30 and len(np.unique(depth[nr]))>=2 and np.ptp(g[nr])>0:
        rho = float(spearmanr(g[nr],depth[nr]).statistic)
    means,nstage,gmedian = {},{},{}
    for stage in STAGES:
        sel = complete&(stages==stage)
        nstage[stage] = int(sel.sum())
        means[stage] = float(d[sel].mean()) if sel.sum()>=30 else None
        gs = eligible&(stages==stage)
        gmedian[stage] = float(np.median(g[gs])) if gs.any() else None
    delta_stage = means['W']-means['N3'] if means['W'] is not None and means['N3'] is not None else None
    early,late,bounds = sleep_split(stages)
    nrem = complete&np.isin(stages,['N2','N3'])
    scale = float(g[nrem].std(ddof=0)) if nrem.any() else None
    pairs = match_pairs(g,early,late,stages,complete,.2*scale) if scale is not None and scale>0 else np.empty((0,2),int)
    change = d[pairs[:,1]]-d[pairs[:,0]]
    delta_n2 = float(np.median(change)) if len(pairs)>=15 else None
    maps = x[complete]
    relative = maps-maps.mean(axis=1,keepdims=True)
    centered = relative-relative.mean(axis=0) if len(relative) else relative
    total = float(np.sum(centered**2))
    fraction = float(np.sum((centered@loading)**2)/total) if total>0 else None
    record = dict(total_epochs=len(x),known_complete_epochs=int(complete.sum()),known_global_epochs=int(eligible.sum()),
                  valid_channel_epochs=int(valid.sum()),total_channel_epochs=int(valid.size),
                  label_rho=rho,contrast_W_minus_N3=delta_stage,N2_late_minus_early=delta_n2,
                  label_NREM_epochs=int(nr.sum()),stage_complete_counts=nstage,stage_D_means=means,
                  stage_global_C1_medians=gmedian,auc_W_vs_N3=auc_w_n3(g,stages,eligible),
                  sleep_bounds=bounds,N2_N3_global_SD=scale,N2_pair_count=len(pairs),
                  fixed_R1_variance_fraction=fraction,
                  ineligible_reasons=dict(label=None if rho is not None else 'Requires 30 NREM/W epochs, >=2 ranks and nonconstant C1',
                      stage=None if delta_stage is not None else 'Requires >=30 complete W and >=30 complete N3 maps',
                      early_late=None if delta_n2 is not None else 'Requires positive N2/N3 SD and >=15 N2 pairs'))
    auxiliary = dict(pairs=pairs,pair_changes=change,paired_g_difference=g[pairs[:,1]]-g[pairs[:,0]],
                     relative_maps=relative)
    return record,auxiliary


def sign_test(values):
    x = np.asarray(values,float)
    x = x[np.isfinite(x)]
    npositive,nnegative,nzero = int((x>0).sum()),int((x<0).sum()),int((x==0).sum())
    p = float(binomtest(npositive,npositive+nnegative,.5,alternative='two-sided').pvalue) if npositive+nnegative else (1.0 if len(x) else None)
    return dict(n=len(x),positive=npositive,negative=nnegative,zero=nzero,p_raw=p)


def holm(values):
    ps = np.array([1. if p is None else p for p in values])
    order = np.argsort(ps,kind='stable')
    corrected = np.minimum(1,np.maximum.accumulate(ps[order]*np.arange(len(ps),0,-1)))
    result = np.empty(len(ps));result[order] = corrected
    return result


def bootstrap(values,index):
    x = np.asarray(values,float)
    if not len(x):
        return None,None
    rng = np.random.default_rng(np.random.SeedSequence(20261009,spawn_key=(index,)))
    medians = np.median(x[rng.integers(0,len(x),size=(10000,len(x)))],axis=1)
    return float(np.median(x)),np.percentile(medians,[2.5,97.5]).tolist()


def summarize(records):
    result = {}
    for i,endpoint in enumerate(ENDPOINTS):
        values = [r[endpoint] for r in records if r[endpoint] is not None]
        item = sign_test(values)
        item['median'],item['CI95_percentile'] = bootstrap(values,i)
        item['missing'] = len(records)-len(values)
        result[endpoint] = item
    adjusted = holm([result[k]['p_raw'] for k in ENDPOINTS])
    for endpoint,p,direction in zip(ENDPOINTS,adjusted,EXPECTED):
        item = result[endpoint]
        item['p_Holm'] = float(p) if item['p_raw'] is not None else None
        item['confirmed'] = bool(item['p_raw'] is not None and p<.05 and direction*item['median']>0)
    return result


def weighted_pca(arrays):
    arrays = [x for x in arrays if len(x)]
    if not arrays:
        return None
    mean = np.mean([x.mean(axis=0) for x in arrays],axis=0)
    covariance = np.mean([(x-mean).T@(x-mean)/len(x) for x in arrays],axis=0)
    ev,basis = np.linalg.eigh(covariance)
    order = np.argsort(ev)[::-1];ev=np.maximum(0,ev[order]);basis=basis[:,order]
    for i in range(63):
        basis[:,i] *= 1 if basis[np.argmax(np.abs(basis[:,i])),i]>=0 else -1
    fraction = ev/ev.sum() if ev.sum()>0 else np.zeros(63)
    return dict(mean=mean,basis=basis,eigenvalues=ev,variance_fraction=fraction)


def verify_protocol():
    seal = read_json(PROTOCOL/'Protokoll_v1_Pruefsumme.json')
    if sha(PROTOCOL/'Bestaetigungsprotokoll_v1.md')!=seal['protocol_sha256'] or sha(PROTOCOL/'Quellstand.json')!=seal['source_manifest_sha256']:
        raise RuntimeError('Protokoll/Quellstand geaendert')
    source = read_json(PROTOCOL/'Quellstand.json')
    for filename,digest in source['source_sha256'].items():
        if sha(filename)!=digest:
            raise RuntimeError('Entwicklungsquelle geaendert: '+filename)
    return source


def verify_readiness():
    seal = read_json(ROOT/'Startfreigabe.json')
    for filename,digest in seal['files_sha256'].items():
        if sha(ROOT/filename)!=digest:
            raise RuntimeError('Startvorbereitung geaendert: '+filename)
    import mne
    current=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__,mne=mne.__version__)
    if current!=seal['versions']:
        raise RuntimeError('Softwareversionen seit technischer Freigabe geaendert')


def verify_inputs(subjects):
    expected = read_json(BASE/'07_C1_BATCH'/'run_configuration.json')
    hashes = {}
    for subject in subjects:
        folder = INPUT/subject
        complete = read_json(folder/'complete.json')
        if complete['channels']!=63 or complete['signature']['recipe']!=expected:
            raise RuntimeError('Unpassender/unvollstaendiger Batch: '+subject)
        digest = sha(folder/'C1_frozen.npz')
        if digest!=complete['result_sha256']:
            raise RuntimeError('C1-Pruefsumme passt nicht: '+subject)
        hashes[subject] = digest
    return hashes


def load_person(subject,channels):
    with np.load(INPUT/subject/'C1_frozen.npz',allow_pickle=False) as f:
        names = f['channels'].tolist()
        if len(names)!=63 or len(set(names))!=63 or set(names)!=set(channels):
            raise ValueError('Kanalzuordnung ungueltig: '+subject)
        order = [names.index(name) for name in channels]
        x = f['C1'][:,order].copy();flags=f['quality_flags'][:,order]
        stages=f['stages'].copy()
        if not np.array_equal(np.isfinite(x),flags==0):
            raise ValueError('C1/Qualitaetsmaske widersprechen sich: '+subject)
        if not np.array_equal(f['epoch_start_seconds'],np.arange(len(x))*30):
            raise ValueError('Epochenzeitachse widerspricht Protokoll')
    return x,stages


def figures(out,records,summary,model,ref,cohort):
    fig,axes=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
    labels=['C1 / NREM-Tiefenrang','R1-Kontrast: W minus N3','N2: spaet minus frueh']
    for ax,key,label in zip(axes,ENDPOINTS,labels):
        rows=[r for r in records if r[key] is not None]
        y=[r[key] for r in rows]
        ax.scatter(range(len(y)),y,s=30)
        ax.axhline(0,color='gray',lw=1)
        if summary[key]['median'] is not None:
            m=summary[key]['median'];lo,hi=summary[key]['CI95_percentile']
            ax.axhline(m,color='darkred',label='Personenmedian')
            ax.axhspan(lo,hi,color='darkred',alpha=.12)
        ax.set(title=label,ylabel='Spearman rho' if key=='label_rho' else 'C1-Kontrast',xlabel='Person')
        ax.set_xticks(range(len(y)));ax.set_xticklabels([r['subject'][-2:] for r in rows],rotation=90,fontsize=7)
    fig.suptitle(cohort+' | Einzelpersonen, Median und 95%-Bootstrapintervall')
    fig.savefig(out/'01_Hauptfragen.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for i,stage in enumerate(STAGES):
        ds=[r['stage_D_means'][stage] for r in records if r['stage_D_means'][stage] is not None]
        gs=[r['stage_global_C1_medians'][stage] for r in records if r['stage_global_C1_medians'][stage] is not None]
        for ax,ys in zip(axes,[gs,ds]):
            ax.scatter(np.full(len(ys),i),ys,s=22,alpha=.6)
            if ys: ax.plot([i-.2,i+.2],[np.mean(ys)]*2,color='darkred',lw=3)
    for ax in axes: ax.set_xticks(range(5));ax.set_xticklabels(STAGES);ax.axhline(0,color='gray',lw=.6)
    axes[0].set(title='Globales C1: Stadienmedian je Person',ylabel='C1')
    axes[1].set(title='R1-Kontrast: Stadienmittel je Person',ylabel='Temporal minus frontal (C1)')
    fig.suptitle(cohort+' | rote Linie: gleich gewichteter Personenmittelwert')
    fig.savefig(out/'02_Stadien.png',dpi=160);plt.close(fig)
    if model is not None:
        cosine=np.abs(model['basis'][:,:6].T@ref['loading'])
        fig,ax=plt.subplots(figsize=(7,4),constrained_layout=True)
        ax.bar(range(1,7),cosine);ax.set(xlabel='Rang der neuen relativen PCA-Komponente',ylabel='Absoluter Kosinus mit festem R1',ylim=(0,1),title=cohort+' | alle ersten sechs Muster')
        fig.savefig(out/'03_R1_Aehnlichkeit.png',dpi=160);plt.close(fig)
        import mne
        xyz=ref['xyz'];center=np.linalg.lstsq(np.column_stack([2*xyz,np.ones(len(xyz))]),(xyz**2).sum(axis=1),rcond=None)[0][:3]
        relative=xyz-center;theta=np.arccos(np.clip(relative[:,2]/np.linalg.norm(relative,axis=1),-1,1))
        pos=np.column_stack([-relative[:,1],relative[:,0]])*(theta/np.maximum(np.linalg.norm(relative[:,:2],axis=1),1e-9))[:,None]
        pos/=np.max(np.linalg.norm(pos,axis=1))
        channels=ref['channels'].tolist()
        if not(pos[channels.index('Fp1'),0]<pos[channels.index('Fp2'),0] and pos[channels.index('Fp1'),1]>pos[channels.index('O1'),1]):
            raise ValueError('Kopfkoordinaten falsch orientiert')
        patterns=[ref['loading']]+[model['basis'][:,i]*(1 if model['basis'][:,i]@ref['loading']>=0 else -1) for i in range(6)]
        limit=max(np.max(np.abs(v)) for v in patterns)
        fig,axes=plt.subplots(2,4,figsize=(13,7),constrained_layout=True)
        for i,(ax,pattern) in enumerate(zip(axes.flat,patterns)):
            im,_=mne.viz.plot_topomap(pattern,pos,axes=ax,show=False,vlim=(-limit,limit),cmap='RdBu_r',sensors=True,extrapolate='head',sphere=(0,0,0,1.05))
            ax.set_title('Festes Entwicklungs-R1' if i==0 else 'Neue Komponente '+str(i)+'\nEV '+format(100*model['variance_fraction'][i-1],'.1f')+'%, cos '+format(cosine[i-1],'.3f'))
        axes.flat[7].axis('off');fig.colorbar(im,ax=list(axes.flat)[:7],shrink=.65,label='Normiertes Mustergewicht')
        fig.suptitle(cohort+' | Nase oben; Vorzeichen nur zur Darstellung an R1 ausgerichtet')
        fig.savefig(out/'04_Raeumliche_Muster.png',dpi=160);plt.close(fig)


def report(out,records,summary,model,ref,cohort):
    lines=['# '+cohort+' nach Protokoll 1.0','',
           'Entwicklungsergebnisse sind explorativ. Bestätigungsresultate betreffen nur die zurückgehaltenen Personen.','',
           '| Hauptfrage | Auswertbar | Median | 95%-Intervall | p roh | p Holm | Erwartete Richtung bestätigt |',
           '|---|---:|---:|---|---:|---:|---|']
    def fmt(v): return 'fehlend' if v is None else format(v,'.6g')
    for key in ENDPOINTS:
        r=summary[key];interval='fehlend' if r['CI95_percentile'] is None else ' / '.join(fmt(x) for x in r['CI95_percentile'])
        status='ja' if r['confirmed'] else 'nein'
        if cohort=='Entwicklung':status+=' (nur Entwicklungsdiagnose)'
        lines.append('| '+' | '.join([key,str(r['n']),fmt(r['median']),interval,fmt(r['p_raw']),fmt(r['p_Holm']),status])+' |')
    lines+=['','Stadienmittel, Qualitätszahlen, Auswertbarkeitsgründe und Paarzahlen stehen in Personen.csv und Ergebnisse.json. Nicht auswertbare Personen bleiben dokumentiert.','']
    if model is not None:
        cosine=np.abs(model['basis'][:,:6].T@ref['loading'])
        lines+=['R1-Kosinusähnlichkeit für alle ersten sechs neuen relativen Komponenten: '+', '.join(fmt(v) for v in cosine)+'.','']
    lines+=['Die drei Hauptprüfungen belegen weder Artefaktfreiheit noch unabhängig geeichte lokale physiologische Schlaftiefe. EOG-/EMG-Sensitivitäten sind hier nicht ausgeführt.']
    (out/'Bericht.md').write_text('\n'.join(lines),encoding='utf-8')


def run(cohort,source,hashes):
    out=ROOT/('Entwicklungstest' if cohort=='development' else 'Bestaetigung')
    out.mkdir(exist_ok=True)
    ref=reference();channels=ref['channels'].tolist()
    recipe=dict(code_sha256=sha(Path(__file__)),reference_sha256=sha(ROOT/'Referenz.npz'),protocol_sha256=sha(PROTOCOL/'Bestaetigungsprotokoll_v1.md'),cohort=cohort)
    subjects=source['development' if cohort=='development' else 'confirmation']
    if cohort=='confirmation':
        marker=out/'Ergebnisoeffnung.json'
        if not marker.exists():
            from datetime import datetime,timezone
            write_json(marker,dict(opened_at_UTC=datetime.now(timezone.utc).isoformat(),user_timezone='Europe/Berlin',recipe=recipe,subjects=subjects))
        elif read_json(marker)['recipe']!=recipe:
            raise RuntimeError('Auswertungscode seit Ergebnisoeffnung geaendert')
    records,arrays=[],[]
    for subject in subjects:
        if stop_requested():
            print('Kontrolliert gestoppt; gespeicherte Personen werden beim Neustart geprueft.',flush=True);return
        print(cohort,subject,flush=True)
        path=out/(subject+'.json');auxpath=out/(subject+'.npz')
        signature=dict(recipe=recipe,input_sha256=hashes[subject])
        cached=read_json(path) if path.exists() else None
        if cached is not None and cached['signature']!=signature:
            raise RuntimeError('Checkpoint anderer Version: '+subject)
        if cached is not None and auxpath.exists() and sha(auxpath)==cached['aux_sha256']:
            record=cached['record']
            with np.load(auxpath) as f: relative=f['relative_maps'].copy()
        else:
            x,stages=load_person(subject,channels)
            record,aux=analyze_person(x,stages,ref['loading']);record['subject']=subject
            temp=auxpath.with_name(auxpath.name+'.partial')
            with temp.open('wb') as f: np.savez(f,**aux)
            os.replace(temp,auxpath)
            write_json(path,dict(signature=signature,record=record,aux_sha256=sha(auxpath)))
            relative=aux['relative_maps']
        records.append(record);arrays.append(relative)
    if stop_requested(): return
    summary=summarize(records);model=weighted_pca(arrays)
    result=dict(recipe=recipe,subjects=subjects,people=records,primary=summary,
                versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__),
                PCA_included=[r['subject'] for r,a in zip(records,arrays) if len(a)])
    if model is not None:
        np.savez(out/'Relative_PCA.npz',**model)
        result['relative_PCA']=dict(variance_fraction=model['variance_fraction'][:6].tolist(),
                                   R1_cosines_all_six=np.abs(model['basis'][:,:6].T@ref['loading']).tolist())
    write_json(out/'Ergebnisse.json',result)
    with (out/'Personen.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields=['subject']+ENDPOINTS+['N2_pair_count','known_complete_epochs','known_global_epochs','fixed_R1_variance_fraction','auc_W_vs_N3']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for r in records:writer.writerow({k:r[k] for k in fields})
    title='Entwicklung' if cohort=='development' else 'Bestaetigung'
    figures(out,records,summary,model,ref,title);report(out,records,summary,model,ref,title)
    write_json(out/'complete.json',dict(recipe=recipe,subjects=subjects,result_sha256=sha(out/'Ergebnisse.json')))
    print('Fertig:',out/'Bericht.md',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort',choices=['development','confirmation'],default='development')
    parser.add_argument('--check',action='store_true',help='Nur Protokoll/Dateiintegritaet pruefen, keine neuen Ergebnisarrays oeffnen')
    args=parser.parse_args()
    signal.signal(signal.SIGINT,control)
    source=verify_protocol()
    if args.cohort=='confirmation' or args.check:verify_readiness()
    subjects=source['confirmation' if args.cohort=='confirmation' else 'development']
    hashes=verify_inputs(subjects)
    if args.check:
        print('Startbereit:',len(subjects),'vollstaendige Eingaben mit korrekten Pruefsummen. Keine Ergebnisarrays ausgewertet.',flush=True)
        return
    if stop_requested():
        print('STOP.txt vorhanden. Zum Fortsetzen entfernen.',flush=True);return
    import msvcrt
    with (ROOT/'analysis.lock').open('a+b') as lock:
        lock.seek(0)
        if not lock.read(1):lock.write(b'0');lock.flush()
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        run(args.cohort,source,hashes)


if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:print('Abgebrochen; fertige Personen bleiben erhalten.',flush=True);sys.exit(130)
    except Exception:
        import traceback
        traceback.print_exc();sys.exit(1)
