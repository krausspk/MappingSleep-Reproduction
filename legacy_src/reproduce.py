"""Reproduce Mapping Sleep in an independent working directory (Python 3.9)."""
import argparse, hashlib, json, os, shutil, subprocess, sys
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
BASE = '40_ANPHY_VORARBEITEN'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''): h.update(block)
    return h.hexdigest()

def verify():
    manifest=json.loads((HERE/'SHA256_MANIFEST.json').read_text())
    for rel,digest in manifest.items():
        p=HERE/rel
        if not p.is_file() or sha(p)!=digest: raise RuntimeError('Integrity mismatch: '+rel)
    forbidden={'.edf','.bdf','.fif','.set','.vhdr','.eeg','.zip'}
    for p in (HERE/'workflow').rglob('*'):
        if p.is_file() and p.suffix.lower() in forbidden: raise RuntimeError('Unexpected raw/archive file: '+str(p))
    print('Verified',len(manifest),'packaged files; no raw recordings or raw archives.',flush=True)
    return sha(HERE/'SHA256_MANIFEST.json')

def module(work,folder,name):
    sys.path.insert(0,str(work/BASE/folder))
    return __import__(name)

def worker(work,job,rawdir):
    import numpy as np
    work=Path(work)
    if job=='raw':
        import signal,pickle
        b=module(work,'07_C1_BATCH','anphy_c1_batch')
        b.PILOT=Path(rawdir)
        manifest=json.loads((HERE/'workflow/ANPHY_Pilot/anphy_verified_downloads.json').read_text())
        channels=json.loads((b.CONFIG/'channels.json').read_text())
        filt=np.load(b.CONFIG/'filter.npy')
        with (b.CONFIG/'PCA_model.pkl').open('rb') as f: model=pickle.load(f)
        signal.signal(signal.SIGINT,b.ctrl_c)
        b.RESULT.mkdir(parents=True,exist_ok=True); b.WORK.mkdir(parents=True,exist_ok=True)
        recipe={'package':'Mapping Sleep 2026-10-13','code_sha256':b.sha(Path(b.__file__))}
        archives=dict(b.archive_list())
        expected=json.loads((work/BASE/'08_BESTAETIGUNGSPROTOKOLL/Quellstand.json').read_text())
        for subject in sorted(expected['development']+expected['confirmation']):
            if subject not in archives: raise RuntimeError('Missing archive: '+subject)
            if not b.process_subject(subject,archives[subject],manifest,recipe,channels,filt,model):
                raise KeyboardInterrupt
            with np.load(b.RESULT/subject/'C1_frozen.npz') as z, np.load(HERE/'workflow'/BASE/'07_C1_BATCH/Ergebnisse'/subject/'C1_frozen.npz') as ref:
                np.testing.assert_array_equal(z['stages'],ref['stages'])
                np.testing.assert_array_equal(z['quality_flags'],ref['quality_flags'])
                np.testing.assert_allclose(z['C1'],ref['C1'],rtol=0,atol=1e-7,equal_nan=True)
        # prepare() expects this verified manifest when extracting from rawdir.
        target=Path(rawdir)/'anphy_verified_downloads.json'
        if not target.exists(): target.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        return
    if job=='endpoints':
        a=module(work,'09_BESTAETIGUNG_STARTBEREIT','analyze')
        source=a.read_json(a.PROTOCOL/'Quellstand.json')
        for cohort in ['development','confirmation']:
            hashes={s:a.sha(a.INPUT/s/'C1_frozen.npz') for s in source[cohort]}
            a.run(cohort,source,hashes)
        return
    if job=='raw-controls':
        import signal
        r=module(work,'10_ARTEFAKTE_BESTAETIGUNG','run_controls')
        r.batch.PILOT=Path(rawdir);signal.signal(signal.SIGINT,r.stop)
        source=r.analysis.read_json(r.analysis.PROTOCOL/'Quellstand.json');ref=r.analysis.reference()
        for subject in sorted(source['development']+source['confirmation']):
            archive=dict(r.batch.archive_list())[subject]
            signature={'package':sha(HERE/'SHA256_MANIFEST.json'),'input':r.batch.sha(r.analysis.INPUT/subject/'C1_frozen.npz')}
            if not r.prepare(subject,archive,ref,signature): raise KeyboardInterrupt
            if subject in source['development']:
                with np.load(r.OUT/subject/'auxiliary.npz') as z:
                    values={k:z[k].copy() for k in z.files}
                values['EOG_clipped_fraction']=values.pop('EOG_clip')
                values['EMG_clipped_fraction']=values.pop('EMG_clip')
                folder=work/BASE/'05_EOG_EMG_KONTROLLE/Ergebnisse';folder.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(folder/(subject+'_auxiliary.npz'),**values)
                folder=work/BASE/'06_EOG_BEREINIGUNG/Ergebnisse';folder.mkdir(parents=True,exist_ok=True)
                shutil.copy2(r.OUT/subject/'clean_C1.npz',folder/(subject+'_clean_C1.npz'))
        return
    if job=='artifact-summary':
        module(work,'10_ARTEFAKTE_BESTAETIGUNG','summarize_controls').main();return
    if job=='correlations':
        module(work,'14_C1_EOG_EMG_STADIEN_KORRELATIONEN','analyze_correlations').main();return
    if job=='autocorrelations':
        module(work,'15_C1_AUTOKORRELATION_KONSTANTE_STADIEN','analyze_autocorrelation').main();return
    if job=='local-maps':
        module(work,'Extreme local differences','search_extreme_local').main()
        module(work,'Extreme local differences','make_sequences').main();return
    if job=='figure6':
        # Exact original plotting/lag code, using the supplied derived 5s-step C1.
        import ast
        m=module(work,'12_GLEITENDE_C1_FENSTER','run_test')
        with np.load(m.OUT/'local_C1.npz') as z:
            channels=z['channels'].tolist();starts=z['starts_seconds'].copy();values=z['C1'].copy();flags=z['flags'].copy()
        report=json.loads((m.OUT/'Resultate.json').read_text())
        ref=m.a.reference();x,stages=m.a.load_person(m.SUBJECT,channels)
        loading=ref['loading'][[ref['channels'].tolist().index(c) for c in channels]]
        anchor=starts%30==0;original_indices=starts[anchor]//30
        ns=dict(vars(m),channels=channels,starts=starts,values=values,flags=flags,loading=loading,
            x=x,stages=stages,episode=report['transition_epoch'],anchor=anchor,original_indices=original_indices)
        code=Path(m.__file__).read_text(encoding='utf-8')
        tail=code[code.index('    wp,wn=a.weights(loading)'):code.index('    np.savez_compressed(OUT/\'local_C1.npz\'')]
        import textwrap
        exec(compile(textwrap.dedent(tail),str(m.__file__),'exec'),ns)
        np.testing.assert_allclose(ns['result']['correlations'],report['local_profile']['correlations'],rtol=0,atol=1e-12)
        out=work/'41_ANPHY_PAPER_FIGS/Figure_06_Sliding_Window_Timing';out.mkdir(parents=True,exist_ok=True)
        shutil.copy2(m.OUT/'Gleitende_C1_Fenster.pdf',out/'Figure_06_ANPHY.pdf');return
    if job=='raw-figure1-6':
        import zipfile
        # One EDF is needed for waveform illustration and dense-window reprocessing.
        source=Path(rawdir)/'EPCTL11.zip'
        out=work/'ANPHY_Pilot/EPCTL11';out.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(source) as z:
            member=next(i for i in z.infolist() if i.filename.lower().endswith('.edf'))
            with z.open(member) as src,(out/'recording.edf.partial').open('wb') as dst:shutil.copyfileobj(src,dst,8*1024**2)
        os.replace(out/'recording.edf.partial',out/'recording.edf')
        # Figure1 uses channel features regenerated by raw mode, not bundled EEG.
        subprocess.run([sys.executable,str(work/'41_ANPHY_PAPER_FIGS/Figure_01_C1_Introduction/make_figure.py')],check=True)
        subprocess.run([sys.executable,str(work/'41_ANPHY_PAPER_FIGS/Figure_06_Sliding_Window_Timing/make_figure.py')],check=True)
        return
    if job=='figure7':
        folder=work/'41_ANPHY_PAPER_FIGS/Figure_07_Within_Stage_Fluctuations'
        for name in ['plot_regional_densities.py','compose_stage_figure.py']:
            subprocess.run([sys.executable,str(folder/name)],check=True)
        return
    if job=='supplement':
        script=work/'42_ANPHY_MANUSCRIPT/SupplementaryMaterial/KeepOld/build_supplement_figures.py'
        subprocess.run([sys.executable,str(script)],check=True);return
    if job.startswith('figure'):
        number=int(job[-1])
        folder=next((work/'41_ANPHY_PAPER_FIGS').glob('Figure_0'+str(number)+'*'))
        subprocess.run([sys.executable,str(folder/'make_figure.py')],check=True);return
    raise ValueError(job)

def compare(work):
    import numpy as np
    a=module(work,'09_BESTAETIGUNG_STARTBEREIT','analyze')
    for folder in ['Entwicklungstest','Bestaetigung']:
        result=json.loads((a.ROOT/folder/'Ergebnisse.json').read_text())
        expected=json.loads((HERE/'reference_results'/folder/'Ergebnisse.json').read_text())
        for endpoint in a.ENDPOINTS:
            for key in ['median','p_raw','p_Holm']:
                np.testing.assert_allclose(result['primary'][endpoint][key],expected['primary'][endpoint][key],rtol=0,atol=1e-12)
    for p in (HERE/'reference_results').glob('15*/Autokorrelationen.csv'):
        import csv
        with p.open(encoding='utf-8-sig') as f: expected=list(csv.DictReader(f))
        with (work/BASE/p.parent.name/'Ergebnisse'/p.name).open(encoding='utf-8-sig') as f: result=list(csv.DictReader(f))
        assert result==expected,'Autocorrelation table mismatch'
    print('Confirmation endpoints and individual autocorrelation table match the reference.',flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--mode',choices=['figures','raw'],default='figures')
    parser.add_argument('--output',type=Path,default=Path(os.path.expanduser('~'))/'Mapping_Sleep_reproduced')
    parser.add_argument('--raw-dir',type=Path,help='Directory containing the 28 ANPHY ZIPs (raw mode only)')
    parser.add_argument('--worker',nargs=3,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.worker:return worker(*args.worker)
    digest=verify()
    if args.verify:return
    work=Path(os.path.abspath(args.output))
    if os.path.commonpath([str(HERE),str(work)])==str(HERE):raise ValueError('--output must be outside the public package')
    if args.mode=='raw' and not args.raw_dir:parser.error('raw mode requires --raw-dir')
    marker=work/'REPRODUCTION_STATE.json'
    if marker.exists():
        state=json.loads(marker.read_text())
        if state['package_sha256']!=digest or state['mode']!=args.mode:raise RuntimeError('Use a new output directory for this package/mode')
    else:
        if work.exists() and any(work.iterdir()):raise RuntimeError('Output directory must initially be empty')
        def ignore(src,names):
            if args.mode=='raw' and Path(src).name=='07_C1_BATCH': return ['Ergebnisse']
            if args.mode=='raw' and Path(src).name in ['05_EOG_EMG_KONTROLLE','06_EOG_BEREINIGUNG','10_ARTEFAKTE_BESTAETIGUNG','12_GLEITENDE_C1_FENSTER']:
                return ['Ergebnisse']
            return []
        shutil.copytree(HERE/'workflow',work,ignore=ignore,dirs_exist_ok=True)
        state={'package_sha256':digest,'mode':args.mode,'completed':[]}
    jobs=(['raw'] if args.mode=='raw' else [])+['endpoints']
    if args.mode=='raw':jobs+=['raw-controls']
    jobs+=['artifact-summary','correlations','autocorrelations','local-maps','figure2','figure3','figure4','figure5']
    jobs+=['raw-figure1-6'] if args.mode=='raw' else ['figure6']
    jobs+=['figure7','supplement']
    for job in jobs:
        if job in state['completed']:continue
        print('\nREPRODUCING:',job,flush=True)
        subprocess.run([sys.executable,str(HERE/'reproduce.py'),'--worker',str(work),job,str(args.raw_dir or '')],check=True)
        state['completed'].append(job)
        marker.write_text(json.dumps(state,indent=2),encoding='utf-8')
    compare(work)
    output=work/'reproduced_figures';output.mkdir(exist_ok=True)
    for n in range(2,8):
        folder=next((work/'41_ANPHY_PAPER_FIGS').glob('Figure_0'+str(n)+'*'))
        shutil.copy2(folder/('Figure_0'+str(n)+'_ANPHY.pdf'),output/('Fig'+str(n)+'.pdf'))
    if args.mode=='raw':shutil.copy2(work/'41_ANPHY_PAPER_FIGS/Figure_01_C1_Introduction/Figure_01_ANPHY.pdf',output/'Fig1.pdf')
    local=work/BASE/'Extreme local differences/Ergebnisse'
    for src,dst in [('03_EPCTL14_N3_Relative.pdf','Fig8.pdf'),('02_EPCTL14_N2_Relative.pdf','SupFig8.pdf'),('04_EPCTL27_R_Relative.pdf','SupFig9.pdf')]:shutil.copy2(local/src,output/dst)
    for p in (work/'42_ANPHY_MANUSCRIPT/SupplementaryMaterial').glob('SupFig*.pdf'):shutil.copy2(p,output/p.name)
    print('\nDONE:',output,flush=True)
    if args.mode=='figures':print('Fig1 waveform panel requires raw data; its supplied PDF is a reference, not regenerated in this mode.')

if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:
        print('\nInterrupted. Restart the same command to resume. Channel checkpoints remain in the working directory.');sys.exit(130)
