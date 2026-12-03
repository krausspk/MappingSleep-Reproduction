"""Reproduce the original and revised Mapping Sleep results in an isolated workspace."""
import argparse,hashlib,json,os,shutil,subprocess,sys,runpy
from pathlib import Path
HERE=Path(__file__).resolve().parent
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def copy_tree(src,dst):
 shutil.copytree(src,dst,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
def verify():
 manifest=json.loads((HERE/'MANIFEST.json').read_text(encoding='utf-8'))
 for name,digest in manifest.items():
  if sha(HERE/name)!=digest:raise RuntimeError('Checksum mismatch: '+name)
 print('Verified',len(manifest),'public-safe package files.',flush=True)
 return sha(HERE/'MANIFEST.json')
def worker(work,job,rawdir):
 import numpy as np
 work=Path(work);rev=work/'46_FIRST_RESUBMISSION'
 def execute(folder,name):
  sys.path.insert(0,str(rev/folder));runpy.run_path(str(rev/folder/name),run_name='__main__')
 if job=='ica_summary':
  path=rev/'01_ARTIFACT_ICA/summarize_ica.py';s=path.read_text(encoding='utf-8')
  # The numerical summaries and score plots precede optional component-map QA.
  # Recreating those private-pickle maps is not part of raw-free publication replay.
  marker='        # Inspect the actual maps as well as threshold scores.'
  assert s.count(marker)==1;s=s.split(marker)[0]+"\n\nif __name__ == '__main__':\n    main()\n"
  sys.path.insert(0,str(path.parent));exec(compile(s,str(path),'exec'),{'__file__':str(path),'__name__':'__main__'})
  return
 if job=='ica_figures':
  # ica.pkl contains voltage excerpts and is deliberately absent from the package.
  # All C1/map/diagnostic audits and publication plots are retained. The final
  # optional component-topography QA gallery needs that private pickle, not S10/S11.
  path=rev/'01_ARTIFACT_ICA/finalize_point1.py';s=path.read_text(encoding='utf-8')
  needle="    assert run.sha(folder/'ica.pkl')==checkpoint['ica_sha']\n"
  assert s.count(needle)==1;s=s.replace(needle,'')
  s=s.split('# Selection-only QA:')[0]
  sys.path.insert(0,str(path.parent));exec(compile(s,str(path),'exec'),{'__file__':str(path),'__name__':'__main__'})
  print('Raw-free ICA publication replay completed; private ICA-pickle check and optional QA gallery omitted explicitly.')
  return
 if job=='reference_summary':return execute('03_REFERENCE_NORMALIZATION','summarize_reference.py')
 if job=='reference_figures':return execute('03_REFERENCE_NORMALIZATION','finalize_point2.py')
 if job=='confirmation':
  sys.path.insert(0,str(work/'40_ANPHY_VORARBEITEN/09_BESTAETIGUNG_STARTBEREIT'));import analyze
  def portable_protocol():
   from pathlib import PureWindowsPath
   seal=analyze.read_json(analyze.PROTOCOL/'Protokoll_v1_Pruefsumme.json')
   assert sha(analyze.PROTOCOL/'Bestaetigungsprotokoll_v1.md')==seal['protocol_sha256']
   assert sha(analyze.PROTOCOL/'Quellstand.json')==seal['source_manifest_sha256']
   source=analyze.read_json(analyze.PROTOCOL/'Quellstand.json')
   for name,digest in source['source_sha256'].items():
    rel=Path(*PureWindowsPath(name).parts[2:])
    assert sha(HERE/'artifacts/frozen_source_checks'/rel)==digest,name
   return source
  def portable_readiness():
   import scipy,matplotlib,mne
   seal=analyze.read_json(analyze.ROOT/'Startfreigabe.json')
   for name,digest in seal['files_sha256'].items():assert analyze.sha(analyze.ROOT/name)==digest,name
   current=dict(numpy=np.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__,mne=mne.__version__)
   assert all(v==seal['versions'][k] for k,v in current.items())
   assert sys.version_info[:2]==(3,9)
  # Preserve frozen source hashes and numeric-library versions; permit a Python
  # 3.9 security/patch release on Linux instead of requiring Windows Python 3.9.5.
  analyze.verify_readiness=portable_readiness
  analyze.verify_protocol=portable_protocol
  return execute('05_CONFIRMATION_REPORTING','audit_statistics.py')
 if job=='provenance':return execute('06_PROVENANCE_CHANNELS','audit_provenance.py')
 if job=='baseline_summary':return execute('04_SPECTRAL_BASELINES','summarize_baselines.py')
 if job=='baseline_figures':return execute('04_SPECTRAL_BASELINES','review_point3.py')
 if job=='hann_summary':return execute('07_HANN_CONTROL','summarize_hann.py')
 if job=='hann_audit':return execute('07_HANN_CONTROL','review_point9.py')
 if job=='legacy_mode':
  import importlib.util,csv,math
  path=work.parent/'legacy_snapshot/reproduce.py'
  spec=importlib.util.spec_from_file_location('legacy_replay',path);legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
  def portable_compare(w):
   analysis=legacy.module(w,'09_BESTAETIGUNG_STARTBEREIT','analyze')
   for folder in ['Entwicklungstest','Bestaetigung']:
    actual=json.loads((analysis.ROOT/folder/'Ergebnisse.json').read_text());expected=json.loads((legacy.HERE/'reference_results'/folder/'Ergebnisse.json').read_text())
    for endpoint in analysis.ENDPOINTS:
     for key in ['median','p_raw','p_Holm']:np.testing.assert_allclose(actual['primary'][endpoint][key],expected['primary'][endpoint][key],rtol=0,atol=1e-12)
   comparisons={}
   for ref in (legacy.HERE/'reference_results').glob('15*/*.csv'):
    actual=w/legacy.BASE/ref.parent.name/'Ergebnisse'/ref.name
    a=list(csv.DictReader(ref.open(encoding='utf-8-sig')));b=list(csv.DictReader(actual.open(encoding='utf-8-sig')));assert len(a)==len(b)
    maxdiff=0.
    for x,y in zip(a,b):
     assert x.keys()==y.keys()
     for key in x:
      try:v1,v2=float(x[key]),float(y[key])
      except ValueError:assert x[key]==y[key];continue
      np.testing.assert_allclose(v1,v2,rtol=0,atol=1e-12,equal_nan=True)
      if math.isfinite(v1) and math.isfinite(v2):maxdiff=max(maxdiff,abs(v1-v2))
    comparisons[ref.name]=dict(rows=len(a),maximum_absolute_difference=maxdiff,absolute_tolerance=1e-12)
   (work.parent/'ORIGINAL_NUMERIC_COMPARISON.json').write_text(json.dumps(comparisons,indent=2))
   print('Original endpoints and autocorrelation tables match numerically (CSV tolerance 1e-12).',flush=True)
  legacy.compare=portable_compare
  sys.argv=[str(path),'--mode','figures','--output',str(work.parent/'original_replay')]
  return legacy.main()
 if job.startswith('raw_'):
  import zipfile
  folder={'raw_ica':'01_ARTIFACT_ICA','raw_reference':'03_REFERENCE_NORMALIZATION','raw_baseline_hann':'04_SPECTRAL_BASELINES'}[job]
  sys.path.insert(0,str(rev/folder))
  if job=='raw_ica':import run_ica as run;helper=run
  elif job=='raw_reference':import run_reference as run;helper=run.helper
  else:import run_baselines as run;helper=run.helper
  archives=Path(rawdir).resolve();helper.batch.PILOT=archives
  manifest=json.loads((work/'ANPHY_Pilot/anphy_verified_downloads.json').read_text())
  def get_edf(subject):
   archive=dict(helper.batch.archive_list())[subject]
   record=dict(helper.batch.verify_archive(archive,manifest),filename=archive.name)
   helper.batch.WORK=helper.WORK;helper.batch.STOP=helper.ROOT/'STOP.txt'
   with zipfile.ZipFile(archive) as z:member=next(i for i in z.infolist() if i.filename.lower().endswith('.edf'))
   return helper.batch.extract_edf(subject,record,member)
  helper.get_edf=get_edf
  source=json.loads((helper.BASE/'08_BESTAETIGUNGSPROTOKOLL/Quellstand.json').read_text())
  for person in source['development']+source['confirmation']:
   if not run.process(person):raise KeyboardInterrupt
   if job=='raw_baseline_hann':
    sys.path.insert(0,str(rev/'07_HANN_CONTROL'));import run_hann
    if not run_hann.process(person):raise KeyboardInterrupt
    run.cleanup(person)
  return
 raise ValueError(job)
def compare_numeric(a,b,path='root'):
 import numpy as np
 if isinstance(a,dict):
  assert a.keys()==b.keys(),path
  for k in a:compare_numeric(a[k],b[k],path+'/'+k)
 elif isinstance(a,list):
  assert len(a)==len(b),path
  for i,(x,y) in enumerate(zip(a,b)):compare_numeric(x,y,path+'/'+str(i))
 elif isinstance(a,(int,float)) and not isinstance(a,bool):np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-10,err_msg=path)
 else:assert a==b,(path,a,b)
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--verify',action='store_true');p.add_argument('--mode',choices=['revision','original','all','raw-revision'],default='revision');p.add_argument('--output',type=Path);p.add_argument('--raw-dir',type=Path);p.add_argument('--worker',nargs=3,help=argparse.SUPPRESS);a=p.parse_args()
 if a.worker:return worker(*a.worker)
 digest=verify()
 if a.verify:return
 if not a.output:p.error('--output is required and must be outside this package')
 out=a.output.resolve()
 if out==HERE or HERE in out.parents:p.error('Choose an output directory outside the package')
 if a.mode=='raw-revision' and not a.raw_dir:p.error('raw-revision requires separately downloaded --raw-dir')
 marker=out/'REPLAY_STATE.json'
 if marker.exists():
  state=json.loads(marker.read_text());assert state['package']==digest and state['mode']==a.mode,'Use a new output directory for a changed package or mode'
 else:
  if out.exists() and any(out.iterdir()):raise RuntimeError('Output directory must initially be empty')
  out.mkdir(parents=True,exist_ok=True)
  legacy=out/'legacy_snapshot';copy_tree(HERE/'legacy_src',legacy);copy_tree(HERE/'artifacts/legacy',legacy)
  work=out/'workspace';copy_tree(legacy/'workflow',work);copy_tree(HERE/'revision_src',work)
  for folder in (legacy/'reference_results').iterdir():
   if folder.is_dir() and folder.name in ['10_ARTEFAKTE_BESTAETIGUNG','14_C1_EOG_EMG_STADIEN_KORRELATIONEN','15_C1_AUTOKORRELATION_KONSTANTE_STADIEN','Extreme local differences']:
    copy_tree(folder,work/'40_ANPHY_VORARBEITEN'/folder.name/'Ergebnisse')
  def ignore(src,names):return ['Ergebnisse'] if a.mode=='raw-revision' and Path(src).name in ['01_ARTIFACT_ICA','03_REFERENCE_NORMALIZATION','04_SPECTRAL_BASELINES','07_HANN_CONTROL'] else []
  shutil.copytree(HERE/'artifacts/revision_inputs',work,dirs_exist_ok=True,ignore=ignore)
  state=dict(package=digest,mode=a.mode,completed=[])
  marker.write_text(json.dumps(state,indent=2))
 jobs=['ica_summary','ica_figures','reference_summary','reference_figures','confirmation','provenance','baseline_summary','baseline_figures','hann_summary','hann_audit'] if a.mode!='original' else []
 if a.mode=='raw-revision':jobs=['raw_ica','raw_reference','raw_baseline_hann']+jobs
 env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MPLBACKEND='Agg')
 for job in jobs:
  if job in state['completed']:continue
  print('REPLAY:',job,flush=True)
  subprocess.run([sys.executable,str(__file__),'--worker',str(out/'workspace'),job,str(a.raw_dir or '')],check=True,env=env)
  state['completed'].append(job);marker.write_text(json.dumps(state,indent=2))
 if a.mode in ['original','all'] and 'original' not in state['completed']:
  subprocess.run([sys.executable,str(__file__),'--worker',str(out/'workspace'),'legacy_mode',''],check=True,env=env)
  state['completed'].append('original');marker.write_text(json.dumps(state,indent=2))
 checked=[]
 if a.mode!='original':
  for folder in ['01_ARTIFACT_ICA','03_REFERENCE_NORMALIZATION','04_SPECTRAL_BASELINES','07_HANN_CONTROL']:
   rel=Path('46_FIRST_RESUBMISSION')/folder/'Ergebnisse/Zusammenfassung.json'
   expected=json.loads((HERE/'artifacts/revision_inputs'/rel).read_text());actual=json.loads((out/'workspace'/rel).read_text())
   for key in ['groups','paired_differences','diagnostics']:
    if key in expected:compare_numeric(expected[key],actual[key],folder+'/'+key)
   checked.append(folder)
  rel=Path('46_FIRST_RESUBMISSION/05_CONFIRMATION_REPORTING/Ergebnisse/Primary.json')
  compare_numeric(json.loads((HERE/'artifacts/revision_inputs'/rel).read_text()),json.loads((out/'workspace'/rel).read_text()),'original confirmation')
 validation=dict(passed=True,completed=state['completed'],groups_compared=checked,full_raw_reprocessing_performed=a.mode=='raw-revision',private_ICA_pickle_deliberately_excluded=True,python=sys.version,package_manifest=digest)
 (out/'VALIDATION.json').write_text(json.dumps(validation,indent=2));print('DONE:',out,flush=True)
if __name__=='__main__':
 try:main()
 except KeyboardInterrupt:
  print('Interrupted. Restart the identical command to resume completed steps and channel checkpoints.');sys.exit(130)
