"""Read preserved selection/chronology records and all 28 EDF-header audits."""
import sys,json,csv,hashlib,random,ast
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent;HNO=ROOT.parents[1]
OUT=ROOT/'Ergebnisse';OUT.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
sys.path.insert(0,str(HNO/'40_ANPHY_VORARBEITEN/07_C1_BATCH'))
import anphy_c1_batch as batch
metadata=HNO/'ANPHY_Pilot/repository_metadata_quarter.json'
files=json.loads(metadata.read_text())['data']
available=sorted(f['attributes']['name'].split('.')[0].split('-')[0] for f in files if f['attributes']['name'].startswith('EPCTL') and f['attributes']['name'].endswith('.zip'))
planpath=HNO/'ANPHY_Pilot/quarter_plan.json';plan=json.loads(planpath.read_text())
draw=random.Random(plan['selection_seed']).sample([p for p in available if p not in plan['existing']],5)
assert draw==plan['additional']
with np.load(HNO/'40_ANPHY_VORARBEITEN/09_BESTAETIGUNG_STARTBEREIT/Referenz.npz') as f:kept=f['channels'].tolist()
tree=ast.parse((HNO/'36_NBG64_PREPROCESSING/EEG_NBG_Parameters.py').read_text())
template=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='Channels_RES' for t in n.targets))
assert len(template)==64 and set(template)-set(kept)=={'Iz'} and set(kept)<=set(template)
headers=json.loads((ROOT.parent/'03_REFERENCE_NORMALIZATION/Eingangspruefung/EDF_header_fields.json').read_text())
aux={'CHEMG1','CHEMG2','RLEG-','RLEG+','LLEG-','LLEG+','ECG1','ECG2','EOG1','EOG2','EDF ANNOTATIONS'}
rows=[];sets=[];aliases={}
for h in headers:
    eeg=[raw for raw in h['labels'] if raw.upper() not in aux]
    assert len(eeg)==83 and len(h['labels'])==94
    canon=[batch.canonical(raw) for raw in eeg];sets.append(set(canon));assert len(set(canon))==83
    for raw,name in zip(eeg,canon):
        aliases.setdefault(name,set()).add(raw)
        rows.append(dict(subject=h['subject'],raw_label=raw,canonical=name,included=name in {c.upper() for c in kept}))
assert len(headers)==28 and all(s==sets[0] for s in sets)
excluded=sorted(sets[0]-{c.upper() for c in kept});assert len(excluded)==20
with (OUT/'Channel_audit.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(OUT/'Channel_summary.json').write_text(json.dumps(dict(recordings=28,EEG_count=83,included=kept,excluded=excluded,aliases={k:sorted(v) for k,v in aliases.items()},same_canonical_EEG_set=True,missing_template_position='Iz'),indent=2))
protocol=HNO/'40_ANPHY_VORARBEITEN/08_BESTAETIGUNGSPROTOKOLL';seal=json.loads((protocol/'Protokoll_v1_Pruefsumme.json').read_text())
assert sha(protocol/'Bestaetigungsprotokoll_v1.md')==seal['protocol_sha256']
assert sha(protocol/'Quellstand.json')==seal['source_manifest_sha256']
opening=HNO/'40_ANPHY_VORARBEITEN/09_BESTAETIGUNG_STARTBEREIT/Bestaetigung/Ergebnisoeffnung.json'
report=dict(random_extension_reproduced=draw,candidate_count=len(available)-2,selection_seed=plan['selection_seed'],
    source_catalog_sha256=sha(metadata),selection_plan_sha256=sha(planpath),template_matches_exactly=True,
    retained_EEG_channels=63,omitted_EEG_channels=20,all_headers_audited=28,
    protocol_sha256=seal['protocol_sha256'],opening_record=json.loads(opening.read_text()),
    interpretation='Two initial feasibility recordings selected for small archives plus five reproducibly drawn recordings; technical preparation precedes logged confirmation evaluation. Internal protocol, not public preregistration. No source record was edited.')
(OUT/'Verification.json').write_text(json.dumps(report,indent=2))
print('Selection replay exact:',draw,'; all 28 headers / inherited template checked.')
