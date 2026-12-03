"""Recompute original confirmation endpoints; retain original tests and masks."""
import sys,json,csv,math,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parents[1]/'40_ANPHY_VORARBEITEN'
sys.path.insert(0,str(BASE/'09_BESTAETIGUNG_STARTBEREIT'))
import analyze as analysis
OUT=ROOT/'Ergebnisse';OUT.mkdir(exist_ok=True)

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,data):(OUT/name).write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')
def writecsv(name,data):
    with (OUT/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def describe(values):
    x=np.array([v for v in values if v is not None],float)
    if not len(x):return dict(n=0,median=None,negative=0,positive=0,ci95=None)
    rng=np.random.default_rng(20261202)
    ci=np.percentile(np.median(rng.choice(x,(10000,len(x))),axis=1),[2.5,97.5]).tolist()
    return dict(n=len(x),median=float(np.median(x)),negative=int((x<0).sum()),positive=int((x>0).sum()),ci95=ci)

source=analysis.verify_protocol();analysis.verify_readiness();analysis.verify_inputs(source['confirmation'])
ref=analysis.reference();channels=ref['channels'].tolist();retention=[];records=[];eligibility=[]
original=json.loads((analysis.ROOT/'Bestaetigung/Ergebnisse.json').read_text())
for group in ['development','confirmation']:
    for p in source[group]:
        path=analysis.INPUT/p/'C1_frozen.npz'
        with np.load(path) as f:
            order=[f['channels'].tolist().index(c) for c in channels]
            x=f['C1'][:,order].copy();stage=f['stages'].copy();flags=f['quality_flags'][:,order].copy()
        np.testing.assert_array_equal(np.isfinite(x),flags==0)
        record,aux=analysis.analyze_person(x,stage,ref['loading'])
        record.update(subject=p,group=group);records.append(record)
        if group=='confirmation':
            saved=json.loads((analysis.ROOT/'Bestaetigung'/f'{p}.json').read_text())
            assert saved['signature']['input_sha256']==sha(path)
            assert sha(analysis.ROOT/'Bestaetigung'/f'{p}.npz')==saved['aux_sha256']
            for key in analysis.ENDPOINTS:
                if saved['record'][key] is None:assert record[key] is None
                else:np.testing.assert_allclose(record[key],saved['record'][key],atol=1e-12)
            with np.load(analysis.ROOT/'Bestaetigung'/f'{p}.npz') as f:np.testing.assert_array_equal(aux['pairs'],f['pairs'])
            eligibility.append(dict(subject=p,NREM_global=record['label_NREM_epochs'],complete_W=record['stage_complete_counts']['W'],
                complete_N3=record['stage_complete_counts']['N3'],N2_pairs=record['N2_pair_count'],
                label_rho=record['label_rho'],W_minus_N3=record['contrast_W_minus_N3'],N2_late_minus_early=record['N2_late_minus_early']))
        for s in analysis.STAGES+['Other']:
            take=stage==s if s!='Other' else ~np.isin(stage,analysis.STAGES)
            n=int(take.sum());nvalid=int(np.isfinite(x[take]).sum());complete=int(np.isfinite(x[take]).all(1).sum());global_n=int((np.isfinite(x[take]).sum(1)>=32).sum())
            retention.append(dict(subject=p,group=group,stage=s,total_epochs=n,valid_channel_epochs=nvalid,
                possible_channel_epochs=63*n,valid_channel_fraction=nvalid/(63*n) if n else None,
                complete_maps=complete,complete_map_fraction=complete/n if n else None,
                global_epochs=global_n,global_epoch_fraction=global_n/n if n else None))

confirmation=[r for r in records if r['group']=='confirmation'];primary=analysis.summarize(confirmation)
for i,key in enumerate(analysis.ENDPOINTS):
    r=primary[key];np.testing.assert_allclose(r['median'],original['primary'][key]['median'],atol=1e-12)
    np.testing.assert_allclose(r['CI95_percentile'],original['primary'][key]['CI95_percentile'],atol=1e-12)
    n=r['positive']+r['negative'];k=min(r['positive'],r['negative'])
    manual=min(1.,2*sum(math.comb(n,j) for j in range(k+1))/2**n)
    assert manual==r['p_raw']==original['primary'][key]['p_raw']
order=sorted(analysis.ENDPOINTS,key=lambda k:primary[k]['p_raw']);last=0.
for rank,key in enumerate(order):
    last=max(last,(3-rank)*primary[key]['p_raw']);np.testing.assert_allclose(min(1,last),primary[key]['p_Holm'],atol=1e-16)
save('Primary.json',primary);save('Personen.json',records);writecsv('Eligibility.csv',eligibility);writecsv('Retention.csv',retention)

sens=json.loads((BASE/'10_ARTEFAKTE_BESTAETIGUNG/Ergebnisse/Sensitivitaeten.json').read_text())
sens_rows=[]
for variant in ['original','diff_fixedstd','diff_restd','two_fixedstd','two_restd']:
    for rule,key in [('Original pairs','fixed_pair_change'),('Rematched','N2_late_minus_early')]:
        if variant=='original' and rule=='Rematched':continue
        values=[r['variants'][variant][key] for r in sens['people'].values()]
        countkey='fixed_pair_count' if rule=='Original pairs' else 'N2_pair_count'
        rr=describe(values);rr.update(variant=variant,rule=rule,total_pairs=sum(r['variants'][variant][countkey] for r in sens['people'].values()));sens_rows.append(rr)
for name in ['EOG_0.5','EOG_0.75','EMG_0.5','EMG_0.75','both_0.5','both_0.75']:
    values=[r['quiet'][name]['median_change'] for r in sens['people'].values()]
    rr=describe(values);rr.update(variant=name,rule='Original pairs, quiet subset',total_pairs=sum(r['quiet'][name]['pairs'] for r in sens['people'].values()));sens_rows.append(rr)
    assert rr['n']==sens['quiet'][name]['n'] and rr['negative']==sens['quiet'][name]['negative']
save('N2_sensitivity.json',sens_rows)

stage_summary={}
for s in analysis.STAGES+['Other']:
    rows=[r for r in retention if r['stage']==s and r['total_epochs']]
    stage_summary[s]=dict(total_epochs=sum(r['total_epochs'] for r in rows),valid_channel_epochs=sum(r['valid_channel_epochs'] for r in rows),
        complete_maps=sum(r['complete_maps'] for r in rows),median_channel_fraction=float(np.median([r['valid_channel_fraction'] for r in rows])),
        median_map_fraction=float(np.median([r['complete_map_fraction'] for r in rows])))
save('Stage_summary.json',stage_summary)
save('Verification.json',dict(confirmation_people=21,all_people=28,original_primary_reproduced=True,exact_sign_tests_independently_checked=True,
    Holm_independently_checked=True,original_pair_indices_identical=True,known_complete_maps=sum(r['complete_maps'] for r in retention if r['stage']!='Other'),
    inputs={p:sha(analysis.INPUT/p/'C1_frozen.npz') for p in source['development']+source['confirmation']}))
print('Primary',primary);print('Stage retention',stage_summary)
