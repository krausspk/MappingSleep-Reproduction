"""Seven-person exploratory EOG/EMG controls of original C1 contrast.

Only the already extracted seven EDF files are read. C1 and spatial PCA unchanged.
Auxiliary activity is a proxy, not an EEG artifact detector or causal instrument.
"""
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[name] = '1'
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly
from scipy.stats import rankdata
from inspect_channels import header, PILOT, SUBJECTS

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'Ergebnisse'
PREVIOUS = ROOT.parent/'03_R1_ZEITVERLAEUFE'
PCA = ROOT.parent/'02_RAEUMLICHE_PCA'
EARLY = ROOT.parent/'04_FRUEHE_SPAETE_NACHT'
STAGES = ['W','N1','N2','N3','R']
FEATURE_PARAMETERS = {'version': 3, 'fs': 256, 'EOG_band_Hz': [.3,5],
                      'EMG_band_Hz': [20,100], 'EMG_mains_stop_Hz': [45,55],
                      'filter_order': 4, 'epoch_seconds': 30}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def epoch_rms(signal, ne, band, notch=False):
    fs = FEATURE_PARAMETERS['fs']
    filtered = sosfiltfilt(butter(4, band, btype='bandpass', fs=fs, output='sos'), signal)
    if notch:
        filtered = sosfiltfilt(butter(4, [45,55], btype='bandstop', fs=fs, output='sos'), filtered)
    epochs = filtered[:ne*30*fs].reshape(ne, 30*fs)
    return np.sqrt(np.mean(epochs**2, axis=1))


def extract(subject, ne):
    path = next((PILOT/subject).rglob('*.edf'))
    h = header(path)
    stat = path.stat()
    signature = {'edf_path': str(path), 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns,
                 'header_sha256': hashlib.sha256(json.dumps(h, sort_keys=True).encode()).hexdigest(),
                 'parameters': FEATURE_PARAMETERS, 'epochs': ne}
    cache = OUT/(subject+'_auxiliary.npz')
    meta = OUT/(subject+'_auxiliary_metadata.json')
    if cache.exists() and meta.exists():
        info = json.loads(meta.read_text())
        if info['signature'] == signature:
            print('  Hilfskanäle aus Cache', flush=True)
            return dict(np.load(cache)), info
    assert h['record_duration'] == 1
    offsets = np.r_[0, np.cumsum(np.asarray(h['samples_per_record'],dtype=np.int64))]
    assert stat.st_size == h['header_bytes']+h['records']*int(offsets[-1])*2
    mm = np.memmap(path, dtype='<i2', mode='r', offset=h['header_bytes'], shape=(h['records'],offsets[-1]))
    names = ['EOG1','EOG2','ChEMG1','ChEMG2']
    signals, channel_info = {}, {}
    # Validate own calibrated sample extraction against MNE at three clock locations.
    import mne
    official = mne.io.read_raw_edf(str(path), preload=False, verbose='ERROR')
    for name in names:
        i = h['labels'].index(name)
        assert h['samples_per_record'][i] == 1000
        assert h['units'][i] in ['uV','?']
        digital = np.array(mm[:,offsets[i]:offsets[i+1]], dtype=np.float64).reshape(-1)
        scale = (h['physical_max'][i]-h['physical_min'][i])/(h['digital_max'][i]-h['digital_min'][i])
        clipped = ((digital <= h['digital_min'][i]) | (digital >= h['digital_max'][i]))[:ne*30000].reshape(ne,30000).mean(axis=1)
        digital -= h['digital_min'][i]
        digital *= scale
        digital += h['physical_min'][i]
        error = 0.
        for start in [0, len(digital)//2, len(digital)-1000]:
            ref = official.get_data(picks=[i], start=start, stop=start+1000)[0]
            if h['units'][i] == 'uV':
                ref = ref*1e6
            error = max(error,float(np.max(np.abs(digital[start:start+1000]-ref))))
        assert error < 1e-6
        signals[name] = resample_poly(digital,32,125)
        channel_info[name] = {'unit_header': h['units'][i], 'unit_used':'EDF physical scale; unspecified when header is ?', 'fs_native':1000, 'prefilter_header':h['prefilter'][i],
                              'mne_max_error_EDF_units':error, 'max_epoch_clipped_fraction':float(clipped.max())}
        signals[name+'_clipped'] = clipped
        del digital
    eogdiff = signals['EOG1']-signals['EOG2']
    emgdiff = signals['ChEMG1']-signals['ChEMG2']
    features = {'EOG_RMS':epoch_rms(eogdiff,ne,[.3,5]),
                'EMG_RMS':epoch_rms(emgdiff,ne,[20,100],True)}
    for prefix, names_, band, notch in [('EOG',['EOG1','EOG2'],[.3,5],False),
                                          ('EMG',['ChEMG1','ChEMG2'],[20,100],True)]:
        rms = [epoch_rms(signals[name],ne,band,notch) for name in names_]
        features[prefix+'_individual_RMS'] = np.sqrt((rms[0]**2+rms[1]**2)/2)
        features[prefix+'_clipped_fraction'] = np.maximum(signals[names_[0]+'_clipped'],signals[names_[1]+'_clipped'])
    info = {'signature':signature, 'channels':channel_info,
            'difference_definition': {'EOG':'EOG1-EOG2','EMG':'ChEMG1-ChEMG2'},
            'full_signal_correlations': {'EOG':float(np.corrcoef(signals['EOG1'],signals['EOG2'])[0,1]),
                                         'EMG':float(np.corrcoef(signals['ChEMG1'],signals['ChEMG2'])[0,1])}}
    np.savez(cache,**features)
    meta.write_text(json.dumps(info,indent=2),encoding='utf-8')
    return features, info


def curve_basis(g, stages):
    # One cubic global-C1 curve per scored stage; fixed scaling, no label outcome fit.
    z = g/3
    powers = np.column_stack([np.ones(len(g)),z,z*z,z*z*z])
    return np.column_stack([powers*(stages == s)[:,None] for s in STAGES])


def ridge_predict(train_x, train_y, test_x, penalty=.1):
    coefficients = np.linalg.solve(train_x.T@train_x+penalty*np.eye(train_x.shape[1]), train_x.T@train_y)
    return test_x@coefficients


def corr(a,b):
    if np.std(a)<1e-12 or np.std(b)<1e-12:
        return None
    return float(np.corrcoef(a,b)[0,1])


def partial_rank(g,y,eog,emg):
    # Descriptive rank association after a cubic global-C1 curve, no epoch p-values.
    z = (g-g.mean())/max(g.std(),1e-12)
    basis = np.column_stack([np.ones(len(g)),z,z*z,z*z*z])
    ry,re,rm = [rankdata(v) for v in [y,eog,emg]]
    residual = lambda v,x: v-x@np.linalg.lstsq(x,v,rcond=None)[0]
    return {'n':len(g), 'EOG_given_global_C1':corr(residual(ry,basis),residual(re,basis)),
            'EMG_given_global_C1':corr(residual(ry,basis),residual(rm,basis)),
            'EOG_given_global_C1_and_EMG':corr(residual(ry,np.column_stack([basis,rm])),residual(re,np.column_stack([basis,rm]))),
            'EMG_given_global_C1_and_EOG':corr(residual(ry,np.column_stack([basis,re])),residual(rm,np.column_stack([basis,re])))}


def block_models(g,y,stages,features,valid):
    basis = curve_basis(g,stages)
    # Standardize auxiliary log-activity using training rows in each fold.
    aux = np.log10(np.maximum(np.column_stack(features),1e-8))
    totals = np.zeros(4)
    folds = []
    for fold,(start,end) in enumerate(zip(np.linspace(0,len(g),5,dtype=int)[:-1],np.linspace(0,len(g),5,dtype=int)[1:])):
        t = np.arange(len(g))
        test = valid & (t>=start) & (t<end)
        train = valid & ((t<start-10)|(t>=end+10))
        if train.sum()<100 or test.sum()<20:
            continue
        std = np.maximum(aux[train].std(axis=0),1e-8)
        zz = (aux-aux[train].mean(axis=0))/std
        designs = [basis, np.column_stack([basis,zz[:,0]]),np.column_stack([basis,zz[:,1]]),np.column_stack([basis,zz])]
        errors = [float(np.sum((y[test]-ridge_predict(x[train],y[train],x[test]))**2)) for x in designs]
        totals += errors
        folds.append({'fold':fold+1,'test_epochs':int(test.sum()),'sse':errors})
    return {'baseline':'separate cubic global-C1 curves per sleep stage', 'folds':folds,
            'EOG_test_error_reduction':float(1-totals[1]/totals[0]),
            'EMG_test_error_reduction':float(1-totals[2]/totals[0]),
            'joint_test_error_reduction':float(1-totals[3]/totals[0])}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    model_path = PCA/'Ergebnisse'/'contrast_model.npz'
    loading = np.load(model_path)['basis'][:,0]
    channels = json.loads((PCA/'Ergebnisse'/'metrics.json').read_text())['channels']
    spec = importlib.util.spec_from_file_location('temporal', PREVIOUS/'r1_temporal.py')
    temporal = importlib.util.module_from_spec(spec); spec.loader.exec_module(temporal)
    result = {'parameters':FEATURE_PARAMETERS,'subjects':SUBJECTS,'people':{},
              'source_sha256':{str(model_path):sha(model_path),str(Path(__file__)):sha(Path(__file__)),
                                str(ROOT/'inspect_channels.py'):sha(ROOT/'inspect_channels.py')},
              'quiet_definition':'EOG and EMG at or below separate within-person/stage medians',
              'minimum_partial_stage_epochs':30, 'ridge_penalty':.1,'block_embargo_epochs':10}
    rows, plotting = [], {}
    for subject in SUBJECTS:
        print('Analyse',subject,flush=True)
        source = PILOT/'results_quarter'
        metadata_path = source/(subject+'_metadata.json')
        metadata = json.loads(metadata_path.read_text())
        assert metadata['gaps'] == 0
        order = [metadata['channels'].index(ch) for ch in channels]
        x_path = source/(subject+'_pooled_C1.npy'); stage_path = source/(subject+'_stages.npy')
        x = np.load(x_path)[:,order]; stages = np.load(stage_path)
        for path in [metadata_path,x_path,stage_path]:
            result['source_sha256'][str(path)] = sha(path)
        a,b,_,_ = temporal.regional_curves(x,loading)
        g,y = x.mean(axis=1),b-a
        features, inventory = extract(subject,len(x))
        result['source_sha256'][str(OUT/(subject+'_auxiliary.npz'))] = sha(OUT/(subject+'_auxiliary.npz'))
        full = np.isfinite(x).all(axis=1)
        aux_valid = np.isfinite(features['EOG_RMS']) & np.isfinite(features['EMG_RMS'])
        aux_valid &= (features['EOG_clipped_fraction'] < .001) & (features['EMG_clipped_fraction'] < .001)
        valid = full & aux_valid & np.isin(stages,STAGES)
        r = {'channel_inventory':inventory,'complete_C1_maps':int(full.sum()),'eligible_scored_epochs':int(valid.sum()),
             'aux_rejected_complete_maps':int((full & ~aux_valid).sum()),'stage_associations':{},'stage_means':{},'quiet':{},
             'models':block_models(g,y,stages,[features['EOG_RMS'],features['EMG_RMS']],valid),
             'individual_channel_models':block_models(g,y,stages,[features['EOG_individual_RMS'],features['EMG_individual_RMS']],valid)}
        quiet = np.zeros(len(x),dtype=bool)
        for stage in STAGES:
            mask = valid & (stages==stage)
            if mask.sum() >= 30:
                r['stage_associations'][stage] = partial_rank(g[mask],y[mask],features['EOG_RMS'][mask],features['EMG_RMS'][mask])
            if mask.any():
                thresholds = [float(np.median(features[name][mask])) for name in ['EOG_RMS','EMG_RMS']]
                selected = mask & (features['EOG_RMS']<=thresholds[0]) & (features['EMG_RMS']<=thresholds[1])
                quiet |= selected
                r['stage_means'][stage] = {'n':int(mask.sum()),'mean_contrast':float(y[mask].mean()),
                                          'median_EOG_RMS':thresholds[0],'median_EMG_RMS':thresholds[1]}
                r['quiet'][stage] = {'n':int(selected.sum()),'mean_contrast':float(y[selected].mean()) if selected.any() else None,
                                     'global_C1_all_mean':float(g[mask].mean()),
                                     'global_C1_quiet_mean':float(g[selected].mean()) if selected.any() else None}
        # Preserve the original 04 matched pairs and its held-person R1 weights.
        loo_path = PCA/'Ergebnisse'/(subject+'_held_person_contrast_model.npz')
        result['source_sha256'][str(loo_path)] = sha(loo_path)
        v = np.load(loo_path)['basis'][:,0]
        if v@loading<0:v=-v
        aa,bb,_,_ = temporal.regional_curves(x,v)
        pair_path = EARLY/'Ergebnisse'/(subject+'_N2_matched_maps.npz')
        pairs = np.load(pair_path)['pairs']; result['source_sha256'][str(pair_path)] = sha(pair_path)
        kept = quiet[pairs[:,0]] & quiet[pairs[:,1]]
        e,l = pairs[kept].T
        changes = (bb-aa)[l]-(bb-aa)[e]
        r['N2_early_late_original_pairs_quiet'] = {'original_pairs':len(pairs),'quiet_pairs':len(e),
            'median_change':float(np.median(changes)) if len(e) else None,'mean_change':float(np.mean(changes)) if len(e) else None}
        result['people'][subject] = r
        for t in np.flatnonzero(full & aux_valid):
            rows.append({'subject':subject,'epoch_index':int(t),'stage':str(stages[t]),'C1_global':g[t],'C1_contrast':y[t],
                         'EOG_RMS':features['EOG_RMS'][t],'EMG_RMS':features['EMG_RMS'][t],'quiet':int(quiet[t])})
        plotting[subject] = {'g':g,'y':y,'stages':stages,'features':features,'valid':valid,'full':full & aux_valid}
        print('  Test-Fehlerreduktion EOG/EMG/beide:',*[round(r['models'][k],3) for k in ['EOG_test_error_reduction','EMG_test_error_reduction','joint_test_error_reduction']],flush=True)
    result['cohort'] = {k:float(np.median([r['models'][k] for r in result['people'].values()]))
                         for k in ['EOG_test_error_reduction','EMG_test_error_reduction','joint_test_error_reduction']}
    with (OUT/'epoch_features.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (OUT/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    plots(plotting,result)
    report(result)
    print('Gespeichert:',OUT,flush=True)


def plots(people,result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter
    colors={'W':'#d59b25','N1':'#66a697','N2':'#2878b8','N3':'#563691','R':'#cf547b','L':'#999999'}
    for feature,title in [('EOG_RMS','Augenaktivität: EOG1 − EOG2, 0,3–5 Hz'),('EMG_RMS','Muskelaktivität: Kinn-EMG1 − EMG2, 20–100 Hz')]:
        fig,axes=plt.subplots(2,4,figsize=(15,8),sharey=True,constrained_layout=True)
        for ax,subject in zip(axes.flat,SUBJECTS):
            p=people[subject]
            for stage,color in colors.items():
                mask=p['full'] & (p['stages']==stage)
                ax.scatter(p['features'][feature][mask],p['y'][mask],s=9,alpha=.4,color=color,edgecolors='none')
            ax.set_xscale('log');ax.axhline(0,color='grey',linewidth=.5);ax.grid(alpha=.12)
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_title(subject,fontsize=11)
        axes.flat[7].axis('off');axes.flat[7].text(0,.9,'W: gold\nN1: grün\nN2: blau\nN3: violett\nREM: rosa\nUnbekannt: grau\n\n'+
            'Aktivitätsproxy, kein Nachweis\nvon EEG-Verunreinigung\nEin Punkt = 30 Sekunden',transform=axes.flat[7].transAxes,va='top')
        fig.supxlabel('Bandbegrenzte RMS-Aktivität (EDF-Skala, Einheit unbestimmt), logarithmische Achse')
        fig.supylabel('C1_temp − C1_front (gemeinsame R1-Gewichte)')
        fig.suptitle(title+' | sieben Entwicklungsnächte',fontsize=13)
        fig.savefig(OUT/('01_EOG_scatter.png' if feature=='EOG_RMS' else '02_EMG_scatter.png'),dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    for ax,feature,label in zip(axes,['EOG_RMS','EMG_RMS'],['EOG-Aktivität','Kinn-EMG-Aktivität']):
        for stage,color in colors.items():
            xx,yy=[],[]
            for p in people.values():
                mask=p['full'] & (p['stages']==stage)
                xx.extend(p['features'][feature][mask]);yy.extend(p['y'][mask])
            ax.scatter(xx,yy,s=7,alpha=.25,color=color,edgecolors='none',label={'R':'REM','L':'Unbekannt'}.get(stage,stage))
        ax.set_xscale('log');ax.set_xlabel(label+' RMS (EDF-Skala, Einheit unbestimmt)');ax.axhline(0,color='grey',linewidth=.5);ax.grid(alpha=.12)
    axes[0].set_ylabel('C1_temp − C1_front');axes[1].legend(fontsize=8)
    fig.suptitle('Gepoolte Aktivitätsproxies: Schlafstadium und globales C1 können Zusammenhänge erklären',fontsize=11)
    fig.savefig(OUT/'03_pooled_scatter.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    labels=['Wach','N1','N2','N3','REM']
    all_means=np.array([[result['people'][s]['stage_means'][st]['mean_contrast'] for st in STAGES] for s in SUBJECTS])
    quiet_means=np.array([[result['people'][s]['quiet'][st]['mean_contrast'] for st in STAGES] for s in SUBJECTS])
    pos=np.arange(5)
    axes[0].bar(pos-.18,all_means.mean(axis=0),width=.35,label='Alle bewerteten Epochen',color='#6b8baa')
    axes[0].bar(pos+.18,quiet_means.mean(axis=0),width=.35,label='Niedrige EOG und EMG',color='#d09b62')
    axes[0].set_xticks(pos);axes[0].set_xticklabels(labels);axes[0].set_ylabel('C1-Kontrast, personenbalanciertes Mittel');axes[0].legend(fontsize=8)
    axes[0].set_title('Relative Ruhe innerhalb jedes Stadiums\nKeine nach globalem C1 gematchte Replikation',fontsize=10)
    metrics=['EOG_test_error_reduction','EMG_test_error_reduction','joint_test_error_reduction']
    for i,k in enumerate(metrics):
        v=np.array([result['people'][s]['models'][k] for s in SUBJECTS])*100
        axes[1].scatter(i+np.linspace(-.15,.15,7),v,color='#555555',s=25)
        axes[1].plot([i-.2,i+.2],[np.median(v)]*2,color='#c76d27',linewidth=3)
    axes[1].set_xticks(range(3));axes[1].set_xticklabels(['+ EOG','+ EMG','+ beide'])
    axes[1].set_ylabel('Fehlerreduktion in getrennten Zeitblöcken (%)')
    axes[1].set_title('Zusatznutzen gegenüber Stadium\nund gekrümmtem globalem C1-Verlauf',fontsize=10)
    for ax in axes:ax.axhline(0,color='grey',linewidth=.6);ax.grid(axis='y',alpha=.12)
    fig.savefig(OUT/'04_quiet_and_conditional.png',dpi=160);plt.close(fig)


def report(result):
    lines=['# EOG-/EMG-Kontrolle des C1-Kontrasts','',
      'Explorative Vorarbeit 05. Nur die sieben bisherigen EDFs und vorhandene C1-Werte. C1-Spektrenmethode, Referenz und räumliche Modelle wurden nicht verändert. Weitere Personen/Archive bleiben ungeöffnet.','',
      '## Aktivitätsmaße und Synchronisation','',
      'EOG = RMS von EOG1-EOG2 im Band 0,3–5 Hz. EMG = RMS von ChEMG1-ChEMG2 im Band 20–100 Hz, mit unterdrücktem 45–55-Hz-Band. Kontinuierliche Signale werden auf 256 Hz resampelt, mit Butterworth-Filtern vierter Ordnung in beide Richtungen gefiltert und auf die ursprünglichen 30-Sekunden-Epochen gelegt. Keine Zeitverschiebung. Die Hilfskanäle sind im EDF mit Einheit ? gekennzeichnet; die RMS-Werte werden deshalb nicht als Mikrovolt interpretiert. Die EDF-Amplitudenumrechnung wurde für jeden Hilfskanal an drei Stellen gegen MNE geprüft. Keine 30-Sekunden-Z-Standardisierung der Hilfssignale.','',
      'EOG1 minus EOG2 ist ein algebraischer Aktivitätskontrast, keine hier belegte physikalische Bipolarmontage. Die ANPHY-Beschreibung nennt vertikale und horizontale EOG-Ableitungen; eine gemeinsame Referenz beider EDF-Signale wird nicht vorausgesetzt. Die Differenz kann gemeinsame Augenkomponenten auslöschen. Deshalb wird zusätzlich die quadratische Kombination der RMS-Werte beider Einzelkanäle geprüft. Vorarbeit 06 prüft auch Regression auf beide EOG-Signale. Kinn-EMG ist kein vollständiger Ersatz für Schläfen-/Stirn-EMG. EOG enthält auch Gehirnaktivität; beide Proxies können physiologisch mit C1 zusammenhängen. Keine automatische Schlussfolgerung Artefakt aus einer Korrelation. Epochen mit mindestens 0,1 Prozent ADC-Grenzwerten in einem Hilfskanal sind ausgeschlossen. Unbekannte Stadien werden nur in Rohplots dargestellt.','',
      'C1-Kontrast der Hauptplots = positive minus negative Seite mit identischen R1-Gewichten aus allen sieben Personen. Der frühe/späte N2-Vergleich behält dagegen unverändert seine zuvor aus sechs Personen gelernten Gewichte und ursprünglichen Paare.','',
      '## Bedingte Zusammenhänge und zeitliche Prüfung','',
      'Pro Person und Stadium ab 30 Epochen: Rangkorrelation nach Anpassung einer kubischen globalen C1-Kurve, zusätzlich jeweils unter Kontrolle des anderen Hilfsmarkers. Die rankbasierte Auswertung ist deskriptiv, ohne Epochen-p-Werte.','',
      'Vier chronologische Testblöcke je Person, zehn Epochen Abstand um den Testblock. Basismodell: eigene kubische Beziehung zum globalen C1 je Schlafstadium. Zusatzmodelle: log10-EOG, log10-EMG beziehungsweise beide, im Lernblock standardisiert. Ridge-Strafe 0,1, vorab festgelegt. Fehlerreduktion = 1 - Zusatzmodell-SSE/Basismodell-SSE auf denselben Testepochen. Positiv bedeutet Zusatznutzen, negativ Verschlechterung. Modelle sind Entwicklungskontrollen, keine unabhängige oder kausale Bestätigung.','',
      '| Person | Epochen | + EOG | + EMG | + beide |','|---|---:|---:|---:|---:|']
    for s,r in result['people'].items():
        lines.append('| {} | {} | {:.1f}% | {:.1f}% | {:.1f}% |'.format(s,r['eligible_scored_epochs'],*[r['models'][k]*100 for k in ['EOG_test_error_reduction','EMG_test_error_reduction','joint_test_error_reduction']]))
    lines+=['','## N2 nach Berücksichtigung von globalem C1 und dem anderen Hilfsmarker','',
            '| Person | EOG-Rangkorrelation | EMG-Rangkorrelation |','|---|---:|---:|']
    for s,r in result['people'].items():
        a=r['stage_associations']['N2']
        lines.append('| {} | {:.3f} | {:.3f} |'.format(s,a['EOG_given_global_C1_and_EMG'],a['EMG_given_global_C1_and_EOG']))
    lines+=['','## Epochen mit relativ niedriger Hilfsaktivität','',
      'Ruhig heißt beide Hilfsmarker unter oder gleich ihrem Median innerhalb derselben Person und desselben Schlafstadiums. Dies ist keine validierte Artefaktfreiheit und keine absolute Aktivitätsschwelle. Die Stadienbalken sind Mittel der sieben Personenmittel; die Ruhe-Auswahl kann das globale C1 verschieben. Deshalb ist sie keine reine nach Schlaftiefe angeglichene Gegenprobe.','',
      'Für den bereits vorgemerkten N2-Effekt bleiben die ursprünglichen frühen/späten Paare fest. Nur Paare mit ruhiger früher UND später Epoche werden übernommen. Kein Neumatching oder Optimieren der Schwelle. Kleine Reststichproben sind entsprechend unsicher.','',
      '| Person | Ursprüngliche Paare | Ruhige Paare | Mediane N2-Änderung spät-früh |','|---|---:|---:|---:|']
    for s,r in result['people'].items():
        a=r['N2_early_late_original_pairs_quiet']
        lines.append('| {} | {} | {} | {} |'.format(s,a['original_pairs'],a['quiet_pairs'],'{:.3f}'.format(a['median_change']) if a['median_change'] is not None else 'nicht auswertbar'))
    lines+=['','## Grenzen und Dateien','',
      'Hilfskanäle allein können eine direkte elektrische Verunreinigung nicht von gemeinsamer Physiologie trennen. Die elektronische EEG-Referenz bleibt ungeklärt; eine umfassende EEG-Neureferenzierung oder EOG-/EMG-Bereinigung wurde nicht vorgenommen. EEG-Spektren können durch Augen-/Muskelanteile beeinflusst sein, und C1_global kann selbst Artefakte enthalten; dessen statistische Kontrolle ist kein kausaler Schutz. Weitere Kontrollen im EEG und manuelle Sichtprüfung bleiben erforderlich.','',
      'ANPHY-Datensatzbeschreibung: https://www.nature.com/articles/s41597-024-03722-1 . Die veröffentlichten Artefaktmatrizen sind stadienabhängig und werden hier nicht als universelle Gut/Schlecht-Maske verwendet.','',
      '01_EOG_scatter.png und 02_EMG_scatter.png: sieben Nächte einzeln. 03_pooled_scatter.png: gepoolte Rohzusammenhänge. 04_quiet_and_conditional.png: Ruhe-Auswahl und Testnutzen. metrics.json: sämtliche Stadienzusammenhänge, Modelle und Quellprüfsummen. epoch_features.csv: synchronisierte Aktivitätsmaße. *_auxiliary.npz und *_auxiliary_metadata.json: wiederverwendbare Hilfsmarker mit EDF-Kanalinventur, Signatur und Importprüfung.','',
      'Wiederholung: Python auxiliary_control.py. Hilfsmarker werden bei unveränderter EDF-Signatur aus dem Cache übernommen.']
    (OUT/'Bericht.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__ == '__main__':main()

