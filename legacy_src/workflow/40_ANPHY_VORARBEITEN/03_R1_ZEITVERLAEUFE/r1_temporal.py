"""R1 development analysis on the seven existing C1 nights only.

Positive lag means the positive R1 lobe follows the negative lobe.
All lags refer to the original 30-second grid, never concatenated valid epochs.
"""
import os
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key] = '1'
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'Ergebnisse'
PCA = ROOT.parent / '02_RAEUMLICHE_PCA'
spec = importlib.util.spec_from_file_location('spatial_pca', PCA / 'spatial_pca.py')
spatial = importlib.util.module_from_spec(spec)
spec.loader.exec_module(spatial)
MAX_LAG = 10  # 5 minutes in either direction
SEED = 20261009


def regional_curves(x, loading):
    """Normalize the positive and negative loading masses separately."""
    wp = np.maximum(loading, 0)
    wn = np.maximum(-loading, 0)
    wp /= wp.sum()
    wn /= wn.sum()
    a, b = x @ wn, x @ wp
    # Match the spatial PCA complete-map quality mask.
    valid = np.isfinite(x).all(axis=1)
    a[~valid] = np.nan
    b[~valid] = np.nan
    return a, b, wn, wp


def design(a, b, maxlag=MAX_LAG, eligible=None):
    lags = np.arange(-maxlag, maxlag + 1)
    t = np.arange(maxlag, len(a)-maxlag)
    indices = t[:, None] - lags[None, :]
    predictors = a[indices]
    good = np.isfinite(b[t]) & np.isfinite(predictors).all(axis=1)
    if eligible is not None:
        # The entire intervening window must belong to the requested stage.
        good &= eligible[indices].all(axis=1) & eligible[t]
    return t[good], predictors[good], b[t[good]], lags


def affine(x, y):
    mx, my = np.mean(x, axis=0), y.mean()
    xc, yc = x-mx, y-my
    beta = np.sum(xc*yc[:, None], axis=0) / np.maximum(np.sum(xc*xc, axis=0), 1e-15)
    intercept = my-beta*mx
    mse = np.mean((y[:, None]-intercept-x*beta)**2, axis=0)
    return intercept, beta, mse


def correlation(x, y):
    xc, yc = x-x.mean(axis=0), y-y.mean()
    return np.sum(xc*yc[:, None], axis=0) / np.maximum(
        np.sqrt(np.sum(xc*xc, axis=0)*np.sum(yc*yc)), 1e-15)


def pairwise_profile(a, b, maxlag=MAX_LAG):
    """Descriptive sensitivity with all available pairs at each lag.

    Sample sizes differ by lag: this is not the primary model comparison.
    """
    lags, correlations, counts = [], [], []
    for lag in range(-maxlag, maxlag+1):
        t = np.arange(max(0, lag), min(len(a), len(a)+lag))
        good = np.isfinite(a[t-lag]) & np.isfinite(b[t])
        counts.append(int(good.sum()))
        lags.append(lag*30)
        correlations.append(float(correlation(a[t[good]-lag, None], b[t[good]])[0]))
    return {'lags_seconds': lags, 'correlations': correlations, 'pair_counts': counts,
            'best_positive_correlation_lag_seconds': lags[int(np.argmax(correlations))]}


def lag_analysis(a, b, maxlag=MAX_LAG, eligible=None):
    t, x, y, lags = design(a, b, maxlag, eligible)
    if len(t) < 100:
        return {'eligible_targets': len(t), 'insufficient': True}
    zero = maxlag
    intercept, beta, mse = affine(x, y)
    corr = correlation(x, y)
    # Deterministic tie order: zero, +/- 1, +/- 2, ...
    order = sorted(range(len(lags)), key=lambda j: (abs(lags[j]), lags[j]))
    best = min(order, key=lambda j: mse[j])
    folds = []
    predictions = np.full((len(a), 2), np.nan)
    sums = np.zeros(2)
    for fold, (start, end) in enumerate(zip(np.linspace(0, len(a), 5, dtype=int)[:-1],
                                           np.linspace(0, len(a), 5, dtype=int)[1:])):
        test = (t >= start) & (t < end)
        # Embargo covers both endpoints of every shifted pair, plus 2.5 minutes.
        train = (t < start-maxlag-5) | (t >= end+maxlag+5)
        if test.sum() < 20 or train.sum() < 80:
            folds.append({'fold': fold+1, 'train': int(train.sum()), 'test': int(test.sum()), 'skipped': True})
            continue
        ic, bc, mc = affine(x[train], y[train])
        selected = min(order, key=lambda j: mc[j])
        p0 = ic[zero] + bc[zero]*x[test, zero]
        ps = ic[selected] + bc[selected]*x[test, selected]
        errors = np.array([np.sum((y[test]-p0)**2), np.sum((y[test]-ps)**2)])
        sums += errors
        predictions[t[test], :] = np.column_stack([p0, ps])
        folds.append({'fold': fold+1, 'start_epoch': int(start), 'end_epoch': int(end),
                      'train': int(train.sum()), 'test': int(test.sum()),
                      'selected_lag_seconds': int(lags[selected]*30),
                      'test_gain': float(1-errors[1]/errors[0])})
    result = {'eligible_targets': len(t), 'lags_seconds': (lags*30).tolist(),
              'correlations': corr.tolist(), 'zero_lag_correlation': float(corr[zero]),
              'zero_lag_intercept': float(intercept[zero]), 'zero_lag_gain': float(beta[zero]),
              'in_sample_best_lag_seconds': int(lags[best]*30),
              'in_sample_error_reduction': float(1-mse[best]/mse[zero]),
              'folds': folds, 'test_epochs': int(np.isfinite(predictions[:, 0]).sum()),
              'blocked_test_error_reduction': float(1-sums[1]/sums[0]) if sums[0] > 0 else None}
    return result


def global_model(a, b, g):
    valid = np.isfinite(a) & np.isfinite(b) & np.isfinite(g)
    x = g[valid, None]
    fits = [affine(x, z[valid]) for z in (a, b)]
    intercept = np.array([f[0][0] for f in fits])
    beta = np.array([f[1][0] for f in fits])
    residual = np.column_stack([a, b])-intercept-g[:, None]*beta
    covariance = np.cov(residual[valid].T, bias=True)
    contiguous = valid[1:] & valid[:-1]
    phi_channels = []
    for j in range(2):
        previous, current = residual[:-1, j][contiguous], residual[1:, j][contiguous]
        phi_channels.append(float(np.dot(previous, current)/np.dot(previous, previous)))
    phi = float(np.clip(np.mean(phi_channels), 0, .98))
    return {'intercept': intercept.tolist(), 'gain': beta.tolist(),
            'residual_covariance': covariance.tolist(), 'common_ar1': phi,
            'empirical_channel_ar1': phi_channels}, residual


def simulate_null(g, valid, fitted, rng):
    """Common measured global drive; contemporaneous coupled AR1 noise, no lag."""
    phi = fitted['common_ar1']
    covariance = np.array(fitted['residual_covariance'])
    noise = rng.multivariate_normal(np.zeros(2), covariance*(1-phi*phi), len(g)+300)
    residual = lfilter([1.], [1., -phi], noise, axis=0)[300:]
    curves = np.array(fitted['intercept'])+g[:, None]*np.array(fitted['gain'])+residual
    curves[~valid] = np.nan
    return curves[:, 0], curves[:, 1]


def overview(results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    subjects = spatial.SUBJECTS
    fig, axes = plt.subplots(3, 1, figsize=(10, 10))
    index = np.arange(7)
    ratios = [results['people'][s]['sd_positive_over_negative'] for s in subjects]
    axes[0].bar(index, ratios, color='#c46831')
    axes[0].axhline(1, color='black', linewidth=.7)
    axes[0].set_ylabel('SD positive / SD negative lobe')
    axes[0].set_title('R1: regional amplitude and lag development analysis')
    for s in subjects:
        r = results['people'][s]['primary']
        axes[1].plot(np.array(r['lags_seconds'])/60, r['correlations'], label=s)
    axes[1].axvline(0, color='black', linewidth=.7)
    axes[1].set_xlabel('Lag in minutes; positive lobe follows negative at positive lag')
    axes[1].set_ylabel('Correlation (same targets for all lags)')
    axes[1].legend(ncol=4, fontsize=8)
    gains = [results['people'][s]['primary']['blocked_test_error_reduction']*100 for s in subjects]
    axes[2].bar(index, gains, color='#365f98')
    axes[2].scatter(index, gains, color='#365f98', s=30, zorder=4, label='Observed held-block gain')
    low, high = [], []
    for s in subjects:
        q = np.percentile(results['people'][s]['null_test_gains'], [2.5, 97.5])*100
        low.append(q[0]); high.append(q[1])
    axes[2].vlines(index, low, high, color='#c46831', linewidth=3, label='95% simulated no-lag range')
    axes[2].axhline(0, color='black', linewidth=.7)
    axes[2].set_ylabel('Held-block error reduction (%)')
    axes[2].legend(fontsize=9)
    for ax in [axes[0], axes[2]]:
        ax.set_xticks(index)
        ax.set_xticklabels(subjects, rotation=25)
    fig.tight_layout()
    fig.savefig(OUT / '01_R1_overview.png', dpi=160)
    plt.close(fig)


def plot_person(subject, a, b, g, stages, result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t = (np.arange(len(a))+.5)*.5
    ic = result['primary']['zero_lag_intercept']
    gain = result['primary']['zero_lag_gain']
    fig, axes = plt.subplots(4, 1, figsize=(13, 9), sharex=True)
    codes = {s: i for i, s in enumerate(['W', 'N1', 'N2', 'N3', 'R', 'L'])}
    axes[0].step(t, [codes.get(str(s), 5) for s in stages], where='mid', color='black')
    axes[0].set_yticks(range(6)); axes[0].set_yticklabels(list(codes))
    axes[0].invert_yaxis(); axes[0].set_title(subject+' | original C1; R1 learned from the other six people')
    axes[1].plot(t, a, color='#365f98', label='Negative R1 lobe (frontal emphasis)', linewidth=.8)
    axes[1].plot(t, b, color='#c46831', label='Positive R1 lobe (temporal emphasis)', linewidth=.8)
    axes[1].plot(t, g, color='grey', alpha=.5, linewidth=.6, label='Global C1')
    axes[1].set_ylabel('Original C1'); axes[1].legend(loc='upper right', fontsize=8)
    axes[2].plot(t, b, color='#c46831', linewidth=.8, label='Positive lobe')
    axes[2].plot(t, ic+gain*a, color='#365f98', linewidth=.8, label='Negative lobe: offset/gain adjusted, zero lag')
    axes[2].set_ylabel('Original C1'); axes[2].legend(loc='upper right', fontsize=8)
    axes[3].plot(t, b-ic-gain*a, color='#62516f', linewidth=.8)
    axes[3].axhline(0, color='grey', linewidth=.5)
    axes[3].set_ylabel('Zero-lag residual C1'); axes[3].set_xlabel('Minutes from recording start')
    fig.tight_layout(); fig.savefig(OUT / (subject+'_curves.png'), dpi=150); plt.close(fig)


def write_report(results):
    lines = ['# R1: regionale C1-Verläufe und Zeitversätze', '',
             '## Fragestellung und Aufteilung', '',
             'Nur die sieben bisherigen Entwicklungsnächte wurden verwendet. Pro Person stammt R1 aus der räumlichen PCA der anderen sechs Personen. Das Vorzeichen wird am bisherigen gemeinsamen R1 ausgerichtet. Das ist eine Entwicklungskontrolle, keine unabhängige Bestätigung der gesamten Methode: Das ursprüngliche spektrale C1-Modell wurde bereits auf diesen sieben Personen gelernt.', '',
             'Positive und negative Ladungen werden getrennt auf Gewichtssumme eins normiert. Die zwei Kurven sind gewichtete Mittel der ORIGINALEN C1-Werte, ohne momentanen Globalabzug, neue Kanalstandardisierung oder Interpolation. Sie heißen positive und negative R1-Seite; frontal/temporal beschreibt ihren Schwerpunkt, keine reine anatomische Parzellierung. Gewichte jeder Person und gemeinsame Darstellung stehen in electrode_weights.csv.', '',
             '## Ausschlagsstärke und Gleichzeitigkeit', '',
             'SD ist die Standardabweichung der gesamten vollständigen Nacht. Die lineare Steigung beschreibt B = Offset + Steigung * A bei gleicher Zeit; A ist die negative, B die positive R1-Seite. Stadienzusammensetzung und Artefakte können diese deskriptiven Kennzahlen beeinflussen.', '',
             '| Person | SD B/A | Korrelation bei 0 | Steigung bei 0 |',
             '|---|---:|---:|---:|']
    for s in spatial.SUBJECTS:
        r = results['people'][s]
        lines.append('| {} | {:.3f} | {:.3f} | {:.3f} |'.format(s, r['sd_positive_over_negative'], r['primary']['zero_lag_correlation'], r['primary']['zero_lag_gain']))
    lines += ['', '## Zeitversätze', '',
              'Primärer Suchbereich: -300 bis +300 Sekunden in 30-Sekunden-Schritten. Positiver Versatz heißt: Die positive R1-Seite folgt der negativen. Für ALLE Kandidaten einer Analyse werden dieselben Zielzeitpunkte verwendet: B am Ziel und A an sämtlichen Verschiebungen müssen vorhanden sein. Das verlangt vollständige 10-Minuten-Fenster und beschränkt die Aussage auf diese Abschnitte. Lücken werden niemals zusammengezogen.', '',
              'Vier zusammenhängende Viertel der ursprünglichen Zeitachse dienen jeweils als Testblock. Offset, Verstärkung und bester Versatz werden nur aus den übrigen Blöcken gelernt. Um den Testblock bleiben zusätzlich zum maximalen Versatz 2,5 Minuten Abstand. Mindestens 80 Lern- und 20 Testpunkte pro Block. Beide Modelle werden auf identischen Testpunkten verglichen. Fehlerreduktion = 1 - Fehlerquadratsumme mit ausgewähltem Versatz / Fehlerquadratsumme bei null. Ein negativer Wert bedeutet Verschlechterung. Das ist zeitliche Generalisierung, keine prospektive Vorhersage.', '',
              '| Person | Ziele | Bester Versatz in gesamter Nacht (s) | Lernversätze der vier Blöcke (s) | Fehlerreduktion im Test |', '|---|---:|---:|---|---:|']
    for s in spatial.SUBJECTS:
        r = results['people'][s]['primary']
        lags = ', '.join(str(f.get('selected_lag_seconds', 'ausgelassen')) for f in r['folds'])
        lines.append('| {} | {} | {} | {} | {:.2f}% |'.format(s, r['eligible_targets'], r['in_sample_best_lag_seconds'], lags, r['blocked_test_error_reduction']*100))
    lines += ['', '## Simulationskontrolle', '',
              'Je Person wird der gemessene globale Verlauf g beibehalten. Zwei gleichzeitige lineare Antworten mit eigenen Offsets und Verstärkungen werden ergänzt durch korreliertes bivariates AR(1)-Rauschen. Die Innovationen dürfen zeitgleich korrelieren, beide Kanäle verwenden dieselbe Persistenz: Es ist kein gerichteter Versatz eingebaut. Verstärkungen, Residualkovarianz und gemeinsame Persistenz werden aus dieser Entwicklungsnacht geschätzt. Fehlende Karten bleiben an denselben Zeiten fehlend. Exakt dieselbe Versatzsuche und Blockprüfung wird wiederholt.', '',
              'Diese parametrische Gegenprobe ist bewusst begrenzt: nichtstationäre regionale Effekte, unterschiedliche Filterdynamiken und EOG/EMG werden nicht vollständig modelliert. Monte-Carlo-Anteile sind Entwicklungsdiagnosen, keine bestätigten Signifikanztests. Der globale Verlauf enthält dieselben Elektroden; die Gegenprobe beweist deshalb auch keine unabhängige regionale Physiologie.', '',
              '| Person | 95%-Bereich ohne eingebauten Versatz: Test-Fehlerreduktion | Anteil Simulationen >= Beobachtung (mit +1) |', '|---|---|---:|']
    for s in spatial.SUBJECTS:
        r = results['people'][s]
        q = np.percentile(r['null_test_gains'], [2.5, 97.5])*100
        lines.append('| {} | {:.2f}% bis {:.2f}% | {:.3f} |'.format(s, q[0], q[1], r['null_exceedance']))
    lines += ['', 'Gleich nach Personen gewichtete mittlere Test-Fehlerreduktion: {:.2f}%; 95%-Nullbereich {:.2f}% bis {:.2f}%; Monte-Carlo-Anteil {:.3f}.'.format(results['cohort']['observed_mean_gain']*100, *[100*v for v in results['cohort']['null_95_range']], results['cohort']['null_exceedance']), '',
              'Positive Kontrolle: zwei Kurven aus einem gemeinsamen AR(1)-Treiber (Persistenz 0,9), B folgt A um 60 Sekunden; zusätzliche unabhängige Messstreuung SD 0,15 bei Treiber-SD 1. Tatsächliche Nachtlängen und Lückenmasken bleiben erhalten. Ergebnisse: '+json.dumps(results['positive_control'], ensure_ascii=False), '',
              '## Zusatzprüfungen', '',
              'metrics.json enthält getrennte Stadienmittel und SDs, einen erweiterten Suchbereich von +/-10 Minuten, eine N2-Auswahl mit durchgehend N2 im gesamten Suchfenster, Kreuzkorrelation der ersten Differenzen und eine Analyse der Residuen nach Anpassung an den gleichzeitigen globalen Verlauf. Diese Varianten sind Entwicklungs-Sensitivitäten, keine zusätzlichen bestätigten Hypothesen. Die N2-Prüfung hat hier keine ausreichenden Testblöcke; aus ihr darf kein Ausschluss stadienabhängiger Verzögerungen abgeleitet werden. Negative Residualkorrelation nach globaler Anpassung ist ebenfalls kein unabhängiger Nachweis gegensinniger regionaler Prozesse.', '',
              'Zusätzlich: Ausschluss unbekannter L-Epochen, Gleichgewichtung statt R1-Betragsgewichtung innerhalb derselben Vorzeichengruppen und Kreuzkorrelation mit sämtlichen verfügbaren Paaren je Versatz. Bei der letzten Variante unterscheiden sich die Stichproben zwischen Versätzen; sie ist nur eine Sensitivitätsbeschreibung, nicht der primäre faire Modellvergleich.', '',
              '| Person | SD B/A ohne L | SD B/A gleichgewichtet | Bester Versatz alle verfügbaren Paare (s) |',
              '|---|---:|---:|---:|']
    for s in spatial.SUBJECTS:
        r = results['people'][s]
        lines.append('| {} | {:.3f} | {:.3f} | {} |'.format(s, r['scored_only_sd_ratio'], r['equal_weight_sd_ratio'], r['pairwise_all_available']['best_positive_correlation_lag_seconds']))
    lines += ['',
              '## Grenzen und nächster Schritt', '',
              'Zeitauflösung 30 Sekunden. Untersucht werden langsame C1-Änderungen, keine EEG-Phasen, keine Richtung kausaler Hirnkommunikation. Die Referenzfrage und getrennte EOG-/EMG-/Artefaktkontrollen bleiben offen. Zunächst die Regeln anhand dieser sieben Personen festlegen, danach eingefrorene R1-Gewichte und Auswertung auf den bisher unbenutzten ANPHY-Personen bestätigen. Weitere EEGs und Archive wurden nicht geöffnet.', '',
              'Alle Parameter, Prüfblöcke, Gewichte, Eingabe-SHA256 und Zufallsstartwert stehen in metrics.json. Abbildungen: 01_R1_overview.png sowie je Person *_curves.png. Wiederholung: Python r1_temporal.py --simulations 199.']
    (OUT / 'Bericht.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--simulations', type=int, default=199)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    people, channels, xyz, hashes = spatial.load_data()
    hashes[str(Path(__file__))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    reference_path = PCA / 'Ergebnisse' / 'contrast_model.npz'
    reference = np.load(reference_path)['basis'][:, 0]
    hashes[str(reference_path)] = hashlib.sha256(reference_path.read_bytes()).hexdigest()
    results = {'seed': SEED, 'simulations_per_person': args.simulations,
               'epoch_seconds': 30, 'primary_max_lag_seconds': 300,
               'source_sha256': hashes, 'subjects': spatial.SUBJECTS, 'channels': channels, 'people': {}}
    rng = np.random.default_rng(SEED)
    rows = []
    null_cohort = []
    curves = {}
    for subject in spatial.SUBJECTS:
        print('Analyse', subject, flush=True)
        model_path = PCA / 'Ergebnisse' / (subject+'_held_person_contrast_model.npz')
        hashes[str(model_path)] = hashlib.sha256(model_path.read_bytes()).hexdigest()
        loading = np.load(model_path)['basis'][:, 0]
        if loading @ reference < 0:
            loading = -loading
        person = people[subject]
        x, stages = person['full'], person['stages']
        a, b, wn, wp = regional_curves(x, loading)
        g = x.mean(axis=1)
        valid = np.isfinite(a) & np.isfinite(b)
        g_filled = g.copy()
        # Only the simulation's hidden common driver is interpolated at absent maps.
        # Those maps remain absent in every simulated and observed analysis.
        g_filled[~valid] = np.interp(np.flatnonzero(~valid), np.flatnonzero(valid), g[valid])
        fitted, residual = global_model(a, b, g)
        primary = lag_analysis(a, b)
        stage_stats = {}
        for stage in ['W', 'N1', 'N2', 'N3', 'R', 'L']:
            mask = valid & (stages == stage)
            if mask.sum() >= 2:
                stage_stats[stage] = {'n': int(mask.sum()), 'negative_mean': float(a[mask].mean()),
                                     'positive_mean': float(b[mask].mean()),
                                     'negative_sd': float(a[mask].std()), 'positive_sd': float(b[mask].std())}
        diffa, diffb = np.r_[np.nan, np.diff(a)], np.r_[np.nan, np.diff(b)]
        result = {'sd_negative': float(a[valid].std()), 'sd_positive': float(b[valid].std()),
                  'sd_positive_over_negative': float(b[valid].std()/a[valid].std()),
                  'primary': primary, 'stages': stage_stats, 'global_null_fit': fitted,
                  'global_residuals': lag_analysis(residual[:, 0], residual[:, 1]),
                  'first_differences': lag_analysis(diffa, diffb),
                  'N2_only': lag_analysis(a, b, eligible=stages == 'N2'),
                  'extended_10min': lag_analysis(a, b, maxlag=20)}
        scored = valid & np.isin(stages, ['W', 'N1', 'N2', 'N3', 'R'])
        result['scored_only_sd_ratio'] = float(b[scored].std()/a[scored].std())
        scored_a, scored_b = a.copy(), b.copy()
        scored_a[~scored] = np.nan; scored_b[~scored] = np.nan
        result['scored_only_lags'] = lag_analysis(scored_a, scored_b)
        ea, eb, _, _ = regional_curves(x, np.sign(loading))
        result['equal_weight_sd_ratio'] = float(eb[valid].std()/ea[valid].std())
        result['equal_weight_lags'] = lag_analysis(ea, eb)
        result['pairwise_all_available'] = pairwise_profile(a, b)
        null = []
        for iteration in range(args.simulations):
            na, nb = simulate_null(g_filled, valid, fitted, rng)
            null.append(lag_analysis(na, nb)['blocked_test_error_reduction'])
        observed = primary['blocked_test_error_reduction']
        result['null_test_gains'] = null
        result['null_exceedance'] = float((1+np.sum(np.array(null) >= observed))/(1+len(null)))
        results['people'][subject] = result
        null_cohort.append(null)
        for i, ch in enumerate(channels):
            rows.append({'person': subject, 'channel': ch, 'R1_loading': loading[i],
                         'negative_weight': wn[i], 'positive_weight': wp[i]})
        np.savez(OUT / (subject+'_regional_curves.npz'), negative=a, positive=b, global_C1=g,
                 stages=stages, epoch_index=np.arange(len(a)), negative_weights=wn, positive_weights=wp)
        curves[subject] = (a, b, g, stages)
        print('  Test-Fehlerreduktion {:.3f}; Nullanteil {:.3f}'.format(observed, result['null_exceedance']), flush=True)
    obs = float(np.mean([results['people'][s]['primary']['blocked_test_error_reduction'] for s in spatial.SUBJECTS]))
    null_mean = np.mean(null_cohort, axis=0)
    results['cohort'] = {'observed_mean_gain': obs, 'null_95_range': np.percentile(null_mean, [2.5, 97.5]).tolist(),
                         'null_exceedance': float((1+np.sum(null_mean >= obs))/(1+len(null_mean)))}
    # Positive controls verify lag sign, selection and held-block comparison.
    positive_gains, recovered = [], []
    for subject in spatial.SUBJECTS:
        valid = people[subject]['complete']
        for trial in range(20):
            driver = lfilter([np.sqrt(1-.9**2)], [1, -.9], rng.normal(size=len(valid)+300))[300:]
            pa = driver+rng.normal(0, .15, len(valid))
            pb = np.r_[np.full(2, np.nan), driver[:-2]]+rng.normal(0, .15, len(valid))
            pa[~valid] = np.nan; pb[~valid] = np.nan
            r = lag_analysis(pa, pb)
            positive_gains.append(r['blocked_test_error_reduction'])
            recovered.append(r['in_sample_best_lag_seconds'] == 60)
    results['positive_control'] = {'simulated_nights': len(recovered), 'fraction_exact_60s_recovered': float(np.mean(recovered)),
                                   'median_held_block_error_reduction': float(np.median(positive_gains))}
    # Include the frozen seven-person weights solely for future interpretation.
    wn, wp = np.maximum(-reference, 0), np.maximum(reference, 0)
    wn /= wn.sum(); wp /= wp.sum()
    for i, ch in enumerate(channels):
        rows.append({'person': 'ALL_SEVEN_FROZEN_CANDIDATE', 'channel': ch, 'R1_loading': reference[i],
                     'negative_weight': wn[i], 'positive_weight': wp[i]})
    with (OUT / 'electrode_weights.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (OUT / 'metrics.json').write_text(json.dumps(results, indent=2, allow_nan=False), encoding='utf-8')
    write_report(results)
    overview(results)
    for s in spatial.SUBJECTS:
        plot_person(s, *curves[s], results['people'][s])
    print('Gespeichert:', OUT, flush=True)


if __name__ == '__main__':
    main()
