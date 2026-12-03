"""Create complete methods/results tables from the seven completed nights."""
import json
from pathlib import Path
import numpy as np
from clean_eog import OUT, ROOT, SUBJECTS, VARIANTS, sha


def main():
    r = json.loads((OUT/'metrics.json').read_text(encoding='utf-8'))
    calibration = json.loads((OUT/'calibration_transfer.json').read_text(encoding='utf-8'))
    quiet = json.loads((OUT/'quiet_EOG_original_pairs.json').read_text(encoding='utf-8'))
    variants = ['original', 'diff_restd', 'two_restd', 'diff_fixedstd', 'two_fixedstd']
    people = r['people']
    lines = ['# EOG-Bereinigung: Methoden und Ergebnisse', '',
        'Explorative Vorarbeit 06 vom 9. Oktober 2026, ausschließlich sieben Entwicklungsnächte. '
        'Originale EDFs, C1-Modelle, räumliche Gewichte und bisherige Ergebnisse unverändert. '
        'Regression kann gemeinsame Gehirnaktivität entfernen und Augenanteile übriglassen. '
        'Kein Artefakt-Goldstandard und keine unabhängige Bestätigung.', '',
        '## Durchführung', '',
        'Originale EEG-Umrechnung aus EDF, MNE-Resampling auf 256 Hz und kontinuierlicher Filter 0,1–60 Hz. '
        'Kanalweise Wiedergewinnung der gespeicherten Spektren und C1-Werte. '
        'Niedrigfrequentes EEG und EOG werden zusätzlich bei 0,3–5 Hz gefiltert (Butterworth, Ordnung 4, beide Richtungen). '
        'Dimensionslos skalierte EOG-Differenz als Einprädiktor-Variante; zusätzlich EOG-Summe als Zweiprädiktor-Variante. '
        'Letztere entspricht algebraisch der Regression auf beide ursprünglichen EOG-Kanäle. '
        'Die ANPHY-Beschreibung nennt vertikale und horizontale EOG-Ableitungen; ihre Zuordnung zu EOG1/EOG2 ist im EDF nicht belegt. '
        'Die Differenz ist keine hier bestätigte physikalische Montage, die Summe kein belegter Referenzanteil. '
        'OLS mit Trainingszentrierung, pro EEG-Kanal nur gültige Wach-/N1-Epochen ab dem jeweiligen EOG-Stadienmedian. '
        'Keine N2-, N3- oder REM-Epochen zur Koeffizientenschätzung. '
        'Nur den vorhergesagten niedrigfrequenten Anteil abziehen. Keine ICA, Neureferenzierung oder Optimierung nach C1-Kontrast.', '',
        'Mittelwert und Standardabweichung erneut auf denselben ursprünglich gültigen Kanalepochen bestimmen. '
        'Ergänzend alte Normalisierungsparameter behalten. Spektraler Filter und spektrale PCA bleiben fest. '
        'Originale Amplituden-/Netzfrequenzgrenzen zusätzlich auf korrigierte Signale anwenden. '
        'Alle Vergleiche verwenden gemeinsame vollständige Karten aller Varianten. '
        'R1-Kontrast mit bisherigen Gewichten, Früh/Spät-Paare mit jeweils aus sechs Personen gelernten Gewichten. '
        'Die erneute räumliche PCA dient nur einer Stabilitätsdiagnose und definiert keine neuen Vergleichsgewichte.', '',
        '## Wiedergewinnung, Stichprobe und Normalisierung', '',
        '| Person | vollständige Originalkarten | gemeinsame Karten | minimale Trainingsepochen je Kanal | maximaler C1-Wiedergewinnungsfehler | medianes SD-Verhältnis Differenz / beide |',
        '|---|---:|---:|---:|---:|---:|']
    for s in SUBJECTS:
        p = people[s]
        ratio = p['median_std_ratio_diff_two']
        lines.append(f'| {s} | {p["original_complete"]} | {p["common_complete"]} | {p["min_training_epochs"]} | '
                     f'{p["max_C1_replay_error"]:.2g} | {ratio[0]:.3f} / {ratio[1]:.3f} |')
    lines += ['', '## Stadienmittel des festen R1-Kontrasts', '',
        'Mittelwert pro Person/Stadium, dann gleiche Gewichtung der sieben Personen. Ursprüngliche C1-Skala; keine Artefakt-Prozentwerte.', '',
        '| Variante | Wach | N1 | N2 | N3 | REM |', '|---|---:|---:|---:|---:|---:|']
    for v in variants:
        lines.append('| '+r['labels'][v]+' | '+' | '.join(f'{x:.3f}' for x in r['stage_means'][v])+' |')
    lines += ['', '## N2-Früh/Spät: dieselben ursprünglichen Paare', '',
        'Mediane Kontraständerung spät minus früh; negative Werte entsprechen dem vorgemerkten Effekt. '
        'Ursprüngliche Paarzuordnung wird nicht nach Korrektur verändert. Deshalb zusätzlich neues Matching unten.', '',
        '| Person | gemeinsame Paare | Original | Differenz, neu normiert | beide, neu normiert | Differenz, alte Norm | beide, alte Norm |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for s in SUBJECTS:
        p = people[s]
        lines.append(f'| {s} | {p["common_original_pairs"]} | '+' | '.join(
            f'{p["variants"][v]["fixed_pairs_median_change"]:.3f}' for v in variants)+' |')
    lines += ['| Median über Personen | | '+' | '.join(
        f'{r["median_fixed_pair_changes_across_persons"][v]:.3f}' for v in variants)+' |', '',
        '## N2-Früh/Spät: erneutes Matching auf korrigiertes globales C1', '',
        'Unveränderte Schlafdrittel, exaktes N2 und Kaliper 0,2 der jeweiligen NREM-Standardabweichung des globalen C1. '
        'Greedy-Zuordnung ohne Wiederverwendung. Tabelle zeigt Paarzahl und mediane Änderung.', '',
        '| Person | Original | Differenz, neu normiert | beide, neu normiert |', '|---|---:|---:|---:|']
    for s in SUBJECTS:
        p = people[s]['variants']
        lines.append('| '+s+' | '+' | '.join(f'{p[v]["rematched_pairs"]} / {p[v]["rematched_median_change"]:.3f}'
                          for v in ['original', 'diff_restd', 'two_restd'])+' |')
    lines += ['', '## Ähnlichkeit der N2-Kontrastverläufe und verbleibender EOG-Bezug', '',
        '| Person | Korrelation Original/Differenz | Original/beide | EOG-Testfehlerreduktion Original | nach Differenz | nach beiden |',
        '|---|---:|---:|---:|---:|---:|']
    for s in SUBJECTS:
        p = people[s]['variants']
        lines.append(f'| {s} | {p["diff_restd"]["N2_contrast_correlation_with_original"]:.3f} | '
                     f'{p["two_restd"]["N2_contrast_correlation_with_original"]:.3f} | '+' | '.join(
                         f'{100*p[v]["auxiliary_block_models"]["EOG_test_error_reduction"]:.1f}%' for v in ['original', 'diff_restd', 'two_restd'])+' |')
    lines += ['', 'Die bedingten EOG-Modelle entsprechen Vorarbeit 05: Stadium und eigene kubische globale C1-Kurve je Stadium, '
        'vier chronologische Testblöcke, fünf Minuten Abstand, Ridge-Strafe 0,1. '
        'EOG-Testfehlerreduktion ist Vorhersagezusatznutzen, kein Artefaktanteil. '
        'Die Reinigung selbst wurde in Wach/N1 aus der ganzen Nacht geschätzt; die Testblöcke sind deshalb keine vollständig unabhängige End-to-End-Validierung.', '',
        '## Räumliche Stabilitätsdiagnose', '',
        'Nach den ersten sechs Nächten zeigte sich eine veränderte Reihenfolge der Modi. Zusätzlich zum ersten Modus wird deshalb '
        'die ähnlichste Richtung unter den ersten sechs Modi angegeben; dies ist eine nachträgliche Stabilitätsdiagnose, kein Neulernen der Kontrastgewichte. '
        'Die Projektion auf die unveränderte ursprüngliche R1-Richtung wird ebenfalls angegeben.', '',
        '| Variante | Kosinus erster Modus | Rang ähnlichster Modus | dessen Kosinus | dessen relative Varianz | Varianz entlang festem ursprünglichem R1 |',
        '|---|---:|---:|---:|---:|---:|']
    for v, d in r['relative_spatial_PCA_diagnostic'].items():
        lines.append(f'| {r["labels"][v]} | {d["first_mode_absolute_cosine_with_original_R1"]:.3f} | '
            f'{d["closest_mode_among_first_six_rank"]} | {d["closest_mode_absolute_cosine"]:.3f} | '
            f'{100*d["closest_mode_variance_fraction"]:.1f}% | {100*d["fixed_original_R1_direction_variance_fraction"]:.1f}% |')
    lines += ['', '## Direkte Sichtkontrolle und Kontrolle der Reinigung', '',
        'N2-Paare aus oberem/unterem EOG-Quartil bei ähnlichem ursprünglichem globalem C1 und maximal zehn Minuten Abstand. '
        'Ein Paar je Person anhand medianer EOG-Ratio ausgewählt; kein Auswahlkriterium auf Basis des regionalen Kontrasts. '
        'Grafiken zeigen EOG, Fp1, Fz, T7, O1 und C1-Karten auf gemeinsamer Skala. ANPHY-Mittelpositionen wie in Vorarbeit 02. '
        'Das ist eine explorative Sichtprüfung, keine verblindete neurologische Annotation.', '',
        'Ergänzende Kontrolle während des Laufs festgelegt, ohne Korrekturparameter zu ändern: '
        'Koeffizienten auf niedrigere EOG-Wachhälfte übertragen, die nicht zur Schätzung benutzt wurde. '
        'Eine Wach-Beispielgrafik pro Person zeigt die Epoche nahe dem oberen EOG-Quartil. '
        'Signale werden für die Darstellung je Kurve mittelwertzentriert. '
        'Korrelationen unten beziehen sich auf bandbegrenztes EEG/EOG in den nicht verwendeten Wach-Epochen.', '',
        '| Person | nicht verwendete Wach-Epochen | Fp1 r: Original / Differenz / beide | T7 r: Original / Differenz / beide |',
        '|---|---:|---:|---:|']
    for s in SUBJECTS:
        p = calibration[s]
        vals = [' / '.join(f'{x:.3f}' for x in p['channels'][c]['held_wake_EEG_EOG_correlation_original_diff_two']) for c in ['Fp1', 'T7']]
        lines.append(f'| {s} | {p["held_low_EOG_wake_epochs"]} | {vals[0]} | {vals[1]} |')
    lines += ['', '## Ergänzende EOG-Auswahl ohne Bereinigung', '',
        'Nach den ersten vier Regressionsresultaten als Zusatzkontrolle festgelegt, vor Berechnung dieser Tabelle. '
        'Marker: quadratische Kombination beider einzeln gefilterter EOG-Kanäle aus Vorarbeit 05. '
        'Unveränderte ursprüngliche N2-Paare, beide Mitglieder unter dem jeweiligen personenspezifischen N2-Median '
        'beziehungsweise dem 75-Prozent-Quantil. Beide Schwellen vollständig berichtet. '
        'Keine Artefaktfreiheit, keine neue C1-Normalisierung und keine zusätzliche EMG-Selektion. '
        'Paarzahl unter 15 als unzureichend für die bisherige Kohortenzusammenfassung kennzeichnen.', '',
        '| Person | Median-Schwelle: Paare / Änderung | 75%-Schwelle: Paare / Änderung |',
        '|---|---:|---:|']
    for s in SUBJECTS:
        p = quiet['people'][s]['thresholds']
        lines.append('| '+s+' | '+' | '.join(f'{p[q]["pairs"]} / {p[q]["median_change"]:.3f}' for q in ['0.5', '0.75'])+' |')
    lines += ['', '## Grenzen', '',
        'Keine Schlussfolgerung vollständig artefaktfrei. Die Differenz kann gemeinsame Augenanteile auslöschen; '
        'die zweite Variante kann gemeinsame Gehirn-/Referenzanteile entfernen. '
        'Eine in Wach/N1 gelernte lineare Übertragung kann während des Schlafs unvollständig sein. '
        'Das Korrekturband 0,3–5 Hz deckt nicht jede Augenverunreinigung ab. '
        'Eine aktuelle MNE-Regressionsimplementierung wird nicht unverändert benutzt; diese eigene bandbegrenzte Sensitivität erhält die ursprüngliche EEG-Referenz. '
        'Die ungeklärte elektronische Originalreferenz bleibt eine Einschränkung. '
        'C1 nach Reinigung wird mit dem ursprünglichen Spektrenmodell ausgewertet; keine neue Geräte-/Kohorteneichung durchgeführt. '
        'Weitere Personen bleiben für eine spätere Bestätigung zurückgehalten.', '',
        'Regressionsgrundlage: https://mne.tools/stable/auto_tutorials/preprocessing/35_artifact_correction_regression.html . '
        'Dort wird ebenfalls auf Unterschiede zwischen Reinigungsverfahren und den Einfluss der Referenz hingewiesen.', '',
        '## Dateien und Prüfung', '',
        '`01_EOG_Sensitivitaet.png`: Stadienkontrast und feste/neue N2-Paare. '
        '`*_Sichtkontrolle.png`: sieben N2-Beispiele. `*_Wachkontrolle.png`: sieben Wach-Beispiele. '
        '`metrics.json`, `calibration_transfer.json`: Kennzahlen. `*_clean_C1.npz`: neu berechnete Karten. '
        '`*_channel.npz`: Koeffizienten, Wiedergewinnungsfehler, SD-Verhältnisse und Original-/Korrektursignale der N2-Beispiele. '
        'Quell-SHA256 in Signaturdateien und metrics.json; EDF nur Pfad/Größe/Änderungszeit, keine neue vollständige EDF-Prüfsumme.', '',
        'Vier Funktionstests: bekannte Augenmischung mit unabhängiger Gehirnaktivität; Invarianz gegenüber Hilfskanal-Einheiten; '
        'Entfernung echter gemeinsamer Gehirnaktivität als Grenze; Paarung nach Tiefe, Zeitnähe und ohne Wiederverwendung.', '']
    (OUT/'Bericht.md').write_text('\n'.join(lines), encoding='utf-8')
    r['source_sha256'][str(ROOT/'calibration_review.py')] = sha(ROOT/'calibration_review.py')
    r['source_sha256'][str(OUT/'calibration_transfer.json')] = sha(OUT/'calibration_transfer.json')
    r['source_sha256'][str(ROOT/'write_report.py')] = sha(ROOT/'write_report.py')
    r['source_sha256'][str(ROOT/'quiet_pairs.py')] = sha(ROOT/'quiet_pairs.py')
    r['source_sha256'][str(OUT/'quiet_EOG_original_pairs.json')] = sha(OUT/'quiet_EOG_original_pairs.json')
    (OUT/'metrics.json').write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding='utf-8')
    print('Bericht erstellt')


if __name__ == '__main__':
    main()
