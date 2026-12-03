# Punkt 3: Vergleich mit festen Spektral-Baselines

Festgelegt am 02.12.2026 vor Berechnung neuer ANPHY-Baselinewerte. Reviewer 2, Major comment 3. Zusatzanalyse nach Begutachtung, keine neue konfirmatorische Testfamilie. Keine Veraenderung bisheriger Figuren oder der C1-/R1-Modelle.

## Signale und Spektren

Alle 28 Naechte, identische 63 EEG-Kanaele, als geliefert ohne neue Referenz oder ICA. Import, Resampling 1000 auf 256 Hz, kontinuierliche FIR-Filterung 0.1-60 Hz, Original-Qualitaetsmasken und 30-s-Epochen unveraendert. Original-C1 aus den EEG-Epochen bis 1e-7 reproduzieren. Neue Baselines nur auf urspruenglich vollstaendigen gescorten Karten berechnen; kein datenabhaengiges Wechseln der Kanalzahl.

Welch-PSD: Hann-Fenster, 4 Sekunden (1024 Samples), 50 Prozent Ueberlappung, konstantes Detrending pro Segment, nfft=1024, einseitige Dichte, arithmetischer Mittelwert der Segmentspektren, Frequenzschritt 0.25 Hz. Ausgang sind die vorverarbeiteten Spannungen. Beide Baselines sind invariant gegen eine gemeinsame positive Amplitudenskalierung je Kanal; sie erfordern keine erneute C1-Voltagenormierung. Keine C1-Frequenzgewichtung auf die Baselines anwenden.

## Zwei feste Masse und Vorzeichen

1. Natuerlicher Logarithmus der Delta/Beta-Leistungsratio: Delta 0.5-4 Hz, Beta 15-30 Hz, trapezoidale Integration einschliesslich Bandgrenzen, log(Pdelta/Pbeta). Nichtpositive oder nichtendliche Bandpower ist ungueltig. Fuer den Vergleich Vorzeichen umkehren: B_ratio=-ln(Pdelta/Pbeta), damit wie bei C1 kleinere Werte eine staerkere langsame Signatur bedeuten.
2. Aperiodischer Exponent mit FOOOF 1.1.1 nach Donoghue et al. (2020). Spektralbereich 2-30 Hz, fixed mode ohne knee, peak_width_limits=[1,6] Hz, max_n_peaks=6, min_peak_height=0.1 (log10-Power), peak_threshold=2. PSD linear an die API uebergeben. Das Modell trennt spektrale Spitzen vom aperiodischen Hintergrund; keine naive unbereinigte Log-Log-Steigung als Ersatz. Exponent chi aus log10(P)=offset-chi*log10(f) nach Peakabzug. Vergleichswert B_exp=-chi, ohne nachtraegliche Vorzeichenwahl oder Beschneidung der Exponenten.

Der obere Fitbereich bleibt unter der C1-Obergrenze und deutlich unter Netzfrequenz/Filtergrenze. Der untere Fitbereich 2 Hz folgt dem in Donoghue et al. verwendeten Grundansatz; ausgepraegte niederfrequente Kruemmung bleibt eine moegliche Modellgrenze. Die Einstellungen bleiben bei allen Stadien, Kanaelen und Personen identisch. Technische Tests und ein Entwicklungs-Pilot dienen Implementierung/Fitdiagnostik, nicht der Auswahl einer besonders guenstigen Baseline. Notwendige Aenderungen wuerden vor Kohortenrechnung gesondert dokumentiert.

## Fits und Qualitaet

Pro Kanal-Epoche speichern: Status (nicht angefordert / erfolgreich / ungueltiges Spektrum / Fit fehlgeschlagen), Exponent, Offset, R^2 des Gesamtfits, mittleren absoluten Fehler in log10-Power, Peakanzahl und Gaussianparameter. Primaranalyse: numerisch erfolgreicher Fit mit endlichen Parametern, endlichem Gesamtfit, R^2 und Fehler; kein Ausschluss anhand eines gewuenschten Exponenten oder Stadienkontrasts. Fitguete nicht als Garant physiologischer Validitaet behandeln.

Vorab definierte strengere Sensitivitaet: zusaetzlich R^2>=0.90 und MAE<=0.10 log10-Einheiten fuer jeden der 63 Kanaele. Wieder alle drei Masse auf identischen Epochen vergleichen. Fallzahlen und Stadienausfaelle berichten; bei weniger als 30 gemeinsamen W-/N3-Epochen kein regionaler Endpunkt. Falls die strenge Auswahl wenig uebrig laesst, keine nachtraegliche Lockerung, sondern Einschraenkung benennen.

Fitqualitaet und Fehler nach Person und Stadium dokumentieren. Exemplarische PSDs fuer Fp1, Cz und T7: je Stadium erster, mittlerer und letzter urspruenglich vollstaendiger Zeitpunkt der Entwicklungsnacht EPCTL11. Zusaetzlich fuer jede Nacht vorab systematische Beispiel-PSDs dieser Kanaele speichern, damit problematische/typische Fits spaeter sichtbar gemacht werden koennen, ohne neu auf Rohdaten zugreifen zu muessen.

## Gepaarte Vergleiche

Pro Person Schnittmenge vollstaendiger gescorter Karten fuer Original-C1 und beide Baselines. Globale Werte sind das arithmetische Mittel derselben 63 Kanaele. Spearman gegen W=0, N1=1, N2=2, N3=3; REM keine NREM-Rangzahl. Mindestens 30 gemeinsame NREM-Epochen und mindestens zwei Rangwerte. Negative Korrelationen sind nach der festen Orientierung fuer alle drei Masse zu erwarten.

Regionalwerte: unveraenderte positiven/negativen R1-Ladungsgewichte separat auf Summe eins normieren; Kontrast temporal minus frontal. Keine Baseline-spezifische PCA/Regionenwahl. Mittelwerte pro Person/Stadium ab mindestens 30 gemeinsamen Epochen; W-minus-N3 als Differenz dieser Kontraste, mindestens 30 in beiden Stadien.

Neben den verschiedenen Originaleinheiten eine dimensionslose Vergleichsskala: fuer jede Person und jedes Mass die Standardabweichung aller Werte ueber die gemeinsamen gescorten Epochen und alle 63 Kanaele (Population-SD). Den regionalen Endpunkt durch diesen einzigen positiven Skalenfaktor teilen. Keine getrennte Kanal-Standardisierung, kein zusaetzliches Zentrieren der Karten. Dies ist ein skalierter regionaler Endpunkt, kein Cohen-d. Identische Epochen und identische regionale Gewichte auch nach Skalierung. Den Skalenfaktor fuer die strenge Sensitivitaet auf deren eigener gemeinsamen Maske schaetzen und getrennt berichten.

Entwicklung (7) und Bestaetigung (21) getrennt; Fallzahlen endpunktspezifisch. Personenmediane mit deskriptiven 95%-Bootstrapintervallen (10000 Personenresamples, Seed 20261202). Gepaarte Differenzen der Korrelationen und skalierten Endpunkte innerhalb derselben Personen; keine Auswahl guenstiger Vorzeichen und kein nachtraeglicher Ueberlegenheitstest. Originale Figuren bleiben unveraendert, neue Vergleiche ins Supplemental.

Interpretation: AASM-Labels und alle drei Variablen beruhen auf EEG-Spektralinformation. Uebereinstimmung ist erwartbar und keine unabhaengige physiologische Validierung lokaler Schlaftiefe. Gleiche Stadienkorrelation bedeutet nicht, dass die Masse gleiche lokale Kontraste oder identische Dynamik innerhalb eines Stadiums erfassen. Eine Ueberlegenheit von C1 ist keine Voraussetzung fuer eine informative, ehrliche Revision.

## Ausfuehrung und Quellen

Research-CPU mit begrenzten parallelen Prozessen und niedriger Prioritaet, keine GPU erforderlich. Persistente tmux-Sitzung, atomare Kanalcheckpoints, Pruefsummen fuer Code/Protokoll/Eingaben/Modelle/Ergebnisse, Stoppdatei und Wiederaufnahme. Bereits verifizierte Archive verwenden; keine erneuten Downloads ohne Bedarf. Fremde Jobs nicht veraendern.

- Donoghue et al. (2020), DOI 10.1038/s41593-020-00744-x, https://www.nature.com/articles/s41593-020-00744-x
- FOOOF 1.1.1: https://fooof-tools.github.io/fooof/
- Fitqualitaet und ihre Grenzen: https://fooof-tools.github.io/fooof/auto_tutorials/plot_07-TroubleShooting.html
- Parameter: https://fooof-tools.github.io/fooof/generated/fooof.FOOOF.html

Die Paketversion 1.1.1 wird fuer Reproduzierbarkeit festgehalten; keine Umstellung der bisherigen NumPy-/SciPy-/MNE-Versionen.
