# Bestätigungsprotokoll für die ANPHY-C1-Analyse

Version 1.0, 09.10.2026. Lokal festgehalten vor Betrachtung der Ergebnisse der 21 Bestätigungspersonen; keine öffentliche Vorregistrierung. Diese Fassung ersetzt den Entwurf 0.1 für die drei Hauptprüfungen. Änderungen nach Ergebnisöffnung werden getrennt als explorativ dokumentiert. Dieses Protokoll autorisiert noch keinen automatischen Analyselauf.

## Daten und unveränderte Methode

Die sieben bisherigen Nächte dienen ausschließlich der Entwicklung. Bestätigung an den übrigen 21 vorhandenen Personen: EPCTL01, 02, 03, 04, 06, 09, 10, 12, 13, 15, 16, 17, 19, 20, 21, 22, 23, 24, 26, 27 und 28. Eine Nacht je Person; Personen werden gleich gewichtet. EPCTL08 ist nicht verfügbar.

Verwendet werden die bereits berechneten C1-Werte mit festem spektralem Filter und festem PCA-Modell aus den sieben Entwicklungsnächten. Die ursprüngliche Normalisierung je Elektrode und Nacht bleibt bestehen. Keine zusätzliche Zielnacht-Frequenzeichung, keine neue Spektren-PCA und keine neue Referenzierung für die Hauptanalyse. Modelle und Quellprogramme sind durch die Prüfsummen in `Quellstand.json` dokumentiert.

Es gelten die ursprünglichen Kanal-Epochen-Qualitätskennzeichen. Keine Imputation. Für räumliche Vergleiche werden nur vollständige Karten aller 63 Elektroden mit bekannten Schlaflabels verwendet. Für den globalen C1-Wert bei der Label-Prüfung genügen mindestens 32 gültige Elektroden; er ist deren arithmetischer Mittelwert. Nicht auswertbare Personen und Qualitätsverluste werden je Prüfung berichtet und nicht nach Effektrichtung ausgewählt.

## 1. Stimmt C1 mit professionellen Schlaflabels überein?

Je Person wird die Spearman-Korrelation des globalen C1 mit dem Tiefenrang W=0, N1=1, N2=2, N3=3 berechnet. REM wird nicht auf dieser ordinalen Skala eingeordnet. Mindestens 30 geeignete Epochen und mindestens zwei vertretene Rangstufen sind erforderlich; ein konstanter C1-Verlauf liefert keine definierte Korrelation und wird als nicht auswertbar berichtet.

**Primäre Kennzahl:** die Korrelation je Person. **Erwartung:** negativ, da kleinere C1-Werte tiefere Schlafzustände anzeigen. Zusätzlich werden C1-Verteilungen aller fünf Stadien und die W-gegen-N3-AUC dargestellt; für die AUC mindestens 15 geeignete Epochen je W und N3. Diese Zusatzdarstellungen ersetzen den Hauptendpunkt nicht.

## 2. Bleibt R1 mit seinem stadienabhängigen Kontrast erhalten?

Das R1-Muster aus allen sieben Entwicklungsnächten bleibt unverändert. Positive Gewichte und Beträge negativer Gewichte werden jeweils auf Summe 1 normiert. Auf jeder vollständigen Karte werden die zwei gewichteten C1-Mittelwerte berechnet. Der Kontrast ist `D = positive Seite minus negative Seite`, topographisch ungefähr temporal minus frontal. Kanalreihenfolge wird anhand der Namen abgeglichen. Keine Neuwahl der Seiten und kein ergebnisabhängiger Vorzeichenwechsel.

Je Person werden die mittleren D-Werte für W, N1, N2, N3 und R dargestellt. Ein Stadium wird bei mindestens 30 vollständigen Karten zusammengefasst.

**Primäre Kennzahl:** `mittleres D in W minus mittleres D in N3`, bei mindestens 30 Karten in jedem der beiden Stadien. **Erwartung:** positiv. Dieser vor Betrachtung neuer Ergebnisse gewählte Vergleich prüft die ausgeprägteste Entwicklungsbeobachtung. Er verlangt keine streng monotone Reihenfolge aller Stadien. Der positive N2-Kontrast wird ebenfalls dargestellt, ist aber kein zusätzlicher austauschbarer Haupttest.

Die räumliche Wiederkehr wird zusätzlich beschrieben: personenweise Varianzanteil der relativen Karten entlang des festen R1; ergänzende, nach Personen gleich gewichtete räumliche PCA der Bestätigungskarten und Kosinusähnlichkeiten aller ersten sechs relativen Komponenten mit R1. Vor dieser PCA wird der momentane globale Kartenmittelwert abgezogen. Rang und Varianzanteile werden mitberichtet; kein Neulernen des Hauptkontrasts aus dieser PCA. Hier wird kein willkürlicher Ähnlichkeitsschwellenwert als zusätzlicher Bestätigungstest gesetzt. Ein bestätigter W/N3-Kontrast allein beweist nicht die gesamte räumliche Identität des Musters.

## 3. Wird der N2-Kontrast spät kleiner bei vergleichbarem globalem C1?

Die Schlafperiode reicht vom Beginn der ersten bis zum Ende der letzten als N1/N2/N3/R bewerteten Epoche. Frühe/späte Abschnitte sind ihr erstes/letztes chronologisches Drittel; das mittlere Drittel bleibt unberücksichtigt. Grenzen wie in Vorarbeit 04: bei Startindex a und exklusivem Endindex b früh `a <= t < a+(b-a)/3`, spät `b-(b-a)/3 <= t < b`.

Vollständige frühe und späte N2-Karten werden ohne Wiederverwendung gepaart. Zugelassen ist eine globale C1-Differenz von höchstens 0,2 Standardabweichungen des globalen C1 aller vollständigen N2/N3-Karten dieser Person (ddof=0). Alle Kandidaten werden nach C1-Abstand, dann frühem und spätem Epochenindex sortiert; die kleinsten Abstände werden greedy zuerst gewählt. Mindestens 15 Paare erforderlich. Fehlende N2/N3-Karten oder eine SD von null machen diese Prüfung nicht auswertbar.

**Primäre Kennzahl:** je Person Median der gepaarten Unterschiede `D_spät minus D_früh`. **Erwartung:** negativ. Das feste gemeinsame R1 wird verwendet; keine Anpassung an eine einzelne neue Nacht. Nicht gepaarte Verläufe und Paarzahlen werden zusätzlich berichtet.

## Gemeinsame Auswertung und Grenzen

Für jede der drei Hauptkennzahlen werden Einzelpersonen, Median über Personen, positive/negative/null Effekte und Anzahl auswertbarer Personen angegeben. Ein 95-Prozent-Perzentil-Bootstrap-Intervall des Medians wird durch 10000 Ziehungen ganzer Personen mit Zurücklegen geschätzt; Seed 20261009, getrennte deterministische Zufallsfolgen für Fragen 1–3. Epochen werden nicht als unabhängige Personen resampelt.

Jede Hauptkennzahl wird zweiseitig mit einem exakten Vorzeichentest gegen gleich häufige positive und negative Personenwerte geprüft. Exakte Nullen zählen nicht zur Binomial-Stichprobe, werden aber berichtet; bei ausschließlich Nullen ist p=1. Bei keinem auswertbaren Personenwert bleibt der Test fehlend. Für die gemeinsame Holm-Korrektur werden fehlende Tests konservativ mit p=1 berücksichtigt und weiter als fehlend bezeichnet. Die Familie umfasst stets die drei Hauptprüfungen; Schwelle 0,05. Roh-p und korrigierte p werden berichtet. Bestätigung der jeweiligen Richtung verlangt zusätzlich die vorab erwartete Richtung des Personenmedians. Keine Ausweichprüfung bei ungünstigem Ergebnis. Der Vorzeichentest ersetzt den noch offenen Rangtestvorschlag des Entwurfs und benötigt keine Symmetrieannahme der Effektverteilung; er nutzt allerdings nur die Effektrichtung.

Zusatzdarstellungen erhalten keinen Status als weitere bestätigende Haupttests. Neue Eichungen, EOG-Bereinigungen, alternative Paarregeln oder Lag-Suchen sind getrennte Sensitivitäts-/explorative Analysen und verändern dieses Protokoll nicht stillschweigend. Eine Bestätigung der drei Fragen belegt noch keine Artefaktfreiheit und keine unabhängige physiologische Eichung regionaler Schlaftiefe. Insbesondere benötigt eine Interpretation als lokaler neuronaler Schlaf die weitere Artefaktabsicherung.

Vor Ausführung wird der Auswertungscode technisch gegen dieses Dokument geprüft, ausschließlich mit Entwicklungs- oder künstlichen Daten. Erst anschließend werden die 21 Bestätigungsergebnisse gemeinsam und protokolliert geöffnet. Entwicklungs- und Bestätigungskohorte werden getrennt berichtet.
