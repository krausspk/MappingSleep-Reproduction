# Referenzierung und Nacht-Normalisierung: Zusatzanalyse

Festgelegt am 01.12.2026 vor Berechnung der neuen C1-Varianten. Reviewer 2, Major comment 2. Unabhaengig von den laufenden ICA-Ergebnissen; keine neue konfirmatorische Testfamilie. Hauptfiguren und bisherige Supplemental-Figuren bleiben erhalten.

## Quellenlage und Ziel

Die Scoring-Montage, die gespeicherte elektrische Referenz, die kanalweise Spannungsnormierung und das spaetere Abziehen des globalen C1 sind verschiedene Verarbeitungsschritte. Die bekannte Mastoid-Montage betrifft das professionelle Scoring. Eine konkrete gespeicherte Referenz wird nicht aus einem Kanalnamen oder dem Vorhandensein von Cz abgeleitet. Veroeffentlichung, Readme und EDF-Signalheader werden getrennt dokumentiert.

Die neue Untersuchung fragt, wie die urspruengliche feste Methode auf eine andere elektrische Referenz und eine andere Zusammensetzung ihrer Normierungsdaten reagiert. Das spektrale Modell und die R1-Gewichte bleiben unveraendert. Keine neue Frequenz-Eichung und kein neues regionales Hauptmuster. Damit wird nicht die bestmoegliche neu trainierte Methode fuer eine andere Referenz bewertet.

## Varianten

Neben den unveraenderten gespeicherten C1-Werten werden vier Varianten eines 2-mal-2-Vergleichs berechnet:

| Kennung | EEG-Referenz | Grundlage der Spannungsnormierung |
|---|---|---|
| original | unveraendert geliefert | bisherige kanalweise gueltige Epochen |
| stored_night | unveraendert geliefert | urspruenglich vollstaendige 63-Kanal-Epochen der Nacht |
| car_night | Mittel der 63 EEG-Kanaele abgezogen | dieselben urspruenglich vollstaendigen Epochen |
| stored_balanced | unveraendert geliefert | N2 und N3 mit je 50 Prozent Gewicht |
| car_balanced | Mittel der 63 EEG-Kanaele abgezogen | N2 und N3 mit je 50 Prozent Gewicht |

`stored_night` ist eine notwendige Zwischenkontrolle: Beim Referenzvergleich duerfen nicht gleichzeitig die zur Normierung zugelassenen Epochen wechseln. Die Hauptvergleiche sind deshalb `stored_night` gegen `car_night` fuer die Referenz und `stored_night` gegen `stored_balanced` fuer die Normierung. `car_balanced` beschreibt ihr Zusammenwirken. Das unveraenderte Original bleibt separat sichtbar.

N2 und N3 wurden gewaehlt, weil beide in allen 28 gespeicherten Aufnahmen mindestens 30 urspruenglich vollstaendige Epochen aufweisen. Alle fuenf Stadien mit mindestens 30 Epochen liegen dagegen nur in 23 Naechten vor. Es wird keine wechselnde Mischung aus jeweils vorhandenen Stadien verwendet. Diese N2/N3-Eichung ist eine labelabhaengige Sensitivitaetsanalyse und ersetzt nicht die bisherige labelunabhaengige C1-Methode. Sie entfernt den Einfluss der Stadienhaeufigkeiten aus den Normierungsgewichten, nicht jede physiologische Abhaengigkeit von der Nacht.

## Signalverarbeitung und Normierung

1. Originale EEG-Import-/Resampling-/Filterparameter (1000 auf 256 Hz, 0.1--60 Hz, 30 Sekunden) beibehalten. Die urspruengliche C1-Projektion pro Kanal bis 1e-7 reproduzieren. Rohdaten und bisherige Ergebnisse nicht veraendern.
2. Gemeinsame Durchschnittsreferenz: Von jedem unnormalisierten, vorverarbeiteten EEG-Kanal in jedem Sample das arithmetische Mittel derselben festen 63 EEG-Kanaele abziehen. Keine Hilfskanaele, keine Auswahl nach C1, keine Interpolation und kein wechselnder Kanalsatz. Die linearen Filter werden nicht nach kuenstlichem Aneinanderhaengen von Epochen angewandt. Die Identitaet der 63 Kanaele und die Qualitaetsmasken werden kontrolliert.
3. Epochen mit urspruenglich ungueltigen Kanaelen tragen nicht zur Referenz-Normierung oder zu vollstaendigen Kartenvergleichen bei. Fuer die Nacht-Normierung koennen wie bisher auch ungescorte Abschnitte beitragen, sofern alle 63 Kanaele urspruenglich gueltig sind. Fuer die balancierte Normierung nur vollstaendige N2-/N3-Epochen; mindestens 30 je Stadium. Kein Ersatz fehlender Stadien und kein Aufweichen der Mindestzahl.
4. Pro Stadium zuerst den Mittelwert und das zweite zentrale Moment ueber alle Samples der zugelassenen Epochen berechnen. Bei gleichem Gewicht der beiden Stadien gilt mu_bal=(mu_N2+mu_N3)/2 und var_bal=(var_N2+var_N3)/2+(mu_N2-mu_N3)^2/4. Die Mischung beruecksichtigt damit auch unterschiedliche Mittelwerte. Ein einfacher Mittelwert der beiden Standardabweichungen waere falsch.
5. Die urspruenglichen Qualitaetsregeln nach EEG-Referenzwechsel erneut anwenden; alte Ungueltigkeit bleibt erhalten. Die Normierungsgrundlage bleibt fuer die Varianten vorab auf den urspruenglichen Masken festgelegt. Die nach neuer Referenz zusaetzlich ausgeschlossenen Epochen werden ausgewiesen. Keine Normierungsoptimierung nach dem Ergebnis.
6. C1 aus jeder Variante mit unveraendertem Filter/PCA und Vorzeichen berechnen. Die neue EEG-Referenzierung ist nicht das spaetere Abziehen des globalen C1: FFT-Betrag, Quadratwurzel und Projektion sind dazwischen nichtlinear.

## Vergleiche und Darstellung

Je Person und bekanntem Stadium nur die identischen vollstaendigen Epochen aller fuenf Varianten vergleichen. Mindestens 30 gemeinsame Epochen je Stadium fuer den mittleren regionalen Kontrast und mindestens 30 in W und N3 fuer dessen Differenz. Die globale C1-Stadienkorrelation wird ebenfalls auf der gemeinsamen Kartenmenge ausgewertet; ihre absolute Zahl ist daher nicht ungeprueft mit Figure 3 (mindestens 32 gueltige Kanaele) gleichzusetzen.

Entwicklungs- und Bestaetigungspersonen getrennt ausweisen. Stadienmittel, personenspezifische W-minus-N3-Differenzen, gepaarte Variantenunterschiede sowie deskriptive 95%-Bootstrapintervalle ueber Personen (10000, Seed 20261201) berichten. Fuer relative raeumliche PCA dieselben vollstaendigen bekannten Karten verwenden, pro Person die Varianzanteile und Aehnlichkeiten der ersten sechs Komponenten mit dem festen R1 speichern. Kein Austausch des Haupt-R1 und keine Auswahl einer Variante nach Signifikanz.

Neue Kontrollplots sind Kandidaten fuer das Supplemental. Unterschiede der Normierungsskala und der raeumlichen Muster getrennt beschreiben. Bei klarer Referenz-/Normierungsabhaengigkeit muss die physiologische Interpretation entsprechend eingeschraenkt werden; ein solcher Befund wird nicht durch nachtraegliches Neutrainieren verborgen.

## Technische Vorbereitung

Kontrollen: korrekte balancierte Mischvarianz, Unabhaengigkeit der balancierten Gewichte von vervielfachten Stadienepochen, Invarianz der gemeinsamen Durchschnittsreferenz gegen einen hinzugefuegten gemeinsamen Referenzverlauf, Nullmittel ueber referenzierte Kanaele und Original-C1-Replay. Gesonderte Arbeitsordner, atomare Checkpoints und kontrollierter Stopp. Kein Zugriff auf Arbeitsdateien eines laufenden ICA-Prozesses. Ein technischer Probelauf startet mit der bereits vorhandenen Entwicklungsnacht EPCTL11; seine Resultate sind keine Kohortenbestaetigung.
