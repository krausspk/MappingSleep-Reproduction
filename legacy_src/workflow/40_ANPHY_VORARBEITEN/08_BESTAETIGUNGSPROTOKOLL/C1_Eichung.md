# Was bedeutet eine feste C1-Eichung?

## Gemeint ist eine feste Abbildungsregel

C1 hat keine physikalische Einheit wie Volt und ist noch keine unabhängig geeichte physiologische Schlaftiefenskala. Es ist eine Zahl aus der Verarbeitung eines EEG-Spektrums. Für vergleichbare Kopfkarten muss vor Betrachtung neuer Ergebnisse feststehen, wie diese Zahl erzeugt wird. Eine feste Regel kann Daten der neuen Nacht verwenden, sofern genau festgelegt ist, welche und wie. Sie bedeutet nicht, dass sämtliche Zahlen für alle Personen identisch sein müssen.

Die C1-Eichung ist von der späteren räumlichen PCA zu unterscheiden. Die Spektren-PCA erzeugt C1 je Elektrode; die räumliche PCA zerlegt erst danach die 63 C1-Werte einer Kopfkarte.

## Drei verschiedene Schritte

1. **Normalisierung je Elektrode und Nacht:** Nach ursprünglicher Filterung und Qualitätsprüfung wird von den Spannungswerten der gültigen Nachtepochen deren gemeinsamer Mittelwert abgezogen und durch deren gemeinsame Standardabweichung geteilt. Damit bleibt dieser Schritt personenabhängig. Er wird nicht für jedes Schlafstadium und nicht für jede 30-Sekunden-Epoche neu berechnet. Schlaflabels gehen nicht ein. Ein konstanter Verstärkungsfaktor wird weitgehend entfernt; frequenzabhängige Übertragungsunterschiede und Artefakte verschwinden dadurch nicht automatisch.
2. **Spektrales Gewichtungsfilter:** Aus den normalisierten Epochen werden die ersten 1000 Werte von `sqrt(abs(rFFT))` berechnet. Sie werden mit einem frequenzabhängigen Filter multipliziert. Das Entwicklungsfilter ist `exp(-f/20) / mittleres Entwicklungsspektrum`, mit `f = Index/30` Hz. Dieses mittlere Spektrum stammt aus 1000 gültigen, mit Zurücklegen zufällig ausgewählten Kanal-Epochen je Entwicklungsperson; alle sieben Personen tragen gleich viele Vertreter bei.
3. **Feste Spektren-PCA:** Das gewichtete Spektrum wird mit dem Mittelwert der trainierten PCA zentriert und auf deren zweite Hauptachse projiziert. Mittelwert, Achse und Vorzeichen stammen aus den sieben Entwicklungspersonen. Sie werden an neuen Personen nicht neu angepasst. Kleinere C1-Werte kennzeichnen in der bisherigen Zuordnung tiefere Schlafzustände.

Mit Spektrum `S`, festem Filter `F`, trainiertem gewichteten PCA-Mittelwert `mu` und zweiter Achse `v` lautet die Grundversion: `C1 = (S * F - mu) · v`.

## Bereits berechnete Grundversion und Empfehlung

Der Batch-Lauf 07 verwendet die neue, personenabhängige Normalisierung aus Schritt 1, aber **das Filter und die PCA aus den sieben Entwicklungspersonen bleiben unverändert**. Das sind die gespeicherten `C1_frozen.npz`-Werte. Dies entspricht der Version, aus der auch die bisherigen räumlichen Muster entwickelt wurden. Vorgeschlagen wird diese Version als Hauptanalyse. Sie benötigt jetzt keine weitere Roh-EEG-Verarbeitung.

Die Empfehlung ist vor Betrachtung der 21 neuen Ergebnisse formuliert. Sie ist noch kein Beschluss, dass jede andere Eichung ungeeignet wäre. Insbesondere bedeutet „festes Filter“ nicht, dass neue Geräte grundsätzlich dieselbe spektrale Übertragung besitzen. Hier werden zunächst Aufnahmen aus demselben ANPHY-Datensatz untersucht, kein experimentell geprüftes neues EEG-Gerät.

## Was war die frühere Spektralangleichung?

In den bisherigen ANPHY-Transferdiagnosen wurde als eigene Variante das Filter aus dem mittleren unbeschrifteten Spektrum der **Zielnacht** gebildet: `F_ziel = exp(-f/20) / mittleres Zielnacht-Spektrum`. Die PCA-Achse und der zugehörige PCA-Mittelwert stammen weiter aus den Trainingspersonen. Eine nur zur Berechnung des Zielfilters ebenfalls angepasste Ziel-PCA wird nicht zur C1-Projektion verwendet. In `quarter.py` betrifft dies unter anderem die Leave-one-person-out-Variante; `strict_frozen.py` prüfte separat Filter und PCA aus dem anfänglichen Zwei-Personen-Pilot ohne Ziel-Eichung.

So lässt sich das mittlere gewichtete Spektrum dem gemeinsamen Referenzprofil angleichen. Es ist eine mögliche frequenzabhängige Eichung, aber kein Nachweis einer ausschließlich technischen Gerätekorrektur. Das nächtliche Mittel enthält auch die Häufigkeit verschiedener Schlafzustände, regionale EEG-Unterschiede und verbleibende Artefakte. Deren Einfluss kann ebenfalls ausgeglichen werden. Schlaflabel-frei bedeutet deshalb nicht physiologie-frei.

Falls diese Variante als Sensitivität aufgenommen wird, lautet der Vorschlag: 1000 gültige Kanal-Epochen je Zielnacht mit Zurücklegen; deterministischer Seed `20261008 + numerische Personen-ID`; Mittel über diese Vertreter; dasselbe Referenzprofil `exp(-f/20)`; unverändertes Sieben-Personen-PCA-Modell einschließlich Mittelwert und Vorzeichen. Keine Anpassung anhand von Labels, Effektstärke, R1-Ähnlichkeit oder p-Werten. Die Variante wird für alle auswertbaren Personen berichtet, nicht nur für günstigere Ergebnisse. Die genau so definierte Sensitivitätsregel ist vor Freigabe an den sieben Entwicklungspersonen technisch zu prüfen; das geschieht in Vorarbeit 08 noch nicht.

Die vorhandenen Spektren reichen für beide Varianten. Eine erneute FFT oder EEG-Filterung wäre dafür nicht nötig. Da eine andere Eichung die Kopfkarten verändern kann, darf man das bisherige R1-Muster aber nicht ohne gesonderte Prüfung als für diese Variante neu gelerntes oder automatisch optimales Muster ausgeben.

## Nicht gemeint

Keine nachträgliche Eichung auf besonders gute Schlaflabel-Übereinstimmung, keine Skalenanpassung je Schlafstadium, keine neue Spektren-PCA an den 21 Bestätigungspersonen und keine Aussage, dass ein bestimmter Zahlenwert überall dieselbe physiologische Schlaftiefe beweist. Die Normalisierung verwendet die ganze Nacht; das Verfahren ist damit in dieser Form eine nachträgliche Nachtanalyse und kein Echtzeitverfahren ohne Kenntnis zukünftiger Epochen.
