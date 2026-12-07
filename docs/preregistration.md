# Preregistrierung

> Vorlage. Person C fuellt diese Abschnitte aus und holt die Freigabe ein,
> bevor finale Datenauswahl, Schwellenwerte oder Auswertungen angesehen werden.

## Forschungsfrage

TODO: Forschungsfrage, Population/Datensaetze und Untersuchungsumfang.

## Hypothesen

- **H1:** TODO
- **H2:** TODO
- **H3:** TODO

## Variablen

- **Unabhaengige Variablen:** TODO (z. B. Quelle, Generator-ψ, Galeriegroesse)
- **Abhaengige Variablen:** TODO
- **Kontrollvariablen:** TODO (z. B. gleiche Bildzahl, gleiche Alignment-Regel,
  Modell, Threshold-Kalibrierung und Auswahl-Seed)
- **Ausschlussregeln / fehlgeschlagene Detektionen:** TODO

## Metriken und Auswertungsplan

- **Primaere Metrik(en):** TODO
- **Sekundaere Metrik(en):** TODO
- **FMR-Ziele und Threshold-Kalibrierung:** TODO
- **Galerie-/Query-Definition und Paarbildung:** TODO
- **Unsicherheitsintervalle / statistische Tests:** TODO
- **Fehlende Werte und Mehrfachvergleiche:** TODO

## Datensaetze, Modell und Reproduzierbarkeit

- **Freigegebene Datenquellen und Lizenzen:** TODO
- **Checkpoint- und Modell-Versionen/Hashes:** TODO
- **Config, Seeds, Subset-Manifeste und Git-Commit:** TODO
- **Abweichungen von diesem Plan:** TODO (mit Datum und Begruendung)

## Vorab bekannte Limitation: ElasticFace/MS1MV2

ElasticFace wurde laut Projektbeschreibung mit MS1MV2 trainiert, das aus
MS-Celeb-1M stammt und ueberwiegend Prominente enthaelt. CelebA-Identitaeten
koennten dem Erkennungsmodell daher bereits bekannt sein, waehrend dies fuer
FFHQ-Personen weniger wahrscheinlich ist. Das kann Embeddings und
Impostor-Verteilungen zwischen CelebA und FFHQ unterschiedlich beeinflussen
und ist ein Stoerfaktor fuer deren Vergleich. Dies ist vor der Auswertung zu
beruecksichtigen und im Ergebnisbericht zu diskutieren.

Geplante Diagnose: Impostor-Score-Verteilungen innerhalb der freigegebenen
CelebA- und FFHQ-Sets getrennt vergleichen, mit identischer Galeriegroesse,
Alignment-Pipeline und Auswertungsregel. Ein solcher Vergleich beweist weder,
dass eine Identitaet im Training vorkam, noch beseitigt er den Stoerfaktor.

**Freigabe fuer FFHQ-Identity-Matching:** Die offizielle FFHQ-Seite untersagt
die Nutzung zur Entwicklung oder Verbesserung von Gesichtserkennungstechnologie.
Vor Nutzung dieses Datensatzes in einer Embedding-/Identity-Matching-Auswertung
ist eine schriftliche Klaerung und Freigabe erforderlich. Ohne diese Freigabe
keine FFHQ-Daten herunterladen oder auswerten; siehe [Daten-Runbook](data_preparation.md)
und [Lizenzuebersicht](LICENSES.md).

## Verantwortliche und Datum

- **Person C / Autor:in:** TODO
- **Betreuung / Freigabe:** TODO
- **Eingefroren am:** TODO
