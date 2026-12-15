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

ElasticFace-Arc (iResNet-100) wurde mit MS1MV2 trainiert. Der Datensatz enthaelt
Prominente; CelebA-Identitaeten koennten dem Modell bereits bekannt sein. Das
ist ein Stoerfaktor beim Vergleich mit FFHQ und im Ergebnisbericht zu diskutieren.

Diagnose: Impostor-Verteilungen innerhalb der freigegebenen CelebA- und
FFHQ-Sets bei gleicher Galeriegroesse und Pipeline vergleichen. Das beweist
keine Trainingszugehoerigkeit und beseitigt den Stoerfaktor nicht.

**FFHQ:** Vor Download oder Identity-Matching schriftliche Freigabe klaeren;
die FFHQ-Bedingungen verbieten die Entwicklung oder Verbesserung von
Gesichtserkennungstechnologie. Siehe [Lizenzen](LICENSES.md).

## Verantwortliche und Datum

- **Person C / Autor:in:** TODO
- **Betreuung / Freigabe:** TODO
- **Eingefroren am:** TODO
